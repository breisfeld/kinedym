"""Python wrapper for generated native LSODA ODE models.

A generated model is compiled once per model structure.  Numeric parameters
and initial conditions are passed at runtime, and a native context can be
reinitialized across proposals without rebuilding the library.
"""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import math
import platform
import re
import subprocess
import tempfile
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from kinedym.backends._schedule import (
    REPEAT_UNTIL_EPSILON,
    ordered_event_jumps,
    time_eq,
)
from kinedym.backends.dense_trajectory import (
    DenseOutputOptions,
    DenseTrajectory,
    validate_dense_model,
)
from kinedym.backends.native_artifacts import (
    NativeOdeArtifactCache,
    native_artifact_identity,
)
from kinedym.backends.native_codegen import (
    _NATIVE_DENSE_STEP_LIMIT,
    KINEDYM_CAPABILITY_DENSE_OUTPUT,
    KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES,
    KINEDYM_CAPABILITY_SENSITIVITY_ATOL,
    KINEDYM_CAPABILITY_STATE_JACOBIAN,
    KINEDYM_CAPABILITY_VECTOR_ATOL,
    KINEDYM_NATIVE_ABI_VERSION,
    KINEDYM_NATIVE_CAPABILITIES,
    build_native_ode_source,
)
from kinedym.backends.native_compiler import (
    NativeCompilerChoice,
    NativeCompilerError,
    compile_native_library,
    native_library_name,
    release_windows_native_library,
    resolve_native_compiler,
    selected_native_compiler,
)
from kinedym.backends.native_dense_trajectory import build_native_trajectory
from kinedym.backends.numeric_plan import (
    NumericPlan,
    validate_scheduled_actions,
)
from kinedym.backends.root_event_diagnostics import (
    RootEventDiagnostics,
    RootEventOccurrence,
    diagnose_root_events,
    root_event_occurrences,
)
from kinedym.backends.scipy import (
    _event_times,
    _scheduled_bolus_events,
    eval_expression,
    initial_conditions,
    parameter_environment,
)
from kinedym.backends.solver_options import (
    NativeValueSolverOptions as NativeValueSolverOptions,
)
from kinedym.forcing import PIECEWISE_GATE, forcing_calls, forcing_discontinuities
from kinedym.ir import (
    EventOperation,
    EventScheduleType,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NumberIR,
)
from kinedym.solver_tolerances import (
    AbsoluteTolerance,
    ResolvedAbsoluteTolerance,
    ResolvedSensitivityTolerance,
    SensitivityAbsoluteTolerance,
    resolve_absolute_tolerance,
    resolve_sensitivity_tolerance,
)
from kinedym.source import SourceSpan


class NativeOdeError(Exception):
    """Native failure; infrastructure/configuration must escape MCMC rejection."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class NativeOdeNumericalError(NativeOdeError, ArithmeticError):
    """A deterministic numerical failure at the requested parameter point."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        time: float | None = None,
        state_name: str | None = None,
        source_span: SourceSpan | None = None,
        last_finite_time: float | None = None,
        last_finite_state: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__(message, status=status)
        self.time = time
        self.state_name = state_name
        self.source_span = source_span
        self.last_finite_time = last_finite_time
        self.last_finite_state = last_finite_state


class NativeOdeConfigurationError(NativeOdeError, ValueError):
    """An invalid request or unsupported solver configuration."""


class NativeOdeInfrastructureError(NativeOdeError):
    """Allocation, library, or unexpected native failures; never reject a draw."""


def _check_status(status: int, operation: str, message: str = "") -> None:
    if status == 0:
        return
    error_type = {
        -1: NativeOdeConfigurationError,
        -2: NativeOdeInfrastructureError,
        -3: NativeOdeConfigurationError,
        -4: NativeOdeNumericalError,
        _NATIVE_DENSE_STEP_LIMIT: NativeOdeConfigurationError,
    }.get(status, NativeOdeInfrastructureError)
    raise error_type(
        f"native {operation} failed (status={status}): {message}", status=status
    )


_EVENT_OPERATION_CODES: Mapping[EventOperation, int] = {
    EventOperation.ADD: 0,
    EventOperation.MULTIPLY: 1,
    EventOperation.REPLACE: 2,
}

_WORK_COUNTERS = (
    "steps",
    "rhs_evaluations",
    "jacobian_evaluations",
    "linear_solver_setups",
    "callback_count",
    "event_reinitializations",
)


def _resolve_event_schedule(
    model: ModelIR,
    plan: NumericPlan,
    parameters: Mapping[str, float],
    *,
    dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    horizon: float = math.inf,
) -> tuple[
    tuple[tuple[float, int, EventOperation, float], ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Resolve the ordered scheduled state jumps for one parameter regime.

    Reuses the shared schedule helpers (``_scheduled_bolus_events`` and
    ``ordered_event_jumps``) so both backends agree on times, target states,
    operation ordering and equal-time grouping.  Indices use the plan's state
    order, matching the native artifact's state layout. ``dose_events`` is
    this group's ragged per-individual dose table (only meaningful where a
    "current group" exists, e.g. the hierarchical compiled-target route);
    callers with no group context leave it ``None``, and a
    ``at = import(...)`` event then raises rather than being silently
    dropped. ``horizon`` bounds the forcing boundaries; it must be finite when
    the model has an open-ended ``repeat`` (one without ``count``).
    """
    if not math.isfinite(horizon) and has_open_ended_forcing(model):
        raise ValueError(
            "an open-ended repeat forcing (no count) needs a finite solve horizon"
        )
    validate_scheduled_actions(model)
    env = _schedule_environment(model, parameters or {})
    ordered = ordered_event_jumps(
        _scheduled_bolus_events(model, env, plan.state_names, dose_events=dose_events)
    )
    # Forcing boundaries (infusion window starts/ends) are discontinuities the
    # solver must land on exactly so the time-windowed rate expressions never
    # straddle a step; they carry no state action of their own (op 3).
    boundaries = sorted(forcing_discontinuities(model, env, horizon, eval_expression))
    entries: list[tuple[float, int, int, float]] = []
    jump_index = 0
    boundary_index = 0
    while jump_index < len(ordered) or boundary_index < len(boundaries):
        take_jump = False
        if jump_index < len(ordered):
            if boundary_index >= len(boundaries):
                take_jump = True
            else:
                jump_time = ordered[jump_index][0]
                boundary_time = boundaries[boundary_index]
                if jump_time < boundary_time and not time_eq(jump_time, boundary_time):
                    take_jump = True
        if take_jump:
            time, state_index, operation, value = ordered[jump_index]
            entries.append(
                (time, state_index, _EVENT_OPERATION_CODES[operation], value)
            )
            jump_index += 1
        else:
            entries.append((boundaries[boundary_index], 0, 3, 0.0))
            boundary_index += 1
    times = np.ascontiguousarray([entry[0] for entry in entries], dtype=np.float64)
    state_indices = np.ascontiguousarray(
        [entry[1] for entry in entries], dtype=np.int32
    )
    operations = np.ascontiguousarray([entry[2] for entry in entries], dtype=np.uint8)
    values = np.ascontiguousarray([entry[3] for entry in entries], dtype=np.float64)
    return tuple(ordered), times, state_indices, operations, values


def _schedule_environment(
    model: ModelIR, parameters: Mapping[str, float]
) -> dict[str, float]:
    env = parameter_environment(model, parameters)
    for derived in model.derived_values:
        try:
            env[derived.name] = eval_expression(derived.expression, env)
        except KeyError:
            # A state or the implicit time makes this a dynamic derived value.
            continue
    return env


def has_open_ended_forcing(model: ModelIR) -> bool:
    """Whether a ``repeat`` forcing has no ``count`` and so never ends."""
    return any(
        call.name == "repeat" and "count" not in call.named_arguments
        for call in forcing_calls(model)
    )


def _forcing_boundary_tangents(
    model: ModelIR,
    env: Mapping[str, float],
    sensitivity_ids: tuple[str, ...],
    horizon: float = math.inf,
) -> dict[float, tuple[float, ...]]:
    """Differentiate the actual forcing transition times in one parameter regime."""
    from kinedym.backends.native_derivative_codegen import _differentiate_expression
    from kinedym.checker.dependencies import expression_dependencies

    # Native sensitivity columns treat the runtime parameter array as
    # independent inputs; only derived expressions are expanded here.
    definitions = {d.name: d.expression for d in model.derived_values}
    zero = NumberIR(0.0)
    boundaries: dict[float, tuple[float, ...]] = {}

    def value(expression: ExpressionIR) -> float:
        return float(eval_expression(expression, env))

    def selected_dependency(expression: ExpressionIR) -> bool:
        pending = list(expression_dependencies(expression))
        visited: set[str] = set()
        while pending:
            name = pending.pop()
            if name in sensitivity_ids:
                return True
            if name in visited:
                continue
            visited.add(name)
            if name in definitions:
                pending.extend(expression_dependencies(definitions[name]))
        return False

    def tangent(expression: ExpressionIR) -> tuple[float, ...]:
        if not selected_dependency(expression):
            return (0.0,) * len(sensitivity_ids)
        return tuple(
            value(_differentiate_expression(expression, name, definitions))
            for name in sensitivity_ids
        )

    def add(left: tuple[float, ...], right: tuple[float, ...]) -> tuple[float, ...]:
        return tuple(a + b for a, b in zip(left, right, strict=True))

    def record(time: float, derivative: tuple[float, ...]) -> None:
        if time < 0:
            return
        previous = boundaries.get(time)
        if previous is not None and any(
            not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
            for a, b in zip(previous, derivative, strict=True)
        ):
            raise ValueError(
                "coincident forcing boundaries have different event-time derivatives"
            )
        if time == 0 and any(derivative):
            raise ValueError(
                "moving forcing boundary at initial time is not differentiable"
            )
        boundaries[time] = derivative

    def walk(
        call: FunctionCallIR, shift: float, shift_tangent: tuple[float, ...]
    ) -> None:
        if call.name in {"pulse", "step", PIECEWISE_GATE}:
            start_expression = call.named_arguments.get("start", zero)
            start = shift + value(start_expression)
            start_tangent = add(shift_tangent, tangent(start_expression))
            record(start, start_tangent)
            if call.name == "pulse":
                duration = call.named_arguments["duration"]
                record(start + value(duration), add(start_tangent, tangent(duration)))
            return
        if call.name == "sequence":
            for part in call.arguments:
                if not isinstance(part, FunctionCallIR):
                    raise ValueError("sequence requires forcing expressions")
                walk(part, shift, shift_tangent)
            return
        if call.name == "repeat":
            every_expression = call.named_arguments["every"]
            every = value(every_expression)
            start_expression = call.named_arguments.get("start", zero)
            start = shift + value(start_expression)
            start_tangent = add(shift_tangent, tangent(start_expression))
            count_expression = call.named_arguments.get("count")
            if count_expression is not None:
                count = value(count_expression)
            elif math.isfinite(horizon):
                # An open-ended repeat contributes every period that starts
                # by the horizon, matching forcing_discontinuities.
                count = float(max(0, math.floor((horizon - start) / every) + 1))
            else:
                raise ValueError(
                    "an open-ended repeat forcing (no count) needs a finite horizon"
                )
            if not math.isfinite(count) or count < 0 or not count.is_integer():
                raise ValueError("repeat count must be a finite nonnegative integer")
            every_tangent = tangent(every_expression)
            inner = call.arguments[0]
            if not isinstance(inner, FunctionCallIR):
                raise ValueError("repeat requires an inner forcing expression")
            for index in range(int(count)):
                offset = start + index * every
                offset_tangent = tuple(
                    a + index * b
                    for a, b in zip(start_tangent, every_tangent, strict=True)
                )
                walk(inner, offset, offset_tangent)

    initial_tangent = (0.0,) * len(sensitivity_ids)
    for call in forcing_calls(model, outermost_only=True):
        walk(call, 0.0, initial_tangent)
    return boundaries


def _schedule_time_tangents(
    model: ModelIR,
    parameters: Mapping[str, float],
    sensitivity_ids: tuple[str, ...],
    times: np.ndarray,
    operations: np.ndarray,
    horizon: float = math.inf,
) -> np.ndarray:
    env = _schedule_environment(model, parameters)
    derivatives = _forcing_boundary_tangents(model, env, sensitivity_ids, horizon)
    result = np.zeros((len(times), len(sensitivity_ids)), dtype=np.float64)
    distinct_times = sorted({float(time) for time in times})
    for index, (time, operation) in enumerate(zip(times, operations, strict=True)):
        if operation == 3:
            result[index] = derivatives[float(time)]
            if np.any(result[index]):
                position = bisect_left(distinct_times, float(time))
                for neighbor_index in (position - 1, position + 1):
                    if 0 <= neighbor_index < len(distinct_times):
                        neighbor = distinct_times[neighbor_index]
                        if abs(float(time) - neighbor) <= 64 * max(
                            math.ulp(float(time)), math.ulp(neighbor)
                        ):
                            raise ValueError(
                                "moving forcing boundaries are too close to "
                                "resolve separate one-sided rates"
                            )
            if np.any(result[index]) and any(
                other_operation != 3 and time_eq(float(time), float(other_time))
                for other_time, other_operation in zip(times, operations, strict=True)
            ):
                raise ValueError(
                    "moving forcing boundary coincides with a scheduled state jump"
                )
    return np.ascontiguousarray(result.ravel())


def _event_jump_tangents(
    model: ModelIR,
    plan: NumericPlan,
    parameters: Mapping[str, float],
    sensitivity_ids: tuple[str, ...],
    ordered: tuple[tuple[float, int, EventOperation, float], ...],
    times: np.ndarray,
    operations: np.ndarray,
    dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return jump-time and jump-value derivatives in installed event order."""
    from kinedym.backends.native_derivative_codegen import _differentiate_expression
    from kinedym.checker.dependencies import expression_dependencies

    derived = {item.name: item.expression for item in model.derived_values}

    def selected_dependency(expression: ExpressionIR) -> bool:
        pending = list(expression_dependencies(expression))
        visited: set[str] = set()
        while pending:
            name = pending.pop()
            if name in sensitivity_ids:
                return True
            if name in visited:
                continue
            visited.add(name)
            if name in derived:
                pending.extend(expression_dependencies(derived[name]))
        return False

    moving_time = any(
        expression is not None and selected_dependency(expression)
        for event in model.events
        if event.value is not None
        for expression in (event.time, event.start, event.interval)
    ) or any(
        selected_dependency(time_expression)
        for event in model.events
        if event.input_schedule is not None
        for time_expression, _ in event.input_schedule.rows
    )
    moving_value = any(
        event.value is not None and selected_dependency(event.value)
        for event in model.events
    ) or any(
        selected_dependency(value_expression)
        for event in model.events
        if event.input_schedule is not None
        for _, value_expression in event.input_schedule.rows
    )
    time_result = np.zeros((len(times), len(sensitivity_ids)), dtype=np.float64)
    if not moving_time and not moving_value:
        return np.ascontiguousarray(time_result.ravel()), None
    env = _schedule_environment(model, parameters)
    state_index = {name: index for index, name in enumerate(plan.state_names)}
    zero = (0.0,) * len(sensitivity_ids)
    raw: list[
        tuple[
            float,
            int,
            EventOperation,
            tuple[tuple[float, ...], tuple[float, ...]],
        ]
    ] = []

    def tangent(expression: ExpressionIR | None) -> tuple[float, ...]:
        if expression is None or not selected_dependency(expression):
            return zero
        return tuple(
            float(
                eval_expression(
                    _differentiate_expression(expression, name, derived), env
                )
            )
            for name in sensitivity_ids
        )

    for event in model.events:
        target = event.target
        if target not in state_index:
            target = f"{target}.amount"
        if target not in state_index:
            continue
        index = state_index[target]
        if event.dose_import is not None:
            if dose_events is None or event.name not in dose_events:
                raise ValueError(f"missing imported doses for event {event.name!r}")
            for time in dose_events[event.name][0]:
                raw.append((float(time), index, event.operation, (zero, zero)))
            continue
        if event.input_schedule is not None:
            for time_expression, value_expression in event.input_schedule.rows:
                raw.append(
                    (
                        float(eval_expression(time_expression, env)),
                        index,
                        EventOperation.ADD,
                        (tangent(time_expression), tangent(value_expression)),
                    )
                )
            continue
        if event.value is None:
            continue
        value_tangent = tangent(event.value)
        start_tangent = tangent(event.start or event.time)
        interval_tangent = tangent(event.interval)
        event_times = _event_times(event, env)
        if (
            event.schedule_type is EventScheduleType.REPEATED_UNTIL
            and event.until is not None
            and event.interval is not None
            and any(start_tangent + interval_tangent)
        ):
            start_expression = event.start or event.time
            first_time = (
                float(eval_expression(start_expression, env))
                if start_expression is not None
                else 0.0
            )
            interval = float(eval_expression(event.interval, env))
            until = float(eval_expression(event.until, env))
            count_boundary = (until - first_time) / interval + REPEAT_UNTIL_EPSILON
            if abs(count_boundary - round(count_boundary)) <= 1e-8:
                raise ValueError(
                    "moving repeated state jump is too close to a repeat-count "
                    "transition"
                )
        for occurrence, time in enumerate(event_times):
            time_tangent = tuple(
                start + occurrence * interval
                for start, interval in zip(start_tangent, interval_tangent, strict=True)
            )
            raw.append((time, index, event.operation, (time_tangent, value_tangent)))
    differentiated = ordered_event_jumps(ordered_event_jumps(raw))
    if len(differentiated) != len(ordered):
        raise ValueError("event derivatives do not match the jump schedule")
    value_result = np.zeros((len(times), len(sensitivity_ids)), dtype=np.float64)
    jump_index = 0
    for event_index, operation in enumerate(operations):
        if operation == 3:
            continue
        event_time, jump_target, jump_operation, _ = ordered[jump_index]
        differentiated_time, differentiated_target, differentiated_op, derivatives = (
            differentiated[jump_index]
        )
        if (
            not time_eq(event_time, differentiated_time)
            or jump_target != differentiated_target
            or jump_operation is not differentiated_op
            or not time_eq(event_time, float(times[event_index]))
        ):
            raise ValueError("event derivative order does not match schedule")
        time_result[event_index], value_result[event_index] = derivatives
        jump_index += 1
    for index, derivative in enumerate(time_result):
        if not np.any(derivative):
            continue
        time = float(times[index])
        if time == 0.0:
            raise ValueError("moving state jump at initial time is not differentiable")
        neighbors = (
            float(times[neighbor])
            for neighbor in (index - 1, index + 1)
            if 0 <= neighbor < len(times)
        )
        if any(
            time_eq(time, other_time)
            or abs(time - other_time) <= 64 * max(math.ulp(time), math.ulp(other_time))
            for other_time in neighbors
        ):
            raise ValueError(
                "moving state jump coincides with or is too close to another "
                "schedule checkpoint"
            )
    return (
        np.ascontiguousarray(time_result.ravel()),
        np.ascontiguousarray(value_result.ravel()) if moving_value else None,
    )


@dataclass(frozen=True, slots=True)
class NativeOdeSolution:
    times: np.ndarray
    outputs: dict[str, np.ndarray]
    terminated: bool = False
    root_events: tuple[RootEventOccurrence, ...] = ()
    max_step: float | None = None
    trajectory: DenseTrajectory | None = None
    state_values: NDArray[np.float64] | None = None

    @property
    def root_event_diagnostics(self) -> RootEventDiagnostics:
        return diagnose_root_events(self.root_events)

    @property
    def event_signature(self) -> tuple[str, ...]:
        return self.root_event_diagnostics.event_signature

    @property
    def closest_competing_event_gap(self) -> tuple[float, str, str] | None:
        return self.root_event_diagnostics.closest_competing_event_gap

    def is_near_event_order_boundary(self, tolerance: float) -> bool:
        return self.root_event_diagnostics.is_near_event_order_boundary(tolerance)


@dataclass(frozen=True, slots=True)
class NativeSensitivitySolution:
    """One sensitivity-enabled solve.

    ``state_sensitivities`` has shape ``(times, states, parameters)`` and holds
    the integrated forward sensitivities ``dy/dp``.  ``output_sensitivities``
    has shape ``(times, outputs, parameters)`` and holds the composed
    observation derivatives ``dh/dp = h_y S + h_p`` including direct output and
    initial-state parameter dependence.
    """

    times: np.ndarray
    outputs: dict[str, np.ndarray]
    state_sensitivities: np.ndarray
    output_sensitivities: np.ndarray
    root_events: tuple[RootEventOccurrence, ...] = ()
    max_step: float | None = None

    @property
    def root_event_diagnostics(self) -> RootEventDiagnostics:
        return diagnose_root_events(self.root_events)

    @property
    def event_signature(self) -> tuple[str, ...]:
        return self.root_event_diagnostics.event_signature

    @property
    def closest_competing_event_gap(self) -> tuple[float, str, str] | None:
        return self.root_event_diagnostics.closest_competing_event_gap

    def is_near_event_order_boundary(self, tolerance: float) -> bool:
        return self.root_event_diagnostics.is_near_event_order_boundary(tolerance)


class NativeOdeModel:
    """Compile and drive one generated native ODE model.

    For value-only LSODA solves, ``output_mode="interpolate"`` reuses
    each solver's current-step polynomial between requested output times.
    Events and the final output of each solve call remain hard stops.
    """

    def __init__(
        self,
        model: ModelIR,
        plan: NumericPlan,
        *,
        workdir: Path | None = None,
        cache_root: Path | None = None,
        rtol: float = 1e-9,
        atol: AbsoluteTolerance = 1e-12,
        sensitivity_rtol: float | None = None,
        sensitivity_atol: SensitivityAbsoluteTolerance | None = None,
        max_num_steps: int = 100_000,
        max_step: float | None = None,
        forward_sensitivities: bool = False,
        state_jacobian: str = "finite_difference",
        output_mode: str = "hard_stop",
        sensitivity_parameter_ids: Sequence[str] | None = None,
        sensitivity_linear_solver: str = "dense_augmented",
        compiler: NativeCompilerChoice | None = None,
    ) -> None:
        # Establish ownership before any probe, validation, compilation or load
        # can fail. Caller-supplied work directories and caches are never removed.
        self._context: ctypes.c_void_p | None = None
        self._temporary_directory: tempfile.TemporaryDirectory[str] | None = None
        self._closed = False
        self._ready = False
        self._last_work = dict.fromkeys(_WORK_COUNTERS, 0)
        self._total_work = dict.fromkeys(
            (*_WORK_COUNTERS, "solve_attempts", "numerical_failures", "context_resets"),
            0,
        )
        if not plan.state_names and (model.events or model.root_events):
            raise NativeOdeConfigurationError(
                "a model without ODE states cannot declare events"
            )
        if max_step is not None and (not np.isfinite(max_step) or max_step <= 0):
            raise NativeOdeConfigurationError(
                "native max_step must be finite and positive"
            )
        if model.root_events and max_step is None:
            raise NativeOdeConfigurationError(
                "native root-event models require finite max_step to resolve "
                "the fastest expected guard variation"
            )
        if sensitivity_linear_solver not in {"dense_augmented", "shared_state"}:
            raise NativeOdeConfigurationError("unknown sensitivity linear solver")
        if sensitivity_linear_solver == "shared_state" and not forward_sensitivities:
            raise NativeOdeConfigurationError(
                "shared-state solver requires LSODA forward sensitivities"
            )
        self.sensitivity_linear_solver = sensitivity_linear_solver
        self.forward_sensitivities = bool(forward_sensitivities)
        if self.forward_sensitivities:
            self.sensitivity_parameter_ids: tuple[str, ...] = (
                tuple(plan.parameter_names)
                if sensitivity_parameter_ids is None
                else tuple(sensitivity_parameter_ids)
            )
            unknown = [
                name
                for name in self.sensitivity_parameter_ids
                if name not in plan.parameter_names
            ]
            if unknown:
                raise NativeOdeConfigurationError(
                    f"unknown sensitivity parameters: {unknown}"
                )
            if not self.sensitivity_parameter_ids:
                raise NativeOdeConfigurationError(
                    "sensitivity selection must not be empty"
                )
            if len(set(self.sensitivity_parameter_ids)) != len(
                self.sensitivity_parameter_ids
            ):
                raise NativeOdeConfigurationError("duplicate sensitivity parameters")
        else:
            self.sensitivity_parameter_ids = ()
        if (sensitivity_rtol is not None or sensitivity_atol is not None) and (
            not self.forward_sensitivities
        ):
            raise NativeOdeConfigurationError(
                "separate sensitivity tolerances require LSODA forward sensitivities"
            )
        units = {state.name: state.unit for state in model.states}
        self._resolved_sensitivity_atol: ResolvedSensitivityTolerance | None = None
        try:
            self._resolved_atol = resolve_absolute_tolerance(
                atol,
                plan.state_names,
                state_units=tuple(units[name] for name in plan.state_names),
            )
            if self.forward_sensitivities:
                requested_sensitivity = sensitivity_atol
                if requested_sensitivity is None:
                    if self._resolved_atol.has_quantities and plan.state_names:
                        raise ValueError(
                            "sensitivity_atol must be explicit for unitful state atol; "
                            "physical and tangent components have different units"
                        )
                    if self._resolved_atol.scalar is not None:
                        requested_sensitivity = self._resolved_atol.scalar
                    elif not plan.state_names:
                        requested_sensitivity = ()
                    else:
                        raise ValueError(
                            "sensitivity_atol must be explicit when state atol is a "
                            "vector/map; dy/dp weights have separate component units"
                        )
                parameter_units = {
                    parameter.name: parameter.unit for parameter in model.parameters
                }
                self._resolved_sensitivity_atol = resolve_sensitivity_tolerance(
                    requested_sensitivity,
                    plan.state_names,
                    self.sensitivity_parameter_ids,
                    state_units=self._resolved_atol.state_units,
                    parameter_units=tuple(
                        parameter_units[name] for name in self.sensitivity_parameter_ids
                    ),
                )
        except ValueError as error:
            raise NativeOdeConfigurationError(str(error)) from error
        from kinedym.backends.native_probe import native_fallback_reason

        selected_compiler = selected_native_compiler(compiler)
        reason = native_fallback_reason(compiler=selected_compiler)
        if reason is not None:
            raise NativeOdeInfrastructureError(
                f"native LSODA is unavailable: {reason}. "
                "Select SciPy explicitly for continuous tasks that support it."
            )
        self.compiler_spec = resolve_native_compiler(selected_compiler)
        from kinedym.backends.native_codegen import _native_output_names

        self.model = model
        self._has_schedule = bool(model.events or forcing_calls(model))
        # An open-ended repeat has boundaries up to whatever time is solved,
        # so its schedule is installed per solve, not per (re)initialization.
        self._horizon_dependent_schedule = has_open_ended_forcing(model)
        self._schedule_inputs: (
            tuple[
                Mapping[str, float],
                Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
            ]
            | None
        ) = None
        self._schedule_horizon: float | None = None
        self.plan = plan
        self.state_names = plan.state_names
        self.parameter_names = plan.parameter_names
        self.output_names = _native_output_names(model)
        self.rtol = float(rtol)
        self.sensitivity_rtol = (
            self.rtol if sensitivity_rtol is None else float(sensitivity_rtol)
        )
        self.max_num_steps = int(max_num_steps)
        self.max_step = max_step
        if (
            not np.isfinite(self.rtol)
            or self.rtol <= 0
            or self.max_num_steps <= 0
            or not np.isfinite(self.sensitivity_rtol)
            or self.sensitivity_rtol <= 0
        ):
            raise NativeOdeConfigurationError(
                "positive finite tolerances and step limit required"
            )
        if output_mode not in {"hard_stop", "interpolate"}:
            raise NativeOdeConfigurationError("unknown output mode")
        if output_mode == "interpolate" and forward_sensitivities:
            raise NativeOdeConfigurationError(
                "output interpolation supports value-only solves"
            )
        self.output_mode = output_mode
        if state_jacobian not in {"finite_difference", "analytic", "auto"}:
            raise NativeOdeConfigurationError("unknown state Jacobian selection")
        self.state_jacobian_requested = state_jacobian
        self.state_jacobian = "finite_difference"
        self.state_jacobian_fallback = None
        if state_jacobian != "finite_difference":
            from kinedym.backends.native_codegen import _collect_repeat_calls
            from kinedym.backends.native_derivative_codegen import (
                NativeDerivativeCodegenError,
            )
            from kinedym.backends.native_state_jacobian import state_jacobian_lines

            try:
                state_jacobian_lines(
                    model,
                    plan,
                    {
                        id(call): f"kinedym_repeat_{i}"
                        for i, call in enumerate(_collect_repeat_calls(model))
                    },
                )
            except NativeDerivativeCodegenError as error:
                if state_jacobian == "analytic":
                    raise
                self.state_jacobian_fallback = str(error)
            else:
                self.state_jacobian = "analytic"
        self._capabilities = (
            KINEDYM_NATIVE_CAPABILITIES | KINEDYM_CAPABILITY_VECTOR_ATOL
        )
        if self.state_jacobian == "analytic":
            self._capabilities |= KINEDYM_CAPABILITY_STATE_JACOBIAN
        if self.forward_sensitivities:
            self._capabilities |= KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES
            self._capabilities |= KINEDYM_CAPABILITY_SENSITIVITY_ATOL
        elif self.state_names:
            self._capabilities |= KINEDYM_CAPABILITY_DENSE_OUTPUT

        if workdir is None:
            self._temporary_directory = tempfile.TemporaryDirectory(
                prefix="kinedym-native-ode-"
            )
            workdir = Path(self._temporary_directory.name)
        try:
            workdir.mkdir(parents=True, exist_ok=True)
            generated_source_path = workdir / "native_ode.c"
            generated_source = self._generated_source()
            self._links_rootfind = '#include "native_rootfind.h"' in generated_source
            generated_source_path.write_text(generated_source)
            self.source_path = generated_source_path

            self.cache = NativeOdeArtifactCache(cache_root) if cache_root else None
            identity = self._compilation_identity(generated_source_path)
            cached = self.cache.get(identity) if self.cache is not None else None
            self.compiled_from_cache = cached is not None
            if cached is not None:
                self.source_path = cached.source_path
                self.library_path = cached.library_path
            else:
                self.library_path = workdir / native_library_name("libnative_ode")
                self._compile()
                if self.cache is not None:
                    cached = self.cache.put(
                        identity, generated_source_path, self.library_path
                    )
                    self.source_path = cached.source_path
                    self.library_path = cached.library_path

            self._library = ctypes.CDLL(str(self.library_path))
            self._configure_library()
            if self._library.kinedym_native_abi_version() != KINEDYM_NATIVE_ABI_VERSION:
                raise NativeOdeError("native ODE ABI version mismatch")
        except BaseException as error:
            self.close()
            if isinstance(
                error, OSError | subprocess.SubprocessError | NativeCompilerError
            ):
                raise NativeOdeInfrastructureError(
                    f"native artifact build/load failed: {error}"
                ) from error
            raise

    def _generated_source(self) -> str:
        return build_native_ode_source(
            self.model,
            self.plan,
            forward_sensitivities=self.forward_sensitivities,
            analytic_jacobian=self.state_jacobian == "analytic",
            interpolate_outputs=self.output_mode == "interpolate",
            sensitivity_parameter_ids=self.sensitivity_parameter_ids or None,
            sensitivity_linear_solver=self.sensitivity_linear_solver,
        )

    def _require_open(self) -> None:
        if self._closed:
            raise NativeOdeConfigurationError("native model is closed")

    def _compile(self) -> None:
        sources, include_dirs = self._compiler_inputs(self.source_path)
        compile_native_library(
            self.compiler_spec,
            self.library_path,
            sources,
            include_dirs=include_dirs,
            defines=("NDEBUG",),
        )

    def _compiler_inputs(
        self, source_path: Path
    ) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        from kinedym.backends.native_codegen import LIBLSODA_SOURCE_PATHS

        sources = [source_path]
        include_dirs: list[Path] = []
        if self._links_rootfind:
            rootfind_source = Path(__file__).with_name("native_rootfind.c")
            include_dirs.append(rootfind_source.parent)
            sources.append(rootfind_source)
        if self.plan.state_names:
            include_dirs.append(LIBLSODA_SOURCE_PATHS[0].parent)
            sources.extend(LIBLSODA_SOURCE_PATHS)
        return tuple(sources), tuple(include_dirs)

    def _configure_library(self) -> None:
        library = self._library
        library.kinedym_native_abi_version.restype = ctypes.c_int
        library.kinedym_native_abi_version.argtypes = []
        library.kinedym_native_capabilities.restype = ctypes.c_ulong
        library.kinedym_native_capabilities.argtypes = []
        self._library_capabilities = int(library.kinedym_native_capabilities())
        library.kinedym_context_create.restype = ctypes.c_int
        library.kinedym_context_create.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_long,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        if self.capabilities & KINEDYM_CAPABILITY_VECTOR_ATOL:
            try:
                vector_create = library.kinedym_context_create_vector_atol
            except AttributeError as error:
                raise NativeOdeInfrastructureError(
                    "native artifact advertises vector tolerances "
                    "without an entry point"
                ) from error
            vector_create.restype = ctypes.c_int
            vector_create.argtypes = [
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_double,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,
                ctypes.c_long,
                ctypes.c_double,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
        if self.capabilities & KINEDYM_CAPABILITY_SENSITIVITY_ATOL:
            try:
                component_create = library.kinedym_context_create_component_atol
            except AttributeError as error:
                raise NativeOdeInfrastructureError(
                    "native artifact advertises sensitivity tolerance arrays "
                    "without an entry point"
                ) from error
            component_create.restype = ctypes.c_int
            component_create.argtypes = [
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_double,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,
                ctypes.c_double,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,
                ctypes.c_long,
                ctypes.c_double,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
        library.kinedym_context_reinit.restype = ctypes.c_int
        library.kinedym_context_reinit.argtypes = [
            ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        library.kinedym_context_solve.restype = ctypes.c_int
        library.kinedym_context_solve.argtypes = [
            ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        if self.capabilities & KINEDYM_CAPABILITY_DENSE_OUTPUT:
            double_vector = np.ctypeslib.ndpointer(
                dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"
            )
            double_matrix = np.ctypeslib.ndpointer(
                dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"
            )
            double_pointer = ctypes.POINTER(ctypes.c_double)
            library.kinedym_context_solve_dense.restype = ctypes.c_int
            library.kinedym_context_solve_dense.argtypes = [
                ctypes.c_void_p,
                double_vector,
                ctypes.c_int,
                double_matrix,
                double_matrix,
                ctypes.c_size_t,
                double_vector,
                double_vector,
                ctypes.POINTER(double_pointer),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            library.kinedym_dense_history_free.restype = None
            library.kinedym_dense_history_free.argtypes = [double_pointer]
        library.kinedym_context_counters.restype = ctypes.c_int
        library.kinedym_context_counters.argtypes = [
            ctypes.c_void_p,
            *([ctypes.POINTER(ctypes.c_long)] * len(_WORK_COUNTERS)),
        ]
        if self.model.root_events:
            library.kinedym_context_root_counters.restype = ctypes.c_int
            library.kinedym_context_root_counters.argtypes = [
                ctypes.c_void_p,
                *([ctypes.POINTER(ctypes.c_long)] * 4),
            ]
            library.kinedym_context_root_trace.restype = ctypes.c_int
            library.kinedym_context_root_trace.argtypes = [
                ctypes.c_void_p,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,
            ]
        library.kinedym_context_destroy.restype = None
        library.kinedym_context_destroy.argtypes = [ctypes.c_void_p]
        library.kinedym_context_set_events.restype = ctypes.c_int
        library.kinedym_context_set_events.argtypes = [
            ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        library.kinedym_context_set_event_time_sensitivities.restype = ctypes.c_int
        library.kinedym_context_set_event_time_sensitivities.argtypes = [
            ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        library.kinedym_context_set_event_value_sensitivities.restype = ctypes.c_int
        library.kinedym_context_set_event_value_sensitivities.argtypes = [
            ctypes.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        library.kinedym_context_event_allocation_counters.restype = ctypes.c_int
        library.kinedym_context_event_allocation_counters.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_long),
            ctypes.POINTER(ctypes.c_long),
            ctypes.POINTER(ctypes.c_long),
        ]
        if self.forward_sensitivities:
            library.kinedym_context_solve_with_sensitivities.restype = ctypes.c_int
            library.kinedym_context_solve_with_sensitivities.argtypes = [
                ctypes.c_void_p,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
                ctypes.c_int,
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags="C_CONTIGUOUS"),
                np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags="C_CONTIGUOUS"),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            library.kinedym_context_sensitivity_counters.restype = ctypes.c_int
            library.kinedym_context_sensitivity_counters.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_long),
            ]
            library.kinedym_context_set_sensitivity_tolerances.restype = ctypes.c_int
            library.kinedym_context_set_sensitivity_tolerances.argtypes = [
                ctypes.c_void_p,
                ctypes.c_double,
                ctypes.c_double,
            ]

    @property
    def capabilities(self) -> int:
        return self._library_capabilities

    @property
    def atol(self) -> float | tuple[float, ...]:
        """Immutable absolute weights in native state order and native state units."""
        scalar = self._resolved_atol.scalar
        return self._resolved_atol.values if scalar is None else scalar

    @property
    def resolved_atol(self) -> ResolvedAbsoluteTolerance:
        return self._resolved_atol

    @property
    def sensitivity_atol(self) -> float | tuple[float, ...] | None:
        resolved = self._resolved_sensitivity_atol
        if resolved is None:
            return self._resolved_atol.scalar
        return resolved.values if resolved.scalar is None else resolved.scalar

    @property
    def resolved_sensitivity_atol(self) -> ResolvedSensitivityTolerance | None:
        return self._resolved_sensitivity_atol

    def _solver_option_values(self, *, effective: bool = False) -> dict[str, object]:
        return {
            "rtol": self.rtol,
            "atol": list(self._resolved_atol.values) if effective else self.atol,
            "max_num_steps": self.max_num_steps,
            "max_step": self.max_step,
        }

    def _prebuild_artifact_manifest(self, source_path: Path) -> dict[str, object]:
        from kinedym.backends.native_build import native_build_identity
        from kinedym.backends.native_codegen import _native_output_names

        if not hasattr(self, "_build_identity"):
            self._build_identity = native_build_identity()

        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        codegen_path = Path(
            inspect.getsourcefile(
                __import__("kinedym.backends.native_codegen", fromlist=[""])
            )
            or ""
        )
        wrapper_path = Path(
            inspect.getsourcefile(__import__(__name__, fromlist=[""])) or ""
        )
        command_sources, include_dirs = self._compiler_inputs(Path("native_ode.c"))
        compile_command = self.compiler_spec.command(
            Path(native_library_name("libnative_ode")),
            command_sources,
            include_dirs=include_dirs,
            defines=("NDEBUG",),
        )
        manifest: dict[str, object] = {
            "schema": "kinedym.native-ode-artifact/v3",
            "model_name": self.model.name,
            "state_names": list(self.state_names),
            "parameter_names": list(self.parameter_names),
            "output_names": list(_native_output_names(self.model)),
            "source_sha256": source_hash,
            "codegen_source_sha256": (
                hashlib.sha256(codegen_path.read_bytes()).hexdigest()
                if codegen_path.exists()
                else None
            ),
            "wrapper_source_sha256": (
                hashlib.sha256(wrapper_path.read_bytes()).hexdigest()
                if wrapper_path.exists()
                else None
            ),
            "abi_version": KINEDYM_NATIVE_ABI_VERSION,
            "capabilities": self._capabilities,
            "compile_command": compile_command,
            "compiler_version": self.compiler_spec.version,
            "compiler": self.compiler_spec.manifest(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "native_build": self._build_identity,
            "state_jacobian": {
                "requested": self.state_jacobian_requested,
                "selected": self.state_jacobian,
                "fallback": self.state_jacobian_fallback,
            },
            "state_jacobian_codegen_sha256": hashlib.sha256(
                Path(__file__).with_name("native_state_jacobian.py").read_bytes()
            ).hexdigest(),
            "output_mode": self.output_mode,
            "sensitivity_linear_solver": self.sensitivity_linear_solver,
            "solver_options": self._solver_option_values(),
            "absolute_tolerance": self._resolved_atol.to_json(),
        }
        from kinedym.backends.native_codegen import LIBLSODA_BUILD_PATHS

        liblsoda_digest = hashlib.sha256()
        for path in LIBLSODA_BUILD_PATHS:
            liblsoda_digest.update(path.name.encode())
            liblsoda_digest.update(path.read_bytes())
        manifest["liblsoda_sources_sha256"] = liblsoda_digest.hexdigest()
        if self._links_rootfind:
            rootfind_digest = hashlib.sha256()
            for name in ("native_rootfind.c", "native_rootfind.h"):
                path = Path(__file__).with_name(name)
                rootfind_digest.update(name.encode())
                rootfind_digest.update(path.read_bytes())
            manifest["rootfind_sources_sha256"] = rootfind_digest.hexdigest()
        if self.forward_sensitivities:
            resolved_sensitivity = self._resolved_sensitivity_atol
            if resolved_sensitivity is None:
                raise NativeOdeConfigurationError(
                    "sensitivity tolerances are unresolved"
                )
            sensitivity_manifest: dict[str, object] = {
                "method": "LSODA_AUGMENTED_FORWARD",
                "parameter_ids": list(self.sensitivity_parameter_ids),
                "rtol": self.rtol,
                "atol": self.atol,
                "error_control": True,
                "error_control_scope": "augmented_state_and_tangents",
                "initialization": "generated kinedym_initial_jacobian (dy0/dp)",
                "sensitivity_rtol": self.sensitivity_rtol,
                "sensitivity_atol": self.sensitivity_atol,
                "absolute_tolerance": resolved_sensitivity.to_json(),
            }
            manifest["sensitivity"] = sensitivity_manifest
        return manifest

    def _compilation_identity(self, source_path: Path) -> str:
        manifest = self._prebuild_artifact_manifest(source_path)
        manifest["schema"] = "kinedym.native-ode-compilation/v1"
        # These affect numerical execution, not the compiled model structure.
        for key in (
            "solver_options",
            "absolute_tolerance",
            "sensitivity",
            "output_mode",
        ):
            manifest.pop(key, None)
        return native_artifact_identity(manifest)

    @property
    def compilation_identity(self) -> str:
        """Binary-cache identity, distinct from the complete numerical identity."""
        return self._compilation_identity(self.source_path)

    def artifact_manifest(self) -> dict[str, object]:
        """Describe effective numerics and the original tolerance request form."""
        return self._prebuild_artifact_manifest(self.source_path)

    @property
    def artifact_identity(self) -> str:
        """Digest effective numerics, independently of the tolerance request form."""
        manifest = self.artifact_manifest()
        manifest["solver_options"] = self._solver_option_values(effective=True)
        manifest["absolute_tolerance"] = self._resolved_atol.effective_json()
        sensitivity = manifest.get("sensitivity")
        if (
            isinstance(sensitivity, dict)
            and self._resolved_sensitivity_atol is not None
        ):
            sensitivity["atol"] = list(self._resolved_atol.values)
            sensitivity["sensitivity_atol"] = list(
                self._resolved_sensitivity_atol.values
            )
            sensitivity["absolute_tolerance"] = (
                self._resolved_sensitivity_atol.effective_json()
            )
        return native_artifact_identity(manifest)

    def _parameter_array(self, parameters: Mapping[str, float]) -> np.ndarray:
        """Resolve the full parameter regime from caller overrides.

        Unknown names are rejected; omitted names fall back to the model's own
        parameter expressions (including compartment-implicit structural
        parameters), matching the SciPy backend's override semantics.
        """
        unknown = set(parameters) - set(self.parameter_names)
        if unknown:
            raise ValueError(f"unknown native parameters: {sorted(unknown)}")
        env = parameter_environment(self.model, parameters)
        return np.ascontiguousarray(
            [float(env[name]) for name in self.parameter_names], dtype=np.float64
        )

    def _initial_array(
        self,
        parameters: Mapping[str, float] | None = None,
        initial_state: Sequence[float] | None = None,
    ) -> np.ndarray:
        if initial_state is not None:
            if len(initial_state) != len(self.state_names):
                raise ValueError("initial state length mismatch")
            return np.ascontiguousarray(initial_state, dtype=np.float64)
        return np.ascontiguousarray(
            initial_conditions(self.model, parameters), dtype=np.float64
        )

    def _create_context(
        self,
        initial_state: np.ndarray,
        parameter_array: np.ndarray,
    ) -> None:
        context = ctypes.c_void_p()
        error = ctypes.create_string_buffer(512)
        scalar = self._resolved_atol.scalar
        sensitivity = self._resolved_sensitivity_atol
        component_weights = sensitivity is not None and (
            scalar is None or sensitivity.scalar is None
        )
        if component_weights and sensitivity is not None:
            if not self.capabilities & KINEDYM_CAPABILITY_SENSITIVITY_ATOL:
                raise NativeOdeConfigurationError(
                    "native artifact does not support component sensitivity tolerances"
                )
            state_values = np.asarray(self._resolved_atol.values, dtype=np.float64)
            tangent_values = np.asarray(sensitivity.values, dtype=np.float64)
            status = self._library.kinedym_context_create_component_atol(
                initial_state,
                parameter_array,
                self.rtol,
                state_values,
                len(state_values),
                self.sensitivity_rtol,
                tangent_values,
                len(tangent_values),
                self.max_num_steps,
                0.0 if self.max_step is None else self.max_step,
                ctypes.byref(context),
                error,
                len(error),
            )
        elif scalar is None:
            if not self.capabilities & KINEDYM_CAPABILITY_VECTOR_ATOL:
                raise NativeOdeConfigurationError(
                    "native artifact does not support vector absolute tolerances"
                )
            values = np.asarray(self._resolved_atol.values, dtype=np.float64)
            status = self._library.kinedym_context_create_vector_atol(
                initial_state,
                parameter_array,
                self.rtol,
                values,
                len(values),
                self.max_num_steps,
                0.0 if self.max_step is None else self.max_step,
                ctypes.byref(context),
                error,
                len(error),
            )
        else:
            status = self._library.kinedym_context_create(
                initial_state,
                parameter_array,
                self.rtol,
                scalar,
                self.max_num_steps,
                0.0 if self.max_step is None else self.max_step,
                ctypes.byref(context),
                error,
                len(error),
            )
        _check_status(status, "context create", error.value.decode("utf-8", "replace"))
        self._context = context
        if sensitivity is not None and not component_weights:
            if sensitivity.scalar is None:
                raise NativeOdeConfigurationError(
                    "scalar sensitivity atol is unresolved"
                )
            status = self._library.kinedym_context_set_sensitivity_tolerances(
                context,
                self.sensitivity_rtol,
                sensitivity.scalar,
            )
            if status != 0:
                raise NativeOdeConfigurationError(
                    "LSODA sensitivity tolerances were rejected"
                )

    def _push_event_schedule(
        self,
        parameters: Mapping[str, float],
        dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        """Resolve the scheduled state jumps for this parameter regime.

        Reuses the shared schedule helpers so both backends agree on times,
        target states, operation ordering and equal-time grouping.  No-op for
        models without events or discontinuous forcing. A model with an
        open-ended repeat installs its schedule before each solve instead.
        """
        self._schedule_inputs = (parameters, dose_events)
        self._schedule_horizon = None
        if not self._has_schedule or self._horizon_dependent_schedule:
            return
        self._install_event_schedule(parameters, dose_events, math.inf)

    def _ensure_schedule(self, times: NDArray[np.float64]) -> None:
        """Install an open-ended model's schedule through the last solve time."""
        if not self._horizon_dependent_schedule or self._schedule_inputs is None:
            return
        horizon = float(times[-1])
        if self._schedule_horizon is not None:
            if horizon <= self._schedule_horizon:
                return
            # Installing events resets the native event cursor, which would
            # replay jumps that this trajectory has already applied.
            raise NativeOdeConfigurationError(
                "an open-ended repeat forcing needs reinitialize before a solve "
                f"past t={self._schedule_horizon:g}"
            )
        parameters, dose_events = self._schedule_inputs
        self._install_event_schedule(parameters, dose_events, horizon)
        self._schedule_horizon = horizon

    def _install_event_schedule(
        self,
        parameters: Mapping[str, float],
        dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
        horizon: float,
    ) -> None:
        ordered, times, state_indices, operations, values = _resolve_event_schedule(
            self.model, self.plan, parameters, dose_events=dose_events, horizon=horizon
        )
        error = ctypes.create_string_buffer(512)
        status = self._library.kinedym_context_set_events(
            self._context,
            times,
            state_indices,
            operations,
            values,
            times.size,
            error,
            len(error),
        )
        _check_status(status, "set-events", error.value.decode("utf-8", "replace"))
        if self.forward_sensitivities:
            tangents = _schedule_time_tangents(
                self.model,
                parameters,
                self.sensitivity_parameter_ids,
                times,
                operations,
                horizon,
            )
            jump_time_tangents, value_tangents = _event_jump_tangents(
                self.model,
                self.plan,
                parameters,
                self.sensitivity_parameter_ids,
                ordered,
                times,
                operations,
                dose_events,
            )
            self._push_event_time_sensitivities(
                tangents + jump_time_tangents, len(times), error
            )
            if value_tangents is not None:
                self._push_event_value_sensitivities(value_tangents, len(times), error)

    def _push_event_time_sensitivities(
        self, tangents: np.ndarray, event_count: int, error: Any
    ) -> None:
        status = self._library.kinedym_context_set_event_time_sensitivities(
            self._context, tangents, event_count, error, len(error)
        )
        _check_status(
            status,
            "set-event-time-sensitivities",
            error.value.decode("utf-8", "replace"),
        )

    def _push_event_value_sensitivities(
        self, tangents: np.ndarray, event_count: int, error: Any
    ) -> None:
        status = self._library.kinedym_context_set_event_value_sensitivities(
            self._context, tangents, event_count, error, len(error)
        )
        _check_status(
            status,
            "set-event-value-sensitivities",
            error.value.decode("utf-8", "replace"),
        )

    def initialize(
        self,
        parameters: Mapping[str, float],
        *,
        initial_state: Sequence[float] | None = None,
        dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self._require_open()
        if self._context is not None:
            self.reinitialize(
                parameters, initial_state=initial_state, dose_events=dose_events
            )
            return
        self._ready = False
        parameter_array = self._parameter_array(parameters)
        initial_array = self._initial_array(parameters, initial_state)
        self._create_context(initial_array, parameter_array)
        self._push_event_schedule(parameters, dose_events)
        self._ready = True
        self._last_work = dict.fromkeys(_WORK_COUNTERS, 0)
        self._total_work["context_resets"] += 1

    def reinitialize(
        self,
        parameters: Mapping[str, float],
        *,
        initial_state: Sequence[float] | None = None,
        dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self._require_open()
        if self._context is None:
            self.initialize(
                parameters, initial_state=initial_state, dose_events=dose_events
            )
            return
        self._ready = False
        parameter_array = self._parameter_array(parameters)
        initial_array = self._initial_array(parameters, initial_state)
        error = ctypes.create_string_buffer(512)
        status = self._library.kinedym_context_reinit(
            self._context,
            initial_array,
            parameter_array,
            error,
            len(error),
        )
        _check_status(
            status, "context reinitialize", error.value.decode("utf-8", "replace")
        )
        self._push_event_schedule(parameters, dose_events)
        self._ready = True
        self._last_work = dict.fromkeys(_WORK_COUNTERS, 0)
        self._total_work["context_resets"] += 1

    def solve(
        self, times: Sequence[float], *, dense_output: DenseOutputOptions | None = None
    ) -> NativeOdeSolution:
        """Solve at requested times, optionally retaining an owned state trajectory."""
        self._require_open()
        if self._context is None or not self._ready:
            raise NativeOdeConfigurationError(
                "initialize/reinitialize the native model before solving"
            )
        time_array = np.ascontiguousarray(times, dtype=np.float64)
        if time_array.ndim != 1 or time_array.size == 0:
            raise ValueError("times must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(time_array)):
            raise ValueError("times must be finite")
        if np.any(np.diff(time_array) < 0):
            raise ValueError("times must be monotone non-decreasing")
        output_array = np.empty(
            (time_array.size, len(self.output_names)), dtype=np.float64
        )
        error = ctypes.create_string_buffer(512)
        trajectory = None
        state_values = None
        if dense_output is None:
            valid_count, terminated = self._solve_into(
                time_array, output_array, error, allow_terminal_truncation=True
            )
        else:
            if not isinstance(dense_output, DenseOutputOptions):
                raise TypeError("dense_output must be DenseOutputOptions or None")
            validate_dense_model(self.model, fixed_step=None)
            if not self.capabilities & KINEDYM_CAPABILITY_DENSE_OUTPUT:
                raise NativeOdeConfigurationError(
                    "dense capture requires a value-only native LSODA model"
                )
            valid_count, terminated, state_values, trajectory = self._solve_dense_into(
                time_array, output_array, dense_output
            )
        return NativeOdeSolution(
            times=time_array[:valid_count].copy(),
            outputs={
                name: output_array[:valid_count, index].copy()
                for index, name in enumerate(self.output_names)
            },
            terminated=terminated,
            root_events=(
                root_event_occurrences(self.root_trace())
                if self.model.root_events
                else ()
            ),
            max_step=self.max_step,
            trajectory=trajectory,
            state_values=state_values,
        )

    def _solve_dense_into(
        self,
        times: NDArray[np.float64],
        outputs: NDArray[np.float64],
        options: DenseOutputOptions,
    ) -> tuple[int, bool, NDArray[np.float64], DenseTrajectory]:
        if options.max_steps >= 1 << (8 * ctypes.sizeof(ctypes.c_size_t)):
            raise NativeOdeConfigurationError("dense max_steps exceeds native size_t")
        states = np.empty((times.size, len(self.state_names)), dtype=np.float64)
        initial = np.empty(len(self.state_names), dtype=np.float64)
        interval = np.empty(2, dtype=np.float64)
        history = ctypes.POINTER(ctypes.c_double)()
        size = ctypes.c_size_t()
        error = ctypes.create_string_buffer(512)
        self._ensure_schedule(times)
        self._total_work["solve_attempts"] += 1
        try:
            status = self._library.kinedym_context_solve_dense(
                self._context,
                times,
                times.size,
                outputs,
                states,
                options.max_steps,
                initial,
                interval,
                ctypes.byref(history),
                ctypes.byref(size),
                error,
                len(error),
            )
            valid_count, terminated = self._finish_solve(
                status,
                times.size,
                error.value.decode("utf-8", "replace"),
                allow_terminal_truncation=True,
            )
            records = (
                np.ctypeslib.as_array(history, shape=(size.value,)).copy()
                if size.value
                else np.empty(0, dtype=np.float64)
            )
        finally:
            self._library.kinedym_dense_history_free(history)
        try:
            trajectory = build_native_trajectory(
                self.state_names, records, initial, interval, options.max_steps
            )
        except ValueError as cause:
            self._ready = False
            raise NativeOdeInfrastructureError(str(cause)) from cause
        return valid_count, terminated, states[:valid_count].copy(), trajectory

    def _reinitialize_prepared(
        self,
        parameters: np.ndarray,
        initial: np.ndarray,
        schedule: tuple[np.ndarray, ...] | None,
        error: Any,
    ) -> None:
        """Internal fit workspace boundary; arrays are owned and prevalidated.

        The workspace resolves its schedule for its own fixed times, so the
        per-solve installation of open-ended schedules is skipped.
        """
        self._require_open()
        self._ready = False
        self._schedule_inputs = None
        self._schedule_horizon = None
        if self._context is None:
            self._create_context(initial, parameters)
        else:
            status = self._library.kinedym_context_reinit(
                self._context, initial, parameters, error, len(error)
            )
            _check_status(
                status, "prepared reinitialize", error.value.decode("utf-8", "replace")
            )
        if schedule is not None:
            times, indices, operations, values = schedule[:4]
            status = self._library.kinedym_context_set_events(
                self._context,
                times,
                indices,
                operations,
                values,
                len(times),
                error,
                len(error),
            )
            _check_status(
                status, "prepared events", error.value.decode("utf-8", "replace")
            )
            if self.forward_sensitivities:
                self._push_event_time_sensitivities(schedule[4], len(times), error)
                if len(schedule) > 5:
                    self._push_event_value_sensitivities(schedule[5], len(times), error)
        self._ready = True
        self._last_work = dict.fromkeys(_WORK_COUNTERS, 0)
        self._total_work["context_resets"] += 1

    def _solve_into(
        self,
        times: np.ndarray,
        outputs: np.ndarray,
        error: Any,
        *,
        allow_terminal_truncation: bool = False,
    ) -> tuple[int, bool]:
        self._require_open()
        if not self._ready:
            raise NativeOdeConfigurationError("reinitialize before solving")
        self._ensure_schedule(times)
        self._total_work["solve_attempts"] += 1
        status = self._library.kinedym_context_solve(
            self._context,
            times,
            times.size,
            outputs,
            error,
            len(error),
        )
        return self._finish_solve(
            status,
            times.size,
            error.value.decode("utf-8", "replace"),
            allow_terminal_truncation=allow_terminal_truncation,
        )

    def _finish_solve(
        self,
        status: int,
        time_count: int,
        message: str,
        *,
        allow_terminal_truncation: bool,
    ) -> tuple[int, bool]:
        if status != 0:
            self._ready = False
        terminal_status = (
            bool(self.model.root_events)
            and any(event.terminal for event in self.model.root_events)
            and status > 0
        )
        self._record_work(0 if terminal_status else status)
        if terminal_status:
            valid_count = status - 1
            if valid_count > time_count:
                raise NativeOdeInfrastructureError(
                    "native terminal solve returned too many observation rows",
                    status=status,
                )
            if not allow_terminal_truncation and valid_count < time_count:
                raise NativeOdeNumericalError(
                    "terminal root event truncated requested observations",
                    status=status,
                )
            return valid_count, True
        self._check_solve_status(status, "solve", message)
        return time_count, False

    def _check_solve_status(self, status: int, operation: str, message: str) -> None:
        if status == -4:
            found = re.search(
                r"non-finite derivative at t = (\S+) for state index (\d+)", message
            )
            if found is not None:
                time, index = float(found[1]), int(found[2])
                count = len(self.state_names)
                state = self.state_names[index % count] if count else None
                component = "derivative" if index < count else "sensitivity derivative"
                span = next(
                    (
                        equation.span
                        for equation in self.model.equations
                        if equation.target == state
                    ),
                    None,
                )
                accepted = re.search(
                    r"last accepted time=(\S+) state=\[([^\]]*)\]", message
                )
                accepted_time = None
                accepted_state = None
                if accepted is not None:
                    accepted_time = float(accepted[1])
                    values = accepted[2].split(",")
                    if count and len(values) >= count:
                        accepted_state = tuple(float(value) for value in values[:count])
                raise NativeOdeNumericalError(
                    f"native LSODA {operation} found a non-finite {component} "
                    f"for state {state!r} at time {time!r}. {message}",
                    status=status,
                    time=time,
                    state_name=state,
                    source_span=span,
                    last_finite_time=accepted_time,
                    last_finite_state=accepted_state,
                )
        _check_status(status, operation, message)

    def solve_with_sensitivities(
        self, times: Sequence[float]
    ) -> NativeSensitivitySolution:
        """Solve with opt-in native forward sensitivities.

        Requires a model generated with ``forward_sensitivities=True``.
        Sensitivities are initialized from the generated ``dy0/dp`` and the
        observation derivatives are composed from ``h_y S + h_p``.
        """
        self._require_open()
        if not self.forward_sensitivities:
            raise NativeOdeError(
                "this native model was not generated with forward sensitivities"
            )
        if self._context is None or not self._ready:
            raise NativeOdeConfigurationError(
                "initialize/reinitialize the native model before solving"
            )
        time_array = np.ascontiguousarray(times, dtype=np.float64)
        if time_array.ndim != 1 or time_array.size == 0:
            raise ValueError("times must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(time_array)):
            raise ValueError("times must be finite")
        if np.any(np.diff(time_array) < 0):
            raise ValueError("times must be monotone non-decreasing")
        state_count = len(self.state_names)
        parameter_count = len(self.sensitivity_parameter_ids)
        output_count = len(self.output_names)
        output_array = np.empty((time_array.size, output_count), dtype=np.float64)
        state_sensitivities = np.empty(
            (time_array.size, state_count, parameter_count), dtype=np.float64
        )
        output_sensitivities = np.empty(
            (time_array.size, output_count, parameter_count), dtype=np.float64
        )
        error = ctypes.create_string_buffer(512)
        self._ensure_schedule(time_array)
        self._total_work["solve_attempts"] += 1
        status = self._library.kinedym_context_solve_with_sensitivities(
            self._context,
            time_array,
            time_array.size,
            output_array,
            state_sensitivities,
            output_sensitivities,
            error,
            len(error),
        )
        if status != 0:
            self._ready = False
        self._record_work(status)
        self._check_solve_status(
            status, "sensitivity solve", error.value.decode("utf-8", "replace")
        )
        return NativeSensitivitySolution(
            times=time_array,
            outputs={
                name: output_array[:, index].copy()
                for index, name in enumerate(self.output_names)
            },
            state_sensitivities=state_sensitivities,
            output_sensitivities=output_sensitivities,
            root_events=(
                root_event_occurrences(self.root_trace())
                if self.model.root_events
                else ()
            ),
            max_step=self.max_step,
        )

    def sensitivity_counters(self) -> dict[str, int]:
        """Sensitivity-specific work counters (zero after value-only solves)."""
        if not self.forward_sensitivities:
            raise NativeOdeError(
                "this native model was not generated with forward sensitivities"
            )
        if self._context is None:
            raise NativeOdeError("initialize the native model before reading counters")
        value = ctypes.c_long()
        status = self._library.kinedym_context_sensitivity_counters(
            self._context, ctypes.byref(value)
        )
        if status != 0:
            raise NativeOdeError(
                f"native sensitivity counters failed (status={status})"
            )
        return {"sens_rhs_evaluations": value.value}

    def event_allocation_counters(self) -> dict[str, int]:
        """Lifetime event-schedule install/allocation counts for this context.

        `installations` counts every `set_events` call (including calls that
        only rewrite an already-sufficient buffer); `allocations` counts only
        the calls that actually grew the buffer via malloc. The gap between
        the two is the installs N2's capacity reuse turned from a malloc/free
        pair into a plain overwrite.
        """
        if self._context is None:
            raise NativeOdeError("initialize the native model before reading counters")
        installations, allocations, allocated_bytes = (
            ctypes.c_long(),
            ctypes.c_long(),
            ctypes.c_long(),
        )
        status = self._library.kinedym_context_event_allocation_counters(
            self._context,
            ctypes.byref(installations),
            ctypes.byref(allocations),
            ctypes.byref(allocated_bytes),
        )
        if status != 0:
            raise NativeOdeError(
                f"native event allocation counters failed (status={status})"
            )
        return {
            "event_installations": installations.value,
            "event_allocations": allocations.value,
            "event_allocated_bytes": allocated_bytes.value,
        }

    def counters(self) -> dict[str, int]:
        """Work since the latest proposal reset, including every event segment."""
        if self._context is None:
            raise NativeOdeError("initialize the native model before reading counters")
        names = _WORK_COUNTERS
        values = [ctypes.c_long() for _ in names]
        status = self._library.kinedym_context_counters(
            self._context, *[ctypes.byref(value) for value in values]
        )
        _check_status(status, "counters")
        return dict(zip(names, (value.value for value in values), strict=True))

    def root_counters(self) -> dict[str, int]:
        """Root events and guard-location work since the latest reset.

        Refinement evaluations are included in guard evaluations; the
        difference counts guard checks outside the bracket-refinement helper.
        """
        if not self.model.root_events:
            raise NativeOdeConfigurationError("this native model has no root event")
        if self._context is None:
            raise NativeOdeError("initialize the native model before reading counters")
        names = (
            "root_occurrences",
            "root_guard_evaluations",
            "root_refinements",
            "root_refinement_evaluations",
        )
        values = [ctypes.c_long() for _ in names]
        status = self._library.kinedym_context_root_counters(
            self._context, *[ctypes.byref(value) for value in values]
        )
        _check_status(status, "root counters")
        return dict(zip(names, (value.value for value in values), strict=True))

    def root_trace(self) -> tuple[tuple[float, str], ...]:
        """Located root times and event names since the latest reset."""
        count = self.root_counters()["root_occurrences"]
        if count == 0:
            return ()
        times = np.empty(count, dtype=np.float64)
        indices = np.empty(count, dtype=np.int32)
        returned = self._library.kinedym_context_root_trace(
            self._context, times, indices, count
        )
        if returned != count:
            raise NativeOdeInfrastructureError(
                f"native root trace returned {returned} entries; expected {count}"
            )
        return tuple(
            (float(time), self.model.root_events[int(index)].name)
            for time, index in zip(times, indices, strict=True)
        )

    def _record_work(self, status: int) -> None:
        # Infrastructure failures propagate without attempting another native
        # operation on a possibly invalid handle. Numerical failures still have
        # a valid context and contribute their attempted integration work.
        if status not in (0, -4, _NATIVE_DENSE_STEP_LIMIT):
            return
        current = self.counters()
        for name, value in current.items():
            self._total_work[name] += value - self._last_work[name]
        self._last_work = current
        self._total_work["numerical_failures"] += int(status == -4)

    def total_counters(self) -> dict[str, int]:
        """Lifetime work across proposals, including failed numerical attempts.

        Returned snapshots may be differenced around a fit and remain readable
        after close. Repeated counter reads never add work.
        """
        return dict(self._total_work)

    def share_compilation_cache(self) -> Path:
        """Publish this binary for child processes without sharing solver state.

        The default cache lives in this model's owned temporary directory and
        remains available until the parent closes. Explicit work directories
        and caches retain their existing caller-owned lifetime.
        """
        if self._closed:
            raise NativeOdeError("cannot share artifacts from a closed native model")
        cache = self.cache
        if cache is None:
            cache = NativeOdeArtifactCache(self.source_path.parent / "shared-artifacts")
        cache.put(self.compilation_identity, self.source_path, self.library_path)
        self.cache = cache
        return cache.root

    def close(self) -> None:
        if self._closed:
            return
        if self._context is not None:
            self._library.kinedym_context_destroy(self._context)
            self._context = None
        self._ready = False
        self._closed = True
        if hasattr(self, "_library"):
            release_windows_native_library(self._library)
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()
            self._temporary_directory = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def build_native_value_model(
    model: ModelIR,
    options: NativeValueSolverOptions,
    *,
    output_mode: str = "hard_stop",
    cache_root: Path | None = None,
) -> NativeOdeModel:
    """Build a caller-owned native model for value-only solves."""
    from kinedym.backends.numeric_plan import build_numeric_plan

    plan = build_numeric_plan(model, allow_scheduled_jumps=True, allow_root_events=True)
    return NativeOdeModel(
        model,
        plan,
        rtol=options.rtol,
        atol=options.atol,
        max_step=options.max_step,
        output_mode=output_mode,
        cache_root=cache_root,
    )


def dataset_predictions(
    native_model: NativeOdeModel,
    dataset: Any,
    parameters: Mapping[str, float],
    *,
    signature: Callable[[tuple[str, ...]], None] | None = None,
) -> np.ndarray:
    """Return native predictions in the E02/E15 dataset shape.

    This is the narrow adapter shared by the serial executor and the target
    seam: one native solve per group, with the dataset's observed output
    order preserved.
    """
    observed_outputs = dataset.prediction_outputs
    output_names = tuple(native_model.output_names)
    missing = [name for name in observed_outputs if name not in output_names]
    if missing:
        raise NativeOdeError(f"native model is missing observed outputs: {missing}")

    native_model.reinitialize(parameters)
    solution = native_model.solve(dataset.unique_times.tolist())
    if signature is not None:
        signature(solution.event_signature)
    return np.column_stack([solution.outputs[name] for name in observed_outputs])
