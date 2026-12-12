"""Fit-owned native input evaluators and reusable per-group workspaces.

Only checked expression source is compiled. Scheduled jumps retain the shared
schedule resolver, called only when their resolved parameter dependencies change.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.special import ndtr

from kinedym.backends.scipy import _expression_python
from kinedym.checker.dependencies import expression_dependencies
from kinedym.forcing import forcing_calls
from kinedym.ir import ExpressionIR, ModelIR


def owned_snapshot(value: Any) -> Any:
    """Detach nested mutable input storage; snapshots cannot alias caller arrays."""
    if isinstance(value, np.ndarray):
        result = value.copy()
        result.flags.writeable = False
        return result
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: owned_snapshot(item) for key, item in value.items()}
        )
    if isinstance(value, tuple | list):
        return tuple(owned_snapshot(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                f.name: owned_snapshot(getattr(value, f.name))
                for f in fields(value)
                if f.init
            },
        )
    return value


def _dependencies(value: Any) -> set[str]:
    if isinstance(value, ExpressionIR):
        return set(expression_dependencies(value))
    if is_dataclass(value) and not isinstance(value, type):
        return set().union(
            *(_dependencies(getattr(value, f.name)) for f in fields(value))
        )
    if isinstance(value, tuple | list):
        return set().union(*(_dependencies(item) for item in value))
    return set()


class NativeInputPlan:
    """Immutable model preparation shared by the workspaces of one fit."""

    def __init__(self, model: ModelIR, parameter_names: tuple[str, ...]) -> None:
        self.model = owned_snapshot(model)
        self.has_schedule = bool(model.events or forcing_calls(model))
        self.parameter_names = parameter_names
        self.allowed_parameters = frozenset(parameter_names)
        self.parameter_dependencies = MappingProxyType(
            {
                p.name: frozenset(expression_dependencies(p.expression))
                for p in model.parameters
            }
        )
        self.schedule_dependencies = tuple(
            sorted(
                (
                    _dependencies(self.model.events)
                    | _dependencies(forcing_calls(self.model, outermost_only=True))
                )
                & self.allowed_parameters
            )
        )
        lines = ["def prepare(overrides, parameters, initial):", "    env = {}"]
        for parameter in self.model.parameters:
            expression = _expression_python(parameter.expression)
            lines.append(
                f"    env[{parameter.name!r}] = overrides[{parameter.name!r}] "
                f"if {parameter.name!r} in overrides else {expression}"
            )
        for index, name in enumerate(parameter_names):
            lines.append(f"    parameters[{index}] = env[{name!r}]")
        for index, state in enumerate(self.model.states):
            expression = _expression_python(state.initial)
            lines.append(f"    initial[{index}] = {expression}")
        lines.append("    return env")
        self.source = "\n".join(lines)
        namespace: dict[str, Any] = {"np": np, "ndtr": ndtr}
        exec(compile(self.source, "<native-input-plan>", "exec"), namespace)
        self.evaluate: Callable[..., dict[str, float]] = namespace["prepare"]


class NativeGroupWorkspace:
    """Serial, worker-owned buffers. Returned predictions always own their data."""

    def __init__(
        self,
        plan: NativeInputPlan,
        native: Any,
        times: np.ndarray,
        *,
        dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self.plan = plan
        self.native = native
        self.dose_events = dose_events
        self.times = np.array(times, dtype=float, copy=True)
        if (
            self.times.ndim != 1
            or not self.times.size
            or not np.all(np.isfinite(self.times))
            or np.any(self.times < 0)
            or np.any(np.diff(self.times) < 0)
        ):
            raise ValueError("prepared times must be finite, nonnegative and sorted")
        self.times.flags.writeable = False
        self.parameters = np.empty(len(plan.parameter_names), dtype=float)
        self.initial = np.empty(len(plan.model.states), dtype=float)
        self.outputs = np.empty((len(times), len(native.output_names)), dtype=float)
        self.error = ctypes.create_string_buffer(512)
        self.schedule_key: tuple[float, ...] | None = None
        self.schedule: tuple[np.ndarray, ...] | None = None
        self.schedule_resolutions = 0

    def _prepare(self, overrides: Mapping[str, float]) -> None:
        from kinedym.backends.native_ode import (
            _event_jump_tangents,
            _resolve_event_schedule,
            _schedule_time_tangents,
            has_open_ended_forcing,
        )

        unknown = overrides.keys() - self.plan.allowed_parameters
        if unknown:
            raise ValueError(f"unknown native parameters: {sorted(unknown)}")
        env = self.plan.evaluate(overrides, self.parameters, self.initial)
        if self.plan.has_schedule:
            key = tuple(float(env[name]) for name in self.plan.schedule_dependencies)
            if self.schedule_key != key:
                # Only an open-ended repeat needs the horizon; other models
                # keep their full, horizon-independent schedule.
                horizon = (
                    float(self.times[-1])
                    if has_open_ended_forcing(self.plan.model)
                    else math.inf
                )
                resolved = _resolve_event_schedule(
                    self.plan.model,
                    self.native.plan,
                    env,
                    dose_events=self.dose_events,
                    horizon=horizon,
                )
                self.schedule = resolved[1:]
                if self.native.forward_sensitivities:
                    tangents = _schedule_time_tangents(
                        self.plan.model,
                        env,
                        self.native.sensitivity_parameter_ids,
                        resolved[1],
                        resolved[3],
                        horizon,
                    )
                    jump_time_tangents, value_tangents = _event_jump_tangents(
                        self.plan.model,
                        self.native.plan,
                        env,
                        self.native.sensitivity_parameter_ids,
                        resolved[0],
                        resolved[1],
                        resolved[3],
                        self.dose_events,
                    )
                    self.schedule = (*self.schedule, tangents + jump_time_tangents)
                    if value_tangents is not None:
                        self.schedule = (*self.schedule, value_tangents)
                self.schedule_key = key
                self.schedule_resolutions += 1
        self.native._reinitialize_prepared(
            self.parameters, self.initial, self.schedule, self.error
        )

    def solve(self, overrides: Mapping[str, float]) -> np.ndarray:
        self._prepare(overrides)
        self.native._solve_into(self.times, self.outputs, self.error)
        return self.outputs.copy()

    def solve_with_sensitivities(self, overrides: Mapping[str, float]) -> Any:
        """Solve the same prepared group regime with selected LSODA tangents."""
        if not self.native.forward_sensitivities:
            raise ValueError("native workspace requires forward sensitivities")
        self._prepare(overrides)
        return self.native.solve_with_sensitivities(self.times)
