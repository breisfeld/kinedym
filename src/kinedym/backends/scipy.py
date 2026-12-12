from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, cast

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.integrate import BDF, DOP853, LSODA, RK23, RK45, OdeSolver, Radau, solve_ivp

from kinedym.backends._schedule import (
    REPEAT_UNTIL_EPSILON,
    ROOT_LOCALIZATION_EPSILON,
    SOLVER_ATOL,
    SOLVER_RTOL,
    TICK_COINCIDENCE_FRACTION,
    TIME_TOLERANCE,
    WINDOW_COINCIDENCE_FRACTION,
    align_event_checkpoints,
    apply_event_operation,
    discrete_tick_due,
    ordered_event_jumps,
    repeat_until_count,
    root_time_tolerance,
    time_eq,
    time_lt,
    validate_observation_times,
    validate_schedule_times,
)
from kinedym.backends.dense_trajectory import (
    DenseCapture,
    DenseOutputOptions,
    DenseTrajectory,
    validate_dense_model,
)
from kinedym.backends.errors import IntegrationError, last_finite_state
from kinedym.backends.root_event_diagnostics import (
    RootEventDiagnostics,
    RootEventOccurrence,
    diagnose_root_events,
)
from kinedym.backends.scipy_controls import (
    MIN_STEP_UNAVAILABLE,
    generated_min_step_probe,
    scipy_lsoda_min_step_available,
    vectorized_model_issue,
)
from kinedym.backends.solver_options import SCIPY_METHODS as SCIPY_METHODS
from kinedym.backends.solver_options import ScipySolverOptions as ScipySolverOptions
from kinedym.expression_eval import eval_expression as eval_expression
from kinedym.expression_eval import parameter_environment as parameter_environment
from kinedym.expression_format import expression_label
from kinedym.forcing import (
    FORCING_NAMES,
    FORCING_TIMING_FIELDS,
    PIECEWISE_GATE,
    forcing_calls,
    forcing_discontinuities,
    static_schedule_declarations,
)
from kinedym.instrumentation import record_solve_ivp_result, record_solve_model_call
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    EventIR,
    EventOperation,
    EventScheduleType,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    RootDirection,
    RootEventIR,
    StringIR,
    UnaryOperator,
    UnaryOpIR,
)
from kinedym.math_builtins import MATH_BUILTINS
from kinedym.parameter_binding import bind_parameter_overrides
from kinedym.provenance import RunMetadata, build_run_metadata, json_ready, model_sha256
from kinedym.results import GeneratedFile, GeneratedProject
from kinedym.stochastic_outputs import (
    commit_outputs,
    has_random_outputs,
    output_context,
    validate_output_dependencies,
)

_MATH_NUMPY_NAME: dict[str, str] = {
    "normal_random": "normal_random",
    "uniform_random": "uniform_random",
    "exp": "np.exp",
    "log": "np.log",
    "log10": "np.log10",
    "log2": "np.log2",
    "expm1": "np.expm1",
    "log1p": "np.log1p",
    "sin": "np.sin",
    "cos": "np.cos",
    "tan": "np.tan",
    "asin": "np.arcsin",
    "acos": "np.arccos",
    "atan": "np.arctan",
    "sinh": "np.sinh",
    "cosh": "np.cosh",
    "tanh": "np.tanh",
    "normal_cdf": "ndtr",
    "sqrt": "np.sqrt",
    "abs": "np.abs",
    "floor": "np.floor",
    "ceil": "np.ceil",
    "atan2": "np.arctan2",
    "hypot": "np.hypot",
    "mod": "np.mod",
}

# Comparison operators whose `.value` is already a valid Python operator
# (`<`, `<=`, `>`, `>=`, `==`, `!=`); they lower to `1.0 if a <op> b else 0.0`.
_COMPARISON_OPERATORS = frozenset(
    {
        BinaryOperator.LESS,
        BinaryOperator.LESS_EQUAL,
        BinaryOperator.GREATER,
        BinaryOperator.GREATER_EQUAL,
        BinaryOperator.EQUAL,
        BinaryOperator.NOT_EQUAL,
    }
)


@dataclass(frozen=True, slots=True)
class ScipySolution:
    times: np.ndarray
    values: np.ndarray
    state_names: tuple[str, ...]
    run_metadata: RunMetadata | None = None
    root_events: tuple[RootEventOccurrence, ...] = ()
    trajectory: DenseTrajectory | None = None
    parameter_values: tuple[tuple[str, float], ...] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def root_event_diagnostics(self) -> RootEventDiagnostics:
        """Summaries of this prediction's event sequence and root spacing."""
        return diagnose_root_events(self.root_events)

    @property
    def event_signature(self) -> tuple[str, ...]:
        """Names of root events in the order their resets were applied."""
        return self.root_event_diagnostics.event_signature

    @property
    def closest_competing_event_gap(self) -> tuple[float, str, str] | None:
        """Smallest time gap between adjacent occurrences of different roots."""
        return self.root_event_diagnostics.closest_competing_event_gap

    def is_near_event_order_boundary(self, tolerance: float) -> bool:
        """Whether competing roots occur within a caller-selected time gap."""
        return self.root_event_diagnostics.is_near_event_order_boundary(tolerance)

    def to_json(self) -> dict[str, object]:
        return {
            "times": json_ready(self.times),
            "values": json_ready(self.values),
            "state_names": list(self.state_names),
            "root_events": [
                {"time": event.time, "name": event.name} for event in self.root_events
            ],
            "run_metadata": (
                None if self.run_metadata is None else self.run_metadata.to_json()
            ),
        }


GENERATED_SCIPY_SCHEMA = "kinedym.scipy-generated/v1"
#: `ScipySolverOptions.method` is a plain `str`, validated against
#: `SCIPY_METHODS` at runtime in `__post_init__` -- scipy's own typed
#: `solve_ivp` stub wants the narrower `Literal` scipy.py actually accepts,
#: which mypy cannot infer from a runtime check. `cast` to this at each
#: `solve_ivp(method=..., ...)` call site rather than widening the
#: dataclass field itself, which would cascade a `Literal` requirement to
#: every caller that currently constructs one from a plain `str`.
ScipyIntegratorMethod = Literal["LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF"]


def _guard_crosses(before: float, after: float, direction: RootDirection) -> bool:
    """Check for a directional sign change inside a root-time bracket."""
    return (
        direction is not RootDirection.FALLING
        and before <= 0.0 <= after
        and before < after
    ) or (
        direction is not RootDirection.RISING
        and after <= 0.0 <= before
        and after < before
    )


def scipy_solve_ivp_options(
    options: ScipySolverOptions,
    state_names: Sequence[str],
    *,
    model: ModelIR | None = None,
) -> dict[str, Any]:
    """Lower validated solver settings for one state-vector layout."""
    state_count = len(state_names)
    if options.vectorized:
        if model is None:
            raise ValueError("vectorized RHS requires a checked model")
        issue = vectorized_model_issue(model)
        if issue is not None:
            raise ValueError(issue)
    if options.min_step > 0:
        if not state_names or (model is not None and model.discrete_system is not None):
            raise ValueError("positive min_step requires continuous ODE states")
        if not scipy_lsoda_min_step_available():
            raise ValueError(MIN_STEP_UNAVAILABLE)
    if isinstance(options.atol, Mapping):
        supplied = set(options.atol)
        expected = set(state_names)
        if supplied != expected:
            missing = sorted(expected - supplied)
            unknown = sorted(supplied - expected)
            raise ValueError(
                f"solver atol state names must match the model: "
                f"missing={missing!r}, unknown={unknown!r}"
            )
        atol: float | np.ndarray = np.asarray(
            [options.atol[name] for name in state_names], dtype=float
        )
    else:
        values = np.asarray(options.atol, dtype=float)
        if values.ndim == 0:
            atol = float(values)
        elif values.ndim == 1 and len(values) == state_count:
            atol = values
        else:
            raise ValueError(
                f"solver atol must be scalar or have {state_count} state values"
            )
    result: dict[str, Any] = {
        "method": cast(ScipyIntegratorMethod, options.method),
        "rtol": options.rtol,
        "atol": atol,
        "max_step": options.max_step,
    }
    if options.first_step is not None:
        result["first_step"] = options.first_step
    if options.jac is not None:
        if not callable(options.jac) and np.shape(options.jac) != (
            state_count,
            state_count,
        ):
            raise ValueError("solver jac must match the state-vector shape")
        result["jac"] = options.jac
    sparsity = options.jac_sparsity
    if isinstance(sparsity, str):
        if sparsity != "auto":
            raise ValueError(f"unknown solver jac_sparsity {sparsity!r}")
        if model is None:
            raise ValueError("automatic jac_sparsity requires a model")
        sparsity = derive_jac_sparsity(model)
    if sparsity is not None:
        if sparsity.shape != (state_count, state_count):
            raise ValueError("solver jac_sparsity must match the state-vector shape")
        result["jac_sparsity"] = sparsity
    if options.lband is not None:
        result["lband"] = options.lband
        result["uband"] = options.uband
    if options.vectorized:
        result["vectorized"] = True
    if options.min_step > 0:
        result["min_step"] = options.min_step
    return result


def derive_jac_sparsity(model: ModelIR) -> np.ndarray:
    """Conservative state dependency pattern for an event-free RHS."""
    from kinedym.checker.dependencies import expression_dependencies

    names = state_vector_order(model)
    index = {name: position for position, name in enumerate(names)}
    full = np.ones((len(names), len(names)), dtype=bool)
    if model.events or model.root_events:
        return full
    parameters = {parameter.name for parameter in model.parameters}
    derived = {
        item.name: expression_dependencies(item.expression)
        for item in model.derived_values
    }
    pattern = np.zeros((len(names), len(names)), dtype=bool)
    for equation in model.equations:
        row = index.get(equation.target)
        if row is None:
            return full
        pending = [
            dependency
            for term in equation.terms
            for dependency in expression_dependencies(term)
        ]
        expanded: set[str] = set()
        while pending:
            dependency = pending.pop()
            if dependency in index:
                pattern[row, index[dependency]] = True
            elif dependency in derived:
                if dependency not in expanded:
                    expanded.add(dependency)
                    pending.extend(derived[dependency])
            elif dependency not in parameters and dependency != "time":
                return full
    return pattern


def _segment_ivp_options(
    ivp_kwargs: Mapping[str, Any],
    start: float,
    stop: float,
    state: np.ndarray,
    *,
    backend: str = "scipy",
) -> dict[str, Any]:
    """Keep an explicit first step within a segmented solve interval."""
    result = dict(ivp_kwargs)
    minimum = result.get("min_step", 0.0)
    if minimum and time_lt(stop - start, minimum):
        raise IntegrationError(
            "min_step exceeds the hard integration interval",
            backend=backend,
            method="LSODA",
            interval=(start, stop),
            last_finite_state=last_finite_state(state),
            status="min_step_interval",
        )
    if "first_step" in result:
        result["first_step"] = min(result["first_step"], stop - start)
    method = result.get("method")
    if method in ("RK23", "RK45", "DOP853"):
        result["method"] = _SCIPY_STEPPERS[method]
    return result


DEFAULT_SCIPY_SOLVER_OPTIONS = ScipySolverOptions()


@dataclass(frozen=True, slots=True)
class StateVectorLayout:
    names: tuple[str, ...]
    index_by_name: dict[str, int]


def state_vector_order(model: ModelIR) -> tuple[str, ...]:
    return tuple(state.name for state in model.states)


def scipy_integrator(model: ModelIR, options: ScipySolverOptions) -> str:
    if not model.states:
        return "stateless"
    if model.discrete_system is not None:
        return "discrete"
    return "euler" if options.fixed_step is not None else options.method


def state_vector_layout(model: ModelIR) -> StateVectorLayout:
    names = state_vector_order(model)
    return StateVectorLayout(
        names=names,
        index_by_name={name: index for index, name in enumerate(names)},
    )


def initial_conditions(
    model: ModelIR,
    parameters: Mapping[str, float] | None = None,
) -> np.ndarray:
    env = parameter_environment(model, parameters or {})
    return np.asarray([eval_expression(state.initial, env) for state in model.states])


def checked_solver_rhs(
    model: ModelIR,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    backend: str,
    method: str,
) -> Callable[[float, np.ndarray], np.ndarray]:
    names = state_vector_order(model)
    source_spans = {equation.target: equation.span for equation in model.equations}

    def checked(time: float, values: np.ndarray) -> np.ndarray:
        try:
            derivatives = rhs(time, values)
        except ArithmeticError as error:
            raise IntegrationError(
                f"derivative evaluation failed at time {time!r}. {error}",
                backend=backend,
                method=method,
                interval=(time, time),
                last_finite_state=last_finite_state(values.T),
                status="non_finite_derivative",
                time=time,
            ) from error
        finite = np.isfinite(derivatives)
        if not finite.all():
            state = names[int(np.argwhere(~finite)[0, 0])]
            raise IntegrationError(
                f"non-finite derivative for state {state!r} at time {time!r}",
                backend=backend,
                method=method,
                interval=(time, time),
                last_finite_state=last_finite_state(values.T),
                status="non_finite_derivative",
                time=time,
                state_name=state,
                source_span=source_spans.get(state),
            )
        return derivatives

    return checked


def solve_model(
    model: ModelIR,
    times: Sequence[float],
    parameters: Mapping[str, float] | None = None,
    *,
    solver_options: ScipySolverOptions | None = None,
    dense_output: DenseOutputOptions | None = None,
) -> ScipySolution:
    validate_output_dependencies(model)
    record_solve_model_call()
    options = solver_options or DEFAULT_SCIPY_SOLVER_OPTIONS
    if dense_output is not None:
        if not isinstance(dense_output, DenseOutputOptions):
            raise TypeError("dense_output must be DenseOutputOptions or None")
        validate_dense_model(model, fixed_step=options.fixed_step)
    if len(times) == 0:
        raise ValueError("at least one observation time is required")
    if len(times) == 1:
        if not np.isfinite(times[0]) or times[0] < 0:
            raise ValueError("observation time must be finite and nonnegative")
    else:
        validate_observation_times(times)
    if times[0] > 0:
        full = solve_model(
            model,
            (0.0, *times),
            parameters,
            solver_options=options,
            dense_output=dense_output,
        )
        return replace(full, times=full.times[1:], values=full.values[1:])
    if model.root_events and np.isinf(options.max_step):
        raise ValueError(
            "root-event models require finite max_step to resolve the fastest "
            "expected guard variation"
        )
    parameter_env = parameter_environment(model, parameters or {})
    state_names = state_vector_order(model)
    ivp_kwargs = scipy_solve_ivp_options(options, state_names, model=model)
    integrator = scipy_integrator(model, options)
    run_metadata = build_run_metadata(
        model, solver="scipy", integrator=integrator, solver_options=options
    )
    if dense_output is not None:
        run_metadata = replace(
            run_metadata,
            solver_options=(
                *run_metadata.solver_options,
                ("dense_output", True),
                ("dense_max_steps", dense_output.max_steps),
            ),
        )
    if not state_names:
        return _checked_solution(
            times=np.asarray(times, dtype=float),
            values=np.empty((len(times), 0), dtype=float),
            state_names=(),
            run_metadata=run_metadata,
            options=options,
            parameter_values=parameter_env,
        )
    initial = np.asarray(
        [eval_expression(state.initial, parameter_env) for state in model.states]
    )
    if not np.all(np.isfinite(initial)):
        raise IntegrationError(
            "initial state contains non-finite values (NaN/Inf)",
            backend="scipy",
            method=integrator,
            interval=(float(times[0]), float(times[0])),
            last_finite_state=None,
            status="non_finite_state",
        )
    if model.discrete_system is not None:
        values = _solve_discrete_model(model, times, initial, parameter_env)
        return _checked_solution(
            times=np.asarray(times, dtype=float),
            values=values,
            state_names=state_names,
            run_metadata=run_metadata,
            options=options,
            parameter_values=parameter_env,
        )
    event_times = _scheduled_bolus_events(model, parameter_env, state_names)
    # Built once and reused, not rebuilt on every RHS call (potentially
    # thousands of times per solve, as the LSODA solver adapts its step
    # size) -- state_names is fixed for the whole solve.
    state_index = {name: index for index, name in enumerate(state_names)}

    def rhs(time: float, values: np.ndarray) -> np.ndarray:
        env = dict(parameter_env)
        env["time"] = time
        env.update(dict(zip(state_names, values, strict=True)))
        evaluate_derived(model, env)
        derivatives = np.zeros(len(state_names), dtype=float)
        for equation in model.equations:
            target_index = state_index[equation.target]
            derivatives[target_index] += sum(
                eval_expression(term, env) for term in equation.terms
            )
        return derivatives

    solver_rhs: Callable[[float, np.ndarray], np.ndarray] = rhs
    if options.vectorized:
        from kinedym.backends.numeric_plan import build_numeric_plan
        from kinedym.backends.numeric_rhs import compile_numeric_rhs

        # Parameter expressions have already run through the scalar binder.
        # Bake their resolved values so only the RHS needs array semantics.
        bound_model = replace(
            model,
            parameters=tuple(
                replace(parameter, expression=NumberIR(parameter_env[parameter.name]))
                for parameter in model.parameters
            ),
        )
        solver_rhs = compile_numeric_rhs(
            bound_model, build_numeric_plan(bound_model)
        ).rhs

    solver_rhs = checked_solver_rhs(model, solver_rhs, "scipy", integrator)
    t_eval = np.asarray(times, dtype=float)
    checkpoints, jumps_by_time = _build_schedule(event_times)
    forcing_checkpoints = forcing_discontinuities(
        model, parameter_env, float(t_eval[-1]), eval_expression
    )
    checkpoints = align_event_checkpoints(
        (*checkpoints, *forcing_checkpoints), jumps_by_time
    )
    if model.root_events:
        capture = (
            DenseCapture(
                float(t_eval[0]),
                initial,
                dense_output,
                backend="scipy",
                method=options.method,
            )
            if dense_output is not None
            else None
        )
        root_times, values, root_events = _solve_root_events(
            model,
            solver_rhs,
            initial,
            t_eval,
            parameter_env,
            state_names,
            options,
            ivp_kwargs,
            checkpoints,
            jumps_by_time,
            capture=capture,
        )
        return _checked_solution(
            times=root_times,
            values=values,
            state_names=state_names,
            run_metadata=run_metadata,
            options=options,
            parameter_values=parameter_env,
            root_events=root_events,
            trajectory=capture.finish(state_names) if capture is not None else None,
        )
    if dense_output is not None:
        trajectory = _solve_dense_model(
            solver_rhs,
            initial,
            t_eval,
            state_names,
            options,
            dense_output,
            model=model,
            backend="scipy",
            checkpoints=checkpoints,
            jumps_by_time=jumps_by_time,
        )
        return _checked_solution(
            times=t_eval,
            values=trajectory._sample_observations(t_eval),
            state_names=state_names,
            run_metadata=run_metadata,
            options=options,
            parameter_values=parameter_env,
            trajectory=trajectory,
        )
    if len(t_eval) == 1:
        values = initial[None, :].copy()
        for target_index, operation, value in jumps_by_time.get(float(t_eval[0]), ()):
            values[0, target_index] = apply_event_operation(
                values[0, target_index], operation, value
            )
    elif checkpoints:
        values = _solve_segmented(
            solver_rhs, initial, t_eval, checkpoints, jumps_by_time, options, ivp_kwargs
        )
    elif options.fixed_step is not None:
        values = _solve_euler(solver_rhs, initial, t_eval, options.fixed_step)
    else:
        result = solve_ivp(
            solver_rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            initial,
            t_eval=t_eval,
            **_segment_ivp_options(
                ivp_kwargs, float(t_eval[0]), float(t_eval[-1]), initial
            ),
        )
        record_solve_ivp_result(result)
        if not result.success:
            raise IntegrationError(
                result.message,
                backend="scipy",
                method=options.method,
                interval=(float(t_eval[0]), float(t_eval[-1])),
                last_finite_state=last_finite_state(np.asarray(result.y).T),
                status=result.status,
            )
        values = np.asarray(result.y).T
    return _checked_solution(
        times=t_eval,
        values=values,
        state_names=state_names,
        run_metadata=run_metadata,
        options=options,
        parameter_values=parameter_env,
    )


def _checked_solution(
    *,
    times: np.ndarray,
    values: np.ndarray,
    state_names: tuple[str, ...],
    run_metadata: RunMetadata,
    options: ScipySolverOptions,
    parameter_values: dict[str, float],
    root_events: tuple[RootEventOccurrence, ...] = (),
    trajectory: DenseTrajectory | None = None,
) -> ScipySolution:
    """Apply the same finite-state contract to every solve branch."""
    if not np.all(np.isfinite(values)):
        raise IntegrationError(
            "ODE integration produced non-finite values (NaN/Inf)",
            backend="scipy",
            method=run_metadata.integrator,
            interval=(float(times[0]), float(times[-1])),
            last_finite_state=last_finite_state(values),
            status="non_finite_state",
        )
    return ScipySolution(
        times,
        values,
        state_names,
        run_metadata,
        root_events,
        trajectory,
        tuple(parameter_values.items()),
    )


def _guard_explicit_rk(
    stepper: type[OdeSolver[np.float64]],
) -> type[OdeSolver[np.float64]]:
    """Allow SciPy's explicit RK controller to reject an invalid trial stage."""

    def step(solver: OdeSolver[np.float64]) -> str | None:
        evaluate = solver.fun
        failure: IntegrationError | None = None

        def trial(time: float, values: NDArray[np.float64]) -> NDArray[np.float64]:
            nonlocal failure
            try:
                return evaluate(time, values)
            except IntegrationError as error:
                if error.status != "non_finite_derivative":
                    raise
                if failure is None:
                    failure = error
                return np.full_like(values, np.nan)

        solver.fun = trial
        try:
            message = stepper.step(solver)
        finally:
            solver.fun = evaluate
        if solver.status == "failed" and failure is not None:
            failure.last_finite_state = last_finite_state(solver.y)
            raise failure
        return message

    return type(f"Guarded{stepper.__name__}", (stepper,), {"step": step})


# The public solver classes use the same per-method settings as solve_ivp.
# Capture intercepts each step to enforce the retention budget.
_SCIPY_STEPPERS: dict[str, type[OdeSolver[np.float64]]] = {
    "LSODA": LSODA,
    "RK23": _guard_explicit_rk(RK23),
    "RK45": _guard_explicit_rk(RK45),
    "DOP853": _guard_explicit_rk(DOP853),
    "Radau": Radau,
    "BDF": BDF,
}


def _solve_dense_model(
    rhs: Callable[[float, NDArray[np.float64]], NDArray[np.float64]],
    initial: NDArray[np.float64],
    times: NDArray[np.float64],
    state_names: tuple[str, ...],
    options: ScipySolverOptions,
    dense_output: DenseOutputOptions,
    *,
    model: ModelIR,
    backend: str,
    checkpoints: tuple[float, ...] = (),
    jumps_by_time: Mapping[float, tuple[tuple[int, EventOperation, float], ...]]
    | None = None,
) -> DenseTrajectory:
    start, end = float(times[0]), float(times[-1])
    if not np.isfinite(initial).all():
        raise IntegrationError(
            "initial state contains non-finite values (NaN/Inf)",
            backend=backend,
            method=options.method,
            interval=(start, start),
            status="non_finite_state",
        )
    capture = DenseCapture(
        start, initial, dense_output, backend=backend, method=options.method
    )
    ivp_kwargs = scipy_solve_ivp_options(options, state_names, model=model)
    jumps = jumps_by_time or {}
    # Align nominally equal endpoints to avoid a near-zero restart while
    # keeping the query interval equal to the requested horizon.
    scheduled_stops: tuple[float, ...]
    if start == end:
        scheduled_stops = (start,)
    else:
        scheduled_stops = tuple(
            stop
            for stop in checkpoints
            if not time_lt(stop, start) and not time_lt(end, stop)
        )
    stops: dict[float, list[tuple[int, EventOperation, float]]] = {}
    for scheduled in scheduled_stops:
        stop = scheduled
        if start < scheduled and time_eq(scheduled, end):
            stop = end
        elif time_eq(scheduled, start):
            stop = start
        # Input checkpoints have already been aligned to nearby resets.
        # Coalesce the remaining nominally equal input-only checkpoints.
        if stop not in (start, end) and not jumps.get(scheduled) and stops:
            previous = next(reversed(stops))
            if time_eq(stop, previous):
                continue
        stops.setdefault(stop, []).extend(jumps.get(scheduled, ()))
    stops.setdefault(end, [])
    current_time, current = start, initial
    for stop, operations in stops.items():
        if current_time < stop:
            kwargs = _segment_ivp_options(
                ivp_kwargs, current_time, stop, current, backend=backend
            )
            kwargs.pop("method")
            solver = _SCIPY_STEPPERS[options.method](
                rhs, current_time, current, stop, **kwargs
            )
            current = capture.integrate(solver)
            current_time = stop
        if operations:
            updated = current.copy()
            for target_index, operation, value in operations:
                updated[target_index] = apply_event_operation(
                    updated[target_index], operation, value
                )
            capture.record_jump(stop, current, updated)
            current = updated
    return capture.finish(state_names)


def _validate_trajectory_model(model: ModelIR, solution: ScipySolution) -> None:
    if solution.state_names != state_vector_order(model):
        raise ValueError("trajectory state order differs from the model")
    if (
        solution.run_metadata is not None
        and solution.run_metadata.model_sha256 != model_sha256(model)
    ):
        raise ValueError("trajectory was solved with a different model")


def solution_parameter_environment(
    model: ModelIR,
    solution: ScipySolution,
    parameters: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Resolve a trajectory's parameter binding and check explicit assertions."""
    _validate_trajectory_model(model, solution)
    if solution.parameter_values is None:
        return parameter_environment(model, parameters or {})
    recorded = dict(solution.parameter_values)
    if set(recorded) != {parameter.name for parameter in model.parameters}:
        raise ValueError("trajectory parameter names differ from the model")
    checked = bind_parameter_overrides(model, parameters or {})
    if any(recorded[name] != value for name, value in checked.items()):
        raise ValueError(
            "parameters differ from the trajectory's recorded bindings. "
            "To use different parameters, omit solution and solve again."
        )
    return recorded


def evaluate_outputs(
    model: ModelIR,
    solution: ScipySolution,
    parameters: Mapping[str, float] | None = None,
    *,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Read a solved trajectory with its recorded parameter values."""
    environment = solution_parameter_environment(model, solution, parameters)
    return _evaluate_output_rows(model, solution, environment, seed)


def evaluate_counterfactual_outputs(
    model: ModelIR,
    solution: ScipySolution,
    parameters: Mapping[str, float],
    *,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Read fixed states with model defaults and the supplied overrides."""
    _validate_trajectory_model(model, solution)
    environment = parameter_environment(model, parameters)
    return _evaluate_output_rows(model, solution, environment, seed)


def _evaluate_output_rows(
    model: ModelIR,
    solution: ScipySolution,
    parameter_env: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    validate_output_dependencies(model)
    expressions = {
        output.name or expression_label(expression): expression
        for output in model.outputs
        for expression in output.expressions
    }
    output_values: dict[str, list[float]] = {label: [] for label in expressions}
    with output_context(seed):
        for time, values in zip(solution.times, solution.values, strict=True):
            env = dict(parameter_env)
            env["time"] = float(time)
            env.update(dict(zip(solution.state_names, values, strict=True)))
            evaluate_derived(model, env)
            for label, expression in expressions.items():
                with np.errstate(all="raise"):
                    value = float(eval_expression(expression, env))
                if not np.isfinite(value):
                    raise ValueError(f"output {label!r} is non-finite at time {time}")
                output_values[label].append(value)
            commit_outputs(env)
    return {
        name: np.asarray(values, dtype=float) for name, values in output_values.items()
    }


def generate_project(model: ModelIR) -> GeneratedProject:
    filename = f"{_module_name(model.name)}_scipy.py"
    return GeneratedProject(
        files=(GeneratedFile(path=filename, content=generate_module(model)),)
    )


def generate_module(model: ModelIR) -> str:
    validate_output_dependencies(model)
    if any(event.dose_import is not None for event in model.events):
        raise NotImplementedError(
            "generated SciPy modules have no dataset/group context and cannot "
            "resolve at = import(...) events; use the hierarchical "
            "native/compiled-target route instead"
        )
    state_names = state_vector_order(model)
    parameter_names = tuple(parameter.name for parameter in model.parameters)
    output_names = tuple(
        dict.fromkeys(
            output.name or expression_label(expression)
            for output in model.outputs
            for expression in output.expressions
        )
    )
    equation_locations = {
        equation.target: (
            equation.span.filename,
            equation.span.start.line,
            equation.span.start.column,
        )
        for equation in model.equations
        if equation.span is not None
    }
    root_definitions = tuple(
        (event.name, event.direction.value, event.terminal)
        for event in model.root_events
    )
    try:
        generator_version = version("kinedym")
    except PackageNotFoundError:
        generator_version = "unavailable"
    runtime_series = (
        sys.version_info[:2],
        tuple(int(part) for part in np.__version__.split(".")[:2]),
        tuple(int(part) for part in scipy.__version__.split(".")[:2]),
    )
    lines = [
        "from __future__ import annotations",
        "",
        "import math",
        "import sys",
        "from collections.abc import Mapping",
        "from difflib import get_close_matches",
        "from types import SimpleNamespace",
        "",
        "import numpy as np",
        "import scipy",
        "from scipy.integrate import solve_ivp",
        "from scipy.special import ndtr",
        *(
            [
                "from kinedym.stochastic_outputs import ("
                "normal_random, uniform_random, previous_output, "
                "output_context, commit_outputs)"
            ]
            if has_random_outputs(model)
            else []
        ),
        "",
        f"MODEL_NAME = {model.name!r}",
        f"MODEL_SHA256 = {model_sha256(model)!r}",
        f"GENERATED_MODULE_SCHEMA = {GENERATED_SCIPY_SCHEMA!r}",
        f"GENERATED_WITH_KINEDYM = {generator_version!r}",
        f"GENERATED_RUNTIME_SERIES = {runtime_series!r}",
        f"STATE_NAMES = {state_names!r}",
        f"AUTO_JAC_SPARSITY = np.asarray({derive_jac_sparsity(model).tolist()!r}, dtype=bool).reshape(({len(state_names)}, {len(state_names)}))",  # noqa: E501
        f"PARAMETER_NAMES = {parameter_names!r}",
        f"OUTPUT_NAMES = {output_names!r}",
        f"_EQUATION_LOCATIONS = {equation_locations!r}",
        f"ROOT_EVENTS = {root_definitions!r}",
        f"_HAS_RANDOM_OUTPUTS = {has_random_outputs(model)!r}",
        f"_VECTORIZED_MODEL_ISSUE = {vectorized_model_issue(model)!r}",
        "STATE_INDEX = {name: index for index, name in enumerate(STATE_NAMES)}",
        "",
        "def _check_generated_runtime():",
        "    actual = (",
        "        sys.version_info[:2],",
        "        tuple(int(part) for part in np.__version__.split('.')[:2]),",
        "        tuple(int(part) for part in scipy.__version__.split('.')[:2]),",
        "    )",
        "    if actual != GENERATED_RUNTIME_SERIES:",
        "        raise RuntimeError(",
        "            'generated SciPy module runtime version differs; '",
        "            'regenerate from the model'",
        "        )",
        "",
        "class IntegrationError(RuntimeError):",
        "    def __init__(self, message, *, method, interval, values, status,",
        "                 time=None, state_name=None):",
        "        super().__init__(message)",
        "        self.backend = 'scipy'",
        "        self.method = method",
        "        self.interval = interval",
        "        rows = np.asarray(values, dtype=float).T",
        "        finite = (",
        "            rows[np.all(np.isfinite(rows), axis=1)]",
        "            if rows.ndim == 2 else []",
        "        )",
        "        self.last_finite_state = (",
        "            tuple(map(float, finite[-1])) if len(finite) else None",
        "        )",
        "        self.status = status",
        "        self.time = time",
        "        self.state_name = state_name",
        "        self.source_span = _EQUATION_LOCATIONS.get(state_name)",
        f"SCIPY_METHODS = frozenset({tuple(sorted(SCIPY_METHODS))!r})",
        "",
        *generated_min_step_probe(),
        *_generated_forcing_helpers(),
        *_generated_forcing_checkpoint_helpers(model),
        "def _parameter_environment(overrides=None):",
        "    overrides = {} if overrides is None else overrides",
        "    unknown = [name for name in overrides if name not in PARAMETER_NAMES]",
        "    if unknown:",
        "        name = unknown[0]",
        "        suggestion = get_close_matches(str(name), PARAMETER_NAMES, n=1)",
        "        hint = f'; did you mean {suggestion[0]!r}?' if suggestion else ''",
        "        raise ValueError(f'unknown model parameter {name!r}{hint}')",
        "    checked = {}",
        "    for name, value in overrides.items():",
        "        if np.shape(value) != ():",
        "            raise ValueError(f'model parameter {name!r} must be scalar')",
        "        try:",
        "            scalar = float(value)",
        "        except (TypeError, ValueError, OverflowError) as error:",
        "            raise ValueError(f'model parameter {name!r} must be a finite scalar') from error",  # noqa: E501
        "        if not math.isfinite(scalar):",
        "            raise ValueError(f'model parameter {name!r} must be finite')",
        "        checked[name] = scalar",
        "    env = {}",
    ]
    for parameter in model.parameters:
        lines.extend(
            [
                f"    if {parameter.name!r} in checked:",
                f"        env[{parameter.name!r}] = checked[{parameter.name!r}]",
                "    else:",
                f"        env[{parameter.name!r}] = "
                f"{_expression_python(parameter.expression)}",
            ]
        )
    lines.extend(
        [
            "    return env",
            "",
            "PARAMETERS = _parameter_environment()",
            "",
            "def initial_conditions(parameters=None):",
            "    env = _parameter_environment(parameters)",
            "    return np.asarray([",
        ]
    )
    for state in model.states:
        lines.append(f"        {_expression_python(state.initial)},")
    lines.extend(
        [
            "    ], dtype=float)",
            "",
            "def rhs(time, values, parameters=None):",
            "    env = _parameter_environment(parameters)",
            "    env['time'] = time",
            "    env.update(dict(zip(STATE_NAMES, values, strict=True)))",
        ]
    )
    for derived in model.derived_values:
        lines.append(
            f"    env[{derived.name!r}] = {_expression_python(derived.expression)}"
        )
    lines.append("    derivatives = np.zeros(np.shape(values), dtype=float)")
    for equation in model.equations:
        rhs = " + ".join(_expression_python(term) for term in equation.terms)
        lines.append(f"    derivatives[STATE_INDEX[{equation.target!r}]] = {rhs}")
    lines.extend(
        [
            "    return derivatives",
            "",
            "def outputs(time, values, parameters=None):",
            "    env = _parameter_environment(parameters)",
            "    env['time'] = time",
            "    env.update(dict(zip(STATE_NAMES, values, strict=True)))",
        ]
    )
    for derived in model.derived_values:
        lines.append(
            f"    env[{derived.name!r}] = {_expression_python(derived.expression)}"
        )
    lines.append("    result = {")
    for output in model.outputs:
        for expression in output.expressions:
            lines.append(
                f"        {(output.name or _expression_label(expression))!r}: "
                f"{_expression_python(expression)},"
            )
    lines.extend(
        [
            "    }",
            "    if any(not np.isfinite(float(value)) for value in result.values()):",
            "        raise ValueError('non-finite model output')",
            *(["    commit_outputs(env)"] if has_random_outputs(model) else []),
            "    return result",
            "",
            *(
                [
                    "_output_row = outputs",
                    "def outputs(time, values, parameters=None, *, seed=0):",
                    "    with output_context(seed):",
                    "        return _output_row(time, values, parameters)",
                    "",
                ]
                if has_random_outputs(model)
                else ["_output_row = outputs", ""]
            ),
            "def _validate_solution_model(solution):",
            "    if getattr(solution, 'model_sha256', MODEL_SHA256) != MODEL_SHA256:",
            "        raise ValueError('trajectory was solved with a different model')",
            "    if getattr(solution, 'state_names', STATE_NAMES) != STATE_NAMES:",
            "        raise ValueError('trajectory state order differs from the model')",
            "",
            "def _evaluate_rows(solution, parameters, seed):",
            *(["    with output_context(seed):"] if has_random_outputs(model) else []),
            *[
                ("    " if has_random_outputs(model) else "") + line
                for line in (
                    "    rows = [",
                    "        _output_row(t, y, parameters)",
                    "        for t, y in zip(solution.t, solution.y.T, strict=True)",
                    "    ]",
                )
            ],
            "    return {",
            "        name: np.asarray([row[name] for row in rows])",
            "        for name in OUTPUT_NAMES",
            "    }",
            "",
            "def evaluate_outputs(solution, parameters=None, *, seed=0):",
            "    _validate_solution_model(solution)",
            "    binding = getattr(solution, 'parameter_values', None)",
            "    if binding is not None:",
            "        recorded = dict(binding)",
            "        if set(recorded) != set(PARAMETER_NAMES):",
            "            raise ValueError(",
            "                'trajectory parameter names differ from the model')",
            "        asserted = _parameter_environment(",
            "            {**recorded, **(parameters or {})})",
            "        if asserted != recorded:",
            "            raise ValueError(",
            "                'parameters differ from the trajectory binding')",
            "        parameters = recorded",
            "    return _evaluate_rows(solution, parameters, seed)",
            "",
            "def evaluate_counterfactual_outputs(solution, parameters, *, seed=0):",
            "    _validate_solution_model(solution)",
            "    return _evaluate_rows(solution, parameters, seed)",
            "",
            *_generated_event_helpers(model, state_names),
            *_generated_discrete_helpers(model),
            *_generated_root_helpers(model),
            *_generated_dense_helpers(),
            "",
            "def _record_solution_binding(result, environment):",
            "    result.model_sha256 = MODEL_SHA256",
            "    result.state_names = STATE_NAMES",
            "    result.parameter_values = tuple(environment.items())",
            "    return result",
            "",
            "def solve(",
            "    times,",
            "    parameters=None,",
            "    *,",
            "    method='LSODA',",
            f"    rtol={SOLVER_RTOL!r},",
            f"    atol={SOLVER_ATOL!r},",
            "    fixed_step=None,",
            "    max_step=np.inf,",
            "    first_step=None,",
            "    jac=None,",
            "    jac_sparsity=None,",
            "    lband=None,",
            "    uband=None,",
            "    dense_max_steps=None,",
            "    vectorized=False,",
            "    min_step=0.0,",
            "):",
            "    _check_generated_runtime()",
            "    solver_kwargs = _validate_solver_options(",
            "        method, rtol, atol, fixed_step, max_step, first_step,",
            "        jac, jac_sparsity, lband, uband,",
            "        vectorized, min_step,",
            "    )",
            "    if dense_max_steps is not None:",
            "        _validate_dense_capture(dense_max_steps, fixed_step)",
            "    if ROOT_EVENTS:",
            "        if fixed_step is not None:",
            "            raise NotImplementedError(",
            "                'root events require an adaptive SciPy solver'",
            "            )",
            "        if not np.isfinite(max_step):",
            "            raise ValueError('root events require a finite max_step')",
            "    times = np.asarray(times, dtype=float)",
            "    if len(times) < 1:",
            "        raise ValueError('solve requires at least one time point')",
            "    if not np.all(np.isfinite(times)) or times[0] < 0 or np.any(np.diff(times) <= 0):",  # noqa: E501
            "        raise ValueError('observation times must be finite, nonnegative and increasing')",  # noqa: E501
            "    env = _parameter_environment(parameters)",
            "    parameters = env",
            "    if not STATE_NAMES:",
            "        result = SimpleNamespace(",
            "            t=times, y=np.empty((0, len(times))),",
            "            success=True, message='',",
            "        )",
            "        return _record_solution_binding(result, env)",
            "    if times[0] > 0:",
            "        full = solve(",
            "            np.r_[0.0, times], parameters, method=method,",
            "            rtol=rtol, atol=atol, fixed_step=fixed_step,",
            "            max_step=max_step, first_step=first_step, jac=jac,",
            "            jac_sparsity=jac_sparsity, lband=lband, uband=uband,",
            "            dense_max_steps=dense_max_steps,",
            "            vectorized=vectorized, min_step=min_step,",
            "        )",
            "        selected = full.t >= times[0]",
            "        result = SimpleNamespace(",
            "            t=full.t[selected], y=full.y[:, selected],",
            "            success=full.success, message=full.message,",
            "            root_events=getattr(full, 'root_events', ()),",
            "        )",
            "        if dense_max_steps is not None:",
            "            result.trajectory = full.trajectory",
            "        return _record_solution_binding(result, env)",
            "    if _HAS_DISCRETE:",
            "        values = _solve_discrete_model(times, parameters)",
            "        if not np.all(np.isfinite(values)):",
            "            raise IntegrationError('non-finite model state', method='discrete', interval=(float(times[0]), float(times[-1])), values=values.T, status='non_finite_state')",  # noqa: E501
            "        result = SimpleNamespace(",
            "            t=times, y=values.T, success=True, message='',",
            "        )",
            "        return _record_solution_binding(result, env)",
            "    if len(times) == 1 and not ROOT_EVENTS and dense_max_steps is None:",
            "        initial = initial_conditions(parameters)",
            "        bolus_events = _scheduled_bolus_events(env)",
            "        _, jumps_by_time = _build_schedule(bolus_events)",
            "        for target_index, operation, value in jumps_by_time.get(float(times[0]), ()):",  # noqa: E501
            "            initial[target_index] = _apply_event_operation(initial[target_index], operation, value)",  # noqa: E501
            "        if not np.all(np.isfinite(initial)):",
            "            raise IntegrationError('non-finite model state', method='initial', interval=(float(times[0]), float(times[0])), values=initial[:, None], status='non_finite_state')",  # noqa: E501
            (
                "        result = SimpleNamespace(t=times, y=initial[:, None], "
                "success=True, message='')"
            ),
            "        return _record_solution_binding(result, env)",
            "    bolus_events = _scheduled_bolus_events(env)",
            "    def bound_rhs(time, values):",
            "        try:",
            "            derivative = rhs(time, values, parameters)",
            "        except ArithmeticError as error:",
            "            raise IntegrationError(",
            "                f'derivative evaluation failed at time {time!r}. '",
            "                f'{error}',",
            "                method=method, interval=(time, time), values=values,",
            "                status='non_finite_derivative', time=time,",
            "            ) from error",
            "        finite = np.isfinite(derivative)",
            "        if not finite.all():",
            "            state = STATE_NAMES[int(np.argwhere(~finite)[0, 0])]",
            "            raise IntegrationError(",
            "                f'non-finite derivative for state {state!r} '",
            "                f'at time {time!r}',",
            "                method=method, interval=(time, time), values=values,",
            "                status='non_finite_derivative', time=time,",
            "                state_name=state,",
            "            )",
            "        return derivative",
            "    checkpoints, jumps_by_time = _build_schedule(bolus_events)",
            "    checkpoints = _align_event_checkpoints(",
            "        (*checkpoints, *_forcing_checkpoints(env, float(times[-1]))),",
            "        jumps_by_time,",
            "    )",
            "    initial = initial_conditions(parameters)",
            "    capture = None",
            "    if dense_max_steps is not None:",
            "        capture = _DenseCapture(",
            "            float(times[0]), initial, method, dense_max_steps,",
            "        )",
            "    if ROOT_EVENTS:",
            "        result = _solve_roots(",
            "            bound_rhs, initial, times, parameters,",
            "            checkpoints, jumps_by_time, solver_kwargs, capture=capture,",
            "        )",
            "        if capture is not None:",
            "            result.trajectory = capture.finish()",
            "        return _record_solution_binding(result, env)",
            "    if capture is not None:",
            "        result = _solve_dense(",
            "            bound_rhs, initial, times, checkpoints,",
            "            jumps_by_time, solver_kwargs, capture,",
            "        )",
            "        return _record_solution_binding(result, env)",
            "    if checkpoints and min_step:",
            "        result = _solve_bounded_segments(",
            "            bound_rhs, initial, times, checkpoints,",
            "            jumps_by_time, solver_kwargs,",
            "        )",
            "        return _record_solution_binding(result, env)",
            "    if checkpoints:",
            "        values = _solve_segmented(",
            "            bound_rhs,",
            "            initial,",
            "            times,",
            "            checkpoints,",
            "            jumps_by_time,",
            "            solver_kwargs,",
            "            fixed_step,",
            "        )",
            "        if not np.all(np.isfinite(values)):",
            "            raise IntegrationError('non-finite model state', method=method, interval=(float(times[0]), float(times[-1])), values=values.T, status='non_finite_state')",  # noqa: E501
            "        result = SimpleNamespace(",
            "            t=times, y=values.T, success=True, message=''",
            "        )",
            "        return _record_solution_binding(result, env)",
            "    if fixed_step is not None:",
            "        values = _solve_euler(",
            "            bound_rhs,",
            "            initial,",
            "            times,",
            "            solver_kwargs,",
            "            fixed_step,",
            "        )",
            "        if not np.all(np.isfinite(values)):",
            "            raise IntegrationError('non-finite model state', method='euler', interval=(float(times[0]), float(times[-1])), values=values.T, status='non_finite_state')",  # noqa: E501
            "        result = SimpleNamespace(",
            "            t=times, y=values.T, success=True, message=''",
            "        )",
            "        return _record_solution_binding(result, env)",
            "    result = solve_ivp(",
            "        bound_rhs,",
            "        (float(times[0]), float(times[-1])),",
            "        initial,",
            "        t_eval=times,",
            "        **_segment_solver_kwargs(",
            "            solver_kwargs, float(times[0]), float(times[-1]), initial",
            "        ),",
            "    )",
            "    if not result.success:",
            "        raise IntegrationError(result.message, method=method, interval=(float(times[0]), float(times[-1])), values=result.y, status=result.status)",  # noqa: E501
            "    if not np.all(np.isfinite(result.y)):",
            "        raise IntegrationError('non-finite model state', method=method, interval=(float(times[0]), float(times[-1])), values=result.y, status='non_finite_state')",  # noqa: E501
            "    return _record_solution_binding(result, env)",
            "",
        ]
    )
    return "\n".join(lines)


def _generated_dense_helpers() -> list[str]:
    source = r'''
from bisect import bisect_left
from scipy.integrate import BDF, DOP853, LSODA, OdeSolution, RK23, RK45, Radau


def _guard_explicit_rk(stepper):
    def step(solver):
        evaluate = solver.fun
        failure = None

        def trial(time, values):
            nonlocal failure
            try:
                return evaluate(time, values)
            except IntegrationError as error:
                if error.status != "non_finite_derivative":
                    raise
                if failure is None:
                    failure = error
                return np.full_like(values, np.nan)

        solver.fun = trial
        try:
            message = stepper.step(solver)
        finally:
            solver.fun = evaluate
        if solver.status == "failed" and failure is not None:
            failure.last_finite_state = tuple(map(float, solver.y))
            raise failure
        return message

    return type(f"Guarded{stepper.__name__}", (stepper,), {"step": step})


_DENSE_STEPPERS = {
    solver.__name__: solver for solver in (BDF, LSODA, Radau)
}
_DENSE_STEPPERS.update({
    solver.__name__: _guard_explicit_rk(solver) for solver in (DOP853, RK23, RK45)
})


def _validate_dense_capture(max_steps, fixed_step):
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError("dense max_steps must be a positive integer")
    if (
        fixed_step is not None or not STATE_NAMES
        or _HAS_DISCRETE or _HAS_RANDOM_OUTPUTS
    ):
        raise ValueError(
            "dense capture requires an adaptive deterministic model with states "
            "and no stochastic outputs"
        )


class DenseTrajectory:
    """Bounded in-memory state queries over the completed solve."""

    __slots__ = (
        "_interval", "_method", "_max_steps", "_step_count", "_initial",
        "_jumps", "_jump_times", "_solution",
    )
    state_names = STATE_NAMES
    backend = "scipy-generated"

    def __init__(self, capture):
        self._interval = (capture.knots[0], capture.knots[-1])
        self._method = capture.method
        self._max_steps = capture.max_steps
        self._step_count = len(capture.pieces)
        self._initial = capture.initial
        self._jumps = dict(capture.jumps)
        self._jump_times = tuple(self._jumps)
        self._solution = (
            OdeSolution(capture.knots, tuple(capture.pieces))
            if self.step_count else None
        )

    @property
    def interval(self):
        return self._interval

    @property
    def method(self):
        return self._method

    @property
    def max_steps(self):
        return self._max_steps

    @property
    def step_count(self):
        return self._step_count

    def sample(self, times, *, side="post"):
        """Return a fresh (time, state) array, with exact reset-side queries."""
        if side not in {"pre", "post"}:
            raise ValueError("dense query side must be 'pre' or 'post'")
        if np.iscomplexobj(times):
            raise ValueError("dense query times must be real")
        query = np.asarray(times, dtype=float)
        if query.ndim != 1 or not np.isfinite(query).all():
            raise ValueError("dense query times must be a finite one-dimensional grid")
        start, stop = self.interval
        if np.any(query < start) or np.any(query > stop):
            raise ValueError(
                f"dense query outside completed interval [{start}, {stop}]"
            )
        if not len(query):
            return np.empty((0, len(self.state_names)))
        if self._solution is None:
            values = np.broadcast_to(
                self._initial, (len(query), len(self.state_names))
            ).copy()
        else:
            values = self._solution(query).T.copy()
        if self._jumps:
            for row, time in enumerate(query):
                jump = self._jumps.get(time)
                if jump is not None:
                    values[row] = jump[0] if side == "pre" else jump[1]
        if not np.isfinite(values).all():
            raise IntegrationError(
                "dense interpolation produced non-finite state values",
                method=self.method, interval=self.interval, values=values.T,
                status="non_finite_dense_output",
            )
        return values

    def sample_columns(self, times, *, side="post"):
        """Adapt queries to the generated result's (state, time) layout."""
        return self.sample(times, side=side).T.copy()

    def _sample_observations(self, times):
        if not self._jumps:
            return self.sample_columns(times)
        aligned = times.copy()
        for row, time in enumerate(times):
            index = bisect_left(self._jump_times, float(time))
            for jump in self._jump_times[max(0, index - 1):index + 1]:
                if _time_eq(time, jump):
                    aligned[row] = jump
                    break
        return self.sample_columns(aligned)

    def __reduce__(self):
        raise TypeError(
            "dense trajectories are in-memory only; publish authoritative samples "
            "instead of pickling SciPy interpolants"
        )


class _DenseCapture:
    def __init__(self, start, initial, method, max_steps):
        self.method = method
        self.max_steps = max_steps
        self.knots = [start]
        self.pieces = []
        self.jumps = {}
        self.initial = tuple(map(float, initial))
        if not np.isfinite(initial).all():
            raise IntegrationError(
                "non-finite initial state", method=method, interval=(start, start),
                values=initial[:, None], status="non_finite_state",
            )
        stepper = _DENSE_STEPPERS[method]

        def step(solver):
            if solver.t != solver.t_bound and len(self.pieces) == self.max_steps:
                raise IntegrationError(
                    "dense capture step limit exceeded; "
                    "no complete trajectory returned",
                    method=method, interval=(self.knots[0], float(solver.t)),
                    values=solver.y[:, None], status="dense_step_limit",
                )
            before = solver.y
            message = stepper.step(solver)
            failed = solver.status == "failed"
            if failed or not np.isfinite(solver.y).all():
                raise IntegrationError(
                    message or "ODE integration produced a non-finite state",
                    method=method, interval=(self.knots[0], float(solver.t)),
                    values=before[:, None], status=-1 if failed else "non_finite_state",
                )
            return message

        def dense_output(solver):
            piece = stepper.dense_output(solver)
            if piece.t_min < piece.t_max:
                self.pieces.append(piece)
                self.knots.append(float(piece.t_max))
            return piece

        self.stepper = type(
            f"Bounded{method}", (stepper,), {"step": step, "dense_output": dense_output}
        )

    def options(self, solver_kwargs, start, stop, state):
        kwargs = _segment_solver_kwargs(solver_kwargs, start, stop, state)
        kwargs["method"] = self.stepper
        return kwargs

    def complete_root_segment(self, result, times):
        interpolate = result.sol
        # Preserve the usual SciPy BDF/LSODA knot selection for requested rows.
        if self.method in {"BDF", "LSODA"} and times[0] < times[-1]:
            interpolate = OdeSolution(
                times, self.pieces[1 - len(times):], alt_segment=True
            )
        stop = float(times[-1])
        if stop < self.knots[-1]:
            if stop == self.knots[-2]:
                self.pieces.pop()
                self.knots.pop()
            else:
                self.knots[-1] = stop
        return interpolate

    def record_jump(self, time, pre, post):
        before = tuple(map(float, pre))
        if not np.isfinite(post).all():
            raise IntegrationError(
                "event produced a non-finite state",
                method=self.method, interval=(time, time), values=pre[:, None],
                status="non_finite_state",
            )
        if time in self.jumps:
            before = self.jumps[time][0]
        self.jumps[time] = (before, tuple(map(float, post)))

    def finish(self):
        return DenseTrajectory(self)


def _dense_segment(rhs, start, stop, state, solver_kwargs, capture, requested):
    result = solve_ivp(
        rhs, (start, stop), state, t_eval=requested, dense_output=True,
        **capture.options(solver_kwargs, start, stop, state),
    )
    if not result.success:
        raise IntegrationError(
            result.message, method=capture.method, interval=(start, stop),
            values=result.y, status=result.status,
        )
    return result


def _capture_stops(start, end, checkpoints, jumps):
    scheduled_stops = (start,) if start == end else tuple(
        stop for stop in checkpoints
        if not _time_lt(stop, start) and not _time_lt(end, stop)
    )
    stops = {}
    for scheduled in scheduled_stops:
        stop = scheduled
        if start < scheduled and _time_eq(scheduled, end):
            stop = end
        elif _time_eq(scheduled, start):
            stop = start
        if stop not in (start, end) and not jumps.get(scheduled) and stops:
            if _time_eq(stop, next(reversed(stops))):
                continue
        stops.setdefault(stop, []).extend(jumps.get(scheduled, ()))
    stops.setdefault(end, [])
    return stops


def _solve_bounded_segments(rhs, initial, times, checkpoints, jumps, solver_kwargs):
    # Requested reports are soft sampling times within each hard event interval.
    start, end = float(times[0]), float(times[-1])
    current = initial
    row = 0
    output = np.empty((len(initial), len(times)))
    for stop, operations in _capture_stops(start, end, checkpoints, jumps).items():
        if start < stop:
            while row < len(times) and _time_eq(times[row], start):
                output[:, row] = current
                row += 1
            first = row
            while row < len(times) and _time_lt(times[row], stop):
                row += 1
            solved = solve_ivp(
                rhs, (start, stop), current, t_eval=[*times[first:row], stop],
                **_segment_solver_kwargs(solver_kwargs, start, stop, current),
            )
            if not solved.success:
                raise IntegrationError(
                    solved.message, method=solver_kwargs["method"],
                    interval=(start, stop),
                    values=solved.y, status=solved.status,
                )
            output[:, first:row] = solved.y[:, :-1]
            current = solved.y[:, -1].copy()
        for target, operation, value in operations:
            current[target] = _apply_event_operation(current[target], operation, value)
        if not np.isfinite(current).all():
            raise IntegrationError(
                "non-finite model state", method=solver_kwargs["method"],
                interval=(start, stop), values=current[:, None],
                status="non_finite_state",
            )
        while row < len(times) and _time_eq(times[row], stop):
            output[:, row] = current
            row += 1
        start = stop
    return SimpleNamespace(t=times, y=output, success=True, message="")


def _solve_dense(rhs, initial, times, checkpoints, jumps, solver_kwargs, capture):
    start, end = float(times[0]), float(times[-1])
    if start < end and not checkpoints:
        result = _dense_segment(rhs, start, end, initial, solver_kwargs, capture, times)
        result.sol = None
        result.trajectory = capture.finish()
        return result
    current_time, current = start, initial
    for stop, operations in _capture_stops(start, end, checkpoints, jumps).items():
        if current_time < stop:
            segment = _dense_segment(
                rhs, current_time, stop, current, solver_kwargs, capture, [stop],
            )
            current = segment.y[:, -1].copy()
            current_time = stop
        if operations:
            updated = current.copy()
            for target, operation, value in operations:
                updated[target] = _apply_event_operation(
                    updated[target], operation, value,
                )
            capture.record_jump(stop, current, updated)
            current = updated
    trajectory = capture.finish()
    return SimpleNamespace(
        t=times, y=trajectory._sample_observations(times), success=True, message="",
        trajectory=trajectory,
    )
'''
    return [*source.strip().splitlines(), ""]


def _generated_root_helpers(model: ModelIR) -> list[str]:
    if not model.root_events:
        return []
    lines = [
        "def _root_environment(time, values, parameters):",
        "    env = _parameter_environment(parameters)",
        "    env['time'] = time",
        "    env.update(dict(zip(STATE_NAMES, values, strict=True)))",
    ]
    for derived in model.derived_values:
        lines.append(
            f"    env[{derived.name!r}] = {_expression_python(derived.expression)}"
        )
    lines.extend(
        [
            "    return env",
            "",
            "def _root_guard(index, time, values, parameters):",
            "    env = _root_environment(time, values, parameters)",
        ]
    )
    for index, event in enumerate(model.root_events):
        lines.append(f"    if index == {index}:")
        lines.append(f"        return float({_expression_python(event.condition)})")
    lines.extend(
        [
            "    raise IndexError(index)",
            "",
            "def _root_reset(index, time, values, parameters):",
            "    env = _root_environment(time, values, parameters)",
            "    updated = values.copy()",
        ]
    )
    for index, event in enumerate(model.root_events):
        lines.append(f"    if index == {index}:")
        for reset in event.resets:
            lines.append(
                "        updated["
                f"STATE_INDEX[{reset.target!r}]] = _apply_event_operation("
                f"values[STATE_INDEX[{reset.target!r}]], {reset.operation.value!r}, "
                f"{_expression_python(reset.value)})"
            )
        lines.append("        return updated")
    lines.extend(
        [
            "    raise IndexError(index)",
            "",
            f"_ROOT_LOCALIZATION_EPSILON = {ROOT_LOCALIZATION_EPSILON!r}",
            "",
        ]
    )
    source = r"""
def _root_time_tolerance(time):
    return _ROOT_LOCALIZATION_EPSILON * (1.0 + abs(time))


def _solve_roots(
    rhs, initial, times, parameters, checkpoints, jumps_by_time, solver_kwargs,
    *, capture=None,
):
    suppressed = {}
    occurrences = []
    output = np.empty((len(times), len(initial)), dtype=float)
    current_time = float(times[0])
    current = np.asarray(initial, dtype=float)
    if not np.all(np.isfinite(current)):
        raise IntegrationError(
            "non-finite initial state",
            method=solver_kwargs["method"],
            interval=(current_time, current_time),
            values=current[:, None],
            status="non_finite_state",
        )
    stops = tuple(
        stop for stop in checkpoints if current_time <= stop <= times[-1]
    )
    checkpoint_index = 0
    output_index = 0

    def raw_guard(index, time, values):
        value = _root_guard(index, time, values, parameters)
        if not np.isfinite(value):
            raise IntegrationError(
                "non-finite root guard",
                method=solver_kwargs["method"],
                interval=(current_time, time),
                values=values[:, None],
                status="non_finite_guard",
            )
        return value

    def guard_probe(index, time, values):
        derivative = rhs(time, values)
        step = 1e-7 * (1.0 + abs(time)) / max(1.0, float(np.max(np.abs(derivative))))
        probe_time = time + max(step, _root_time_tolerance(time))
        step = probe_time - time
        return step, raw_guard(index, probe_time, values + step * derivative)

    def direction_matches(index, time, values):
        direction = ROOT_EVENTS[index][1]
        if direction == "any":
            return True
        _, probe = guard_probe(index, time, values)
        return (direction == "falling" and probe < 0.0) or (
            direction == "rising" and probe > 0.0
        )

    def guard_crosses(before, after, direction):
        return (
            direction != "falling" and before <= 0.0 <= after and before < after
        ) or (
            direction != "rising" and after <= 0.0 <= before and after < before
        )

    def rearm(index, time, values):
        guard = raw_guard(index, time, values)
        step, probe = guard_probe(index, time, values)
        change = probe - guard
        tolerance = abs(change) * (_root_time_tolerance(time) / step)
        if abs(guard) > tolerance:
            suppressed.pop(index, None)
            return
        side = (
            float(np.sign(change))
            if change != 0.0
            else (-1.0 if ROOT_EVENTS[index][1] == "falling" else 1.0)
        )
        suppressed[index] = (side, tolerance)

    def apply_schedule(time, values):
        updated = values.copy()
        for target, operation, value in jumps_by_time.get(time, ()):
            updated[target] = _apply_event_operation(updated[target], operation, value)
        if not np.all(np.isfinite(updated)):
            raise IntegrationError(
                "scheduled event produced a non-finite state",
                method=solver_kwargs["method"],
                interval=(time, time),
                values=values[:, None],
                status="non_finite_state",
            )
        for index in range(len(ROOT_EVENTS)):
            if raw_guard(index, time, updated) == 0.0:
                rearm(index, time, updated)
        return updated

    def make_callback(index):
        def callback(time, values):
            value = raw_guard(index, time, values)
            suppression = suppressed.get(index)
            if suppression is not None:
                side, tolerance = suppression
                if abs(value) <= tolerance:
                    return float(
                        np.copysign(max(tolerance, math.ulp(0.0)), side)
                    )
                suppressed.pop(index, None)
            return value

        callback.terminal = True
        callback.direction = {"falling": -1.0, "rising": 1.0}.get(
            ROOT_EVENTS[index][1], 0.0
        )
        return callback

    callbacks = [make_callback(index) for index in range(len(ROOT_EVENTS))]
    initial_roots = [
        index
        for index in range(len(ROOT_EVENTS))
        if raw_guard(index, current_time, current) == 0.0
        and direction_matches(index, current_time, current)
    ]
    for index in initial_roots:
        before = current
        current = _root_reset(index, current_time, current, parameters)
        if not np.all(np.isfinite(current)):
            raise IntegrationError(
                f"root reset {ROOT_EVENTS[index][0]!r} produced a non-finite state",
                method=solver_kwargs["method"],
                interval=(current_time, current_time),
                values=before[:, None],
                status="non_finite_state",
            )
        rearm(index, current_time, current)
        occurrences.append((current_time, ROOT_EVENTS[index][0]))
    if any(ROOT_EVENTS[index][2] for index in initial_roots):
        if capture is not None:
            capture.record_jump(current_time, initial, current)
        output[0] = current
        return SimpleNamespace(
            t=times[:1],
            y=output[:1].T,
            success=True,
            message="",
            root_events=tuple(occurrences),
        )
    if stops and stops[0] == current_time:
        current = apply_schedule(stops[0], current)
        checkpoint_index = 1
    if capture is not None and (
        initial_roots or (checkpoint_index == 1 and stops[0] in jumps_by_time)
    ):
        capture.record_jump(current_time, initial, current)
    output[0] = current
    output_index = 1

    while output_index < len(times):
        stop_time = (
            stops[checkpoint_index]
            if checkpoint_index < len(stops)
            else float(times[-1])
        )
        if stop_time <= current_time:
            raise IntegrationError(
                "root-event integration cannot advance to the next checkpoint",
                method=solver_kwargs["method"],
                interval=(current_time, stop_time),
                values=current[:, None],
                status="no_progress",
            )
        segment_options = (
            _segment_solver_kwargs(solver_kwargs, current_time, stop_time, current)
            if capture is None
            else capture.options(solver_kwargs, current_time, stop_time, current)
        )
        result = solve_ivp(
            rhs,
            (current_time, stop_time),
            current,
            **segment_options,
            events=callbacks,
            dense_output=True,
        )
        if not result.success or result.sol is None:
            raise IntegrationError(
                result.message,
                method=solver_kwargs["method"],
                interval=(current_time, stop_time),
                values=result.y,
                status=result.status,
            )
        if not np.all(np.isfinite(result.y)):
            raise IntegrationError(
                "non-finite model state",
                method=solver_kwargs["method"],
                interval=(current_time, stop_time),
                values=result.y,
                status="non_finite_state",
            )
        interpolate = result.sol
        found = [
            (float(event_times[0]), index)
            for index, event_times in enumerate(result.t_events)
            if len(event_times)
        ]
        located_time = min((time for time, _ in found), default=None)
        event_time = located_time
        segment_times = result.t
        if (
            located_time is not None
            and checkpoint_index < len(stops)
            and located_time < stop_time <= interpolate.interpolants[-1].t_max
            and _time_eq(located_time, stop_time)
        ):
            before = np.asarray(interpolate(max(
                current_time, located_time - _root_time_tolerance(located_time)
            )))
            at_stop = np.asarray(interpolate(stop_time))
            for found_time, index in found:
                if found_time != located_time:
                    continue
                earlier_state_guard = raw_guard(index, stop_time, before)
                endpoint_guard = raw_guard(index, stop_time, at_stop)
                if endpoint_guard == 0.0 or guard_crosses(
                    earlier_state_guard, endpoint_guard, ROOT_EVENTS[index][1]
                ):
                    event_time = stop_time
                    segment_times = result.t.copy()
                    segment_times[-1] = stop_time
                    break
        if capture is not None:
            interpolate = capture.complete_root_segment(result, segment_times)
        stop = stop_time if event_time is None else event_time
        while output_index < len(times) and times[output_index] < stop:
            output[output_index] = np.asarray(interpolate(float(times[output_index])))
            output_index += 1
        if event_time is None:
            current = np.asarray(interpolate(stop_time), dtype=float)
            current_time = stop_time
            if checkpoint_index < len(stops):
                before = current
                current = apply_schedule(stop_time, current)
                checkpoint_index += 1
                if capture is not None and stop_time in jumps_by_time:
                    capture.record_jump(stop_time, before, current)
            if output_index < len(times) and times[output_index] == stop_time:
                output[output_index] = current
                output_index += 1
            continue
        current = np.asarray(interpolate(event_time), dtype=float)
        before_crossing = current
        coincident = {
            index
            for found_time, index in found
            if abs(found_time - event_time) <= _root_time_tolerance(event_time)
        }
        competing = [
            index for index in range(len(ROOT_EVENTS))
            if index not in coincident and index not in suppressed
        ]
        if competing:
            tolerance = _root_time_tolerance(event_time)
            left = max(current_time, event_time - tolerance)
            right = min(interpolate.interpolants[-1].t_max, event_time + tolerance)
            before = np.asarray(interpolate(left))
            after = np.asarray(interpolate(right))
            coincident.update(
                index for index in competing
                if guard_crosses(
                    raw_guard(index, left, before), raw_guard(index, right, after),
                    ROOT_EVENTS[index][1],
                )
            )
        terminal = False
        for index, (name, _direction, is_terminal) in enumerate(ROOT_EVENTS):
            if index not in coincident:
                continue
            before = current
            current = _root_reset(index, event_time, current, parameters)
            if not np.all(np.isfinite(current)):
                raise IntegrationError(
                    f"root reset {name!r} produced a non-finite state",
                    method=solver_kwargs["method"],
                    interval=(current_time, event_time),
                    values=before[:, None],
                    status="non_finite_state",
                )
            rearm(index, event_time, current)
            occurrences.append((event_time, name))
            terminal = terminal or is_terminal
        if len(occurrences) > 1000:
            raise IntegrationError(
                "root event occurrence limit exceeded",
                method=solver_kwargs["method"],
                interval=(float(times[0]), event_time),
                values=current[:, None],
                status="event_limit",
            )
        if terminal:
            if capture is not None:
                capture.record_jump(event_time, before_crossing, current)
            if output_index < len(times) and times[output_index] == stop:
                output[output_index] = current
                output_index += 1
            break
        current_time = event_time
        if checkpoint_index < len(stops) and event_time == stop_time:
            current = apply_schedule(stop_time, current)
            checkpoint_index += 1
        if capture is not None:
            capture.record_jump(event_time, before_crossing, current)
        if output_index < len(times) and times[output_index] == stop:
            output[output_index] = current
            output_index += 1
    if not np.all(np.isfinite(output[:output_index])):
        raise IntegrationError(
            "non-finite model state",
            method=solver_kwargs["method"],
            interval=(float(times[0]), current_time),
            values=output[:output_index].T,
            status="non_finite_state",
        )
    return SimpleNamespace(
        t=times[:output_index],
        y=output[:output_index].T,
        success=True,
        message="",
        root_events=tuple(occurrences),
    )
"""
    return [*lines, *source.strip().splitlines(), ""]


def _generated_forcing_helpers() -> list[str]:
    return [
        "def _eval_forcing(time, forcing, shift=0.0):",
        "    name, args, named = forcing",
        "    if name == 'pulse':",
        "        start = shift + named.get('start', 0.0)",
        "        active = _infusion_active(time, start, start + named['duration'])",
        "        return args[0] if active else 0.0",
        "    elapsed = time - shift",
        f"    if name == {PIECEWISE_GATE!r}:",
        "        start = shift + named['start']",
        "        previous = shift + named.get('previous', -math.inf)",
        f"        limit = (start - previous) * {WINDOW_COINCIDENCE_FRACTION!r}",
        "        return float(time >= start or (",
        "            start - time <= limit and _time_eq(time, start)",
        "        ))",
        "    if name == 'step':",
        "        return args[0] if elapsed >= named.get('start', 0.0) else 0.0",
        "    if name in {'marker', 'impulse'}:",
        "        return args[0] if _time_eq(elapsed, named['time']) else 0.0",
        "    if name == 'exponential':",
        "        start = named.get('start', 0.0)",
        "        if elapsed < start or (",
        "            'duration' in named and elapsed >= start + named['duration']",
        "        ):",
        "            return 0.0",
        "        return args[0] * math.exp(-named['rate'] * (elapsed - start))",
        "    if name == 'transit':",
        "        start = named.get('start', 0.0)",
        "        scaled = named['rate'] * (elapsed - start)",
        "        if elapsed < start or scaled <= 0 or (",
        "            'duration' in named and elapsed >= start + named['duration']",
        "        ):",
        "            return 0.0",
        "        n = named['compartments']",
        "        denominator = math.sqrt(2 * math.pi) * n ** (n + 0.5) * math.exp(-n)",
        "        return args[0] * scaled ** n * math.exp(-scaled) / denominator",
        "    if name == 'sequence':",
        "        return sum(_eval_forcing(time, child, shift) for child in args)",
        "    if name == 'repeat':",
        "        every = named['every']",
        "        start = shift + named.get('start', 0.0)",
        "        if not math.isfinite(every) or every <= 0: raise ValueError('repeat interval must be finite and positive')",  # noqa: E501
        "        pulse = args[0][0] == 'pulse'",
        "        if time < start and not (",
        "            pulse and _infusion_active(time, start, start + every)",
        "        ):",
        "            return 0.0",
        "        available = max(0, math.floor((time - start) / every) + 1)",
        "        next_start = start + available * every",
        "        if pulse and _infusion_active(time, next_start, next_start + every):",
        "            available += 1",
        "        repetitions = min(",
        "            available, _repeat_count(named.get('count', available))",
        "        )",
        "        return sum(",
        "            _eval_forcing(time, args[0], start + i * every)",
        "            for i in range(repetitions)",
        "        )",
        "    raise ValueError(f'unknown forcing construct {name!r}')",
        "",
        "def _repeat_count(value):",
        "    numeric = float(value)",
        "    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():",
        "        raise ValueError('repeat count must be a finite nonnegative integer')",
        "    return int(numeric)",
        "",
        "def _forcing_boundaries(forcing, horizon, shift=0.0):",
        "    name, args, named = forcing",
        f"    if name == {PIECEWISE_GATE!r}:",
        "        start = named['start']",
        "        if not math.isfinite(start):",
        "            raise ValueError('piecewise row times must be finite')",
        "        if 'previous' in named and not named['previous'] < start:",
        "            raise ValueError(",
        "                'piecewise row times must be strictly increasing'",
        "            )",
        "        return [shift + start]",
        "    if name in {'pulse', 'step', 'marker', 'impulse', 'exponential', 'transit'}:",  # noqa: E501
        "        start = shift + named.get('time' if name in {'marker', 'impulse'} else 'start', 0.0)",  # noqa: E501
        "        result = [start]",
        "        if name == 'pulse' or 'duration' in named: result.append(start + named['duration'])",  # noqa: E501
        "        return result",
        "    if name == 'sequence':",
        "        return [t for child in args for t in _forcing_boundaries(child, horizon, shift)]",  # noqa: E501
        "    every = named['every']",
        "    start = shift + named.get('start', 0.0)",
        "    count = int(named.get('count', math.floor((horizon - start) / every) + 1))",  # noqa: E501
        "    return [t for i in range(max(0, count)) if start + i * every <= horizon for t in _forcing_boundaries(args[0], horizon, start + i * every)]",  # noqa: E501
        "",
    ]


def _generated_forcing_checkpoint_helpers(model: ModelIR) -> list[str]:
    lines = ["def _forcing_checkpoints(env, horizon):", "    checkpoints = []"]
    calls = forcing_calls(model, outermost_only=True)
    if calls:
        lines.append("    env = dict(env)")
        lines.extend(
            f"    env[{derived.name!r}] = {_expression_python(derived.expression)}"
            for derived in static_schedule_declarations(model, forcing_calls(model))
        )
    for call in calls:
        # Generated modules conservatively split at a fine schedule-independent
        # grid only through explicit boundaries discovered by the host backend.
        # Static forcing expressions are embedded as descriptors for evaluation.
        descriptor = _forcing_descriptor_python(call, timing_only=True)
        lines.append(
            f"    checkpoints.extend(_forcing_boundaries({descriptor}, horizon))"
        )
    lines.extend(
        [
            "    return tuple(sorted(set(t for t in checkpoints "
            "if 0 <= t <= horizon)))",
            "",
        ]
    )
    return lines


def _generated_discrete_helpers(model: ModelIR) -> list[str]:
    system = model.discrete_system
    if system is None:
        return ["_HAS_DISCRETE = False", ""]
    lines = [
        "_HAS_DISCRETE = True",
        "",
        "def _solve_discrete_model(times, parameters=None):",
        "    env = _parameter_environment(parameters)",
        "    state = initial_conditions(parameters)",
        "    result = np.empty((len(times), len(state)), dtype=float)",
        f"    every = {_expression_python(system.every)}",
        "    if not math.isfinite(every) or every <= 0:",
        "        raise ValueError('discrete interval must be finite and positive')",
        "    tick = every",
        "    tick_tolerance = min("
        f"{TIME_TOLERANCE!r}, {TICK_COINCIDENCE_FRACTION!r} * every)",
        "    for output_index, target_time in enumerate(times):",
        "        while tick < target_time or math.isclose(",
        f"            tick, target_time, rel_tol={TIME_TOLERANCE!r},",
        "            abs_tol=tick_tolerance,",
        "        ):",
        "            env['time'] = tick",
        "            env.update(dict(zip(STATE_NAMES, state, strict=True)))",
    ]
    for derived in model.derived_values:
        expression = _expression_python(derived.expression)
        lines.append(f"            env[{derived.name!r}] = {expression}")
    lines.append("            updated = state.copy()")
    for update in system.updates:
        lines.append(
            f"            updated[STATE_INDEX[{update.target!r}]] = "
            f"{_expression_python(update.expression)}"
        )
    lines.extend(
        [
            "            state = updated",
            "            tick += every",
            "        result[output_index] = state",
            "    return result",
            "",
        ]
    )
    return lines


def _generated_event_helpers(
    model: ModelIR,
    state_names: tuple[str, ...],
) -> list[str]:
    state_index = {name: index for index, name in enumerate(state_names)}
    lines = [
        "def _scheduled_bolus_events(env):",
        "    events = []",
    ]
    for event in model.events:
        target = _event_target_state(event, state_index)
        if target is not None and event.input_schedule is not None:
            for time, value in event.input_schedule.rows:
                lines.append(
                    "    events.append(("
                    f"{_expression_python(time)}, {state_index[target]!r}, "
                    f"'Add', {_expression_python(value)}))"
                )
            continue
        if target is None or event.value is None:
            continue
        lines.extend(
            [
                f"    amount_{event.name} = {_expression_python(event.value)}",
                "    for time in _event_times(",
                f"        {event.name!r},",
                f"        {event.schedule_type.value!r},",
                f"        {_expression_python_optional(event.start or event.time)},",
                f"        {_expression_python_optional(event.interval)},",
                f"        {event.count!r},",
                f"        {_expression_python_optional(event.until)},",
                "    ):",
                "        events.append(",
                f"            (time, {state_index[target]!r}, "
                f"{event.operation.value!r}, amount_{event.name})",
                "        )",
            ]
        )
    lines.extend(
        [
            "    return _ordered_event_jumps(events)",
            "",
            "def _event_times(",
            "    name, schedule_type, start, interval=None, count=None, until=None",
            "):",
            "    first_time = 0.0 if start is None else start",
            "    if not math.isfinite(first_time):",
            "        raise ValueError(",
            "            f'event {name!r} has a non-finite start time'",
            "        )",
            "    if schedule_type == 'once':",
            "        return (first_time,)",
            "    if interval is None:",
            "        return ()",
            "    if not math.isfinite(interval):",
            "        raise ValueError(",
            "            f'event {name!r} has a non-finite interval'",
            "        )",
            "    if interval <= 0:",
            "        raise ValueError(",
            '            f"event {name!r} has a non-positive repeat "',
            '            f"interval ({interval!r}); repeated event intervals "',
            '            "must be greater than zero"',
            "        )",
            "    if schedule_type == 'repeated_count' and count:",
            "        return tuple(",
            "            first_time + index * interval for index in range(count)",
            "        )",
            "    if schedule_type == 'repeated_until' and until is not None:",
            "        return tuple(",
            "            first_time + index * interval",
            "            for index in range(",
            "                _repeat_until_count(first_time, until, interval)",
            "            )",
            "        )",
            "    return ()",
            "",
            "def _repeat_until_count(first_time, until, interval):",
            "    if until < first_time:",
            "        return 0",
            "    return math.floor((until - first_time) / interval"
            f" + {REPEAT_UNTIL_EPSILON!r}) + 1",
            "",
            "def _time_eq(a, b):",
            "    return math.isclose(a, b, "
            f"rel_tol={TIME_TOLERANCE!r}, abs_tol={TIME_TOLERANCE!r})",
            "",
            "def _time_lt(a, b):",
            "    return a < b and not _time_eq(a, b)",
            "",
            "def _infusion_active(time, start, end):",
            f"    limit = (end - start) * {WINDOW_COINCIDENCE_FRACTION!r}",
            "    after_start = time >= start or (",
            "        start - time <= limit and _time_eq(time, start)",
            "    )",
            "    before_end = time < end and (",
            "        end - time > limit or not _time_eq(time, end)",
            "    )",
            "    return after_start and before_end",
            "",
            "def _ordered_event_jumps(events):",
            "    ordered = sorted(enumerate(events), key=lambda item: item[1][0])",
            "    result = []",
            "    start = 0",
            "    while start < len(ordered):",
            "        time = ordered[start][1][0]",
            "        end = start + 1",
            "        while end < len(ordered) and _time_eq(ordered[end][1][0], time):",
            "            end += 1",
            "        for _, (_, target, operation, value) in sorted(",
            "            ordered[start:end], key=lambda item: item[0]",
            "        ):",
            "            result.append((time, target, operation, value))",
            "        start = end",
            "    return tuple(result)",
            "",
            "def _build_schedule(bolus_events):",
            "    jumps_by_time = {}",
            "    for time, target_index, operation, value in bolus_events:",
            "        jumps_by_time.setdefault(time, []).append(",
            "            (target_index, operation, value)",
            "        )",
            "    checkpoints = tuple(sorted(jumps_by_time))",
            "    jumps = {",
            "        time: tuple(jump_list)",
            "        for time, jump_list in jumps_by_time.items()",
            "    }",
            "    return checkpoints, jumps",
            "",
            "def _align_event_checkpoints(checkpoints, jump_times):",
            "    from bisect import bisect_left",
            "    jumps = sorted(jump_times)",
            "    aligned = set()",
            "    for checkpoint in checkpoints:",
            "        index = bisect_left(jumps, checkpoint)",
            "        for jump in jumps[max(0, index - 1):index + 1]:",
            "            if _time_eq(checkpoint, jump):",
            "                checkpoint = jump",
            "                break",
            "        aligned.add(checkpoint)",
            "    return tuple(sorted(aligned))",
            "",
            "def _apply_event_operation(current, operation, value):",
            "    if operation == 'Add':",
            "        return current + value",
            "    if operation == 'Multiply':",
            "        return current * value",
            "    return value",
            "",
            "def _validate_solver_options(",
            "    method, rtol, atol, fixed_step, max_step, first_step,",
            "    jac, jac_sparsity, lband, uband, vectorized, min_step,",
            "):",
            "    if method not in SCIPY_METHODS:",
            "        expected = ', '.join(sorted(SCIPY_METHODS))",
            "        raise ValueError(",
            (
                "            f'unknown SciPy method {method!r}; expected one of "
                "{expected}'"
            ),
            "        )",
            "    if not np.isfinite(rtol) or rtol <= 0:",
            "        raise ValueError('solver rtol must be finite and positive')",
            "    if isinstance(atol, Mapping):",
            "        missing = sorted(set(STATE_NAMES) - set(atol))",
            "        unknown = sorted(set(atol) - set(STATE_NAMES))",
            "        if missing or unknown:",
            "            raise ValueError(",
            "                f'solver atol state names must match the model: missing={missing!r}, unknown={unknown!r}'",  # noqa: E501
            "            )",
            "        atol = np.asarray([atol[name] for name in STATE_NAMES], dtype=float)",  # noqa: E501
            "    else:",
            "        atol = np.asarray(atol, dtype=float)",
            "        if atol.ndim == 0:",
            "            atol = float(atol)",
            "        elif atol.ndim != 1 or len(atol) != len(STATE_NAMES):",
            "            raise ValueError(",
            "                f'solver atol must be scalar or have {len(STATE_NAMES)} state values'",  # noqa: E501
            "            )",
            "    if np.any(~np.isfinite(atol)) or np.any(np.asarray(atol) <= 0):",
            "        raise ValueError('solver atol must contain finite positive values')",  # noqa: E501
            "    if fixed_step is not None and (",
            "        not np.isfinite(fixed_step) or fixed_step <= 0",
            "    ):",
            "        raise ValueError(",
            (
                "            f'solver fixed_step must be finite and positive, "
                "got {fixed_step!r}'"
            ),
            "        )",
            "    if np.isnan(max_step) or max_step <= 0:",
            "        raise ValueError('solver max_step must be positive')",
            "    if not isinstance(vectorized, bool):",
            "        raise ValueError('solver vectorized must be boolean')",
            "    if vectorized:",
            "        if method not in {'Radau', 'BDF'} or fixed_step is not None:",
            "            raise ValueError(",
            "                'vectorized RHS requires adaptive Radau or BDF'",
            "            )",
            "        if _VECTORIZED_MODEL_ISSUE is not None:",
            "            raise ValueError(_VECTORIZED_MODEL_ISSUE)",
            "    if (isinstance(min_step, (bool, np.bool_))",
            "            or not np.isfinite(min_step) or min_step < 0):",
            "        raise ValueError('min_step must be finite and nonnegative')",
            "    if min_step:",
            "        if method != 'LSODA' or fixed_step is not None:",
            "            raise ValueError('positive min_step requires adaptive LSODA')",
            "        if not STATE_NAMES or _HAS_DISCRETE:",
            "            raise ValueError('min_step requires continuous ODE states')",
            "        if min_step > max_step or (",
            "            first_step is not None and min_step > first_step",
            "        ):",
            "            raise ValueError(",
            "                'min_step cannot exceed max_step or first_step'",
            "            )",
            "        if not _lsoda_min_step_available():",
            "            raise ValueError(_MIN_STEP_UNAVAILABLE)",
            "    if first_step is not None and (",
            "        not np.isfinite(first_step) or first_step <= 0",
            "    ):",
            "        raise ValueError('solver first_step must be finite and positive')",
            "    if jac is not None and method not in {'LSODA', 'Radau', 'BDF'}:",
            "        raise ValueError('solver jac requires LSODA, Radau, or BDF')",
            "    if jac is not None and method == 'LSODA' and not callable(jac):",
            "        raise ValueError('solver LSODA jac must be callable')",
            "    if jac is not None and not callable(jac) and np.shape(jac) != (len(STATE_NAMES), len(STATE_NAMES)):",  # noqa: E501
            "        raise ValueError('solver jac must match the state-vector shape')",
            "    if jac_sparsity is not None:",
            "        if method not in {'Radau', 'BDF'}:",
            "            raise ValueError('solver jac_sparsity requires Radau or BDF')",
            "        if jac is not None:",
            "            raise ValueError('solver jac_sparsity cannot be combined with jac')",  # noqa: E501
            "        if isinstance(jac_sparsity, str):",
            "            if jac_sparsity != 'auto':",
            "                raise ValueError(f'unknown solver jac_sparsity {jac_sparsity!r}')",  # noqa: E501
            "            jac_sparsity = AUTO_JAC_SPARSITY",
            "        if jac_sparsity.shape != (len(STATE_NAMES), len(STATE_NAMES)):",
            "            raise ValueError('solver jac_sparsity must match the state-vector shape')",  # noqa: E501
            "    if (lband is None) != (uband is None):",
            "        raise ValueError('solver lband and uband must be supplied together')",  # noqa: E501
            "    if lband is not None:",
            "        if method != 'LSODA':",
            "            raise ValueError('solver lband/uband require LSODA')",
            "        if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in (lband, uband)):",  # noqa: E501
            "            raise ValueError('solver lband and uband must be nonnegative integers')",  # noqa: E501
            "    kwargs = dict(method=method, rtol=rtol, atol=atol, max_step=max_step)",
            "    if first_step is not None:",
            "        kwargs['first_step'] = first_step",
            "    if jac is not None:",
            "        kwargs['jac'] = jac",
            "    if jac_sparsity is not None:",
            "        kwargs['jac_sparsity'] = jac_sparsity",
            "    if lband is not None:",
            "        kwargs['lband'] = lband",
            "        kwargs['uband'] = uband",
            "    if vectorized:",
            "        kwargs['vectorized'] = True",
            "    if min_step:",
            "        kwargs['min_step'] = min_step",
            "    return kwargs",
            "",
            "def _segment_solver_kwargs(kwargs, start, stop, state):",
            "    result = dict(kwargs)",
            "    minimum = result.get('min_step', 0.0)",
            "    if minimum and _time_lt(stop - start, minimum):",
            "        raise IntegrationError(",
            "            'min_step exceeds the hard integration interval',",
            "            method='LSODA',",
            "            interval=(start, stop), values=state[:, None],",
            "            status='min_step_interval',",
            "        )",
            "    if 'first_step' in result:",
            "        result['first_step'] = min(result['first_step'], stop - start)",
            "    method = result.get('method')",
            "    if method in ('RK23', 'RK45', 'DOP853'):",
            "        result['method'] = _DENSE_STEPPERS[method]",
            "    return result",
            "",
            "def _solve_euler(rhs, initial, t_eval, solver_kwargs, step):",
            "    current_time = float(t_eval[0])",
            "    current_values = np.asarray(initial, dtype=float)",
            "    output = np.zeros((len(t_eval), len(initial)), dtype=float)",
            "    output[0] = current_values",
            "    for index, stop in enumerate(t_eval[1:], 1):",
            "        current_values = _integrate_to_time(",
            "            rhs, current_time, current_values, float(stop),",
            "            solver_kwargs, step",
            "        )",
            "        current_time = float(stop)",
            "        output[index] = current_values",
            "    return output",
            "",
            "def _solve_segmented(",
            "    rhs, initial, t_eval, checkpoints, jumps_by_time,",
            "    solver_kwargs, fixed_step",
            "):",
            "    current_time = float(t_eval[0])",
            "    current_values = np.asarray(initial, dtype=float)",
            "    output = np.zeros((len(t_eval), len(initial)), dtype=float)",
            "    output_index = 0",
            "    for checkpoint in checkpoints:",
            "        if _time_lt(checkpoint, current_time) or _time_lt(",
            "            float(t_eval[-1]), checkpoint",
            "        ):",
            "            continue",
            "        while output_index < len(t_eval) and _time_lt(",
            "            float(t_eval[output_index]), checkpoint",
            "        ):",
            "            current_values = _integrate_to_time(",
            "                rhs,",
            "                current_time,",
            "                current_values,",
            "                float(t_eval[output_index]),",
            "                solver_kwargs, fixed_step,",
            "            )",
            "            current_time = float(t_eval[output_index])",
            "            output[output_index] = current_values",
            "            output_index += 1",
            "        current_values = _integrate_to_time(",
            "            rhs, current_time, current_values, checkpoint,",
            "            solver_kwargs, fixed_step",
            "        )",
            "        current_time = checkpoint",
            (
                "        for target_index, operation, value in "
                "jumps_by_time.get(checkpoint, ()):"
            ),
            "            current_values[target_index] = _apply_event_operation(",
            "                current_values[target_index], operation, value",
            "            )",
            "        while output_index < len(t_eval) and _time_eq(",
            "            float(t_eval[output_index]), checkpoint",
            "        ):",
            "            output[output_index] = current_values",
            "            output_index += 1",
            "    while output_index < len(t_eval):",
            "        current_values = _integrate_to_time(",
            "            rhs,",
            "            current_time,",
            "            current_values,",
            "            float(t_eval[output_index]),",
            "            solver_kwargs, fixed_step,",
            "        )",
            "        current_time = float(t_eval[output_index])",
            "        output[output_index] = current_values",
            "        output_index += 1",
            "    return output",
            "",
            "def _integrate_to_time(",
            "    rhs, start, initial, stop, solver_kwargs, fixed_step",
            "):",
            "    if start == stop:",
            "        return np.asarray(initial, dtype=float)",
            "    if fixed_step is not None:",
            "        state = np.asarray(initial, dtype=float)",
            "        time = start",
            "        steps = 0",
            "        while time < stop:",
            "            steps += 1",
            "            if steps > 1_000_000:",
            "                raise ValueError('Euler step budget exceeded')",
            "            increment = min(fixed_step, stop - time)",
            "            if time + increment <= time:",
            "                raise ValueError('Euler step cannot advance model time')",
            "            state = state + increment * np.asarray(rhs(time, state))",
            "            time += increment",
            "        return state",
            "    result = solve_ivp(",
            "        rhs,",
            "        (start, stop),",
            "        initial,",
            "        t_eval=[stop],",
            "        **_segment_solver_kwargs(solver_kwargs, start, stop, initial),",
            "    )",
            "    if not result.success:",
            "        raise IntegrationError(result.message, method=solver_kwargs['method'], interval=(start, stop), values=result.y, status=result.status)",  # noqa: E501
            "    return np.asarray(result.y, dtype=float).T[-1]",
        ]
    )
    return lines


def scheduled_discontinuity_times(
    model: ModelIR,
    horizon: float,
    parameters: Mapping[str, float] | None = None,
) -> tuple[float, ...]:
    """Times in ``[0, horizon]`` where ``solve_model`` stops for a scheduled jump.

    These are the same scheduled-action and forcing checkpoints the
    solver integrates up to, so callers can avoid interpolating across them.
    Root events are excluded because their times depend on the solution.
    """
    env = parameter_environment(model, parameters or {})
    state_names = state_vector_order(model)
    checkpoints, _jumps = _build_schedule(
        _scheduled_bolus_events(model, env, state_names)
    )
    forcing = forcing_discontinuities(model, env, horizon, eval_expression)
    return tuple(
        sorted(time for time in {*checkpoints, *forcing} if 0 <= time <= horizon)
    )


def _scheduled_bolus_events(
    model: ModelIR,
    env: Mapping[str, float],
    state_names: tuple[str, ...],
    *,
    dose_events: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[tuple[float, int, EventOperation, float], ...]:
    state_index = {name: index for index, name in enumerate(state_names)}
    events: list[tuple[float, int, EventOperation, float]] = []
    for event in model.events:
        target = _event_target_state(event, state_index)
        if target is None:
            continue
        if event.dose_import is not None:
            if dose_events is None or event.name not in dose_events:
                raise ValueError(
                    f"event {event.name!r} uses at = import(...), which "
                    "requires per-individual dose data -- only the hierarchical "
                    "native/compiled-target route resolves it"
                )
            dose_times, dose_values = dose_events[event.name]
            for time, value in zip(dose_times, dose_values, strict=True):
                events.append(
                    (float(time), state_index[target], event.operation, float(value))
                )
            continue
        if event.input_schedule is not None:
            rows = event.input_schedule.rows
            times = [eval_expression(time_expr, env) for time_expr, _ in rows]
            validate_schedule_times(times, event_name=event.name, kind="spikes")
            for (_, value_expr), time in zip(rows, times, strict=True):
                events.append(
                    (
                        time,
                        state_index[target],
                        EventOperation.ADD,
                        eval_expression(value_expr, env),
                    )
                )
            continue
        if event.value is None:
            continue
        dose_amount = eval_expression(event.value, env)
        for time in _event_times(event, env):
            events.append((time, state_index[target], event.operation, dose_amount))
    return ordered_event_jumps(events)


def _event_target_state(
    event: EventIR,
    state_index: Mapping[str, int],
) -> str | None:
    if event.target in state_index:
        return event.target
    amount_state = f"{event.target}.amount"
    if amount_state in state_index:
        return amount_state
    raise ValueError(f"event {event.name!r} has unresolved target {event.target!r}")


def _event_times(event: EventIR, env: Mapping[str, float]) -> tuple[float, ...]:
    start = event.start or event.time
    first_time = 0.0 if start is None else eval_expression(start, env)
    if not np.isfinite(first_time):
        raise ValueError(f"event {event.name!r} has a non-finite start time")
    if event.schedule_type is EventScheduleType.ONCE:
        return (first_time,)
    if event.interval is None:
        return ()
    interval = eval_expression(event.interval, env)
    if not np.isfinite(interval):
        raise ValueError(f"event {event.name!r} has a non-finite interval")
    if interval <= 0:
        msg = (
            f"event {event.name!r} has a non-positive repeat interval "
            f"({interval!r}); repeated event intervals must be greater than zero"
        )
        raise ValueError(msg)
    if event.schedule_type is EventScheduleType.REPEATED_COUNT and event.count:
        return tuple(first_time + index * interval for index in range(event.count))
    if event.schedule_type is EventScheduleType.REPEATED_UNTIL and event.until:
        until = eval_expression(event.until, env)
        if not np.isfinite(until):
            raise ValueError(f"event {event.name!r} has a non-finite end time")
        return tuple(
            first_time + index * interval
            for index in range(repeat_until_count(first_time, until, interval))
        )
    return ()


def _build_schedule(
    bolus_events: tuple[tuple[float, int, EventOperation, float], ...],
) -> tuple[
    tuple[float, ...],
    dict[float, tuple[tuple[int, EventOperation, float], ...]],
]:
    # Preserve the application order when several actions share a time.
    jumps_by_time: dict[float, list[tuple[int, EventOperation, float]]] = {}
    for time, target_index, operation, value in bolus_events:
        jumps_by_time.setdefault(time, []).append((target_index, operation, value))
    checkpoints = tuple(sorted(jumps_by_time))
    jumps = {time: tuple(jump_list) for time, jump_list in jumps_by_time.items()}
    return checkpoints, jumps


def _solve_euler(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    initial: np.ndarray,
    t_eval: np.ndarray,
    step: float,
) -> np.ndarray:
    """Fixed-step explicit Euler, snapshotting the state at every ``t_eval``
    point (sub-stepping so no ``t_eval`` interval is skipped)."""
    values = np.empty((len(t_eval), len(initial)), dtype=float)
    values[0] = np.asarray(initial, dtype=float)
    state = np.asarray(initial, dtype=float)
    time = float(t_eval[0])
    steps = 0
    for index in range(1, len(t_eval)):
        target = float(t_eval[index])
        while time < target:
            steps += 1
            if steps > 1_000_000:
                raise ValueError("Euler integration exceeded its step budget")
            increment = min(step, target - time)
            if time + increment <= time:
                raise ValueError("Euler step cannot advance model time")
            state = state + increment * np.asarray(rhs(time, state), dtype=float)
            time += increment
        values[index] = state
    return values


def _solve_discrete_model(
    model: ModelIR,
    times: Sequence[float],
    initial: np.ndarray,
    parameter_env: Mapping[str, float],
) -> np.ndarray:
    system = model.discrete_system
    if system is None:
        raise ValueError("model has no discrete system")
    every = eval_expression(system.every, parameter_env)
    if not np.isfinite(every) or every <= 0:
        raise ValueError("discrete interval must be finite and positive")
    state_names = state_vector_order(model)
    state_index = {name: index for index, name in enumerate(state_names)}
    state = np.asarray(initial, dtype=float)
    result = np.empty((len(times), len(state)), dtype=float)
    tick = every
    for output_index, target_time in enumerate(times):
        while discrete_tick_due(tick, target_time, every):
            env = dict(parameter_env)
            env["time"] = tick
            env.update(dict(zip(state_names, state, strict=True)))
            evaluate_derived(model, env)
            updated = state.copy()
            for update in system.updates:
                updated[state_index[update.target]] = eval_expression(
                    update.expression, env
                )
            if not np.all(np.isfinite(updated)):
                raise IntegrationError(
                    "discrete update produced a non-finite state",
                    backend="scipy",
                    method="discrete",
                    interval=(tick - every, tick),
                    last_finite_state=tuple(float(value) for value in state),
                    status="non_finite_state",
                )
            state = updated
            tick += every
        result[output_index] = state
    return result


def _solve_root_events(
    model: ModelIR,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    initial: np.ndarray,
    times: np.ndarray,
    parameter_env: Mapping[str, float],
    state_names: tuple[str, ...],
    options: ScipySolverOptions,
    ivp_kwargs: Mapping[str, Any],
    checkpoints: tuple[float, ...],
    jumps_by_time: dict[float, tuple[tuple[int, EventOperation, float], ...]],
    *,
    capture: DenseCapture | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[RootEventOccurrence, ...]]:
    if options.fixed_step is not None:
        raise NotImplementedError("root events require an adaptive SciPy solver")
    state_index = {name: index for index, name in enumerate(state_names)}

    def event_environment(time: float, values: np.ndarray) -> dict[str, float]:
        env = dict(parameter_env)
        env["time"] = time
        env.update(dict(zip(state_names, values, strict=True)))
        evaluate_derived(model, env)
        return env

    def apply_root_reset(
        event: RootEventIR, time: float, values: np.ndarray
    ) -> np.ndarray:
        env = event_environment(time, values)
        updated = values.copy()
        for reset in event.resets:
            target = state_index[reset.target]
            updated[target] = apply_event_operation(
                values[target], reset.operation, eval_expression(reset.value, env)
            )
        return updated

    suppressed_sides: dict[int, tuple[float, float]] = {}

    def raw_guard(index: int, time: float, values: np.ndarray) -> float:
        return eval_expression(
            model.root_events[index].condition, event_environment(time, values)
        )

    def guard_probe(index: int, time: float, values: np.ndarray) -> tuple[float, float]:
        derivative = rhs(time, values)
        step = 1e-7 * (1.0 + abs(time)) / max(1.0, float(np.max(np.abs(derivative))))
        probe_time = time + max(step, root_time_tolerance(time))
        step = probe_time - time
        return step, raw_guard(index, probe_time, values + step * derivative)

    def crossing_direction_matches(index: int, time: float, values: np.ndarray) -> bool:
        event = model.root_events[index]
        if event.direction is RootDirection.ANY:
            return True
        _, probe = guard_probe(index, time, values)
        return not (
            (event.direction is RootDirection.FALLING and probe >= 0.0)
            or (event.direction is RootDirection.RISING and probe <= 0.0)
        )

    def rearm_after_reset(index: int, time: float, values: np.ndarray) -> None:
        guard = raw_guard(index, time, values)
        step, probe = guard_probe(index, time, values)
        change = probe - guard
        # A located root is rarely represented by exactly zero. Keep its
        # callback on the post-crossing side until the guard has moved clear
        # of the solver's floating-point root residual.
        guard_tolerance = abs(change) * (root_time_tolerance(time) / step)
        if abs(guard) > guard_tolerance:
            suppressed_sides.pop(index, None)
            return
        if change != 0.0:
            side = float(np.sign(change))
        else:
            side = (
                -1.0
                if model.root_events[index].direction is RootDirection.FALLING
                else 1.0
            )
        suppressed_sides[index] = (side, guard_tolerance)

    def apply_scheduled_jumps(time: float, values: np.ndarray) -> np.ndarray:
        updated = values.copy()
        for target_index, operation, value in jumps_by_time.get(time, ()):
            updated[target_index] = apply_event_operation(
                updated[target_index], operation, value
            )
        if not np.all(np.isfinite(updated)):
            raise IntegrationError(
                "scheduled event produced a non-finite state",
                backend="scipy",
                method=options.method,
                interval=(time, time),
                last_finite_state=tuple(float(value) for value in values),
                status="non_finite_state",
            )
        # A discrete jump may land on a guard surface; it is not a crossing
        # of the continuous flow and must not trigger a root reset.
        for index in range(len(model.root_events)):
            if raw_guard(index, time, updated) == 0.0:
                rearm_after_reset(index, time, updated)
        return updated

    def callback(
        index: int, root_event: RootEventIR
    ) -> Callable[[float, np.ndarray], float]:
        def locate(time: float, values: np.ndarray) -> float:
            value = raw_guard(index, time, values)
            suppression = suppressed_sides.get(index)
            if suppression is not None:
                side, guard_tolerance = suppression
                if abs(value) <= guard_tolerance:
                    return float(np.copysign(max(guard_tolerance, math.ulp(0.0)), side))
                suppressed_sides.pop(index, None)
            return value

        scipy_callback = cast(Any, locate)
        scipy_callback.terminal = True
        scipy_callback.direction = {"falling": -1.0, "rising": 1.0}.get(
            root_event.direction.value, 0.0
        )
        return locate

    callbacks = [
        callback(index, event) for index, event in enumerate(model.root_events)
    ]
    output = np.empty((len(times), len(initial)), dtype=float)
    output_index = 0
    occurrences: list[RootEventOccurrence] = []
    current_time = float(times[0])
    current = np.asarray(initial, dtype=float)
    if capture is not None:
        ivp_kwargs = {
            **ivp_kwargs,
            "method": capture.bounded_method(_SCIPY_STEPPERS[options.method]),
        }
    scheduled_stops = tuple(
        stop for stop in checkpoints if current_time <= stop <= times[-1]
    )
    checkpoint_index = 0

    # solve_ivp can identify a directional root at its left endpoint but then
    # fail to bracket that exact zero in its dense interpolant. Resolve it
    # before entering the solver, using the local flow to honor direction.
    initial_roots = [
        index
        for index, event in enumerate(model.root_events)
        if raw_guard(index, current_time, current) == 0.0
        and crossing_direction_matches(index, current_time, current)
    ]
    for index in initial_roots:
        event = model.root_events[index]
        before_reset = current
        current = apply_root_reset(event, current_time, current)
        if not np.all(np.isfinite(current)):
            raise IntegrationError(
                f"root reset {event.name!r} produced a non-finite state",
                backend="scipy",
                method=options.method,
                interval=(current_time, current_time),
                last_finite_state=tuple(float(value) for value in before_reset),
                status="non_finite_state",
            )
        rearm_after_reset(index, current_time, current)
        occurrences.append(RootEventOccurrence(current_time, event.name))
    if any(model.root_events[index].terminal for index in initial_roots):
        if capture is not None:
            capture.record_jump(current_time, initial, current)
        output[0] = current
        return times[:1], output[:1], tuple(occurrences)
    if scheduled_stops and scheduled_stops[0] == current_time:
        current = apply_scheduled_jumps(scheduled_stops[0], current)
        checkpoint_index = 1
    if capture is not None and (
        initial_roots or (checkpoint_index == 1 and scheduled_stops[0] in jumps_by_time)
    ):
        capture.record_jump(current_time, initial, current)
    output[0] = current
    output_index = 1

    while output_index < len(times):
        stop_time = (
            scheduled_stops[checkpoint_index]
            if checkpoint_index < len(scheduled_stops)
            else float(times[-1])
        )
        if stop_time <= current_time:
            raise IntegrationError(
                "root-event integration cannot advance to the next checkpoint",
                backend="scipy",
                method=options.method,
                interval=(current_time, stop_time),
                last_finite_state=tuple(float(value) for value in current),
                status="no_progress",
            )
        result = solve_ivp(
            rhs,
            (current_time, stop_time),
            current,
            **_segment_ivp_options(ivp_kwargs, current_time, stop_time, current),
            events=callbacks,
            dense_output=True,
        )
        record_solve_ivp_result(result)
        if not result.success or result.sol is None:
            raise IntegrationError(
                result.message,
                backend="scipy",
                method=options.method,
                interval=(current_time, stop_time),
                last_finite_state=last_finite_state(np.asarray(result.y).T),
                status=result.status,
            )
        interpolate = result.sol
        found = [
            (float(event_times[0]), index)
            for index, event_times in enumerate(result.t_events)
            if len(event_times)
        ]
        located_time = min((time for time, _ in found), default=None)
        event_time = located_time
        segment_times = result.t
        if (
            located_time is not None
            and checkpoint_index < len(scheduled_stops)
            and located_time < stop_time <= interpolate.interpolants[-1].t_max
            and time_eq(located_time, stop_time)
        ):
            # The last accepted polynomial covers the checkpoint. Holding that
            # authored time fixed, test if roundoff in the continuous state
            # could account for the residual at the boundary. This preserves
            # an independently authored clock root immediately before it.
            left = max(current_time, located_time - root_time_tolerance(located_time))
            before = np.asarray(interpolate(left))
            at_stop = np.asarray(interpolate(stop_time))
            for found_time, index in found:
                if found_time != located_time:
                    continue
                earlier_state_guard = raw_guard(index, stop_time, before)
                endpoint_guard = raw_guard(index, stop_time, at_stop)
                if endpoint_guard == 0.0 or _guard_crosses(
                    earlier_state_guard,
                    endpoint_guard,
                    model.root_events[index].direction,
                ):
                    event_time = stop_time
                    segment_times = result.t.copy()
                    segment_times[-1] = stop_time
                    break
        if capture is not None:
            alternate = capture.complete_root_segment(
                segment_times, alt_segment=options.method in {"BDF", "LSODA"}
            )
            if alternate is not None:
                interpolate = alternate
        stop = stop_time if event_time is None else event_time
        while output_index < len(times) and times[output_index] < stop:
            output[output_index] = np.asarray(interpolate(float(times[output_index])))
            output_index += 1
        if event_time is None:
            current = np.asarray(interpolate(stop_time), dtype=float)
            current_time = stop_time
            if checkpoint_index < len(scheduled_stops):
                before_reset = current
                current = apply_scheduled_jumps(stop_time, current)
                checkpoint_index += 1
                if capture is not None and stop_time in jumps_by_time:
                    capture.record_jump(stop_time, before_reset, current)
            if output_index < len(times) and times[output_index] == stop_time:
                output[output_index] = current
                output_index += 1
            continue
        current = np.asarray(interpolate(event_time), dtype=float)
        before_crossing = current
        # A terminal callback can prevent solve_ivp from reporting another
        # guard that is exactly zero at the same crossing. Snapshot this
        # pre-reset set, then apply all coincident resets in source order.
        coincident = {
            index
            for found_time, index in found
            if abs(found_time - event_time) <= root_time_tolerance(event_time)
        }
        competing = [
            index
            for index in range(len(model.root_events))
            if index not in coincident and index not in suppressed_sides
        ]
        if competing:
            tolerance = root_time_tolerance(event_time)
            left = max(current_time, event_time - tolerance)
            right = min(interpolate.interpolants[-1].t_max, event_time + tolerance)
            before = np.asarray(interpolate(left))
            after = np.asarray(interpolate(right))
            coincident.update(
                index
                for index in competing
                if _guard_crosses(
                    raw_guard(index, left, before),
                    raw_guard(index, right, after),
                    model.root_events[index].direction,
                )
            )
        terminal = False
        for event_index, event in enumerate(model.root_events):
            if event_index not in coincident:
                continue
            before_reset = current
            current = apply_root_reset(event, event_time, current)
            if not np.all(np.isfinite(current)):
                raise IntegrationError(
                    f"root reset {event.name!r} produced a non-finite state",
                    backend="scipy",
                    method=options.method,
                    interval=(current_time, event_time),
                    last_finite_state=tuple(float(value) for value in before_reset),
                    status="non_finite_state",
                )
            rearm_after_reset(event_index, event_time, current)
            occurrences.append(RootEventOccurrence(event_time, event.name))
            terminal = terminal or event.terminal
        if len(occurrences) > 1000:
            raise IntegrationError(
                "root event occurrence limit exceeded",
                backend="scipy",
                method=options.method,
                interval=(float(times[0]), event_time),
                last_finite_state=tuple(float(value) for value in current),
                status="event_limit",
            )
        if terminal:
            if capture is not None:
                capture.record_jump(event_time, before_crossing, current)
            if output_index < len(times) and times[output_index] == stop:
                output[output_index] = current
                output_index += 1
            break
        current_time = event_time
        if checkpoint_index < len(scheduled_stops) and event_time == stop_time:
            current = apply_scheduled_jumps(stop_time, current)
            checkpoint_index += 1
        if capture is not None:
            capture.record_jump(event_time, before_crossing, current)
        if output_index < len(times) and times[output_index] == stop:
            output[output_index] = current
            output_index += 1
    return times[:output_index], output[:output_index], tuple(occurrences)


def _solve_segmented(
    rhs: object,
    initial: np.ndarray,
    t_eval: np.ndarray,
    checkpoints: tuple[float, ...],
    jumps_by_time: dict[float, tuple[tuple[int, EventOperation, float], ...]],
    options: ScipySolverOptions,
    ivp_kwargs: Mapping[str, Any],
) -> np.ndarray:
    current_time = float(t_eval[0])
    current_values = np.asarray(initial, dtype=float)
    output = np.zeros((len(t_eval), len(initial)), dtype=float)
    index = 0
    stops = [
        t
        for t in checkpoints
        if not time_lt(t, current_time) and not time_lt(float(t_eval[-1]), t)
    ]
    if not stops or time_lt(stops[-1], float(t_eval[-1])):
        stops.append(float(t_eval[-1]))
    for stop in stops:
        start_index = index
        while index < len(t_eval) and time_lt(float(t_eval[index]), stop):
            index += 1
        targets = [float(t) for t in t_eval[start_index:index]]
        integrate_targets = [t for t in targets if not time_eq(t, current_time)]
        if not time_eq(current_time, stop) and options.fixed_step is not None:
            for output_position, target in enumerate(targets, start_index):
                current_values = _euler_to_time(
                    rhs, current_time, current_values, target, options.fixed_step
                )
                current_time = target
                output[output_position] = current_values
            current_values = _euler_to_time(
                rhs, current_time, current_values, stop, options.fixed_step
            )
        elif not time_eq(current_time, stop):
            result = solve_ivp(
                cast(Callable[[float, np.ndarray], np.ndarray], rhs),
                (current_time, stop),
                current_values,
                t_eval=[*integrate_targets, stop],
                **_segment_ivp_options(ivp_kwargs, current_time, stop, current_values),
            )
            record_solve_ivp_result(result)
            if not result.success:
                raise IntegrationError(
                    result.message,
                    backend="scipy",
                    method=options.method,
                    interval=(current_time, stop),
                    last_finite_state=last_finite_state(np.asarray(result.y).T),
                    status=result.status,
                )
            rows = iter(np.asarray(result.y).T[:-1])
            for i, target in enumerate(targets, start_index):
                output[i] = (
                    current_values if time_eq(target, current_time) else next(rows)
                )
            current_values = np.asarray(result.y).T[-1]
        else:
            output[start_index:index] = current_values
        current_time = stop
        for target_index, operation, value in jumps_by_time.get(stop, ()):
            current_values[target_index] = apply_event_operation(
                current_values[target_index], operation, value
            )
        while index < len(t_eval) and time_eq(float(t_eval[index]), stop):
            output[index] = current_values
            index += 1
    return output


def _euler_to_time(
    rhs: object,
    start: float,
    initial: np.ndarray,
    stop: float,
    step: float,
) -> np.ndarray:
    state = np.asarray(initial, dtype=float)
    time = start
    steps = 0
    while time < stop:
        steps += 1
        if steps > 1_000_000:
            raise ValueError("Euler integration exceeded its step budget")
        increment = min(step, stop - time)
        if time + increment <= time:
            raise ValueError("Euler step cannot advance model time")
        derivative = cast(Callable[[float, np.ndarray], np.ndarray], rhs)(time, state)
        state = state + increment * np.asarray(derivative, dtype=float)
        time += increment
    return state


def evaluate_derived(model: ModelIR, env: dict[str, float]) -> None:
    for derived in model.derived_values:
        env[derived.name] = eval_expression(derived.expression, env)


def _expression_python_optional(expression: ExpressionIR | None) -> str:
    return "None" if expression is None else _expression_python(expression)


def _expression_label(expression: ExpressionIR) -> str:
    return expression_label(expression)


def _expression_python(expression: ExpressionIR) -> str:
    if isinstance(expression, NumberIR):
        return repr(expression.value)
    if isinstance(expression, StringIR):
        return repr(expression.value)
    if isinstance(expression, NameIR):
        name = ".".join(expression.parts)
        if name == "t":
            return "env['time']"
        return f"env[{name!r}]"
    if isinstance(expression, UnaryOpIR):
        rendered_operand = _expression_python(expression.operand)
        if expression.operator is UnaryOperator.NOT:
            return f"(1.0 if ({rendered_operand}) == 0.0 else 0.0)"
        return f"({expression.operator.value}{rendered_operand})"
    if isinstance(expression, BinaryOpIR):
        left = _expression_python(expression.left)
        right = _expression_python(expression.right)
        if expression.operator is BinaryOperator.AND:
            # Python `and` short-circuits, so `right` still isn't evaluated
            # when `left` is falsy.
            return f"(1.0 if (({left}) != 0.0) and (({right}) != 0.0) else 0.0)"
        if expression.operator is BinaryOperator.OR:
            return f"(1.0 if (({left}) != 0.0) or (({right}) != 0.0) else 0.0)"
        if expression.operator in _COMPARISON_OPERATORS:
            return f"(1.0 if ({left}) {expression.operator.value} ({right}) else 0.0)"
        operator = (
            "**"
            if expression.operator is BinaryOperator.POWER
            else expression.operator.value
        )
        return f"({left} {operator} {right})"
    if isinstance(expression, FunctionCallIR):
        if expression.name == "previous_output":
            argument = expression.arguments[0]
            if not isinstance(argument, NameIR):
                raise ValueError("previous_output requires an output name")
            return f"previous_output({chr(46).join(argument.parts)!r})"
        if expression.name in FORCING_NAMES:
            return (
                f"_eval_forcing(env['time'], {_forcing_descriptor_python(expression)})"
            )
        if expression.name == "convert":
            return _expression_python(expression.arguments[0])
        if expression.name == "select":
            # Nested Python conditional expression, built from the back, so
            # it short-circuits like the interpreter.
            call_arguments = expression.arguments
            rendered = _expression_python(call_arguments[-1])
            for index in range(len(call_arguments) - 3, -1, -2):
                condition = _expression_python(call_arguments[index])
                value = _expression_python(call_arguments[index + 1])
                rendered = f"({value} if ({condition}) != 0.0 else {rendered})"
            return rendered
        if expression.name in {"max", "min"}:
            arguments = ", ".join(
                _expression_python(argument) for argument in expression.arguments
            )
            return f"{expression.name}({arguments})"
        if expression.name in MATH_BUILTINS:
            arguments = ", ".join(
                _expression_python(argument) for argument in expression.arguments
            )
            if expression.name == "clamp":
                return f"np.clip({arguments})"
            return f"{_MATH_NUMPY_NAME[expression.name]}({arguments})"
    msg = f"cannot generate Python for expression of type {type(expression).__name__}"
    raise TypeError(msg)


def _forcing_descriptor_python(
    expression: FunctionCallIR, *, timing_only: bool = False
) -> str:
    children = (
        ()
        if timing_only and expression.name not in {"repeat", "sequence"}
        else expression.arguments
    )
    arguments = ", ".join(
        _forcing_descriptor_python(argument, timing_only=timing_only)
        if isinstance(argument, FunctionCallIR) and argument.name in FORCING_NAMES
        else _expression_python(argument)
        for argument in children
    )
    if len(children) == 1:
        arguments += ","
    named = ", ".join(
        f"{name!r}: {_expression_python(argument)}"
        for name, argument in expression.named_arguments.items()
        if not timing_only or name in FORCING_TIMING_FIELDS
    )
    return f"({expression.name!r}, ({arguments}), {{{named}}})"


def _module_name(model_name: str) -> str:
    normalized = "".join(
        char.lower() if char.isalnum() else "_" for char in model_name
    ).strip("_")
    return normalized or "model"
