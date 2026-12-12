"""Bounded grid refinement for model-based metrics (not sampled-data metrics)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np

from kinedym.backends.dense_trajectory import DenseOutputOptions, validate_dense_model
from kinedym.backends.errors import IntegrationError
from kinedym.backends.native_ode import (
    NativeOdeModel,
    NativeValueSolverOptions,
    build_native_value_model,
)
from kinedym.backends.root_event_diagnostics import terminal_root_occurrence
from kinedym.instrumentation import (
    record_metric_compilation_fallback,
    record_metric_refinement_solve,
    record_native_metric_solve,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from kinedym.backends.numeric_plan import NumericPlan
    from kinedym.backends.scipy import ScipySolution, ScipySolverOptions
    from kinedym.ir import MetricIR, MetricTimesIR, ModelIR


DEFAULT_METRIC_MAX_POINTS = 100_001


type MetricSolverOptions = ScipySolverOptions | NativeValueSolverOptions


@dataclass(frozen=True, slots=True)
class MetricGridOptions:
    """Metric convergence tolerances, independent of ODE solver tolerances.

    Accept two successive refinements whose changes are no larger than
    ``atol + rtol * abs(value)`` for every metric. ``atol`` is in each
    metric's own units. ``max_step`` limits initial spacing in model time
    units; use it when a short-lived feature's duration is known. These
    are convergence estimates, not certified bounds on unsampled features.
    """

    rtol: float = 1e-4
    atol: float = 1e-8
    initial_intervals: int = 100
    max_refinements: int = 10
    max_points: int = DEFAULT_METRIC_MAX_POINTS
    max_step: float | None = None

    def __post_init__(self) -> None:
        for name in ("rtol", "atol"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"metric {name} must be finite and nonnegative")
        if self.rtol == self.atol == 0:
            raise ValueError("at least one metric tolerance must be positive")
        for name, minimum in (
            ("initial_intervals", 2),
            ("max_refinements", 2),
            ("max_points", 3),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"metric {name} must be an integer >= {minimum}")
        if self.max_step is not None and (
            not np.isfinite(self.max_step) or self.max_step <= 0
        ):
            raise ValueError("metric max_step must be finite and positive")


class MetricConvergenceError(RuntimeError):
    """The metric grid exhausted its budget without demonstrated convergence."""


def _check_metric_horizon(
    model: ModelIR, solution: ScipySolution, horizon: float
) -> None:
    trajectory = solution.trajectory
    if trajectory is not None:
        start, stop = trajectory.interval
        if start <= 0.0 and stop >= horizon:
            return
    elif len(solution.times) and solution.times[-1] >= horizon:
        return
    terminal = terminal_root_occurrence(model, solution.root_events)
    if terminal is not None:
        raise MetricConvergenceError(
            f"terminal root {terminal.name!r} at {terminal.time!r} "
            f"truncated the metric horizon ending at {horizon!r}"
        )
    raise MetricConvergenceError(
        f"solve truncated the metric horizon ending at {horizon!r}"
    )


def _event_grid_seeds(
    boundaries: set[float], horizon: float, *, resets: set[float] | None = None
) -> list[float]:
    ordered = sorted({0.0, horizon, *(t for t in boundaries if 0 <= t <= horizon)})
    seeds: list[float] = []
    for left, right in pairwise(ordered):
        # Resolve short transients even when the full horizon is much longer.
        fractions = (
            np.geomspace(1e-12, 1, 25)
            if resets is not None and left in resets
            else np.geomspace(1e-6, 1, 13)
        )
        seeds.extend(left + (right - left) * fractions[:-1])
        if resets is not None and right in resets:
            seeds.extend(right - (right - left) * np.geomspace(1e-12, 1, 25)[:-1])
        seeds.append(right)
        if right in boundaries:
            # Stay outside nominal schedule-time alignment on both sides.
            guard = 32 * np.finfo(float).eps * max(1.0, abs(right))
            if right - guard > left:
                seeds.append(right - guard)
            if right + guard < horizon:
                seeds.append(right + guard)
    return seeds


def native_metric_model_ir(model: ModelIR) -> ModelIR:
    from dataclasses import replace

    from kinedym.ir import NameIR, OutputIR

    validate_dense_model(model, fixed_step=None)
    # Metric resolution samples states and evaluates its own expressions.
    # The value ABI requires one output, so return the first physical state.
    return replace(model, outputs=(OutputIR((NameIR((model.states[0].name,)),)),))


def prepare_native_metric_model(
    model: ModelIR,
    options: NativeValueSolverOptions,
    *,
    output_mode: Literal["hard_stop", "interpolate"] = "hard_stop",
    cache_root: Path | None = None,
) -> NativeOdeModel:
    return build_native_value_model(
        native_metric_model_ir(model),
        options,
        output_mode=output_mode,
        cache_root=cache_root,
    )


def _solve_native_metric_grid(
    native: NativeOdeModel,
    times: list[float],
    parameters: Mapping[str, float],
    dense_output: DenseOutputOptions,
) -> ScipySolution:
    from kinedym.backends.scipy import ScipySolution, parameter_environment

    native.initialize(parameters)
    record_native_metric_solve()
    solution = native.solve(times, dense_output=dense_output)
    if solution.state_values is None or solution.trajectory is None:
        raise RuntimeError("native dense metric solve did not return captured states")
    return ScipySolution(
        times=solution.times,
        values=solution.state_values,
        state_names=solution.trajectory.state_names,
        root_events=solution.root_events,
        trajectory=solution.trajectory,
        parameter_values=tuple(parameter_environment(native.model, parameters).items()),
    )


def solve_native_dense_grid(
    model: ModelIR,
    times: list[float],
    parameters: Mapping[str, float],
    options: NativeValueSolverOptions,
    dense_output: DenseOutputOptions,
    *,
    output_mode: Literal["hard_stop", "interpolate"] = "hard_stop",
) -> ScipySolution:
    from dataclasses import replace

    from kinedym.provenance import build_run_metadata

    with prepare_native_metric_model(model, options, output_mode=output_mode) as native:
        solution = _solve_native_metric_grid(native, times, parameters, dense_output)
    metadata = build_run_metadata(
        model, solver="native-lsoda", integrator="LSODA", solver_options=options
    )
    return replace(
        solution,
        run_metadata=replace(
            metadata,
            solver_options=(
                *metadata.solver_options,
                ("output_mode", output_mode),
                ("dense_output", True),
                ("dense_max_steps", dense_output.max_steps),
            ),
        ),
    )


def resolve_metric_values(
    model: ModelIR,
    metrics: Sequence[MetricIR],
    parameters: Mapping[str, float],
    *,
    metric_times: MetricTimesIR = (),
    dose: float | None = None,
    options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    allow_unavailable: bool = False,
    numeric_plan: NumericPlan | None = None,
    compile_metrics: bool = True,
    output_seed: int = 0,
    dense_output: DenseOutputOptions | None = None,
    captured_solution: ScipySolution | None = None,
    native_model: NativeOdeModel | None = None,
) -> dict[str, float | None]:
    """Resolve each draw's horizon, boundaries and metric convergence separately.

    ``dense_output`` retains one bounded adaptive solve for all refinement
    grids. Root-event curve metrics also capture internally, using
    ``options.max_points`` as the step limit when no limit is supplied.
    Point metrics use the solver's requested observations.
    ``NativeValueSolverOptions`` selects native LSODA with dense capture.
    ``native_model`` reuses an open model prepared for these metric solves.
    A captured solution must include all nominal point times and the metric horizon.

    `numeric_plan` is an explicit, off-by-default experimental option (plan
    task A07): when given, one A06 RHS is compiled for `parameters` and
    reused across every refinement iteration below (each iteration only
    changes the time grid, never the parameters), instead of calling
    `solve_model` fresh each iteration -- and, separately (A07 follow-up),
    one compiled evaluator per metric expression is built once here and
    reused the same way, instead of `expression_time_series` recomputing
    every derived value in the model, through the interpreter, at every
    point of every refinement iteration for every metric (measured as the
    dominant remaining cost on a point/AUC/peak Monte Carlo task once the
    RHS itself was no longer the bottleneck). `numeric_plan` must already
    be built for `model` (`build_numeric_plan`); this function does not
    validate that, and does not fall back silently if it's wrong.

    `compile_metrics` isolates the two `numeric_plan` effects for
    measurement: `False` compiles the RHS (if `numeric_plan` is given) but
    always evaluates metric expressions through the interpreter, so a
    caller can measure "prepared RHS, interpreted metrics" separately from
    "prepared RHS, compiled metrics" (the default when a plan is given).
    It has no effect when `numeric_plan` is `None`.
    """
    from kinedym.analysis import _preflight_task_metrics, _task_metric_grid
    from kinedym.analysis_metrics import evaluate_metric, expression_time_series
    from kinedym.backends.scipy import (
        ScipySolution,
        _scheduled_bolus_events,
        eval_expression,
        parameter_environment,
        solution_parameter_environment,
        solve_model,
        state_vector_order,
    )
    from kinedym.forcing import forcing_boundary_side, forcing_discontinuities

    if not metrics:
        return {}
    from kinedym.stochastic_outputs import has_random_outputs, point_metric_values

    stochastic_readout = has_random_outputs(model, metrics)
    if stochastic_readout and (
        dense_output is not None
        or numeric_plan is not None
        or isinstance(solver_options, NativeValueSolverOptions)
    ):
        raise ValueError("stochastic readouts require ordinary SciPy point metrics")

    if captured_solution is not None:
        if (
            captured_solution.trajectory is None
            or dense_output is not None
            or solver_options is not None
            or numeric_plan is not None
            or stochastic_readout
        ):
            raise ValueError(
                "captured metric evaluation requires a deterministic trajectory"
            )
        parameters = solution_parameter_environment(
            model, captured_solution, parameters
        )
    if native_model is not None and not isinstance(
        solver_options, NativeValueSolverOptions
    ):
        raise ValueError("a prepared native model requires native solver options")
    if isinstance(solver_options, NativeValueSolverOptions):
        native_options = solver_options
        scipy_options = None
        if dense_output is None:
            raise ValueError("native metric resolution requires dense_output")
        if numeric_plan is not None:
            raise ValueError("native metric resolution builds its own numeric plan")
    else:
        native_options = None
        scipy_options = solver_options
    if dense_output is not None:
        if not isinstance(dense_output, DenseOutputOptions):
            raise TypeError("dense_output must be DenseOutputOptions or None")
        validate_dense_model(
            model,
            fixed_step=scipy_options.fixed_step if scipy_options else None,
            prepared=numeric_plan is not None,
        )
    elif stochastic_readout:
        if metric_times and all(metric.time is not None for metric in metrics):
            _task_metric_grid(model, metrics, parameters, metric_times=metric_times)
        return dict(
            point_metric_values(
                model, tuple(metrics), parameters, scipy_options, output_seed
            )
        )
    options = options or MetricGridOptions()
    curve_metrics = any(metric.time is None for metric in metrics)
    capture_roots = (
        curve_metrics
        and bool(model.root_events)
        and dense_output is None
        and captured_solution is None
    )
    if capture_roots:
        dense_output = DenseOutputOptions(max_steps=options.max_points)
    compiled_rhs = None
    compiled_metric_values: dict[str, Callable[[float, np.ndarray], float]] = {}
    if numeric_plan is not None:
        from kinedym.backends.numeric_rhs import compile_numeric_rhs

        compiled_rhs = compile_numeric_rhs(model, numeric_plan, parameters)
        if compile_metrics:
            from kinedym.backends.numeric_rhs import (
                NumericRHSError,
                compile_output_expression,
            )

            for metric in metrics:
                # `build_numeric_plan` validates the model, not this
                # task's metric expressions, so a metric can legitimately
                # use a builtin the RHS emitter's narrower function table
                # doesn't support (e.g. min/max, which the interpreted
                # path has always handled). Fall back to the interpreter
                # for that one metric rather than aborting every metric,
                # recording which metric and why (A03 instrumentation).
                try:
                    compiled_metric_values[metric.name] = compile_output_expression(
                        model, numeric_plan, metric.expression, parameters
                    ).value
                except NumericRHSError as error:
                    record_metric_compilation_fallback(metric.name, str(error))

    def solve_grid(times: list[float]) -> ScipySolution:
        if native_options is not None and dense_output is not None:
            if native_model is not None:
                return _solve_native_metric_grid(
                    native_model, times, parameters, dense_output
                )
            return solve_native_dense_grid(
                model, times, parameters, native_options, dense_output
            )
        if compiled_rhs is not None:
            from kinedym.backends.numeric_rhs import solve_compiled_rhs

            return solve_compiled_rhs(
                model,
                compiled_rhs,
                times,
                parameters,
                solver_options=scipy_options,
                dense_output=dense_output,
            )
        return solve_model(
            model,
            times,
            parameters,
            solver_options=scipy_options,
            dense_output=dense_output,
        )

    if not allow_unavailable or dose is not None:
        _preflight_task_metrics(metrics, dose)
    env = parameter_environment(model, parameters)
    captured = captured_solution
    trajectory = None if captured is None else captured.trajectory
    pre_reset = None
    grid = _task_metric_grid(
        model,
        metrics,
        environment=env,
        metric_times=metric_times,
        max_points=options.max_points,
    )
    if curve_metrics:
        base = grid
        horizon = float(base[-1])
        intervals = options.initial_intervals
        if options.max_step is not None:
            required = horizon / options.max_step
            if not np.isfinite(required) or required >= options.max_points:
                raise MetricConvergenceError("metric initial grid exceeds max_points")
            intervals = max(intervals, int(np.ceil(required)))
        if intervals + 1 > options.max_points:
            raise MetricConvergenceError("metric initial grid exceeds max_points")
        states = state_vector_order(model)
        boundaries: set[float] = set()
        boundaries.update(t for t, *_ in _scheduled_bolus_events(model, env, states))
        forcing_times = forcing_discontinuities(
            model,
            env,
            horizon,
            eval_expression,
            readouts=tuple(
                metric.expression for metric in metrics if metric.time is None
            ),
        )
        boundaries.update(forcing_times)
        uniform = np.linspace(0, horizon, intervals + 1)
        grid = np.unique([*base, *uniform, *_event_grid_seeds(boundaries, horizon)])
        if dense_output is not None and len(grid) <= options.max_points:
            try:
                captured = solve_grid(base.tolist())
            except IntegrationError as error:
                if (
                    capture_roots
                    and error.status == "dense_step_limit"
                    and error.interval is not None
                ):
                    raise MetricConvergenceError(
                        f"curve metrics for {model.name!r} exceeded the capture step "
                        f"limit of {options.max_points} at time {error.interval[1]}"
                    ) from error
                raise
            trajectory = captured.trajectory
            if trajectory is None:
                raise RuntimeError("dense metric solve did not return a trajectory")
        if captured is not None and trajectory is not None:
            _check_metric_horizon(model, captured, horizon)
            reset_times = set(trajectory.reset_times)
            if reset_times:
                boundaries.update(reset_times)
                grid = np.unique(
                    [
                        *base,
                        *uniform,
                        *_event_grid_seeds(boundaries, horizon, resets=reset_times),
                    ]
                )
                if len(grid) > options.max_points:
                    raise MetricConvergenceError(
                        f"metric grid exceeds max_points={options.max_points} while "
                        f"resolving {len(reset_times)} reset boundaries through time "
                        f"{horizon} in {model.name!r}"
                    )
            left_boundaries = reset_times.union(forcing_times)
            if left_boundaries:
                exact_times = np.asarray(
                    sorted(t for t in left_boundaries if 0 < t <= horizon)
                )
                pre_reset = ScipySolution(
                    times=exact_times,
                    values=trajectory.sample(exact_times, side="pre"),
                    state_names=trajectory.state_names,
                )
    if captured_solution is not None and trajectory is not None:
        _check_metric_horizon(model, captured_solution, float(grid[-1]))
        if any(
            float(eval_expression(metric.time, env)) not in captured_solution.times
            for metric in metrics
            if metric.time is not None
        ):
            raise ValueError("captured solution lacks a requested point metric time")
    previous: dict[str, float | None] | None = None
    stable = 0
    global_stable = 0
    last_global = True
    peak_names = {
        m.name for m in metrics if m.time is None and m.function in {"cmax", "tmax"}
    }
    metric_parameters = dict(parameters)
    failures = ""
    for refinement in range(options.max_refinements + 1):
        if len(grid) > options.max_points:
            raise MetricConvergenceError(
                f"metric grid exceeds max_points={options.max_points}; {failures}"
            )
        if trajectory is None:
            if refinement > 0:
                record_metric_refinement_solve()
            solution = solve_grid(grid.tolist())
            _check_metric_horizon(model, solution, float(grid[-1]))
        else:
            solution = ScipySolution(
                times=grid,
                values=trajectory.sample(grid),
                state_names=trajectory.state_names,
            )
        values: dict[str, float | None] = {}
        peak_failures = []
        peak_probes: list[float] = []
        for metric in metrics:
            # Keep the solver's nominal-time alignment for requested points.
            metric_solution = (
                captured
                if captured is not None and metric.time is not None
                else solution
            )
            with forcing_boundary_side("post" if metric.time is None else None):
                series = expression_time_series(
                    model,
                    metric_solution,
                    metric.expression,
                    parameters=metric_parameters,
                    compiled_value=compiled_metric_values.get(metric.name),
                )
            if pre_reset is not None and metric.time is None:
                left_limits = series.values.copy()
                with forcing_boundary_side("pre"):
                    pre_values = expression_time_series(
                        model,
                        pre_reset,
                        metric.expression,
                        parameters=metric_parameters,
                        compiled_value=compiled_metric_values.get(metric.name),
                    ).values
                    left_limits[np.searchsorted(grid, pre_reset.times)] = pre_values
                series = replace(series, pre_values=left_limits)
            result = evaluate_metric(
                model,
                metric,
                metric_solution,
                parameters=metric_parameters,
                dose=dose,
                _series=series,
            )
            if result.value is None and allow_unavailable:
                values[metric.name] = None
                continue
            if result.value is None or not np.isfinite(result.value):
                raise ValueError(f"metric {metric.name!r} is unavailable or non-finite")
            values[metric.name] = float(result.value)
            if metric.name not in peak_names:
                continue
            pre_values = (
                series.values if series.pre_values is None else series.pre_values
            )
            index = int(np.argmax(np.maximum(series.values, pre_values)))
            if index == 0 or index == len(grid) - 1:
                continue
            left, peak, right = grid[index - 1 : index + 2]
            if metric.function == "tmax":
                resolution = right - left
                scale = abs(peak)
            else:
                peak_value = max(series.values[index], pre_values[index])
                neighbor_values = series.values[index - 1], pre_values[index + 1]
                # One-sided guards intentionally straddle jumps. Their height
                # difference must not be mistaken for unresolved smooth curvature.
                guard = 32 * np.finfo(float).eps * max(1.0, abs(peak))
                drops = [
                    float(peak_value - value)
                    for neighbor, value, side_peak in zip(
                        (index - 1, index + 1),
                        neighbor_values,
                        (pre_values[index], series.values[index]),
                        strict=True,
                    )
                    if side_peak == peak_value and abs(grid[neighbor] - peak) > guard
                ]
                resolution = max(drops, default=0.0)
                scale = abs(float(peak_value))
            if resolution > options.atol + options.rtol * scale:
                peak_failures.append(metric.name)
            # A stationary sampled maximum is not evidence of a resolved peak.
            # Probe both neighboring intervals more densely on every refinement.
            peak_probes.extend(
                (
                    left + (peak - left) * 0.25,
                    left + (peak - left) * 0.5,
                    left + (peak - left) * 0.75,
                    peak + (right - peak) * 0.25,
                    peak + (right - peak) * 0.5,
                    peak + (right - peak) * 0.75,
                )
            )
        if not curve_metrics:
            return values
        if previous is not None:
            unconverged = []
            for name, value in values.items():
                old = previous[name]
                if value is None or old is None:
                    changed = value != old
                else:
                    changed = abs(value - old) > options.atol + options.rtol * abs(
                        value
                    )
                if changed:
                    unconverged.append(name)
            if set(unconverged) - peak_names:
                global_stable = 0
            elif last_global:
                global_stable += 1
            unconverged = sorted(set(unconverged) | set(peak_failures))
            stable = stable + 1 if not unconverged else 0
            if stable >= 2:
                return values
            failures = "unconverged metrics: " + ", ".join(unconverged)
        previous = values
        if refinement < options.max_refinements:
            # Once whole-curve metrics have passed two global refinements,
            # concentrate further work on unresolved peak neighborhoods.
            last_global = not (global_stable >= 2 and peak_probes)
            additions = (
                np.concatenate((grid[:-1] + np.diff(grid) / 2, peak_probes))
                if last_global
                else np.asarray(peak_probes)
            )
            if len(grid) + len(additions) > options.max_points:
                raise MetricConvergenceError(
                    f"metric refinement exceeds max_points={options.max_points}; "
                    f"{failures}"
                )
            grid = np.unique(np.concatenate((grid, additions)))
    raise MetricConvergenceError(
        f"metric grid did not converge after {options.max_refinements} refinements; "
        f"{failures}"
    )
