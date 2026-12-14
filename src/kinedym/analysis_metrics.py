from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from kinedym.backends.dense_trajectory import DenseOutputOptions
from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.backends.scipy import (
    ScipySolution,
    ScipySolverOptions,
    eval_expression,
    evaluate_derived,
    parameter_environment,
    scipy_integrator,
    solution_parameter_environment,
)
from kinedym.expression_format import expression_label
from kinedym.ir import (
    ExpressionIR,
    FunctionCallIR,
    MetricIR,
    MetricTimesIR,
    ModelIR,
    NameIR,
    NumberIR,
    ScenarioTaskIR,
)
from kinedym.metric_resolution import MetricGridOptions, resolve_metric_values
from kinedym.numerical_configuration import (
    declared_numerical_values,
    forward_numerical_options,
    numerical_options,
)
from kinedym.parser.execution import FORWARD_INTEGRATION_OPTIONS
from kinedym.parser.forward_numerics import read_numerical_value
from kinedym.pk_metrics import (
    METRIC_FUNCTION_NAMES,
    METRIC_FUNCTIONS,
    MetricFunction,
    PKMetricSummary,
    TerminalRegression,
    TimeSeries,
    summarize_pk_series,
    terminal_elimination_rate_constant,
)
from kinedym.provenance import (
    RunMetadata,
    RunSolver,
    build_run_metadata,
    json_ready,
    model_sha256,
)
from kinedym.result_table import ResultColumn, ResultTable
from kinedym.stochastic_outputs import (
    commit_outputs,
    has_random_outputs,
    output_context,
)
from kinedym.study_models import ConfigurationValue
from kinedym.units import default_unit_system, display_unit_text

if TYPE_CHECKING:
    from pandas import DataFrame

__all__ = [
    "METRIC_FUNCTIONS",
    "METRIC_FUNCTION_NAMES",
    "AnalysisMetricResult",
    "AnalysisTaskResult",
    "MetricFunction",
    "MetricValue",
    "PKMetricSummary",
    "TerminalRegression",
    "TimeSeries",
    "evaluate_metric",
    "expression_label",
    "expression_time_series",
    "metric_at_time",
    "metric_results_table",
    "run_scenario_task",
    "summarize_pk_series",
    "terminal_elimination_rate_constant",
]


@dataclass(frozen=True, slots=True)
class MetricValue:
    """Self-describing metric value shared by analysis result adapters."""

    name: str
    value: float | None
    unit: str | None = None
    model_name: str | None = None
    time_unit: str | None = None
    function: str | None = None
    expression: str | None = None
    options: Mapping[str, object] = field(default_factory=dict)
    provenance: Mapping[str, object] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "model_name": self.model_name,
            "time_unit": self.time_unit,
            "function": self.function,
            "expression": self.expression,
            # Keep the historical field while callers migrate to the common
            # `expression` name used by MetricValue.
            "expression_label": self.expression,
            "options": dict(self.options),
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True, slots=True)
class AnalysisMetricResult:
    name: str
    #: a `METRIC_FUNCTIONS` key (`auc`, `cmax`, ...) or `"at_time"` for a
    #: `name = <expression> at <time>` point evaluation.
    function: str
    expression_label: str
    value: float | None
    #: The unit `value` is expressed in: the `name [unit] = ...` target when
    #: one was given, otherwise the metric's natural unit. `None` when it
    #: could not be resolved (an un-annotated dimension, or a dose-dependent
    #: metric).
    unit: str | None = None

    def as_metric_value(
        self,
        *,
        model_name: str | None = None,
        time_unit: str | None = None,
        provenance: Mapping[str, object] | None = None,
    ) -> MetricValue:
        return MetricValue(
            name=self.name,
            value=self.value,
            unit=self.unit,
            model_name=model_name,
            time_unit=time_unit,
            function=self.function,
            expression=self.expression_label,
            provenance=provenance or {},
        )

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "function": self.function,
            "expression_label": self.expression_label,
            "value": self.value,
            "unit": self.unit,
        }


@dataclass(frozen=True, slots=True)
class ScenarioMetricProvenance:
    mode: Literal["trajectory", "dense_trajectory", "adaptive_grid", "point_readout"]
    parameter_values: tuple[tuple[str, float], ...]
    domains: tuple[tuple[str, tuple[float, float]], ...]
    grid_options: MetricGridOptions | None
    dense_max_steps: int | None
    dose: float | None
    output_seed: int | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "parameter_values": dict(self.parameter_values),
            "domains": {name: list(domain) for name, domain in self.domains},
            "grid_options": json_ready(self.grid_options),
            "dense_max_steps": self.dense_max_steps,
            "dose": self.dose,
            **(
                {"output_randomness": {"algorithm": "PCG64", "seed": self.output_seed}}
                if self.output_seed is not None
                else {}
            ),
        }


@dataclass(frozen=True, slots=True)
class AnalysisTaskResult:
    task_name: str
    model_name: str
    metrics: tuple[AnalysisMetricResult, ...]
    time_unit: str | None = None
    run_metadata: RunMetadata | None = None
    metric_provenance: ScenarioMetricProvenance | None = None

    def table(self) -> ResultTable:
        """Give the metric names, values, and units."""
        return metric_result_table(self.metrics)

    def to_pandas(self) -> DataFrame:
        """Convert the metrics table to a pandas DataFrame."""
        return self.table().to_pandas()

    def metric_values(self) -> tuple[MetricValue, ...]:
        """Return the task metrics through the common self-describing API."""
        return tuple(
            metric.as_metric_value(
                model_name=self.model_name,
                time_unit=self.time_unit,
                provenance={
                    "task_name": self.task_name,
                    "model_name": self.model_name,
                },
            )
            for metric in self.metrics
        )

    def to_json(self) -> dict[str, object]:
        return {
            "task_name": self.task_name,
            "model_name": self.model_name,
            "time_unit": self.time_unit,
            "metrics": [metric.to_json() for metric in self.metric_values()],
            **(
                {"metric_provenance": self.metric_provenance.to_json()}
                if self.metric_provenance is not None
                else {}
            ),
            "run_metadata": (
                None if self.run_metadata is None else self.run_metadata.to_json()
            ),
        }


def metric_result_table(metrics: tuple[AnalysisMetricResult, ...]) -> ResultTable:
    return ResultTable(
        (ResultColumn("name"), ResultColumn("value"), ResultColumn("unit")),
        tuple(
            (
                metric.name,
                metric.value,
                None if metric.unit is None else display_unit_text(metric.unit),
            )
            for metric in metrics
        ),
    )


def expression_time_series(
    model: ModelIR,
    solution: ScipySolution,
    expression: ExpressionIR,
    *,
    parameters: dict[str, float] | None = None,
    compiled_value: Callable[[float, np.ndarray], float] | None = None,
    output_seed: int = 0,
) -> TimeSeries:
    """Evaluate `expression` at every point of `solution`.

    `compiled_value` is an explicit, off-by-default fast path (plan task
    A07 follow-up): a function built by
    `backends.numeric_rhs.compile_output_expression`, restricted to only
    `expression`'s own dependencies and using local variables rather than
    a per-point environment dict -- unlike the default interpreted path
    below, which rebuilds the full parameter/derived-value environment from
    scratch at every point regardless of what `expression` actually needs.
    Both paths apply the same non-finite check with the same error message,
    and the same error-scope split: derived-value evaluation is unwrapped
    (ambient errstate, so e.g. underflow quietly becomes 0.0) and only the
    final expression evaluation is strict (`errstate(all="raise")`) --
    `compile_output_expression` builds that split into the generated
    function itself, so it is not repeated here.
    """
    parameter_env = solution_parameter_environment(model, solution, parameters)
    if compiled_value is not None:
        values = []
        for time, state_values in zip(solution.times, solution.values, strict=True):
            value = float(compiled_value(float(time), state_values))
            if not np.isfinite(value):
                raise ValueError(
                    f"metric {expression_label(expression)!r} is non-finite "
                    f"at time {time}"
                )
            values.append(value)
        return TimeSeries(
            name=expression_label(expression),
            times=solution.times.copy(),
            values=np.asarray(values, dtype=float),
        )
    values = []
    with output_context(output_seed):
        for time, state_values in zip(solution.times, solution.values, strict=True):
            env = dict(parameter_env)
            env["time"] = float(time)
            env.update(dict(zip(solution.state_names, state_values, strict=True)))
            evaluate_derived(model, env)
            with np.errstate(all="raise"):
                value = float(eval_expression(expression, env))
            if not np.isfinite(value):
                raise ValueError(
                    f"metric {expression_label(expression)!r} is non-finite "
                    f"at time {time}"
                )
            values.append(value)
            commit_outputs(env)
    return TimeSeries(
        name=expression_label(expression),
        times=solution.times.copy(),
        values=np.asarray(values, dtype=float),
    )


def metric_at_time(
    series: TimeSeries,
    time: float,
    *,
    extrapolation: Literal["error", "hold"] = "error",
) -> float:
    """Interpolate a sampled metric inside its time domain.

    Endpoint holding is available only when explicitly requested.
    """
    if not np.isfinite(time):
        raise ValueError("metric query time must be finite")
    times = np.asarray(series.times, dtype=float)
    values = np.asarray(series.values, dtype=float)
    if times.ndim != 1 or values.ndim != 1 or len(times) != len(values):
        raise ValueError("point metric times and values must be matching vectors")
    if len(times) == 0 or not np.all(np.isfinite(times)):
        raise ValueError("point metric times must be finite and nonempty")
    if np.any(np.diff(times) <= 0):
        raise ValueError("point metric times must be strictly increasing")
    if not np.all(np.isfinite(values)):
        raise ValueError("point metric values must be finite")
    if extrapolation not in {"error", "hold"}:
        raise ValueError(f"unknown point metric extrapolation {extrapolation!r}")
    if extrapolation == "error" and (time < times[0] or time > times[-1]):
        raise ValueError("metric query time is outside the sampled time range")
    return float(np.interp(time, times, values))


def scenario_parameters(
    model: ModelIR,
    task: ScenarioTaskIR,
    parameters: dict[str, float],
) -> dict[str, float]:
    """Evaluate all scenario overrides against the original parameter environment."""
    if not task.parameter_overrides:
        return parameters
    environment = parameter_environment(model, parameters)
    return {
        **parameters,
        **{
            name: float(eval_expression(expression, environment))
            for name, expression in task.parameter_overrides.items()
        },
    }


def resolved_scenario_metrics(
    task: ScenarioTaskIR, values: Mapping[str, float | None]
) -> tuple[AnalysisMetricResult, ...]:
    # The resolver has already applied each declared result scale.
    return tuple(
        AnalysisMetricResult(
            metric.name,
            "at_time" if metric.time is not None else metric.function,
            expression_label(metric.expression),
            values[metric.name],
            metric.resolved_unit,
        )
        for metric in task.metrics
    )


def scenario_integration_options(
    model: ModelIR, task: ScenarioTaskIR, parameters: Mapping[str, float]
) -> ScipySolverOptions:
    return numerical_options(scenario_integration_values(model, task, parameters))[0]


def scenario_integration_values(
    model: ModelIR, task: ScenarioTaskIR, parameters: Mapping[str, float]
) -> tuple[ConfigurationValue, ...]:
    """Evaluate scenario expressions in the same setting schema as forward sweeps."""
    environment = parameter_environment(model, parameters)
    backend = task.integration_backend or "scipy"
    unknown = task.integration_options.keys() - FORWARD_INTEGRATION_OPTIONS[backend]
    if unknown:
        raise ValueError(
            "unknown scenario integration setting(s): " + ", ".join(sorted(unknown))
        )
    settings = [ConfigurationValue("solver.backend", backend)]
    units = default_unit_system()
    for name, expression in task.integration_options.items():
        key = f"solver.{name}"
        literal = (
            isinstance(expression, NumberIR)
            or name in {"method", "vectorized"}
            or (
                name == "atol"
                and isinstance(expression, FunctionCallIR)
                and expression.name in {"vector", "tolerances"}
            )
            or (
                isinstance(expression, NameIR)
                and expression.parts in {("adaptive",), ("none",), ("infinity",)}
            )
        )
        if not literal:
            expression = NumberIR(float(eval_expression(expression, environment)))
        settings.append(
            ConfigurationValue(
                key, read_numerical_value(key, name, expression, model.time_unit, units)
            )
        )
    return tuple(settings)


def scenario_metric_times(task: ScenarioTaskIR) -> MetricTimesIR:
    """Use explicit metric bounds or the scenario's report bounds for curves."""
    if task.metric_times or all(metric.time is not None for metric in task.metrics):
        return task.metric_times
    if (schedule := task.output_schedule) is not None:
        if schedule.until is not None:
            return (schedule.until,)
        return schedule.times
    return tuple(
        time
        for report in task.reports
        for time in (*report.at_times, report.until)
        if time is not None
    )


def scenario_metric_options(task: ScenarioTaskIR) -> MetricGridOptions:
    """Resolve the task's authored metric settings against the shared defaults."""
    if not task.numerical_settings:
        return MetricGridOptions()
    return numerical_options(declared_numerical_values(task.numerical_settings))[1]


def run_scenario_task(
    model: ModelIR,
    task: ScenarioTaskIR,
    solution: ScipySolution | None = None,
    *,
    parameters: dict[str, float] | None = None,
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: ScipySolverOptions | NativeValueSolverOptions | None = None,
    dense_output: DenseOutputOptions | None = None,
) -> AnalysisTaskResult:
    """Evaluate a supplied trajectory, or solve with metric error control.

    Omit ``solution`` for adaptive metric resolution. Pass ``dense_output`` to
    sample all refinement grids from one bounded solve. The native LSODA value
    solver uses bounded dense capture with default limits when ``dense_output``
    is omitted. Supplied solutions use their observation arrays, recorded binding
    and solver metadata. Scenario overrides take precedence over caller parameters,
    and those effective overrides must agree with a recorded binding.
    """
    from kinedym.analysis import _task_metric_grid

    parameters = scenario_parameters(model, task, parameters or {})
    curve_metrics = any(metric.time is None for metric in task.metrics)
    grid_options = metric_options or scenario_metric_options(task)
    capture_limit = dense_output.max_steps if dense_output is not None else None
    metric_times = scenario_metric_times(task)
    metric_model = replace(model, outputs=task.reports) if task.reports else model
    output_seed = (
        0 if task.metrics and has_random_outputs(metric_model, task.metrics) else None
    )
    if solution is None:
        if solver_options is None and (
            task.integration_options or task.integration_backend
        ):
            solver_options = forward_numerical_options(
                scenario_integration_values(model, task, parameters)
            )[0]
        if (
            isinstance(solver_options, NativeValueSolverOptions)
            and dense_output is None
        ):
            dense_output = DenseOutputOptions()
            capture_limit = dense_output.max_steps
        values = resolve_metric_values(
            metric_model,
            task.metrics,
            parameters,
            metric_times=metric_times,
            dose=dose,
            options=grid_options,
            solver_options=solver_options,
            allow_unavailable=True,
            dense_output=dense_output,
        )
        results = resolved_scenario_metrics(task, values)
        bindings = parameter_environment(metric_model, parameters)
        grid = (
            _task_metric_grid(
                metric_model,
                task.metrics,
                metric_times=metric_times,
                environment=bindings,
                max_points=grid_options.max_points,
            )
            if task.metrics
            else np.asarray([0.0])
        )
        interval = (float(grid[0]), float(grid[-1]))
        if curve_metrics and model.root_events and capture_limit is None:
            capture_limit = grid_options.max_points
    else:
        if (
            metric_options is not None
            or solver_options is not None
            or dense_output is not None
        ):
            raise ValueError("omit solution to use metric, solver or dense options")
        readout_model = model
        if (
            task.reports
            and solution.run_metadata is not None
            and solution.run_metadata.model_sha256 == model_sha256(metric_model)
        ):
            readout_model = metric_model
        parameters = solution_parameter_environment(readout_model, solution, parameters)
        bindings = parameters
        interval = (
            (float(solution.times[0]), float(solution.times[-1]))
            if solution.times.size
            else (0.0, 0.0)
        )
        results = tuple(
            evaluate_metric(
                readout_model, metric, solution, parameters=parameters, dose=dose
            )
            for metric in task.metrics
        )
    if solution is not None and solution.run_metadata is not None:
        run_metadata = solution.run_metadata
    elif solution is not None:
        run_metadata = build_run_metadata(
            model, solver="supplied", integrator="supplied-trajectory"
        )
    else:
        effective_options = solver_options or ScipySolverOptions()
        solver: RunSolver
        if isinstance(effective_options, NativeValueSolverOptions):
            solver, integrator = "native-lsoda", "LSODA"
        else:
            solver = "scipy"
            integrator = scipy_integrator(metric_model, effective_options)
        run_metadata = build_run_metadata(
            metric_model,
            solver=solver,
            integrator=integrator if task.metrics else "not-run",
            solver_options=effective_options,
            seed=output_seed,
        )
        if capture_limit is not None and task.metrics:
            run_metadata = replace(
                run_metadata,
                solver_options=(
                    *run_metadata.solver_options,
                    ("dense_output", True),
                    ("dense_max_steps", capture_limit),
                    ("metric_grid_source", "dense_trajectory"),
                    *(
                        (
                            f"metric_{item.name}",
                            json_ready(getattr(grid_options, item.name)),
                        )
                        for item in fields(grid_options)
                    ),
                ),
            )
    provenance = None
    if task.metrics:
        mode: Literal[
            "trajectory", "dense_trajectory", "adaptive_grid", "point_readout"
        ]
        if solution is not None:
            mode = "trajectory"
        elif capture_limit is not None:
            mode = "dense_trajectory"
        else:
            mode = "adaptive_grid" if curve_metrics else "point_readout"
        domains = []
        for metric in task.metrics:
            domain = interval
            if metric.time is not None:
                time = float(eval_expression(metric.time, bindings))
                domain = (time, time)
            domains.append((metric.name, domain))
        provenance = ScenarioMetricProvenance(
            mode,
            tuple(bindings.items()),
            tuple(domains),
            grid_options if curve_metrics and solution is None else None,
            capture_limit,
            dose,
            output_seed,
        )
    return AnalysisTaskResult(
        task_name=task.name,
        model_name=model.name,
        metrics=results,
        time_unit=model.time_unit,
        run_metadata=run_metadata,
        metric_provenance=provenance,
    )


def evaluate_metric(
    model: ModelIR,
    metric: MetricIR,
    solution: ScipySolution,
    *,
    parameters: dict[str, float] | None = None,
    dose: float | None = None,
    compiled_value: Callable[[float, np.ndarray], float] | None = None,
    _series: TimeSeries | None = None,
) -> AnalysisMetricResult:
    series = _series
    if series is None:
        series = expression_time_series(
            model,
            solution,
            metric.expression,
            parameters=parameters,
            compiled_value=compiled_value,
        )
    if metric.time is not None:
        env = solution_parameter_environment(model, solution, parameters)
        time = float(eval_expression(metric.time, env))
        return AnalysisMetricResult(
            name=metric.name,
            function="at_time",
            expression_label=series.name,
            value=_scaled(metric_at_time(series, time), metric.result_scale),
            unit=metric.resolved_unit,
        )
    function = METRIC_FUNCTIONS[metric.function]
    return AnalysisMetricResult(
        name=metric.name,
        function=function.name,
        expression_label=series.name,
        value=_scaled(function.compute(series, dose=dose), metric.result_scale),
        unit=metric.resolved_unit,
    )


def _scaled(value: float | None, scale: float) -> float | None:
    return None if value is None else value * scale


def metric_results_table(
    result: AnalysisTaskResult,
) -> list[dict[str, str | float | None]]:
    return [
        {
            "task": result.task_name,
            "model": result.model_name,
            "metric": metric.name,
            "function": metric.function,
            "expression": metric.expression_label,
            "value": metric.value,
            "unit": metric.unit,
        }
        for metric in result.metrics
    ]
