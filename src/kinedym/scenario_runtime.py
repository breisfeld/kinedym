"""Shared scenario compilation, time grids and numerical result serialization."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from kinedym.analysis_metrics import scenario_parameters
from kinedym.backends import (
    DEFAULT_SCIPY_SOLVER_OPTIONS,
    DenseOutputOptions,
    ScipySolution,
    ScipySolverOptions,
    eval_expression,
    evaluate_outputs,
    parameter_environment,
    solve_model,
)
from kinedym.backends.scipy import (
    scipy_integrator,
    scipy_solve_ivp_options,
    state_vector_order,
)
from kinedym.compiler import compile_source
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity, FailureCategory
from kinedym.expression_format import expression_label
from kinedym.ir import ModelIR, OutputIR, OutputScheduleIR, ProgramIR, ScenarioTaskIR
from kinedym.provenance import numerical_settings_json
from kinedym.source import SourceFile
from kinedym.study_repository import StudyRepositoryError

if TYPE_CHECKING:
    from kinedym.backends.native_ode import NativeValueSolverOptions

EXECUTION_ERRORS = (
    ArithmeticError,
    ImportError,
    IndexError,
    KeyError,
    NotImplementedError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)
DEFAULT_REPORT_POINTS = 101


class ScenarioValidationError(StudyRepositoryError):
    def __init__(self, diagnostics: tuple[Diagnostic, ...]):
        self.diagnostics = diagnostics
        super().__init__("; ".join(item.located_message() for item in diagnostics))

    @property
    def category(self) -> FailureCategory | None:
        categories = {
            item.category
            for item in self.diagnostics
            if item.severity is DiagnosticSeverity.ERROR
        }
        return next(iter(categories)) if len(categories) == 1 else None


def checked_scenario_program(
    source: SourceFile,
    *,
    task_name: str | None = None,
    loaded_sources: dict[str, str] | None = None,
) -> tuple[ModelIR, ProgramIR, tuple[Diagnostic, ...]]:
    built = compile_source(source, loaded_sources=loaded_sources)
    diagnostics = list(built.diagnostics)
    if built.value is None or not built.ok:
        raise ScenarioValidationError(tuple(diagnostics))
    if task_name is None:
        model = single_model(built.value, diagnostics)
    else:
        target = select_scenario_task(built.value, task_name).model
        model = next(item for item in built.value.models if item.name == target)
    if model is None:
        raise ScenarioValidationError(tuple(diagnostics))
    return model, built.value, tuple(diagnostics)


def select_scenario_task(program: ProgramIR, name: str) -> ScenarioTaskIR:
    tasks = tuple(item for item in program.scenario_tasks if item.name == name)
    if len(tasks) != 1:
        raise StudyRepositoryError(f"expected one scenario named {name!r}")
    return tasks[0]


def scheduled_scenario_model(
    model: ModelIR, task: ScenarioTaskIR
) -> tuple[ModelIR, dict[str, float]]:
    sampling_model = replace(model, outputs=task.reports) if task.reports else model
    return sampling_model, scenario_parameters(model, task, {})


def dense_scenario_task(program: ProgramIR, model: ModelIR) -> ScenarioTaskIR:
    tasks = tuple(task for task in program.scenario_tasks if task.model == model.name)
    if len(tasks) != 1 or not tasks[0].metrics:
        raise StudyRepositoryError(
            "dense metrics require exactly one declared scenario with metrics"
        )
    return tasks[0]


def single_model(
    program: ProgramIR,
    diagnostics: list[Diagnostic],
) -> ModelIR | None:
    if len(program.models) == 1:
        return program.models[0]
    diagnostics.append(
        Diagnostic(
            code="CLI001",
            severity=DiagnosticSeverity.ERROR,
            message=(
                "build/run currently requires exactly one model in the "
                f"source file, found {len(program.models)}"
            ),
            category=FailureCategory.SOURCE,
        )
    )
    return None


def require_bounded_root_steps(
    model: ModelIR,
    options: ScipySolverOptions | NativeValueSolverOptions,
    diagnostics: list[Diagnostic],
) -> bool:
    if model.root_events and (options.max_step is None or math.isinf(options.max_step)):
        diagnostics.append(
            Diagnostic(
                code="CLI014",
                severity=DiagnosticSeverity.ERROR,
                message=(
                    "root-event models require finite --max-step to resolve "
                    "the fastest expected guard variation"
                ),
                category=FailureCategory.SOLVER,
            )
        )
        return False
    return True


@dataclass(frozen=True, slots=True)
class ScenarioReportGrid:
    output: str
    unit: str | None
    times: tuple[float, ...] = ()
    every: float | None = None
    point_count: int = 0
    until: float | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "output": self.output,
            "unit": self.unit,
            "times": list(self.times),
            "every": self.every,
            "point_count": self.point_count,
            "last_time": (
                self.until
                if self.until is not None
                else self.times[-1]
                if self.every is None
                else self.every * (self.point_count - 1)
            ),
        }


@dataclass(frozen=True, slots=True)
class ScenarioTimeGrid:
    """Normalized requested times with compact regular and count-based grids."""

    time_unit: str
    fallback_points: int | None
    explicit_times: tuple[float, ...] = (0.0,)
    periodic_schedules: tuple[tuple[float, int], ...] = ()
    reports: tuple[ScenarioReportGrid, ...] = ()
    fallback_until: float | None = None
    from_metrics: bool = False
    from_model_outputs: bool = False
    count_schedules: tuple[tuple[int, float], ...] = ()

    @property
    def is_scheduled(self) -> bool:
        return bool(self.reports) or self.from_metrics or self.from_model_outputs

    @property
    def last_time(self) -> float:
        if self.fallback_points is not None:
            return self._requested_until()
        return max(
            self.explicit_times[-1],
            max((end for _, end in self.count_schedules), default=0.0),
            max(
                (
                    interval * last_index
                    for interval, last_index in self.periodic_schedules
                ),
                default=0.0,
            ),
        )

    def sample_times(self) -> np.ndarray:
        if self.fallback_points is not None:
            return np.linspace(0.0, self._requested_until(), self.fallback_points)
        scheduled = set(self.explicit_times)
        for interval, last_index in self.periodic_schedules:
            scheduled.update(index * interval for index in range(last_index + 1))
        for count, end in self.count_schedules:
            scheduled.update(np.linspace(0.0, end, count).tolist())
        ordered = sorted(scheduled)
        merged = [ordered[0]]
        for time in ordered[1:]:
            previous = merged[-1]
            if time - previous > 1e-12 * previous:
                merged.append(time)
        return np.asarray(merged, dtype=float)

    def _requested_until(self) -> float:
        if self.fallback_until is None:
            raise ValueError("an evenly spaced report grid requires an end time")
        return self.fallback_until

    def preview_count(self) -> int | None:
        if self.fallback_points is not None:
            return self.fallback_points
        if self.explicit_times == (0.0,):
            if len(self.periodic_schedules) == 1 and not self.count_schedules:
                _, last_index = self.periodic_schedules[0]
                return last_index + 1 if last_index < 10**12 else None
            if len(self.count_schedules) == 1 and not self.periodic_schedules:
                return self.count_schedules[0][0]
        candidates = (
            len(self.explicit_times)
            + sum(last_index for _, last_index in self.periodic_schedules)
            + sum(count - 1 for count, _ in self.count_schedules)
        )
        # Large merged grids are expanded by the runner, outside the editor.
        return len(self.sample_times()) if candidates <= 10_000 else None

    def summary(self, requested_times: np.ndarray | None = None) -> dict[str, object]:
        source = "output_points"
        if self.reports:
            source = "scenario_reports"
        elif self.from_metrics:
            source = "scenario_metrics"
        elif self.from_model_outputs:
            source = "scenario_outputs"
        elif self.fallback_points is None:
            source = "explicit_times"
        return {
            "source": source,
            "time_unit": self.time_unit,
            "first_time": 0.0,
            "last_time": (
                self.last_time
                if requested_times is None
                else float(requested_times[-1])
            ),
            "requested_points": (
                self.preview_count()
                if requested_times is None
                else len(requested_times)
            ),
            **(
                {"reports": [report.to_json() for report in self.reports]}
                if self.reports
                else {}
            ),
        }


def normalize_scenario_times(
    times: Sequence[float] | str, *, time_unit: str
) -> tuple[float, ...]:
    label = (
        f"Output times in model time units [{time_unit}]"
        if time_unit
        else "Output times"
    )
    try:
        values = (
            tuple(float(item) for item in times.split(","))
            if isinstance(times, str)
            else tuple(float(item) for item in times)
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"{label} must be comma-separated numbers, such as 0, 0.5, 2."
        ) from error
    if not values:
        raise ValueError(f"{label} must include at least one time.")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError(f"{label} must be finite and nonnegative.")
    return tuple(sorted({0.0, *values}))


def explicit_times_conflict(
    time_unit: str | None, *, named: bool = False
) -> Diagnostic:
    if named:
        message = (
            "The named scenario supplies report times. Remove the direct output times."
        )
    else:
        units = f" in model time units [{time_unit}]" if time_unit else ""
        message = (
            f"Choose output times or an end time{units}. "
            "Use --times (Python: times) on its own, or --until (Python: until) "
            "with optional --points. In Python, use every for a report interval."
        )
    return Diagnostic("CLI015", DiagnosticSeverity.ERROR, message)


def resolve_scenario_time_grid(
    model: ModelIR,
    points: int,
    diagnostics: list[Diagnostic],
    *,
    parameters: Mapping[str, float] | None = None,
    reports: tuple[OutputIR, ...] = (),
    output_schedule: OutputScheduleIR | None = None,
    until: float | None = None,
    times: Sequence[float] | str | None = None,
) -> ScenarioTimeGrid | None:
    if output_schedule is not None:
        try:
            env = parameter_environment(model, parameters or {})
            if output_schedule.until is not None:
                until = float(eval_expression(output_schedule.until, env))
            if output_schedule.every is not None and until is not None:
                interval = float(eval_expression(output_schedule.every, env))
                return ScenarioTimeGrid(
                    model.time_unit,
                    None,
                    periodic_schedules=(
                        (interval, _last_report_index(interval, until)),
                    ),
                    from_model_outputs=True,
                )
            if output_schedule.points is not None:
                points = output_schedule.points
            if output_schedule.times:
                times = tuple(
                    float(eval_expression(time, env)) for time in output_schedule.times
                )
        except EXECUTION_ERRORS as error:
            diagnostics.append(
                Diagnostic(
                    "CLI003", DiagnosticSeverity.ERROR, str(error), output_schedule.span
                )
            )
            return None
    if not reports:
        if times is not None:
            try:
                explicit = normalize_scenario_times(times, time_unit=model.time_unit)
            except ValueError as error:
                diagnostics.append(
                    Diagnostic("CLI003", DiagnosticSeverity.ERROR, str(error))
                )
                return None
            return ScenarioTimeGrid(
                model.time_unit,
                None,
                explicit_times=explicit,
                from_model_outputs=output_schedule is not None,
            )
        if points < 2:
            diagnostics.append(
                Diagnostic(
                    code="CLI002",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"run requires --points to be at least 2, got {points}",
                )
            )
            return None
        if until is None:
            diagnostics.append(missing_horizon_diagnostic(model))
            return None
        if not np.isfinite(until) or until <= 0:
            diagnostics.append(
                Diagnostic(
                    code="CLI016",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "the end time (--until; Python: until) must be finite "
                        f"and positive, got {until:g}"
                    ),
                )
            )
            return None
        return ScenarioTimeGrid(
            model.time_unit,
            points,
            fallback_until=float(until),
            from_model_outputs=output_schedule is not None,
        )

    explicit_times = {0.0}
    periodic_schedules: set[tuple[float, int]] = set()
    count_schedules: set[tuple[int, float]] = set()
    resolved_reports: list[ScenarioReportGrid] = []
    span = model.span
    try:
        env = parameter_environment(model, parameters or {})
        for output in reports:
            label = output.name or expression_label(output.expressions[0])
            if output.at_times:
                requested: set[float] = set()
                for expression in output.at_times:
                    span = expression.span
                    time = float(eval_expression(expression, env))
                    if not np.isfinite(time) or time < 0:
                        raise ValueError(
                            "explicit report times must be finite and nonnegative"
                        )
                    explicit_times.add(time)
                    requested.add(time)
                resolved_reports.append(
                    ScenarioReportGrid(
                        label,
                        output.unit,
                        tuple(sorted(requested)),
                        point_count=len(requested),
                    )
                )
                continue
            if output.until is None:
                raise ValueError(f"report {label!r} requires sampling times")
            span = output.until.span
            end = float(eval_expression(output.until, env))
            if output.points is not None:
                if output.points < 2 or not np.isfinite(end) or end <= 0:
                    raise ValueError(
                        "a count-based report needs at least two points and "
                        "a finite positive end time"
                    )
                count_schedules.add((output.points, end))
                resolved_reports.append(
                    ScenarioReportGrid(
                        label, output.unit, point_count=output.points, until=end
                    )
                )
                continue
            if output.every is None:
                raise ValueError(
                    f"report {label!r} requires a sample interval or count"
                )
            span = output.every.span
            interval = float(eval_expression(output.every, env))
            if not np.isfinite(interval) or interval <= 0:
                raise ValueError("report interval must be finite and positive")
            span = output.until.span
            count = _last_report_index(interval, end)
            periodic_schedules.add((interval, count))
            resolved_reports.append(
                ScenarioReportGrid(
                    label,
                    output.unit,
                    every=interval,
                    point_count=count + 1,
                )
            )
    except EXECUTION_ERRORS as error:
        diagnostics.append(
            Diagnostic(
                code="CLI003",
                severity=DiagnosticSeverity.ERROR,
                message=f"could not resolve the report grid: {error}",
                span=span,
            )
        )
        return None
    return ScenarioTimeGrid(
        model.time_unit,
        None,
        tuple(sorted(explicit_times)),
        tuple(sorted(periodic_schedules)),
        tuple(resolved_reports),
        count_schedules=tuple(sorted(count_schedules)),
    )


def _last_report_index(interval: float, end: float) -> int:
    if not np.isfinite(interval) or interval <= 0:
        raise ValueError("report interval must be finite and positive")
    if not np.isfinite(end) or end < 0:
        raise ValueError("report horizon must be finite and nonnegative")
    ratio = end / interval
    tolerance = 1e-12 * max(1.0, abs(ratio))
    return int(np.floor(ratio + tolerance))


def missing_horizon_diagnostic(model: ModelIR) -> Diagnostic:
    """Identify the required end time and the model's clock."""
    return Diagnostic(
        code="CLI016",
        severity=DiagnosticSeverity.ERROR,
        message=(
            f"direct simulation of '{model.name}' needs an end time. "
            "Pass --until or --times (Python: until or times) "
            f"in model time units [{model.time_unit}], "
            "or select a named scenario with report times."
        ),
        span=model.span,
    )


@dataclass(frozen=True, slots=True)
class ScenarioPreflight:
    """Effective scenario settings and blockers before numerical execution."""

    model: str
    time_unit: str
    backend: Literal["scipy", "native-lsoda"]
    integrator: str
    requires_root_step: bool
    max_step: float | None
    fixed_step: float | None
    time_grid: ScenarioTimeGrid | None
    diagnostics: tuple[Diagnostic, ...]
    solver_options: ScipySolverOptions | NativeValueSolverOptions | None = None

    @property
    def ready(self) -> bool:
        return self.time_grid is not None and not self.diagnostics

    def require_ready(self) -> ScenarioTimeGrid:
        if self.diagnostics or self.time_grid is None:
            raise ScenarioValidationError(self.diagnostics)
        return self.time_grid

    def to_json(self, requested_times: np.ndarray | None = None) -> dict[str, object]:
        return {
            "schema": "kinedym.scenario-preflight/v1",
            "model": self.model,
            "time_unit": self.time_unit,
            "backend": self.backend,
            "integrator": self.integrator,
            "requires_root_step": self.requires_root_step,
            "max_step": self.max_step,
            "fixed_step": self.fixed_step,
            **(
                {"solver_options": numerical_settings_json(self.solver_options)}
                if self.solver_options is not None
                else {}
            ),
            "report_grid": (
                None
                if self.time_grid is None
                else self.time_grid.summary(requested_times)
            ),
            "ready": self.ready,
            "diagnostics": [item.to_json() for item in self.diagnostics],
        }


def preflight_scenario(
    model: ModelIR,
    *,
    points: int | None = None,
    until: float | None = None,
    times: Sequence[float] | str | None = None,
    solver_options: ScipySolverOptions | NativeValueSolverOptions = (
        DEFAULT_SCIPY_SOLVER_OPTIONS
    ),
    parameters: Mapping[str, float] | None = None,
) -> ScenarioPreflight:
    """Inspect a compiled model's direct simulation without solving it."""
    from kinedym.backends.native_ode import NativeValueSolverOptions
    from kinedym.backends.numeric_plan import build_numeric_plan
    from kinedym.metric_resolution import native_metric_model_ir

    if isinstance(solver_options, NativeValueSolverOptions):
        build_numeric_plan(
            native_metric_model_ir(model),
            allow_scheduled_jumps=True,
            allow_root_events=True,
        )
        plan = resolve_scenario_preflight(
            model,
            points,
            ScipySolverOptions(max_step=solver_options.max_step or math.inf),
            parameters=parameters,
            backend="native-lsoda",
            until=until,
            times=times,
        )
    else:
        plan = resolve_scenario_preflight(
            model,
            points,
            solver_options,
            parameters=parameters,
            backend="scipy",
            until=until,
            times=times,
        )
    return replace(plan, solver_options=solver_options)


def resolve_scenario_preflight(
    model: ModelIR,
    points: int | None,
    options: ScipySolverOptions,
    *,
    parameters: Mapping[str, float] | None,
    backend: Literal["scipy", "native-lsoda"],
    reports: tuple[OutputIR, ...] = (),
    output_schedule: OutputScheduleIR | None = None,
    until: float | None = None,
    times: Sequence[float] | str | None = None,
) -> ScenarioPreflight:
    diagnostics: list[Diagnostic] = []
    time_grid = None
    if (reports or output_schedule is not None) and (
        points is not None or until is not None or times is not None
    ):
        diagnostics.append(
            Diagnostic(
                "CLI015",
                DiagnosticSeverity.ERROR,
                "the scenario defines report times. Omit --points, --until, and "
                "--times (Python: until, every, and times) to use its schedule.",
                span=reports[0].span
                if reports
                else output_schedule.span
                if output_schedule
                else None,
            )
        )
    elif times is not None and (points is not None or until is not None):
        diagnostics.append(explicit_times_conflict(model.time_unit))
    else:
        time_grid = resolve_scenario_time_grid(
            model,
            DEFAULT_REPORT_POINTS if points is None else points,
            diagnostics,
            parameters=parameters,
            reports=reports,
            output_schedule=output_schedule,
            until=until,
            times=times,
        )
    require_bounded_root_steps(model, options, diagnostics)
    if backend == "scipy":
        try:
            if model.root_events and options.fixed_step is not None:
                raise ValueError("root events require an adaptive SciPy solver")
            scipy_solve_ivp_options(options, state_vector_order(model), model=model)
        except ValueError as error:
            diagnostics.append(
                Diagnostic(
                    "CLI009",
                    DiagnosticSeverity.ERROR,
                    str(error),
                    category=FailureCategory.SOLVER,
                )
            )
    return ScenarioPreflight(
        model.name,
        model.time_unit,
        backend,
        "LSODA" if backend == "native-lsoda" else scipy_integrator(model, options),
        bool(model.root_events),
        options.max_step if math.isfinite(options.max_step) else None,
        options.fixed_step,
        time_grid,
        tuple(diagnostics),
    )


def solve_scenario_reports(
    model: ModelIR,
    task: ScenarioTaskIR,
    times: np.ndarray,
    options: ScipySolverOptions | NativeValueSolverOptions,
) -> tuple[ModelIR, ScipySolution, dict[str, float]]:
    sampling_model, parameters = scheduled_scenario_model(model, task)
    solution = solve_scenario_grid(sampling_model, times, parameters, options)
    return sampling_model, solution, parameters


def solve_scenario_grid(
    model: ModelIR,
    times: np.ndarray,
    parameters: dict[str, float],
    options: ScipySolverOptions | NativeValueSolverOptions,
) -> ScipySolution:
    """Solve the checked grid with the selected integration backend."""
    from kinedym.backends.native_ode import NativeValueSolverOptions
    from kinedym.metric_resolution import solve_native_dense_grid

    if isinstance(options, NativeValueSolverOptions):
        return solve_native_dense_grid(
            model,
            times.tolist(),
            parameters,
            options,
            DenseOutputOptions(),
            output_mode="interpolate",
        )
    return solve_model(model, times.tolist(), parameters, solver_options=options)


def scenario_output_units(
    model: ModelIR, output_names: Iterable[str]
) -> dict[str, str | None]:
    """Return the numerical unit for each evaluated report label."""
    return {
        name: next(
            (
                output.unit or model.units.get(name)
                for output in model.outputs
                if output.name == name
                or any(expression_label(expr) == name for expr in output.expressions)
            ),
            model.units.get(name),
        )
        for name in output_names
    }


def scenario_result(
    model: ModelIR,
    solution: ScipySolution,
    *,
    preflight: ScenarioPreflight,
    requested_times: np.ndarray,
    seed: int = 0,
    parameters: Mapping[str, float] | None = None,
) -> dict[str, object]:
    outputs = evaluate_outputs(model, solution, parameters, seed=seed)
    output_units = scenario_output_units(model, outputs)
    result: dict[str, object] = {
        "schema": "kinedym.study-scenario-result/v2",
        "model": model.name,
        "time_unit": model.time_unit,
        "times": solution.times.tolist(),
        "states": {
            name: {
                "unit": next(
                    (state.unit for state in model.states if state.name == name),
                    None,
                ),
                "values": solution.values[:, index].tolist(),
            }
            for index, name in enumerate(solution.state_names)
        },
        "outputs": {
            name: {"unit": output_units[name], "values": values.tolist()}
            for name, values in outputs.items()
        },
        "run_metadata": {
            **(
                {} if solution.run_metadata is None else solution.run_metadata.to_json()
            ),
            "preflight": preflight.to_json(requested_times),
        },
    }

    return result
