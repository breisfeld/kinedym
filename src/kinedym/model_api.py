"""Load checked model source and run simulations or named analyses."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from math import floor, isclose, isfinite
from pathlib import Path
from sys import maxsize
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Literal, overload

import numpy as np

from kinedym.analysis import (
    EnsembleResult,
    MonteCarloResult,
    SensitivityAnalysisResult,
    run_ensemble,
    run_monte_carlo,
    run_sensitivity_analysis,
)
from kinedym.analysis_metrics import (
    AnalysisMetricResult,
    AnalysisTaskResult,
    metric_result_table,
    run_scenario_task,
)
from kinedym.backends import (
    DEFAULT_SCIPY_SOLVER_OPTIONS,
    ScipySolution,
    evaluate_outputs,
)
from kinedym.compiler import compile_source
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity, FailureCategory
from kinedym.estimation_preflight import (
    EstimationPreflight,
    prepare_estimation_preflight,
)
from kinedym.forward_preflight import ForwardPreflight, prepare_forward_preflight
from kinedym.hierarchical import HierarchicalEstimateResult
from kinedym.ir import (
    EnsembleTaskIR,
    EstimationTaskIR,
    ModelIR,
    MonteCarloTaskIR,
    NumberIR,
    ProgramIR,
    ScenarioTaskIR,
    SensitivityTaskIR,
)
from kinedym.metric_dose import MetricDose
from kinedym.metric_resolution import MetricGridOptions, MetricSolverOptions
from kinedym.morris_confirmation import (
    MorrisPopulationConfirmationResult,
    preflight_morris_confirmation,
    run_morris_population_confirmation,
)
from kinedym.parameter_binding import bind_parameter_overrides
from kinedym.result_table import ResultColumn, ResultTable
from kinedym.scenario_runtime import (
    ScenarioPreflight,
    preflight_scenario,
    scenario_output_units,
    solve_scenario_grid,
)
from kinedym.sobol_replication import (
    ReplicatedSobolResult,
    run_replicated_sobol_analysis,
)
from kinedym.source import SourceFile
from kinedym.task_options import (
    EstimationOverrides,
    MonteCarloOverrides,
    is_integer_at_least,
)
from kinedym.units import UnitError, default_unit_system, display_unit_text

if TYPE_CHECKING:
    from pandas import DataFrame

type _TaskIR = (
    ScenarioTaskIR
    | EnsembleTaskIR
    | MonteCarloTaskIR
    | SensitivityTaskIR
    | EstimationTaskIR
)

type TaskKind = Literal[
    "scenario", "ensemble", "montecarlo", "sensitivity", "estimation"
]
type ModelTask = (
    ScenarioTask | EnsembleTask | MonteCarloTask | SensitivityTask | EstimationTask
)
type ScenarioTaskResult = TrajectoryResult | AnalysisTaskResult
type SensitivityTaskResult = (
    SensitivityAnalysisResult
    | ReplicatedSobolResult
    | MorrisPopulationConfirmationResult
)


@dataclass(frozen=True, slots=True)
class TrajectoryResult:
    """A simulation with native arrays, report units, and resolved settings."""

    solution: ScipySolution
    outputs: Mapping[str, np.ndarray]
    preflight: ScenarioPreflight
    units: Mapping[str, str | None]
    metrics: tuple[AnalysisMetricResult, ...] = ()

    @property
    def time_unit(self) -> str:
        return display_unit_text(self.preflight.time_unit)

    def table(self) -> ResultTable:
        """Give one full-precision row per reporting time and output."""
        return ResultTable(
            (
                ResultColumn("time", self.time_unit),
                ResultColumn("name"),
                ResultColumn("value"),
                ResultColumn("unit"),
            ),
            tuple(
                (float(time), name, float(values[index]), self.units[name])
                for index, time in enumerate(self.solution.times)
                for name, values in self.outputs.items()
            ),
        )

    def to_pandas(self) -> DataFrame:
        """Convert the trajectory table to a pandas DataFrame."""
        return self.table().to_pandas()

    def metric_table(self) -> ResultTable:
        """Give the scenario metrics with their units and full-precision values."""
        return metric_result_table(self.metrics)

    @classmethod
    def _from_solution(
        cls,
        model: ModelIR,
        solution: ScipySolution,
        preflight: ScenarioPreflight,
        *,
        parameters: Mapping[str, float] | None = None,
        metrics: tuple[AnalysisMetricResult, ...] = (),
    ) -> TrajectoryResult:
        outputs = evaluate_outputs(model, solution, parameters)
        units = MappingProxyType(
            {
                name: None if unit is None else display_unit_text(unit)
                for name, unit in scenario_output_units(model, outputs).items()
            }
        )
        return cls(solution, MappingProxyType(outputs), preflight, units, metrics)


@dataclass(frozen=True, slots=True)
class ParameterQuantity:
    """A scalar supplied in a unit that can be converted to the model's unit."""

    value: float
    unit: str


type _QuantityInput = float | ParameterQuantity | str


def _dose_value(value: _QuantityInput | None) -> MetricDose | float | str | None:
    if isinstance(value, ParameterQuantity):
        return MetricDose(value.value, value.unit)
    return value


def _quantity_input(value: _QuantityInput, label: str) -> float | ParameterQuantity:
    if not isinstance(value, str):
        return value
    parts = value.split(maxsplit=1)
    if len(parts) == 2:
        try:
            return ParameterQuantity(float(parts[0]), parts[1].strip())
        except ValueError:
            pass
    raise ValueError(f"{label} expects a number followed by a unit, got {value!r}")


def _interval_times(until: float, every: float) -> list[float]:
    if not isfinite(until) or until <= 0:
        raise ValueError("until must be finite and positive")
    if not isfinite(every) or every <= 0:
        raise ValueError("every must be finite and positive")
    ratio = until / every
    if not isfinite(ratio) or ratio >= maxsize:
        raise ValueError("the horizon and report interval request too many times")
    times = [index * every for index in range(floor(ratio) + 1)]
    if isclose(times[-1], until, rel_tol=1e-12):
        times[-1] = until
    else:
        times.append(until)
    return times


class ModelError(ValueError):
    """A source loading, compilation, or model selection failure."""

    category = FailureCategory.SOURCE

    def __init__(self, diagnostics: tuple[Diagnostic, ...]) -> None:
        self.diagnostics = diagnostics
        super().__init__("\n".join(item.located_message() for item in diagnostics))


@dataclass(frozen=True, slots=True)
class LoadedModel:
    source: Path | None
    base_dir: Path
    model: ModelIR
    diagnostics: tuple[Diagnostic, ...]
    _program: ProgramIR

    @property
    def time_unit(self) -> str:
        return self.model.time_unit

    def with_parameters(self, parameters: Mapping[str, _QuantityInput]) -> LoadedModel:
        """Bind model defaults in declared units before a direct or named Run."""
        if not parameters:
            return self
        supplied = {
            name: _quantity_input(value, f"model parameter {name!r}")
            for name, value in parameters.items()
        }
        magnitudes = {
            name: value.value if isinstance(value, ParameterQuantity) else value
            for name, value in supplied.items()
        }
        bound = bind_parameter_overrides(self.model, magnitudes)
        units = default_unit_system()
        resolved = []
        for parameter in self.model.parameters:
            name = parameter.name
            if name not in bound:
                resolved.append(parameter)
                continue
            value = float(bound[name])
            quantity = supplied[name]
            if isinstance(quantity, ParameterQuantity):
                expected = parameter.unit or "unitless"
                try:
                    scale, offset = units.conversion_parameters(quantity.unit, expected)
                except UnitError as error:
                    raise ValueError(
                        f"model parameter {name!r} expects [{expected}], "
                        f"got [{quantity.unit}]"
                    ) from error
                value = scale * value + offset
                if not isfinite(value):
                    raise ValueError(f"model parameter {name!r} must be finite")
            resolved.append(
                replace(
                    parameter,
                    expression=NumberIR(
                        value, parameter.unit, parameter.expression.span
                    ),
                )
            )
        model = replace(self.model, parameters=tuple(resolved))
        program = replace(
            self._program,
            models=tuple(
                model if current.name == model.name else current
                for current in self._program.models
            ),
        )
        return replace(self, model=model, _program=program)

    def simulate(
        self,
        *,
        until: _QuantityInput | None = None,
        every: _QuantityInput | None = None,
        times: Sequence[_QuantityInput] | None = None,
        points: int | None = None,
        parameters: Mapping[str, _QuantityInput] | None = None,
        solver_options: MetricSolverOptions = DEFAULT_SCIPY_SOLVER_OPTIONS,
    ) -> TrajectoryResult:
        """Simulate through an end time or at an explicit list of sample times.

        Times and parameters accept numbers in model units, typed quantities, or
        strings such as "30 min". An interval grid includes zero and the end time.
        An end time alone requests 101 evenly spaced points.
        """
        return self.prepare_simulation(
            until=until,
            every=every,
            times=times,
            points=points,
            parameters=parameters,
            solver_options=solver_options,
        ).run()

    def prepare_simulation(
        self,
        *,
        until: _QuantityInput | None = None,
        every: _QuantityInput | None = None,
        times: Sequence[_QuantityInput] | None = None,
        points: int | None = None,
        parameters: Mapping[str, _QuantityInput] | None = None,
        solver_options: MetricSolverOptions = DEFAULT_SCIPY_SOLVER_OPTIONS,
    ) -> PreparedTask[TrajectoryResult, ScenarioPreflight]:
        """Resolve direct simulation inputs and the report grid before solving."""
        if times is not None and any(
            value is not None for value in (until, every, points)
        ):
            raise ValueError("choose times or until with optional every or points")
        if points is not None:
            if every is not None:
                raise ValueError("choose every or points")
            if not isinstance(points, int) or not is_integer_at_least(points, 2):
                raise ValueError("points must be an integer of at least two")
        end = None if until is None else self._model_time(until, name="until")
        requested_times: Sequence[float] | None = None
        if every is not None:
            if end is None:
                raise ValueError("every requires until")
            requested_times = _interval_times(
                end, self._model_time(every, name="every")
            )
            end = None
        elif times is not None:
            requested_times = tuple(
                self._model_time(time, name="times") for time in times
            )
        model = self.model if not parameters else self.with_parameters(parameters).model
        plan = preflight_scenario(
            model,
            until=end,
            times=requested_times,
            points=points,
            solver_options=solver_options,
        )
        grid = plan.require_ready()

        def execute() -> TrajectoryResult:
            solution = solve_scenario_grid(
                model, grid.sample_times(), {}, solver_options
            )
            return TrajectoryResult._from_solution(model, solution, plan)

        return PreparedTask(plan, execute)

    def _model_time(self, value: _QuantityInput, *, name: str) -> float:
        value = _quantity_input(value, name)
        if not isinstance(value, ParameterQuantity):
            return float(value)
        try:
            scale, offset = default_unit_system().conversion_parameters(
                value.unit, self.model.time_unit
            )
        except UnitError as error:
            raise ValueError(
                f"{name} expects a time in [{self.model.time_unit}], got [{value.unit}]"
            ) from error
        return scale * value.value + offset

    @property
    def tasks(self) -> tuple[ModelTask, ...]:
        """Discover the named analyses declared for this model."""
        program = self._program
        model = self.model
        return (
            *(
                ScenarioTask(model, item)
                for item in program.scenario_tasks
                if item.model == model.name
            ),
            *(
                EnsembleTask(model, item, self.base_dir)
                for item in program.ensemble_tasks
                if item.model == model.name
            ),
            *(
                MonteCarloTask(model, item)
                for item in program.montecarlo_tasks
                if item.model == model.name
            ),
            *(
                SensitivityTask(model, item)
                for item in program.sensitivity_tasks
                if item.model == model.name
            ),
            *(
                EstimationTask(model, item, self.base_dir)
                for item in program.estimation_tasks
                if item.model == model.name
            ),
        )

    @overload
    def task(self, name: str, *, kind: Literal["scenario"]) -> ScenarioTask: ...

    @overload
    def task(self, name: str, *, kind: Literal["ensemble"]) -> EnsembleTask: ...

    @overload
    def task(self, name: str, *, kind: Literal["montecarlo"]) -> MonteCarloTask: ...

    @overload
    def task(self, name: str, *, kind: Literal["sensitivity"]) -> SensitivityTask: ...

    @overload
    def task(self, name: str, *, kind: Literal["estimation"]) -> EstimationTask: ...

    @overload
    def task(self, name: str, *, kind: TaskKind | None = None) -> ModelTask: ...

    def task(self, name: str, *, kind: TaskKind | None = None) -> ModelTask:
        """Select a task by name and optionally constrain the result to its kind."""
        tasks = self.tasks
        matches = [
            task
            for task in tasks
            if task.name == name and (kind is None or task.kind == kind)
        ]
        if len(matches) != 1:
            listing = ", ".join(
                f"{task.name!r} ({task.kind})"
                for task in sorted(tasks, key=lambda task: (task.name, task.kind))
            )
            request = f"{kind} task" if kind is not None else "task"
            raise ValueError(
                f"expected one {request} named {name!r} for model {self.model.name!r}; "
                f"available tasks: {listing or 'none'}"
            )
        return matches[0]


@dataclass(frozen=True, slots=True)
class PreparedTask[ResultT, InputsT]:
    """A checked execution and its captured inputs."""

    inputs: InputsT
    _execute: Callable[[], ResultT]

    def run(self) -> ResultT:
        return self._execute()


@dataclass(frozen=True, slots=True)
class _BoundTask[TaskT: _TaskIR]:
    _model: ModelIR
    _definition: TaskT

    @property
    def name(self) -> str:
        return self._definition.name


@dataclass(frozen=True, slots=True)
class ScenarioTask(_BoundTask[ScenarioTaskIR]):
    kind: ClassVar[Literal["scenario"]] = "scenario"

    def prepare(
        self,
        *,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        metrics_only: bool = False,
        dose: _QuantityInput | None = None,
    ) -> PreparedTask[ScenarioTaskResult, ForwardPreflight]:
        if metrics_only and not self._definition.metrics:
            raise ValueError("the named scenario declares no metrics")
        inputs = prepare_forward_preflight(
            self._model,
            self._definition,
            solver_options=solver_options,
            metric_options=metric_options,
            metrics_only=metrics_only,
            dose=_dose_value(dose),
        )
        return PreparedTask(inputs, partial(self._run_prepared, inputs))

    def run(
        self,
        *,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        metrics_only: bool = False,
        dose: _QuantityInput | None = None,
    ) -> ScenarioTaskResult:
        return self.prepare(
            solver_options=solver_options,
            metric_options=metric_options,
            metrics_only=metrics_only,
            dose=dose,
        ).run()

    def _run_prepared(self, inputs: ForwardPreflight) -> ScenarioTaskResult:
        task = replace(self._definition, metrics=inputs.metrics)
        metric_run = partial(
            run_scenario_task,
            self._model,
            task,
            solver_options=inputs.solver_options,
            metric_options=inputs.metric_options,
            dose=inputs.dose,
        )
        grid = inputs.report_grid
        if grid is None or inputs.result_shape == "metrics":
            return metric_run()
        model = (
            replace(self._model, outputs=task.reports) if task.reports else self._model
        )
        parameters = dict(inputs.parameter_overrides)
        solution = solve_scenario_grid(
            model, grid.sample_times(), parameters, inputs.solver_options
        )
        preflight = inputs.scenario_preflight(model)
        return TrajectoryResult._from_solution(
            model,
            solution,
            preflight,
            parameters=parameters,
            metrics=metric_run().metrics if task.metrics else (),
        )


@dataclass(frozen=True, slots=True)
class EnsembleTask(_BoundTask[EnsembleTaskIR]):
    kind: ClassVar[Literal["ensemble"]] = "ensemble"
    _base_dir: Path

    def prepare(
        self,
        *,
        data_root: str | Path | None = None,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        dose: _QuantityInput | None = None,
    ) -> PreparedTask[EnsembleResult, ForwardPreflight]:
        root = self._base_dir if data_root is None else Path(data_root)
        inputs = prepare_forward_preflight(
            self._model,
            self._definition,
            data_root=root,
            solver_options=solver_options,
            metric_options=metric_options,
            dose=_dose_value(dose),
        )
        return PreparedTask(
            inputs,
            partial(
                run_ensemble,
                self._model,
                replace(self._definition, metrics=inputs.metrics),
                data_root=root,
                solver_options=inputs.solver_options,
                metric_options=inputs.metric_options,
                parameter_input=inputs.parameter_input,
                dose=inputs.dose,
            ),
        )

    def run(
        self,
        *,
        data_root: str | Path | None = None,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        dose: _QuantityInput | None = None,
    ) -> EnsembleResult:
        return self.prepare(
            data_root=data_root,
            solver_options=solver_options,
            metric_options=metric_options,
            dose=dose,
        ).run()


@dataclass(frozen=True, slots=True)
class MonteCarloTask(_BoundTask[MonteCarloTaskIR]):
    kind: ClassVar[Literal["montecarlo"]] = "montecarlo"

    def prepare(
        self,
        *,
        overrides: MonteCarloOverrides | None = None,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        dose: _QuantityInput | None = None,
    ) -> PreparedTask[MonteCarloResult, ForwardPreflight]:
        task = self._definition
        if overrides is not None:
            unknown = overrides.keys() - MonteCarloOverrides.__optional_keys__
            if unknown:
                raise ValueError(
                    f"unknown Monte Carlo overrides: {', '.join(sorted(unknown))}"
                )
            samples = overrides.get("samples", task.samples)
            if not isinstance(samples, int) or not is_integer_at_least(samples, 1):
                raise ValueError("montecarlo samples must be a positive integer")
            seed = overrides.get("seed", task.seed)
            if "seed" in overrides and (
                not isinstance(seed, int) or not is_integer_at_least(seed, 0)
            ):
                raise ValueError("seed must be a finite integer >= 0")
            task = replace(task, samples=samples, seed=seed)
        inputs = prepare_forward_preflight(
            self._model,
            task,
            solver_options=solver_options,
            metric_options=metric_options,
            dose=_dose_value(dose),
            runtime_seed=overrides is not None and "seed" in overrides,
        )
        return PreparedTask(
            inputs,
            partial(
                run_monte_carlo,
                self._model,
                replace(task, metrics=inputs.metrics),
                solver_options=inputs.solver_options,
                metric_options=inputs.metric_options,
                dose=inputs.dose,
            ),
        )

    def run(
        self,
        *,
        overrides: MonteCarloOverrides | None = None,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        dose: _QuantityInput | None = None,
    ) -> MonteCarloResult:
        return self.prepare(
            overrides=overrides,
            solver_options=solver_options,
            metric_options=metric_options,
            dose=dose,
        ).run()


@dataclass(frozen=True, slots=True)
class SensitivityTask(_BoundTask[SensitivityTaskIR]):
    kind: ClassVar[Literal["sensitivity"]] = "sensitivity"

    def prepare(
        self,
        *,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        workers: int | None = None,
        dose: _QuantityInput | None = None,
    ) -> PreparedTask[SensitivityTaskResult, ForwardPreflight]:
        task = self._definition
        inputs = prepare_forward_preflight(
            self._model,
            task,
            solver_options=solver_options,
            metric_options=metric_options,
            workers=workers,
            dose=_dose_value(dose),
        )
        task = replace(task, metrics=inputs.metrics)
        execute: Callable[[], SensitivityTaskResult]
        if task.morris_confirmation is not None:
            preflight_morris_confirmation(
                self._model, task, task.morris_confirmation, dose=inputs.dose
            )
            execute = partial(
                run_morris_population_confirmation,
                self._model,
                task,
                request=task.morris_confirmation,
                dose=inputs.dose,
                solver_options=inputs.solver_options,
                metric_options=inputs.metric_options,
            )
        elif task.sobol_replicates is not None:
            assert inputs.sobol_workers is not None
            execute = partial(
                run_replicated_sobol_analysis,
                self._model,
                task,
                replicates=task.sobol_replicates,
                workers=inputs.sobol_workers.requested_workers,
                dose=inputs.dose,
                solver_options=inputs.solver_options,
                metric_options=inputs.metric_options,
            )
        else:
            execute = partial(
                run_sensitivity_analysis,
                self._model,
                task,
                dose=inputs.dose,
                solver_options=inputs.solver_options,
                metric_options=inputs.metric_options,
            )
        return PreparedTask(inputs, execute)

    def run(
        self,
        *,
        solver_options: MetricSolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
        workers: int | None = None,
        dose: _QuantityInput | None = None,
    ) -> SensitivityTaskResult:
        return self.prepare(
            solver_options=solver_options,
            metric_options=metric_options,
            workers=workers,
            dose=dose,
        ).run()


@dataclass(frozen=True, slots=True)
class EstimationTask(_BoundTask[EstimationTaskIR]):
    kind: ClassVar[Literal["estimation"]] = "estimation"
    _base_dir: Path

    def prepare(
        self,
        *,
        overrides: EstimationOverrides | None = None,
        data_root: str | Path | None = None,
        workers: int | None = None,
    ) -> PreparedTask[HierarchicalEstimateResult, EstimationPreflight]:
        task = self._definition
        if overrides:
            unknown = overrides.keys() - EstimationOverrides.__optional_keys__
            if unknown:
                raise ValueError(
                    f"unknown estimation overrides: {', '.join(sorted(unknown))}"
                )
            options = dict(task.sampler.options)
            for name, value in overrides.items():
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"sampler {name} must be an integer")
                try:
                    literal = float(value)
                except OverflowError as error:
                    raise ValueError(f"sampler {name} is too large") from error
                if literal != value:
                    raise ValueError(
                        f"sampler {name} must be exactly representable as a DSL number"
                    )
                options[name] = NumberIR(literal)
            task = replace(
                task, sampler=replace(task.sampler, options=MappingProxyType(options))
            )
        prepared, inputs = prepare_estimation_preflight(
            task,
            self._model,
            data_root=self._base_dir if data_root is None else Path(data_root),
            workers=workers,
            sampler_override_names=() if overrides is None else overrides.keys(),
        )
        return PreparedTask(inputs, prepared.run)

    def run(
        self,
        *,
        overrides: EstimationOverrides | None = None,
        data_root: str | Path | None = None,
        workers: int | None = None,
    ) -> HierarchicalEstimateResult:
        return self.prepare(
            overrides=overrides, data_root=data_root, workers=workers
        ).run()


@overload
def load_model(*, path: str | Path, name: str | None = None) -> LoadedModel: ...


@overload
def load_model(
    *, text: str, base_dir: str | Path, name: str | None = None
) -> LoadedModel: ...


def load_model(
    *,
    path: str | Path | None = None,
    text: str | None = None,
    base_dir: str | Path | None = None,
    name: str | None = None,
) -> LoadedModel:
    """Load checked DSL and resolve model selection and source-relative imports."""
    if path is not None and text is None and base_dir is None:
        source_path = Path(path).absolute()
        directory = source_path.parent
        try:
            source = SourceFile(
                str(source_path), source_path.read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError) as error:
            issue = Diagnostic(
                "API001",
                DiagnosticSeverity.ERROR,
                f"could not read model source: {error}",
                span=SourceFile(str(source_path), "").span(0, 0),
                category=FailureCategory.SOURCE,
            )
            raise ModelError((issue,)) from error
    elif path is None and text is not None and base_dir is not None:
        source_path = None
        directory = Path(base_dir).absolute()
        source = SourceFile("<model>", text)
    else:
        raise TypeError("pass path or pass both text and base_dir")

    built = compile_source(source, directory)
    if built.value is None or not built.ok:
        raise ModelError(built.diagnostics)
    models = [
        model for model in built.value.models if name is None or model.name == name
    ]
    if len(models) != 1:
        choices = ", ".join(model.name for model in built.value.models)
        message = f"select one model by name. Available models: {choices or 'none'}"
        if name is not None:
            message = f"unknown model {name!r}. Available models: {choices or 'none'}"
        issue = Diagnostic(
            "API002",
            DiagnosticSeverity.ERROR,
            message,
            span=source.span(0, 0),
            category=FailureCategory.SOURCE,
        )
        raise ModelError((*built.diagnostics, issue))
    return LoadedModel(
        source_path, directory, models[0], built.diagnostics, built.value
    )
