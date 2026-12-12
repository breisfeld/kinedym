"""Resolve named forward analysis inputs before solving or sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from kinedym.analysis import (
    DEFAULT_MONTE_CARLO_SEED,
    _preflight_task_metrics,
    _task_metric_grid,
    default_forward_integration,
    validate_forward_random_readout,
)
from kinedym.analysis_metrics import (
    scenario_integration_values,
    scenario_metric_times,
    scenario_parameters,
)
from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.backends.numeric_plan import build_numeric_plan
from kinedym.backends.scipy import (
    ScipySolverOptions,
    parameter_environment,
    scipy_integrator,
    scipy_solve_ivp_options,
    state_vector_order,
)
from kinedym.checker.dependencies import expression_dependencies
from kinedym.diagnostics import Diagnostic
from kinedym.ensemble_input import EnsembleParameterInput, load_ensemble_parameters
from kinedym.expression_format import expression_label
from kinedym.ir import (
    EnsembleTaskIR,
    MetricIR,
    MetricTimesIR,
    ModelIR,
    MonteCarloTaskIR,
    RegularMetricTimesIR,
    ScenarioTaskIR,
    SensitivityMethod,
    SensitivityTaskIR,
)
from kinedym.metric_dose import MetricDose, dose_metric_units, metric_dose
from kinedym.metric_resolution import (
    MetricGridOptions,
    MetricSolverOptions,
    native_metric_model_ir,
)
from kinedym.morris_confirmation import morris_population_confirmation_plan
from kinedym.numerical_configuration import (
    declared_numerical_values,
    forward_numerical_options,
)
from kinedym.pk_metrics import METRIC_FUNCTIONS
from kinedym.provenance import json_ready, model_sha256, numerical_settings_json
from kinedym.scenario_runtime import (
    DEFAULT_REPORT_POINTS,
    ScenarioPreflight,
    ScenarioTimeGrid,
    ScenarioValidationError,
    require_bounded_root_steps,
    resolve_scenario_time_grid,
)
from kinedym.sensitivity_options import (
    MorrisDesignSettings,
    SobolDesignSettings,
    validate_sobol_workers,
)
from kinedym.sobol_replication import sobol_replication_plan
from kinedym.stochastic_outputs import has_random_outputs
from kinedym.study_models import ConfigurationValue

ForwardTask = ScenarioTaskIR | MonteCarloTaskIR | EnsembleTaskIR | SensitivityTaskIR


type SettingOrigin = Literal["task", "run_options", "configuration", "default"]


@dataclass(frozen=True, slots=True)
class SobolWorkerSelection:
    requested_workers: int
    effective_workers: int
    origin: SettingOrigin

    def to_json(self) -> dict[str, int]:
        return {
            "requested_workers": self.requested_workers,
            "effective_workers": self.effective_workers,
        }


@dataclass(frozen=True, slots=True)
class ForwardPreflight:
    kind: Literal["scenario", "ensemble", "montecarlo", "sensitivity"]
    task: str
    model: str
    model_sha256: str
    time_unit: str
    solver_options: MetricSolverOptions
    integrator: str
    metric_options: MetricGridOptions
    metrics: tuple[MetricIR, ...]
    nominal_times: tuple[float, ...] | None
    parameter_overrides: tuple[tuple[str, float], ...]
    member_count: int
    seed: int | None
    dose: float | None
    missing_dose_metrics: tuple[str, ...]
    parameter_input: EnsembleParameterInput | None
    report_grid: ScenarioTimeGrid | None = None
    integration_reason: str | None = None
    integration_origin: SettingOrigin = "default"
    metric_grid_origin: SettingOrigin = "default"
    seed_origin: SettingOrigin | Literal["deferred", "unused"] = "unused"
    seed_consumers: tuple[str, ...] = ()
    result_shape: str = "metrics"
    sobol_workers: SobolWorkerSelection | None = None
    dose_unit: str | None = None

    @property
    def backend(self) -> Literal["scipy", "native-lsoda"]:
        return (
            "native-lsoda"
            if isinstance(self.solver_options, NativeValueSolverOptions)
            else "scipy"
        )

    @property
    def grid_kind(self) -> str:
        return (
            "adaptive"
            if any(metric.time is None for metric in self.metrics)
            else "point"
        )

    def scenario_preflight(self, model: ModelIR) -> ScenarioPreflight:
        """View a prepared scenario's captured trajectory inputs."""
        options = self.solver_options
        return ScenarioPreflight(
            self.model,
            self.time_unit,
            self.backend,
            self.integrator,
            bool(model.root_events),
            options.max_step
            if options.max_step is not None and math.isfinite(options.max_step)
            else None,
            options.fixed_step if isinstance(options, ScipySolverOptions) else None,
            self.report_grid,
            (),
            options,
        )

    def to_json(self) -> dict[str, object]:
        step = self.solver_options.max_step
        return {
            "schema": "kinedym.forward-preflight/v1",
            "kind": self.kind,
            "task": self.task,
            "model": self.model,
            "model_sha256": self.model_sha256,
            "time_unit": self.time_unit,
            "backend": self.backend,
            "integrator": self.integrator,
            **(
                {"integration_reason": self.integration_reason}
                if self.integration_reason is not None
                else {}
            ),
            "result_shape": self.result_shape,
            "effective_settings": {
                **(
                    {
                        "dose": {
                            "source": "run_options",
                            "consumers": [
                                metric.name
                                for metric in self.metrics
                                if metric.time is None
                                and METRIC_FUNCTIONS[metric.function].needs_dose
                            ],
                            "value": {"value": self.dose, "unit": self.dose_unit},
                        }
                    }
                    if self.dose is not None
                    else {}
                ),
                **(
                    {
                        "workers": {
                            "source": self.sobol_workers.origin,
                            "consumer": "sobol_scrambles",
                            "value": self.sobol_workers.to_json(),
                        }
                    }
                    if self.sobol_workers is not None
                    else {}
                ),
                "integration": {
                    "source": self.integration_origin,
                    "consumer": "model_trajectory",
                    "value": numerical_settings_json(self.solver_options),
                },
                "metric_grid": {
                    "source": self.metric_grid_origin,
                    "consumer": "curve_metrics"
                    if self.grid_kind == "adaptive"
                    else None,
                    "value": json_ready(self.metric_options),
                },
                "seed": {
                    "source": self.seed_origin,
                    "consumers": list(self.seed_consumers),
                    "value": self.seed,
                },
            },
            "max_step": step if step is not None and math.isfinite(step) else None,
            "rtol": self.solver_options.rtol,
            "atol": json_ready(self.solver_options.atol),
            "fixed_step": (
                self.solver_options.fixed_step
                if isinstance(self.solver_options, ScipySolverOptions)
                else None
            ),
            "member_count": self.member_count,
            "seed": self.seed,
            "dose": self.dose,
            "missing_dose_metrics": list(self.missing_dose_metrics),
            "parameter_overrides": dict(self.parameter_overrides),
            **({"report_grid": self.report_grid.summary()} if self.report_grid else {}),
            "inputs": []
            if self.parameter_input is None
            else [self.parameter_input.to_json()],
            "metrics": [
                {
                    "name": metric.name,
                    "unit": metric.resolved_unit,
                    "time": None
                    if metric.time is None
                    else expression_label(metric.time),
                }
                for metric in self.metrics
            ],
            "metric_grid": {
                "kind": self.grid_kind,
                "nominal_times": None
                if self.nominal_times is None
                else list(self.nominal_times),
                "initial_intervals": self.metric_options.initial_intervals,
                "max_points": self.metric_options.max_points,
                "max_refinements": self.metric_options.max_refinements,
                "max_step": self.metric_options.max_step,
                "rtol": self.metric_options.rtol,
                "atol": self.metric_options.atol,
            },
        }


def _nominal_metric_times(
    model: ModelIR,
    metrics: tuple[MetricIR, ...],
    parameters: dict[str, float],
    *,
    metric_times: MetricTimesIR,
    max_points: int,
    repeated: bool,
) -> tuple[float, ...] | None:
    if not metrics:
        return ()
    points = tuple(metric.time for metric in metrics if metric.time is not None)
    expressions = (
        metric_times.expressions
        if isinstance(metric_times, RegularMetricTimesIR)
        else metric_times
    )
    if repeated and any(
        expression_dependencies(time) for time in (*points, *expressions)
    ):
        return None
    environment = {} if repeated else parameter_environment(model, parameters)
    return tuple(
        float(value)
        for value in _task_metric_grid(
            model,
            metrics,
            environment=environment,
            metric_times=metric_times,
            max_points=max_points,
        )
    )


def prepare_forward_preflight(
    model: ModelIR,
    task: ForwardTask,
    *,
    data_root: str | Path = ".",
    dataset_path: Path | None = None,
    dataset_revision_id: str | None = None,
    solver_options: MetricSolverOptions | None = None,
    metric_options: MetricGridOptions | None = None,
    integration: Literal["lsoda", "scipy"] | None = None,
    max_step: float | None = None,
    solver_overrides: tuple[ConfigurationValue, ...] = (),
    dose: MetricDose | float | str | None = None,
    captured_configuration: bool = False,
    metrics_only: bool = False,
    integration_origin: SettingOrigin | None = None,
    metric_origin: SettingOrigin | None = None,
    runtime_seed: bool = False,
    workers: int | None = None,
) -> ForwardPreflight:
    """Inspect actual settings and ensemble rows without drawing or solving."""
    if task.model != model.name:
        raise ValueError(f"task {task.name!r} requires model {task.model!r}")
    scenario = isinstance(task, ScenarioTaskIR)
    dose_input = metric_dose(dose)
    dose_value = None if dose_input is None else dose_input.value
    metrics = dose_metric_units(task.metrics, dose_input, model.time_unit)
    parameters = (
        scenario_parameters(model, task, {}) if isinstance(task, ScenarioTaskIR) else {}
    )
    reports = task.reports if isinstance(task, ScenarioTaskIR) else ()
    bound_model = replace(model, outputs=reports) if reports else model
    if any(not math.isfinite(value) for value in parameters.values()):
        raise ValueError("scenario parameter overrides must be finite")
    if solver_options is not None and (
        integration is not None or max_step is not None or solver_overrides
    ):
        raise ValueError("use solver_options or individual solver overrides")
    if isinstance(task, ScenarioTaskIR):
        declared_solver = bool(task.integration_options or task.integration_backend)
        declared_metric = bool(task.numerical_settings)
    else:
        declared_solver = any(
            option.name.startswith("solver.") for option in task.numerical_settings
        )
        declared_metric = any(
            option.name.startswith("metric.") for option in task.numerical_settings
        )
    if integration_origin is None:
        if captured_configuration:
            integration_origin = "configuration"
        elif (
            solver_options is not None
            or integration is not None
            or max_step is not None
            or solver_overrides
        ):
            integration_origin = "run_options"
        elif declared_solver:
            integration_origin = "task"
        else:
            integration_origin = "default"
    metric_origin = metric_origin or (
        "configuration"
        if captured_configuration
        else "run_options"
        if metric_options is not None
        else "task"
        if declared_metric
        else "default"
    )
    values = {
        item.name: item for item in declared_numerical_values(task.numerical_settings)
    }
    if isinstance(task, ScenarioTaskIR) and declared_solver and solver_options is None:
        values.update(
            (item.name, item)
            for item in scenario_integration_values(bound_model, task, parameters)
        )
    if integration is not None:
        values["solver.backend"] = ConfigurationValue("solver.backend", integration)
    if max_step is not None:
        values["solver.max_step"] = ConfigurationValue("solver.max_step", max_step)
    values.update((option.name, option) for option in solver_overrides)
    authored_solver, authored_metric = forward_numerical_options(
        tuple(values.values()),
        default="scipy"
        if scenario
        else default_forward_integration(bound_model, task.metrics),
    )
    solver_options = solver_options or authored_solver
    metric_options = metric_options or authored_metric

    integration_reason = validate_forward_random_readout(
        bound_model, task, solver_options
    )
    diagnostics: list[Diagnostic] = []
    if not require_bounded_root_steps(bound_model, solver_options, diagnostics):
        raise ScenarioValidationError(tuple(diagnostics))
    report_grid = None
    if isinstance(task, ScenarioTaskIR) and (
        reports or task.output_schedule is not None
    ):
        report_grid = resolve_scenario_time_grid(
            bound_model,
            DEFAULT_REPORT_POINTS,
            diagnostics,
            parameters=parameters,
            reports=reports,
            output_schedule=task.output_schedule,
        )
        if report_grid is None:
            raise ScenarioValidationError(tuple(diagnostics))
    if isinstance(solver_options, NativeValueSolverOptions):
        build_numeric_plan(
            native_metric_model_ir(bound_model),
            allow_scheduled_jumps=True,
            allow_root_events=True,
        )
        integrator = "LSODA"
    else:
        if bound_model.root_events and solver_options.fixed_step is not None:
            raise ValueError("root events require an adaptive SciPy solver")
        scipy_solve_ivp_options(
            solver_options, state_vector_order(bound_model), model=bound_model
        )
        integrator = scipy_integrator(bound_model, solver_options)
    if not scenario or dose_input is not None:
        _preflight_task_metrics(metrics, dose_value)
    missing_dose_metrics = tuple(
        metric.name
        for metric in task.metrics
        if dose_input is None
        and metric.time is None
        and METRIC_FUNCTIONS[metric.function].needs_dose
    )

    parameter_input = None
    kind: Literal["scenario", "ensemble", "montecarlo", "sensitivity"]
    if isinstance(task, EnsembleTaskIR):
        kind = "ensemble"
        parameter_input = load_ensemble_parameters(
            model,
            task.parameters_path,
            dataset_path or Path(data_root) / task.parameters_path,
            revision_id=dataset_revision_id,
            bindings=task.parameter_columns,
        )
        member_count = parameter_input.row_count
        seed = (
            (0 if integration_reason is not None else None)
            if not task.variables
            else DEFAULT_MONTE_CARLO_SEED
            if task.seed is None
            else task.seed
        )
    elif isinstance(task, MonteCarloTaskIR):
        kind = "montecarlo"
        member_count = task.samples
        seed = DEFAULT_MONTE_CARLO_SEED if task.seed is None else task.seed
    elif isinstance(task, SensitivityTaskIR):
        kind = "sensitivity"
        member_count = _sensitivity_member_count(task)
        seed = task.seed
    else:
        kind = "scenario"
        member_count, seed = 1, None
    seed_origin: SettingOrigin | Literal["deferred", "unused"] = "unused"
    seed_consumers: tuple[str, ...] = ()
    shape = "metrics"
    stochastic_readout = has_random_outputs(bound_model, task.metrics)
    if isinstance(task, ScenarioTaskIR):
        if stochastic_readout:
            seed, seed_origin, seed_consumers = 0, "default", ("output_readouts",)
        if report_grid is not None and not metrics_only:
            shape = "trajectory_with_metrics" if task.metrics else "trajectory"
    elif isinstance(task, SensitivityTaskIR):
        if task.morris_confirmation is not None:
            shape, seed_consumers = "morris_confirmation", ("trajectory_populations",)
        elif task.sobol_replicates is not None:
            shape, seed_consumers = "replicated_sobol", ("sobol_scrambles",)
        else:
            shape, seed_consumers = "sensitivity_indices", ("design", "bootstrap")
        seed_origin = (
            "configuration"
            if captured_configuration
            else "deferred"
            if seed is None
            else "default"
            if task.seed_authored is False
            else "task"
        )
    else:
        shape = "member_metrics"
        if stochastic_readout:
            seed_consumers = ("output_readouts",)
        if isinstance(task, MonteCarloTaskIR) or task.variables:
            seed_consumers = ("parameter_draws", *seed_consumers)
            seed_origin = (
                "configuration"
                if captured_configuration
                else "run_options"
                if runtime_seed
                else "task"
                if task.seed is not None
                else "default"
            )
        elif stochastic_readout:
            seed = 0
            seed_origin = "configuration" if captured_configuration else "default"

    sobol_workers = None
    if isinstance(task, SensitivityTaskIR) and task.sobol_replicates is not None:
        requested = task.sobol_workers if workers is None else workers
        validate_sobol_workers(requested)
        sobol_workers = SobolWorkerSelection(
            requested,
            min(requested, task.sobol_replicates),
            "run_options"
            if workers is not None
            else "configuration"
            if captured_configuration
            else "default",
        )
    elif workers is not None:
        raise ValueError("workers require replicated Sobol")
    metric_options = metric_options or MetricGridOptions()
    return ForwardPreflight(
        kind,
        task.name,
        model.name,
        model_sha256(model),
        model.time_unit,
        solver_options,
        integrator,
        metric_options,
        metrics,
        _nominal_metric_times(
            bound_model,
            task.metrics,
            parameters,
            metric_times=(
                scenario_metric_times(task)
                if isinstance(task, ScenarioTaskIR)
                else task.metric_times
            ),
            repeated=not scenario,
            max_points=metric_options.max_points,
        ),
        tuple(sorted(parameters.items())),
        member_count,
        seed,
        dose_value,
        missing_dose_metrics,
        parameter_input,
        report_grid,
        integration_reason,
        integration_origin,
        metric_origin,
        seed_origin,
        seed_consumers,
        shape,
        sobol_workers,
        None if dose_input is None else dose_input.unit,
    )


def _sensitivity_member_count(task: SensitivityTaskIR) -> int:
    if task.morris_confirmation is not None:
        return morris_population_confirmation_plan(
            task, task.morris_confirmation
        ).evaluated_rows
    if task.sobol_replicates is not None:
        return sobol_replication_plan(
            task, replicates=task.sobol_replicates
        ).evaluated_rows
    settings = (
        task.morris or MorrisDesignSettings()
        if task.method is SensitivityMethod.MORRIS
        else task.sobol or SobolDesignSettings()
    )
    return settings.resolve(
        task.samples,
        len(task.parameters),
        len(task.metrics),
        group_count=len(task.groups) or None,
    ).evaluated_rows
