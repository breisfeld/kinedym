"""Deterministic scenario configuration and variant resolution services."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

from kinedym.analysis import _task_metric_grid
from kinedym.analysis_metrics import (
    scenario_integration_options,
    scenario_metric_options,
    scenario_metric_times,
    scenario_parameters,
)
from kinedym.backends import DEFAULT_SCIPY_SOLVER_OPTIONS, ScipySolverOptions
from kinedym.backends.dense_archive import DENSE_TRAJECTORY_SCHEMA
from kinedym.backends.dense_trajectory import DenseOutputOptions, validate_dense_model
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import (
    ExpressionIR,
    ForwardNumericalSettingIR,
    ModelIR,
    RegularMetricTimesIR,
    ScenarioTaskIR,
)
from kinedym.metric_resolution import MetricConvergenceError, MetricGridOptions
from kinedym.numerical_configuration import numerical_options, numerical_values
from kinedym.provenance import without_source_spans
from kinedym.result_bundle import canonical_json_bytes, sha256_file
from kinedym.run_detail import IntegrityState, RunDetailService
from kinedym.scenario_runtime import (
    DEFAULT_REPORT_POINTS,
    ScenarioPreflight,
    ScenarioTimeGrid,
    ScenarioValidationError,
    checked_scenario_program,
    dense_scenario_task,
    explicit_times_conflict,
    resolve_scenario_preflight,
    scheduled_scenario_model,
    select_scenario_task,
)
from kinedym.source import SourceFile, SourceSpan
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ConfigurationValue,
    RunState,
    Variant,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import (
    EngineSelection,
    InputRole,
    RandomnessSelection,
    ResolvedExecutionConfiguration,
    TaskSelection,
)

_SOLVER_FIELDS = ("method", "rtol", "atol", "max_step", "fixed_step")
SCENARIO_FIELDS = ("points", *_SOLVER_FIELDS)
_DENSE_FIELDS = ("dense_max_steps", "dense_backend", "dense_metrics")
_CONTROL_DEFAULTS = {"min_step": 0.0, "vectorized": False}
_ADDITIONAL_SOLVER_FIELDS = ("first_step", "lband", "uband", *_CONTROL_DEFAULTS)
_ENGINE_FIELDS = {
    "rtol",
    "atol",
    "max_step",
    "fixed_step",
    *_ADDITIONAL_SOLVER_FIELDS,
    *_DENSE_FIELDS,
}


def scenario_backend(
    values: Mapping[str, str | int | float | bool],
) -> Literal["scipy", "native-lsoda"]:
    if (
        values.get("integration") == "lsoda"
        or values.get("dense_backend") == "native-lsoda"
    ):
        return "native-lsoda"
    return "scipy"


def scenario_engine(
    values: tuple[ConfigurationValue, ...],
    metric_options: MetricGridOptions | None = None,
) -> EngineSelection:
    settings = {value.name: value.value for value in values}
    backend = scenario_backend(settings)
    options = tuple(value for value in values if value.name in _ENGINE_FIELDS)
    if backend == "native-lsoda":
        options += (ConfigurationValue("output_mode", "interpolate"),)
    if metric_options is not None or settings.get("dense_metrics"):
        options += tuple(
            value
            for value in numerical_values(
                DEFAULT_SCIPY_SOLVER_OPTIONS, metric_options or MetricGridOptions()
            )
            if value.name.startswith("metric.")
        )
    return EngineSelection(
        str(backend),
        str(settings["method"]),
        None,
        options,
    )


def scenario_outputs(
    values: tuple[ConfigurationValue, ...], *, named_metrics: bool = False
) -> tuple[str, ...]:
    settings = {value.name: value.value for value in values}
    return (
        "application/json",
        *((DENSE_TRAJECTORY_SCHEMA,) if settings.get("dense_max_steps") else ()),
        *(
            ("scenario-metrics",)
            if named_metrics or settings.get("dense_metrics")
            else ()
        ),
    )


def scenario_dense_options(
    values: dict[str, str | int | float | bool],
) -> DenseOutputOptions | None:
    steps = values.get("dense_max_steps", 0)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise StudyRepositoryError("dense_max_steps must be a nonnegative integer")
    return DenseOutputOptions(steps) if steps else None


def validate_scenario_capture(
    model: ModelIR,
    options: ScipySolverOptions,
    values: dict[str, str | int | float | bool],
) -> None:
    capture = scenario_dense_options(values)
    backend = scenario_backend(values)
    metrics = values.get("dense_metrics", False)
    if backend == "native-lsoda" and (
        options.method != "LSODA"
        or options.fixed_step is not None
        or options.min_step
        or options.first_step is not None
        or options.vectorized
        or options.lband is not None
    ):
        raise StudyRepositoryError(
            "native scenarios require adaptive LSODA without SciPy-specific options"
        )
    if capture is None:
        if values.get("dense_backend") == "native-lsoda" or metrics:
            raise StudyRepositoryError(
                "dense backend and metrics require a step budget"
            )
        return
    try:
        validate_dense_model(model, fixed_step=options.fixed_step)
    except ValueError as error:
        raise StudyRepositoryError(str(error)) from error


def resolve_study_scenario_preflight(
    model: ModelIR,
    options: ScipySolverOptions,
    values: Mapping[str, str | int | float | bool],
    parameters: Mapping[str, float],
    *,
    task: ScenarioTaskIR | None = None,
    metric_options: MetricGridOptions | None = None,
) -> ScenarioPreflight:
    points = values.get("points")
    if points is not None and (
        isinstance(points, bool) or not isinstance(points, int) or points < 2
    ):
        raise StudyRepositoryError("scenario points must be an integer >= 2")
    times_setting = values.get("times")
    if times_setting is not None and not isinstance(times_setting, str):
        raise StudyRepositoryError("scenario times must be comma-separated numbers")
    times: str | tuple[float, ...] | None = times_setting
    reports = () if task is None else task.reports
    output_schedule = None if task is None else task.output_schedule
    metric_schedule = task is not None and not reports and output_schedule is None
    metric_error: Diagnostic | None = None
    if task is not None and metric_schedule:
        try:
            times = tuple(
                float(time)
                for time in _task_metric_grid(
                    model,
                    task.metrics,
                    parameters,
                    metric_times=scenario_metric_times(task),
                    max_points=(
                        metric_options or scenario_metric_options(task)
                    ).max_points,
                )
            )
        except (ValueError, MetricConvergenceError) as error:
            metric_error = Diagnostic(
                "CLI003", DiagnosticSeverity.ERROR, str(error), span=task.span
            )
            times = (0.0,)
    preflight = resolve_scenario_preflight(
        model,
        None if task is not None else points,
        options,
        until=None if task is not None else scenario_until(values),
        times=times,
        parameters=parameters,
        backend=scenario_backend(values),
        reports=reports,
        output_schedule=output_schedule,
    )
    if metric_error is not None:
        return replace(
            preflight,
            time_grid=None,
            diagnostics=(*preflight.diagnostics, metric_error),
        )
    if metric_schedule and preflight.time_grid is not None:
        return replace(
            preflight, time_grid=replace(preflight.time_grid, from_metrics=True)
        )
    return preflight


@dataclass(frozen=True, slots=True)
class ResolvedField:
    name: str
    value: str | int | float | bool
    unit: str | None
    origin: str
    span: SourceSpan | None = None


@dataclass(frozen=True, slots=True)
class VariantDifference:
    name: str
    base_value: str | int | float | bool | None
    resolved_value: str | int | float | bool
    unit: str | None


@dataclass(frozen=True, slots=True)
class DenseMetricPreview:
    task: ScenarioTaskIR
    anchors: tuple[float, ...]
    parameters: dict[str, float]

    def matches(self, other: DenseMetricPreview) -> bool:
        return (
            self.anchors == other.anchors
            and self.parameters == other.parameters
            and scenario_metric_options(self.task)
            == scenario_metric_options(other.task)
            and without_source_spans([metric.to_json() for metric in self.task.metrics])
            == without_source_spans([metric.to_json() for metric in other.task.metrics])
        )


@dataclass(frozen=True, slots=True)
class ScenarioPreview:
    configuration: ResolvedExecutionConfiguration
    fields: tuple[ResolvedField, ...]
    differences: tuple[VariantDifference, ...]
    canonical_json: str
    configuration_generation: int
    preflight: ScenarioPreflight
    sources: tuple[SourceFile, ...] = ()
    report_spans: tuple[SourceSpan | None, ...] = ()
    metric_schedule_span: SourceSpan | None = None
    variant_chain: tuple[Variant, ...] = ()
    dense_metrics: DenseMetricPreview | None = None
    metric_declarations: tuple[ForwardNumericalSettingIR, ...] = ()

    @property
    def root_event_time_unit(self) -> str | None:
        return self.preflight.time_unit if self.preflight.requires_root_step else None

    @property
    def time_grid(self) -> ScenarioTimeGrid | None:
        return self.preflight.time_grid

    @property
    def time_grid_diagnostics(self) -> tuple[Diagnostic, ...]:
        return tuple(
            item
            for item in self.preflight.diagnostics
            if item.code in {"CLI002", "CLI003", "CLI015", "CLI016"}
        )


class ScenarioConfigurationService:
    """Resolve Study intent using documented engine defaults and precedence."""

    def resolve(
        self,
        study_root: str | Path,
        configuration_id: str,
        variant_id: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
        *,
        expected_generation: int | None = None,
        source_text: str | None = None,
        allow_incomplete_solver: bool = False,
        proposed_values: tuple[ConfigurationValue, ...] | None = None,
    ) -> ScenarioPreview:
        with StudyRepository.open(study_root) as repository:
            draft = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            )
            configuration = draft.configuration
            if configuration.kind is not AnalysisKind.SCENARIO:
                raise StudyRepositoryError("configuration is not a scenario")
            if proposed_values is not None:
                configuration = replace(configuration, values=proposed_values)
            model_revision = repository.get_model_revision(
                configuration.model_revision_id
            )
            if model_revision is None:
                raise StudyRepositoryError(
                    f"missing model revision: {configuration.model_revision_id}"
                )
            source = (
                SourceFile.from_path(repository.root / model_revision.source_path)
                if source_text is None
                else SourceFile(
                    str(repository.root / model_revision.source_path), source_text
                )
            )
            task_name = scenario_task_name(configuration.values)
            imports: dict[str, str] = {}
            model, program, checked_diagnostics = checked_scenario_program(
                source, task_name=task_name, loaded_sources=imports
            )
            model_name = model.name
            variants = repository.list_variants()
            chain = _variant_chain(configuration, variants, variant_id)
            validate_scenario_values(configuration.values, time_unit=model.time_unit)
            validate_scenario_values(run_overrides, time_unit=model.time_unit)
            task = (
                None if task_name is None else select_scenario_task(program, task_name)
            )
            sampling_model, parameters = (
                (model, {}) if task is None else scheduled_scenario_model(model, task)
            )
            defaults = (
                DEFAULT_SCIPY_SOLVER_OPTIONS
                if task is None
                else scenario_integration_options(sampling_model, task, parameters)
            )
            fields = _resolve_fields(
                configuration.values,
                chain,
                run_overrides,
                defaults=defaults,
                authored={} if task is None else task.integration_options,
                integration=None if task is None else task.integration_backend,
            )
            values = {field.name: field.value for field in fields}
            if values.get("task") != task_name:
                raise StudyRepositoryError(
                    "scenario variants must use the saved scenario task"
                )
            if task_name is not None and "times" in values:
                raise ScenarioValidationError(
                    (explicit_times_conflict(model.time_unit, named=True),)
                )
            options = scenario_solver_options(values)
            validate_scenario_capture(sampling_model, options, values)
            dense_metrics = None
            metric_task = task
            if values.get("dense_metrics") and task is None:
                metric_task = dense_scenario_task(program, model)
            metric_options = (
                scenario_metric_options(metric_task)
                if metric_task is not None
                and (metric_task.numerical_settings or values.get("dense_metrics"))
                else None
            )
            if values.get("dense_metrics"):
                if metric_task is None or not metric_task.metrics:
                    raise StudyRepositoryError("the selected scenario has no metrics")
                if task is None:
                    parameters = scenario_parameters(model, metric_task, {})
                assert metric_options is not None
                try:
                    anchors = tuple(
                        float(time)
                        for time in _task_metric_grid(
                            sampling_model,
                            metric_task.metrics,
                            parameters,
                            metric_times=scenario_metric_times(metric_task),
                            max_points=metric_options.max_points,
                        )
                    )
                except (ValueError, MetricConvergenceError) as error:
                    raise StudyRepositoryError(str(error)) from error
                dense_metrics = DenseMetricPreview(metric_task, anchors, parameters)
            preflight = resolve_study_scenario_preflight(
                sampling_model,
                options,
                values,
                parameters,
                task=task,
                metric_options=metric_options,
            )
            if not allow_incomplete_solver and any(
                item.code in {"CLI009", "CLI014"} for item in preflight.diagnostics
            ):
                raise ScenarioValidationError(
                    (*checked_diagnostics, *preflight.diagnostics)
                )
            resolved_values = tuple(
                ConfigurationValue(field.name, field.value, field.unit)
                for field in fields
            )
            resolved = ResolvedExecutionConfiguration(
                configuration_id=configuration.configuration_id,
                model_revision_id=configuration.model_revision_id,
                dataset_revision_ids=(),
                task=TaskSelection(
                    AnalysisKind.SCENARIO, task_name or "Direct simulation", model_name
                ),
                engine=scenario_engine(resolved_values, metric_options),
                randomness=RandomnessSelection(None, None),
                outputs=scenario_outputs(
                    resolved_values, named_metrics=bool(task and task.metrics)
                ),
                values=resolved_values,
            )
            base = {item.name: item.value for item in configuration.values}
            differences = tuple(
                VariantDifference(
                    field.name, base.get(field.name), field.value, field.unit
                )
                for field in fields
                if field.origin.startswith("variant:")
            )
            preview = canonical_json_bytes(
                {**resolved.to_json(), "preflight": preflight.to_json()}
            ).decode("utf-8")
            repository.require_configuration_generation(
                configuration_id, draft.generation
            )
            return ScenarioPreview(
                resolved,
                fields,
                differences,
                preview,
                draft.generation,
                preflight,
                (
                    source,
                    *(SourceFile(filename, text) for filename, text in imports.items()),
                ),
                ()
                if task is None
                else tuple(
                    (report.every or report.at_times[0]).span
                    if report.every is not None or report.at_times
                    else report.span
                    for report in task.reports
                ),
                _metric_schedule_span(task),
                chain,
                dense_metrics,
                () if metric_task is None else metric_task.numerical_settings,
            )

    def update_configuration(
        self,
        study_root: str | Path,
        configuration_id: str,
        values: tuple[ConfigurationValue, ...],
        *,
        expected_generation: int | None = None,
    ) -> AnalysisConfiguration:
        validate_scenario_values(values)
        with StudyRepository.open(study_root) as repository, repository.transaction():
            configuration = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            ).configuration
            updated = replace(configuration, values=values)
            if updated != configuration:
                before = tuple(
                    (field.name, field.value, field.unit)
                    for field in _resolve_fields(configuration.values, (), ())
                )
                after = tuple(
                    (field.name, field.value, field.unit)
                    for field in _resolve_fields(values, (), ())
                )
                repository.update_configuration(
                    updated, expected_generation=expected_generation
                )
                if before != after:
                    repository.set_active_scenario_run(configuration_id, None)
            return updated

    def update_model_revision(
        self,
        study_root: str | Path,
        configuration_id: str,
        revision_id: str,
        *,
        expected_generation: int | None = None,
    ) -> AnalysisConfiguration:
        """Bind a saved model revision to the editable simulation."""

        with StudyRepository.open(study_root) as repository, repository.transaction():
            configuration = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            ).configuration
            if configuration.kind is not AnalysisKind.SCENARIO:
                raise StudyRepositoryError("unknown scenario configuration")
            if repository.get_model_revision(revision_id) is None:
                raise StudyRepositoryError(f"unknown model revision: {revision_id}")
            updated = replace(configuration, model_revision_id=revision_id)
            if updated != configuration:
                repository.update_configuration(
                    updated, expected_generation=expected_generation
                )
                repository.set_active_scenario_run(configuration_id, None)
            return updated

    def create_variant(
        self,
        study_root: str | Path,
        configuration_id: str,
        name: str,
        overrides: tuple[ConfigurationValue, ...],
        parent_variant_id: str | None = None,
        *,
        expected_generation: int | None = None,
    ) -> Variant:
        validate_scenario_values(overrides)
        with StudyRepository.open(study_root) as repository, repository.transaction():
            configuration = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            ).configuration
            variant = Variant(
                str(uuid4()),
                configuration.configuration_id,
                name,
                parent_variant_id,
                overrides,
            )
            existing = repository.list_variants()
            _variant_chain(configuration, (*existing, variant), variant.variant_id)
            repository.add_variant(variant)
            return variant

    def copy_completed_run(
        self, study_root: str | Path, run_id: str
    ) -> AnalysisConfiguration:
        """Create editable scenario settings from a verified historical Run."""

        detail = RunDetailService().load(study_root, run_id)
        resolved = detail.resolved_configuration
        manifest = detail.input_manifest
        if (
            detail.run.state is not RunState.COMPLETED
            or detail.integrity is not IntegrityState.VERIFIED
            or resolved is None
            or manifest is None
        ):
            raise StudyRepositoryError("Run has no verified completed inputs to copy")
        if resolved.task.kind is not AnalysisKind.SCENARIO:
            raise StudyRepositoryError("only scenario Runs have editable settings")
        if not has_complete_scenario_settings(resolved.values):
            raise StudyRepositoryError(
                "this Run predates complete recording of executed solver settings"
            )
        validate_scenario_values(resolved.values)
        model_snapshot = next(
            item for item in manifest.files if item.role is InputRole.MODEL_SOURCE
        )
        if model_snapshot.revision_id != resolved.model_revision_id:
            raise StudyRepositoryError("Run model snapshot does not match its settings")
        with StudyRepository.open(study_root) as repository:
            model = repository.get_model_revision(resolved.model_revision_id)
            if model is None or model.sha256 != model_snapshot.sha256:
                raise StudyRepositoryError(
                    "the Run's model revision is unavailable or has changed"
                )
            if sha256_file(repository.root / model.source_path) != model.sha256:
                raise StudyRepositoryError("the saved model revision has changed")
            name = (
                detail.user_metadata.simulation_name
                if detail.user_metadata is not None
                else detail.configuration_name
            )
            configuration = AnalysisConfiguration(
                str(uuid4()),
                repository.study.study_id,
                f"{name} (editable copy)",
                AnalysisKind.SCENARIO,
                resolved.model_revision_id,
                resolved.values,
            )
            with repository.transaction():
                repository.add_configuration(configuration)
                repository.set_active_scenario_run(
                    configuration.configuration_id, run_id
                )
                repository.set_active_configuration(configuration.configuration_id)
            return configuration


def _metric_schedule_span(task: ScenarioTaskIR | None) -> SourceSpan | None:
    if task is None:
        return None
    if isinstance(task.metric_times, RegularMetricTimesIR):
        return task.metric_times.until.span
    if task.metric_times:
        return task.metric_times[0].span
    if task.output_schedule is not None:
        return task.output_schedule.span
    if task.reports:
        return None
    return next(
        (metric.time.span for metric in task.metrics if metric.time is not None),
        task.span,
    )


def _default_fields(defaults: ScipySolverOptions) -> tuple[ResolvedField, ...]:
    values = {
        setting.name.removeprefix("solver."): setting.value
        for setting in numerical_values(defaults, MetricGridOptions())
        if setting.name.startswith("solver.")
    }
    return (
        ResolvedField("points", DEFAULT_REPORT_POINTS, None, "engine_default"),
        ResolvedField("method", defaults.method, None, "engine_default"),
        ResolvedField("rtol", defaults.rtol, None, "engine_default"),
        ResolvedField("atol", values["atol"], None, "engine_default"),
        ResolvedField(
            "max_step",
            "infinity" if math.isinf(defaults.max_step) else defaults.max_step,
            None,
            "engine_default",
        ),
        ResolvedField(
            "fixed_step", defaults.fixed_step or "adaptive", None, "engine_default"
        ),
        *(
            (ResolvedField("min_step", defaults.min_step, None, "engine_default"),)
            if defaults.min_step
            else ()
        ),
        *(
            (ResolvedField("first_step", defaults.first_step, None, "engine_default"),)
            if defaults.first_step is not None
            else ()
        ),
        *(
            ResolvedField(name, value, None, "engine_default")
            for name in ("vectorized", "lband", "uband")
            if (value := values.get(name)) is not None and value != "none"
        ),
    )


def _resolve_fields(
    base: tuple[ConfigurationValue, ...],
    chain: tuple[Variant, ...],
    run_overrides: tuple[ConfigurationValue, ...],
    *,
    defaults: ScipySolverOptions = DEFAULT_SCIPY_SOLVER_OPTIONS,
    authored: Mapping[str, ExpressionIR] | None = None,
    integration: Literal["lsoda"] | None = None,
) -> tuple[ResolvedField, ...]:
    defaults_by_name = {item.name: item for item in _default_fields(defaults)}
    resolved = dict(defaults_by_name)
    if integration is not None:
        resolved["integration"] = ResolvedField(
            "integration", integration, None, "model"
        )
    for name, expression in (authored or {}).items():
        if name in resolved:
            resolved[name] = replace(
                resolved[name], origin="model", span=expression.span
            )
    layers = (
        ("configuration", base),
        *((f"variant:{variant.name}", variant.overrides) for variant in chain),
        ("run_override", run_overrides),
    )
    for origin, settings in layers:
        names = {value.name for value in settings}
        if "times" in names:
            resolved.pop("points", None)
            resolved.pop("until", None)
        elif names.intersection({"points", "until"}) and "times" in resolved:
            resolved.pop("times")
            resolved["points"] = defaults_by_name["points"]
        for value in settings:
            resolved[value.name] = ResolvedField(
                value.name, value.value, value.unit, origin
            )
    dense = resolved.get("dense_max_steps")
    if dense is not None and dense.value == 0:
        for name in _DENSE_FIELDS:
            resolved.pop(name, None)
    else:
        for name, default in (("dense_backend", "scipy"), ("dense_metrics", False)):
            field = resolved.get(name)
            if field is not None and field.value == default:
                resolved.pop(name)
    for name, control_default in _CONTROL_DEFAULTS.items():
        field = resolved.get(name)
        if field is not None and field.value == control_default:
            resolved.pop(name)
    ordered = [
        name
        for name in (*SCENARIO_FIELDS, *_CONTROL_DEFAULTS, *_DENSE_FIELDS)
        if name in resolved
    ]
    ordered.extend(sorted(set(resolved) - set(ordered)))
    return tuple(resolved[name] for name in ordered)


def _variant_chain(
    configuration: AnalysisConfiguration,
    variants: tuple[Variant, ...],
    variant_id: str | None,
) -> tuple[Variant, ...]:
    if variant_id is None:
        return ()
    by_id = {variant.variant_id: variant for variant in variants}
    chain: list[Variant] = []
    seen: set[str] = set()
    current_id: str | None = variant_id
    while current_id is not None:
        if current_id in seen:
            raise StudyRepositoryError("variant inheritance cycle detected")
        seen.add(current_id)
        current = by_id.get(current_id)
        if current is None:
            raise StudyRepositoryError(f"unknown variant: {current_id}")
        if current.configuration_id != configuration.configuration_id:
            raise StudyRepositoryError("variant belongs to a different configuration")
        chain.append(current)
        current_id = current.parent_variant_id
    chain.reverse()
    return tuple(chain)


def scenario_solver_options(
    values: dict[str, str | int | float | bool],
) -> ScipySolverOptions:
    try:
        method = values["method"]
        rtol = values["rtol"]
        atol = values["atol"]
        max_step = values["max_step"]
        fixed_step = values["fixed_step"]
        if not isinstance(method, str):
            raise ValueError("scenario method must be text")
        if isinstance(rtol, bool) or not isinstance(rtol, int | float):
            raise ValueError("scenario rtol must be numeric")
        if isinstance(atol, bool):
            raise ValueError(
                "scenario atol must be numeric or a state tolerance array/map"
            )
        maximum = math.inf if max_step == "infinity" else _positive_float(max_step)
        fixed = None if fixed_step == "adaptive" else _positive_float(fixed_step)
        first = values.get("first_step")
        normalized_atol = numerical_options((ConfigurationValue("solver.atol", atol),))[
            0
        ]
        return ScipySolverOptions(
            method=method,
            rtol=float(rtol),
            atol=normalized_atol.atol,
            max_step=maximum,
            fixed_step=fixed,
            first_step=None if first is None else _positive_float(first),
            min_step=_scenario_min_step(values),
            vectorized=_scenario_vectorized(values),
            lband=_scenario_band(values, "lband"),
            uband=_scenario_band(values, "uband"),
        )
    except (KeyError, ValueError) as error:
        raise StudyRepositoryError(str(error)) from error


def _scenario_band(
    values: Mapping[str, str | int | float | bool], key: str
) -> int | None:
    value = values.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"scenario {key} must be an integer")
    return value


def _positive_float(value: str | int | float | bool) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("solver step must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("solver step must be finite and positive")
    return result


def _scenario_min_step(values: dict[str, str | int | float | bool]) -> float:
    value = values.get("min_step", 0.0)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("scenario min_step must be finite and nonnegative")
    return float(value)


def _scenario_vectorized(values: dict[str, str | int | float | bool]) -> bool:
    value = values.get("vectorized", False)
    if not isinstance(value, bool):
        raise ValueError("scenario vectorized must be boolean")
    return value


def resolved_scenario_values(
    values: tuple[ConfigurationValue, ...],
) -> tuple[ConfigurationValue, ...]:
    """Fill editor defaults without binding or compiling a model."""
    validate_scenario_values(values)
    return tuple(
        ConfigurationValue(field.name, field.value, field.unit)
        for field in _resolve_fields(values, (), ())
    )


def has_complete_scenario_settings(values: tuple[ConfigurationValue, ...]) -> bool:
    """Check that a captured Run includes solver settings and a sampling choice."""
    names = {value.name for value in values}
    return names.issuperset(_SOLVER_FIELDS) and bool(
        names.intersection({"points", "times"})
    )


def scenario_until(values: Mapping[str, str | int | float | bool]) -> float | None:
    """Return the configured end time, in model time units, if one is set."""
    until = values.get("until")
    if until is None:
        return None
    if isinstance(until, bool) or not isinstance(until, int | float):
        raise StudyRepositoryError("scenario end time must be a number")
    return float(until)


def validate_scenario_values(
    values: tuple[ConfigurationValue, ...], *, time_unit: str | None = None
) -> None:
    """Validate editable solver values using the production solver options."""
    names = {value.name for value in values}
    if len(names) != len(values):
        raise StudyRepositoryError("scenario settings must have unique names")
    unknown = names - {
        *SCENARIO_FIELDS,
        *_CONTROL_DEFAULTS,
        *_DENSE_FIELDS,
        "task",
        "integration",
        *_ADDITIONAL_SOLVER_FIELDS,
        "times",
        "until",
    }
    if unknown:
        raise StudyRepositoryError(
            f"unsupported scenario settings: {', '.join(sorted(unknown))}"
        )
    resolved = {field.name: field.value for field in _resolve_fields(values, (), ())}
    authored = {item.name: item.value for item in values}
    scenario_task_name(values)
    if "times" in names and names.intersection({"points", "until", "task"}):
        raise ScenarioValidationError(
            (explicit_times_conflict(time_unit, named="task" in names),)
        )
    try:
        _scenario_min_step(authored)
        _scenario_vectorized(authored)
    except ValueError as error:
        raise StudyRepositoryError(str(error)) from error
    scenario_dense_options(authored)
    if authored.get("dense_backend", "scipy") not in {"scipy", "native-lsoda"}:
        raise StudyRepositoryError("dense_backend must be scipy or native-lsoda")
    if authored.get("integration", "scipy") not in {"scipy", "lsoda"}:
        raise StudyRepositoryError("integration must be scipy or lsoda")
    if not isinstance(authored.get("dense_metrics", False), bool):
        raise StudyRepositoryError("dense_metrics must be boolean")
    if any(
        item.unit is not None
        for item in values
        if item.name in (*_DENSE_FIELDS, "vectorized")
    ):
        raise StudyRepositoryError("dense options and vectorized must be dimensionless")
    points = resolved.get("points", DEFAULT_REPORT_POINTS)
    if isinstance(points, bool) or not isinstance(points, int) or points < 2:
        raise StudyRepositoryError("scenario points must be an integer >= 2")
    until = scenario_until(authored)
    if until is not None and not (math.isfinite(until) and until > 0):
        raise StudyRepositoryError("scenario end time must be finite and positive")
    if any(
        item.name in {"times", "until"} and item.unit is not None for item in values
    ):
        raise StudyRepositoryError("scenario times are in model time units")
    if "times" in names and not isinstance(authored["times"], str):
        raise StudyRepositoryError("scenario times must be comma-separated numbers")
    # Overrides can specify a control whose effective method comes from another layer.
    scenario_solver_options(
        {
            name: value
            for name, value in resolved.items()
            if name not in _CONTROL_DEFAULTS
        }
    )


def scenario_task_name(values: tuple[ConfigurationValue, ...]) -> str | None:
    for value in values:
        if value.name == "task":
            if (
                not isinstance(value.value, str)
                or not value.value
                or value.unit is not None
            ):
                raise StudyRepositoryError("scenario task must be a name")
            return value.value
    return None
