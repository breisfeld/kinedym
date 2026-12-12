"""Resolved Study configuration for ensemble and Monte Carlo tasks."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

from kinedym._filesystem import sync_directory
from kinedym.analysis_registry import (
    AnalysisRegistry,
    ForwardAnalysisDescriptor,
    RandomnessContract,
    SampleRetentionPolicy,
    _load_program,
)
from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.forward_preflight import ForwardPreflight, prepare_forward_preflight
from kinedym.ir import (
    EnsembleTaskIR,
    ModelIR,
    MonteCarloTaskIR,
    ProgramIR,
    SensitivityTaskIR,
)
from kinedym.morris_confirmation import (
    MORRIS_CONFIRMATION_ESTIMATOR,
    MORRIS_CONFIRMATION_INTERVAL,
    MORRIS_CONFIRMATION_SCHEMA,
    MORRIS_CONFIRMATION_STREAM_POLICY,
    MorrisConfirmationPlan,
    MorrisPopulationConfirmationRequest,
    morris_population_confirmation_plan,
    preflight_morris_confirmation,
)
from kinedym.numerical_configuration import (
    FORWARD_NUMERICAL_SETTINGS,
    declared_numerical_values,
    forward_numerical_options,
    resolved_forward_numerical_values,
)
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.sensitivity_options import (
    INTERVAL_SCOPE,
    MorrisDesignPlan,
    MorrisDesignSettings,
    SensitivityUncertaintySettings,
    SobolDesignPlan,
)
from kinedym.sobol_replication import (
    REPLICATE_STREAM_POLICY,
    REPLICATED_SOBOL_INTERVAL_METHOD,
    REPLICATED_SOBOL_POINT_ESTIMATOR,
    REPLICATED_SOBOL_SCHEMA,
    ReplicatedSobolRequest,
    SobolReplicationPlan,
    sobol_replication_plan,
)
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ConfigurationValue,
    DatasetRevision,
    SnapshotStatus,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import (
    EngineSelection,
    InputRole,
    RandomnessSelection,
    ResolvedExecutionConfiguration,
    SnapshotSource,
    TaskSelection,
)
from kinedym.study_submission import require_same_resolution, transient_configuration

REPLICATION_BASE_SAMPLES = "sobol.replication.base_samples"
REPLICATION_REPLICATES = "sobol.replication.replicates"
REPLICATION_WORKERS = "sobol.replication.workers"
REPLICATION_BUDGETS = frozenset({REPLICATION_BASE_SAMPLES, REPLICATION_REPLICATES})
REPLICATION_INPUTS = REPLICATION_BUDGETS | {REPLICATION_WORKERS}
CONFIRMATION_TRAJECTORIES = "morris.confirmation.trajectories_per_batch"
CONFIRMATION_BATCHES = "morris.confirmation.batches"
CONFIRMATION_INPUTS = frozenset({CONFIRMATION_TRAJECTORIES, CONFIRMATION_BATCHES})


def confirmation_values(
    request: MorrisPopulationConfirmationRequest,
) -> tuple[ConfigurationValue, ...]:
    """Save explicit confirmation budgets without changing legacy task settings."""
    return (
        ConfigurationValue(CONFIRMATION_TRAJECTORIES, request.trajectories_per_batch),
        ConfigurationValue(CONFIRMATION_BATCHES, request.batches),
    )


def confirmation_request(
    values: tuple[ConfigurationValue, ...],
) -> MorrisPopulationConfirmationRequest | None:
    entries = tuple(item for item in values if item.name in CONFIRMATION_INPUTS)
    if not entries:
        return None
    if len({item.name for item in entries}) != len(entries):
        raise StudyRepositoryError("duplicate Morris confirmation budget")
    if any(item.unit is not None for item in entries):
        raise StudyRepositoryError("Morris confirmation budgets must be dimensionless")
    selected = {item.name: item.value for item in entries}
    if set(selected) != CONFIRMATION_INPUTS:
        raise StudyRepositoryError(
            "Morris confirmation requires both trajectories_per_batch and batches"
        )
    trajectories, batches = (
        selected[CONFIRMATION_TRAJECTORIES],
        selected[CONFIRMATION_BATCHES],
    )
    if not isinstance(trajectories, int) or not isinstance(batches, int):
        raise StudyRepositoryError("Morris confirmation budgets must be integers")
    return MorrisPopulationConfirmationRequest(trajectories, batches)


def _confirmation_metadata(
    plan: MorrisConfirmationPlan, metrics: tuple[str, ...]
) -> tuple[ConfigurationValue, ...]:
    return (
        ConfigurationValue(
            "morris.confirmation.result_schema", MORRIS_CONFIRMATION_SCHEMA
        ),
        ConfigurationValue(
            "morris.confirmation.point_estimator", MORRIS_CONFIRMATION_ESTIMATOR
        ),
        ConfigurationValue(
            "morris.confirmation.interval_method", MORRIS_CONFIRMATION_INTERVAL
        ),
        ConfigurationValue(
            "morris.confirmation.stream_policy", MORRIS_CONFIRMATION_STREAM_POLICY
        ),
        ConfigurationValue(
            "morris.confirmation.screening_rows", plan.screening.evaluated_rows
        ),
        ConfigurationValue(
            "morris.confirmation.confirmation_rows", plan.confirmation_rows
        ),
        ConfigurationValue("morris.confirmation.evaluated_rows", plan.evaluated_rows),
        ConfigurationValue(
            "morris.confirmation.retained_array_bytes", plan.retained_array_bytes
        ),
        ConfigurationValue(
            "morris.confirmation.metric_names",
            canonical_json_bytes(list(metrics)).decode("utf-8"),
        ),
        ConfigurationValue("morris.confirmation.coverage_qualified", False),
    )


def replication_values(
    request: ReplicatedSobolRequest,
) -> tuple[ConfigurationValue, ...]:
    """Serialize an explicit request for saved settings or worker run overrides."""
    values = (
        ConfigurationValue(REPLICATION_BASE_SAMPLES, request.base_samples),
        ConfigurationValue(REPLICATION_REPLICATES, request.replicates),
    )
    return (
        values
        if request.workers == 1
        else (*values, ConfigurationValue(REPLICATION_WORKERS, request.workers))
    )


def replication_request(
    values: tuple[ConfigurationValue, ...],
    *,
    declared_plan: SobolReplicationPlan | None = None,
) -> ReplicatedSobolRequest | None:
    if any(item.unit is not None for item in values if item.name in REPLICATION_INPUTS):
        raise StudyRepositoryError(
            "replicated Sobol budgets must be dimensionless integers"
        )
    selected = {
        item.name: item.value for item in values if item.name in REPLICATION_INPUTS
    }
    if not selected:
        return None
    if declared_plan is not None and selected.keys() == {REPLICATION_WORKERS}:
        selected[REPLICATION_BASE_SAMPLES] = (
            declared_plan.per_replicate.base_sample_count
        )
        selected[REPLICATION_REPLICATES] = declared_plan.replicates
    if not set(selected) >= REPLICATION_BUDGETS:
        raise StudyRepositoryError(
            "replicated Sobol requires both base_samples and replicates"
        )
    base, count = selected[REPLICATION_BASE_SAMPLES], selected[REPLICATION_REPLICATES]
    workers = selected.get(REPLICATION_WORKERS, 1)
    if (
        not isinstance(base, int)
        or not isinstance(count, int)
        or not isinstance(workers, int)
    ):
        raise StudyRepositoryError("replicated Sobol budgets must be integers")
    return ReplicatedSobolRequest(base, count, workers)


def _replication_metadata(plan: SobolReplicationPlan) -> tuple[ConfigurationValue, ...]:
    return (
        ConfigurationValue("sobol.replication.result_schema", REPLICATED_SOBOL_SCHEMA),
        ConfigurationValue(
            "sobol.replication.point_estimator", REPLICATED_SOBOL_POINT_ESTIMATOR
        ),
        ConfigurationValue(
            "sobol.replication.interval_method", REPLICATED_SOBOL_INTERVAL_METHOD
        ),
        ConfigurationValue("sobol.replication.stream_policy", REPLICATE_STREAM_POLICY),
        ConfigurationValue("sobol.replication.evaluated_rows", plan.evaluated_rows),
        ConfigurationValue(
            "sobol.replication.retained_array_bytes", plan.retained_array_bytes
        ),
        ConfigurationValue("sobol.replication.coverage_qualified", False),
    )


@dataclass(frozen=True, slots=True)
class ForwardAnalysisPreview:
    descriptor: ForwardAnalysisDescriptor
    configuration: ResolvedExecutionConfiguration
    sources: tuple[SnapshotSource, ...]
    canonical_json: str
    replication: ReplicatedSobolRequest | None = None
    confirmation: MorrisPopulationConfirmationRequest | None = None


def prepare_resolved_forward(
    program: ProgramIR,
    preview: ForwardAnalysisPreview,
    *,
    data_root: Path | None = None,
) -> tuple[
    ModelIR, EnsembleTaskIR | MonteCarloTaskIR | SensitivityTaskIR, ForwardPreflight
]:
    selection = preview.configuration.task
    models = tuple(model for model in program.models if model.name == selection.model)
    groups: dict[
        AnalysisKind, tuple[EnsembleTaskIR | MonteCarloTaskIR | SensitivityTaskIR, ...]
    ] = {
        AnalysisKind.MONTE_CARLO: program.montecarlo_tasks,
        AnalysisKind.ENSEMBLE: program.ensemble_tasks,
        AnalysisKind.SENSITIVITY: program.sensitivity_tasks,
    }
    tasks = groups.get(selection.kind, ())
    matches = tuple(task for task in tasks if task.name == selection.name)
    if len(models) != 1 or len(matches) != 1 or matches[0].model != selection.model:
        raise StudyRepositoryError("resolved forward task or model disappeared")
    model, task = models[0], matches[0]
    if isinstance(task, SensitivityTaskIR):
        request = replication_request(preview.configuration.values)
        confirmation = confirmation_request(preview.configuration.values)
        if request != preview.replication or confirmation != preview.confirmation:
            raise StudyRepositoryError(
                "captured sensitivity request differs from preview"
            )
        if request is not None and confirmation is not None:
            raise StudyRepositoryError(
                "Sobol replication and Morris confirmation conflict"
            )
        if (
            request is not None or confirmation is not None
        ) and task.seed != preview.configuration.randomness.seed:
            raise StudyRepositoryError("captured sensitivity seed differs from source")
        if request is not None:
            task = replace(request.configure(task), sobol_replicates=request.replicates)
        if confirmation is not None:
            if (
                morris_population_confirmation_plan(task, confirmation)
                != preview.descriptor.morris_confirmation
            ):
                raise StudyRepositoryError("Morris captured plan differs from source")
            task = replace(task, morris_confirmation=confirmation)
    dataset = next(
        (source for source in preview.sources if source.role is InputRole.DATASET), None
    )
    dataset_path = None
    if isinstance(task, EnsembleTaskIR):
        if dataset is None or dataset.logical_path != task.parameters_path:
            raise StudyRepositoryError(
                "ensemble task lacks its selected dataset binding"
            )
        dataset_path = (
            dataset.source_path
            if data_root is None
            else data_root / dataset.logical_path
        )
    solver, metric = forward_numerical_options(preview.configuration.engine.options)
    plan = prepare_forward_preflight(
        model,
        task,
        solver_options=solver,
        metric_options=metric,
        dataset_path=dataset_path,
        dataset_revision_id=None if dataset is None else dataset.revision_id,
        captured_configuration=True,
    )
    return model, task, plan


class DatasetSnapshotService:
    """Copy an external dataset into immutable Study-owned storage."""

    def register(
        self, study_root: str | Path, source_path: str | Path, name: str | None = None
    ) -> DatasetRevision:
        source = Path(source_path)
        if source.is_symlink() or not source.is_file():
            raise StudyRepositoryError("dataset source must be a regular file")
        data = source.read_bytes()
        revision_id = str(uuid4())
        with StudyRepository.open(study_root) as repository:
            filename = source.name
            relative = f"datasets/{revision_id}/{filename}"
            destination = repository.root / relative
            _write_immutable(destination, data)
            revision = DatasetRevision(
                revision_id=revision_id,
                study_id=repository.study.study_id,
                name=filename if name is None else name,
                source_path=relative,
                sha256=sha256_bytes(data),
                byte_count=len(data),
                snapshot_status=SnapshotStatus.SNAPSHOTTED,
                created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            )
            try:
                repository.add_dataset_revision(revision)
            except (OSError, sqlite3.Error, StudyRepositoryError, ValueError):
                destination.unlink(missing_ok=True)
                destination.parent.rmdir()
                raise
            return revision


class ForwardAnalysisConfigurationService:
    """Resolve a checked forward task and all immutable inputs for a Run."""

    def __init__(self, registry: AnalysisRegistry | None = None) -> None:
        self._registry = registry or AnalysisRegistry()

    def resolve(
        self, study_root: str | Path, configuration_id: str
    ) -> ForwardAnalysisPreview:
        return self.resolve_inputs(study_root, configuration_id)

    def inspect_inputs(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        source_text: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
        expected_generation: int | None = None,
    ) -> ForwardPreflight:
        """Inspect the inputs and numerical settings selected for a Study Run."""
        with StudyRepository.open(study_root) as repository:
            draft = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            )
            plan = self.inspect_configuration(
                repository,
                transient_configuration(draft.configuration, run_overrides),
                source_text=source_text,
            )
            repository.require_configuration_generation(
                configuration_id, draft.generation
            )
            return plan

    def inspect_configuration(
        self,
        repository: StudyRepository,
        configuration: AnalysisConfiguration,
        *,
        source_text: str | None = None,
    ) -> ForwardPreflight:
        """Validate a candidate forward configuration and its pinned inputs."""
        return self.inspect_resolved_configuration(
            repository, configuration, source_text=source_text
        )[1]

    def inspect_resolved_configuration(
        self,
        repository: StudyRepository,
        configuration: AnalysisConfiguration,
        *,
        source_text: str | None = None,
    ) -> tuple[ForwardAnalysisPreview, ForwardPreflight]:
        preview = self._resolve_configuration(repository, configuration, source_text)
        program = _load_program(
            repository.root, configuration.model_revision_id, source_text=source_text
        )
        _, _, plan = prepare_resolved_forward(program, preview)
        if plan.parameter_input is not None:
            captured = plan.parameter_input
            dataset = repository.get_dataset_revision(captured.revision_id or "")
            if (
                dataset is None
                or dataset.sha256 != captured.sha256
                or dataset.byte_count != captured.byte_count
            ):
                raise StudyRepositoryError(
                    "ensemble dataset changed during input inspection"
                )
        return preview, plan

    def resolve_inputs(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        source_text: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
        replication: ReplicatedSobolRequest | None = None,
        confirmation: MorrisPopulationConfirmationRequest | None = None,
    ) -> ForwardAnalysisPreview:
        with StudyRepository.open(study_root) as repository:
            configuration = repository.get_configuration(configuration_id)
            if configuration is None:
                raise StudyRepositoryError(
                    f"unknown analysis configuration: {configuration_id}"
                )
            if configuration.kind not in {
                AnalysisKind.ENSEMBLE,
                AnalysisKind.MONTE_CARLO,
                AnalysisKind.SENSITIVITY,
            }:
                raise StudyRepositoryError(
                    "configuration is not an ensemble, Monte Carlo, "
                    "or sensitivity analysis"
                )
            if replication is not None:
                run_overrides += replication_values(replication)
            if confirmation is not None:
                run_overrides += confirmation_values(confirmation)
            configuration = transient_configuration(configuration, run_overrides)
            return self._resolve_configuration(
                repository,
                transient_configuration(configuration, run_overrides),
                source_text,
            )

    def resolve_frozen(
        self,
        study_root: str | Path,
        captured: ResolvedExecutionConfiguration,
        source_text: str,
    ) -> ForwardAnalysisPreview:
        """Re-resolve a Run's captured task from its frozen source only.

        The result must equal ``captured``; otherwise this version would
        interpret the frozen task differently and a rerun is refused.
        """
        with StudyRepository.open(study_root) as repository:
            stored = repository.get_configuration(captured.configuration_id)
            if stored is None:
                raise StudyRepositoryError("the captured analysis no longer exists")
            values = [ConfigurationValue("task", captured.task.name)]
            values.extend(
                item
                for item in captured.values
                if item.name in REPLICATION_INPUTS | CONFIRMATION_INPUTS
            )
            values.extend(
                item
                for item in captured.engine.options
                if item.name in FORWARD_NUMERICAL_SETTINGS
            )
            legacy_solver = all(
                item.name != "solver.backend" for item in captured.engine.options
            )
            if legacy_solver:
                values.append(ConfigurationValue("solver.backend", "scipy"))
            if captured.task.kind is AnalysisKind.ENSEMBLE:
                values.extend(
                    ConfigurationValue("dataset_revision_id", dataset_id)
                    for dataset_id in captured.dataset_revision_ids
                )
            preview = self._resolve_configuration(
                repository,
                replace(
                    stored,
                    kind=captured.task.kind,
                    model_revision_id=captured.model_revision_id,
                    values=tuple(values),
                ),
                source_text,
            )
        sobol_names = {f"sobol.{field.name}" for field in fields(SobolDesignPlan)}
        captured_names = {item.name for item in captured.values}
        sobol_plan = preview.descriptor.sobol_design
        if (
            sobol_plan is not None
            and not sobol_plan.calc_second_order
            and not (captured_names & sobol_names)
        ):
            preview = replace(
                preview,
                configuration=replace(
                    preview.configuration,
                    values=tuple(
                        item
                        for item in preview.configuration.values
                        if item.name not in sobol_names
                    ),
                ),
            )
        morris_names = {f"morris.{field.name}" for field in fields(MorrisDesignPlan)}
        captured_names = {item.name for item in captured.values}
        plan = preview.descriptor.morris_design
        if (
            plan is not None
            and not (captured_names & morris_names)
            and (plan.num_levels, plan.optimal_trajectories, plan.local_optimization)
            == (MorrisDesignSettings().num_levels, None, True)
        ):
            preview = replace(
                preview,
                configuration=replace(
                    preview.configuration,
                    values=tuple(
                        item
                        for item in preview.configuration.values
                        if item.name not in morris_names
                    ),
                ),
            )
        # Old snapshots predate these fields. Preserve their resolution only
        # when the captured source still requests the legacy uncertainty defaults.
        defaults = SensitivityUncertaintySettings()
        uncertainty_names = {
            "bootstrap_resamples",
            "confidence_level",
            "interval_scope",
        }
        captured_names = {item.name for item in captured.values}
        if captured.task.kind is AnalysisKind.SENSITIVITY and not (
            captured_names & uncertainty_names
        ):
            effective = {item.name: item.value for item in preview.configuration.values}
            if (
                effective.get("bootstrap_resamples") == defaults.bootstrap_resamples
                and effective.get("confidence_level") == defaults.confidence_level
            ):
                preview = replace(
                    preview,
                    configuration=replace(
                        preview.configuration,
                        values=tuple(
                            item
                            for item in preview.configuration.values
                            if item.name not in uncertainty_names
                        ),
                    ),
                )
        if legacy_solver:
            engine = preview.configuration.engine
            preview = replace(
                preview,
                configuration=replace(
                    preview.configuration,
                    engine=replace(
                        engine,
                        options=tuple(
                            item
                            for item in engine.options
                            if item.name != "solver.backend"
                        ),
                    )
                    if captured.engine.options
                    else captured.engine,
                ),
            )
        preview = replace(
            preview,
            canonical_json=canonical_json_bytes(preview.configuration.to_json()).decode(
                "utf-8"
            ),
        )
        require_same_resolution(preview.configuration, captured)
        return preview

    def _resolve_configuration(
        self,
        repository: StudyRepository,
        configuration: AnalysisConfiguration,
        source_text: str | None,
    ) -> ForwardAnalysisPreview:
        values = {item.name: item for item in configuration.values}
        allowed = (
            {"task", "dataset_revision_id"}
            | FORWARD_NUMERICAL_SETTINGS
            | REPLICATION_INPUTS
            | CONFIRMATION_INPUTS
        )
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise StudyRepositoryError(
                f"unsupported forward-analysis settings: {', '.join(unknown)}"
            )
        task_name = _text_value(values.get("task"), "task")
        descriptor = self._registry.select(
            repository.root,
            configuration.model_revision_id,
            configuration.kind,
            task_name,
            source_text=source_text,
        )
        declared_plan = descriptor.sobol_replication
        request = replication_request(configuration.values, declared_plan=declared_plan)
        confirmation = confirmation_request(configuration.values)
        declared_confirmation = descriptor.morris_confirmation
        if declared_confirmation is not None:
            declared_request = MorrisPopulationConfirmationRequest(
                declared_confirmation.per_confirmation_batch.candidate_trajectories,
                declared_confirmation.batches,
            )
            if confirmation is not None and confirmation != declared_request:
                raise StudyRepositoryError(
                    "Morris confirmation override conflicts with "
                    "the declared task budgets"
                )
            confirmation = declared_request
        if request is not None and confirmation is not None:
            raise StudyRepositoryError(
                "Sobol replication and Morris confirmation conflict"
            )
        if declared_plan is not None:
            declared = ReplicatedSobolRequest(
                declared_plan.per_replicate.base_sample_count,
                declared_plan.replicates,
                descriptor.sobol_workers,
            )
            if request is not None and (request.base_samples, request.replicates) != (
                declared.base_samples,
                declared.replicates,
            ):
                raise StudyRepositoryError(
                    "replicated Sobol override conflicts with the declared task budgets"
                )
            request = declared if request is None else request
        replication_plan: SobolReplicationPlan | None = None
        if request is not None:
            if descriptor.kind is not AnalysisKind.SENSITIVITY:
                raise StudyRepositoryError(
                    "replicated Sobol settings require a sensitivity analysis"
                )
            program = _load_program(
                repository.root,
                configuration.model_revision_id,
                source_text=source_text,
            )
            task = request.configure(
                next(
                    task
                    for task in program.sensitivity_tasks
                    if task.name == descriptor.name
                )
            )
            # Checked DSL sensitivity seeds are nonnegative integers, default zero.
            if task.seed is None:
                raise StudyRepositoryError(
                    "tracked replicated Sobol requires a declared seed"
                )
            replication_plan = sobol_replication_plan(
                task, replicates=request.replicates
            )
            descriptor = replace(
                descriptor,
                member_count=request.base_samples,
                sobol_design=replication_plan.per_replicate,
                sobol_replication=replication_plan,
                sobol_workers=request.workers,
                retention_policy=SampleRetentionPolicy.REPLICATED_SOBOL_DESIGNS_METRICS_AND_INDICES,
                randomness=RandomnessContract(
                    task.seed, "SeedSequence", REPLICATE_STREAM_POLICY
                ),
            )
        confirmation_plan: MorrisConfirmationPlan | None = None
        if confirmation is not None:
            if (
                descriptor.kind is not AnalysisKind.SENSITIVITY
                or declared_plan is not None
            ):
                raise StudyRepositoryError(
                    "Morris confirmation requires a Morris sensitivity task"
                )
            program = _load_program(
                repository.root,
                configuration.model_revision_id,
                source_text=source_text,
            )
            task = next(
                task
                for task in program.sensitivity_tasks
                if task.name == descriptor.name
            )
            model = next(model for model in program.models if model.name == task.model)
            confirmation_plan = preflight_morris_confirmation(model, task, confirmation)
            if task.seed is None:
                raise StudyRepositoryError(
                    "tracked Morris confirmation requires a declared seed"
                )
            descriptor = replace(
                descriptor,
                morris_design=confirmation_plan.screening,
                morris_confirmation=confirmation_plan,
                retention_policy=SampleRetentionPolicy.MORRIS_CONFIRMATION_DESIGNS_METRICS_AND_EFFECTS,
                randomness=RandomnessContract(
                    task.seed, "SeedSequence", MORRIS_CONFIRMATION_STREAM_POLICY
                ),
            )
        model_revision = repository.get_model_revision(configuration.model_revision_id)
        if model_revision is None:
            raise StudyRepositoryError(
                f"missing model revision: {configuration.model_revision_id}"
            )
        sources = [
            SnapshotSource(
                "model.kdym",
                repository.root / model_revision.source_path,
                InputRole.MODEL_SOURCE,
                model_revision.revision_id,
            )
        ]
        dataset_ids: tuple[str, ...] = ()
        if descriptor.kind is AnalysisKind.ENSEMBLE:
            dataset_id = _text_value(
                values.get("dataset_revision_id"), "dataset_revision_id"
            )
            dataset = repository.get_dataset_revision(dataset_id)
            if dataset is None:
                raise StudyRepositoryError(f"unknown dataset revision: {dataset_id}")
            _verify_dataset(repository.root, dataset, descriptor)
            dataset_ids = (dataset.revision_id,)
            sources.append(
                SnapshotSource(
                    descriptor.dataset_paths[0],
                    repository.root / dataset.source_path,
                    InputRole.DATASET,
                    dataset.revision_id,
                )
            )
        elif "dataset_revision_id" in values:
            raise StudyRepositoryError(
                "Monte Carlo and sensitivity configurations do not accept "
                "a dataset revision"
            )
        numerical_inputs = {
            item.name: item
            for item in (
                *declared_numerical_values(descriptor.numerical_settings),
                *configuration.values,
            )
        }
        numerics = resolved_forward_numerical_values(
            tuple(numerical_inputs.values()), default=descriptor.default_integration
        )
        solver, _metric = forward_numerical_options(numerics)
        native = isinstance(solver, NativeValueSolverOptions)
        integration_backend = "native-lsoda" if native else "scipy"
        randomness = descriptor.randomness
        resolved_value_list = [
            ConfigurationValue("task", descriptor.name),
            ConfigurationValue(
                "failed_member_policy", descriptor.failed_member_policy.value
            ),
            ConfigurationValue("retention_policy", descriptor.retention_policy.value),
        ]
        if descriptor.member_count is not None:
            resolved_value_list.append(
                ConfigurationValue("member_count", descriptor.member_count)
            )
        if descriptor.method is not None:
            resolved_value_list.append(ConfigurationValue("method", descriptor.method))
        if descriptor.uncertainty is not None:
            if request is None and confirmation is None:
                resolved_value_list.append(
                    ConfigurationValue(
                        "bootstrap_resamples",
                        descriptor.uncertainty.bootstrap_resamples,
                    )
                )
            resolved_value_list.extend(
                (
                    ConfigurationValue(
                        "confidence_level", descriptor.uncertainty.confidence_level
                    ),
                    ConfigurationValue("interval_scope", INTERVAL_SCOPE),
                )
            )
        if request is not None and replication_plan is not None:
            resolved_value_list.extend(replication_values(request))
            resolved_value_list.extend(_replication_metadata(replication_plan))
            if request.workers != 1:
                resolved_value_list.append(
                    ConfigurationValue(
                        "sobol.replication.effective_workers",
                        min(request.workers, request.replicates),
                    )
                )
        if confirmation is not None and confirmation_plan is not None:
            resolved_value_list.extend(confirmation_values(confirmation))
            resolved_value_list.extend(
                _confirmation_metadata(confirmation_plan, descriptor.metrics)
            )
        if descriptor.morris_design is not None:
            plan = descriptor.morris_design
            resolved_value_list.extend(
                (
                    ConfigurationValue("morris.num_levels", plan.num_levels),
                    ConfigurationValue(
                        "morris.optimal_trajectories",
                        "all"
                        if plan.optimal_trajectories is None
                        else plan.optimal_trajectories,
                    ),
                    ConfigurationValue(
                        "morris.local_optimization", plan.local_optimization
                    ),
                    ConfigurationValue("morris.optimization", plan.optimization),
                    ConfigurationValue(
                        "morris.candidate_trajectories", plan.candidate_trajectories
                    ),
                    ConfigurationValue(
                        "morris.retained_trajectories", plan.retained_trajectories
                    ),
                    ConfigurationValue(
                        "morris.physical_parameter_count", plan.physical_parameter_count
                    ),
                    ConfigurationValue(
                        "morris.effective_group_count", plan.effective_group_count
                    ),
                    ConfigurationValue("morris.evaluated_rows", plan.evaluated_rows),
                    ConfigurationValue(
                        "morris.retained_array_bytes", plan.retained_array_bytes
                    ),
                    ConfigurationValue(
                        "morris.candidate_design_bytes", plan.candidate_design_bytes
                    ),
                    ConfigurationValue(
                        "morris.selection_combinations",
                        "not_applicable"
                        if plan.selection_combinations is None
                        else plan.selection_combinations,
                    ),
                )
            )
        if descriptor.sobol_design is not None:
            sobol = descriptor.sobol_design
            resolved_value_list.extend(
                (
                    ConfigurationValue(
                        "sobol.calc_second_order", sobol.calc_second_order
                    ),
                    ConfigurationValue(
                        "sobol.base_sample_count", sobol.base_sample_count
                    ),
                    ConfigurationValue(
                        "sobol.physical_parameter_count", sobol.physical_parameter_count
                    ),
                    ConfigurationValue(
                        "sobol.effective_group_count", sobol.effective_group_count
                    ),
                    ConfigurationValue("sobol.rows_per_sample", sobol.rows_per_sample),
                    ConfigurationValue("sobol.evaluated_rows", sobol.evaluated_rows),
                    ConfigurationValue(
                        "sobol.retained_array_bytes", sobol.retained_array_bytes
                    ),
                )
            )
        if descriptor.grouping is not None:
            resolved_value_list.append(
                ConfigurationValue(
                    "sensitivity.groups",
                    canonical_json_bytes(
                        [group.to_json() for group in descriptor.grouping.groups]
                    ).decode("utf-8"),
                )
            )
        resolved = ResolvedExecutionConfiguration(
            configuration_id=configuration.configuration_id,
            model_revision_id=configuration.model_revision_id,
            dataset_revision_ids=dataset_ids,
            task=TaskSelection(descriptor.kind, descriptor.name, descriptor.model),
            engine=EngineSelection(
                integration_backend,
                "LSODA"
                if isinstance(solver, NativeValueSolverOptions)
                else solver.method,
                None,
                numerics,
            ),
            randomness=(
                RandomnessSelection(None, None)
                if randomness is None
                else RandomnessSelection(
                    randomness.algorithm,
                    randomness.seed,
                    (randomness.stream_assignment,),
                )
            ),
            outputs=("application/json",),
            values=tuple(resolved_value_list),
        )
        return ForwardAnalysisPreview(
            descriptor,
            resolved,
            tuple(sources),
            canonical_json_bytes(resolved.to_json()).decode("utf-8"),
            request,
            confirmation,
        )


def _text_value(value: ConfigurationValue | None, name: str) -> str:
    if value is None or not isinstance(value.value, str) or not value.value:
        raise StudyRepositoryError(f"forward analysis requires text setting {name!r}")
    return value.value


def _verify_dataset(
    root: Path, dataset: DatasetRevision, descriptor: ForwardAnalysisDescriptor
) -> None:
    if dataset.snapshot_status is not SnapshotStatus.SNAPSHOTTED:
        raise StudyRepositoryError("ensemble input must be an immutable snapshot")
    expected_name = PurePosixPath(descriptor.dataset_paths[0]).name
    if Path(dataset.source_path).name != expected_name:
        raise StudyRepositoryError(
            f"ensemble task expects dataset filename {expected_name!r}"
        )
    data = (root / dataset.source_path).read_bytes()
    if len(data) != dataset.byte_count or sha256_bytes(data) != dataset.sha256:
        raise StudyRepositoryError(
            f"dataset revision checksum mismatch: {dataset.source_path}"
        )


def _write_immutable(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
