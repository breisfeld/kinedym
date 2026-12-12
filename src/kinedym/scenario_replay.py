"""Frozen reruns of any analysis and editable scenario forks from verified inputs."""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym.analysis_editor import AnalysisEditorService, canonical_version_document
from kinedym.compiler.source_context import (
    REVISION_SOURCE_CLOSURE_FILENAME,
    SOURCE_CLOSURE_PATH,
    frozen_source_context,
)
from kinedym.estimation_analysis import (
    EstimationAnalysisConfigurationService,
    EstimationAnalysisPreview,
)
from kinedym.estimation_execution import (
    EstimationAnalysisExecutionService,
    EstimationExecution,
)
from kinedym.forward_analysis import (
    ForwardAnalysisConfigurationService,
    ForwardAnalysisPreview,
)
from kinedym.forward_execution import (
    ForwardAnalysisExecutionService,
    ForwardExecution,
)
from kinedym.posterior_predictive import (
    PosteriorPredictiveConfigurationService,
    PosteriorPredictivePreview,
)
from kinedym.posterior_predictive_execution import (
    PosteriorPredictiveExecution,
    PosteriorPredictiveExecutionService,
)
from kinedym.reproducibility import (
    ReproducibilityEnvironment,
    capture_reproducibility_environment,
    environment_digest,
)
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.scenario_execution import (
    ScenarioExecution,
    execute_scenario_context,
    prepare_scenario_execution,
)
from kinedym.source import SourceFile
from kinedym.study_artifacts import ArtifactPublicationService, RunInputInspection
from kinedym.study_execution import StudyRunLifecycleService
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    AnalysisVersion,
    AnalysisVersionMetadata,
    ModelRevision,
    ModelUserMetadata,
    RunDerivation,
    RunDerivationKind,
    RunRecord,
    RunState,
    ScenarioReplayApproval,
)
from kinedym.study_objects import store_input_object
from kinedym.study_repository import (
    DraftConflictError,
    StudyRepository,
    StudyRepositoryError,
)
from kinedym.study_snapshot import InputRole, InputSnapshotService, SnapshotSource


@dataclass(frozen=True, slots=True)
class ScenarioReplayPreview:
    study_id: str
    run: RunRecord
    inputs: RunInputInspection
    source_name: str
    source_text: str
    current_environment: ReproducibilityEnvironment
    environment_changes: tuple[str, ...]
    # The re-resolved task for non-scenario Runs; scenarios prepare on execution.
    frozen: FrozenPreview | None = None

    @property
    def fork_unavailable_reason(self) -> str | None:
        resolved = self.inputs.configuration
        if resolved.task.kind is not AnalysisKind.SCENARIO:
            return (
                "Editable forks are available for scenario Runs. "
                "Frozen rerun reproduces this analysis from its captured inputs."
            )
        if resolved.dataset_revision_ids:
            return (
                "Editable scenario forks do not yet support data bindings. "
                "Frozen rerun retains those captured inputs."
            )
        if resolved.randomness.seed not in {None, 0}:
            return (
                "Editable scenario forks currently support output seed 0. "
                "Use frozen rerun to preserve this seed."
            )
        return None

    def approval(
        self, *, allow_environment_changes: bool = False
    ) -> ScenarioReplayApproval:
        return ScenarioReplayApproval(
            self.study_id,
            self.inputs.configuration.configuration_id,
            self.run.run_id,
            self.run.request_sha256,
            self.inputs.manifest.input_digest,
            environment_digest(self.current_environment),
            allow_environment_changes,
        )


@dataclass(frozen=True, slots=True)
class ScenarioFork:
    configuration: AnalysisConfiguration
    model: ModelRevision
    origin_version: AnalysisVersion
    derivation: RunDerivation


class ScenarioReplayService:
    """Use captured bytes and settings; never resolve the mutable analysis."""

    def preview(self, root: str | Path, source_run_id: str) -> ScenarioReplayPreview:
        environment = capture_reproducibility_environment(Path.cwd())
        with StudyRepository.open(root) as repository:
            return self._preview(repository, source_run_id, environment)

    def rerun(
        self,
        root: str | Path,
        approval: ScenarioReplayApproval,
        *,
        run_id: str | None = None,
        simulation_name: str | None = None,
        notes: str | None = None,
    ) -> ScenarioExecution:
        """Frozen rerun of a scenario Run; see ``rerun_frozen`` for any kind."""
        execution = self._rerun(
            root,
            approval,
            run_id=run_id,
            simulation_name=simulation_name,
            notes=notes,
        )
        if not isinstance(execution, ScenarioExecution):
            raise StudyRepositoryError("use rerun_frozen for non-scenario Runs")
        return execution

    def rerun_frozen(
        self,
        root: str | Path,
        approval: ScenarioReplayApproval,
        *,
        run_id: str | None = None,
        simulation_name: str | None = None,
        notes: str | None = None,
    ) -> str:
        """Re-execute any supported Run from its captured inputs; return the Run ID."""
        execution = self._rerun(
            root,
            approval,
            run_id=run_id,
            simulation_name=simulation_name,
            notes=notes,
        )
        return (
            execution.run.run_id
            if isinstance(execution, ScenarioExecution)
            else execution.run_id
        )

    def _rerun(
        self,
        root: str | Path,
        approval: ScenarioReplayApproval,
        *,
        run_id: str | None,
        simulation_name: str | None,
        notes: str | None,
    ) -> FrozenExecution:
        environment = capture_reproducibility_environment(Path.cwd())
        with StudyRepository.open(root) as repository:
            preview = self._preview(repository, approval.source_run_id, environment)
            self._require_approval(preview, approval, executing=True)
            configuration = preview.inputs.configuration
            sources = tuple(
                SnapshotSource(
                    captured.logical_path,
                    preview.inputs.file_path(repository.root, captured),
                    captured.role,
                    captured.revision_id,
                )
                for captured in preview.inputs.manifest.files
            )
            execution_id = str(uuid4()) if run_id is None else run_id
            frozen = preview.frozen
            edge_id: str | None = None
            with repository.transaction():
                self._require_source_unchanged(repository, preview)
                context = StudyRunLifecycleService().begin(
                    repository,
                    configuration,
                    sources,
                    project_root=Path.cwd(),
                    run_id=execution_id,
                    simulation_name=(
                        f"{preview.source_name} (frozen rerun)"
                        if simulation_name is None
                        else simulation_name
                    ),
                    notes=notes,
                    environment=environment,
                )
                if context.input_manifest.input_digest != approval.input_digest:
                    raise StudyRepositoryError("cloned scientific input digest differs")
                repository.add_run_derivation(
                    RunDerivation(
                        str(uuid4()),
                        preview.run.run_id,
                        preview.run.request_sha256,
                        approval.input_digest,
                        RunDerivationKind.FROZEN_RERUN,
                        context.run.run_id,
                        None,
                        None,
                        _timestamp(),
                    )
                )
                if isinstance(frozen, PosteriorPredictivePreview):
                    edge_id = PosteriorPredictiveExecutionService.register_lineage(
                        repository, context, frozen
                    )
            # Execute after the registration transaction commits.
            if frozen is None:
                return execute_scenario_context(repository, context, configuration)
            if isinstance(frozen, ForwardAnalysisPreview):
                return ForwardAnalysisExecutionService().execute_context(
                    repository, context, frozen
                )
            if isinstance(frozen, EstimationAnalysisPreview):
                return EstimationAnalysisExecutionService().execute_context(
                    repository, context, frozen
                )
            if edge_id is None:
                raise StudyRepositoryError("posterior lineage was not registered")
            return PosteriorPredictiveExecutionService().execute_context(
                repository, context, frozen, edge_id
            )

    def fork(
        self,
        root: str | Path,
        approval: ScenarioReplayApproval,
        name: str,
    ) -> ScenarioFork:
        environment = capture_reproducibility_environment(Path.cwd())
        with StudyRepository.open(root) as repository:
            preview = self._preview(repository, approval.source_run_id, environment)
            self._require_approval(preview, approval, executing=False)
            resolved = preview.inputs.configuration
            if preview.fork_unavailable_reason is not None:
                raise StudyRepositoryError(preview.fork_unavailable_reason)
            data = preview.source_text.encode("utf-8")
            revision_id = str(uuid4())
            path = repository.root / "models" / revision_id / "source.kdym"
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
            closure = next(
                (
                    item
                    for item in preview.inputs.manifest.files
                    if item.logical_path == SOURCE_CLOSURE_PATH
                ),
                None,
            )
            if closure is not None:
                path.with_name(REVISION_SOURCE_CLOSURE_FILENAME).write_bytes(
                    preview.inputs.read_file(repository.root, closure)
                )
            model = ModelRevision(
                revision_id,
                repository.study.study_id,
                path.relative_to(repository.root).as_posix(),
                sha256_bytes(data),
                len(data),
                importlib.metadata.version("kinedym"),
                _timestamp(),
            )
            configuration = AnalysisConfiguration(
                str(uuid4()),
                repository.study.study_id,
                name.strip(),
                AnalysisKind.SCENARIO,
                model.revision_id,
                resolved.values,
            )
            document = canonical_version_document(
                configuration,
                replace(
                    resolved,
                    configuration_id=configuration.configuration_id,
                    model_revision_id=model.revision_id,
                ),
            )
            settings = canonical_json_bytes(document.to_json())
            store_input_object(repository.root, settings)
            version = AnalysisVersion(
                str(uuid4()),
                configuration.configuration_id,
                model.revision_id,
                _timestamp(),
                sha256_bytes(settings),
                len(settings),
            )
            derivation = RunDerivation(
                str(uuid4()),
                preview.run.run_id,
                preview.run.request_sha256,
                approval.input_digest,
                RunDerivationKind.SCENARIO_FORK,
                None,
                configuration.configuration_id,
                version.version_id,
                _timestamp(),
            )
            with repository.transaction():
                self._require_source_unchanged(repository, preview)
                repository.add_model(
                    model,
                    ModelUserMetadata(model.revision_id, f"{configuration.name} model"),
                )
                repository.add_configuration(configuration)
                repository.add_analysis_version(
                    version, AnalysisVersionMetadata(version.version_id, "Fork origin")
                )
                repository.add_run_derivation(derivation)
            return ScenarioFork(configuration, model, version, derivation)

    @staticmethod
    def _preview(
        repository: StudyRepository,
        source_run_id: str,
        environment: ReproducibilityEnvironment,
    ) -> ScenarioReplayPreview:
        run = repository.get_run(source_run_id)
        if run is None or run.state not in {
            RunState.COMPLETED,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.INTERRUPTED,
        }:
            raise StudyRepositoryError("frozen replay requires a finished source Run")
        inputs = ArtifactPublicationService(repository).inspect_inputs(source_run_id)
        if any(
            item.role
            not in {
                InputRole.MODEL_SOURCE,
                InputRole.DATASET,
                InputRole.ARTIFACT,
                InputRole.INCLUDE,
            }
            for item in inputs.manifest.files
        ):
            raise StudyRepositoryError("captured input roles are unsupported")
        if inputs.manifest.files != tuple(
            sorted(
                inputs.manifest.files,
                key=lambda item: (item.role.value, item.logical_path),
            )
        ):
            raise StudyRepositoryError(
                "captured input ordering cannot be replayed by this snapshot version"
            )
        InputSnapshotService(repository).verify_captured_inputs(
            inputs.configuration, inputs.manifest
        )
        captured = next(
            item
            for item in inputs.manifest.files
            if item.role is InputRole.MODEL_SOURCE
        )
        text = inputs.read_file(repository.root, captured).decode("utf-8")
        closure = next(
            (
                f
                for f in inputs.manifest.files
                if f.logical_path == SOURCE_CLOSURE_PATH and f.role is InputRole.INCLUDE
            ),
            None,
        )
        with frozen_source_context(
            text.encode("utf-8"),
            None if closure is None else inputs.read_file(repository.root, closure),
        ):
            frozen = _frozen_preview(
                repository.root, inputs, captured.logical_path, text
            )
        metadata = repository.get_run_user_metadata(run.run_id)
        old = inputs.environment.to_json()
        current = environment.to_json()
        return ScenarioReplayPreview(
            repository.study.study_id,
            run,
            inputs,
            run.run_id if metadata is None else metadata.simulation_name,
            text,
            environment,
            tuple(key for key in old if old[key] != current[key]),
            frozen,
        )

    @staticmethod
    def _require_approval(
        preview: ScenarioReplayPreview,
        approval: ScenarioReplayApproval,
        *,
        executing: bool,
    ) -> None:
        fresh = preview.approval(
            allow_environment_changes=approval.allow_environment_changes
        )
        if fresh != approval:
            raise DraftConflictError(
                "frozen inputs or current environment changed; preview again"
            )
        if (
            executing
            and preview.environment_changes
            and not approval.allow_environment_changes
        ):
            raise StudyRepositoryError(
                "the execution environment changed; explicit approval is required"
            )

    @staticmethod
    def _require_source_unchanged(
        repository: StudyRepository,
        preview: ScenarioReplayPreview,
    ) -> None:
        current = ArtifactPublicationService(repository).inspect_inputs(
            preview.run.run_id, verify_files=False
        )
        run = repository.get_run(preview.run.run_id)
        if current != preview.inputs or run != preview.run:
            raise DraftConflictError(
                "source Run changed during submission; preview again"
            )

    @staticmethod
    def verify_derivation(
        repository: StudyRepository, derivation: RunDerivation
    ) -> None:
        source = ArtifactPublicationService(repository).inspect_inputs(
            derivation.source_run_id
        )
        InputSnapshotService(repository).verify_captured_inputs(
            source.configuration, source.manifest
        )
        if source.manifest.input_digest != derivation.source_input_digest:
            raise StudyRepositoryError("derivation source input digest differs")
        if derivation.target_run_id is not None:
            target = ArtifactPublicationService(repository).inspect_inputs(
                derivation.target_run_id
            )
            if target.manifest.input_digest != source.manifest.input_digest:
                raise StudyRepositoryError("rerun scientific inputs differ from source")
        elif derivation.target_version_id is not None:
            document = AnalysisEditorService().load_version(
                repository.root, derivation.target_version_id
            )
            normalized = replace(
                document.resolved,
                configuration_id=source.configuration.configuration_id,
                model_revision_id=source.configuration.model_revision_id,
            )
            expected = canonical_version_document(
                replace(
                    document.configuration,
                    configuration_id=source.configuration.configuration_id,
                    model_revision_id=source.configuration.model_revision_id,
                ),
                source.configuration,
            ).resolved
            model = repository.get_model_revision(
                document.configuration.model_revision_id
            )
            captured = next(
                item
                for item in source.manifest.files
                if item.role is InputRole.MODEL_SOURCE
            )
            if (
                normalized != expected
                or document.configuration.kind is not AnalysisKind.SCENARIO
                or document.configuration.values != document.resolved.values
                or model is None
                or repository.model_identity_for_revision(model.revision_id).model_id
                == repository.model_identity_for_revision(
                    source.configuration.model_revision_id
                ).model_id
                or (model.sha256, model.byte_count)
                != (captured.sha256, captured.byte_count)
            ):
                raise StudyRepositoryError(
                    "fork origin differs from its captured inputs"
                )


FrozenPreview = (
    ForwardAnalysisPreview | EstimationAnalysisPreview | PosteriorPredictivePreview
)
FrozenExecution = (
    ScenarioExecution
    | ForwardExecution
    | EstimationExecution
    | PosteriorPredictiveExecution
)
FORWARD_KINDS = frozenset(
    {AnalysisKind.MONTE_CARLO, AnalysisKind.ENSEMBLE, AnalysisKind.SENSITIVITY}
)
REPLAYABLE_KINDS = frozenset(
    {
        AnalysisKind.SCENARIO,
        AnalysisKind.ESTIMATION,
        AnalysisKind.POSTERIOR_PREDICTIVE,
        *FORWARD_KINDS,
    }
)


def _frozen_preview(
    root: Path, inputs: RunInputInspection, source_path: str, text: str
) -> FrozenPreview | None:
    """Check a frozen Run is still interpreted identically; never read drafts."""
    captured = inputs.configuration
    kind = captured.task.kind
    if kind is AnalysisKind.SCENARIO:
        prepare_scenario_execution(captured, SourceFile(source_path, text))
        return None
    if kind in FORWARD_KINDS:
        return ForwardAnalysisConfigurationService().resolve_frozen(
            root, captured, text
        )
    if kind is AnalysisKind.ESTIMATION:
        datasets = tuple(
            (item, item.revision_id)
            for item in inputs.manifest.files
            if item.role is InputRole.DATASET and item.revision_id is not None
        )
        return EstimationAnalysisConfigurationService().resolve_frozen(
            root,
            captured,
            tuple((item.logical_path, revision) for item, revision in datasets),
            text,
            captured_dataset_paths={
                item.logical_path: inputs.file_path(root, item) for item, _ in datasets
            },
        )
    if kind is AnalysisKind.POSTERIOR_PREDICTIVE:
        return PosteriorPredictiveConfigurationService().resolve_frozen(root, captured)
    raise StudyRepositoryError(f"frozen rerun does not support {kind.value} Runs")


def _timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
