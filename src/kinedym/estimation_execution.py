"""Transactional execution of checked estimation analyses."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

from kinedym.analysis_registry import _compile_program
from kinedym.backends.native_ode import NativeOdeError
from kinedym.estimation_analysis import (
    EstimationAnalysisConfigurationService,
    EstimationAnalysisPreview,
    prepare_resolved_estimation,
)
from kinedym.estimation_preflight import EstimationPreflight
from kinedym.estimation_qualification import InferenceQualification
from kinedym.hierarchical import HierarchicalEstimateResult
from kinedym.reproducibility import capture_reproducibility_environment
from kinedym.result_bundle import canonical_json_bytes
from kinedym.study_artifacts import ArtifactDeclaration, ArtifactPublicationService
from kinedym.study_execution import StudyRunContext, StudyRunLifecycleService
from kinedym.study_models import ConfigurationValue
from kinedym.study_objects import store_input_object
from kinedym.study_repository import StudyRepository
from kinedym.study_snapshot import InputRole
from kinedym.study_submission import register_run_source

ESTIMATION_STUDY_RESULT_SCHEMA = "kinedym.study-estimation-result/v1"


@dataclass(frozen=True, slots=True)
class EstimationExecution:
    run_id: str
    summary_artifact_id: str
    samples_artifact_id: str
    checkpoint_artifact_id: str
    inference_qualified: bool | None

    @property
    def execution_ok(self) -> Literal[True]:
        return True

    @property
    def inference_qualification(self) -> InferenceQualification:
        return InferenceQualification.from_flag(self.inference_qualified)


class EstimationAnalysisExecutionService:
    """Run one resolved estimation and atomically publish all evidence."""

    def __init__(
        self,
        configuration_service: EstimationAnalysisConfigurationService | None = None,
    ) -> None:
        self._configuration_service = (
            configuration_service or EstimationAnalysisConfigurationService()
        )

    def execute(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        run_id: str | None = None,
        checkpoint_every: int = 100,
        simulation_name: str | None = None,
        notes: str | None = None,
        expected_generation: int | None = None,
        source_text: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
    ) -> EstimationExecution:
        if isinstance(checkpoint_every, bool) or checkpoint_every < 2:
            raise ValueError("checkpoint interval must be at least two draws")
        root = Path(study_root).resolve()
        with StudyRepository.open(root) as repository:
            draft = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            )
        preview = (
            self._configuration_service.resolve(root, configuration_id)
            if source_text is None and not run_overrides
            else self._configuration_service.resolve_inputs(
                root,
                configuration_id,
                source_text=source_text,
                run_overrides=run_overrides,
            )
        )
        # Mici allocates substreams per retained round. Capture this control so
        # frozen reruns preserve the original existing RNG allocation policy.
        preview = preview.with_checkpoint_interval(checkpoint_every)
        blob = (
            None
            if source_text is None
            else store_input_object(root, source_text.encode("utf-8"))
        )
        environment = capture_reproducibility_environment(Path.cwd())
        lifecycle = StudyRunLifecycleService()
        with StudyRepository.open(root) as repository:
            with repository.transaction():
                repository.require_configuration_generation(
                    configuration_id, draft.generation
                )
                if source_text is not None and blob is not None:
                    revision = register_run_source(
                        repository,
                        draft.configuration.model_revision_id,
                        source_text,
                        blob,
                    )
                    resolved = replace(
                        preview.configuration, model_revision_id=revision.revision_id
                    )
                    preview = replace(
                        preview,
                        configuration=resolved,
                        canonical_json=canonical_json_bytes(resolved.to_json()).decode(
                            "utf-8"
                        ),
                        sources=tuple(
                            replace(
                                source,
                                source_path=blob,
                                revision_id=revision.revision_id,
                            )
                            if source.role is InputRole.MODEL_SOURCE
                            else source
                            for source in preview.sources
                        ),
                    )
                context = lifecycle.begin(
                    repository,
                    preview.configuration,
                    preview.sources,
                    project_root=Path.cwd(),
                    run_id=run_id,
                    simulation_name=simulation_name,
                    notes=notes,
                    environment=environment,
                )
            # Execute after the registration transaction commits.
            return self.execute_context(
                repository, context, preview, checkpoint_every=checkpoint_every
            )

    def execute_context(
        self,
        repository: StudyRepository,
        context: StudyRunContext,
        preview: EstimationAnalysisPreview,
        *,
        checkpoint_every: int | None = None,
    ) -> EstimationExecution:
        """Run and publish an already-begun Run from its frozen inputs only."""
        captured_interval = preview.checkpoint_interval
        if captured_interval is not None:
            if checkpoint_every is not None and checkpoint_every != captured_interval:
                raise ValueError("checkpoint interval differs from captured Run inputs")
            checkpoint_every = captured_interval
        elif checkpoint_every is None:
            # Historical inputs did not record an interval; retain their legacy
            # default instead of inventing evidence about a custom schedule.
            checkpoint_every = 100
        if isinstance(checkpoint_every, bool) or checkpoint_every < 2:
            raise ValueError("checkpoint interval must be at least two draws")
        root = repository.root
        lifecycle = StudyRunLifecycleService()
        execution_id = context.run.run_id
        publication = ArtifactPublicationService(repository)
        with tempfile.TemporaryDirectory(
            prefix="kinedym-study-estimation-"
        ) as directory:
            work = Path(directory)
            try:
                inputs = work / "inputs"
                for captured in context.input_manifest.files:
                    destination = inputs / captured.logical_path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(context.read_input(root, captured))
                with context.source_context(root):
                    result, checkpoint, preflight = self._run(
                        inputs, preview, work, checkpoint_every
                    )
                qualified = result.inference_qualified
                payload = {
                    "schema": ESTIMATION_STUDY_RESULT_SCHEMA,
                    "run_id": execution_id,
                    "task": preview.descriptor.name,
                    "model": preview.descriptor.model,
                    "execution_ok": result.execution_ok,
                    "inference_qualified": qualified,
                    "result": {**result.to_json(), "preflight": preflight.to_json()},
                }
                samples = result.write_samples(work / "posterior-samples.npz")
            except (
                ArithmeticError,
                ImportError,
                NativeOdeError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                self._retain_failure(
                    publication,
                    execution_id,
                    error,
                    work / "sampler-checkpoint.npz",
                )
                lifecycle.fail(repository, execution_id)
                raise
            lifecycle.stage(repository, execution_id)
            summary_id = str(uuid4())
            samples_id = str(uuid4())
            checkpoint_id = str(uuid4())
            artifacts = (
                publication.stage_artifact(
                    execution_id,
                    ArtifactDeclaration(
                        summary_id,
                        "estimation-result.json",
                        "result",
                        "application/json",
                    ),
                    canonical_json_bytes(payload) + b"\n",
                ),
                publication.stage_artifact_file(
                    execution_id,
                    ArtifactDeclaration(
                        samples_id,
                        "posterior-samples.npz",
                        "posterior-samples",
                        "application/x-npz",
                    ),
                    samples,
                ),
                publication.stage_artifact_file(
                    execution_id,
                    ArtifactDeclaration(
                        checkpoint_id,
                        "sampler-checkpoint.npz",
                        "checkpoint-nonportable",
                        "application/x-npz",
                    ),
                    checkpoint,
                ),
            )
            publication.publish(execution_id, artifacts)
        return EstimationExecution(
            execution_id,
            summary_id,
            samples_id,
            checkpoint_id,
            qualified,
        )

    @staticmethod
    def _run(
        root: Path,
        preview: EstimationAnalysisPreview,
        work: Path,
        checkpoint_every: int,
    ) -> tuple[HierarchicalEstimateResult, Path, EstimationPreflight]:
        model_source = next(
            source
            for source in preview.sources
            if source.role is InputRole.MODEL_SOURCE
        )
        path = root / model_source.logical_path
        program = _compile_program(path, path.read_bytes())
        prepared, preflight = prepare_resolved_estimation(program, preview, root)
        checkpoint = work / "sampler-checkpoint.npz"
        result = prepared.run_checkpointed(
            checkpoint,
            every=checkpoint_every,
            retain_log_likelihood=True,
        )
        return result, checkpoint, preflight

    @staticmethod
    def _retain_failure(
        publication: ArtifactPublicationService,
        run_id: str,
        error: Exception,
        checkpoint: Path,
    ) -> None:
        """Keep diagnostic and any existing sampler checkpoint before cleanup."""
        try:
            publication.stage_artifact(
                run_id,
                ArtifactDeclaration(
                    str(uuid4()), "error.json", "diagnostic", "application/json"
                ),
                canonical_json_bytes(
                    {"error": type(error).__name__, "message": str(error)}
                )
                + b"\n",
            )
        except (OSError, RuntimeError, ValueError) as diagnostic_error:
            error.add_note(f"Could not retain diagnostic: {diagnostic_error}")
        if checkpoint.exists():
            try:
                publication.stage_artifact_file(
                    run_id,
                    ArtifactDeclaration(
                        str(uuid4()),
                        "sampler-checkpoint.npz",
                        "checkpoint-nonportable",
                        "application/x-npz",
                    ),
                    checkpoint,
                )
            except (OSError, RuntimeError, ValueError) as checkpoint_error:
                error.add_note(f"Could not retain checkpoint: {checkpoint_error}")
