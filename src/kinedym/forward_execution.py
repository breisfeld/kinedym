"""Transactional execution of checked ensemble and Monte Carlo analyses."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from kinedym.analysis import run_ensemble, run_monte_carlo, run_sensitivity_analysis
from kinedym.analysis_registry import _compile_program
from kinedym.backends.scipy import ScipySolverOptions
from kinedym.forward_analysis import (
    ForwardAnalysisConfigurationService,
    ForwardAnalysisPreview,
    confirmation_values,
    prepare_resolved_forward,
    replication_values,
)
from kinedym.forward_preflight import ForwardPreflight
from kinedym.ir import EnsembleTaskIR, MonteCarloTaskIR
from kinedym.metric_resolution import MetricGridOptions
from kinedym.morris_confirmation import (
    MorrisPopulationConfirmationRequest,
    run_morris_population_confirmation,
)
from kinedym.numerical_configuration import (
    numerical_options,
    numerical_values,
)
from kinedym.reproducibility import capture_reproducibility_environment
from kinedym.result_bundle import canonical_json_bytes
from kinedym.sobol_replication import (
    ReplicatedSobolRequest,
    run_replicated_sobol_analysis,
)
from kinedym.study_artifacts import ArtifactDeclaration, ArtifactPublicationService
from kinedym.study_execution import StudyRunContext, StudyRunLifecycleService
from kinedym.study_models import ConfigurationValue
from kinedym.study_objects import store_input_object
from kinedym.study_repository import StudyRepository
from kinedym.study_snapshot import InputRole
from kinedym.study_submission import register_run_source

FORWARD_RESULT_SCHEMA = "kinedym.study-forward-result/v1"


@dataclass(frozen=True, slots=True)
class ForwardExecution:
    run_id: str
    artifact_id: str


class ForwardAnalysisExecutionService:
    """Run one resolved forward task and atomically publish its result."""

    def __init__(
        self, configuration_service: ForwardAnalysisConfigurationService | None = None
    ) -> None:
        self._configuration_service = (
            configuration_service or ForwardAnalysisConfigurationService()
        )

    def execute(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        run_id: str | None = None,
        simulation_name: str | None = None,
        notes: str | None = None,
        expected_generation: int | None = None,
        source_text: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
        replication: ReplicatedSobolRequest | None = None,
        confirmation: MorrisPopulationConfirmationRequest | None = None,
        solver_options: ScipySolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
    ) -> ForwardExecution:
        if replication is not None:
            run_overrides += replication_values(replication)
        if confirmation is not None:
            run_overrides += confirmation_values(confirmation)
        if solver_options is not None or metric_options is not None:
            defaults = self._configuration_service.resolve_inputs(
                study_root,
                configuration_id,
                source_text=source_text,
                run_overrides=run_overrides,
            )
            saved_solver, saved_metric = numerical_options(
                defaults.configuration.engine.options
            )
            numerics = numerical_values(
                solver_options or saved_solver,
                metric_options or saved_metric,
                include_step_control_defaults=True,
            )
            if solver_options is not None:
                numerics += (ConfigurationValue("solver.backend", "scipy"),)
            run_overrides = (
                tuple(
                    item
                    for item in run_overrides
                    if item.name not in {value.name for value in numerics}
                )
                + numerics
            )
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
            return self.execute_context(repository, context, preview)

    def execute_context(
        self,
        repository: StudyRepository,
        context: StudyRunContext,
        preview: ForwardAnalysisPreview,
    ) -> ForwardExecution:
        """Run and publish an already-begun Run from its frozen inputs only."""
        root = repository.root
        lifecycle = StudyRunLifecycleService()
        execution_id = context.run.run_id
        publication = ArtifactPublicationService(repository)
        try:
            # Engines resolve DSL imports by logical path. Reconstruct that
            # layout from verified Run bytes, never the registered originals.
            with tempfile.TemporaryDirectory(prefix="kinedym-forward-") as directory:
                inputs = Path(directory)
                for captured in context.input_manifest.files:
                    destination = inputs / captured.logical_path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(context.read_input(root, captured))
                with context.source_context(root):
                    result, preflight = self._run(inputs, preview)
            payload: dict[str, object] = {
                "schema": FORWARD_RESULT_SCHEMA,
                "run_id": execution_id,
                "kind": preview.descriptor.kind.value,
                "task": preview.descriptor.name,
                "model": preview.descriptor.model,
                "failed_member_policy": (preview.descriptor.failed_member_policy.value),
                "retention_policy": preview.descriptor.retention_policy.value,
                "randomness": preview.configuration.randomness.to_json(),
                "result": result,
                "preflight": preflight.to_json(),
            }
            if preview.replication is not None and preview.replication.workers != 1:
                payload["execution"] = {
                    "schema": "kinedym.sobol-replicate-execution/v1",
                    "requested_workers": preview.replication.workers,
                    "effective_workers": min(
                        preview.replication.workers, preview.replication.replicates
                    ),
                    "dispatch": "spawn-supervised/v1",
                }
            if preview.confirmation is not None:
                payload["metric_names"] = list(preview.descriptor.metrics)
        except BaseException as error:
            # This lifecycle boundary must retain a terminal Run even when a
            # child propagates an unexpected exception or SystemExit. Re-raise
            # every failure after recording it; only cancellation is Interrupted.
            try:
                publication.stage_artifact(
                    execution_id,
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
            if isinstance(error, KeyboardInterrupt):
                lifecycle.interrupt(repository, execution_id)
            else:
                lifecycle.fail(repository, execution_id)
            raise
        lifecycle.stage(repository, execution_id)
        artifact_id = str(uuid4())
        artifact = publication.stage_artifact(
            execution_id,
            ArtifactDeclaration(
                artifact_id,
                "forward-result.json",
                "result",
                "application/json",
            ),
            canonical_json_bytes(payload) + b"\n",
        )
        publication.publish(execution_id, (artifact,))
        return ForwardExecution(execution_id, artifact_id)

    @staticmethod
    def _run(
        root: Path, preview: ForwardAnalysisPreview
    ) -> tuple[dict[str, object], ForwardPreflight]:
        model_source = next(
            source
            for source in preview.sources
            if source.role is InputRole.MODEL_SOURCE
        )
        path = root / model_source.logical_path
        program = _compile_program(path, path.read_bytes())
        model, task, plan = prepare_resolved_forward(program, preview, data_root=root)
        solver, metric = plan.solver_options, plan.metric_options
        if isinstance(task, MonteCarloTaskIR):
            result = run_monte_carlo(
                model,
                task,
                solver_options=solver,
                metric_options=metric,
            ).to_json()
        elif isinstance(task, EnsembleTaskIR):
            result = run_ensemble(
                model,
                task,
                parameter_input=plan.parameter_input,
                solver_options=solver,
                metric_options=metric,
            ).to_json()
        elif task.sobol_replicates is not None:
            result = run_replicated_sobol_analysis(
                model,
                task,
                replicates=task.sobol_replicates,
                workers=task.sobol_workers,
                solver_options=solver,
                metric_options=metric,
            ).to_json()
        elif task.morris_confirmation is not None:
            result = run_morris_population_confirmation(
                model,
                task,
                request=task.morris_confirmation,
                solver_options=solver,
                metric_options=metric,
            ).to_json()
        else:
            result = run_sensitivity_analysis(
                model,
                task,
                solver_options=solver,
                metric_options=metric,
            ).to_json()
        return result, plan
