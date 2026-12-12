"""Transactional execution of pinned posterior-predictive workflows."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from kinedym.analysis import PredictiveTimeAxisError, evaluate_posterior_predictions
from kinedym.analysis_registry import _compile_program
from kinedym.backends.scipy import ScipySolverOptions
from kinedym.estimation_result import _read_samples
from kinedym.metric_resolution import MetricGridOptions
from kinedym.numerical_configuration import numerical_options, numerical_values
from kinedym.posterior_predictive import (
    PosteriorPredictiveConfigurationService,
    PosteriorPredictivePreview,
    _population_draws,
)
from kinedym.reproducibility import capture_reproducibility_environment
from kinedym.result_bundle import canonical_json_bytes
from kinedym.study_artifacts import ArtifactDeclaration, ArtifactPublicationService
from kinedym.study_execution import StudyRunContext, StudyRunLifecycleService
from kinedym.study_models import (
    ConfigurationValue,
    DependencyEdge,
    DependencyKind,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import InputRole

POSTERIOR_PREDICTIVE_RESULT_SCHEMA = "kinedym.study-posterior-predictive-result/v1"


@dataclass(frozen=True, slots=True)
class PosteriorPredictiveExecution:
    run_id: str
    artifact_id: str
    dependency_edge_id: str


class PosteriorPredictiveExecutionService:
    """Evaluate one prediction and publish its explicitly pinned lineage."""

    def __init__(
        self,
        configuration_service: PosteriorPredictiveConfigurationService | None = None,
    ) -> None:
        self._configuration_service = (
            configuration_service or PosteriorPredictiveConfigurationService()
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
        run_overrides: tuple[ConfigurationValue, ...] = (),
        solver_options: ScipySolverOptions | None = None,
        metric_options: MetricGridOptions | None = None,
    ) -> PosteriorPredictiveExecution:
        root = Path(study_root).resolve()
        with StudyRepository.open(root) as repository:
            draft = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            )
        if solver_options is not None or metric_options is not None:
            baseline = self._configuration_service.resolve(
                root, configuration_id, run_overrides=run_overrides
            )
            solver, metric = numerical_options(baseline.configuration.engine.options)
            numerics = numerical_values(
                solver_options or solver,
                metric_options or metric,
                include_step_control_defaults=True,
            )
            names = {item.name for item in numerics}
            run_overrides = (
                tuple(item for item in run_overrides if item.name not in names)
                + numerics
            )
        preview = (
            self._configuration_service.resolve(
                root, configuration_id, run_overrides=run_overrides
            )
            if run_overrides
            else self._configuration_service.resolve(root, configuration_id)
        )
        environment = capture_reproducibility_environment(Path.cwd())
        lifecycle = StudyRunLifecycleService()
        with StudyRepository.open(root) as repository:
            with repository.transaction():
                repository.require_configuration_generation(
                    configuration_id, draft.generation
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
                edge_id = self.register_lineage(repository, context, preview)
            # Execute after the registration transaction commits.
            return self.execute_context(repository, context, preview, edge_id)

    @staticmethod
    def register_lineage(
        repository: StudyRepository,
        context: StudyRunContext,
        preview: PosteriorPredictivePreview,
    ) -> str:
        """Record the posterior dependency in the Run's registration transaction."""
        repository.require_transaction()
        edge_id = str(uuid4())
        repository.add_dependency_edge(
            DependencyEdge(
                edge_id,
                repository.study.study_id,
                preview.source_artifact_id,
                context.run.run_id,
                DependencyKind.INITIALIZED_FROM_POSTERIOR,
            )
        )
        return edge_id

    def execute_context(
        self,
        repository: StudyRepository,
        context: StudyRunContext,
        preview: PosteriorPredictivePreview,
        edge_id: str,
    ) -> PosteriorPredictiveExecution:
        """Run and publish an already-begun Run from its frozen inputs only."""
        root = repository.root
        lifecycle = StudyRunLifecycleService()
        execution_id = context.run.run_id
        artifact_id = str(uuid4())
        publication = ArtifactPublicationService(repository)
        try:
            with tempfile.TemporaryDirectory(prefix="kinedym-predictive-") as directory:
                inputs = Path(directory)
                for captured in context.input_manifest.files:
                    destination = inputs / captured.logical_path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(context.read_input(root, captured))
                with context.source_context(root):
                    outputs = self._run(inputs, preview)
            for name, values in outputs.items():
                if not values.ndim or values.shape[-1] != len(preview.times):
                    raise ValueError(
                        f"posterior-predictive output {name!r} does not match "
                        "the captured time axis"
                    )
            payload = {
                "schema": POSTERIOR_PREDICTIVE_RESULT_SCHEMA,
                "run_id": execution_id,
                "model": preview.configuration.task.model,
                "source_run_id": preview.source_run_id,
                "source_artifact_id": preview.source_artifact_id,
                "times": list(preview.times),
                "observation_scale": "latent",
                "parameter_names": [item.parameter for item in preview.parameter_draws],
                "outputs": {name: values.tolist() for name, values in outputs.items()},
            }
        except (
            ArithmeticError,
            ImportError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            details: dict[str, object] = {
                "error": type(error).__name__,
                "message": str(error),
            }
            if isinstance(error, PredictiveTimeAxisError):
                details["draw_index"] = list(error.draw_index)
                details["missing_time"] = error.missing_time
                if error.terminal_root is not None:
                    details["terminal_root"] = {
                        "name": error.terminal_root.name,
                        "time": error.terminal_root.time,
                    }
            try:
                publication.stage_artifact(
                    execution_id,
                    ArtifactDeclaration(
                        str(uuid4()), "error.json", "diagnostic", "application/json"
                    ),
                    canonical_json_bytes(details) + b"\n",
                )
            except (OSError, RuntimeError, ValueError) as diagnostic_error:
                error.add_note(f"Could not retain diagnostic: {diagnostic_error}")
            lifecycle.fail(repository, execution_id)
            raise
        lifecycle.stage(repository, execution_id)
        artifact = publication.stage_artifact(
            execution_id,
            ArtifactDeclaration(
                artifact_id,
                "posterior-predictive-result.json",
                "result",
                "application/json",
            ),
            canonical_json_bytes(payload) + b"\n",
        )
        publication.publish(execution_id, (artifact,))
        return PosteriorPredictiveExecution(execution_id, artifact_id, edge_id)

    @staticmethod
    def _run(root: Path, preview: PosteriorPredictivePreview) -> dict[str, np.ndarray]:
        model_source = next(
            source
            for source in preview.sources
            if source.role is InputRole.MODEL_SOURCE
        )
        path = root / model_source.logical_path
        program = _compile_program(path, path.read_bytes())
        models = tuple(
            model
            for model in program.models
            if model.name == preview.configuration.task.model
        )
        if len(models) != 1:
            raise StudyRepositoryError(
                "resolved posterior-predictive model disappeared"
            )
        posterior_source = next(
            source for source in preview.sources if source.role is InputRole.ARTIFACT
        )
        columns = _read_samples(root / posterior_source.logical_path)
        draws = _population_draws(columns, {item.name for item in models[0].parameters})
        if tuple(item.parameter for item in draws) != tuple(
            item.parameter for item in preview.parameter_draws
        ):
            raise StudyRepositoryError(
                "frozen posterior parameters differ from preview"
            )
        parameter_draws = {
            item.parameter: np.asarray(item.values, dtype=np.float64) for item in draws
        }
        return evaluate_posterior_predictions(
            models[0],
            parameter_draws,
            preview.times,
            outputs=preview.outputs,
            solver_options=numerical_options(preview.configuration.engine.options)[0],
        )
