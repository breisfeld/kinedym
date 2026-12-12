"""Tracked scenario execution shared by headless callers, CLI and Workbench."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from kinedym.analysis import _task_metric_grid
from kinedym.analysis_metrics import (
    resolved_scenario_metrics,
    scenario_metric_times,
    scenario_parameters,
)
from kinedym.backends import (
    ScipySolverOptions,
    solve_model,
)
from kinedym.backends.dense_archive import (
    DENSE_TRAJECTORY_ROLE,
    decode_dense_trajectory,
    encode_dense_trajectory,
)
from kinedym.backends.dense_trajectory import DenseOutputOptions, DenseTrajectory
from kinedym.backends.native_ode import NativeOdeError, NativeValueSolverOptions
from kinedym.diagnostics import Diagnostic
from kinedym.ir import ModelIR, ScenarioTaskIR
from kinedym.metric_resolution import (
    MetricGridOptions,
    resolve_metric_values,
    solve_native_dense_grid,
)
from kinedym.model_editor import ModelEditorService
from kinedym.numerical_configuration import numerical_options
from kinedym.reproducibility import capture_reproducibility_environment
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.run_detail import IntegrityState, RunDetail, RunDetailService
from kinedym.scenario_configuration import (
    ScenarioConfigurationService,
    has_complete_scenario_settings,
    resolve_study_scenario_preflight,
    scenario_dense_options,
    scenario_engine,
    scenario_outputs,
    scenario_solver_options,
    scenario_task_name,
    validate_scenario_capture,
    validate_scenario_values,
)
from kinedym.scenario_runtime import (
    EXECUTION_ERRORS,
    ScenarioPreflight,
    ScenarioValidationError,
    checked_scenario_program,
    dense_scenario_task,
    scenario_result,
    scheduled_scenario_model,
    select_scenario_task,
)
from kinedym.source import SourceFile
from kinedym.stochastic_outputs import has_random_outputs
from kinedym.study_artifacts import (
    ArtifactDeclaration,
    ArtifactPublicationService,
    RunPublicationManifest,
)
from kinedym.study_execution import StudyRunContext, StudyRunLifecycleService
from kinedym.study_models import AnalysisKind, ConfigurationValue, RunRecord
from kinedym.study_objects import store_input_object
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import (
    InputRole,
    RandomnessSelection,
    ResolvedExecutionConfiguration,
    RunInputManifest,
    SnapshotSource,
)
from kinedym.study_submission import register_run_source


@dataclass(frozen=True, slots=True)
class ScenarioExecution:
    run: RunRecord
    input_manifest: RunInputManifest
    publication_manifest: RunPublicationManifest
    diagnostics: tuple[Diagnostic, ...]


@dataclass(frozen=True, slots=True)
class PreparedScenario:
    model: ModelIR
    options: ScipySolverOptions
    parameters: dict[str, float]
    preflight: ScenarioPreflight
    diagnostics: tuple[Diagnostic, ...]
    dense_output: DenseOutputOptions | None = None
    metric_task: ScenarioTaskIR | None = None
    metric_options: MetricGridOptions | None = None


def prepare_scenario_execution(
    configuration: ResolvedExecutionConfiguration,
    source: SourceFile,
) -> PreparedScenario:
    """Validate a complete captured scenario without consulting mutable settings."""
    if configuration.task.kind is not AnalysisKind.SCENARIO:
        raise StudyRepositoryError("frozen execution currently supports scenarios")
    if not has_complete_scenario_settings(configuration.values):
        raise StudyRepositoryError("Run lacks complete executed scenario settings")
    validate_scenario_values(configuration.values)
    values = {item.name: item.value for item in configuration.values}
    options = scenario_solver_options(values)
    task_name = scenario_task_name(configuration.values)
    model, program, initial = checked_scenario_program(source, task_name=task_name)
    task = None if task_name is None else select_scenario_task(program, task_name)
    metric_task = (
        dense_scenario_task(program, model)
        if task is None and values.get("dense_metrics")
        else task
        if task is not None and task.metrics
        else None
    )
    if values.get("dense_metrics") and metric_task is None:
        raise StudyRepositoryError("the selected scenario has no metrics")
    metric_options = (
        numerical_options(configuration.engine.options)[1]
        if values.get("dense_metrics")
        or any(item.name.startswith("metric.") for item in configuration.engine.options)
        else None
    )
    expected_engine = scenario_engine(configuration.values, metric_options)
    if (
        configuration.engine.solver != expected_engine.solver
        or configuration.engine.integrator != expected_engine.integrator
        or configuration.engine.sampler is not None
        or {item.name: item for item in configuration.engine.options}
        != {item.name: item for item in expected_engine.options}
        or configuration.outputs
        != scenario_outputs(
            configuration.values, named_metrics=bool(task and task.metrics)
        )
        or configuration.task.name != (task_name or "Direct simulation")
    ):
        raise StudyRepositoryError(
            "captured scenario engine or output contract is unsupported"
        )
    if configuration.task.model != model.name:
        raise StudyRepositoryError("captured task model differs from frozen source")
    parameters: dict[str, float] = {}
    if task is not None:
        model, parameters = scheduled_scenario_model(model, task)
    elif metric_task is not None:
        parameters = scenario_parameters(model, metric_task, parameters)
    validate_scenario_capture(model, options, values)
    randomness = configuration.randomness
    if has_random_outputs(model):
        if (
            randomness.algorithm != "numpy.PCG64"
            or randomness.seed is None
            or randomness.streams != ("model_outputs",)
        ):
            raise StudyRepositoryError("captured scenario RNG contract is unsupported")
    elif randomness != RandomnessSelection(None, None):
        raise StudyRepositoryError(
            "captured randomness differs from deterministic source"
        )
    preflight = resolve_study_scenario_preflight(
        model, options, values, parameters, task=task, metric_options=metric_options
    )
    if not preflight.ready:
        raise ScenarioValidationError((*initial, *preflight.diagnostics))
    return PreparedScenario(
        model,
        options,
        parameters,
        preflight,
        initial,
        scenario_dense_options(values),
        metric_task,
        metric_options,
    )


def load_run_dense_trajectory(root: str | Path, run_id: str) -> DenseTrajectory:
    """Reopen dense coefficients from a verified Study Run without solving."""
    return read_run_dense_trajectory(root, RunDetailService().load(root, run_id))


def read_run_dense_trajectory(root: str | Path, detail: RunDetail) -> DenseTrajectory:
    configuration = detail.resolved_configuration
    if detail.integrity is not IntegrityState.VERIFIED or configuration is None:
        raise StudyRepositoryError("dense queries require a verified completed Run")
    artifacts = [
        a.artifact for a in detail.artifacts if a.artifact.role == DENSE_TRAJECTORY_ROLE
    ]
    if len(artifacts) != 1 or artifacts[0].media_type != "application/json":
        raise StudyRepositoryError("Run has no published dense trajectory")
    artifact = artifacts[0]
    data = (Path(root) / artifact.path).read_bytes()
    if len(data) != artifact.byte_count or sha256_bytes(data) != artifact.sha256:
        raise StudyRepositoryError("dense trajectory artifact checksum mismatch")
    trajectory = decode_dense_trajectory(data)
    settings = {item.name: item.value for item in configuration.values}
    if (
        trajectory.backend != configuration.engine.solver
        or trajectory.method != configuration.engine.integrator
        or trajectory.max_steps != settings.get("dense_max_steps")
    ):
        raise StudyRepositoryError(
            "dense trajectory differs from captured Run settings"
        )
    return trajectory


class ScenarioExecutionService:
    """Capture resolved inputs before solving, including explicit unsaved text."""

    def execute(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        variant_id: str | None = None,
        source_text: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
        dataset_revision_ids: tuple[str, ...] = (),
        expected_generation: int | None = None,
        run_id: str | None = None,
        simulation_name: str | None = None,
        notes: str | None = None,
    ) -> ScenarioExecution:
        with StudyRepository.open(study_root) as repository:
            draft = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            )
            base = repository.get_model_revision(draft.configuration.model_revision_id)
            if base is None:
                raise StudyRepositoryError(
                    "scenario base model revision is unavailable"
                )
            text = (
                ModelEditorService()
                .load_revision(repository.root, base.revision_id)
                .text
                if source_text is None
                else source_text
            )
            task_name = scenario_task_name(draft.configuration.values)
            model, program, initial_diagnostics = checked_scenario_program(
                SourceFile(str(repository.root / base.source_path), text),
                task_name=task_name,
            )
            if task_name is not None:
                model, _ = scheduled_scenario_model(
                    model, select_scenario_task(program, task_name)
                )
            preview = ScenarioConfigurationService().resolve(
                repository.root,
                configuration_id,
                variant_id,
                run_overrides,
                expected_generation=draft.generation,
                source_text=text,
            )
            if not preview.preflight.ready:
                raise ScenarioValidationError(
                    (*initial_diagnostics, *preview.preflight.diagnostics)
                )
            data = text.encode("utf-8")
            blob = store_input_object(repository.root, data)
            environment = capture_reproducibility_environment(Path.cwd())
            lifecycle = StudyRunLifecycleService()
            execution_id = str(uuid4()) if run_id is None else run_id
            with repository.transaction():
                repository.require_configuration_generation(
                    configuration_id, draft.generation
                )
                revision = register_run_source(repository, base.revision_id, text, blob)
                resolved = replace(
                    preview.configuration,
                    model_revision_id=revision.revision_id,
                    dataset_revision_ids=dataset_revision_ids,
                    randomness=RandomnessSelection("numpy.PCG64", 0, ("model_outputs",))
                    if has_random_outputs(model)
                    else RandomnessSelection(None, None),
                )
                sources = [
                    SnapshotSource(
                        base.source_path,
                        blob,
                        InputRole.MODEL_SOURCE,
                        revision.revision_id,
                    )
                ]
                for dataset_id in dataset_revision_ids:
                    dataset = repository.get_dataset_revision(dataset_id)
                    if dataset is None:
                        raise StudyRepositoryError(
                            f"unknown dataset revision {dataset_id}"
                        )
                    sources.append(
                        SnapshotSource(
                            dataset.source_path,
                            repository.root / dataset.source_path,
                            InputRole.DATASET,
                            dataset.revision_id,
                        )
                    )
                context = lifecycle.begin(
                    repository,
                    resolved,
                    tuple(sources),
                    project_root=Path.cwd(),
                    run_id=execution_id,
                    simulation_name=simulation_name,
                    notes=notes,
                    environment=environment,
                )
            return execute_scenario_context(repository, context, resolved)


def execute_scenario_context(
    repository: StudyRepository,
    context: StudyRunContext,
    configuration: ResolvedExecutionConfiguration,
) -> ScenarioExecution:
    """Execute and publish through the same captured-input path for all callers."""
    lifecycle = StudyRunLifecycleService()
    execution_id = context.run.run_id
    publication = ArtifactPublicationService(repository)
    diagnostics: list[Diagnostic] = []
    dense_data = None
    metrics_data = None
    try:
        captured = next(
            item
            for item in context.input_manifest.files
            if item.role is InputRole.MODEL_SOURCE
        )
        frozen = context.read_input(repository.root, captured)
        with context.source_context(repository.root):
            prepared = prepare_scenario_execution(
                configuration, SourceFile(captured.logical_path, frozen.decode("utf-8"))
            )
        diagnostics.extend(prepared.diagnostics)
        frozen_model = prepared.model
        parameters = prepared.parameters
        task = prepared.metric_task
        times = prepared.preflight.require_ready().sample_times()
        solve_times = times
        if task is not None and prepared.dense_output is not None:
            required_times = _task_metric_grid(
                frozen_model,
                task.metrics,
                parameters,
                metric_times=scenario_metric_times(task),
                max_points=(prepared.metric_options or MetricGridOptions()).max_points,
            )
            solve_times = np.union1d(times, required_times)
        native_options = None
        if configuration.engine.solver == "native-lsoda":
            options = prepared.options
            native_options = NativeValueSolverOptions(
                rtol=options.rtol,
                atol=options.atol,
                max_step=None if math.isinf(options.max_step) else options.max_step,
            )
            solution = solve_native_dense_grid(
                frozen_model,
                solve_times.tolist(),
                parameters,
                native_options,
                prepared.dense_output or DenseOutputOptions(),
                output_mode="interpolate",
            )
            if prepared.dense_output is None:
                solution = replace(solution, trajectory=None)
        elif prepared.dense_output is not None:
            solution = solve_model(
                frozen_model,
                solve_times.tolist(),
                parameters,
                solver_options=prepared.options,
                dense_output=prepared.dense_output,
            )
        elif parameters:
            solution = solve_model(
                frozen_model,
                times.tolist(),
                parameters,
                solver_options=prepared.options,
            )
        else:
            solution = solve_model(
                frozen_model, times.tolist(), solver_options=prepared.options
            )
        if solution.trajectory is not None:
            dense_data = encode_dense_trajectory(solution.trajectory)
        if task is not None:
            values = resolve_metric_values(
                frozen_model,
                task.metrics,
                parameters,
                metric_times=scenario_metric_times(task),
                options=prepared.metric_options,
                captured_solution=solution if solution.trajectory is not None else None,
                solver_options=(native_options or prepared.options)
                if solution.trajectory is None
                else None,
                dense_output=(
                    DenseOutputOptions()
                    if native_options is not None and solution.trajectory is None
                    else None
                ),
                allow_unavailable=True,
            )
            metrics_data = (
                canonical_json_bytes(
                    {
                        "schema": "kinedym.study-scenario-metrics/v1",
                        "task_name": task.name,
                        "metrics": [
                            metric.to_json()
                            for metric in resolved_scenario_metrics(task, values)
                        ],
                    }
                )
                + b"\n"
            )
            rows = np.isin(solution.times, times)
            solution = replace(
                solution, times=solution.times[rows], values=solution.values[rows]
            )
        result = scenario_result(
            frozen_model,
            solution,
            preflight=prepared.preflight,
            requested_times=times,
            seed=configuration.randomness.seed or 0,
            parameters=parameters,
        )
    except (*EXECUTION_ERRORS, NativeOdeError) as error:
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
        except EXECUTION_ERRORS as diagnostic_error:
            error.add_note(f"Could not retain diagnostic: {diagnostic_error}")
        lifecycle.fail(repository, execution_id)
        raise
    lifecycle.stage(repository, execution_id)
    artifact = publication.stage_artifact(
        execution_id,
        ArtifactDeclaration(
            str(uuid4()), "scenario-result.json", "result", "application/json"
        ),
        canonical_json_bytes(result) + b"\n",
    )
    artifacts = [artifact]
    for data, filename, role in (
        (dense_data, "dense-trajectory.json", DENSE_TRAJECTORY_ROLE),
        (metrics_data, "scenario-metrics.json", "scenario-metrics"),
    ):
        if data is not None:
            artifacts.append(
                publication.stage_artifact(
                    execution_id,
                    ArtifactDeclaration(
                        str(uuid4()), filename, role, "application/json"
                    ),
                    data,
                )
            )
    published = publication.publish(execution_id, artifacts)
    completed = repository.get_run(execution_id)
    if completed is None:
        raise StudyRepositoryError("completed scenario Run is unavailable")
    return ScenarioExecution(
        completed, context.input_manifest, published, tuple(diagnostics)
    )
