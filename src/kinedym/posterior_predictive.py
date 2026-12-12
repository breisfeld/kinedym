"""Resolution of explicitly pinned posterior-to-predictive workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

from kinedym.analysis_registry import _load_program
from kinedym.compiler.source_context import SOURCE_CLOSURE_PATH, frozen_source_context
from kinedym.estimation_result import (
    EstimationResult,
    EstimationResultService,
    PosteriorColumn,
)
from kinedym.numerical_configuration import (
    NUMERICAL_SETTINGS,
    numerical_options,
    resolved_numerical_values,
)
from kinedym.posterior_transfer import source_study_root
from kinedym.result_bundle import canonical_json_bytes
from kinedym.run_detail import RunDetail, RunDetailService
from kinedym.study_artifacts import ArtifactPublicationService
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ConfigurationValue,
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


@dataclass(frozen=True, slots=True)
class PosteriorParameterDraws:
    parameter: str
    values: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class PosteriorPredictivePreview:
    configuration: ResolvedExecutionConfiguration
    source_run_id: str
    source_artifact_id: str
    times: tuple[float, ...]
    time_unit: str
    outputs: tuple[str, ...]
    parameter_draws: tuple[PosteriorParameterDraws, ...]
    sources: tuple[SnapshotSource, ...]
    canonical_json: str


class PosteriorPredictiveConfigurationService:
    """Resolve a prediction only from one named, verified posterior artifact."""

    def __init__(
        self,
        run_detail_service: RunDetailService | None = None,
        result_service: EstimationResultService | None = None,
    ) -> None:
        self._run_detail_service = run_detail_service or RunDetailService()
        self._result_service = result_service or EstimationResultService()

    def resolve(
        self,
        study_root: str | Path,
        configuration_id: str,
        *,
        run_overrides: tuple[ConfigurationValue, ...] = (),
    ) -> PosteriorPredictivePreview:
        root = Path(study_root).resolve()
        with StudyRepository.open(root) as repository:
            configuration = repository.get_configuration(configuration_id)
            if configuration is None:
                raise StudyRepositoryError(
                    f"unknown analysis configuration: {configuration_id}"
                )
            if configuration.kind is not AnalysisKind.POSTERIOR_PREDICTIVE:
                raise StudyRepositoryError(
                    "configuration is not a posterior-predictive workflow"
                )
        return self._resolve_configuration(
            root, transient_configuration(configuration, run_overrides)
        )

    def resolve_frozen(
        self, study_root: str | Path, captured: ResolvedExecutionConfiguration
    ) -> PosteriorPredictivePreview:
        """Re-resolve a captured prediction from its recorded settings only."""
        root = Path(study_root).resolve()
        recorded = {item.name: item for item in captured.values}
        with StudyRepository.open(root) as repository:
            stored = repository.get_configuration(captured.configuration_id)
        if stored is None:
            raise StudyRepositoryError("the captured analysis no longer exists")
        preview = self._resolve_configuration(
            root,
            replace(
                stored,
                kind=AnalysisKind.POSTERIOR_PREDICTIVE,
                model_revision_id=captured.model_revision_id,
                values=tuple(
                    recorded[name]
                    for name in (
                        "source_run_id",
                        "source_artifact_id",
                        "source_study_id",
                        "times",
                        "outputs",
                    )
                    if name in recorded
                )
                + tuple(
                    item
                    for item in captured.engine.options
                    if item.name in NUMERICAL_SETTINGS
                ),
            ),
        )
        if not captured.engine.options:
            preview = replace(
                preview,
                configuration=replace(preview.configuration, engine=captured.engine),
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
        self, root: Path, configuration: AnalysisConfiguration
    ) -> PosteriorPredictivePreview:
        with StudyRepository.open(root) as repository:
            values = {item.name: item for item in configuration.values}
            allowed = {
                "source_run_id",
                "source_artifact_id",
                "source_study_id",
                "times",
                "outputs",
            }
            allowed |= NUMERICAL_SETTINGS
            unknown = sorted(set(values) - allowed)
            if unknown:
                raise StudyRepositoryError(
                    f"unsupported posterior-predictive settings: {', '.join(unknown)}"
                )
            source_run_id = _text(values.get("source_run_id"), "source_run_id")
            source_artifact_id = _text(
                values.get("source_artifact_id"), "source_artifact_id"
            )
            times = _times(_text(values.get("times"), "times"))
            outputs = _names(_text(values.get("outputs"), "outputs"), "outputs")
            model_revision = repository.get_model_revision(
                configuration.model_revision_id
            )
            if model_revision is None:
                raise StudyRepositoryError(
                    f"missing model revision: {configuration.model_revision_id}"
                )
        source_id = values.get("source_study_id")
        source_root = (
            root
            if source_id is None
            else source_study_root(root, _text(source_id, "source_study_id"))
        )
        detail = self._run_detail_service.load(source_root, source_run_id)
        source_configuration = detail.resolved_configuration
        if source_configuration is None:
            raise StudyRepositoryError("source estimation Run is not verified")
        if source_configuration.task.kind is not AnalysisKind.ESTIMATION:
            raise StudyRepositoryError("source Run is not an estimation")
        if source_configuration.model_revision_id != configuration.model_revision_id:
            raise StudyRepositoryError(
                "posterior source and predictive workflow use different model revisions"
            )
        estimation = self._result_service.load(source_root, detail)
        if estimation is None:
            raise StudyRepositoryError("source estimation result is not verified")
        if estimation.samples_artifact_id != source_artifact_id:
            raise StudyRepositoryError(
                "configured source artifact is not the estimation Run's "
                "samples artifact"
            )
        with StudyRepository.open(source_root) as source_repository:
            inspection = ArtifactPublicationService(source_repository).inspect_inputs(
                source_run_id
            )
            source_model = source_repository.get_model_revision(
                configuration.model_revision_id
            )
        if source_model is None or (source_model.sha256, source_model.byte_count) != (
            model_revision.sha256,
            model_revision.byte_count,
        ):
            raise StudyRepositoryError(
                "posterior source and predictive model bytes differ"
            )
        captured_closure = next(
            (
                item
                for item in inspection.manifest.files
                if item.logical_path == SOURCE_CLOSURE_PATH
            ),
            None,
        )
        closure_bytes = (
            None
            if captured_closure is None
            else (source_root / captured_closure.snapshot_path).read_bytes()
        )
        with frozen_source_context(
            (root / model_revision.source_path).read_bytes(), closure_bytes
        ):
            program = _load_program(root, configuration.model_revision_id)
        models = tuple(
            model for model in program.models if model.name == estimation.model
        )
        if len(models) != 1:
            raise StudyRepositoryError("source estimation model disappeared")
        parameter_names = {parameter.name for parameter in models[0].parameters}
        draws = _parameter_draws(estimation, parameter_names)
        sources: tuple[SnapshotSource, ...] = (
            SnapshotSource(
                "model.kdym",
                root / model_revision.source_path,
                InputRole.MODEL_SOURCE,
                model_revision.revision_id,
            ),
            SnapshotSource(
                "posterior-samples.npz",
                _artifact_path(source_root, detail, source_artifact_id),
                InputRole.ARTIFACT,
                source_artifact_id,
            ),
        )
        if captured_closure is not None:
            sources += (
                SnapshotSource(
                    SOURCE_CLOSURE_PATH,
                    source_root / captured_closure.snapshot_path,
                    InputRole.INCLUDE,
                ),
            )
        numerics = resolved_numerical_values(configuration.values)
        solver, _metric = numerical_options(numerics)
        resolved = ResolvedExecutionConfiguration(
            configuration_id=configuration.configuration_id,
            model_revision_id=configuration.model_revision_id,
            dataset_revision_ids=(),
            task=TaskSelection(
                AnalysisKind.POSTERIOR_PREDICTIVE,
                "posterior-predictive",
                estimation.model,
            ),
            engine=EngineSelection("scipy", solver.method, None, numerics),
            randomness=RandomnessSelection(None, None),
            outputs=("application/json",),
            values=(
                ConfigurationValue("source_run_id", source_run_id),
                ConfigurationValue("source_artifact_id", source_artifact_id),
                ConfigurationValue("times", ",".join(map(str, times))),
                ConfigurationValue("outputs", ",".join(outputs)),
                ConfigurationValue("observation_noise", False),
                ConfigurationValue(
                    "source_inference_qualified",
                    "unassessed"
                    if estimation.inference_qualified is None
                    else estimation.inference_qualified,
                ),
            )
            + (() if source_id is None else (source_id,)),
        )
        return PosteriorPredictivePreview(
            resolved,
            source_run_id,
            source_artifact_id,
            times,
            models[0].time_unit,
            outputs,
            draws,
            sources,
            canonical_json_bytes(resolved.to_json()).decode("utf-8"),
        )


def _parameter_draws(
    result: EstimationResult, parameter_names: set[str]
) -> tuple[PosteriorParameterDraws, ...]:
    return _population_draws(result.columns, parameter_names)


def _population_draws(
    columns: tuple[PosteriorColumn, ...], parameter_names: set[str]
) -> tuple[PosteriorParameterDraws, ...]:
    selected: list[PosteriorParameterDraws] = []
    for column in columns:
        parts = column.name.split("/")
        if (
            len(parts) == 3
            and parts[0] == "population"
            and parts[2] == "population"
            and parts[1] in parameter_names
        ):
            selected.append(PosteriorParameterDraws(parts[1], column.values))
    names = [item.parameter for item in selected]
    if not selected or len(names) != len(set(names)):
        raise StudyRepositoryError(
            "posterior samples do not provide unique model population parameters"
        )
    return tuple(selected)


def _artifact_path(root: Path, detail: RunDetail, artifact_id: str) -> Path:
    matches = tuple(
        item.artifact
        for item in detail.artifacts
        if item.artifact.artifact_id == artifact_id
    )
    if len(matches) != 1:
        raise StudyRepositoryError("source samples artifact is not indexed")
    return root / matches[0].path


def _text(value: ConfigurationValue | None, name: str) -> str:
    if value is None or not isinstance(value.value, str) or not value.value:
        raise StudyRepositoryError(
            f"posterior-predictive workflow requires text setting {name!r}"
        )
    return value.value


def _names(value: str, context: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(","))
    if not names or any(not item for item in names) or len(names) != len(set(names)):
        raise StudyRepositoryError(
            f"posterior-predictive {context} must be unique names"
        )
    return names


def _times(value: str) -> tuple[float, ...]:
    try:
        times = tuple(float(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise StudyRepositoryError(
            "posterior-predictive times must be comma-separated numbers"
        ) from error
    if (
        not times
        or any(not math.isfinite(item) for item in times)
        or any(second <= first for first, second in pairwise(times))
    ):
        raise StudyRepositoryError(
            "posterior-predictive times must be finite and strictly increasing"
        )
    return times
