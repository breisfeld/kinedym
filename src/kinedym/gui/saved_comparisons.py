"""Framework-neutral verified comparisons and their immutable saved revisions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym.comparison_analysis import Alignment
from kinedym.gui.forward_comparison import (
    ForwardComparison,
    ForwardRunComparisonService,
)
from kinedym.gui.run_comparison import (
    ComparisonWarning,
    RunComparisonService,
    ScenarioComparison,
)
from kinedym.run_detail import IntegrityState, RunDetail, RunDetailService
from kinedym.study_models import (
    COMPARISON_TRANSFORMATIONS,
    AnalysisKind,
    ComparisonKind,
    ComparisonRevision,
    SavedComparison,
    StudyModelError,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import InputRole, SnapshottedFile


@dataclass(frozen=True, slots=True)
class SavedComparisonReference:
    comparison: SavedComparison
    revision: ComparisonRevision


@dataclass(frozen=True, slots=True)
class ComparisonInputs:
    source: SnapshottedFile
    saved_base_revision_id: str | None
    datasets: tuple[SnapshottedFile, ...]
    input_digest: str


@dataclass(frozen=True, slots=True)
class ComparisonPresentation:
    baseline_name: str
    variant_name: str
    comparison: ScenarioComparison | ForwardComparison
    saved: SavedComparisonReference | None = None
    baseline_inputs: ComparisonInputs | None = None
    variant_inputs: ComparisonInputs | None = None

    @property
    def kind(self) -> ComparisonKind:
        return comparison_kind(self.comparison)


def comparison_kind(
    comparison: ScenarioComparison | ForwardComparison,
) -> ComparisonKind:
    return (
        ComparisonKind.FORWARD
        if isinstance(comparison, ForwardComparison)
        else ComparisonKind.SCENARIO
    )


def load_comparison(
    root: str,
    baseline_id: str,
    variant_id: str,
    detail_service: RunDetailService,
    scenario_service: RunComparisonService,
    forward_service: ForwardRunComparisonService,
    alignment: Alignment = Alignment.NATIVE,
) -> ComparisonPresentation:
    first = detail_service.load(root, baseline_id)
    second = detail_service.load(root, variant_id)
    resolved = first.resolved_configuration
    comparison: ScenarioComparison | ForwardComparison
    if resolved is not None and resolved.task.kind in {
        AnalysisKind.ENSEMBLE,
        AnalysisKind.MONTE_CARLO,
    }:
        comparison = forward_service.compare(root, baseline_id, variant_id)
    else:
        comparison = scenario_service.compare(root, baseline_id, variant_id, alignment)
    with StudyRepository.open(root) as repository:
        return ComparisonPresentation(
            _display_name(first),
            _display_name(second),
            comparison,
            baseline_inputs=_comparison_inputs(first, repository),
            variant_inputs=_comparison_inputs(second, repository),
        )


def _comparison_inputs(
    detail: RunDetail, repository: StudyRepository
) -> ComparisonInputs | None:
    manifest, resolved = detail.input_manifest, detail.resolved_configuration
    if (
        manifest is None
        or resolved is None
        or detail.input_integrity is not IntegrityState.VERIFIED
    ):
        return None
    source = next(
        item for item in manifest.files if item.role is InputRole.MODEL_SOURCE
    )
    return ComparisonInputs(
        source,
        repository.model_run_snapshot_base(resolved.model_revision_id),
        tuple(item for item in manifest.files if item.role is InputRole.DATASET),
        manifest.input_digest,
    )


class SavedComparisonService:
    """Save and reopen comparisons only through the existing verified services."""

    def __init__(
        self,
        detail_service: RunDetailService | None = None,
        scenario_service: RunComparisonService | None = None,
        forward_service: ForwardRunComparisonService | None = None,
    ) -> None:
        self._detail_service = detail_service or RunDetailService()
        self._scenario_service = scenario_service or RunComparisonService()
        self._forward_service = forward_service or ForwardRunComparisonService()

    def save(
        self,
        root: str | Path,
        baseline_run_id: str,
        variant_run_id: str,
        *,
        name: str | None = None,
        notes: str | None = None,
        comparison_id: str | None = None,
        alignment: Alignment = Alignment.NATIVE,
    ) -> ComparisonPresentation:
        """Verify the pair now and append it as a new or subsequent revision.

        A new comparison needs ``name``; an existing one is addressed by
        ``comparison_id`` and keeps its name and notes.
        """
        if (comparison_id is None) == (name is None):
            raise StudyModelError(
                "save requires either a new comparison name or an existing comparison"
            )
        presentation = load_comparison(
            str(root),
            baseline_run_id,
            variant_run_id,
            self._detail_service,
            self._scenario_service,
            self._forward_service,
            alignment,
        )
        kind = presentation.kind
        transformation, version = COMPARISON_TRANSFORMATIONS[kind]
        created_at = _utc_now()
        with StudyRepository.open(root) as repository, repository.transaction():
            if comparison_id is None:
                saved = SavedComparison(
                    str(uuid4()),
                    repository.study.study_id,
                    kind,
                    "" if name is None else name.strip(),
                    notes.strip() if notes is not None and notes.strip() else None,
                    created_at,
                )
                repository.add_saved_comparison(saved)
                parent_id = None
            else:
                existing = repository.get_saved_comparison(comparison_id)
                if existing is None:
                    raise StudyRepositoryError("unknown saved comparison")
                if existing.kind is not kind:
                    raise StudyModelError(
                        f"cannot add a {kind.value} pair to a "
                        f"{existing.kind.value} comparison"
                    )
                saved = existing
                parent = repository.latest_comparison_revision(comparison_id)
                parent_id = None if parent is None else parent.revision_id
            evidence = []
            for run_id, artifact_id in (
                (
                    presentation.comparison.baseline_run_id,
                    presentation.comparison.baseline_artifact_id,
                ),
                (
                    presentation.comparison.variant_run_id,
                    presentation.comparison.variant_artifact_id,
                ),
            ):
                artifact = repository.get_artifact(artifact_id)
                if artifact is None or artifact.run_id != run_id:
                    raise StudyRepositoryError(
                        f"compared artifact {artifact_id} is not registered"
                    )
                evidence.append((run_id, artifact_id, artifact.sha256))
            revision = ComparisonRevision(
                str(uuid4()),
                saved.comparison_id,
                saved.study_id,
                kind,
                *evidence[0],
                *evidence[1],
                transformation,
                version,
                _warning_records(presentation.comparison.warnings),
                parent_id,
                created_at,
                _recorded_alignment(presentation.comparison),
            )
            repository.add_comparison_revision(revision)
        return replace(presentation, saved=SavedComparisonReference(saved, revision))

    def load(self, root: str | Path, revision_id: str) -> ComparisonPresentation:
        """Recompute a saved revision and fail closed if its evidence changed."""
        with StudyRepository.open(root) as repository, repository.transaction():
            revision = repository.get_comparison_revision(revision_id)
            saved = repository.get_saved_comparison(revision.comparison_id)
        if saved is None:
            raise StudyRepositoryError("comparison revision has no identity")
        presentation = load_comparison(
            str(root),
            revision.baseline_run_id,
            revision.variant_run_id,
            self._detail_service,
            self._scenario_service,
            self._forward_service,
            Alignment(revision.alignment or Alignment.NATIVE.value),
        )
        comparison = presentation.comparison
        if presentation.kind is not revision.kind:
            raise StudyModelError("saved comparison kind no longer matches its Runs")
        if (
            comparison.baseline_artifact_id != revision.baseline_artifact_id
            or comparison.variant_artifact_id != revision.variant_artifact_id
        ):
            raise StudyModelError(
                "saved comparison artifacts no longer match the verified results"
            )
        if _warning_records(comparison.warnings) != revision.warnings:
            # Inputs are immutable, so a difference means comparison rules changed.
            comparison = replace(
                comparison,
                warnings=(
                    ComparisonWarning(
                        "saved_warnings_changed",
                        "Compatibility warnings differ from those recorded when "
                        "this comparison was saved.",
                    ),
                    *comparison.warnings,
                ),
            )
        return replace(
            presentation,
            comparison=comparison,
            saved=SavedComparisonReference(saved, revision),
        )

    @staticmethod
    def choices(root: str | Path, kind: ComparisonKind) -> tuple[SavedComparison, ...]:
        with StudyRepository.open(root) as repository:
            return repository.saved_comparisons(kind=kind)


def _recorded_alignment(
    comparison: ScenarioComparison | ForwardComparison,
) -> str | None:
    """The alignment actually applied, after any refusal to interpolate."""
    if isinstance(comparison, ForwardComparison):
        return None
    return comparison.alignment.value


def _display_name(detail: RunDetail) -> str:
    return (
        detail.configuration_name
        if detail.user_metadata is None
        else detail.user_metadata.simulation_name
    )


def _warning_records(
    warnings: tuple[ComparisonWarning, ...],
) -> tuple[tuple[str, str], ...]:
    return tuple((warning.code, warning.message) for warning in warnings)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
