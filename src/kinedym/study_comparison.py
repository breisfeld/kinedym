"""Compare scenario Runs that live in two different Study directories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kinedym.comparison_analysis import Alignment
from kinedym.gui.run_comparison import (
    RunComparisonService,
    ScenarioComparison,
)
from kinedym.study_models import AnalysisKind, StudyModelError
from kinedym.study_repository import StudyRepository, StudyRepositoryError


@dataclass(frozen=True, slots=True)
class ComparableRun:
    """A Run that can be selected for cross-Study comparison."""

    run_id: str
    simulation_name: str
    analysis_name: str
    analysis_kind: AnalysisKind


class StudyComparisonService:
    """Compare verified scenario Runs across two independent Studies.

    The service delegates the actual trajectory comparison to
    :class:`RunComparisonService`, but it loads the variant Run from a
    different Study directory than the baseline. The caller is responsible
    for picking Run IDs that are semantically comparable; mismatched model
    revisions, datasets, engines or tasks surface as comparison warnings
    rather than errors.
    """

    def __init__(self, comparison_service: RunComparisonService | None = None) -> None:
        self._comparison_service = comparison_service or RunComparisonService()

    def compare_runs(
        self,
        baseline_root: str | Path,
        variant_root: str | Path,
        baseline_run_id: str,
        variant_run_id: str,
        alignment: Alignment = Alignment.NATIVE,
    ) -> ScenarioComparison:
        """Compare one scenario Run from each Study.

        The variant Run is loaded from ``variant_root``; the baseline Run is
        loaded from ``baseline_root``. All other behaviour matches
        :meth:`RunComparisonService.compare`.
        """
        if baseline_root == variant_root and baseline_run_id == variant_run_id:
            raise StudyModelError("comparison requires two distinct Runs")
        return self._comparison_service.compare(
            baseline_root,
            baseline_run_id,
            variant_run_id,
            alignment=alignment,
            variant_study_root=variant_root,
        )

    def comparable_runs(
        self, root: str | Path, kind: AnalysisKind | None = None
    ) -> tuple[ComparableRun, ...]:
        """List scenario Runs that may be compared against another Study."""
        with StudyRepository.open(root) as repository:
            runs = repository.run_history(limit=200)
            configurations = {
                configuration.configuration_id: configuration
                for configuration in repository.list_configurations()
            }
            metadata_by_run = {
                run_id: repository.get_run_user_metadata(run_id)
                for run_id in {run.run_id for run in runs}
            }
        comparable: list[ComparableRun] = []
        for run in runs:
            configuration = configurations.get(run.configuration_id)
            if configuration is None:
                raise StudyRepositoryError(
                    f"Run {run.run_id} references a missing analysis configuration"
                )
            if kind is not None and configuration.kind is not kind:
                continue
            metadata = metadata_by_run.get(run.run_id)
            comparable.append(
                ComparableRun(
                    run.run_id,
                    (
                        metadata.simulation_name
                        if metadata is not None
                        else configuration.name
                    ),
                    configuration.name,
                    configuration.kind,
                )
            )
        return tuple(comparable)

    def list_compatible_pairs(
        self, baseline_root: str | Path, variant_root: str | Path
    ) -> tuple[tuple[ComparableRun, ComparableRun], ...]:
        """Return every baseline/variant Run pair with the same analysis kind."""
        baseline_runs = self.comparable_runs(baseline_root)
        variant_runs = self.comparable_runs(variant_root)
        pairs: list[tuple[ComparableRun, ComparableRun]] = []
        for baseline in baseline_runs:
            for variant in variant_runs:
                if baseline.analysis_kind is variant.analysis_kind:
                    pairs.append((baseline, variant))
        return tuple(pairs)


__all__ = [
    "ComparableRun",
    "StudyComparisonService",
]
