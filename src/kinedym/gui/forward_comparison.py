"""Verified, distribution-aware comparison of two forward-analysis Runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kinedym.comparison_analysis import (
    DistributionMeasures,
    UnitConversion,
    distribution_measures,
    unit_conversion,
)
from kinedym.gui.forward_result import (
    ForwardColumnKind,
    ForwardResult,
    ForwardResultService,
)
from kinedym.gui.run_comparison import ComparisonWarning
from kinedym.run_detail import RunDetail, RunDetailService
from kinedym.study_models import StudyModelError
from kinedym.units import UnitError


@dataclass(frozen=True, slots=True)
class ForwardComparisonMetric:
    name: str
    unit: str | None
    baseline_values: tuple[float, ...]
    baseline_probabilities: tuple[float, ...]
    variant_values: tuple[float, ...]
    variant_probabilities: tuple[float, ...]
    # Variant values are expressed in the baseline's unit.
    conversion: UnitConversion | None = None
    # Absent when the Runs' uncertainty kinds differ (side by side only).
    measures: DistributionMeasures | None = None


@dataclass(frozen=True, slots=True)
class ForwardComparison:
    baseline_run_id: str
    baseline_artifact_id: str
    variant_run_id: str
    variant_artifact_id: str
    warnings: tuple[ComparisonWarning, ...]
    metrics: tuple[ForwardComparisonMetric, ...]
    same_uncertainty_kind: bool = True


class ForwardRunComparisonService:
    """Compare compatible retained metric distributions from verified Runs."""

    def __init__(
        self,
        detail_service: RunDetailService | None = None,
        result_service: ForwardResultService | None = None,
    ) -> None:
        self._detail_service = detail_service or RunDetailService()
        self._result_service = result_service or ForwardResultService()

    def compare(
        self, study_root: str | Path, baseline_run_id: str, variant_run_id: str
    ) -> ForwardComparison:
        if baseline_run_id == variant_run_id:
            raise StudyModelError("comparison requires two distinct Runs")
        baseline_detail = self._detail_service.load(study_root, baseline_run_id)
        variant_detail = self._detail_service.load(study_root, variant_run_id)
        baseline = self._require_result(study_root, baseline_detail)
        variant = self._require_result(study_root, variant_detail)
        warnings = self._warnings(baseline_detail, variant_detail, baseline, variant)
        same_kind = baseline.kind == variant.kind
        if not same_kind:
            warnings.append(
                ComparisonWarning(
                    "uncertainty_kind",
                    f"The Runs describe different kinds of uncertainty "
                    f"({baseline.kind} versus {variant.kind}); distributions are "
                    "shown side by side without difference measures.",
                )
            )
        variant_metrics = {
            column.name: column
            for column in variant.columns
            if column.kind is ForwardColumnKind.METRIC
        }
        matched: list[ForwardComparisonMetric] = []
        baseline_names: set[str] = set()
        for column in baseline.columns:
            if column.kind is not ForwardColumnKind.METRIC:
                continue
            baseline_names.add(column.name)
            other = variant_metrics.get(column.name)
            if other is None:
                warnings.append(
                    ComparisonWarning(
                        "missing_metric",
                        f"Metric {column.name!r} is absent from variant.",
                    )
                )
                continue
            try:
                conversion = unit_conversion(other.unit, column.unit)
            except UnitError:
                warnings.append(
                    ComparisonWarning(
                        "unit_mismatch",
                        f"Metric {column.name!r} units are incompatible: "
                        f"{column.unit!r} versus {other.unit!r}.",
                    )
                )
                continue
            if conversion is not None:
                warnings.append(
                    ComparisonWarning(
                        "unit_converted",
                        f"Metric {column.name!r} variant values converted: "
                        f"{conversion.describe()}.",
                    )
                )
            left = tuple(sorted(column.values))
            right = tuple(
                sorted(
                    other.values
                    if conversion is None
                    else conversion.apply(other.values)
                )
            )
            matched.append(
                ForwardComparisonMetric(
                    column.name,
                    column.unit,
                    left,
                    self._probabilities(len(left)),
                    right,
                    self._probabilities(len(right)),
                    conversion,
                    distribution_measures(left, right) if same_kind else None,
                )
            )
        for name in variant_metrics.keys() - baseline_names:
            warnings.append(
                ComparisonWarning(
                    "extra_metric", f"Metric {name!r} exists only in variant."
                )
            )
        if not matched:
            raise StudyModelError("Runs have no name- and unit-compatible metrics")
        return ForwardComparison(
            baseline.run_id,
            baseline.artifact_id,
            variant.run_id,
            variant.artifact_id,
            tuple(warnings),
            tuple(matched),
            same_kind,
        )

    def _require_result(
        self, study_root: str | Path, detail: RunDetail
    ) -> ForwardResult:
        result = self._result_service.load(study_root, detail)
        if result is None:
            raise StudyModelError(
                f"Run {detail.run.run_id} has no verified forward result"
            )
        return result

    @staticmethod
    def _probabilities(count: int) -> tuple[float, ...]:
        return tuple((index + 1) / count for index in range(count))

    @staticmethod
    def _warnings(
        baseline_detail: RunDetail,
        variant_detail: RunDetail,
        baseline: ForwardResult,
        variant: ForwardResult,
    ) -> list[ComparisonWarning]:
        first = baseline_detail.resolved_configuration
        second = variant_detail.resolved_configuration
        if first is None or second is None:
            raise StudyModelError("verified Runs are missing resolved configurations")
        warnings: list[ComparisonWarning] = []
        comparisons = (
            (
                "model_revision",
                first.model_revision_id,
                second.model_revision_id,
                "model revisions",
            ),
            (
                "datasets",
                first.dataset_revision_ids,
                second.dataset_revision_ids,
                "dataset revisions",
            ),
            ("engine", first.engine, second.engine, "engine settings"),
            ("task", first.task, second.task, "task selections"),
            (
                "randomness",
                first.randomness,
                second.randomness,
                "randomness settings",
            ),
            (
                "retention",
                baseline.retention_policy,
                variant.retention_policy,
                "retention policies",
            ),
        )
        for code, left, right, label in comparisons:
            if left != right:
                warnings.append(ComparisonWarning(code, f"Runs use different {label}."))
        return warnings
