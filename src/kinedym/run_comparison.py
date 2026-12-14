"""Verified, framework-neutral comparison of two scenario Runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kinedym.comparison_analysis import (
    Alignment,
    DiscontinuityProfile,
    TrajectoryMeasures,
    UnitConversion,
    run_discontinuity_profile,
    same_grid,
    trajectory_measures,
    unit_conversion,
)
from kinedym.run_detail import RunDetail, RunDetailService
from kinedym.scenario_result import ScenarioResult, ScenarioResultService, SeriesKind
from kinedym.study_models import StudyModelError
from kinedym.units import UnitError, default_unit_system


@dataclass(frozen=True, slots=True)
class ComparisonWarning:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ComparisonSeries:
    name: str
    kind: SeriesKind
    time_unit: str
    unit: str | None
    baseline_times: tuple[float, ...]
    baseline_values: tuple[float, ...]
    variant_times: tuple[float, ...]
    variant_values: tuple[float, ...]
    # Variant values and times are expressed in the baseline's units.
    conversion: UnitConversion | None = None
    measures: TrajectoryMeasures | None = None


@dataclass(frozen=True, slots=True)
class ScenarioComparison:
    baseline_run_id: str
    baseline_artifact_id: str
    variant_run_id: str
    variant_artifact_id: str
    warnings: tuple[ComparisonWarning, ...]
    series: tuple[ComparisonSeries, ...]
    alignment: Alignment = Alignment.NATIVE
    time_conversion: UnitConversion | None = None


class RunComparisonService:
    """Compare only verified scenario artifacts with compatible series units."""

    def __init__(
        self,
        detail_service: RunDetailService | None = None,
        result_service: ScenarioResultService | None = None,
    ) -> None:
        self._detail_service = detail_service or RunDetailService()
        self._result_service = result_service or ScenarioResultService()

    def compare(
        self,
        study_root: str | Path,
        baseline_run_id: str,
        variant_run_id: str,
        alignment: Alignment = Alignment.NATIVE,
        *,
        variant_study_root: str | Path | None = None,
    ) -> ScenarioComparison:
        variant_root = variant_study_root or study_root
        if baseline_run_id == variant_run_id and study_root == variant_root:
            raise StudyModelError("comparison requires two distinct Runs")
        baseline_detail = self._detail_service.load(study_root, baseline_run_id)
        variant_detail = self._detail_service.load(variant_root, variant_run_id)
        baseline = self._require_result(study_root, baseline_detail)
        variant = self._require_result(variant_root, variant_detail)
        warnings = self._warnings(baseline_detail, variant_detail, baseline, variant)
        try:
            time_conversion = unit_conversion(variant.time_unit, baseline.time_unit)
        except UnitError:
            time_conversion = None
            time_units_compatible = False
        else:
            time_units_compatible = True
            if time_conversion is not None:
                warnings.append(
                    ComparisonWarning(
                        "time_unit_converted",
                        f"Variant times converted: {time_conversion.describe()}.",
                    )
                )
        variant_times = (
            variant.times
            if time_conversion is None
            else time_conversion.apply(variant.times)
        )
        if time_units_compatible and not same_grid(baseline.times, variant_times):
            warnings.append(
                ComparisonWarning("time_grid", "Runs use different time grids.")
            )
            alignment, breaks = self._checked_alignment(
                variant_root,
                variant_detail,
                variant,
                baseline.time_unit,
                alignment,
                warnings,
            )
        else:
            breaks = ()
        variant_series = {
            (series.kind, series.name): series for series in variant.series
        }
        matched: list[ComparisonSeries] = []
        for series in baseline.series:
            other = variant_series.get((series.kind, series.name))
            if other is None:
                warnings.append(
                    ComparisonWarning(
                        "missing_series",
                        f"{series.kind.value} {series.name!r} is absent from variant.",
                    )
                )
                continue
            try:
                conversion = unit_conversion(other.unit, series.unit)
            except UnitError:
                warnings.append(
                    ComparisonWarning(
                        "unit_mismatch",
                        f"{series.name!r} units are incompatible: {series.unit!r} "
                        f"versus {other.unit!r}.",
                    )
                )
                continue
            if conversion is not None:
                warnings.append(
                    ComparisonWarning(
                        "unit_converted",
                        f"{series.name!r} variant values converted: "
                        f"{conversion.describe()}.",
                    )
                )
            if not time_units_compatible:
                continue
            values = (
                other.values if conversion is None else conversion.apply(other.values)
            )
            matched.append(
                ComparisonSeries(
                    series.name,
                    series.kind,
                    baseline.time_unit,
                    series.unit,
                    baseline.times,
                    series.values,
                    variant_times,
                    values,
                    conversion,
                    trajectory_measures(
                        baseline.times,
                        series.values,
                        variant_times,
                        values,
                        alignment,
                        breaks,
                    ),
                )
            )
        baseline_keys = {(series.kind, series.name) for series in baseline.series}
        for series in variant.series:
            if (series.kind, series.name) not in baseline_keys:
                warnings.append(
                    ComparisonWarning(
                        "extra_series",
                        f"{series.kind.value} {series.name!r} exists only in variant.",
                    )
                )
        skipped = max(
            (item.measures.skipped_points for item in matched if item.measures),
            default=0,
        )
        if skipped:
            shown = ", ".join(f"{time:g}" for time in breaks[:8])
            more = "" if len(breaks) <= 8 else f" and {len(breaks) - 8} more"
            warnings.append(
                ComparisonWarning(
                    "interpolation_limited",
                    f"{skipped} baseline points were not interpolated because the "
                    f"variant changes abruptly between its neighbouring points, at "
                    f"t = {shown}{more} [{baseline.time_unit}].",
                )
            )
        if time_units_compatible and not matched:
            raise StudyModelError(
                "Runs have no name-, kind-, and unit-compatible series"
            )
        return ScenarioComparison(
            baseline.run_id,
            baseline.artifact_id,
            variant.run_id,
            variant.artifact_id,
            tuple(warnings),
            tuple(matched),
            alignment,
            time_conversion,
        )

    @staticmethod
    def _checked_alignment(
        study_root: str | Path,
        variant_detail: RunDetail,
        variant: ScenarioResult,
        time_unit: str,
        alignment: Alignment,
        warnings: list[ComparisonWarning],
    ) -> tuple[Alignment, tuple[float, ...]]:
        """Return the usable alignment and the variant's jump times.

        Jump times come from the variant model's own clock and are returned
        in ``time_unit``, the baseline's unit.

        Only the variant is interpolated, so only its model matters. Jumps with
        known times are interpolated around; untimed ones refuse interpolation.
        """
        if alignment is Alignment.NATIVE:
            return alignment, ()
        resolved = variant_detail.resolved_configuration
        profile = (
            DiscontinuityProfile((), ("model could not be analysed",))
            if resolved is None
            else run_discontinuity_profile(
                study_root,
                variant_detail.run.run_id,
                resolved.task.model,
                variant.times[-1],
                variant.time_unit,
            )
        )
        if not profile.untimed:
            try:
                return alignment, profile.times_in(time_unit)
            except UnitError:
                profile = DiscontinuityProfile(
                    (), ("a clock that cannot be converted to the baseline's",)
                )
        warnings.append(
            ComparisonWarning(
                "interpolation_refused",
                f"{alignment.value} interpolation was not applied because the "
                f"variant's model has {', '.join(profile.untimed)}, whose timing "
                "depends on the solution; differences are computed only at "
                "shared time points.",
            )
        )
        return Alignment.NATIVE, ()

    def _require_result(
        self, study_root: str | Path, detail: RunDetail
    ) -> ScenarioResult:
        result = self._result_service.load(study_root, detail)
        if result is None:
            raise StudyModelError(
                f"Run {detail.run.run_id} has no verified scenario result"
            )
        return result

    @staticmethod
    def _warnings(
        baseline_detail: RunDetail,
        variant_detail: RunDetail,
        baseline: ScenarioResult,
        variant: ScenarioResult,
    ) -> list[ComparisonWarning]:
        warnings: list[ComparisonWarning] = []
        first = baseline_detail.resolved_configuration
        second = variant_detail.resolved_configuration
        if first is None or second is None:
            raise StudyModelError("verified Runs are missing resolved configurations")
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
        )
        for code, left, right, label in comparisons:
            if left != right:
                warnings.append(ComparisonWarning(code, f"Runs use different {label}."))
        if not default_unit_system().compatible(baseline.time_unit, variant.time_unit):
            warnings.append(
                ComparisonWarning(
                    "time_unit",
                    f"Time units are incompatible: {baseline.time_unit!r} versus "
                    f"{variant.time_unit!r}.",
                )
            )
        return warnings
