"""Qt-free result loading and bounded chart preparation for background requests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from kinedym.estimation_analysis import (
    CHECKPOINT_SETTING,
    EstimationAnalysisConfigurationService,
)
from kinedym.forward_analysis import ForwardAnalysisConfigurationService
from kinedym.gui.estimation_result import EstimationResult, EstimationResultService
from kinedym.gui.forward_result import (
    ForwardMetricPlotSpec,
    ForwardResult,
    ForwardResultService,
    forward_metric_plot_specs,
)
from kinedym.gui.plot_decimation import (
    MAX_CHART_POINTS,
    DecimatedAlignedSeries,
    DecimatedSeries,
    decimate_aligned_series,
    decimate_series,
)
from kinedym.gui.posterior_predictive_result import (
    PosteriorPredictivePlotSpec,
    PosteriorPredictiveResult,
    PosteriorPredictiveResultService,
    posterior_predictive_plot_specs,
)
from kinedym.gui.result_csv import result_artifact_id, write_analysis_csv
from kinedym.gui.result_view import (
    ScenarioPlotSpec,
    ScenarioResult,
    ScenarioResultService,
    scenario_plot_specs,
)
from kinedym.gui.sensitivity_result import SensitivityResult, SensitivityResultService
from kinedym.numerical_configuration import (
    resolved_forward_numerical_values,
    resolved_numerical_values,
)
from kinedym.posterior_predictive import PosteriorPredictiveConfigurationService
from kinedym.run_detail import IntegrityState, RunDetail, RunDetailService
from kinedym.scenario_configuration import ScenarioConfigurationService
from kinedym.study_models import (
    AnalysisKind,
    ConfigurationValue,
    RunState,
    StudyModelError,
)
from kinedym.study_repository import StudyRepository

type SimulationResult = (
    ScenarioResult
    | ForwardResult
    | EstimationResult
    | SensitivityResult
    | PosteriorPredictiveResult
)


@dataclass(frozen=True, slots=True)
class PreparedScenarioPlot:
    specification: ScenarioPlotSpec
    displayed: tuple[DecimatedSeries, ...]
    bounds: tuple[float, float]


@dataclass(frozen=True, slots=True)
class PreparedForwardPlot:
    specification: ForwardMetricPlotSpec
    displayed: DecimatedSeries


@dataclass(frozen=True, slots=True)
class PreparedPredictivePlot:
    specification: PosteriorPredictivePlotSpec
    displayed: DecimatedAlignedSeries
    bounds: tuple[float, float]


@dataclass(frozen=True, slots=True)
class ResultPresentation:
    root: str
    detail: RunDetail
    result: SimulationResult | None
    scenario_plots: tuple[PreparedScenarioPlot, ...] = ()
    forward_plots: tuple[PreparedForwardPlot, ...] = ()
    predictive_plots: tuple[PreparedPredictivePlot, ...] = ()


def prepare_scenario_plots(result: ScenarioResult) -> tuple[PreparedScenarioPlot, ...]:
    return tuple(
        PreparedScenarioPlot(
            spec,
            tuple(
                decimate_series(
                    spec.times,
                    series.values,
                    max_points=max(3, MAX_CHART_POINTS // len(spec.series)),
                )
                for series in spec.series
            ),
            (
                min(min(series.values) for series in spec.series),
                max(max(series.values) for series in spec.series),
            ),
        )
        for spec in scenario_plot_specs(result)
    )


def prepare_forward_plots(result: ForwardResult) -> tuple[PreparedForwardPlot, ...]:
    return tuple(
        PreparedForwardPlot(
            spec, decimate_series(spec.sorted_values, spec.cumulative_probabilities)
        )
        for spec in forward_metric_plot_specs(result)
    )


def prepare_predictive_plots(
    result: PosteriorPredictiveResult,
) -> tuple[PreparedPredictivePlot, ...]:
    return tuple(
        PreparedPredictivePlot(
            spec,
            decimate_aligned_series(spec.times, (spec.lower, spec.median, spec.upper)),
            (min(spec.lower), max(spec.upper)),
        )
        for spec in posterior_predictive_plot_specs(result)
    )


@dataclass(frozen=True, slots=True)
class ResultLoader:
    detail_service: RunDetailService
    scenario_service: ScenarioConfigurationService
    scenario_result_service: ScenarioResultService
    forward_result_service: ForwardResultService
    estimation_result_service: EstimationResultService
    sensitivity_result_service: SensitivityResultService
    predictive_result_service: PosteriorPredictiveResultService

    def export_csv(
        self, root: str, expected: SimulationResult, destination: Path
    ) -> tuple[Path, int]:
        if isinstance(expected, ScenarioResult):
            path = self.scenario_result_service.export_csv(
                root,
                expected.run_id,
                destination,
                expected_artifact_id=expected.artifact_id,
            )
            return path, expected.row_count
        detail = self.detail_service.load(root, expected.run_id)
        result = self.result(root, detail)
        if (
            result is None
            or isinstance(result, ScenarioResult)
            or type(result) is not type(expected)
            or result_artifact_id(result) != result_artifact_id(expected)
        ):
            raise StudyModelError("the result could not be verified for export")
        return write_analysis_csv(root, result, destination)

    def result(self, root: str, detail: RunDetail) -> SimulationResult | None:
        if detail.run.state is not RunState.COMPLETED:
            return None
        resolved = detail.resolved_configuration
        kind = None if resolved is None else resolved.task.kind
        if kind in {AnalysisKind.ENSEMBLE, AnalysisKind.MONTE_CARLO}:
            return self.forward_result_service.load(root, detail)
        if kind is AnalysisKind.ESTIMATION:
            return self.estimation_result_service.load(root, detail)
        if kind is AnalysisKind.SENSITIVITY:
            return self.sensitivity_result_service.load(root, detail)
        if kind is AnalysisKind.POSTERIOR_PREDICTIVE:
            return self.predictive_result_service.load(root, detail)
        return self.scenario_result_service.load(root, detail)

    def presentation(self, root: str, run_id: str) -> ResultPresentation:
        detail = self.detail_service.load(root, run_id)
        result = self.result(root, detail)
        return ResultPresentation(
            root,
            detail,
            result,
            prepare_scenario_plots(result)
            if isinstance(result, ScenarioResult)
            else (),
            prepare_forward_plots(result) if isinstance(result, ForwardResult) else (),
            prepare_predictive_plots(result)
            if isinstance(result, PosteriorPredictiveResult)
            else (),
        )

    def configuration_result(
        self,
        root: str,
        configuration_id: str,
        variant: str | None,
        should_stop: Callable[[], bool],
    ) -> tuple[RunDetail, SimulationResult] | None:
        try:
            with StudyRepository.open(root) as repository:
                configuration = repository.get_configuration(configuration_id)
                if configuration is None:
                    return None
                tracked = repository.active_scenario_run(configuration_id)
                if tracked is None and not repository.run_history(
                    configuration_id=configuration_id, state=RunState.COMPLETED, limit=1
                ):
                    return None
            if configuration.kind is AnalysisKind.SCENARIO:
                current = self.scenario_service.resolve(
                    root, configuration_id, variant
                ).configuration
            elif configuration.kind is AnalysisKind.ESTIMATION:
                current = (
                    EstimationAnalysisConfigurationService()
                    .resolve(root, configuration_id)
                    .configuration
                )
            elif configuration.kind is AnalysisKind.POSTERIOR_PREDICTIVE:
                current = (
                    PosteriorPredictiveConfigurationService()
                    .resolve(root, configuration_id)
                    .configuration
                )
            else:
                current = (
                    ForwardAnalysisConfigurationService()
                    .resolve(root, configuration_id)
                    .configuration
                )
            for run_id in self.configuration_result_candidates(
                root, configuration_id, tracked
            ):
                if should_stop():
                    return None
                detail = self.detail_service.load(root, run_id)
                resolved = detail.resolved_configuration
                if detail.integrity is not IntegrityState.VERIFIED or resolved is None:
                    continue
                saved_values = {
                    value.name: value
                    for value in resolved.values
                    if value.name != CHECKPOINT_SETTING
                }
                if current.task.kind is AnalysisKind.SCENARIO:
                    # Older Runs predate explicit adaptive-step settings. Their
                    # omitted values mean the same unbounded/adaptive defaults.
                    for default in (
                        ConfigurationValue("max_step", "infinity"),
                        ConfigurationValue("fixed_step", "adaptive"),
                    ):
                        saved_values.setdefault(default.name, default)
                recorded_engine = resolved.engine
                if (
                    recorded_engine.solver == "scipy"
                    and current.task.kind
                    in {
                        AnalysisKind.MONTE_CARLO,
                        AnalysisKind.ENSEMBLE,
                        AnalysisKind.SENSITIVITY,
                    }
                    and all(
                        value.name != "solver.backend"
                        for value in recorded_engine.options
                    )
                ):
                    recorded_engine = replace(
                        recorded_engine,
                        options=resolved_forward_numerical_values(
                            recorded_engine.options, default="scipy"
                        ),
                    )
                elif (
                    not recorded_engine.options
                    and current.task.kind is AnalysisKind.POSTERIOR_PREDICTIVE
                ):
                    recorded_engine = replace(
                        recorded_engine, options=resolved_numerical_values(())
                    )
                if (
                    recorded_engine != current.engine
                    or resolved.randomness != current.randomness
                    or resolved.model_revision_id != current.model_revision_id
                    or saved_values != {value.name: value for value in current.values}
                    or resolved.dataset_revision_ids != current.dataset_revision_ids
                    or resolved.task.kind is not current.task.kind
                ):
                    continue
                result = self.result(root, detail)
                if result is not None:
                    return detail, result
        except (OSError, ValueError, RuntimeError):
            return None
        return None

    @staticmethod
    def configuration_result_candidates(
        root: str, configuration_id: str, tracked: str | None
    ) -> Iterator[str]:
        if tracked is not None:
            yield tracked
        with StudyRepository.open(root) as repository:
            before = None
            while runs := repository.run_history(
                configuration_id=configuration_id,
                state=RunState.COMPLETED,
                before=before,
                limit=50,
            ):
                for run in runs:
                    if run.run_id != tracked:
                        yield run.run_id
                last = runs[-1]
                before = (last.created_at, last.run_id)
