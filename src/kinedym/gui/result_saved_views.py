"""Create default portable report views from verified result models."""

from __future__ import annotations

from pathlib import Path

from kinedym.gui.estimation_diagnostics import (
    EstimationDiagnosticKind,
    estimation_diagnostic_spec,
)
from kinedym.gui.estimation_result import EstimationResult
from kinedym.gui.forward_result import ForwardResult, forward_metric_plot_specs
from kinedym.gui.posterior_predictive_result import (
    PosteriorPredictiveResult,
    posterior_predictive_plot_specs,
)
from kinedym.gui.result_view import ScenarioResult, scenario_plot_specs
from kinedym.gui.saved_views import (
    SavedViewKind,
    SavedViewOption,
    SavedViewService,
    SavedViewSource,
    SavedViewSpec,
)
from kinedym.gui.sensitivity_result import (
    SensitivityResult,
    interaction_pairs,
    sensitivity_plot_specs,
)


class ResultSavedViewService:
    def save_scenario(
        self, study_root: str | Path, result: ScenarioResult
    ) -> tuple[SavedViewSpec, ...]:
        source = (SavedViewSource(result.run_id, result.artifact_id),)
        views = [
            SavedViewService().create(
                study_root,
                title=f"{result.model}: {specification.title}",
                kind=SavedViewKind.PLOT,
                renderer="scenario_series",
                sources=source,
                transformation="identity",
                transformation_version="1",
                options=(
                    SavedViewOption(
                        "series",
                        ",".join(series.name for series in specification.series),
                    ),
                ),
            )
            for specification in scenario_plot_specs(result)
        ]
        views.append(
            SavedViewService().create(
                study_root,
                title=f"{result.model}: values",
                kind=SavedViewKind.TABLE,
                renderer="scenario_values",
                sources=source,
                transformation="identity",
                transformation_version="1",
                options=(
                    SavedViewOption(
                        "series", ",".join(series.name for series in result.series)
                    ),
                    SavedViewOption("row_limit", 100),
                ),
            )
        )
        return tuple(views)

    def save_forward(
        self, study_root: str | Path, result: ForwardResult
    ) -> tuple[SavedViewSpec, ...]:
        source = (SavedViewSource(result.run_id, result.artifact_id),)
        views = [
            SavedViewService().create(
                study_root,
                title=f"{specification.metric}: empirical distribution",
                kind=SavedViewKind.PLOT,
                renderer="forward_metric_ecdf",
                sources=source,
                transformation="empirical_cdf",
                transformation_version="1",
                options=(SavedViewOption("metric", specification.metric),),
            )
            for specification in forward_metric_plot_specs(result)
        ]
        views.append(
            SavedViewService().create(
                study_root,
                title=f"{result.task}: retained values",
                kind=SavedViewKind.TABLE,
                renderer="forward_values",
                sources=source,
                transformation="identity",
                transformation_version="1",
                options=(SavedViewOption("row_limit", 100),),
            )
        )
        return tuple(views)

    def save_estimation(
        self,
        study_root: str | Path,
        result: EstimationResult,
        *,
        variables: tuple[str, ...] | None = None,
    ) -> tuple[SavedViewSpec, ...]:
        source = (SavedViewSource(result.run_id, result.samples_artifact_id),)
        selection = estimation_diagnostic_spec(
            result, EstimationDiagnosticKind.TRACE, variables=variables
        ).variables
        variables_text = ",".join(selection)
        service = SavedViewService()
        views = [
            service.create(
                study_root,
                title=f"{result.task}: posterior summary",
                kind=SavedViewKind.TABLE,
                renderer="estimation_posterior_summary",
                sources=source,
                transformation="posterior_summary",
                transformation_version="1",
                options=(
                    SavedViewOption("variables", variables_text),
                    SavedViewOption("credible_probability", 0.94),
                ),
            ),
            service.create(
                study_root,
                title=f"{result.task}: posterior draws",
                kind=SavedViewKind.TABLE,
                renderer="estimation_posterior_values",
                sources=source,
                transformation="identity",
                transformation_version="1",
                options=(
                    SavedViewOption("variables", variables_text),
                    SavedViewOption("row_limit", 100),
                ),
            ),
        ]
        views.extend(
            service.create(
                study_root,
                title=f"{result.task}: {kind.value} diagnostic",
                kind=SavedViewKind.PLOT,
                renderer="estimation_diagnostic",
                sources=source,
                transformation="arviz_diagnostic",
                transformation_version="1",
                options=(
                    SavedViewOption("diagnostic", kind.value),
                    SavedViewOption("variables", variables_text),
                    SavedViewOption("credible_probability", 0.94),
                    SavedViewOption("combined_chains", False),
                ),
            )
            for kind in EstimationDiagnosticKind
        )
        return tuple(views)

    def save_sensitivity(
        self, study_root: str | Path, result: SensitivityResult
    ) -> tuple[SavedViewSpec, ...]:
        source = (SavedViewSource(result.run_id, result.artifact_id),)
        service = SavedViewService()
        if result.confirmation is not None:
            return (
                service.create(
                    study_root,
                    title=(
                        f"{result.task}: Morris screen, population and observed error"
                    ),
                    kind=SavedViewKind.TABLE,
                    renderer="morris_confirmation_table",
                    sources=source,
                    transformation="population_confirmation",
                    transformation_version="1",
                ),
                *(
                    service.create(
                        study_root,
                        title=(
                            f"{metric.name}: Morris population and conditional "
                            "screen error"
                        ),
                        kind=SavedViewKind.PLOT,
                        renderer="morris_confirmation_intervals",
                        sources=source,
                        transformation="population_confirmation",
                        transformation_version="1",
                        options=(SavedViewOption("metric", metric.name),),
                    )
                    for metric in result.metrics
                ),
            )
        views = [
            service.create(
                study_root,
                title=f"{result.task}: sensitivity indices",
                kind=SavedViewKind.TABLE,
                renderer="sensitivity_indices",
                sources=source,
                transformation="indices",
                transformation_version="1",
            )
        ]
        views.extend(
            service.create(
                study_root,
                title=f"{specification.metric}: sensitivity indices",
                kind=SavedViewKind.PLOT,
                renderer="sensitivity_bar",
                sources=source,
                transformation="indices",
                transformation_version="1",
                options=(SavedViewOption("metric", specification.metric),),
            )
            for specification in sensitivity_plot_specs(result)
        )
        if any(interaction_pairs(metric) is not None for metric in result.metrics):
            views.append(
                service.create(
                    study_root,
                    title=f"{result.task}: Sobol interactions",
                    kind=SavedViewKind.TABLE,
                    renderer="sensitivity_interactions",
                    sources=source,
                    transformation="interactions",
                    transformation_version="1",
                )
            )
            views.extend(
                service.create(
                    study_root,
                    title=f"{metric.name}: Sobol interactions",
                    kind=SavedViewKind.PLOT,
                    renderer="sensitivity_interaction_plot",
                    sources=source,
                    transformation="interactions",
                    transformation_version="1",
                    options=(SavedViewOption("metric", metric.name),),
                )
                for metric in result.metrics
                if interaction_pairs(metric) is not None
            )
        return tuple(views)

    def save_posterior_predictive(
        self, study_root: str | Path, result: PosteriorPredictiveResult
    ) -> tuple[SavedViewSpec, ...]:
        source = (SavedViewSource(result.run_id, result.artifact_id),)
        return tuple(
            SavedViewService().create(
                study_root,
                title=f"{specification.output}: posterior credible band",
                kind=SavedViewKind.PLOT,
                renderer="posterior_predictive_band",
                sources=source,
                transformation="credible_band",
                transformation_version="1",
                options=(SavedViewOption("output", specification.output),),
            )
            for specification in posterior_predictive_plot_specs(result)
        )
