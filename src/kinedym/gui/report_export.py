"""Deterministic, portable report export from persisted specifications."""

from __future__ import annotations

import base64
import html
import io
import math
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

from kinedym._filesystem import sync_directory
from kinedym.gui.estimation_diagnostic_view import EstimationDiagnosticRenderer
from kinedym.gui.estimation_diagnostics import (
    EstimationDiagnosticKind,
    estimation_diagnostic_spec,
)
from kinedym.gui.estimation_result import (
    EstimationResult,
    EstimationResultService,
    PosteriorColumn,
)
from kinedym.gui.forward_result import (
    ForwardColumn,
    ForwardResult,
    ForwardResultService,
    forward_metric_plot_specs,
)
from kinedym.gui.morris_confirmation_view import (
    HEADERS as MORRIS_HEADERS,
)
from kinedym.gui.morris_confirmation_view import (
    confirmation_plot_specs,
    confirmation_rows,
    confirmation_summary,
    confirmation_svg,
)
from kinedym.gui.posterior_predictive_result import (
    PosteriorPredictiveResult,
    PosteriorPredictiveResultService,
    posterior_predictive_plot_specs,
)
from kinedym.gui.report_specs import ReportBlockKind, ReportSpec, ReportSpecService
from kinedym.gui.result_view import (
    ScenarioResult,
    ScenarioResultService,
    ScenarioSeries,
)
from kinedym.gui.saved_views import (
    SavedOptionValue,
    SavedViewKind,
    SavedViewService,
    SavedViewSpec,
)
from kinedym.gui.sensitivity_result import (
    SensitivityGroupIndex,
    SensitivityIndex,
    SensitivityMetric,
    SensitivityResult,
    SensitivityResultService,
    interaction_pairs,
    metric_indices,
    sensitivity_plot_specs,
)
from kinedym.presentation import format_number, quantity_label
from kinedym.run_detail import RunDetailService
from kinedym.study_models import StudyModelError
from kinedym.units import display_unit_text


@dataclass(frozen=True, slots=True)
class HtmlReportExport:
    report_id: str
    path: Path
    content: bytes


class ReportHtmlExporter:
    """Render a self-contained evidence report without transient GUI state."""

    def render(self, study_root: str | Path, report_id: str) -> bytes:
        reports = ReportSpecService()
        report = reports.load(study_root, report_id)
        report_sha256 = reports.sha256(study_root, report_id)
        views = SavedViewService()
        blocks: list[str] = []
        for block in report.blocks:
            if block.kind is ReportBlockKind.TEXT:
                blocks.append(
                    '<section class="text-block">'
                    f"<h2>{_escape(block.title)}</h2>"
                    f"<p>{_multiline(block.body)}</p>"
                    "</section>"
                )
                continue
            if block.view is None:
                raise AssertionError("validated view block has no reference")
            view = views.load(study_root, block.view.view_id)
            blocks.append(_render_view(study_root, block.title, block.body, view))
        document = _document(report, report_sha256, "".join(blocks))
        return document.encode("utf-8")

    def export(self, study_root: str | Path, report_id: str) -> HtmlReportExport:
        content = self.render(study_root, report_id)
        path = Path(study_root).resolve() / "reports" / report_id / "report.html"
        temporary = path.with_suffix(".html.tmp")
        try:
            with temporary.open("wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            sync_directory(path.parent)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        return HtmlReportExport(report_id, path, content)


def _document(report: ReportSpec, report_sha256: str, blocks: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="generator" content="Kinedym report schema '
        f'{_escape(report.schema)}">'
        '<meta name="kinedym-report-spec-sha256" '
        f'content="{_escape(report_sha256)}">'
        f"<title>{_escape(report.title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;line-height:1.45;"
        "margin:2rem auto;max-width:70rem;padding:0 1rem;color:#202124}"
        "h1,h2{line-height:1.2}.notes,.caption{color:#4b5563}"
        "section{break-inside:avoid;margin:2rem 0}"
        "table{border-collapse:collapse;width:100%}"
        "th,td{border:1px solid #d1d5db;padding:.4rem;text-align:left}"
        "code{overflow-wrap:anywhere}"
        "</style></head><body>"
        f'<main data-report-id="{_escape(report.report_id)}">'
        f"<h1>{_escape(report.title)}</h1>"
        f'<p class="notes">{_multiline(report.notes)}</p>'
        f"{blocks}</main></body></html>\n"
    )


def _render_view(
    study_root: str | Path, block_title: str, caption: str, view: SavedViewSpec
) -> str:
    source_rows = "".join(
        "<tr>"
        f"<td><code>{_escape(source.run_id)}</code></td>"
        f"<td><code>{_escape(source.artifact_id)}</code></td>"
        "</tr>"
        for source in view.sources
    )
    option_rows = "".join(
        f"<tr><td>{_escape(option.name)}</td><td>{_escape(str(option.value))}</td></tr>"
        for option in view.options
    )
    options = (
        ""
        if not option_rows
        else "<h3>Options</h3><table><thead><tr><th>Name</th><th>Value</th>"
        f"</tr></thead><tbody>{option_rows}</tbody></table>"
    )
    return (
        f'<section class="saved-view" data-view-id="{_escape(view.view_id)}">'
        f"<h2>{_escape(block_title)}</h2>"
        f'<p class="caption">{_multiline(caption)}</p>'
        f"<h3>{_escape(view.title)}</h3>"
        "<dl>"
        f"<dt>Kind</dt><dd>{_escape(view.kind.value)}</dd>"
        f"<dt>Renderer</dt><dd><code>{_escape(view.renderer)}</code></dd>"
        f"<dt>Transformation</dt><dd><code>{_escape(view.transformation)} "
        f"v{_escape(view.transformation_version)}</code></dd>"
        "</dl>"
        "<h3>Evidence</h3><table><thead><tr><th>Run ID</th>"
        f"<th>Artifact ID</th></tr></thead><tbody>{source_rows}</tbody></table>"
        f"{options}{_render_saved_content(study_root, view)}</section>"
    )


def _render_saved_content(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.renderer == "forward_metric_ecdf":
        if view.kind is not SavedViewKind.PLOT:
            raise StudyModelError("forward ECDF renderer requires a plot view")
        return _render_forward_ecdf(study_root, view)
    if view.renderer == "forward_values":
        if view.kind is not SavedViewKind.TABLE:
            raise StudyModelError("forward values renderer requires a table view")
        return _render_forward_table(study_root, view)
    if view.renderer == "scenario_series":
        if view.kind is not SavedViewKind.PLOT:
            raise StudyModelError("scenario series renderer requires a plot view")
        return _render_scenario_series(study_root, view)
    if view.renderer == "scenario_values":
        if view.kind is not SavedViewKind.TABLE:
            raise StudyModelError("scenario values renderer requires a table view")
        return _render_scenario_table(study_root, view)
    if view.renderer == "estimation_posterior_values":
        if view.kind is not SavedViewKind.TABLE:
            raise StudyModelError("posterior values renderer requires a table view")
        return _render_estimation_values(study_root, view)
    if view.renderer == "estimation_posterior_summary":
        if view.kind is not SavedViewKind.TABLE:
            raise StudyModelError("posterior summary renderer requires a table view")
        return _render_estimation_summary(study_root, view)
    if view.renderer == "estimation_diagnostic":
        if view.kind is not SavedViewKind.PLOT:
            raise StudyModelError("estimation diagnostic renderer requires a plot view")
        return _render_estimation_diagnostic(study_root, view)
    if view.renderer in {"morris_confirmation_table", "morris_confirmation_intervals"}:
        expected_kind = (
            SavedViewKind.TABLE
            if view.renderer.endswith("table")
            else SavedViewKind.PLOT
        )
        if view.kind is not expected_kind:
            raise StudyModelError(
                "Morris confirmation renderer has the wrong view kind"
            )
        return _render_morris_confirmation(study_root, view)
    if view.renderer == "sensitivity_indices":
        if view.kind is not SavedViewKind.TABLE:
            raise StudyModelError("sensitivity indices renderer requires a table view")
        return _render_sensitivity_table(study_root, view)
    if view.renderer == "sensitivity_bar":
        if view.kind is not SavedViewKind.PLOT:
            raise StudyModelError("sensitivity bar renderer requires a plot view")
        return _render_sensitivity_bar(study_root, view)
    if view.renderer == "sensitivity_interactions":
        if view.kind is not SavedViewKind.TABLE:
            raise StudyModelError("Sobol interactions require a table view")
        return _render_sensitivity_interactions(study_root, view)
    if view.renderer == "sensitivity_interaction_plot":
        if view.kind is not SavedViewKind.PLOT:
            raise StudyModelError("Sobol interaction plot requires a plot view")
        return _render_sensitivity_interaction_plot(study_root, view)
    if view.renderer == "posterior_predictive_band":
        if view.kind is not SavedViewKind.PLOT:
            raise StudyModelError(
                "posterior predictive band renderer requires a plot view"
            )
        return _render_posterior_predictive_band(study_root, view)
    raise StudyModelError(f"unsupported saved view renderer {view.renderer!r}")


def _forward_result(study_root: str | Path, view: SavedViewSpec) -> ForwardResult:
    if len(view.sources) != 1:
        raise StudyModelError(f"renderer {view.renderer!r} requires exactly one source")
    source = view.sources[0]
    detail = RunDetailService().load(study_root, source.run_id)
    result = ForwardResultService().load(study_root, detail)
    if result is None or result.artifact_id != source.artifact_id:
        raise StudyModelError(
            "saved forward view does not resolve to its exact artifact"
        )
    return result


def _scenario_result(study_root: str | Path, view: SavedViewSpec) -> ScenarioResult:
    if len(view.sources) != 1:
        raise StudyModelError(f"renderer {view.renderer!r} requires exactly one source")
    source = view.sources[0]
    detail = RunDetailService().load(study_root, source.run_id)
    result = ScenarioResultService().load(study_root, detail)
    if result is None or result.artifact_id != source.artifact_id:
        raise StudyModelError(
            "saved scenario view does not resolve to its exact artifact"
        )
    return result


def _estimation_result(study_root: str | Path, view: SavedViewSpec) -> EstimationResult:
    if len(view.sources) != 1:
        raise StudyModelError(f"renderer {view.renderer!r} requires exactly one source")
    source = view.sources[0]
    detail = RunDetailService().load(study_root, source.run_id)
    result = EstimationResultService().load(study_root, detail)
    if result is None or result.samples_artifact_id != source.artifact_id:
        raise StudyModelError(
            "saved estimation view does not resolve to its exact samples artifact"
        )
    return result


def _sensitivity_result(
    study_root: str | Path, view: SavedViewSpec, *, confirmation: bool = False
) -> SensitivityResult:
    if len(view.sources) != 1:
        raise StudyModelError(f"renderer {view.renderer!r} requires exactly one source")
    source = view.sources[0]
    detail = RunDetailService().load(study_root, source.run_id)
    result = SensitivityResultService().load(study_root, detail)
    if result is None or result.artifact_id != source.artifact_id:
        raise StudyModelError(
            "saved sensitivity view does not resolve to its exact artifact"
        )
    if (result.confirmation is not None) != confirmation:
        raise StudyModelError(
            "Morris confirmation requires its distinct population/error renderer"
        )
    return result


def _posterior_predictive_result(
    study_root: str | Path, view: SavedViewSpec
) -> PosteriorPredictiveResult:
    if len(view.sources) != 1:
        raise StudyModelError(f"renderer {view.renderer!r} requires exactly one source")
    source = view.sources[0]
    detail = RunDetailService().load(study_root, source.run_id)
    result = PosteriorPredictiveResultService().load(study_root, detail)
    if result is None or result.artifact_id != source.artifact_id:
        raise StudyModelError(
            "saved posterior-predictive view does not resolve to its exact artifact"
        )
    return result


def _render_forward_ecdf(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "empirical_cdf":
        raise StudyModelError("forward ECDF view requires empirical_cdf transformation")
    metric = _required_text_option(view, "metric")
    specifications = {
        specification.metric: specification
        for specification in forward_metric_plot_specs(
            _forward_result(study_root, view)
        )
    }
    try:
        specification = specifications[metric]
    except KeyError as error:
        raise StudyModelError(f"forward result has no metric {metric!r}") from error
    values = specification.sorted_values
    probabilities = specification.cumulative_probabilities
    minimum = min(values)
    maximum = max(values)
    span = maximum - minimum
    if math.isclose(span, 0.0):
        span = max(abs(minimum), 1.0)
        minimum -= span / 2.0
        maximum += span / 2.0
        span = maximum - minimum
    left = 70.0
    top = 20.0
    width = 680.0
    height = 340.0
    points: list[tuple[float, float]] = [(left, top + height)]
    previous_probability = 0.0
    for value, probability in zip(values, probabilities, strict=True):
        x = left + ((value - minimum) / span) * width
        points.append((x, top + height * (1.0 - previous_probability)))
        points.append((x, top + height * (1.0 - probability)))
        previous_probability = probability
    point_text = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
    unit = specification.unit or "unit not declared"
    return (
        '<figure class="rendered-view">'
        '<svg viewBox="0 0 800 410" role="img" '
        f'aria-label="Empirical CDF of {_escape(metric)}">'
        '<rect x="70" y="20" width="680" height="340" fill="white" '
        'stroke="#9ca3af"/>'
        f'<polyline points="{point_text}" fill="none" stroke="#2563eb" '
        'stroke-width="2"/>'
        '<text x="410" y="400" text-anchor="middle">'
        f"{_escape(quantity_label(metric, unit))}</text>"
        '<text x="18" y="190" text-anchor="middle" '
        'transform="rotate(-90 18 190)">Cumulative probability</text>'
        f'<text x="70" y="380" text-anchor="middle">{minimum:.6g}</text>'
        f'<text x="750" y="380" text-anchor="middle">{maximum:.6g}</text>'
        '<text x="58" y="360" text-anchor="end">0</text>'
        '<text x="58" y="26" text-anchor="end">1</text>'
        "</svg>"
        f"<figcaption>{len(values)} retained members; empirical CDF.</figcaption>"
        "</figure>"
    )


def _unit_heading(name: str, unit: str | None) -> str:
    label = quantity_label(name, unit or "unit not declared")
    return f"<th>{_escape(label)}</th>"


def _render_forward_table(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "identity":
        raise StudyModelError("forward table view requires identity transformation")
    result = _forward_result(study_root, view)
    row_limit = _integer_option(view, "row_limit", default=100)
    if row_limit <= 0:
        raise StudyModelError("forward table row_limit must be positive")
    columns = _selected_columns(view, result)
    headings = "".join(_unit_heading(column.name, column.unit) for column in columns)
    displayed_rows = min(result.row_count, row_limit)
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{format_number(column.values[row])}</td>" for column in columns)
        + "</tr>"
        for row in range(displayed_rows)
    )
    remainder = result.row_count - displayed_rows
    note = "" if remainder == 0 else f"; {remainder} additional rows omitted"
    return (
        '<div class="rendered-view"><table><thead><tr>'
        f"{headings}</tr></thead><tbody>{rows}</tbody></table>"
        f"<p>{displayed_rows} of {result.row_count} retained rows shown"
        f"{note}.</p></div>"
    )


def _render_scenario_series(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "identity":
        raise StudyModelError("scenario plot view requires identity transformation")
    result = _scenario_result(study_root, view)
    series = _selected_scenario_series(view, result)
    units = {
        None if item.unit is None else display_unit_text(item.unit) for item in series
    }
    if len(units) != 1:
        raise StudyModelError("scenario plot series must have compatible units")
    all_values = tuple(value for item in series for value in item.values)
    minimum_x, maximum_x = _expanded_range(result.times)
    minimum_y, maximum_y = _expanded_range(all_values)
    left = 70.0
    top = 20.0
    width = 680.0
    height = 340.0
    colors = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706")
    lines = "".join(
        f'<polyline aria-label="{_escape(item.name)}" points="'
        + " ".join(
            _scaled_point(
                time,
                value,
                minimum_x,
                maximum_x,
                minimum_y,
                maximum_y,
                left,
                top,
                width,
                height,
            )
            for time, value in zip(result.times, item.values, strict=True)
        )
        + f'" fill="none" stroke="{colors[index % len(colors)]}" '
        'stroke-width="2"/>'
        for index, item in enumerate(series)
    )
    legend = " · ".join(_escape(item.name) for item in series)
    unit = display_unit_text(series[0].unit or "unit not declared")
    return (
        '<figure class="rendered-view"><svg viewBox="0 0 800 410" role="img" '
        f'aria-label="Scenario trajectory for {legend}">'
        '<rect x="70" y="20" width="680" height="340" fill="white" '
        f'stroke="#9ca3af"/>{lines}'
        '<text x="410" y="400" text-anchor="middle">'
        f"{_escape(quantity_label('Time', result.time_unit))}</text>"
        '<text x="18" y="190" text-anchor="middle" '
        f'transform="rotate(-90 18 190)">Value [{_escape(unit)}]</text>'
        f"</svg><figcaption>{legend}; deterministic trajectory.</figcaption></figure>"
    )


def _render_scenario_table(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "identity":
        raise StudyModelError("scenario table view requires identity transformation")
    result = _scenario_result(study_root, view)
    series = _selected_scenario_series(view, result)
    row_limit = _integer_option(view, "row_limit", default=100)
    if row_limit <= 0:
        raise StudyModelError("scenario table row_limit must be positive")
    headings = (
        f"<th>{_escape(quantity_label('Time', result.time_unit))}</th>"
        + "".join(_unit_heading(item.name, item.unit) for item in series)
    )
    displayed_rows = min(result.row_count, row_limit)
    rows = "".join(
        "<tr>"
        f"<td>{format_number(result.times[row])}</td>"
        + "".join(f"<td>{format_number(item.values[row])}</td>" for item in series)
        + "</tr>"
        for row in range(displayed_rows)
    )
    remainder = result.row_count - displayed_rows
    note = "" if remainder == 0 else f"; {remainder} additional rows omitted"
    return (
        '<div class="rendered-view"><table><thead><tr>'
        f"{headings}</tr></thead><tbody>{rows}</tbody></table>"
        f"<p>{displayed_rows} of {result.row_count} rows shown{note}.</p></div>"
    )


def _render_estimation_values(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "identity":
        raise StudyModelError("posterior values view requires identity transformation")
    result = _estimation_result(study_root, view)
    columns = _selected_posterior_columns(view, result)
    row_limit = _integer_option(view, "row_limit", default=100)
    if row_limit <= 0:
        raise StudyModelError("posterior table row_limit must be positive")
    total_rows = result.chain_count * result.draw_count
    displayed_rows = min(total_rows, row_limit)
    headings = "<th>chain</th><th>draw</th>" + "".join(
        f"<th>{_escape(column.name)}</th>" for column in columns
    )
    rows: list[str] = []
    for row in range(displayed_rows):
        chain, draw = divmod(row, result.draw_count)
        values = "".join(
            f"<td>{format_number(column.values[chain][draw])}</td>"
            for column in columns
        )
        rows.append(f"<tr><td>{chain + 1}</td><td>{draw + 1}</td>{values}</tr>")
    remainder = total_rows - displayed_rows
    note = "" if remainder == 0 else f"; {remainder} additional rows omitted"
    return (
        '<div class="rendered-view">'
        f"{_estimation_outcome_html(result)}<table><thead><tr>"
        f"{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        f"<p>{displayed_rows} of {total_rows} posterior draws shown{note}.</p></div>"
    )


def _render_estimation_summary(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "posterior_summary":
        raise StudyModelError(
            "posterior summary view requires posterior_summary transformation"
        )
    result = _estimation_result(study_root, view)
    columns = _selected_posterior_columns(view, result)
    probability = _float_option(view, "credible_probability", default=0.94)
    if not 0.0 < probability < 1.0:
        raise StudyModelError("credible_probability must be between zero and one")
    lower_probability = (1.0 - probability) / 2.0
    upper_probability = 1.0 - lower_probability
    rows = "".join(
        _posterior_summary_row(column, lower_probability, upper_probability)
        for column in columns
    )
    return (
        '<div class="rendered-view">'
        f"{_estimation_outcome_html(result)}<table><thead><tr><th>Variable</th>"
        "<th>Mean</th><th>SD</th>"
        f"<th>{lower_probability:.3g} quantile</th>"
        f"<th>{upper_probability:.3g} quantile</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>"
        f"<p>Exploratory screen: {_escape(result.quality_status)}.</p></div>"
    )


def _estimation_outcome_html(result: EstimationResult) -> str:
    qualification = result.inference_qualification.value
    return (
        f'<p data-execution-ok="true" data-inference-qualification="{qualification}">'
        f"Execution: Completed · Inference qualification: {qualification.capitalize()}"
        "</p>"
    )


def _render_estimation_diagnostic(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "arviz_diagnostic":
        raise StudyModelError(
            "estimation diagnostic view requires arviz_diagnostic transformation"
        )
    result = _estimation_result(study_root, view)
    try:
        kind = EstimationDiagnosticKind(_required_text_option(view, "diagnostic"))
    except ValueError as error:
        raise StudyModelError("unsupported estimation diagnostic kind") from error
    columns = _selected_posterior_columns(view, result)
    probability = _float_option(view, "credible_probability", default=0.94)
    combined = _boolean_option(view, "combined_chains", default=False)
    specification = estimation_diagnostic_spec(
        result,
        kind,
        variables=tuple(column.name for column in columns),
        credible_probability=probability,
        combined_chains=combined,
    )
    figure = EstimationDiagnosticRenderer().render(result, specification)
    buffer = io.BytesIO()
    try:
        figure.savefig(
            buffer,
            format="png",
            dpi=120,
            metadata={"Software": "Kinedym estimation diagnostic renderer"},
        )
    finally:
        plt.close(figure)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    variables = ", ".join(_escape(name) for name in specification.variables)
    return (
        '<div class="rendered-view">'
        f"{_estimation_outcome_html(result)}"
        "<figure>"
        f'<img src="data:image/png;base64,{encoded}" '
        f'alt="{_escape(kind.value)} posterior diagnostic for {variables}">'
        f"<figcaption>{_escape(kind.value)} diagnostic; variables: {variables}; "
        f"Run {_escape(result.run_id)}; posterior samples Artifact "
        f"{_escape(result.samples_artifact_id)}.</figcaption></figure></div>"
    )


def _posterior_summary_row(
    column: PosteriorColumn, lower_probability: float, upper_probability: float
) -> str:
    values = tuple(value for chain in column.values for value in chain)
    mean = sum(values) / len(values)
    variance = (
        sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        if len(values) > 1
        else 0.0
    )
    return (
        f"<tr><td>{_escape(column.name)}</td><td>{format_number(mean)}</td>"
        f"<td>{format_number(math.sqrt(variance))}</td>"
        f"<td>{format_number(_quantile(values, lower_probability))}</td>"
        f"<td>{format_number(_quantile(values, upper_probability))}</td></tr>"
    )


def _selected_posterior_columns(
    view: SavedViewSpec, result: EstimationResult
) -> tuple[PosteriorColumn, ...]:
    requested = _option(view, "variables")
    if requested is None:
        return result.columns
    if not isinstance(requested, str) or not requested:
        raise StudyModelError("posterior variables option must be non-empty text")
    names = tuple(part.strip() for part in requested.split(","))
    if any(not name for name in names) or len(names) != len(set(names)):
        raise StudyModelError("posterior variables option is malformed")
    available = {column.name: column for column in result.columns}
    try:
        return tuple(available[name] for name in names)
    except KeyError as error:
        raise StudyModelError(
            f"posterior variable does not exist: {error.args[0]}"
        ) from error


def _selected_scenario_series(
    view: SavedViewSpec, result: ScenarioResult
) -> tuple[ScenarioSeries, ...]:
    requested = _required_text_option(view, "series")
    names = tuple(part.strip() for part in requested.split(","))
    if any(not name for name in names) or len(names) != len(set(names)):
        raise StudyModelError("scenario series option is malformed")
    available = {item.name: item for item in result.series}
    try:
        return tuple(available[name] for name in names)
    except KeyError as error:
        raise StudyModelError(
            f"scenario series does not exist: {error.args[0]}"
        ) from error


def _expanded_range(values: tuple[float, ...]) -> tuple[float, float]:
    minimum = min(values)
    maximum = max(values)
    if math.isclose(minimum, maximum):
        padding = max(abs(minimum), 1.0) / 2.0
        return minimum - padding, maximum + padding
    return minimum, maximum


def _scaled_point(
    x_value: float,
    y_value: float,
    minimum_x: float,
    maximum_x: float,
    minimum_y: float,
    maximum_y: float,
    left: float,
    top: float,
    width: float,
    height: float,
) -> str:
    x = left + ((x_value - minimum_x) / (maximum_x - minimum_x)) * width
    y = top + height * (1.0 - ((y_value - minimum_y) / (maximum_y - minimum_y)))
    return f"{x:.3f},{y:.3f}"


def _render_posterior_predictive_band(
    study_root: str | Path, view: SavedViewSpec
) -> str:
    if view.transformation != "credible_band":
        raise StudyModelError(
            "posterior-predictive plot requires credible_band transformation"
        )
    result = _posterior_predictive_result(study_root, view)
    output = _required_text_option(view, "output")
    specifications = {
        specification.output: specification
        for specification in posterior_predictive_plot_specs(result)
    }
    try:
        specification = specifications[output]
    except KeyError as error:
        raise StudyModelError(
            f"posterior-predictive result has no output {output!r}"
        ) from error
    minimum_x, maximum_x = _expanded_range(specification.times)
    minimum_y, maximum_y = _expanded_range((*specification.lower, *specification.upper))
    left = 70.0
    top = 20.0
    width = 680.0
    height = 340.0
    lower = tuple(
        _scaled_point(
            time,
            value,
            minimum_x,
            maximum_x,
            minimum_y,
            maximum_y,
            left,
            top,
            width,
            height,
        )
        for time, value in zip(specification.times, specification.lower, strict=True)
    )
    upper = tuple(
        _scaled_point(
            time,
            value,
            minimum_x,
            maximum_x,
            minimum_y,
            maximum_y,
            left,
            top,
            width,
            height,
        )
        for time, value in reversed(
            tuple(zip(specification.times, specification.upper, strict=True))
        )
    )
    median = " ".join(
        _scaled_point(
            time,
            value,
            minimum_x,
            maximum_x,
            minimum_y,
            maximum_y,
            left,
            top,
            width,
            height,
        )
        for time, value in zip(specification.times, specification.median, strict=True)
    )
    band = " ".join((*lower, *upper))
    return (
        '<figure class="rendered-view"><svg viewBox="0 0 800 410" role="img" '
        f'aria-label="{_escape(specification.uncertainty_kind)} for '
        f'{_escape(output)}">'
        '<rect x="70" y="20" width="680" height="340" fill="white" '
        'stroke="#9ca3af"/>'
        f'<polygon points="{band}" fill="#93c5fd" fill-opacity="0.55"/>'
        f'<polyline points="{median}" fill="none" stroke="#1d4ed8" '
        'stroke-width="2"/>'
        '<text x="410" y="400" text-anchor="middle">'
        f"{_escape(quantity_label('Time', specification.time_unit))}</text>"
        '<text x="18" y="190" text-anchor="middle" transform="rotate(-90 18 190)">'
        f"{_escape(quantity_label(output, specification.value_unit))}</text>"
        f"</svg><figcaption>{_escape(specification.uncertainty_kind)}; "
        f"source posterior Run {_escape(specification.source_run_id)}; Artifact "
        f"{_escape(specification.source_artifact_id)}.</figcaption></figure>"
    )


def _render_morris_confirmation(study_root: str | Path, view: SavedViewSpec) -> str:
    if (
        view.transformation != "population_confirmation"
        or view.transformation_version != "1"
    ):
        raise StudyModelError("unsupported Morris confirmation transformation")
    result = _sensitivity_result(study_root, view, confirmation=True)
    evidence = result.confirmation
    if evidence is None:
        raise StudyModelError("Morris confirmation evidence is missing")
    summary = (
        "<p>"
        + "</p><p>".join(_escape(line) for line in confirmation_summary(evidence))
        + "</p>"
    )
    if view.kind is SavedViewKind.PLOT:
        metric = _required_text_option(view, "metric")
        specs = tuple(
            spec for spec in confirmation_plot_specs(evidence) if spec.metric == metric
        )
        if not specs:
            raise StudyModelError("Morris confirmation metric does not exist")
        return "".join(confirmation_svg(spec) for spec in specs) + summary
    selected = tuple(
        metric.name for metric in _selected_sensitivity_metrics(view, result)
    )
    headers = tuple(
        "Group" if i == 1 and evidence.grouping is not None else name
        for i, name in enumerate(MORRIS_HEADERS)
    )
    rows = tuple(
        row
        for metric in selected
        for row in confirmation_rows(evidence)
        if row.metric == metric
    )
    tables = []
    for title, columns in (
        ("Observed screening mean absolute effects", (0, 1, 2)),
        ("Finite-grid population estimates and intervals", (0, 1, 3, 4, 5, 6)),
        ("Conditional error of this observed screen", (0, 1, 7, 8, 9)),
    ):
        body = "".join(
            "<tr>"
            + "".join(
                '<td style="padding:4px">'
                f"{_escape(f'{cell:.8g}' if isinstance(cell, float) else cell)}"
                "</td>"
                for cell in (row.cells[column] for column in columns)
            )
            + "</tr>"
            for row in rows
        )
        tables.append(
            f"<h4>{_escape(title)}</h4>"
            '<table cellpadding="4" cellspacing="0"><thead><tr>'
            + "".join(
                f'<th style="padding:4px">{_escape(headers[column])}</th>'
                for column in columns
            )
            + "</tr></thead><tbody>"
            + body
            + "</tbody></table>"
        )
    return (
        '<div class="rendered-view">'
        + "".join(tables)
        + f"<p>{evidence.confidence_level:.1%} pointwise intervals. "
        "The screen has no population interval; "
        "error refers to this observed screen.</p>" + summary + "</div>"
    )


def _render_sensitivity_table(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "indices":
        raise StudyModelError("sensitivity table view requires indices transformation")
    result = _sensitivity_result(study_root, view)
    metrics = _selected_sensitivity_metrics(view, result)
    rows = "".join(
        "<tr>"
        f"<td>{_escape(metric.name)}</td>"
        f"<td>{_escape(index.label)}</td>"
        f"<td>{_optional_number(index.primary)}</td>"
        f"<td>{_optional_number(index.primary_confidence)}</td>"
        f"<td>{_optional_number(index.secondary)}</td>"
        f"<td>{_optional_number(index.secondary_confidence)}</td>"
        "</tr>"
        for metric in metrics
        for index in metric_indices(metric)
    )
    return (
        '<div class="rendered-view"><table><thead><tr><th>Metric</th>'
        f"<th>{'Group' if result.grouping is not None else 'Parameter'}</th>"
        "<th>Primary index</th><th>Primary confidence</th>"
        "<th>Secondary index</th><th>Secondary confidence</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>"
        f"<p>Method: {_escape(result.method.value)}; samples: {result.sample_count}; "
        + (
            f"{_escape(result.uncertainty_summary)}; "
            if result.replication is not None
            else f"bootstrap resamples: {result.bootstrap_resamples}; "
        )
        + f"confidence level: {result.confidence_level:.6g}, pointwise. "
        "Confidence columns are interval half-widths; intervals do not provide "
        "simultaneous coverage across parameters or metrics.</p>"
        f"{_sensitivity_design_summary(result)}</div>"
    )


def _render_sensitivity_bar(study_root: str | Path, view: SavedViewSpec) -> str:
    if view.transformation != "indices":
        raise StudyModelError("sensitivity bar view requires indices transformation")
    result = _sensitivity_result(study_root, view)
    metric_name = _required_text_option(view, "metric")
    specifications = {
        specification.metric: specification
        for specification in sensitivity_plot_specs(result)
    }
    try:
        specification = specifications[metric_name]
    except KeyError as error:
        raise StudyModelError(
            f"sensitivity result has no metric {metric_name!r}"
        ) from error
    maximum = max(
        (
            abs(value)
            for index in specification.indices
            for value in (index.primary, index.secondary)
            if value is not None
        ),
        default=0.0,
    )
    scale = 1.0 if math.isclose(maximum, 0.0) else maximum
    row_height = 48
    chart_height = 45 + row_height * len(specification.indices)
    bars = "".join(
        _sensitivity_bar_row(index, row, scale, row_height)
        for row, index in enumerate(specification.indices)
    )
    return (
        '<figure class="rendered-view">'
        f'<svg viewBox="0 0 800 {chart_height}" role="img" '
        f'aria-label="Sensitivity indices for {_escape(metric_name)}">'
        f"{bars}</svg>"
        f"<figcaption>{_escape(specification.primary_label)} (blue) and "
        f"{_escape(specification.secondary_label)} (green); method "
        f"{_escape(result.method.value)}; "
        f"{_escape(result.uncertainty_summary)}; "
        f"{result.confidence_level:.1%} pointwise confidence. "
        "Interval half-widths are available in the indices table."
        f"{_sensitivity_design_summary(result)}</figcaption></figure>"
    )


def _render_sensitivity_interactions(
    study_root: str | Path, view: SavedViewSpec
) -> str:
    if view.transformation != "interactions":
        raise StudyModelError(
            "Sobol interaction table requires interactions transformation"
        )
    result = _sensitivity_result(study_root, view)
    metrics = _selected_sensitivity_metrics(view, result)
    if not any(interaction_pairs(metric) is not None for metric in metrics):
        return "<p>Second-order interactions were not estimated.</p>"
    rows = "".join(
        f"<tr><td>{_escape(metric.name)}</td><td>{_escape(pair.label_a)}</td>"
        f"<td>{_escape(pair.label_b)}</td><td>{_optional_number(pair.estimate)}</td>"
        f"<td>{_optional_number(pair.confidence_half_width)}</td></tr>"
        for metric in metrics
        for pair in (interaction_pairs(metric) or ())
    )
    return (
        '<div class="rendered-view"><table><thead><tr><th>Metric</th>'
        f"<th>{'Group' if result.grouping is not None else 'Parameter'} A</th>"
        f"<th>{'Group' if result.grouping is not None else 'Parameter'} B</th>"
        "<th>Second-order index</th>"
        f"<th>Confidence half-width</th></tr></thead><tbody>{rows}</tbody></table>"
        f"<p>{result.confidence_level} pointwise confidence; "
        "intervals do not provide simultaneous coverage. "
        "Negative estimates are retained. Unavailable values are not zeros.</p>"
        + (
            f"<p>No {'group' if result.grouping is not None else 'parameter'} "
            "pairs in this design.</p>"
            if not rows
            else ""
        )
        + _sensitivity_design_summary(result)
        + "</div>"
    )


def _render_sensitivity_interaction_plot(
    study_root: str | Path, view: SavedViewSpec
) -> str:
    if view.transformation != "interactions":
        raise StudyModelError(
            "Sobol interaction plot requires interactions transformation"
        )
    result = _sensitivity_result(study_root, view)
    metric_name = _required_text_option(view, "metric")
    metric = next(
        (metric for metric in result.metrics if metric.name == metric_name), None
    )
    if metric is None:
        raise StudyModelError("Sobol interaction metric does not exist")
    pairs = interaction_pairs(metric)
    if pairs is None:
        return "<p>Second-order interactions were not estimated.</p>"
    if not pairs:
        unit = "group" if result.grouping is not None else "parameter"
        return f"<p>Second-order requested; no {unit} pairs.</p>"
    limits = [0.0]
    for pair in pairs:
        if pair.estimate is not None:
            limits.append(pair.estimate)
            if pair.confidence_half_width is not None:
                limits.extend(
                    (
                        pair.estimate - pair.confidence_half_width,
                        pair.estimate + pair.confidence_half_width,
                    )
                )
    lower, upper = min(limits), max(limits)
    if lower == upper:
        lower, upper = -1.0, 1.0
    span = upper - lower
    origin = 180 + (0 - lower) / span * 540
    content: list[str] = []
    for index, pair in enumerate(pairs):
        y = 30 + 45 * index
        content.append(
            f'<text x="5" y="{y + 4}">{_escape(pair.label_a)} / '
            f"{_escape(pair.label_b)}</text>"
        )
        if pair.estimate is None:
            content.append(f'<text x="200" y="{y + 4}">Unavailable</text>')
            continue
        x = 180 + (pair.estimate - lower) / span * 540
        content.append(f'<circle cx="{x:.3f}" cy="{y}" r="4" fill="#2563eb"/>')
        if pair.confidence_half_width is not None:
            left = x - pair.confidence_half_width / span * 540
            right = x + pair.confidence_half_width / span * 540
            content.append(
                f'<line x1="{left:.3f}" x2="{right:.3f}" '
                f'y1="{y}" y2="{y}" stroke="#2563eb"/>'
            )
    height = 45 * len(pairs) + 30
    kind = "group" if result.grouping is not None else "pairwise"
    return (
        f'<figure class="rendered-view"><svg viewBox="0 0 800 {height}" role="img" '
        f'aria-label="Sobol {kind} interactions for {_escape(metric_name)}">'
        f'<line x1="{origin:.3f}" x2="{origin:.3f}" '
        f'y1="5" y2="{height - 10}" stroke="#777"/>'
        + "".join(content)
        + f"</svg><figcaption>Second-order Sobol indices; "
        f"{result.confidence_level} pointwise confidence intervals. "
        "The vertical line is zero; unavailable pairs are not plotted as zero."
        + (
            _sensitivity_design_summary(result)
            if result.grouping is not None or result.replication is not None
            else ""
        )
        + "</figcaption></figure>"
    )


def _sensitivity_design_summary(result: SensitivityResult) -> str:
    if result.replication is not None:
        summary = result.replication.summary
    elif result.morris_design is not None:
        summary = result.morris_design.plan.summary
    elif result.sobol_design is not None:
        summary = result.sobol_design.plan.summary
    else:
        return ""
    if result.grouping is not None:
        summary += result.grouping.summary
        if result.method.value == "morris":
            summary += (
                "Morris group means average the member elementary effects; "
                "within-group signs may cancel. Group mean absolute effects "
                "and bootstrap half-widths average the member statistics. "
                "Sigma is unavailable for groups with multiple members.",
            )
    return "<p>" + " ".join(_escape(line) for line in summary) + "</p>"


def _sensitivity_bar_row(
    index: SensitivityIndex | SensitivityGroupIndex,
    row: int,
    scale: float,
    row_height: int,
) -> str:
    y = 20 + row * row_height
    bars: list[str] = []
    for value, offset, color in (
        (index.primary, 0, "#2563eb"),
        (index.secondary, 18, "#059669"),
    ):
        if value is None:
            bars.append(f'<text x="430" y="{y + offset + 12}">Unavailable</text>')
        else:
            x = 420 + min(value, 0.0) / scale * 250
            width = abs(value) / scale * 250
            bars.append(
                f'<rect x="{x:.3f}" y="{y + offset}" width="{width:.3f}" '
                f'height="14" fill="{color}"/>'
            )
    return (
        f'<text x="5" y="{y + 14}">{_escape(index.label)}</text>'
        f'<line x1="420" x2="420" y1="{y}" y2="{y + 32}" stroke="#777"/>'
        + "".join(bars)
    )


def _optional_number(value: float | None) -> str:
    return "Unavailable" if value is None else format_number(value)


def _selected_sensitivity_metrics(
    view: SavedViewSpec, result: SensitivityResult
) -> tuple[SensitivityMetric, ...]:
    requested = _option(view, "metrics")
    if requested is None:
        return result.metrics
    if not isinstance(requested, str) or not requested:
        raise StudyModelError("sensitivity metrics option must be non-empty text")
    names = tuple(part.strip() for part in requested.split(","))
    if any(not name for name in names) or len(names) != len(set(names)):
        raise StudyModelError("sensitivity metrics option is malformed")
    available = {metric.name: metric for metric in result.metrics}
    try:
        return tuple(available[name] for name in names)
    except KeyError as error:
        raise StudyModelError(
            f"sensitivity metric does not exist: {error.args[0]}"
        ) from error


def _selected_columns(
    view: SavedViewSpec, result: ForwardResult
) -> tuple[ForwardColumn, ...]:
    requested = _option(view, "columns")
    if requested is None:
        return result.columns
    if not isinstance(requested, str) or not requested:
        raise StudyModelError("forward table columns option must be non-empty text")
    names = tuple(part.strip() for part in requested.split(","))
    if any(not name for name in names) or len(names) != len(set(names)):
        raise StudyModelError("forward table columns option is malformed")
    available = {column.name: column for column in result.columns}
    try:
        return tuple(available[name] for name in names)
    except KeyError as error:
        raise StudyModelError(
            f"forward table column does not exist: {error.args[0]}"
        ) from error


def _required_text_option(view: SavedViewSpec, name: str) -> str:
    value = _option(view, name)
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"saved view option {name!r} must be non-empty text")
    return value


def _integer_option(view: SavedViewSpec, name: str, *, default: int) -> int:
    value = _option(view, name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise StudyModelError(f"saved view option {name!r} must be an integer")
    return value


def _float_option(view: SavedViewSpec, name: str, *, default: float) -> float:
    value = _option(view, name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StudyModelError(f"saved view option {name!r} must be numeric")
    return float(value)


def _boolean_option(view: SavedViewSpec, name: str, *, default: bool) -> bool:
    value = _option(view, name)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise StudyModelError(f"saved view option {name!r} must be boolean")
    return value


def _quantile(values: tuple[float, ...], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _option(view: SavedViewSpec, name: str) -> SavedOptionValue | None:
    return next((option.value for option in view.options if option.name == name), None)


def _escape(value: str) -> str:
    return html.escape(value, quote=True)


def _multiline(value: str) -> str:
    return _escape(value).replace("\n", "<br>\n")
