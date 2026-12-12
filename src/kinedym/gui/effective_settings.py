"""Readable Workbench settings and explicit disclosure of captured inputs."""

from collections.abc import Callable, Iterable
from html import escape
from pathlib import Path
from typing import override

from PySide6.QtCore import QEvent, QUrl
from PySide6.QtGui import QResizeEvent, QTextOption
from PySide6.QtWidgets import (
    QPlainTextEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from kinedym.analysis_registry import ForwardAnalysisDescriptor
from kinedym.effective_setting import EffectiveSetting
from kinedym.forward_analysis import REPLICATION_BUDGETS
from kinedym.lexer.scanner import lex
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.parser import parse_tokens
from kinedym.presentation import format_number, quantity_label
from kinedym.scenario_configuration import ScenarioPreview
from kinedym.source import SourceFile, SourceSpan
from kinedym.study_models import AnalysisConfiguration
from kinedym.study_snapshot import ResolvedExecutionConfiguration

_LABELS = {
    "solver": "Solver backend",
    "backend": "Solver backend",
    "method": "Integrator",
    "rtol": "Relative tolerance (rtol)",
    "atol": "Absolute tolerance (atol)",
    "max_step": "Maximum step",
    "min_step": "Minimum step",
    "fixed_step": "Fixed step",
    "first_step": "First step",
    "until": "End time",
    "points": "Output points",
    "times": "Output times",
    "task": "Declared task",
    "member_count": "Members",
    "draws": "Draws per chain",
    "tune": "Warmup per chain",
    "workers": "Workers",
    "sampler": "Sampler",
    "time_unit": "Model time unit",
}
_TIME_SETTINGS = frozenset(
    {"until", "times", "max_step", "min_step", "fixed_step", "first_step"}
)
_TECHNICAL_FIELDS = frozenset(
    {"integration.native_numerics", "sensitivity.groups", "source_inference_qualified"}
)


def setting_label(name: str) -> str:
    if " " in name:
        return name
    if name.startswith("solver."):
        name = name.removeprefix("solver.")
    name = name.removeprefix("sampler.").removeprefix("integration.")
    return _LABELS.get(name, name.replace(".", " ").replace("_", " ").capitalize())


def setting_unit(name: str, time_unit: str | None) -> str | None:
    key = (
        name.removeprefix("solver.")
        .removeprefix("integration.")
        .removeprefix("metric.")
    )
    return time_unit if key in _TIME_SETTINGS else None


def setting_text(setting: EffectiveSetting) -> str:
    value, unit = setting.value, setting.unit
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        return quantity_label(format_number(value), unit)
    if isinstance(value, int):
        return quantity_label(f"{value:,}", unit)
    if setting.name.removeprefix("solver.") == "atol" and value.startswith(("[", "{")):
        return "Per-state tolerances"
    display = {
        "infinity": "Unbounded",
        "adaptive": "Adaptive",
        "none": "None",
        "scipy": "SciPy",
        "native-lsoda": "Native LSODA",
        "lsoda": "LSODA",
    }.get(value, value)
    return quantity_label(display, unit) if value == display else display


def scenario_settings(preview: ScenarioPreview) -> tuple[EffectiveSetting, ...]:
    """Project the resolved scenario while preserving the resolver's provenance."""
    time_unit = preview.preflight.time_unit
    grid = preview.time_grid
    origins = {
        "configuration": "Saved analysis",
        "engine_default": "Engine default",
        "model": "Model declaration",
        "run_override": "This Run",
    }
    rows: list[EffectiveSetting] = [
        EffectiveSetting("solver", preview.preflight.backend, "Effective route"),
        EffectiveSetting("time_unit", time_unit, "Model clock"),
    ]
    for field in preview.fields:
        if field.name == "points" and grid is not None and grid.is_scheduled:
            continue
        origin = origins.get(
            field.origin, field.origin.replace("variant:", "Variant · ")
        )
        rows.append(
            EffectiveSetting(
                field.name,
                preview.preflight.integrator if field.name == "method" else field.value,
                origin,
                field.unit or setting_unit(field.name, time_unit),
                field.span,
            )
        )
    declarations = {
        setting.name: setting.span for setting in preview.metric_declarations
    }
    rows.extend(
        EffectiveSetting(
            item.name,
            item.value,
            "Model declaration" if item.name in declarations else "Engine default",
            setting_unit(item.name, time_unit),
            declarations.get(item.name),
        )
        for item in preview.configuration.engine.options
        if item.name.startswith("metric.")
    )
    if grid is not None and grid.is_scheduled:
        count = grid.preview_count()
        samples = "Merged sample times" if count is None else f"{count:,} points"
        rows.append(
            EffectiveSetting(
                "Output schedule",
                f"{samples}, 0 to {format_number(grid.last_time)}",
                "Model declaration",
                time_unit,
                preview.metric_schedule_span
                or next(
                    (span for span in preview.report_spans if span is not None), None
                ),
            )
        )
        rows.extend(
            EffectiveSetting(
                f"Report {report.output}",
                f"{report.point_count:,} requested points",
                "Model declaration",
                None,
                span,
            )
            for report, span in zip(grid.reports, preview.report_spans, strict=True)
        )
    return tuple(rows)


def _declared_statements(
    descriptor: ForwardAnalysisDescriptor,
) -> dict[str, SourceSpan]:
    if descriptor.task_span is None:
        return {}
    source = next(
        (
            doc
            for doc in descriptor.setting_sources
            if doc.filename == descriptor.task_span.filename
        ),
        None,
    )
    if source is None:
        return {}
    scanned = lex(source)
    parsed = None if scanned.value is None else parse_tokens(scanned.value).value
    if parsed is None:
        return {}
    block = next(
        (
            node
            for node in parsed.body
            if isinstance(node, BlockNode) and node.span == descriptor.task_span
        ),
        None,
    )
    if block is None:
        return {}
    statements = (
        *block.body,
        *(
            child
            for node in block.body
            if isinstance(node, BlockNode) and node.kind == "design"
            for child in node.body
        ),
    )
    return {
        node.tokens[0].text: node.span
        for node in statements
        if isinstance(node, StatementNode) and node.tokens
    }


def forward_settings(
    saved: AnalysisConfiguration,
    resolved: ResolvedExecutionConfiguration,
    descriptor: ForwardAnalysisDescriptor,
) -> tuple[EffectiveSetting, ...]:
    saved_names = {item.name for item in saved.values}
    declarations = _declared_statements(descriptor)
    numerical = {item.name: item.span for item in descriptor.numerical_settings}
    fixed_step = next(
        (
            item
            for item in resolved.engine.options
            if item.name == "solver.fixed_step" and isinstance(item.value, int | float)
        ),
        None,
    )
    rows = [
        EffectiveSetting(
            "solver",
            resolved.engine.solver,
            "Saved analysis"
            if "solver.backend" in saved_names
            else "Model declaration"
            if "solver.backend" in numerical
            else "Effective route",
            span=numerical.get("solver.backend")
            if "solver.backend" not in saved_names
            else None,
        ),
        EffectiveSetting("time_unit", descriptor.time_unit, "Model clock"),
        EffectiveSetting(
            "task", resolved.task.name, "Model declaration", span=descriptor.task_span
        ),
    ]
    for item in resolved.engine.options:
        if item.name == "solver.backend":
            continue
        value = item.value
        origin_name = item.name
        if item.name == "solver.method" and fixed_step is not None:
            value = "Euler"
            origin_name = fixed_step.name
        rows.append(
            EffectiveSetting(
                item.name,
                value,
                "Saved analysis"
                if origin_name in saved_names
                else "Model declaration"
                if origin_name in numerical
                else "Engine default",
                item.unit or setting_unit(item.name, descriptor.time_unit),
                span=numerical.get(origin_name)
                if origin_name not in saved_names
                else None,
            )
        )
    if resolved.randomness.seed is not None:
        span = declarations.get("seed")
        rows.append(
            EffectiveSetting(
                "seed",
                resolved.randomness.seed,
                "Model declaration" if span is not None else "Engine default",
                span=span,
            )
        )
    if descriptor.member_count is not None:
        span = next(
            (
                declarations[key]
                for key in ("samples", "trajectories", "base_samples")
                if key in declarations
            ),
            None,
        )
        overridden = not REPLICATION_BUDGETS.isdisjoint(saved_names)
        rows.append(
            EffectiveSetting(
                "member_count",
                descriptor.member_count,
                "Saved analysis" if overridden else "Resolved budget",
                span=None if overridden else span,
            )
        )
    if descriptor.method is not None:
        rows.append(
            EffectiveSetting(
                "Sensitivity design",
                descriptor.method,
                "Model declaration",
                span=descriptor.task_span,
            )
        )
    return tuple(rows)


def captured_settings(
    resolved: ResolvedExecutionConfiguration,
    origin: str,
    *,
    time_unit: str | None = None,
) -> tuple[EffectiveSetting, ...]:
    engine = resolved.engine
    rows = [
        EffectiveSetting("solver", engine.solver, origin),
        EffectiveSetting("method", engine.integrator or "none", origin),
        EffectiveSetting("task", resolved.task.name, origin),
        EffectiveSetting("Model name", resolved.task.model, origin),
    ]
    if engine.sampler is not None:
        rows.append(EffectiveSetting("sampler", engine.sampler, origin))
    if resolved.randomness.seed is not None:
        rows.append(EffectiveSetting("seed", resolved.randomness.seed, origin))
    seen = {
        "solver",
        "solver.backend",
        "method",
        "solver.method",
        "sampler",
        "sampler.seed",
        "seed",
        "task",
    }
    for value in (*resolved.values, *engine.options):
        if (
            value.name in seen
            or value.name in _TECHNICAL_FIELDS
            or value.name.startswith(("source_", "dataset_revision_id"))
        ):
            continue
        # Estimators record the same declared sampler options in both lists.
        seen.add(value.name)
        if engine.sampler is not None:
            seen.add(value.name.removeprefix("sampler."))
        rows.append(
            EffectiveSetting(
                value.name,
                value.value,
                origin,
                value.unit or setting_unit(value.name, time_unit),
            )
        )
    return tuple(rows)


class _SettingsSummary(QTextBrowser):
    """Stack each setting and its source when the three columns cannot fit."""

    def __init__(self) -> None:
        super().__init__()
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self._pages: tuple[str, str] | None = None
        self._compact = False

    def show_pages(self, table: str, stacked: str) -> None:
        self._pages = (table, stacked)
        self._render(force=True)

    def show_message(self, message: str) -> None:
        self._pages = None
        self.setPlainText(message)

    def _render(self, *, force: bool = False) -> None:
        if self._pages is None:
            return
        # Leave room for a value and a source link beside the setting name.
        compact = self.contentsRect().width() < self.fontMetrics().horizontalAdvance(
            "0" * 66
        )
        if force or compact != self._compact:
            self._compact = compact
            self.setHtml(self._pages[int(compact)])

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._render()

    @override
    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._render()


class EffectiveSettingsView(QWidget):
    """A keyboard-readable settings table with links to the exact source text."""

    def __init__(self) -> None:
        super().__init__()
        self.open_source: Callable[[SourceFile, SourceSpan], None] | None = None
        self._locations: dict[str, tuple[SourceFile, SourceSpan]] = {}
        self.summary = _SettingsSummary()
        self.summary.setAccessibleName("Effective analysis settings")
        self.summary.setOpenLinks(False)
        self.summary.anchorClicked.connect(self._open_location)
        self.technical_button = QPushButton("Show technical details")
        self.technical_button.setCheckable(True)
        self.technical_button.setEnabled(False)
        self._settings_payload = ""
        self.technical = QPlainTextEdit()
        self.technical.setAccessibleName("Analysis settings technical details")
        self.technical.setReadOnly(True)
        self.technical.hide()
        self.technical_button.toggled.connect(self._toggle_details)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.summary, 1)
        layout.addWidget(self.technical_button)
        layout.addWidget(self.technical, 1)

    def _toggle_details(self, show: bool) -> None:
        self.technical_button.setText(
            "Hide technical details" if show else "Show technical details"
        )
        self.technical.setVisible(show)

    def show_issue(self, message: str) -> None:
        self._locations.clear()
        self._settings_payload = ""
        self.summary.show_message(message)
        self.technical.clear()
        self.technical_button.setChecked(False)
        self.technical_button.setEnabled(False)

    def show_settings(
        self,
        settings: Iterable[EffectiveSetting],
        technical: str,
        *,
        sources: Iterable[SourceFile] = (),
        notice: str = "",
    ) -> None:
        self._locations.clear()
        documents = {source.filename: source for source in sources}
        rows: list[str] = []
        stacked: list[str] = []
        for setting in settings:
            origin = escape(setting.origin)
            span = setting.span
            source = None if span is None else documents.get(span.filename)
            if source is not None and span is not None:
                anchor = f"setting:{len(self._locations)}"
                self._locations[anchor] = (source, span)
                filename = escape(Path(source.filename).name)
                origin += (
                    f' · <a href="{anchor}">{filename}, line {span.start.line}</a>'
                )
            label = escape(setting_label(setting.name))
            value = escape(setting_text(setting))
            rows.append(f"<tr><td>{label}</td><td>{value}</td><td>{origin}</td></tr>")
            stacked.append(f"<p><b>{label}</b><br>{value}<br>{origin}</p>")
        message = f"<p>{escape(notice).replace(chr(10), '<br>')}</p>" if notice else ""
        self.summary.show_pages(
            message + '<table cellpadding="5"><thead><tr>'
            '<th align="left">Setting</th><th align="left">Value</th>'
            '<th align="left">Source</th></tr></thead><tbody>'
            + "".join(rows)
            + "</tbody></table>",
            message + "".join(stacked),
        )
        self._settings_payload = technical
        self.technical.setPlainText(technical)
        self.technical_button.setEnabled(bool(technical))

    def show_preflight_details(self, payload: str) -> None:
        self.technical.setPlainText(
            f"{self._settings_payload}\n\nInput preflight\n{payload}".lstrip()
        )
        self.technical_button.setEnabled(True)

    def _open_location(self, url: QUrl) -> None:
        location = self._locations.get(url.toString())
        if location is not None and self.open_source is not None:
            self.open_source(*location)
