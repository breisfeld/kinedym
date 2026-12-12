"""Distinct screen, population and conditional-error views for Morris evidence."""

from __future__ import annotations

import html
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, override

from PySide6.QtCharts import (
    QCategoryAxis,
    QChart,
    QLineSeries,
    QScatterSeries,
    QValueAxis,
)
from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
    Signal,
)
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from kinedym.forward_analysis import confirmation_values
from kinedym.gui.workspace_layout import ResultChartView
from kinedym.morris_confirmation import (
    MorrisConfirmationPlan,
    MorrisPopulationConfirmationRequest,
    MorrisPopulationConfirmationResult,
)
from kinedym.presentation import format_number, quantity_label
from kinedym.study_models import ConfigurationValue, StudyModelError

if TYPE_CHECKING:
    from kinedym.gui.sensitivity_result import SensitivityResult


class MorrisConfirmationControls(QWidget):
    """Explicit paired per-run opt-in; declared/saved budgets remain authoritative."""

    changed = Signal()

    def __init__(self, request: MorrisPopulationConfirmationRequest | None) -> None:
        super().__init__()
        self._declared = request is not None
        self.enabled = QCheckBox("Independent Morris population confirmation")
        self.enabled.setChecked(self._declared)
        self.enabled.setEnabled(not self._declared)
        self.trajectories = QLineEdit(
            "" if request is None else str(request.trajectories_per_batch)
        )
        self.batches = QLineEdit("" if request is None else str(request.batches))
        self.trajectories.setAccessibleName(
            "Morris confirmation trajectories per batch"
        )
        self.batches.setAccessibleName("Morris confirmation batches")
        self.trajectories.setPlaceholderText("Required integer, at least 1")
        self.batches.setPlaceholderText("Required integer, at least 2")
        for field in (self.trajectories, self.batches):
            field.setReadOnly(self._declared)
            field.setEnabled(self.enabled.isChecked())
            field.textChanged.connect(self._changed)
        self.enabled.toggled.connect(self._changed)
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow(self.enabled)
        form.addRow("Trajectories per batch", self.trajectories)
        form.addRow("Confirmation batches", self.batches)
        note = QLabel(
            "Budgets come from the saved task/configuration; "
            "edit them in the source or configuration. "
            "Run uses the matching open editor, including unsaved changes."
            if self._declared
            else "Experimental per-run mode. Enter both extra budgets explicitly. "
            "Grid, bounds, screening selection and confidence come from the task. "
            "Captured Runs retain these settings."
        )
        note.setWordWrap(True)
        form.addRow(note)

    def _changed(self) -> None:
        for field in (self.trajectories, self.batches):
            field.setEnabled(self.enabled.isChecked())
        self.changed.emit()

    def overrides(self) -> tuple[ConfigurationValue, ...]:
        if self._declared or not self.enabled.isChecked():
            return ()
        try:
            request = MorrisPopulationConfirmationRequest(
                int(self.trajectories.text().strip()), int(self.batches.text().strip())
            )
        except ValueError as error:
            raise StudyModelError(
                "Enter both Morris confirmation budgets as valid integers: "
                + str(error)
            ) from error
        return confirmation_values(request)


class MorrisQuantity(StrEnum):
    SCREEN = "Observed screen s"
    POPULATION = "Finite-grid population z"
    ERROR = "Error of this observed screen s-z"


@dataclass(frozen=True, slots=True)
class MorrisEffectRow:
    metric: str
    label: str
    screen: float
    population: float
    standard_error: float
    population_lower: float
    population_upper: float
    error: float
    error_lower: float
    error_upper: float

    @property
    def cells(self) -> tuple[str | float, ...]:
        return (
            self.metric,
            self.label,
            self.screen,
            self.population,
            self.standard_error,
            self.population_lower,
            self.population_upper,
            self.error,
            self.error_lower,
            self.error_upper,
        )


HEADERS = (
    "Metric",
    "Parameter",
    "Observed screen s",
    "Population z",
    "Population SE",
    "Population lower L",
    "Population upper U",
    "Observed error s-z",
    "Error lower s-U",
    "Error upper s-L",
)


def confirmation_rows(
    result: MorrisPopulationConfirmationResult,
) -> tuple[MorrisEffectRow, ...]:
    return tuple(
        MorrisEffectRow(
            metric,
            label,
            effect.screen_mean_absolute,
            effect.population.estimate,
            effect.population.standard_error,
            effect.population.lower,
            effect.population.upper,
            effect.observed_screen_error.estimate,
            effect.observed_screen_error.lower,
            effect.observed_screen_error.upper,
        )
        for metric, effects in result.metrics.items()
        for label, effect in effects.items()
    )


@dataclass(frozen=True, slots=True)
class MorrisPlotPoint:
    label: str
    value: float
    lower: float | None
    upper: float | None


@dataclass(frozen=True, slots=True)
class MorrisConfirmationPlotSpec:
    metric: str
    quantity: MorrisQuantity
    points: tuple[MorrisPlotPoint, ...]
    confidence_level: float

    @property
    def bounds(self) -> tuple[float, float]:
        values = [0.0]
        for point in self.points:
            values.append(point.value)
            if point.lower is not None and point.upper is not None:
                values.extend((point.lower, point.upper))
        lower, upper = min(values), max(values)
        padding = (upper - lower) * 0.08 or 1.0
        return lower - padding, upper + padding

    @property
    def caption(self) -> str:
        if self.quantity is MorrisQuantity.SCREEN:
            return (
                "Observed mean absolute effects; "
                "no population interval is attached to this screen."
            )
        if self.quantity is MorrisQuantity.POPULATION:
            return (
                f"{self.confidence_level:.1%} pointwise between-batch Student-t [L,U], "
                "centered on independent random confirmation z."
            )
        return (
            f"{self.confidence_level:.1%} pointwise [s-U,s-L], conditional on this "
            "observed screen. Zero marks no screen error; "
            "this is not expected selection bias."
        )


def confirmation_plot_specs(
    result: MorrisPopulationConfirmationResult,
) -> tuple[MorrisConfirmationPlotSpec, ...]:
    specs: list[MorrisConfirmationPlotSpec] = []
    for metric in result.metrics:
        rows = tuple(row for row in confirmation_rows(result) if row.metric == metric)
        for quantity in MorrisQuantity:
            points = tuple(
                MorrisPlotPoint(
                    row.label,
                    row.screen
                    if quantity is MorrisQuantity.SCREEN
                    else (
                        row.population
                        if quantity is MorrisQuantity.POPULATION
                        else row.error
                    ),
                    None
                    if quantity is MorrisQuantity.SCREEN
                    else (
                        row.population_lower
                        if quantity is MorrisQuantity.POPULATION
                        else row.error_lower
                    ),
                    None
                    if quantity is MorrisQuantity.SCREEN
                    else (
                        row.population_upper
                        if quantity is MorrisQuantity.POPULATION
                        else row.error_upper
                    ),
                )
                for row in rows
            )
            specs.append(
                MorrisConfirmationPlotSpec(
                    metric, quantity, points, result.confidence_level
                )
            )
    return tuple(specs)


def confirmation_cost_summary(plan: MorrisConfirmationPlan) -> tuple[str, ...]:
    screen = plan.screening
    return (
        *plan.summary,
        f"{screen.num_levels} grid levels; {screen.candidate_trajectories} candidates; "
        f"{screen.retained_trajectories} solved screening trajectories; "
        f"selection: {screen.optimization.replace('_', ' ')}.",
    )


def confirmation_summary(result: MorrisPopulationConfirmationResult) -> tuple[str, ...]:
    return (
        *confirmation_cost_summary(result.plan),
        f"Root seed: {result.root_seed}; "
        f"{result.confidence_level:.1%} pointwise confidence.",
        "Screen s; finite-grid population z with [L,U]; conditional observed-screen "
        "error s-z with [s-U,s-L]. General coverage remains unqualified.",
        "Effects use metric units per normalized input unit; compare within a metric.",
        *(() if result.grouping is None else result.grouping.summary),
        *(
            ()
            if result.grouping is None
            else (
                "Group effects use coherent absolute output changes, "
                "rather than sums of independently estimated member effects.",
            )
        ),
        *result.warnings,
    )


class MorrisConfirmationTableModel(QAbstractTableModel):
    def __init__(self, result: SensitivityResult) -> None:
        super().__init__()
        if result.confirmation is None:
            raise StudyModelError(
                "confirmation table requires Morris confirmation evidence"
            )
        self.result = result
        self.rows = confirmation_rows(result.confirmation)

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(HEADERS)

    @override
    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | float | None:
        if not index.isValid() or role not in {
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.EditRole,
        }:
            return None
        value = self.rows[index.row()].cells[index.column()]
        return (
            value
            if role == Qt.ItemDataRole.EditRole
            else (format_number(value) if isinstance(value, float) else value)
        )

    @override
    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | int | None:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Vertical:
            return section + 1
        return (
            "Group"
            if section == 1 and self.result.grouping is not None
            else HEADERS[section]
        )


def confirmation_metric_widget(
    result: MorrisPopulationConfirmationResult,
    metric: str,
    display_name: str,
    *,
    metric_unit: str | None = None,
) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    for spec in confirmation_plot_specs(result):
        if spec.metric != metric:
            continue
        chart = QChart()
        chart.setTitle(f"{metric}: {spec.quantity.value} · {display_name}")
        categories = QCategoryAxis()
        categories.setStartValue(-0.5)
        categories.setRange(-0.5, len(spec.points) - 0.5)
        values = QValueAxis()
        values.setTitleText(
            quantity_label("Effect", metric_unit)
            if metric_unit
            else "Effect (metric units)"
        )
        values.setRange(*spec.bounds)
        chart.addAxis(categories, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(values, Qt.AlignmentFlag.AlignLeft)
        points = QScatterSeries()
        points.setName(spec.quantity.value)
        chart.addSeries(points)
        points.attachAxis(categories)
        points.attachAxis(values)
        for position, point in enumerate(spec.points):
            categories.append(point.label, position + 0.5)
            points.append(float(position), point.value)
            if point.lower is not None and point.upper is not None:
                interval = QLineSeries()
                interval.setColor(points.color())
                interval.append(float(position), point.lower)
                interval.append(float(position), point.upper)
                chart.addSeries(interval)
                interval.attachAxis(categories)
                interval.attachAxis(values)
                for marker in chart.legend().markers(interval):
                    marker.setVisible(False)
        if spec.quantity is MorrisQuantity.ERROR:
            zero = QLineSeries()
            zero.setName("Zero screen error")
            zero.append(-0.5, 0)
            zero.append(len(spec.points) - 0.5, 0)
            chart.addSeries(zero)
            zero.attachAxis(categories)
            zero.attachAxis(values)
        view = ResultChartView(chart)
        view.setAccessibleName(f"{metric}: {spec.quantity.value}")
        view.setRenderHint(QPainter.RenderHint.Antialiasing)
        layout.addWidget(view)
        caption = QLabel(spec.caption)
        caption.setWordWrap(True)
        layout.addWidget(caption)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(page)
    return scroll


def confirmation_svg(spec: MorrisConfirmationPlotSpec) -> str:
    """Portable horizontal intervals, preserving signed error and negative bounds."""
    lower, upper = spec.bounds

    def x(value: float) -> float:
        return 220 + (value - lower) / (upper - lower) * 540

    height = 60 + 32 * len(spec.points)
    elements = [
        f'<text x="5" y="20">{html.escape(spec.quantity.value)}</text>',
        f'<line x1="{x(0):.3f}" x2="{x(0):.3f}" '
        f'y1="30" y2="{height - 15}" stroke="#777"/>',
    ]
    for index, point in enumerate(spec.points):
        y = 48 + 32 * index
        elements.append(f'<text x="5" y="{y + 4}">{html.escape(point.label)}</text>')
        if point.lower is not None and point.upper is not None:
            elements.append(
                f'<line x1="{x(point.lower):.3f}" x2="{x(point.upper):.3f}" '
                f'y1="{y}" y2="{y}" stroke="#2563eb"/>'
            )
        elements.append(
            f'<circle cx="{x(point.value):.3f}" cy="{y}" r="4" fill="#2563eb"/>'
        )
        elements.append(
            f'<text x="{x(point.value):.3f}" y="{y - 7}" '
            f'font-size="10">{point.value:.5g}</text>'
        )
    return (
        f'<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" '
        f'role="img" aria-label="{html.escape(spec.metric)}: '
        f'{html.escape(spec.quantity.value)}">'
        + "".join(elements)
        + "</svg><figcaption>"
        + html.escape(spec.caption)
        + "</figcaption></figure>"
    )
