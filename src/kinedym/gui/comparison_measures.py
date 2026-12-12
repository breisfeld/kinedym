"""Tables of comparison summary measures for the Workbench comparison views."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import QAbstractItemView, QTableWidget, QTableWidgetItem

from kinedym.gui.forward_comparison import ForwardComparisonMetric
from kinedym.gui.run_comparison import ComparisonSeries
from kinedym.presentation import format_number, quantity_label
from kinedym.units import display_unit_text

_MISSING = "—"

SCENARIO_HEADERS = (
    "Series",
    "Unit",
    "Baseline peak (time)",
    "Variant peak (time)",
    "Baseline AUC",
    "Variant AUC",
    "Max absolute difference",
    "Max relative difference",
    "Aligned points",
)
FORWARD_HEADERS = (
    "Metric",
    "Unit",
    "Baseline 5% / 50% / 95%",
    "Variant 5% / 50% / 95%",
    "Median difference",
    "KS statistic",
)


def _number(value: float | None) -> str:
    return _MISSING if value is None else format_number(value)


def _table(
    headers: Sequence[str], rows: Sequence[Sequence[str]], name: str
) -> QTableWidget:
    table = QTableWidget(len(rows), len(headers))
    table.setAccessibleName(name)
    table.setHorizontalHeaderLabels(list(headers))
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    for row, values in enumerate(rows):
        for column, text in enumerate(values):
            table.setItem(row, column, QTableWidgetItem(text))
    table.resizeColumnsToContents()
    return table


def scenario_measures_table(series: Sequence[ComparisonSeries]) -> QTableWidget:
    rows: list[list[str]] = []
    for item in series:
        measures = item.measures
        if measures is None:
            continue
        baseline_time = quantity_label(
            format_number(measures.baseline_peak_time), item.time_unit
        )
        variant_time = quantity_label(
            format_number(measures.variant_peak_time), item.time_unit
        )
        rows.append(
            [
                item.name,
                display_unit_text(item.unit) if item.unit else "unit not declared",
                f"{format_number(measures.baseline_peak)} ({baseline_time})",
                f"{format_number(measures.variant_peak)} ({variant_time})",
                _number(measures.baseline_auc),
                _number(measures.variant_auc),
                _number(measures.max_abs_difference),
                _number(measures.max_rel_difference),
                str(measures.aligned_points),
            ]
        )
    return _table(SCENARIO_HEADERS, rows, "Trajectory comparison measures")


def forward_measures_table(metrics: Sequence[ForwardComparisonMetric]) -> QTableWidget:
    rows: list[list[str]] = []
    for item in metrics:
        measures = item.measures
        unit = display_unit_text(item.unit) if item.unit else "unit not declared"
        if measures is None:
            rows.append([item.name, unit, _MISSING, _MISSING, _MISSING, _MISSING])
            continue
        rows.append(
            [
                item.name,
                unit,
                " / ".join(_number(value) for value in measures.baseline_quantiles),
                " / ".join(_number(value) for value in measures.variant_quantiles),
                _number(measures.quantile_differences[1]),
                _number(measures.ks_statistic),
            ]
        )
    return _table(FORWARD_HEADERS, rows, "Distribution comparison measures")
