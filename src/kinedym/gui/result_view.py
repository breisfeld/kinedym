"""Workbench plot specifications and the Qt adapter for scenario results."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt

from kinedym.presentation import format_number, quantity_label
from kinedym.scenario_result import (
    SCENARIO_RESULT_SCHEMA,
    ScenarioResult,
    ScenarioResultService,
    ScenarioSeries,
    SeriesKind,
)
from kinedym.units import display_unit_text

__all__ = [
    "SCENARIO_RESULT_SCHEMA",
    "PlotSeriesSpec",
    "ScenarioPlotSpec",
    "ScenarioResult",
    "ScenarioResultService",
    "ScenarioSeries",
    "ScenarioTableModel",
    "SeriesKind",
    "scenario_plot_specs",
]


@dataclass(frozen=True, slots=True)
class PlotSeriesSpec:
    name: str
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ScenarioPlotSpec:
    run_id: str
    artifact_id: str
    model: str
    time_unit: str
    value_unit: str | None
    uncertainty_kind: str
    times: tuple[float, ...]
    series: tuple[PlotSeriesSpec, ...]
    series_group: str | None = None

    @property
    def title(self) -> str:
        if self.series_group is not None:
            return self.series_group
        if len(self.series) > 3:
            return f"{self.series[0].name} … {self.series[-1].name}"
        return ", ".join(item.name for item in self.series)


def scenario_plot_specs(result: ScenarioResult) -> tuple[ScenarioPlotSpec, ...]:
    """Group compatible series by unit so a chart never mixes dimensions."""

    # A reported state also appears in the raw state arrays. Plot it once;
    # retain both columns in the table so their provenance stays explicit.
    series_by_name = {
        (
            series.name,
            None if series.unit is None else display_unit_text(series.unit),
        ): series
        for series in result.series
    }
    units = tuple(dict.fromkeys(unit for _, unit in series_by_name))
    specifications: list[ScenarioPlotSpec] = []
    for unit in units:
        compatible = tuple(
            series
            for (_, series_unit), series in series_by_name.items()
            if series_unit == unit
        )
        paged = len(compatible) > 24
        if paged:
            compatible = tuple(
                sorted(
                    compatible,
                    key=lambda series: tuple(
                        ("", int(part)) if part.isdecimal() else (part, 0)
                        for part in re.split(r"(\d+)", series.name)
                    ),
                )
            )
        size = 20 if paged else len(compatible)
        for start in range(0, len(compatible), size):
            page = compatible[start : start + size]
            specifications.append(
                ScenarioPlotSpec(
                    result.run_id,
                    result.artifact_id,
                    result.model,
                    result.time_unit,
                    unit,
                    "none (deterministic trajectory)",
                    result.times,
                    tuple(
                        PlotSeriesSpec(series.name, series.values) for series in page
                    ),
                    f"{page[0].name} - {page[-1].name}" if paged else None,
                )
            )
    return tuple(specifications)


class ScenarioTableModel(QAbstractTableModel):
    """Virtual row/column access; no per-cell Qt objects are allocated."""

    def __init__(self, result: ScenarioResult) -> None:
        super().__init__()
        self.result = result
        self._rows = list(range(result.row_count))
        self._filter = ""

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._rows)

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return (
            0
            if parent is not None and parent.isValid()
            else 1 + len(self.result.series)
        )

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
        row = self._rows[index.row()]
        value = (
            self.result.times[row]
            if index.column() == 0
            else self.result.series[index.column() - 1].values[row]
        )
        return value if role == Qt.ItemDataRole.EditRole else format_number(value)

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
        if section == 0:
            return quantity_label("Time", self.result.time_unit)
        return self.result.series[section - 1].column_label

    @override
    def sort(
        self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder
    ) -> None:
        if not 0 <= column < self.columnCount():
            return
        values = (
            self.result.times if column == 0 else self.result.series[column - 1].values
        )
        self.layoutAboutToBeChanged.emit()
        self._rows.sort(
            key=values.__getitem__, reverse=order == Qt.SortOrder.DescendingOrder
        )
        self.layoutChanged.emit()

    def apply_filter(self, query: str) -> None:
        normalized = query.strip().casefold()
        self.beginResetModel()
        self._filter = normalized
        if not normalized:
            self._rows = list(range(self.result.row_count))
        else:
            self._rows = [
                row
                for row in range(self.result.row_count)
                if normalized in self._row_text(row)
            ]
        self.endResetModel()

    def _row_text(self, row: int) -> str:
        values = (
            self.result.times[row],
            *(series.values[row] for series in self.result.series),
        )
        return " ".join(map(format_number, values)).casefold()
