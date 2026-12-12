"""Strict scenario-result models and a virtual Qt table adapter."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt

from kinedym.analysis_export import write_study_csv
from kinedym.analysis_metrics import AnalysisMetricResult
from kinedym.backends.dense_archive import DENSE_TRAJECTORY_ROLE
from kinedym.backends.dense_trajectory import DenseTrajectory
from kinedym.presentation import format_number, quantity_label
from kinedym.run_detail import IntegrityState, RunDetail, RunDetailService
from kinedym.scenario_execution import read_run_dense_trajectory
from kinedym.study_models import StudyModelError
from kinedym.units import display_unit_text

SCENARIO_RESULT_SCHEMA = "kinedym.study-scenario-result/v2"


class SeriesKind(StrEnum):
    STATE = "state"
    OUTPUT = "output"


@dataclass(frozen=True, slots=True)
class ScenarioSeries:
    name: str
    kind: SeriesKind
    unit: str | None
    values: tuple[float, ...]

    @property
    def column_label(self) -> str:
        label = quantity_label(self.name, self.unit or "unit not declared")
        return f"{label} ({self.kind.value})"


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    run_id: str
    artifact_id: str
    model: str
    time_unit: str
    times: tuple[float, ...]
    series: tuple[ScenarioSeries, ...]
    dense_trajectory: DenseTrajectory | None = None
    metrics: tuple[AnalysisMetricResult, ...] = ()

    @property
    def row_count(self) -> int:
        return len(self.times)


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


class ScenarioResultService:
    """Load a scenario artifact only through a verified Run detail."""

    def export_csv(
        self,
        study_root: str | Path,
        run_id: str,
        destination: str | Path,
        *,
        expected_artifact_id: str | None = None,
    ) -> Path:
        """Export the complete verified trajectory in recorded row order."""
        root = Path(study_root).resolve()
        detail = RunDetailService().load(root, run_id)
        result = self.load(root, detail)
        if result is None or (
            expected_artifact_id is not None
            and result.artifact_id != expected_artifact_id
        ):
            raise StudyModelError(
                "the scenario result could not be verified for export"
            )
        columns = (result.times, *(series.values for series in result.series))
        target, _ = write_study_csv(
            root,
            destination,
            (
                "Run ID",
                "Artifact ID",
                f"Time [{result.time_unit}]",
                *(series.column_label for series in result.series),
            ),
            ((run_id, result.artifact_id, *row) for row in zip(*columns, strict=True)),
        )
        return target

    def load(self, study_root: str | Path, detail: RunDetail) -> ScenarioResult | None:
        if detail.integrity is not IntegrityState.VERIFIED:
            return None
        candidates = tuple(
            item
            for item in detail.artifacts
            if item.integrity is IntegrityState.VERIFIED
            and item.artifact.role == "result"
            and item.artifact.media_type == "application/json"
        )
        if not candidates:
            return None
        if len(candidates) != 1:
            raise StudyModelError("scenario Run must have exactly one result artifact")
        artifact = candidates[0].artifact
        payload = _read_object(Path(study_root) / artifact.path)
        expected = {
            "schema",
            "model",
            "time_unit",
            "times",
            "states",
            "outputs",
            "run_metadata",
        }
        if set(payload) != expected or payload.get("schema") != SCENARIO_RESULT_SCHEMA:
            raise StudyModelError("unsupported or malformed scenario result")
        model = _text(payload, "model")
        time_unit = _text(payload, "time_unit")
        times = _numbers(payload.get("times"), "times")
        if not times:
            raise StudyModelError("scenario result must contain at least one time")
        series = (
            *_series(payload.get("states"), SeriesKind.STATE, len(times)),
            *_series(payload.get("outputs"), SeriesKind.OUTPUT, len(times)),
        )
        trajectory = (
            read_run_dense_trajectory(study_root, detail)
            if any(
                item.artifact.role == DENSE_TRAJECTORY_ROLE for item in detail.artifacts
            )
            else None
        )
        metrics = tuple(
            item.artifact
            for item in detail.artifacts
            if item.artifact.role == "scenario-metrics"
        )
        if len(metrics) > 1:
            raise StudyModelError("scenario Run has multiple metric artifacts")
        return ScenarioResult(
            detail.run.run_id,
            artifact.artifact_id,
            model,
            time_unit,
            times,
            series,
            trajectory,
            _read_metrics(Path(study_root) / metrics[0].path) if metrics else (),
        )


def _read_metrics(path: Path) -> tuple[AnalysisMetricResult, ...]:
    payload = _read_object(path)
    if (
        set(payload) != {"schema", "task_name", "metrics"}
        or payload["schema"] != "kinedym.study-scenario-metrics/v1"
    ):
        raise StudyModelError("unsupported scenario metrics artifact")
    _text(payload, "task_name")
    entries = payload["metrics"]
    if not isinstance(entries, list) or not entries:
        raise StudyModelError("scenario metrics artifact must contain metrics")
    metrics = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "name",
            "function",
            "expression_label",
            "value",
            "unit",
        }:
            raise StudyModelError("malformed scenario metric")
        unit, value = entry["unit"], entry["value"]
        if unit is not None and not isinstance(unit, str):
            raise StudyModelError("invalid scenario metric unit")
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise StudyModelError("invalid scenario metric value")
        metrics.append(
            AnalysisMetricResult(
                _text(entry, "name"),
                _text(entry, "function"),
                _text(entry, "expression_label"),
                value,
                unit,
            )
        )
    return tuple(metrics)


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


def _series(value: object, kind: SeriesKind, length: int) -> tuple[ScenarioSeries, ...]:
    if not isinstance(value, Mapping) or not all(
        isinstance(name, str) for name in value
    ):
        raise StudyModelError(f"scenario {kind.value}s must be an object")
    result: list[ScenarioSeries] = []
    for name, item in value.items():
        if not isinstance(name, str) or not isinstance(item, Mapping):
            raise StudyModelError(f"scenario {kind.value} series is malformed")
        if set(item) != {"unit", "values"}:
            raise StudyModelError(f"scenario series {name!r} has invalid fields")
        unit = item.get("unit")
        if unit is not None and not isinstance(unit, str):
            raise StudyModelError(f"scenario series {name!r} unit must be text or null")
        values = _numbers(item.get("values"), f"series {name!r}")
        if len(values) != length:
            raise StudyModelError(f"scenario series {name!r} length differs from time")
        result.append(ScenarioSeries(name, kind, unit, values))
    return tuple(result)


def _numbers(value: object, context: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"scenario {context} must be an array")
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise StudyModelError(f"scenario {context} must contain numbers")
        number = float(item)
        if not math.isfinite(number):
            raise StudyModelError(f"scenario {context} must contain finite numbers")
        numbers.append(number)
    return tuple(numbers)


def _text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"scenario result {key} must be non-empty text")
    return value


def _read_object(path: Path) -> Mapping[str, object]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise StudyModelError(f"{path.name} must contain a JSON object")
    return value
