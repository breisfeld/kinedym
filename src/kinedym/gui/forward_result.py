"""Strict forward-result models and virtual table adapter."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt

from kinedym.analysis_registry import FailedMemberPolicy, SampleRetentionPolicy
from kinedym.forward_execution import FORWARD_RESULT_SCHEMA
from kinedym.presentation import format_number, quantity_label
from kinedym.run_detail import IntegrityState, RunDetail
from kinedym.study_models import AnalysisKind, StudyModelError
from kinedym.study_snapshot import RandomnessSelection


class ForwardColumnKind(StrEnum):
    PARAMETER = "parameter"
    METRIC = "metric"


@dataclass(frozen=True, slots=True)
class ForwardColumn:
    name: str
    kind: ForwardColumnKind
    unit: str | None
    values: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MetricSummary:
    name: str
    unit: str | None
    mean: float
    std: float
    quantiles: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class ForwardResult:
    run_id: str
    artifact_id: str
    kind: AnalysisKind
    task: str
    model: str
    failed_member_policy: FailedMemberPolicy
    retention_policy: SampleRetentionPolicy
    randomness: RandomnessSelection
    columns: tuple[ForwardColumn, ...]
    summaries: tuple[MetricSummary, ...]

    @property
    def row_count(self) -> int:
        return 0 if not self.columns else len(self.columns[0].values)


@dataclass(frozen=True, slots=True)
class ForwardMetricPlotSpec:
    """Immutable empirical-distribution plot for one retained metric."""

    run_id: str
    artifact_id: str
    metric: str
    unit: str | None
    sorted_values: tuple[float, ...]
    cumulative_probabilities: tuple[float, ...]
    summary: MetricSummary


def forward_metric_plot_specs(
    result: ForwardResult,
) -> tuple[ForwardMetricPlotSpec, ...]:
    """Build ECDF specifications without treating stochastic row order as data."""

    summaries = {summary.name: summary for summary in result.summaries}
    specifications: list[ForwardMetricPlotSpec] = []
    for column in result.columns:
        if column.kind is not ForwardColumnKind.METRIC:
            continue
        values = tuple(sorted(column.values))
        count = len(values)
        specifications.append(
            ForwardMetricPlotSpec(
                result.run_id,
                result.artifact_id,
                column.name,
                column.unit,
                values,
                tuple((index + 1) / count for index in range(count)),
                summaries[column.name],
            )
        )
    return tuple(specifications)


class ForwardResultService:
    """Load a forward artifact only after its complete Run verifies."""

    def load(self, study_root: str | Path, detail: RunDetail) -> ForwardResult | None:
        if detail.integrity is not IntegrityState.VERIFIED:
            return None
        candidates = tuple(
            item.artifact
            for item in detail.artifacts
            if item.integrity is IntegrityState.VERIFIED
            and item.artifact.role == "result"
            and item.artifact.media_type == "application/json"
        )
        if not candidates:
            return None
        if len(candidates) != 1:
            raise StudyModelError("forward Run must have exactly one result artifact")
        artifact = candidates[0]
        payload = _read_object(Path(study_root) / artifact.path)
        return parse_forward_result(payload, detail.run.run_id, artifact.artifact_id)


class ForwardTableModel(QAbstractTableModel):
    """Virtual member table without allocating per-cell Qt objects."""

    def __init__(self, result: ForwardResult) -> None:
        super().__init__()
        self.result = result
        self._rows = list(range(result.row_count))

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._rows)

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        if parent is not None and parent.isValid():
            return 0
        return len(self.result.columns)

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
        value = self.result.columns[index.column()].values[self._rows[index.row()]]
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
        column = self.result.columns[section]
        label = quantity_label(column.name, column.unit or "unit not declared")
        return f"{column.kind.value}: {label}"

    @override
    def sort(
        self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder
    ) -> None:
        if not 0 <= column < self.columnCount():
            return
        values = self.result.columns[column].values
        self.layoutAboutToBeChanged.emit()
        self._rows.sort(
            key=values.__getitem__, reverse=order == Qt.SortOrder.DescendingOrder
        )
        self.layoutChanged.emit()


def parse_forward_result(
    payload: Mapping[str, object], run_id: str, artifact_id: str
) -> ForwardResult:
    expected = {
        "schema",
        "run_id",
        "kind",
        "task",
        "model",
        "failed_member_policy",
        "retention_policy",
        "randomness",
        "result",
    }
    if (
        set(payload) - {"preflight"} != expected
        or payload.get("schema") != FORWARD_RESULT_SCHEMA
    ):
        raise StudyModelError("unsupported or malformed forward result")
    if _text(payload, "run_id") != run_id:
        raise StudyModelError("forward result belongs to another Run")
    try:
        kind = AnalysisKind(_text(payload, "kind"))
        failure = FailedMemberPolicy(_text(payload, "failed_member_policy"))
        retention = SampleRetentionPolicy(_text(payload, "retention_policy"))
    except ValueError as error:
        raise StudyModelError("unsupported forward result contract") from error
    if kind not in {AnalysisKind.ENSEMBLE, AnalysisKind.MONTE_CARLO}:
        raise StudyModelError("forward result has unsupported analysis kind")
    randomness_payload = _mapping(payload.get("randomness"), "randomness")
    randomness = RandomnessSelection.from_json(randomness_payload)
    result = _mapping(payload.get("result"), "result")
    table_key = (
        "parameter_samples" if kind is AnalysisKind.MONTE_CARLO else "parameter_table"
    )
    required = {
        table_key,
        "metric_values",
        "metric_summary",
        "metric_units",
        "run_metadata",
    }
    if kind is AnalysisKind.MONTE_CARLO:
        required.add("seed")
    else:
        required.add("row_count")
    if set(result) != required:
        raise StudyModelError("forward engine result fields are malformed")
    parameters = _columns(result.get(table_key), ForwardColumnKind.PARAMETER, {})
    units = _units(result.get("metric_units"))
    metrics = _columns(result.get("metric_values"), ForwardColumnKind.METRIC, units)
    columns = (*parameters, *metrics)
    if not columns:
        raise StudyModelError("forward result contains no columns")
    row_count = len(columns[0].values)
    if row_count == 0 or any(len(column.values) != row_count for column in columns):
        raise StudyModelError("forward result columns have incompatible lengths")
    if kind is AnalysisKind.MONTE_CARLO:
        seed = result.get("seed")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed != randomness.seed
        ):
            raise StudyModelError("forward result seed differs from Run provenance")
    else:
        declared_rows = result.get("row_count")
        if (
            isinstance(declared_rows, bool)
            or not isinstance(declared_rows, int)
            or declared_rows != row_count
        ):
            raise StudyModelError("ensemble row count differs from retained arrays")
        metadata = _mapping(result.get("run_metadata"), "run_metadata")
        if metadata.get("seed") != randomness.seed:
            raise StudyModelError("ensemble seed differs from Run provenance")
    summaries = _summaries(result.get("metric_summary"), units)
    if {summary.name for summary in summaries} != {column.name for column in metrics}:
        raise StudyModelError("metric summaries do not match metric arrays")
    return ForwardResult(
        run_id,
        artifact_id,
        kind,
        _text(payload, "task"),
        _text(payload, "model"),
        failure,
        retention,
        randomness,
        columns,
        summaries,
    )


def _columns(
    value: object, kind: ForwardColumnKind, units: Mapping[str, str | None]
) -> tuple[ForwardColumn, ...]:
    mapping = _mapping(value, f"{kind.value} columns")
    return tuple(
        ForwardColumn(name, kind, units.get(name), _numbers(items, name))
        for name, items in mapping.items()
    )


def _units(value: object) -> dict[str, str | None]:
    mapping = _mapping(value, "metric units")
    units: dict[str, str | None] = {}
    for name, unit in mapping.items():
        if unit is not None and not isinstance(unit, str):
            raise StudyModelError(f"metric {name!r} unit must be text or null")
        units[name] = unit
    return units


def _summaries(
    value: object, units: Mapping[str, str | None]
) -> tuple[MetricSummary, ...]:
    mapping = _mapping(value, "metric summaries")
    summaries: list[MetricSummary] = []
    for name, raw in mapping.items():
        item = _mapping(raw, f"summary {name!r}")
        if set(item) != {"mean", "std", "quantiles", "unit"}:
            raise StudyModelError(f"summary {name!r} fields are malformed")
        unit = item.get("unit")
        if unit != units.get(name):
            raise StudyModelError(f"summary {name!r} unit differs from metric unit")
        quantiles = _mapping(item.get("quantiles"), f"summary {name!r} quantiles")
        if set(quantiles) != {"0.05", "0.5", "0.95"}:
            raise StudyModelError(f"summary {name!r} quantiles are malformed")
        summaries.append(
            MetricSummary(
                name,
                unit if isinstance(unit, str) else None,
                _number(item.get("mean"), f"summary {name!r} mean"),
                _number(item.get("std"), f"summary {name!r} std"),
                tuple(
                    (key, _number(number, f"summary {name!r} quantile {key}"))
                    for key, number in quantiles.items()
                ),
            )
        )
    return tuple(summaries)


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyModelError(f"forward {context} must be an object")
    return value


def _numbers(value: object, context: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"forward {context} must be an array")
    return tuple(_number(item, context) for item in value)


def _number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StudyModelError(f"forward {context} must contain numbers")
    number = float(value)
    if not math.isfinite(number):
        raise StudyModelError(f"forward {context} must contain finite numbers")
    return number


def _text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"forward result {key} must be non-empty text")
    return value


def _read_object(path: Path) -> Mapping[str, object]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    return _mapping(value, path.name)
