"""Load and export verified scenario Run results."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from kinedym.analysis_export import write_study_csv
from kinedym.analysis_metrics import AnalysisMetricResult
from kinedym.backends.dense_archive import DENSE_TRAJECTORY_ROLE
from kinedym.backends.dense_trajectory import DenseTrajectory
from kinedym.presentation import quantity_label
from kinedym.run_detail import IntegrityState, RunDetail, RunDetailService
from kinedym.scenario_execution import read_run_dense_trajectory
from kinedym.study_models import StudyModelError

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
