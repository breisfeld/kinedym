"""Strict posterior-predictive result models and credible-band views."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt

from kinedym.compiler import compile_source
from kinedym.compiler.source_context import SOURCE_CLOSURE_PATH, frozen_source_context
from kinedym.posterior_predictive_execution import (
    POSTERIOR_PREDICTIVE_RESULT_SCHEMA,
)
from kinedym.presentation import format_number, quantity_label
from kinedym.run_detail import IntegrityState, RunDetail
from kinedym.scenario_runtime import scenario_output_units
from kinedym.source import SourceFile
from kinedym.study_execution import read_captured_input
from kinedym.study_models import DependencyKind, StudyModelError
from kinedym.study_repository import StudyRepository
from kinedym.study_snapshot import InputRole, SnapshotError


@dataclass(frozen=True, slots=True)
class PredictiveOutput:
    name: str
    values: tuple[tuple[tuple[float, ...], ...], ...]
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class PosteriorPredictiveResult:
    run_id: str
    artifact_id: str
    model: str
    source_run_id: str
    source_artifact_id: str
    times: tuple[float, ...]
    parameter_names: tuple[str, ...]
    outputs: tuple[PredictiveOutput, ...]
    time_unit: str | None = None

    @property
    def chain_count(self) -> int:
        return len(self.outputs[0].values)

    @property
    def draw_count(self) -> int:
        return len(self.outputs[0].values[0])


@dataclass(frozen=True, slots=True)
class PosteriorPredictivePlotSpec:
    run_id: str
    artifact_id: str
    source_run_id: str
    source_artifact_id: str
    output: str
    uncertainty_kind: str
    times: tuple[float, ...]
    lower: tuple[float, ...]
    median: tuple[float, ...]
    upper: tuple[float, ...]
    time_unit: str | None = None
    value_unit: str | None = None


class PosteriorPredictiveResultService:
    """Load predictive arrays only when publication and lineage both verify."""

    def load(
        self, study_root: str | Path, detail: RunDetail
    ) -> PosteriorPredictiveResult | None:
        if detail.integrity is not IntegrityState.VERIFIED:
            return None
        candidates = tuple(
            item.artifact
            for item in detail.artifacts
            if item.integrity is IntegrityState.VERIFIED
            and item.artifact.role == "result"
            and item.artifact.media_type == "application/json"
        )
        if len(candidates) != 1:
            raise StudyModelError(
                "posterior-predictive Run must have exactly one result artifact"
            )
        artifact = candidates[0]
        value: object = json.loads(
            (Path(study_root) / artifact.path).read_text(encoding="utf-8")
        )
        result = parse_posterior_predictive_result(
            _mapping(value, "publication"), detail.run.run_id, artifact.artifact_id
        )
        with StudyRepository.open(study_root) as repository:
            edges = tuple(
                edge
                for edge in repository.find_dependency_edges(
                    target_id=detail.run.run_id
                )
                if edge.kind is DependencyKind.INITIALIZED_FROM_POSTERIOR
            )
        if len(edges) != 1 or edges[0].source_id != result.source_artifact_id:
            raise StudyModelError(
                "posterior-predictive Run lacks its exact posterior dependency edge"
            )
        return _with_captured_units(Path(study_root), detail, result)


def _with_captured_units(
    root: Path, detail: RunDetail, result: PosteriorPredictiveResult
) -> PosteriorPredictiveResult:
    manifest = detail.input_manifest
    if manifest is None or detail.input_integrity is not IntegrityState.VERIFIED:
        return result
    primary = next(
        item for item in manifest.files if item.role is InputRole.MODEL_SOURCE
    )
    closure = next(
        (item for item in manifest.files if item.logical_path == SOURCE_CLOSURE_PATH),
        None,
    )
    try:
        source = read_captured_input(root, manifest, primary, published=True)
        includes = (
            None
            if closure is None
            else read_captured_input(root, manifest, closure, published=True)
        )
        with frozen_source_context(source, includes):
            built = compile_source(
                SourceFile(primary.logical_path, source.decode("utf-8"))
            )
    except (OSError, SnapshotError, ValueError):
        return result
    if not built.ok or built.value is None:
        return result
    model = next(
        (item for item in built.value.models if item.name == result.model), None
    )
    if model is None:
        return result
    units = scenario_output_units(model, (output.name for output in result.outputs))
    return replace(
        result,
        time_unit=model.time_unit,
        outputs=tuple(
            replace(output, unit=units[output.name]) for output in result.outputs
        ),
    )


class PosteriorPredictiveTableModel(QAbstractTableModel):
    """Virtual chain/draw/time table for predictive arrays."""

    def __init__(self, result: PosteriorPredictiveResult) -> None:
        super().__init__()
        self.result = result

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        if parent is not None and parent.isValid():
            return 0
        return result_row_count(self.result)

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return (
            0
            if parent is not None and parent.isValid()
            else 3 + len(self.result.outputs)
        )

    @override
    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | float | int | None:
        if not index.isValid() or role not in {
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.EditRole,
        }:
            return None
        chain_draw, time_index = divmod(index.row(), len(self.result.times))
        chain, draw = divmod(chain_draw, self.result.draw_count)
        if index.column() == 0:
            return chain + 1
        if index.column() == 1:
            return draw + 1
        if index.column() == 2:
            value = self.result.times[time_index]
        else:
            value = self.result.outputs[index.column() - 3].values[chain][draw][
                time_index
            ]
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
        return (
            "chain",
            "draw",
            quantity_label("time", self.result.time_unit),
            *(quantity_label(item.name, item.unit) for item in self.result.outputs),
        )[section]


def posterior_predictive_plot_specs(
    result: PosteriorPredictiveResult,
) -> tuple[PosteriorPredictivePlotSpec, ...]:
    specifications: list[PosteriorPredictivePlotSpec] = []
    for output in result.outputs:
        values = np.asarray(output.values, dtype=np.float64).reshape(
            -1, len(result.times)
        )
        lower, median, upper = np.quantile(values, (0.05, 0.5, 0.95), axis=0)
        specifications.append(
            PosteriorPredictivePlotSpec(
                result.run_id,
                result.artifact_id,
                result.source_run_id,
                result.source_artifact_id,
                output.name,
                "posterior parameter credible band (latent output, 90%)",
                result.times,
                tuple(float(value) for value in lower),
                tuple(float(value) for value in median),
                tuple(float(value) for value in upper),
                result.time_unit,
                output.unit,
            )
        )
    return tuple(specifications)


def parse_posterior_predictive_result(
    payload: Mapping[str, object], run_id: str, artifact_id: str
) -> PosteriorPredictiveResult:
    expected = {
        "schema",
        "run_id",
        "model",
        "source_run_id",
        "source_artifact_id",
        "times",
        "observation_scale",
        "parameter_names",
        "outputs",
    }
    if (
        set(payload) != expected
        or payload.get("schema") != POSTERIOR_PREDICTIVE_RESULT_SCHEMA
    ):
        raise StudyModelError("unsupported or malformed posterior-predictive result")
    if _text(payload, "run_id") != run_id:
        raise StudyModelError("posterior-predictive result belongs to another Run")
    if payload.get("observation_scale") != "latent":
        raise StudyModelError("unsupported posterior-predictive observation scale")
    times = _numbers(payload.get("times"), "times")
    parameters = _texts(payload.get("parameter_names"), "parameter names")
    output_mapping = _mapping(payload.get("outputs"), "outputs")
    outputs = tuple(
        PredictiveOutput(name, _cube(value, name))
        for name, value in output_mapping.items()
    )
    if not outputs or not times or not parameters:
        raise StudyModelError("posterior-predictive result contains empty dimensions")
    dimensions = {
        (len(item.values), len(item.values[0]), len(item.values[0][0]))
        for item in outputs
    }
    if len(dimensions) != 1 or next(iter(dimensions))[2] != len(times):
        raise StudyModelError("posterior-predictive output dimensions are incompatible")
    return PosteriorPredictiveResult(
        run_id,
        artifact_id,
        _text(payload, "model"),
        _text(payload, "source_run_id"),
        _text(payload, "source_artifact_id"),
        times,
        parameters,
        outputs,
    )


def result_row_count(result: PosteriorPredictiveResult) -> int:
    return result.chain_count * result.draw_count * len(result.times)


def _cube(value: object, context: str) -> tuple[tuple[tuple[float, ...], ...], ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(
            f"posterior-predictive output {context!r} must be an array"
        )
    cube = tuple(tuple(_numbers(draw, context) for draw in chain) for chain in value)
    if (
        not cube
        or any(not chain for chain in cube)
        or any(not draw for chain in cube for draw in chain)
        or len({len(chain) for chain in cube}) != 1
        or len({len(draw) for chain in cube for draw in chain}) != 1
    ):
        raise StudyModelError(f"posterior-predictive output {context!r} is ragged")
    return cube


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyModelError(f"posterior-predictive {context} must be an object")
    return value


def _numbers(value: object, context: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"posterior-predictive {context} must be an array")
    numbers: list[float] = []
    for value_item in value:
        if isinstance(value_item, bool) or not isinstance(value_item, int | float):
            raise StudyModelError(
                f"posterior-predictive {context} must contain numbers"
            )
        number = float(value_item)
        if not math.isfinite(number):
            raise StudyModelError(f"posterior-predictive {context} must be finite")
        numbers.append(number)
    return tuple(numbers)


def _texts(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"posterior-predictive {context} must be an array")
    items = tuple(value)
    if not all(isinstance(item, str) and item for item in items):
        raise StudyModelError(f"posterior-predictive {context} must contain text")
    return items


def _text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"posterior-predictive {key} must be non-empty text")
    return value
