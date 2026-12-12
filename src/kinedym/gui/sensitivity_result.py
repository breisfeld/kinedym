"""Strict sensitivity-result reader and renderer-neutral index specifications."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Literal, override

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt
from scipy.stats import t as student_t

from kinedym.forward_execution import FORWARD_RESULT_SCHEMA
from kinedym.ir import SensitivityMethod
from kinedym.morris_confirmation import MorrisPopulationConfirmationResult
from kinedym.morris_confirmation_io import (
    load_morris_confirmation,
    parse_morris_confirmation_result,
)
from kinedym.morris_design import (
    MORRIS_DESIGN_SCHEMA,
    MorrisDesignProvenance,
    morris_design_provenance,
)
from kinedym.presentation import format_number, quantity_label
from kinedym.provenance import RUN_METADATA_SCHEMA, json_ready
from kinedym.run_detail import IntegrityState, RunDetail
from kinedym.sensitivity_groups import (
    GROUPED_MORRIS_DESIGN_SCHEMA,
    GROUPED_MORRIS_SCHEMA,
    GROUPED_SOBOL_DESIGN_SCHEMA,
    GROUPED_SOBOL_SCHEMA,
    GROUPING_SCHEMA,
    INDEPENDENT_INPUTS,
    GroupedMorrisDesign,
    GroupedMorrisResult,
    GroupedSobolDesign,
    GroupedSobolResult,
    GroupInteraction,
    MorrisGroupEffect,
    SensitivityGroup,
    SensitivityGrouping,
    SobolGroupEffect,
    grouped_morris_design,
    grouped_sobol_design,
    resolve_sensitivity_groups,
)
from kinedym.sensitivity_options import (
    BOOTSTRAP_STREAM_POLICY,
    INTERVAL_SCOPE,
    MorrisDesignPlan,
    MorrisDesignSettings,
    SobolDesignPlan,
    SobolDesignSettings,
)
from kinedym.sobol_design import (
    SOBOL_DESIGN_SCHEMA,
    SOBOL_INTERACTIONS_SCHEMA,
    SobolDesignProvenance,
    SobolInteraction,
    SobolInteractions,
    sobol_design_provenance,
)
from kinedym.sobol_replication import (
    REPLICATE_STREAM_POLICY,
    REPLICATED_SOBOL_INTERVAL_METHOD,
    REPLICATED_SOBOL_POINT_ESTIMATOR,
    REPLICATED_SOBOL_SCHEMA,
    ReplicatedSobolInteraction,
    ReplicatedSobolMetric,
    ReplicatedSobolRequest,
    SobolReplicateEstimate,
    SobolReplicateStream,
    SobolReplicationPlan,
    _index_vector,
    _replicate_streams,
)
from kinedym.study_models import StudyModelError
from kinedym.study_snapshot import RandomnessSelection


@dataclass(frozen=True, slots=True)
class SensitivityIndex:
    parameter: str
    primary: float | None
    primary_confidence: float | None
    secondary: float | None
    secondary_confidence: float | None

    @property
    def label(self) -> str:
        return self.parameter


@dataclass(frozen=True, slots=True)
class SensitivityGroupIndex:
    group: str
    primary: float | None
    primary_confidence: float | None
    secondary: float | None
    secondary_confidence: float | None

    @property
    def label(self) -> str:
        return self.group


@dataclass(frozen=True, slots=True)
class SensitivityMetric:
    name: str
    indices: tuple[SensitivityIndex, ...]
    second_order: SobolInteractions | None = None
    grouped: GroupedSobolResult | GroupedMorrisResult | None = None
    unit: str | None = None
    unavailable_reason: Literal["zero_variance"] | None = None


@dataclass(frozen=True, slots=True)
class SensitivityResult:
    run_id: str
    artifact_id: str
    task: str
    model: str
    method: SensitivityMethod
    parameter_names: tuple[str, ...]
    sample_count: int
    base_sample_count: int
    bootstrap_resamples: int | None
    confidence_level: float
    salib_version: str
    seed: int | None
    warnings: tuple[str, ...]
    design: tuple[tuple[float, ...], ...]
    metric_values: tuple[tuple[str, tuple[float, ...]], ...]
    metrics: tuple[SensitivityMetric, ...]
    morris_design: MorrisDesignProvenance | GroupedMorrisDesign | None = None
    sobol_design: SobolDesignProvenance | GroupedSobolDesign | None = None
    grouping: SensitivityGrouping | None = None
    replication: ReplicatedSobolEvidence | None = None
    confirmation: MorrisPopulationConfirmationResult | None = None

    @property
    def uncertainty_summary(self) -> str:
        if self.confirmation is not None:
            return (
                f"{self.confirmation.plan.batches} independent confirmation batches; "
                "population Student-t and conditional observed-screen error intervals"
            )
        if self.replication is not None:
            plan = self.replication.plan
            return (
                f"{plan.replicates} independent scrambles; "
                f"{plan.per_replicate.base_sample_count} base samples per scramble; "
                "between-scramble Student-t intervals"
            )
        return f"{self.bootstrap_resamples} bootstrap resamples"


@dataclass(frozen=True, slots=True)
class SensitivityPlotSpec:
    run_id: str
    artifact_id: str
    metric: str
    method: SensitivityMethod
    primary_label: str
    secondary_label: str
    indices: tuple[SensitivityIndex | SensitivityGroupIndex, ...]
    metric_unit: str | None = None


def _with_metric_units(
    result: SensitivityResult, payload: Mapping[str, object]
) -> SensitivityResult:
    preflight = payload.get("preflight")
    rows = preflight.get("metrics") if isinstance(preflight, Mapping) else None
    if not isinstance(rows, list):
        return result
    units = {
        name: unit
        for row in rows
        if isinstance(row, Mapping)
        and isinstance(name := row.get("name"), str)
        and isinstance(unit := row.get("unit"), str)
    }
    return replace(
        result,
        metrics=tuple(
            replace(metric, unit=units.get(metric.name)) for metric in result.metrics
        ),
    )


class SensitivityResultService:
    """Load one sensitivity result only from verified immutable evidence."""

    def load(
        self, study_root: str | Path, detail: RunDetail
    ) -> SensitivityResult | None:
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
                "sensitivity Run must have exactly one result artifact"
            )
        artifact = candidates[0]
        value: object = json.loads(
            (Path(study_root) / artifact.path).read_text(encoding="utf-8")
        )
        payload = _mapping(value, "publication")
        if payload.get("retention_policy") == (
            "morris_confirmation_designs_metrics_and_effects"
        ):
            # Bind the view to immutable captured inputs, not mutable task settings.
            evidence = load_morris_confirmation(study_root, detail.run.run_id)
            return _with_metric_units(
                _confirmation_result(
                    payload, detail.run.run_id, artifact.artifact_id, evidence
                ),
                payload,
            )
        return parse_sensitivity_result(
            payload, detail.run.run_id, artifact.artifact_id
        )


class SensitivityIndexTableModel(QAbstractTableModel):
    """Virtual table of method-specific indices across all retained metrics."""

    _HEADERS = (
        "Metric",
        "Parameter",
        "Primary index",
        "Primary confidence",
        "Secondary index",
        "Secondary confidence",
    )

    def __init__(self, result: SensitivityResult) -> None:
        super().__init__()
        if result.confirmation is not None:
            raise StudyModelError("use the Morris screen/population/error table")
        self.result = result
        self._rows = tuple(
            (metric, index)
            for metric in result.metrics
            for index in metric_indices(metric)
        )

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._rows)

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._HEADERS)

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
        metric, values = self._rows[index.row()]
        cells: tuple[str | float | None, ...] = (
            metric.name
            if role == Qt.ItemDataRole.EditRole
            else quantity_label(metric.name, metric.unit),
            values.label,
            values.primary,
            values.primary_confidence,
            values.secondary,
            values.secondary_confidence,
        )
        value = cells[index.column()]
        if value is None and role == Qt.ItemDataRole.DisplayRole:
            return "Unavailable"
        if role == Qt.ItemDataRole.EditRole or not isinstance(value, float):
            return value
        return format_number(value)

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
            else self._HEADERS[section]
        )


class SensitivityInteractionTableModel(QAbstractTableModel):
    """Virtual table keeps pairwise indices separate from per-parameter effects."""

    _HEADERS = (
        "Metric",
        "Parameter A",
        "Parameter B",
        "Second-order index",
        "Confidence half-width",
    )

    def __init__(self, result: SensitivityResult) -> None:
        super().__init__()
        self.result = result
        self._rows = tuple(
            (metric.name, pair)
            for metric in result.metrics
            for pair in (interaction_pairs(metric) or ())
        )

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._rows)

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self._HEADERS)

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
        name, pair = self._rows[index.row()]
        cells: tuple[str | float | None, ...] = (
            name,
            pair.label_a,
            pair.label_b,
            pair.estimate,
            pair.confidence_half_width,
        )
        value = cells[index.column()]
        if role == Qt.ItemDataRole.EditRole:
            return value
        if value is None:
            return "Unavailable"
        return format_number(value) if isinstance(value, float) else value

    @override
    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | int | None:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        return (
            section + 1
            if orientation == Qt.Orientation.Vertical
            else (
                f"Group {'A' if section == 1 else 'B'}"
                if section in (1, 2) and self.result.grouping is not None
                else self._HEADERS[section]
            )
        )


def sensitivity_plot_specs(
    result: SensitivityResult,
) -> tuple[SensitivityPlotSpec, ...]:
    if result.confirmation is not None:
        raise StudyModelError("Morris confirmation requires its population/error views")
    if result.method is SensitivityMethod.SOBOL:
        primary, secondary = "First order", "Total order"
    else:
        primary, secondary = "Mean absolute effect", "Effect sigma"
    return tuple(
        SensitivityPlotSpec(
            result.run_id,
            result.artifact_id,
            metric.name,
            result.method,
            primary,
            secondary,
            metric_indices(metric),
            metric.unit,
        )
        for metric in result.metrics
    )


def parse_sensitivity_result(
    payload: Mapping[str, object], run_id: str, artifact_id: str
) -> SensitivityResult:
    return _with_metric_units(
        _parse_sensitivity_result(payload, run_id, artifact_id), payload
    )


def _parse_sensitivity_result(
    payload: Mapping[str, object], run_id: str, artifact_id: str
) -> SensitivityResult:
    if payload.get("retention_policy") == (
        "morris_confirmation_designs_metrics_and_effects"
    ):
        return _confirmation_result(
            payload,
            run_id,
            artifact_id,
            parse_morris_confirmation_result(payload, run_id),
        )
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
        set(payload) - {"preflight"} not in (expected, expected | {"execution"})
        or payload.get("schema") != FORWARD_RESULT_SCHEMA
    ):
        raise StudyModelError("unsupported or malformed sensitivity result")
    if _text(payload, "run_id") != run_id:
        raise StudyModelError("sensitivity result belongs to another Run")
    if payload.get("kind") != "sensitivity":
        raise StudyModelError("result is not a sensitivity analysis")
    if payload.get("failed_member_policy") != "fail_run":
        raise StudyModelError("unsupported sensitivity failure policy")
    if (
        payload.get("retention_policy")
        == "replicated_sobol_designs_metrics_and_indices"
    ):
        return _parse_replicated_result(payload, run_id, artifact_id)
    if "execution" in payload:
        raise StudyModelError("replicate execution metadata requires replicated Sobol")
    if payload.get("retention_policy") != "sensitivity_design_metrics_and_indices":
        raise StudyModelError("unsupported sensitivity retention policy")
    result = _mapping(payload.get("result"), "engine result")
    randomness = RandomnessSelection.from_json(
        _mapping(payload.get("randomness"), "randomness")
    )
    required = {
        "task_name",
        "method",
        "parameter_names",
        "metrics",
        "sample_count",
        "samples",
        "metric_values",
        "estimator_settings",
        "run_metadata",
    }
    if (
        not required <= set(result)
        or set(result) - required - {"morris_design", "sobol_design", "grouping"}
        or _text(result, "task_name") != _text(payload, "task")
    ):
        raise StudyModelError("sensitivity engine result fields are malformed")
    try:
        method = SensitivityMethod(_text(result, "method"))
    except ValueError as error:
        raise StudyModelError("unsupported sensitivity method") from error
    parameters = _texts(result.get("parameter_names"), "parameter names")
    if not parameters or len(set(parameters)) != len(parameters):
        raise StudyModelError(
            "sensitivity parameter names must be non-empty and unique"
        )
    grouping = (
        _parse_grouping(result["grouping"], parameters)
        if "grouping" in result
        else None
    )
    sample_count = _positive_integer(result.get("sample_count"), "sample count")
    design = _matrix(result.get("samples"), "design")
    if len(design) != sample_count or any(
        len(row) != len(parameters) for row in design
    ):
        raise StudyModelError(
            "sensitivity design dimensions do not match its declaration"
        )
    metric_values_mapping = _mapping(result.get("metric_values"), "metric values")
    metric_values = tuple(
        (name, _numbers(values, f"metric {name!r} values"))
        for name, values in metric_values_mapping.items()
    )
    if not metric_values or any(
        len(values) != sample_count for _, values in metric_values
    ):
        raise StudyModelError("sensitivity metric arrays do not match the design")
    metric_mapping = _mapping(result.get("metrics"), "indices")
    if set(metric_mapping) != {name for name, _ in metric_values}:
        raise StudyModelError("sensitivity indices do not match metric arrays")
    metrics = tuple(
        _metric(name, metric_mapping[name], parameters, method, grouping)
        for name, _values in metric_values
    )
    settings = _mapping(result.get("estimator_settings"), "estimator settings")
    settings_fields = {
        "base_sample_count",
        "evaluated_row_count",
        "bootstrap_resamples",
        "confidence_level",
        "salib_version",
        "seed",
        "warnings",
    }
    provenance_fields = {
        "interval_scope",
        "bootstrap_stream_policy",
        "bootstrap_streams",
    }
    if set(settings) not in (settings_fields, settings_fields | provenance_fields):
        raise StudyModelError("sensitivity estimator settings are malformed")
    if (
        _positive_integer(settings.get("evaluated_row_count"), "evaluated rows")
        != sample_count
    ):
        raise StudyModelError("sensitivity evaluated row count differs from design")
    seed = settings.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise StudyModelError("sensitivity seed must be an integer or null")
    if seed != randomness.seed:
        raise StudyModelError("sensitivity estimator seed differs from Run provenance")
    if "bootstrap_streams" in settings:
        _check_bootstrap_provenance(settings, tuple(sorted(metric_mapping)), seed)
    morris_design = None
    if "morris_design" in result:
        if method is SensitivityMethod.MORRIS:
            morris_design = _parse_morris_design(
                result["morris_design"], parameters, design, len(metrics), grouping
            )
            if morris_design.plan.candidate_trajectories != _positive_integer(
                settings.get("base_sample_count"), "base sample count"
            ):
                raise StudyModelError(
                    "Morris candidate count differs from base sample count"
                )
        elif result["morris_design"] is not None:
            raise StudyModelError("Morris design metadata requires method morris")
    sobol_design = None
    if "sobol_design" in result:
        if method is SensitivityMethod.SOBOL:
            sobol_design = _parse_sobol_design(
                result["sobol_design"], parameters, design, len(metrics), grouping
            )
            if sobol_design.plan.base_sample_count != _positive_integer(
                settings.get("base_sample_count"), "base sample count"
            ):
                raise StudyModelError(
                    "Sobol base sample count differs from estimator settings"
                )
        elif result["sobol_design"] is not None:
            raise StudyModelError("Sobol design metadata requires method sobol")
    if grouping is not None and morris_design is None and sobol_design is None:
        raise StudyModelError(
            "grouped sensitivity requires versioned design provenance"
        )
    for metric, (_, values) in zip(metrics, metric_values, strict=True):
        if metric.unavailable_reason == "zero_variance":
            if any(
                index.primary is not None or index.secondary is not None
                for index in metric_indices(metric)
            ) or any(
                pair.estimate is not None for pair in interaction_pairs(metric) or ()
            ):
                raise StudyModelError("zero Sobol variance cannot have numeric effects")
            if sobol_design is None:
                raise StudyModelError("zero Sobol variance requires design provenance")
            width = sobol_design.plan.rows_per_sample
            if any(
                value != values[0]
                for value in (*values[::width], *values[width - 1 :: width])
            ):
                raise StudyModelError("Sobol base values differ for zero variance")
        requested = sobol_design is not None and sobol_design.plan.calc_second_order
        if requested != (interaction_pairs(metric) is not None):
            raise StudyModelError(
                "Sobol second-order results differ from the requested design"
            )
    warnings = _texts(settings.get("warnings"), "warnings")
    return SensitivityResult(
        run_id,
        artifact_id,
        _text(payload, "task"),
        _text(payload, "model"),
        method,
        parameters,
        sample_count,
        _positive_integer(settings.get("base_sample_count"), "base sample count"),
        _positive_integer(settings.get("bootstrap_resamples"), "bootstrap resamples"),
        _probability(settings.get("confidence_level"), "confidence level"),
        _text(settings, "salib_version"),
        seed,
        warnings,
        design,
        metric_values,
        metrics,
        morris_design,
        sobol_design,
        grouping,
    )


def _confirmation_result(
    payload: Mapping[str, object],
    run_id: str,
    artifact_id: str,
    evidence: MorrisPopulationConfirmationResult,
) -> SensitivityResult:
    return SensitivityResult(
        run_id=run_id,
        artifact_id=artifact_id,
        task=evidence.task_name,
        model=_text(payload, "model"),
        method=SensitivityMethod.MORRIS,
        parameter_names=evidence.parameter_names,
        sample_count=evidence.plan.evaluated_rows,
        base_sample_count=evidence.plan.screening.candidate_trajectories,
        bootstrap_resamples=None,
        confidence_level=evidence.confidence_level,
        salib_version=evidence.packages["SALib"],
        seed=evidence.root_seed,
        warnings=evidence.warnings,
        # Complete arrays live in the distinct typed confirmation evidence, as
        # replicated designs live in replication. No legacy indices are invented.
        design=(),
        metric_values=(),
        metrics=tuple(SensitivityMetric(name, ()) for name in evidence.metrics),
        grouping=evidence.grouping,
        confirmation=evidence,
    )


def _metric(
    name: str,
    value: object,
    parameters: tuple[str, ...],
    method: SensitivityMethod,
    grouping: SensitivityGrouping | None = None,
) -> SensitivityMetric:
    payload = _mapping(value, f"metric {name!r} indices")
    fields = {
        "first_order",
        "total_order",
        "first_order_confidence",
        "total_order_confidence",
        "morris_mean",
        "morris_mean_absolute",
        "morris_sigma",
        "morris_mean_absolute_confidence",
    }
    unavailable = payload.get("unavailable_reason")
    if "unavailable_reason" in payload:
        if method is not SensitivityMethod.SOBOL or unavailable != "zero_variance":
            raise StudyModelError("unknown Sobol metric unavailability reason")
        payload = {
            key: item for key, item in payload.items() if key != "unavailable_reason"
        }
    reason: Literal["zero_variance"] | None = (
        "zero_variance" if unavailable == "zero_variance" else None
    )
    if grouping is not None:
        if set(payload) != fields | {"grouped"} or any(
            _mapping(payload[field], field) for field in fields
        ):
            raise StudyModelError(
                "grouped results require empty per-parameter maps and "
                "distinct group effects"
            )
        return SensitivityMetric(
            name,
            (),
            grouped=_parse_grouped_metric(payload["grouped"], method, grouping),
            unavailable_reason=reason,
        )
    if set(payload) not in (fields, fields | {"second_order"}):
        raise StudyModelError(f"sensitivity metric {name!r} fields are malformed")
    maps = {field: _optional_number_map(payload[field], field) for field in fields}
    active = (
        (
            "first_order",
            "first_order_confidence",
            "total_order",
            "total_order_confidence",
        )
        if method is SensitivityMethod.SOBOL
        else (
            "morris_mean_absolute",
            "morris_mean_absolute_confidence",
            "morris_sigma",
            None,
        )
    )
    required_maps = (
        {
            "first_order",
            "first_order_confidence",
            "total_order",
            "total_order_confidence",
        }
        if method is SensitivityMethod.SOBOL
        else {
            "morris_mean",
            "morris_mean_absolute",
            "morris_sigma",
            "morris_mean_absolute_confidence",
        }
    )
    if any(set(maps[field]) != set(parameters) for field in required_maps):
        raise StudyModelError(f"sensitivity metric {name!r} parameters are malformed")
    if any(maps[field] for field in fields - required_maps):
        raise StudyModelError(f"sensitivity metric {name!r} mixes estimator methods")
    confidence_fields = {
        "first_order_confidence",
        "total_order_confidence",
        "morris_mean_absolute_confidence",
    }
    if any(
        value is not None and value < 0
        for field in confidence_fields
        for value in maps[field].values()
    ):
        raise StudyModelError("sensitivity confidence half-width cannot be negative")
    second_order = None
    if "second_order" in payload:
        if method is not SensitivityMethod.SOBOL:
            raise StudyModelError("Morris results cannot contain Sobol interactions")
        second_order = _parse_interactions(payload["second_order"], parameters)
    return SensitivityMetric(
        name,
        tuple(
            SensitivityIndex(
                parameter,
                maps[active[0]][parameter],
                maps[active[1]][parameter],
                maps[active[2]][parameter],
                None if active[3] is None else maps[active[3]][parameter],
            )
            for parameter in parameters
        ),
        second_order,
        unavailable_reason=reason,
    )


def _parse_interactions(
    value: object, parameters: tuple[str, ...]
) -> SobolInteractions:
    raw = _mapping(value, "Sobol interactions")
    if (
        set(raw) != {"schema", "pairs"}
        or raw.get("schema") != SOBOL_INTERACTIONS_SCHEMA
    ):
        raise StudyModelError("unsupported or malformed Sobol interactions")
    pairs = raw.get("pairs")
    expected = tuple(
        (left, right)
        for index, left in enumerate(parameters)
        for right in parameters[index + 1 :]
    )
    if (
        not isinstance(pairs, Sequence)
        or isinstance(pairs, str | bytes)
        or len(pairs) != len(expected)
    ):
        raise StudyModelError("Sobol pair count differs from parameter dimensions")
    values: list[SobolInteraction] = []
    for item, (left, right) in zip(pairs, expected, strict=True):
        pair = _mapping(item, "Sobol pair")
        if (
            set(pair)
            != {"parameter_a", "parameter_b", "estimate", "confidence_half_width"}
            or pair.get("parameter_a") != left
            or pair.get("parameter_b") != right
        ):
            raise StudyModelError(
                "Sobol pairs must be complete and in parameter column order"
            )
        estimate = _optional_number(pair.get("estimate"), "interaction estimate")
        width = _optional_number(
            pair.get("confidence_half_width"), "interaction half-width"
        )
        if width is not None and (width < 0 or estimate is None):
            raise StudyModelError("Sobol interaction half-width is inconsistent")
        values.append(SobolInteraction(left, right, estimate, width))
    return SobolInteractions(tuple(values))


def _parse_sobol_design(
    value: object,
    parameters: tuple[str, ...],
    design: tuple[tuple[float, ...], ...],
    metric_count: int,
    grouping: SensitivityGrouping | None = None,
) -> SobolDesignProvenance | GroupedSobolDesign:
    raw = _mapping(value, "Sobol design")
    if grouping is not None:
        return _parse_grouped_sobol_design(
            raw, parameters, design, metric_count, grouping
        )
    if (
        set(raw) != {"schema", "plan", "bounds", "parameter_groups", "row_roles"}
        or raw.get("schema") != SOBOL_DESIGN_SCHEMA
    ):
        raise StudyModelError("unsupported or malformed Sobol design provenance")
    plan_raw = _mapping(raw.get("plan"), "Sobol design plan")
    if set(plan_raw) != {field.name for field in fields(SobolDesignPlan)}:
        raise StudyModelError("Sobol design plan is malformed")
    enabled = plan_raw.get("calc_second_order")
    if not isinstance(enabled, bool):
        raise StudyModelError("Sobol calc_second_order must be boolean")
    count = _positive_integer(
        plan_raw.get("base_sample_count"), "Sobol base sample count"
    )
    plan = SobolDesignSettings(enabled).resolve(count, len(parameters), metric_count)
    numbers = {
        "physical_parameter_count": plan.physical_parameter_count,
        "effective_group_count": plan.effective_group_count,
        "rows_per_sample": plan.rows_per_sample,
        "evaluated_rows": plan.evaluated_rows,
        "retained_array_bytes": plan.retained_array_bytes,
    }
    if any(
        _positive_integer(plan_raw.get(name), name) != expected
        for name, expected in numbers.items()
    ):
        raise StudyModelError("Sobol design cost or dimensions are inconsistent")
    if _texts(raw.get("parameter_groups"), "Sobol parameter groups") != parameters:
        raise StudyModelError(
            "Sobol v1 requires independent parameters in column order"
        )
    bound_rows = _matrix(raw.get("bounds"), "Sobol bounds")
    if len(bound_rows) != len(parameters) or any(len(row) != 2 for row in bound_rows):
        raise StudyModelError("Sobol bounds differ from parameter dimensions")
    try:
        provenance = sobol_design_provenance(
            np.asarray(design, dtype=float),
            parameters,
            plan,
            tuple((row[0], row[1]) for row in bound_rows),
        )
    except ValueError as exc:
        raise StudyModelError(str(exc)) from exc
    roles = raw.get("row_roles")
    if (
        not isinstance(roles, Sequence)
        or isinstance(roles, str | bytes)
        or len(roles) != len(provenance.row_roles)
    ):
        raise StudyModelError("Sobol row roles differ from retained design")
    for item, expected_role in zip(roles, provenance.row_roles, strict=True):
        role = _mapping(item, "Sobol row role")
        base = role.get("base_sample")
        if (
            set(role) != {"base_sample", "matrix", "parameter"}
            or isinstance(base, bool)
            or not isinstance(base, int)
            or base != expected_role.base_sample
            or role.get("matrix") != expected_role.matrix
            or role.get("parameter") != expected_role.parameter
        ):
            raise StudyModelError("Sobol row role differs from hybrid design")
    return provenance


def _optional_number(value: object, context: str) -> float | None:
    return None if value is None else _number(value, context)


def _optional_number_map(value: object, context: str) -> dict[str, float | None]:
    return {
        name: _optional_number(number, context)
        for name, number in _mapping(value, context).items()
    }


def _parse_morris_design(
    value: object,
    parameters: tuple[str, ...],
    design: tuple[tuple[float, ...], ...],
    metric_count: int,
    grouping: SensitivityGrouping | None = None,
) -> MorrisDesignProvenance | GroupedMorrisDesign:
    raw = _mapping(value, "Morris design")
    if grouping is not None:
        return _parse_grouped_morris_design(
            raw, parameters, design, metric_count, grouping
        )
    if (
        set(raw) != {"schema", "plan", "bounds", "parameter_groups", "row_roles"}
        or raw.get("schema") != MORRIS_DESIGN_SCHEMA
    ):
        raise StudyModelError("unsupported or malformed Morris design provenance")
    plan_raw = _mapping(raw.get("plan"), "Morris design plan")
    if set(plan_raw) != {field.name for field in fields(MorrisDesignPlan)}:
        raise StudyModelError("Morris design plan is malformed")
    levels = _positive_integer(plan_raw.get("num_levels"), "Morris num_levels")
    candidates = _positive_integer(
        plan_raw.get("candidate_trajectories"), "Morris candidate trajectories"
    )
    optimal = plan_raw.get("optimal_trajectories")
    optimal_count = (
        None
        if optimal is None
        else _positive_integer(optimal, "Morris optimal trajectories")
    )
    local = plan_raw.get("local_optimization")
    if not isinstance(local, bool):
        raise StudyModelError("Morris local_optimization must be boolean")
    try:
        plan = MorrisDesignSettings(levels, optimal_count, local).resolve(
            candidates, len(parameters), metric_count
        )
    except ValueError as exc:
        raise StudyModelError(str(exc)) from exc
    expected_numbers = {
        "retained_trajectories": plan.retained_trajectories,
        "physical_parameter_count": plan.physical_parameter_count,
        "effective_group_count": plan.effective_group_count,
        "evaluated_rows": plan.evaluated_rows,
        "retained_array_bytes": plan.retained_array_bytes,
        "candidate_design_bytes": plan.candidate_design_bytes,
    }
    if any(
        _positive_integer(plan_raw.get(name), name) != number
        for name, number in expected_numbers.items()
    ):
        raise StudyModelError("Morris design cost or dimensions are inconsistent")
    combinations = plan_raw.get("selection_combinations")
    if combinations is not None:
        combinations = _positive_integer(combinations, "Morris selection combinations")
    if (
        plan_raw.get("optimization") != plan.optimization
        or combinations != plan.selection_combinations
    ):
        raise StudyModelError("Morris optimization differs from requested controls")
    groups = _texts(raw.get("parameter_groups"), "Morris parameter groups")
    if groups != parameters:
        raise StudyModelError(
            "Morris v1 requires one group per parameter in column order"
        )
    bound_rows = _matrix(raw.get("bounds"), "Morris bounds")
    if len(bound_rows) != len(parameters) or any(len(row) != 2 for row in bound_rows):
        raise StudyModelError("Morris bounds differ from parameter dimensions")
    bounds = tuple((row[0], row[1]) for row in bound_rows)
    try:
        provenance = morris_design_provenance(
            np.asarray(design, dtype=float), parameters, plan, bounds
        )
    except ValueError as exc:
        raise StudyModelError(str(exc)) from exc
    roles = raw.get("row_roles")
    if (
        not isinstance(roles, Sequence)
        or isinstance(roles, str | bytes)
        or len(roles) != len(provenance.row_roles)
    ):
        raise StudyModelError("Morris row roles differ from the retained design")
    for item, expected in zip(roles, provenance.row_roles, strict=True):
        role = _mapping(item, "Morris row role")
        if set(role) != {"trajectory", "step", "changed_parameter"}:
            raise StudyModelError("Morris row role is malformed")
        for name, number in (
            ("trajectory", expected.trajectory),
            ("step", expected.step),
        ):
            raw_number = role.get(name)
            if (
                isinstance(raw_number, bool)
                or not isinstance(raw_number, int)
                or raw_number != number
            ):
                raise StudyModelError("Morris row role differs from the design")
        if role.get("changed_parameter") != expected.changed_parameter:
            raise StudyModelError("Morris row role parameter differs from the design")
    return provenance


def _check_bootstrap_provenance(
    settings: Mapping[str, object], metrics: tuple[str, ...], seed: int | None
) -> None:
    if settings.get("interval_scope") != INTERVAL_SCOPE:
        raise StudyModelError("sensitivity intervals must be pointwise")
    if settings.get("bootstrap_stream_policy") != BOOTSTRAP_STREAM_POLICY:
        raise StudyModelError("unsupported sensitivity bootstrap stream policy")
    streams = settings.get("bootstrap_streams")
    if not isinstance(streams, Sequence) or isinstance(streams, str | bytes):
        raise StudyModelError("sensitivity bootstrap streams must be an array")
    expected = metrics if seed is not None else ()
    if len(streams) != len(expected):
        raise StudyModelError("sensitivity bootstrap streams differ from metrics")
    for index, (raw, metric) in enumerate(zip(streams, expected, strict=True)):
        stream = _mapping(raw, "bootstrap stream")
        if set(stream) != {"metric", "root_seed", "spawn_key", "bit_generator"}:
            raise StudyModelError("sensitivity bootstrap stream is malformed")
        root_seed = stream.get("root_seed")
        key = stream.get("spawn_key")
        if (
            stream.get("metric") != metric
            or isinstance(root_seed, bool)
            or not isinstance(root_seed, int)
            or root_seed != seed
            or stream.get("bit_generator") != "PCG64"
            or not isinstance(key, Sequence)
            or isinstance(key, str | bytes)
            or len(key) != 1
            or isinstance(key[0], bool)
            or not isinstance(key[0], int)
            or key[0] != index
        ):
            raise StudyModelError(
                "sensitivity bootstrap stream differs from its allocation"
            )
    if (
        _positive_integer(settings.get("bootstrap_resamples"), "bootstrap resamples")
        < 2
    ):
        raise StudyModelError("sensitivity bootstrap resamples must be at least two")


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyModelError(f"sensitivity {context} must be an object")
    return value


def _texts(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"sensitivity {context} must be an array")
    items = tuple(value)
    if not all(isinstance(item, str) and item for item in items):
        raise StudyModelError(f"sensitivity {context} must contain text")
    return items


def _numbers(value: object, context: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"sensitivity {context} must be an array")
    return tuple(_number(item, context) for item in value)


def _matrix(value: object, context: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"sensitivity {context} must be an array")
    return tuple(_numbers(row, context) for row in value)


def _number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StudyModelError(f"sensitivity {context} must contain numbers")
    number = float(value)
    if not math.isfinite(number):
        raise StudyModelError(f"sensitivity {context} must contain finite numbers")
    return number


def _positive_integer(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise StudyModelError(f"sensitivity {context} must be a positive integer")
    return value


def _probability(value: object, context: str) -> float:
    number = _number(value, context)
    if not 0.0 < number < 1.0:
        raise StudyModelError(f"sensitivity {context} must be between zero and one")
    return number


def _text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"sensitivity {key} must be non-empty text")
    return value


def metric_indices(
    metric: SensitivityMetric,
) -> tuple[SensitivityIndex | SensitivityGroupIndex, ...]:
    if isinstance(metric.grouped, GroupedSobolResult):
        return tuple(
            SensitivityGroupIndex(
                effect.group,
                effect.first_order,
                effect.first_order_half_width,
                effect.total_order,
                effect.total_order_half_width,
            )
            for effect in metric.grouped.effects
        )
    if isinstance(metric.grouped, GroupedMorrisResult):
        return tuple(
            SensitivityGroupIndex(
                effect.group,
                effect.mean_absolute,
                effect.mean_absolute_half_width,
                effect.sigma,
                None,
            )
            for effect in metric.grouped.effects
        )
    return metric.indices


def interaction_pairs(
    metric: SensitivityMetric,
) -> tuple[SobolInteraction | GroupInteraction, ...] | None:
    if isinstance(metric.grouped, GroupedSobolResult):
        return metric.grouped.second_order
    return metric.second_order.pairs if metric.second_order is not None else None


def _array(value: object, context: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"sensitivity {context} must be an array")
    return value


def _parse_grouping(value: object, parameters: tuple[str, ...]) -> SensitivityGrouping:
    raw = _mapping(value, "grouping")
    if (
        set(raw) != {"schema", "assumption", "groups", "parameter_groups"}
        or raw.get("schema") != GROUPING_SCHEMA
        or raw.get("assumption") != INDEPENDENT_INPUTS
    ):
        raise StudyModelError("unsupported or malformed independent-input grouping")
    groups: list[SensitivityGroup] = []
    try:
        for value in _array(raw.get("groups"), "groups"):
            group = _mapping(value, "group")
            if set(group) != {"name", "parameters"}:
                raise StudyModelError("sensitivity group fields are malformed")
            groups.append(
                SensitivityGroup(
                    _text(group, "name"),
                    _texts(group.get("parameters"), "group parameters"),
                )
            )
        grouping = resolve_sensitivity_groups(parameters, tuple(groups))
    except ValueError as error:
        raise StudyModelError(str(error)) from error
    if (
        grouping is None
        or _texts(raw.get("parameter_groups"), "parameter groups")
        != grouping.parameter_groups
    ):
        raise StudyModelError("grouping differs from the physical parameter columns")
    return grouping


def _half_width(
    raw: Mapping[str, object], key: str, estimate: float | None
) -> float | None:
    width = _optional_number(raw[key], key)
    if width is not None and (width < 0 or estimate is None):
        raise StudyModelError("group confidence half-width is inconsistent")
    return width


def _parse_grouped_metric(
    value: object, method: SensitivityMethod, grouping: SensitivityGrouping
) -> GroupedSobolResult | GroupedMorrisResult:
    raw = _mapping(value, "grouped indices")
    sobol = method is SensitivityMethod.SOBOL
    if set(raw) != (
        {"schema", "effects", "second_order"} if sobol else {"schema", "effects"}
    ) or raw.get("schema") != (
        GROUPED_SOBOL_SCHEMA if sobol else GROUPED_MORRIS_SCHEMA
    ):
        raise StudyModelError("grouped index fields or estimator schema are malformed")
    effects = _array(raw.get("effects"), "group effects")
    if len(effects) != len(grouping.groups):
        raise StudyModelError("group effects differ from group dimensions")
    sobol_effects: list[SobolGroupEffect] = []
    morris_effects: list[MorrisGroupEffect] = []
    for item, group in zip(effects, grouping.groups, strict=True):
        effect = _mapping(item, "group effect")
        names = (
            {
                "group",
                "first_order",
                "total_order",
                "first_order_half_width",
                "total_order_half_width",
            }
            if sobol
            else {"group", "mean", "mean_absolute", "sigma", "mean_absolute_half_width"}
        )
        if set(effect) != names or effect.get("group") != group.name:
            raise StudyModelError("group effects must follow declared group order")
        if sobol:
            first = _optional_number(effect["first_order"], "group first order")
            total = _optional_number(effect["total_order"], "group total order")
            sobol_effects.append(
                SobolGroupEffect(
                    group.name,
                    first,
                    total,
                    _half_width(effect, "first_order_half_width", first),
                    _half_width(effect, "total_order_half_width", total),
                )
            )
        else:
            mean = _optional_number(effect["mean"], "group mean")
            absolute = _optional_number(effect["mean_absolute"], "group mean absolute")
            sigma = _optional_number(effect["sigma"], "group sigma")
            if (absolute is not None and absolute < 0) or (
                sigma is not None and (sigma < 0 or len(group.parameters) > 1)
            ):
                raise StudyModelError(
                    "group Morris absolute effect or sigma is inconsistent"
                )
            morris_effects.append(
                MorrisGroupEffect(
                    group.name,
                    mean,
                    absolute,
                    sigma,
                    _half_width(effect, "mean_absolute_half_width", absolute),
                )
            )
    if not sobol:
        return GroupedMorrisResult(tuple(morris_effects))
    pairs_raw = raw["second_order"]
    pairs: list[GroupInteraction] | None = None
    if pairs_raw is not None:
        expected = tuple(
            (left, right)
            for index, left in enumerate(grouping.names)
            for right in grouping.names[index + 1 :]
        )
        entries = _array(pairs_raw, "group pairs")
        if len(entries) != len(expected):
            raise StudyModelError("group pair count differs from group dimensions")
        pairs = []
        for item, (left, right) in zip(entries, expected, strict=True):
            pair = _mapping(item, "group pair")
            if (
                set(pair) != {"group_a", "group_b", "estimate", "confidence_half_width"}
                or pair.get("group_a") != left
                or pair.get("group_b") != right
            ):
                raise StudyModelError(
                    "group pairs must be complete and in declared group order"
                )
            estimate = _optional_number(pair["estimate"], "group interaction")
            pairs.append(
                GroupInteraction(
                    left,
                    right,
                    estimate,
                    _half_width(pair, "confidence_half_width", estimate),
                )
            )
    return GroupedSobolResult(
        tuple(sobol_effects), None if pairs is None else tuple(pairs)
    )


def _grouped_design_bounds(
    raw: Mapping[str, object],
    schema: str,
    parameters: tuple[str, ...],
    grouping: SensitivityGrouping,
) -> tuple[tuple[float, float], ...]:
    if (
        set(raw) != {"schema", "plan", "bounds", "grouping", "row_roles"}
        or raw.get("schema") != schema
        or _parse_grouping(raw.get("grouping"), parameters) != grouping
    ):
        raise StudyModelError("unsupported or inconsistent grouped design provenance")
    bounds = _matrix(raw.get("bounds"), "grouped bounds")
    if len(bounds) != len(parameters) or any(len(row) != 2 for row in bounds):
        raise StudyModelError(
            "grouped bounds differ from physical parameter dimensions"
        )
    return tuple((row[0], row[1]) for row in bounds)


def _verify_grouped_design(
    raw: Mapping[str, object], expected: GroupedSobolDesign | GroupedMorrisDesign
) -> None:
    # JSON equality alone accepts booleans as integers; reject that ambiguity
    # before comparing the reconstructed geometry and plan with all metadata.
    plan = _mapping(raw.get("plan"), "grouped plan")
    for name in (
        "num_levels",
        "candidate_trajectories",
        "retained_trajectories",
        "candidate_design_bytes",
        "base_sample_count",
        "rows_per_sample",
        "optimal_trajectories",
        "selection_combinations",
        "physical_parameter_count",
        "effective_group_count",
        "evaluated_rows",
        "retained_array_bytes",
    ):
        if name in plan and plan[name] is not None:
            _positive_integer(plan[name], name)
    for item in _array(raw.get("row_roles"), "grouped row roles"):
        role = _mapping(item, "grouped row role")
        for key in (
            ("base_sample",)
            if isinstance(expected, GroupedSobolDesign)
            else ("trajectory", "step")
        ):
            number = role.get(key)
            if isinstance(number, bool) or not isinstance(number, int):
                raise StudyModelError("grouped row role positions must be integers")
    if json_ready(expected) != raw:
        raise StudyModelError(
            "grouped design cost, group membership or row roles are inconsistent"
        )


def _parse_grouped_sobol_design(
    raw: Mapping[str, object],
    parameters: tuple[str, ...],
    design: tuple[tuple[float, ...], ...],
    metric_count: int,
    grouping: SensitivityGrouping,
) -> GroupedSobolDesign:
    bounds = _grouped_design_bounds(
        raw, GROUPED_SOBOL_DESIGN_SCHEMA, parameters, grouping
    )
    plan_raw = _mapping(raw.get("plan"), "grouped Sobol plan")
    enabled = plan_raw.get("calc_second_order")
    if not isinstance(enabled, bool):
        raise StudyModelError("grouped Sobol calc_second_order must be boolean")
    count = _positive_integer(plan_raw.get("base_sample_count"), "base sample count")
    try:
        plan = SobolDesignSettings(enabled).resolve(
            count, len(parameters), metric_count, group_count=len(grouping.names)
        )
        expected = grouped_sobol_design(
            np.asarray(design, dtype=float), parameters, plan, bounds, grouping
        )
    except ValueError as error:
        raise StudyModelError(str(error)) from error
    _verify_grouped_design(raw, expected)
    return expected


def _parse_grouped_morris_design(
    raw: Mapping[str, object],
    parameters: tuple[str, ...],
    design: tuple[tuple[float, ...], ...],
    metric_count: int,
    grouping: SensitivityGrouping,
) -> GroupedMorrisDesign:
    bounds = _grouped_design_bounds(
        raw, GROUPED_MORRIS_DESIGN_SCHEMA, parameters, grouping
    )
    plan_raw = _mapping(raw.get("plan"), "grouped Morris plan")
    levels = _positive_integer(plan_raw.get("num_levels"), "num_levels")
    count = _positive_integer(
        plan_raw.get("candidate_trajectories"), "candidate trajectories"
    )
    optimal = plan_raw.get("optimal_trajectories")
    retained = (
        None if optimal is None else _positive_integer(optimal, "optimal trajectories")
    )
    local = plan_raw.get("local_optimization")
    if not isinstance(local, bool):
        raise StudyModelError("grouped Morris local_optimization must be boolean")
    try:
        plan = MorrisDesignSettings(levels, retained, local).resolve(
            count, len(parameters), metric_count, group_count=len(grouping.names)
        )
        expected = grouped_morris_design(
            np.asarray(design, dtype=float), parameters, plan, bounds, grouping
        )
    except ValueError as error:
        raise StudyModelError(str(error)) from error
    _verify_grouped_design(raw, expected)
    return expected


@dataclass(frozen=True, slots=True)
class ReplicatedSobolEvidence:
    """Keep scramble axes and individual estimates distinct from legacy rows."""

    plan: SobolReplicationPlan
    streams: tuple[SobolReplicateStream, ...]
    samples: tuple[tuple[tuple[float, ...], ...], ...]
    metric_values: tuple[tuple[str, tuple[tuple[float, ...], ...]], ...]
    designs: tuple[SobolDesignProvenance | GroupedSobolDesign, ...]
    metrics: tuple[tuple[str, ReplicatedSobolMetric], ...]
    workers: int = 1
    effective_workers: int = 1

    @property
    def summary(self) -> tuple[str, ...]:
        return (
            *self.plan.summary,
            f"Requested workers: {self.workers}; "
            f"effective workers: {self.effective_workers}.",
            "Mean of per-scramble index estimates; "
            "approximate pointwise Student-t intervals.",
            "Interval coverage was confirmed only on a bounded set of analytic models; "
            "general coverage remains unqualified.",
            "Intervals do not bound finite-base-size bias "
            "and do not provide simultaneous coverage.",
        )


def _parse_replicated_result(
    payload: Mapping[str, object], run_id: str, artifact_id: str
) -> SensitivityResult:
    result = _mapping(payload.get("result"), "replicated Sobol result")
    expected = {
        "schema",
        "task_name",
        "parameter_names",
        "grouping",
        "plan",
        "sample_count",
        "retained_array_bytes",
        "root_seed",
        "stream_policy",
        "streams",
        "confidence_level",
        "point_estimator",
        "interval_method",
        "interval_scope",
        "coverage_qualified",
        "degrees_of_freedom",
        "metrics",
        "samples",
        "metric_values",
        "designs",
        "run_metadata",
        "packages",
        "warnings",
    }
    if (
        set(result) != expected
        or any(
            result.get(name) != value
            for name, value in (
                ("schema", REPLICATED_SOBOL_SCHEMA),
                ("stream_policy", REPLICATE_STREAM_POLICY),
                ("point_estimator", REPLICATED_SOBOL_POINT_ESTIMATOR),
                ("interval_method", REPLICATED_SOBOL_INTERVAL_METHOD),
                ("interval_scope", "pointwise"),
                ("task_name", _text(payload, "task")),
            )
        )
        or result.get("coverage_qualified") is not False
    ):
        raise StudyModelError(
            "unsupported replicated Sobol schema, estimator or qualification"
        )
    parameters = _texts(result["parameter_names"], "parameter names")
    if not parameters or len(set(parameters)) != len(parameters):
        raise StudyModelError(
            "replicated Sobol parameters must be non-empty and unique"
        )
    grouping = (
        _parse_grouping(result["grouping"], parameters)
        if result["grouping"] is not None
        else None
    )
    labels = parameters if grouping is None else grouping.names
    raw_values = _mapping(result["metric_values"], "replicate metric arrays")
    if not raw_values:
        raise StudyModelError("replicated Sobol requires retained metrics")
    plan_raw = _mapping(result["plan"], "replication plan")
    if set(plan_raw) != {"per_replicate", "replicates"}:
        raise StudyModelError("replicated Sobol plan fields are malformed")
    per_raw = _mapping(plan_raw["per_replicate"], "per-scramble plan")
    if set(per_raw) != {field.name for field in fields(SobolDesignPlan)}:
        raise StudyModelError("replicated Sobol per-scramble plan is malformed")
    base = _positive_integer(per_raw["base_sample_count"], "base samples per scramble")
    count = _positive_integer(plan_raw["replicates"], "scramble count")
    try:
        ReplicatedSobolRequest(base, count)
    except ValueError as error:
        raise StudyModelError(str(error)) from error
    enabled = per_raw["calc_second_order"]
    if not isinstance(enabled, bool):
        raise StudyModelError("replicated Sobol interaction choice must be boolean")
    per = SobolDesignSettings(enabled).resolve(
        base, len(parameters), len(raw_values), group_count=len(labels)
    )
    for field in fields(SobolDesignPlan):
        if field.name != "calc_second_order":
            _positive_integer(per_raw[field.name], field.name)
    plan = SobolReplicationPlan(per, count)
    if per_raw != json_ready(per) or any(
        _positive_integer(result[name], name) != value
        for name, value in (
            ("sample_count", plan.evaluated_rows),
            ("retained_array_bytes", plan.retained_array_bytes),
            ("degrees_of_freedom", count - 1),
        )
    ):
        raise StudyModelError(
            "replicated Sobol costs or degrees of freedom are inconsistent"
        )
    seed = result["root_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise StudyModelError(
            "replicated Sobol root seed must be a nonnegative integer"
        )
    randomness = RandomnessSelection.from_json(
        _mapping(payload.get("randomness"), "randomness")
    )
    if randomness != RandomnessSelection(
        algorithm="SeedSequence", seed=seed, streams=(REPLICATE_STREAM_POLICY,)
    ):
        raise StudyModelError(
            "replicated Sobol seed or stream policy differs from Run provenance"
        )
    streams = _replicate_streams(seed, count)
    raw_streams = _array(result["streams"], "scramble streams")
    for item in raw_streams:
        stream = _mapping(item, "scramble stream")
        for name in ("replicate", "seed"):
            value = stream.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise StudyModelError(
                    "scramble stream positions and seeds must be nonnegative integers"
                )
        for value in _array(stream.get("spawn_key"), "spawn key"):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise StudyModelError(
                    "scramble spawn keys must contain nonnegative integers"
                )
    if list(raw_streams) != json_ready(streams):
        raise StudyModelError(
            "replicated Sobol scramble streams differ from captured root seed"
        )
    samples = tuple(
        _matrix(item, "scramble design")
        for item in _array(result["samples"], "scramble designs")
    )
    if len(samples) != count or any(
        len(design) != per.evaluated_rows
        or any(len(row) != len(parameters) for row in design)
        for design in samples
    ):
        raise StudyModelError("replicated Sobol design axes differ from the plan")
    values = tuple(
        (name, _matrix(value, "replicate metric values"))
        for name, value in raw_values.items()
    )
    if any(
        len(matrix) != count or any(len(row) != per.evaluated_rows for row in matrix)
        for _, matrix in values
    ):
        raise StudyModelError("replicated Sobol metric axes differ from the plan")
    raw_designs = _array(result["designs"], "scramble provenance")
    if len(raw_designs) != count:
        raise StudyModelError(
            "replicated Sobol must retain every scramble's provenance"
        )
    designs = tuple(
        _parse_sobol_design(raw, parameters, design, len(values), grouping)
        for raw, design in zip(raw_designs, samples, strict=True)
    )
    if any(
        design.plan != per or design.bounds != designs[0].bounds for design in designs
    ):
        raise StudyModelError("replicated Sobol scramble plans or bounds disagree")
    confidence = _probability(result["confidence_level"], "confidence level")
    critical = float(student_t.isf((1 - confidence) / 2, count - 1))
    if not math.isfinite(critical):
        raise StudyModelError("replicated Sobol Student-t critical value is nonfinite")
    raw_metrics = _mapping(result["metrics"], "replicated indices")
    if set(raw_metrics) != set(raw_values):
        raise StudyModelError("replicated Sobol indices differ from retained metrics")
    metrics = tuple(
        (
            name,
            _parse_replicated_metric(
                raw_metrics[name], labels, enabled, matrix, per, critical
            ),
        )
        for name, matrix in values
    )
    metadata = _mapping(result["run_metadata"], "run metadata")
    if (
        isinstance(metadata.get("seed"), bool)
        or metadata.get("seed") != seed
        or metadata.get("schema") != RUN_METADATA_SCHEMA
        or metadata.get("solver") not in {"scipy", "scipy-prepared", "native-lsoda"}
    ):
        raise StudyModelError(
            "replicated Sobol runtime identity differs from captured result"
        )
    packages = _mapping(result["packages"], "packages")
    for name in ("numpy", "scipy", "SALib"):
        _text(packages, name)
    workers = 1
    effective_workers = 1
    if "execution" in payload:
        execution = _mapping(payload["execution"], "replicate execution")
        if (
            set(execution)
            != {"schema", "requested_workers", "effective_workers", "dispatch"}
            or execution.get("schema") != "kinedym.sobol-replicate-execution/v1"
            or execution.get("dispatch") != "spawn-supervised/v1"
        ):
            raise StudyModelError("unsupported replicated Sobol execution identity")
        workers = _positive_integer(execution["requested_workers"], "requested workers")
        effective_workers = _positive_integer(
            execution["effective_workers"], "effective workers"
        )
        if workers < 2 or effective_workers != min(workers, count):
            raise StudyModelError("replicated Sobol worker counts are inconsistent")
    evidence = ReplicatedSobolEvidence(
        plan, streams, samples, values, designs, metrics, workers, effective_workers
    )
    return SensitivityResult(
        run_id,
        artifact_id,
        _text(payload, "task"),
        _text(payload, "model"),
        SensitivityMethod.SOBOL,
        parameters,
        plan.evaluated_rows,
        base,
        None,
        confidence,
        _text(packages, "SALib"),
        seed,
        _texts(result["warnings"], "warnings"),
        (),
        (),
        tuple(
            _replicated_metric_view(name, metric, labels, grouping)
            for name, metric in metrics
        ),
        grouping=grouping,
        replication=evidence,
    )


def _parse_replicated_metric(
    value: object,
    labels: tuple[str, ...],
    enabled: bool,
    values: tuple[tuple[float, ...], ...],
    plan: SobolDesignPlan,
    critical: float,
) -> ReplicatedSobolMetric:
    raw = _mapping(value, "replicated metric")
    fields = {"first_order", "total_order", "second_order"}
    if set(raw) not in (fields, fields | {"unavailable_reason"}):
        raise StudyModelError("replicated Sobol metric fields are malformed")
    vectors = tuple(_index_vector(np.asarray(row, dtype=float), plan) for row in values)
    unavailable = raw.get("unavailable_reason")
    if "unavailable_reason" in raw and (
        unavailable != "zero_variance" or all(vector is not None for vector in vectors)
    ):
        raise StudyModelError(
            "replicated Sobol unavailability does not match its design"
        )
    effects: list[dict[str, SobolReplicateEstimate]] = []
    for family, offset in (("first_order", 0), ("total_order", len(labels))):
        entries = _mapping(raw[family], family)
        if set(entries) != set(labels):
            raise StudyModelError(
                "replicated Sobol index labels differ from declared columns"
            )
        effects.append(
            {
                label: _parse_replicate_estimate(
                    entries[label],
                    tuple(
                        None if vector is None else float(vector[offset + i])
                        for vector in vectors
                    ),
                    critical,
                )
                for i, label in enumerate(labels)
            }
        )
    pairs = None
    if enabled:
        expected = tuple(
            (left, right) for i, left in enumerate(labels) for right in labels[i + 1 :]
        )
        pair_entries = _array(raw["second_order"], "replicated pairs")
        if len(pair_entries) != len(expected):
            raise StudyModelError(
                "replicated Sobol pair count differs from declared labels"
            )
        parsed: list[ReplicatedSobolInteraction] = []
        for i, (item, (left, right)) in enumerate(
            zip(pair_entries, expected, strict=True)
        ):
            pair = _mapping(item, "replicated pair")
            if (
                set(pair) != {"label_a", "label_b", "result"}
                or pair["label_a"] != left
                or pair["label_b"] != right
            ):
                raise StudyModelError(
                    "replicated Sobol pairs must follow declared label order"
                )
            estimates = tuple(
                None if vector is None else float(vector[2 * len(labels) + i])
                for vector in vectors
            )
            parsed.append(
                ReplicatedSobolInteraction(
                    left,
                    right,
                    _parse_replicate_estimate(pair["result"], estimates, critical),
                )
            )
        pairs = tuple(parsed)
    elif raw["second_order"] is not None:
        raise StudyModelError("replicated Sobol pairs were not requested")
    return ReplicatedSobolMetric(
        effects[0],
        effects[1],
        pairs,
        unavailable_reason="zero_variance" if unavailable == "zero_variance" else None,
    )


def _parse_replicate_estimate(
    value: object, expected: tuple[float | None, ...], critical: float
) -> SobolReplicateEstimate:
    raw = _mapping(value, "replicate estimate")
    if set(raw) != {
        "estimate",
        "standard_error",
        "confidence_half_width",
        "replicate_estimates",
    }:
        raise StudyModelError("replicated Sobol estimate fields are malformed")
    retained = tuple(
        _optional_number(item, "replicate index")
        for item in _array(raw["replicate_estimates"], "individual replicate estimates")
    )
    if len(retained) != len(expected) or any(
        (actual is None) != (wanted is None)
        or (
            actual is not None
            and wanted is not None
            and not math.isclose(actual, wanted, rel_tol=1e-12, abs_tol=1e-14)
        )
        for actual, wanted in zip(retained, expected, strict=True)
    ):
        raise StudyModelError(
            "replicated Sobol individual indices differ from retained metric rows"
        )
    numbers = np.asarray([item for item in retained if item is not None], dtype=float)
    mean = float(np.mean(numbers)) if len(numbers) == len(retained) else None
    se = (
        float(np.std(numbers, ddof=1) / math.sqrt(len(numbers)))
        if mean is not None
        else None
    )
    width = None if se is None else critical * se
    estimate = _optional_number(raw["estimate"], "estimate")
    standard_error = _optional_number(raw["standard_error"], "standard_error")
    half_width = _optional_number(raw["confidence_half_width"], "confidence_half_width")
    if (standard_error is not None and standard_error < 0) or (
        half_width is not None and half_width < 0
    ):
        raise StudyModelError(
            "replicated Sobol errors and half-widths cannot be negative"
        )
    for actual, expected_number in (
        (estimate, mean),
        (standard_error, se),
        (half_width, width),
    ):
        if (actual is None) != (expected_number is None) or (
            actual is not None
            and expected_number is not None
            and not math.isclose(actual, expected_number, rel_tol=1e-12, abs_tol=1e-14)
        ):
            raise StudyModelError(
                "replicated Sobol aggregate or Student-t interval is inconsistent"
            )
    return SobolReplicateEstimate(estimate, standard_error, half_width, retained)


def _replicated_metric_view(
    name: str,
    metric: ReplicatedSobolMetric,
    labels: tuple[str, ...],
    grouping: SensitivityGrouping | None,
) -> SensitivityMetric:
    if grouping is not None:
        return SensitivityMetric(
            name,
            (),
            grouped=GroupedSobolResult(
                tuple(
                    SobolGroupEffect(
                        label,
                        metric.first_order[label].estimate,
                        metric.total_order[label].estimate,
                        metric.first_order[label].confidence_half_width,
                        metric.total_order[label].confidence_half_width,
                    )
                    for label in labels
                ),
                None
                if metric.second_order is None
                else tuple(
                    GroupInteraction(
                        pair.label_a,
                        pair.label_b,
                        pair.result.estimate,
                        pair.result.confidence_half_width,
                    )
                    for pair in metric.second_order
                ),
            ),
        )
    return SensitivityMetric(
        name,
        tuple(
            SensitivityIndex(
                label,
                metric.first_order[label].estimate,
                metric.first_order[label].confidence_half_width,
                metric.total_order[label].estimate,
                metric.total_order[label].confidence_half_width,
            )
            for label in labels
        ),
        None
        if metric.second_order is None
        else SobolInteractions(
            tuple(
                SobolInteraction(
                    pair.label_a,
                    pair.label_b,
                    pair.result.estimate,
                    pair.result.confidence_half_width,
                )
                for pair in metric.second_order
            )
        ),
    )
