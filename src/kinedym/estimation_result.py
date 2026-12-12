"""Strict GUI-independent estimation-result models and readers."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from kinedym.estimation_execution import ESTIMATION_STUDY_RESULT_SCHEMA
from kinedym.estimation_qualification import (
    EventOccupancyEvidence,
    InferenceQualification,
)
from kinedym.hierarchical import (
    check_estimation_result_schema,
    check_estimation_samples_schema,
)
from kinedym.run_detail import IntegrityState, RunDetail
from kinedym.study_models import StudyArtifact, StudyModelError

_POSTERIOR_PREFIXES = (
    "population/",
    "omega/",
    "nodes/",
    "noise_by_output/",
    "noise_proportional_by_output/",
)
_POSTERIOR_NAMES = frozenset({"noise", "noise_proportional"})


@dataclass(frozen=True, slots=True)
class PosteriorColumn:
    name: str
    values: tuple[tuple[float, ...], ...]

    @property
    def chain_count(self) -> int:
        return len(self.values)

    @property
    def draw_count(self) -> int:
        return len(self.values[0])


@dataclass(frozen=True, slots=True)
class EstimationHealth:
    status: str
    reasons: tuple[str, ...]
    metrics: tuple[tuple[str, float | None], ...]


@dataclass(frozen=True, slots=True)
class PrecisionDecision:
    draws_per_chain: int
    qualified: bool
    failures: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EstimationResult:
    run_id: str
    summary_artifact_id: str
    samples_artifact_id: str
    checkpoint_artifact_id: str
    task: str
    model: str
    sampler: str
    inference_qualified: bool | None
    quality_status: str
    quality_warnings: tuple[str, ...]
    columns: tuple[PosteriorColumn, ...]
    health: EstimationHealth | None = None
    precision_checkpoints: tuple[PrecisionDecision, ...] = ()
    precision_draw_cap: int | None = None
    event_occupancy_evidence: EventOccupancyEvidence | None = None
    precision_stop_reason: (
        Literal["fixed_budget", "precision_met", "draw_cap"] | None
    ) = None

    @property
    def execution_ok(self) -> Literal[True]:
        return True

    @property
    def inference_qualification(self) -> InferenceQualification:
        return InferenceQualification.from_flag(self.inference_qualified)

    @property
    def qualification_label(self) -> str:
        return self.inference_qualification.label

    @property
    def chain_count(self) -> int:
        return self.columns[0].chain_count

    @property
    def draw_count(self) -> int:
        return self.columns[0].draw_count


class EstimationResultService:
    """Load estimation evidence only from a fully verified publication."""

    def load(
        self, study_root: str | Path, detail: RunDetail
    ) -> EstimationResult | None:
        if detail.integrity is not IntegrityState.VERIFIED:
            return None
        summary = _one_artifact(detail, "result", "application/json")
        samples = _one_artifact(detail, "posterior-samples", "application/x-npz")
        checkpoint = _one_artifact(
            detail, "checkpoint-nonportable", "application/x-npz"
        )
        root = Path(study_root)
        payload = _read_object(root / summary.path)
        columns = _read_samples(root / samples.path)
        return parse_estimation_result(
            payload,
            detail.run.run_id,
            summary.artifact_id,
            samples.artifact_id,
            checkpoint.artifact_id,
            columns,
        )


def parse_estimation_result(
    payload: Mapping[str, object],
    run_id: str,
    summary_artifact_id: str,
    samples_artifact_id: str,
    checkpoint_artifact_id: str,
    columns: tuple[PosteriorColumn, ...],
) -> EstimationResult:
    expected = {
        "schema",
        "run_id",
        "task",
        "model",
        "execution_ok",
        "inference_qualified",
        "result",
    }
    if (
        set(payload) != expected
        or payload.get("schema") != ESTIMATION_STUDY_RESULT_SCHEMA
    ):
        raise StudyModelError("unsupported or malformed estimation result")
    if _text(payload, "run_id") != run_id:
        raise StudyModelError("estimation result belongs to another Run")
    if payload.get("execution_ok") is not True:
        raise StudyModelError("estimation result does not record successful execution")
    qualified = payload.get("inference_qualified")
    if qualified is not None and not isinstance(qualified, bool):
        raise StudyModelError(
            "estimation inference qualification must be boolean or null"
        )
    result = _mapping(payload.get("result"), "engine result")
    try:
        check_estimation_result_schema(result)
    except ValueError as error:
        raise StudyModelError(str(error)) from error
    quality = _mapping(result.get("quality"), "quality")
    warnings = quality.get("warnings")
    if not isinstance(warnings, list) or not all(
        isinstance(item, str) for item in warnings
    ):
        raise StudyModelError("estimation quality warnings must be an array of text")
    if not columns:
        raise StudyModelError("estimation samples contain no posterior arrays")
    health = _read_health(result)
    effective_warnings = tuple(warnings)
    if qualified is True and not _supports_qualification(health, columns):
        # Old engines could mark missing convergence diagnostics as a warning
        # and still persist True. Preserve that artifact; correct its present
        # interpretation in the shared GUI/report reader.
        qualified = False
        effective_warnings += (
            "The recorded inference_qualified=true claim is unsupported by the "
            "saved convergence evidence; inference is not qualified. "
            "The original result artifact is unchanged.",
        )
    decisions, draw_cap, stop_reason = _read_precision(result)
    return EstimationResult(
        run_id,
        summary_artifact_id,
        samples_artifact_id,
        checkpoint_artifact_id,
        _text(payload, "task"),
        _text(payload, "model"),
        _text(result, "sampler"),
        qualified,
        _text(quality, "status"),
        effective_warnings,
        columns,
        health,
        precision_checkpoints=decisions,
        precision_draw_cap=draw_cap,
        precision_stop_reason=stop_reason,
        event_occupancy_evidence=_read_root_occupancy(result, columns[0]),
    )


def _supports_qualification(
    health: EstimationHealth | None, columns: tuple[PosteriorColumn, ...]
) -> bool:
    if (
        health is None
        or health.status not in {"pass", "warning"}
        or columns[0].chain_count < 2
        or columns[0].draw_count < 4
    ):
        return False
    metrics = dict(health.metrics)
    for name, threshold_name, maximum in (
        ("max_r_hat", "r_hat_threshold", True),
        ("min_bulk_ess", "ess_threshold", False),
        ("min_tail_ess", "tail_ess_threshold", False),
        ("max_mcse_sd_ratio", "mcse_sd_ratio_threshold", True),
    ):
        value, threshold = metrics.get(name), metrics.get(threshold_name)
        if value is None or threshold is None or threshold <= 0:
            return False
        if (maximum and value > threshold) or (not maximum and value < threshold):
            return False
    divergences = metrics.get("divergences")
    return divergences is None or divergences == 0


def _text_array(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise StudyModelError(f"{context} must be an array of text")
    return tuple(value)


def _read_health(result: Mapping[str, object]) -> EstimationHealth | None:
    diagnostics = _mapping(result.get("diagnostics", {}), "diagnostics")
    raw = diagnostics.get("health")
    if raw is None:
        return None
    health = _mapping(raw, "health")
    metrics: list[tuple[str, float | None]] = []
    for name in (
        "max_r_hat",
        "min_bulk_ess",
        "min_tail_ess",
        "max_mcse_sd_ratio",
        "divergences",
        "max_tree_depth_saturations",
        "r_hat_threshold",
        "ess_threshold",
        "tail_ess_threshold",
        "mcse_sd_ratio_threshold",
    ):
        value = health.get(
            name, health.get("ess_threshold") if name == "tail_ess_threshold" else None
        )
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise StudyModelError(f"health {name} must be finite or null")
        metrics.append((name, None if value is None else float(value)))
    return EstimationHealth(
        _text(health, "status"),
        _text_array(health.get("reasons"), "health reasons"),
        tuple(metrics),
    )


def _read_precision(
    result: Mapping[str, object],
) -> tuple[
    tuple[PrecisionDecision, ...],
    int | None,
    Literal["fixed_budget", "precision_met", "draw_cap"] | None,
]:
    stats = _mapping(result.get("sampler_stats", {}), "sampler statistics")
    raw = stats.get("precision_checkpoints", [])
    if not isinstance(raw, list):
        raise StudyModelError("precision checkpoints must be an array")
    decisions: list[PrecisionDecision] = []
    for item in raw:
        record = _mapping(item, "precision checkpoint")
        draws = record.get("draws_per_chain")
        qualified = record.get("qualified")
        if (
            isinstance(draws, bool)
            or not isinstance(draws, int)
            or draws < 0
            or not isinstance(qualified, bool)
        ):
            raise StudyModelError("invalid precision checkpoint decision")
        decisions.append(
            PrecisionDecision(
                draws,
                qualified,
                _text_array(record.get("failures", []), "precision failures"),
            )
        )
    cap = stats.get("precision_draw_cap")
    if cap is not None and (
        isinstance(cap, bool) or not isinstance(cap, int) or cap < 1
    ):
        raise StudyModelError("invalid precision draw cap")
    stop = stats.get("precision_stop_reason")
    match stop:
        case None | "fixed_budget" | "precision_met" | "draw_cap":
            return tuple(decisions), cap, stop
    raise StudyModelError("invalid precision stop reason")


def _read_root_occupancy(
    result: Mapping[str, object], column: PosteriorColumn
) -> EventOccupancyEvidence | None:
    diagnostics = _mapping(result.get("diagnostics", {}), "diagnostics")
    raw = diagnostics.get("event_occupancy_evidence")
    if raw is None:
        return None
    evidence = _mapping(raw, "root event occupancy")
    status = evidence.get("status")
    if status != "observed" and status != "unsampled" and status != "unavailable":
        raise StudyModelError("invalid root event occupancy status")

    def count(value: object, maximum: int) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= maximum
        ):
            raise StudyModelError("root event count is outside its declared range")
        return value

    groups = _text_array(evidence.get("group_labels"), "root evidence groups")
    if len(groups) != len(set(groups)):
        raise StudyModelError("root event evidence has repeated group labels")
    chains = count(evidence.get("chain_count"), column.chain_count)
    if chains != column.chain_count:
        raise StudyModelError("root event evidence differs from retained chains")
    draws = evidence.get("draw_indices")
    if not isinstance(draws, list):
        raise StudyModelError("root event draw indices must be an array")
    indices = tuple(count(draw, column.draw_count - 1) for draw in draws)
    if indices != tuple(sorted(set(indices))):
        raise StudyModelError("root event draw indices must be unique and increasing")
    expected_count = chains * len(indices) * len(groups)
    trajectories = count(evidence.get("trajectory_count"), expected_count)
    counts = {
        event: count(value, trajectories)
        for event, value in _mapping(evidence.get("counts"), "root counts").items()
    }
    by_group = {
        group: {
            event: count(value, chains * len(indices))
            for event, value in _mapping(group_counts, "group root counts").items()
        }
        for group, group_counts in _mapping(evidence.get("by_group"), "groups").items()
    }
    reason = evidence.get("reason")
    if status == "observed":
        if (
            reason is not None
            or not counts
            or not trajectories
            or trajectories != expected_count
            or set(by_group) != set(groups)
            or any(
                set(group_counts) != set(counts) for group_counts in by_group.values()
            )
            or any(
                sum(by_group[group][event] for group in groups) != value
                for event, value in counts.items()
            )
        ):
            raise StudyModelError("inconsistent measured root event occupancy")
    elif not isinstance(reason, str) or not reason or counts or by_group:
        raise StudyModelError("missing root event evidence requires a reason")
    return EventOccupancyEvidence(
        status, indices, chains, groups, trajectories, counts, reason, by_group
    )


def _one_artifact(detail: RunDetail, role: str, media_type: str) -> StudyArtifact:
    matches = tuple(
        item.artifact
        for item in detail.artifacts
        if item.integrity is IntegrityState.VERIFIED
        and item.artifact.role == role
        and item.artifact.media_type == media_type
    )
    if len(matches) != 1:
        raise StudyModelError(f"estimation Run must have exactly one {role} artifact")
    return matches[0]


def _read_samples(path: Path) -> tuple[PosteriorColumn, ...]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            check_estimation_samples_schema(archive)
            columns = tuple(
                _posterior_column(name, np.asarray(archive[name]))
                for name in sorted(archive.files)
                if name in _POSTERIOR_NAMES or name.startswith(_POSTERIOR_PREFIXES)
            )
    except ValueError as error:
        raise StudyModelError(str(error)) from error
    dimensions = {(column.chain_count, column.draw_count) for column in columns}
    if len(dimensions) > 1:
        raise StudyModelError(
            "posterior arrays have incompatible chain/draw dimensions"
        )
    return columns


def _posterior_column(
    name: str, values: np.ndarray[tuple[int, ...], np.dtype[np.generic]]
) -> PosteriorColumn:
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise StudyModelError(
            f"posterior array {name!r} must have chain/draw dimensions"
        )
    rows: list[tuple[float, ...]] = []
    for row in values:
        converted = tuple(float(value) for value in row)
        if not all(math.isfinite(value) for value in converted):
            raise StudyModelError(
                f"posterior array {name!r} contains non-finite values"
            )
        rows.append(converted)
    return PosteriorColumn(name, tuple(rows))


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyModelError(f"estimation {context} must be an object")
    return value


def _text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"estimation result {key} must be non-empty text")
    return value


def _read_object(path: Path) -> Mapping[str, object]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    return _mapping(value, path.name)
