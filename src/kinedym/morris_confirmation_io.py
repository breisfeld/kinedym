"""Validate Morris confirmation evidence without trusting its derived summaries.

Reading evidence never solves the model or executes serialized solver options.
Arrays, geometry, stream identities, costs and interval arithmetic are checked
before a typed result is returned. Package versions remain retained provenance;
viewing an old result does not require the current sampler to reproduce it.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.special import stdtrit

from kinedym.forward_analysis import _confirmation_metadata, confirmation_values
from kinedym.morris_confirmation import (
    MORRIS_CONFIRMATION_ESTIMATOR,
    MORRIS_CONFIRMATION_INTERVAL,
    MORRIS_CONFIRMATION_SCHEMA,
    MORRIS_CONFIRMATION_STREAM_POLICY,
    MorrisCandidateGeometry,
    MorrisConfirmationPlan,
    MorrisConfirmedEffect,
    MorrisEvaluatedDesign,
    MorrisObservedScreenError,
    MorrisPopulationConfirmationRequest,
    MorrisPopulationConfirmationResult,
    MorrisPopulationEstimate,
    _design,
    _streams,
)
from kinedym.provenance import RUN_METADATA_SCHEMA, RunMetadata, RunSolver, json_ready
from kinedym.sensitivity_groups import (
    SensitivityGroup,
    SensitivityGrouping,
    resolve_sensitivity_groups,
)
from kinedym.sensitivity_options import MorrisDesignPlan, MorrisDesignSettings
from kinedym.study_artifacts import ArtifactPublicationService
from kinedym.study_models import (
    AnalysisKind,
    ConfigurationValue,
    RunState,
    StudyModelError,
)
from kinedym.study_repository import StudyRepository
from kinedym.study_snapshot import RandomnessSelection

type JsonValue = (
    bool | int | float | str | list[JsonValue] | dict[str, JsonValue] | None
)

_RESULT_FIELDS = {
    "schema",
    "point_estimator",
    "interval_method",
    "interval_scope",
    "target",
    "screen_error_target",
    "coverage_qualified",
    "task_name",
    "parameter_names",
    "grouping",
    "plan",
    "sample_count",
    "retained_array_bytes",
    "root_seed",
    "screen_seed",
    "stream_policy",
    "streams",
    "confidence_level",
    "degrees_of_freedom",
    "candidate_samples",
    "normalized_candidate_samples",
    "candidate_design",
    "selected_positions",
    "screen",
    "confirmation",
    "metrics",
    "run_metadata",
    "packages",
    "warnings",
}


def _mapping(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyModelError(f"{context} must be an object with text keys")
    return dict(value)


def _fields(value: object, expected: set[str], context: str) -> dict[str, object]:
    result = _mapping(value, context)
    if set(result) != expected:
        raise StudyModelError(f"{context} has missing or unsupported fields")
    return result


def _list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise StudyModelError(f"{context} must be an array")
    return list(value)


def _text(value: object, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"{context} must be nonempty text")
    return value


def _texts(value: object, context: str) -> tuple[str, ...]:
    return tuple(_text(item, context) for item in _list(value, context))


def _integer(value: object, context: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise StudyModelError(f"{context} must be an integer >= {minimum}")
    return value


def _number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise StudyModelError(f"{context} must be finite numerical data")
    try:
        result = float(value)
    except OverflowError as error:
        raise StudyModelError(f"{context} is not representable") from error
    if not math.isfinite(result):
        raise StudyModelError(f"{context} must be finite numerical data")
    return result


def _json(value: object) -> JsonValue:
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return _number(value, "JSON number")
    if isinstance(value, list):
        return [_json(item) for item in value]
    return {key: _json(item) for key, item in _mapping(value, "JSON object").items()}


def _equal(actual: object, expected: object, context: str) -> None:
    """Strict schema equality: bools and floats cannot impersonate integer fields."""
    wanted = _json(expected)
    if wanted is None:
        valid = actual is None
    elif isinstance(wanted, bool):
        valid = isinstance(actual, bool) and actual is wanted
    elif isinstance(wanted, int):
        valid = _integer(actual, context, minimum=min(0, wanted)) == wanted
    elif isinstance(wanted, float):
        valid = _number(actual, context) == wanted
    elif isinstance(wanted, str):
        valid = isinstance(actual, str) and actual == wanted
    elif isinstance(wanted, list):
        values = _list(actual, context)
        valid = len(values) == len(wanted)
        if valid:
            for item, reference in zip(values, wanted, strict=True):
                _equal(item, reference, context)
    else:
        raw = _mapping(actual, context)
        valid = set(raw) == set(wanted)
        if valid:
            for key, reference in wanted.items():
                _equal(raw[key], reference, context)
    if not valid:
        raise StudyModelError(f"{context} disagrees with retained evidence")


def _flatten(value: object, shape: tuple[int, ...], context: str) -> list[float]:
    if not shape:
        return [_number(value, context)]
    values = _list(value, context)
    if len(values) != shape[0]:
        raise StudyModelError(f"{context} axes disagree with the plan")
    result: list[float] = []
    for item in values:
        result.extend(_flatten(item, shape[1:], context))
    return result


def _array(value: object, shape: tuple[int, ...], context: str) -> NDArray[np.float64]:
    return np.asarray(_flatten(value, shape, context), dtype=np.float64).reshape(shape)


def _close(
    actual: NDArray[np.float64],
    expected: NDArray[np.float64],
    context: str,
    *,
    scale: float | None = None,
) -> None:
    if not np.all(np.isfinite(expected)) or (
        scale is not None and not math.isfinite(scale)
    ):
        raise StudyModelError(f"{context} arithmetic is nonfinite")
    magnitude = float(np.max(np.abs(expected))) if scale is None else scale
    allowance = max(
        float(np.nextafter(0.0, 1.0)) * 8, 64 * np.finfo(float).eps * magnitude
    )
    if actual.shape != expected.shape or not np.allclose(
        actual, expected, rtol=64 * np.finfo(float).eps, atol=allowance
    ):
        raise StudyModelError(f"{context} disagrees with raw geometry or arithmetic")


def _scalar(actual: object, expected: float, context: str, scale: float) -> float:
    observed = _number(actual, context)
    _close(np.asarray([observed]), np.asarray([expected]), context, scale=scale)
    return observed


def _grouping(value: object, names: tuple[str, ...]) -> SensitivityGrouping | None:
    if value is None:
        return None
    raw = _mapping(value, "Morris grouping")
    groups = []
    for item in _list(raw.get("groups"), "Morris groups"):
        group = _fields(item, {"name", "parameters"}, "Morris group")
        groups.append(
            SensitivityGroup(
                _text(group["name"], "group name"),
                _texts(group["parameters"], "group members"),
            )
        )
    grouping = resolve_sensitivity_groups(names, tuple(groups))
    if grouping is None:
        raise StudyModelError("explicit Morris grouping is empty")
    _equal(value, json_ready(grouping), "Morris grouping")
    return grouping


def _plan(
    value: object, names: tuple[str, ...], metric_names: tuple[str, ...], groups: int
) -> MorrisConfirmationPlan:
    raw = _fields(
        value,
        {"screening", "per_confirmation_batch", "batches", "metric_count"},
        "Morris confirmation plan",
    )
    screen = _mapping(raw["screening"], "screening plan")
    per = _mapping(raw["per_confirmation_batch"], "confirmation batch plan")
    levels = _integer(screen.get("num_levels"), "grid levels", 2)
    optimized = screen.get("optimal_trajectories")
    optimal = (
        None if optimized is None else _integer(optimized, "retained trajectories", 2)
    )
    local = screen.get("local_optimization")
    if not isinstance(local, bool):
        raise StudyModelError("Morris optimization choice must be boolean")
    settings = MorrisDesignSettings(levels, optimal, local)
    screening = settings.resolve(
        _integer(screen.get("candidate_trajectories"), "candidates", 1),
        len(names),
        len(metric_names),
        group_count=groups,
    )
    request = MorrisPopulationConfirmationRequest(
        _integer(per.get("candidate_trajectories"), "confirmation trajectories", 1),
        _integer(raw["batches"], "confirmation batches", 2),
    )
    batch = MorrisDesignSettings(num_levels=levels).resolve(
        request.trajectories_per_batch,
        len(names),
        len(metric_names),
        group_count=groups,
    )
    plan = MorrisConfirmationPlan(screening, batch, request.batches, len(metric_names))
    _equal(value, json_ready(plan), "Morris confirmation plan and costs")
    return plan


def _read_design(
    value: object,
    names: tuple[str, ...],
    labels: tuple[str, ...],
    metrics: tuple[str, ...],
    plan: MorrisDesignPlan,
    bounds: tuple[tuple[float, float], ...],
    grouping: SensitivityGrouping | None,
) -> MorrisEvaluatedDesign:
    raw = _fields(
        value,
        {"samples", "metric_values", "effects", "design"},
        "evaluated Morris design",
    )
    samples = _array(
        raw["samples"], (plan.evaluated_rows, len(names)), "Morris physical design"
    )
    design = _design(samples, names, plan, bounds, grouping)
    _equal(raw["design"], json_ready(design), "Morris row provenance")
    outputs = _fields(raw["metric_values"], set(metrics), "Morris metric values")
    effects = _fields(raw["effects"], set(metrics), "Morris retained effects")
    values: dict[str, NDArray[np.float64]] = {}
    retained: dict[str, NDArray[np.float64]] = {}
    width, delta = len(labels) + 1, plan.num_levels / (2 * (plan.num_levels - 1))
    normalized = (samples - np.asarray(bounds)[:, 0]) / (
        np.asarray(bounds)[:, 1] - np.asarray(bounds)[:, 0]
    )
    membership = (
        tuple((index,) for index in range(len(names)))
        if grouping is None
        else tuple(
            tuple(names.index(member) for member in group.parameters)
            for group in grouping.groups
        )
    )
    for metric in metrics:
        values[metric] = _array(
            outputs[metric], (plan.evaluated_rows,), "Morris responses"
        )
        expected = np.empty((plan.retained_trajectories, len(labels)), dtype=float)
        for trajectory in range(plan.retained_trajectories):
            start = trajectory * width
            seen: set[int] = set()
            for step in range(1, width):
                changed = tuple(
                    int(i)
                    for i in np.flatnonzero(
                        normalized[start + step] != normalized[start + step - 1]
                    )
                )
                owners = [
                    index
                    for index, members in enumerate(membership)
                    if set(members) == set(changed)
                ]
                if len(owners) != 1 or owners[0] in seen:
                    raise StudyModelError(
                        "Morris rows do not move each complete group once"
                    )
                group = owners[0]
                seen.add(group)
                expected[trajectory, group] = (
                    abs(
                        float(values[metric][start + step])
                        - float(values[metric][start + step - 1])
                    )
                    / delta
                )
        retained[metric] = _array(
            effects[metric], expected.shape, "Morris retained effects"
        )
        _close(retained[metric], expected, "Morris elementary effects")
    return MorrisEvaluatedDesign(samples, values, retained, design)


def _mean(values: NDArray[np.float64]) -> float:
    scale = float(np.max(np.abs(values)))
    return (
        0.0
        if scale == 0
        else math.fsum(float(value) / scale for value in values) / len(values) * scale
    )


def _read_effect(
    value: object,
    screen: NDArray[np.float64],
    batches: tuple[NDArray[np.float64], ...],
    group: int,
    critical: float,
) -> MorrisConfirmedEffect:
    raw = _fields(
        value,
        {"screen_mean_absolute", "population", "observed_screen_error"},
        "confirmed Morris effect",
    )
    population = _fields(
        raw["population"],
        {
            "estimate",
            "standard_error",
            "confidence_half_width",
            "lower",
            "upper",
            "batch_estimates",
        },
        "Morris population interval",
    )
    points = np.asarray([_mean(batch[:, group]) for batch in batches], dtype=float)
    scale = max(
        float(np.max(np.abs(screen[:, group]))),
        *(float(np.max(np.abs(batch[:, group]))) for batch in batches),
    )
    captured = _array(
        population["batch_estimates"], (len(batches),), "Morris batch means"
    )
    _close(captured, points, "Morris batch means", scale=scale)
    point_scale = float(np.max(np.abs(points)))
    mean = _mean(points)
    scaled_mean = (
        0.0
        if point_scale == 0
        else math.fsum(float(point) / point_scale for point in points) / len(points)
    )
    se = (
        0.0
        if point_scale == 0
        else math.sqrt(
            math.fsum(
                (float(point) / point_scale - scaled_mean) ** 2 for point in points
            )
            / ((len(points) - 1) * len(points))
        )
        * point_scale
    )
    observed = _scalar(
        raw["screen_mean_absolute"],
        _mean(screen[:, group]),
        "Morris screen statistic",
        scale,
    )
    estimate = _scalar(
        population["estimate"], mean, "Morris population estimate", scale
    )
    error = _scalar(population["standard_error"], se, "Morris standard error", scale)
    # Independent reductions can differ by a few ulps for nearly constant
    # effects. Check SE against raw batches first, then the retained arithmetic
    # using that validated SE: extreme confidence amplifies those ulps.
    half_width = critical * error
    width = _scalar(
        population["confidence_half_width"], half_width, "Morris half-width", scale
    )
    if error < 0 or width < 0:
        raise StudyModelError("Morris errors and half-widths cannot be negative")
    lower = _scalar(
        population["lower"], estimate - width, "Morris interval lower", scale
    )
    upper = _scalar(
        population["upper"], estimate + width, "Morris interval upper", scale
    )
    if lower > upper:
        raise StudyModelError("Morris interval bounds are reversed")
    conditional = _fields(
        raw["observed_screen_error"],
        {"estimate", "lower", "upper"},
        "observed Morris screening error",
    )
    # Check the serialized translation itself, including its floating endpoints.
    difference = MorrisObservedScreenError(
        _scalar(
            conditional["estimate"],
            observed - estimate,
            "observed screening error",
            scale,
        ),
        _scalar(conditional["lower"], observed - upper, "screening error lower", scale),
        _scalar(conditional["upper"], observed - lower, "screening error upper", scale),
    )
    if difference.lower > difference.upper:
        raise StudyModelError("Morris screening-error bounds are reversed")
    return MorrisConfirmedEffect(
        observed,
        MorrisPopulationEstimate(
            estimate,
            error,
            width,
            lower,
            upper,
            tuple(float(point) for point in captured),
        ),
        difference,
    )


def _metadata(value: object, seed: int, packages: dict[str, str]) -> RunMetadata:
    raw = _fields(
        value,
        {
            "schema",
            "model_sha256",
            "solver",
            "integrator",
            "solver_options",
            "package_versions",
            "seed",
        },
        "Morris runtime metadata",
    )
    if (
        raw["schema"] != RUN_METADATA_SCHEMA
        or _integer(raw["seed"], "runtime seed") != seed
    ):
        raise StudyModelError("Morris runtime identity differs from the result")
    digest = _text(raw["model_sha256"], "model hash")
    if re.fullmatch("[0-9a-f]{64}", digest) is None:
        raise StudyModelError("Morris model identity is not a SHA256")
    solver = _text(raw["solver"], "Morris solver")
    if solver not in {"scipy", "scipy-prepared", "native-lsoda"}:
        raise StudyModelError("unsupported Morris runtime solver")
    versions = {
        name: _text(version, "package version")
        for name, version in _mapping(
            raw["package_versions"], "runtime package versions"
        ).items()
    }
    if any(versions.get(name) != version for name, version in packages.items()):
        raise StudyModelError(
            "Morris package provenance disagrees with runtime metadata"
        )
    options = tuple(
        (name, _json(option))
        for name, option in _mapping(
            raw["solver_options"], "retained solver options"
        ).items()
    )
    return RunMetadata(
        digest,
        cast(RunSolver, solver),
        _text(raw["integrator"], "integrator"),
        options,
        tuple(versions.items()),
        seed,
    )


def read_morris_confirmation(
    value: object, *, metric_names: tuple[str, ...] | None = None
) -> MorrisPopulationConfirmationResult:
    """Read a direct engine payload; group/metric order is retained explicitly."""
    try:
        return _read_result(value, metric_names=metric_names)
    except (ValueError, OverflowError, IndexError, KeyError) as error:
        if isinstance(error, StudyModelError):
            raise
        raise StudyModelError(
            f"invalid Morris confirmation evidence: {error}"
        ) from error


def _read_result(
    value: object, *, metric_names: tuple[str, ...] | None
) -> MorrisPopulationConfirmationResult:
    raw = _fields(value, _RESULT_FIELDS, "Morris confirmation result")
    for name, expected in (
        ("schema", MORRIS_CONFIRMATION_SCHEMA),
        ("point_estimator", MORRIS_CONFIRMATION_ESTIMATOR),
        ("interval_method", MORRIS_CONFIRMATION_INTERVAL),
        ("stream_policy", MORRIS_CONFIRMATION_STREAM_POLICY),
        ("interval_scope", "pointwise"),
        ("target", "finite-grid-population-mean-absolute-elementary-effect"),
        ("screen_error_target", "error-of-this-observed-screen"),
        ("coverage_qualified", False),
    ):
        _equal(raw[name], expected, name)
    names = _texts(raw["parameter_names"], "Morris parameters")
    if not names or len(set(names)) != len(names):
        raise StudyModelError("Morris parameters must be nonempty and unique")
    grouping = _grouping(raw["grouping"], names)
    labels = names if grouping is None else grouping.names
    metric_raw = _mapping(raw["metrics"], "Morris summaries")
    metrics = tuple(metric_raw) if metric_names is None else metric_names
    if (
        not metrics
        or len(set(metrics)) != len(metrics)
        or set(metrics) != set(metric_raw)
    ):
        raise StudyModelError("Morris metric order disagrees with retained summaries")
    for name in metrics:
        _text(name, "Morris metric name")
    plan = _plan(raw["plan"], names, metrics, len(labels))
    _equal(raw["sample_count"], plan.evaluated_rows, "Morris evaluation cost")
    _equal(
        raw["retained_array_bytes"], plan.retained_array_bytes, "Morris storage cost"
    )
    _equal(raw["degrees_of_freedom"], plan.batches - 1, "Morris degrees of freedom")
    seed = _integer(raw["root_seed"], "Morris root seed")
    _equal(raw["screen_seed"], seed, "Morris screen seed")
    confirmations = _list(raw["confirmation"], "Morris confirmation batches")
    if len(confirmations) != plan.batches:
        raise StudyModelError("Morris confirmation is missing a complete batch")
    streams = _streams(seed, plan.batches)
    _equal(raw["streams"], json_ready(streams), "Morris confirmation streams")
    confidence = _number(raw["confidence_level"], "Morris confidence")
    if not 0 < confidence < 1:
        raise StudyModelError("Morris confidence must be strictly between zero and one")
    critical = -float(stdtrit(plan.batches - 1, (1 - confidence) / 2))
    if not math.isfinite(critical):
        raise StudyModelError("Morris Student-t critical value is nonfinite")
    geometry = _mapping(raw["candidate_design"], "Morris candidate geometry")
    limits = _array(geometry.get("bounds"), (len(names), 2), "Morris physical bounds")
    bounds = tuple((float(row[0]), float(row[1])) for row in limits)
    if any(
        lower >= upper or not math.isfinite(upper - lower) for lower, upper in bounds
    ):
        raise StudyModelError("Morris bounds require finite positive widths")
    rows = plan.screening.candidate_trajectories * (len(labels) + 1)
    candidates = _array(
        raw["candidate_samples"], (rows, len(names)), "Morris physical candidates"
    )
    normalized = _array(
        raw["normalized_candidate_samples"],
        candidates.shape,
        "Morris optimizer coordinates",
    )
    _close(
        candidates,
        normalized * (limits[:, 1] - limits[:, 0]) + limits[:, 0],
        "Morris coordinate transformation",
    )
    if np.any(normalized < 0) or np.any(normalized > 1):
        raise StudyModelError("Morris optimizer coordinates exceed the unit cube")
    random_plan = MorrisDesignSettings(num_levels=plan.screening.num_levels).resolve(
        plan.screening.candidate_trajectories,
        len(names),
        len(metrics),
        group_count=len(labels),
    )
    validated = _design(candidates, names, random_plan, bounds, grouping)
    candidate_design = MorrisCandidateGeometry(
        plan.screening.num_levels,
        plan.screening.candidate_trajectories,
        rows,
        names,
        bounds,
        grouping,
        validated.row_roles,
    )
    _equal(
        geometry, json_ready(candidate_design), "Morris generated candidate provenance"
    )
    positions = tuple(
        _integer(item, "Morris selected position")
        for item in _list(raw["selected_positions"], "Morris selected positions")
    )
    if len(positions) != plan.screening.retained_trajectories or any(
        index >= plan.screening.candidate_trajectories for index in positions
    ):
        raise StudyModelError("Morris selected positions disagree with the screen plan")
    if plan.screening.optimization == "none" and positions != tuple(
        range(plan.screening.candidate_trajectories)
    ):
        raise StudyModelError("unselected Morris screen changed candidate order")
    screen = _read_design(
        raw["screen"], names, labels, metrics, plan.screening, bounds, grouping
    )
    chosen = candidates.reshape(-1, len(labels) + 1, len(names))[
        list(positions)
    ].reshape(-1, len(names))
    if not np.array_equal(screen.samples, chosen):
        raise StudyModelError(
            "Morris selected design does not match retained positions"
        )
    confirmation = tuple(
        _read_design(
            item, names, labels, metrics, plan.per_confirmation_batch, bounds, grouping
        )
        for item in confirmations
    )
    summaries: dict[str, dict[str, MorrisConfirmedEffect]] = {}
    for name in metrics:
        effects = _fields(metric_raw[name], set(labels), "Morris effect labels")
        summaries[name] = {
            label: _read_effect(
                effects[label],
                screen.effects[name],
                tuple(batch.effects[name] for batch in confirmation),
                index,
                critical,
            )
            for index, label in enumerate(labels)
        }
    packages = {
        name: _text(version, "Morris package version")
        for name, version in _mapping(raw["packages"], "Morris packages").items()
    }
    if set(packages) != {"numpy", "scipy", "SALib"}:
        raise StudyModelError("Morris package provenance is incomplete")
    metadata = _metadata(raw["run_metadata"], seed, packages)
    return MorrisPopulationConfirmationResult(
        _text(raw["task_name"], "Morris task name"),
        names,
        grouping,
        plan,
        seed,
        streams,
        confidence,
        candidates,
        normalized,
        candidate_design,
        positions,
        screen,
        confirmation,
        summaries,
        metadata,
        packages,
        _texts(raw["warnings"], "Morris warnings"),
    )


def parse_morris_confirmation_result(
    payload: Mapping[str, object], run_id: str
) -> MorrisPopulationConfirmationResult:
    """Read a tracked result envelope, retaining the authored metric order."""
    raw = _fields(
        {name: value for name, value in payload.items() if name != "preflight"},
        {
            "schema",
            "run_id",
            "kind",
            "task",
            "model",
            "failed_member_policy",
            "retention_policy",
            "randomness",
            "result",
            "metric_names",
        },
        "tracked Morris result",
    )
    for name, expected in (
        ("schema", "kinedym.study-forward-result/v1"),
        ("run_id", run_id),
        ("kind", "sensitivity"),
        ("failed_member_policy", "fail_run"),
        ("retention_policy", "morris_confirmation_designs_metrics_and_effects"),
    ):
        _equal(raw[name], expected, name)
    _text(raw["model"], "Morris model name")
    result = read_morris_confirmation(
        raw["result"], metric_names=_texts(raw["metric_names"], "Morris metric order")
    )
    _equal(raw["task"], result.task_name, "Morris task identity")
    randomness = RandomnessSelection.from_json(
        _mapping(raw["randomness"], "Morris Run randomness")
    )
    if randomness != RandomnessSelection(
        "SeedSequence", result.root_seed, (MORRIS_CONFIRMATION_STREAM_POLICY,)
    ):
        raise StudyModelError("Morris root streams disagree with Run provenance")
    return result


def load_morris_confirmation(
    study_root: str | Path, run_id: str
) -> MorrisPopulationConfirmationResult:
    """Load a completed Study result after verifying immutable inputs and output.

    Captured budgets, estimator identity, metric order, costs and randomness
    must also match the evidence. Mutable model/configuration files are unused.
    """
    with StudyRepository.open(study_root) as repository:
        run = repository.get_run(run_id)
        if run is None or run.state is not RunState.COMPLETED:
            raise StudyModelError("Morris confirmation requires a completed Run")
        publication = ArtifactPublicationService(repository)
        manifest = publication.verify_published(run_id)
        captured = publication.inspect_inputs(run_id).configuration
        artifacts = tuple(
            item
            for item in manifest.artifacts
            if item.role == "result" and item.media_type == "application/json"
        )
        if len(artifacts) != 1:
            raise StudyModelError(
                "Morris confirmation requires exactly one result artifact"
            )
        value: object = json.loads(
            (repository.root / artifacts[0].path).read_text(encoding="utf-8")
        )
        payload = _mapping(value, "tracked Morris result")
        result = parse_morris_confirmation_result(payload, run_id)
        if (
            captured.task.kind is not AnalysisKind.SENSITIVITY
            or captured.task.name != result.task_name
            or captured.task.model != payload["model"]
        ):
            raise StudyModelError("Morris task differs from frozen inputs")
        _equal(
            payload["randomness"],
            captured.randomness.to_json(),
            "captured Morris randomness",
        )
        required = (
            confirmation_values(
                MorrisPopulationConfirmationRequest(
                    result.plan.per_confirmation_batch.candidate_trajectories,
                    result.plan.batches,
                )
            )
            + _confirmation_metadata(result.plan, tuple(result.metrics))
            + (ConfigurationValue("confidence_level", result.confidence_level),)
        )
        saved = {item.name: item for item in captured.values}
        for item in required:
            if item.name not in saved:
                raise StudyModelError("frozen Morris confirmation setting is missing")
            _equal(
                saved[item.name].to_json(),
                item.to_json(),
                "frozen Morris confirmation setting",
            )
        return result
