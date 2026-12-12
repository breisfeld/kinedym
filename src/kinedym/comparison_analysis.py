"""Unit conversion, alignment and summary measures for two-Run comparisons.

Nothing here reinterprets uncertainty. Interpolation is opt-in and never
extrapolates. It runs separately on each continuous segment of the variant,
split at the scheduled discontinuity times the solver itself stops at, and it
is refused when a discontinuity's time depends on the solution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import ks_2samp

from kinedym.backends.scipy import scheduled_discontinuity_times
from kinedym.compiler import build_program_ir, resolve_document
from kinedym.ir import ExpressionIR, ModelIR
from kinedym.lexer.scanner import lex
from kinedym.parser.parser import parse_tokens
from kinedym.source import SourceFile
from kinedym.study_artifacts import ArtifactPublicationService
from kinedym.study_repository import StudyRepository
from kinedym.study_snapshot import InputRole
from kinedym.units import UnitError, default_unit_system

# Built-ins whose value can jump at times unknown before solving
# (see kinedym.math_builtins). floor/ceil are harmless on static values.
ALWAYS_UNTIMED_FUNCTIONS = frozenset(
    {"previous_output", "normal_random", "uniform_random"}
)
STATIC_ONLY_FUNCTIONS = frozenset({"floor", "ceil"})
_COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!="})
# Shared time points must agree to this relative tolerance after conversion.
_GRID_RTOL = 1e-12


class Alignment(StrEnum):
    NATIVE = "native"
    LINEAR = "linear"
    PCHIP = "pchip"


@dataclass(frozen=True, slots=True)
class UnitConversion:
    """``target = scale * source + offset``, as reported by the unit system."""

    source: str
    target: str
    scale: float
    offset: float

    def apply(self, values: Sequence[float]) -> tuple[float, ...]:
        return tuple(self.scale * value + self.offset for value in values)

    def describe(self) -> str:
        offset = "" if self.offset == 0 else f" + {self.offset:g}"
        return f"{self.source} → {self.target} (scale {self.scale:g}{offset})"


def unit_conversion(source: str | None, target: str | None) -> UnitConversion | None:
    """Return a conversion for compatible units, or None when identical.

    Raises ``UnitError`` when either unit is undeclared or they are incompatible.
    """
    if source == target:
        return None
    if source is None or target is None:
        raise UnitError(f"cannot convert between {source!r} and {target!r}")
    units = default_unit_system()
    if not units.compatible(source, target):
        raise UnitError(f"cannot convert from {source!r} to {target!r}")
    scale, offset = units.conversion_parameters(source, target)
    return UnitConversion(source, target, scale, offset)


@dataclass(frozen=True, slots=True)
class TrajectoryMeasures:
    """Peak and AUC use each Run's own points; differences use aligned points."""

    baseline_peak: float
    baseline_peak_time: float
    variant_peak: float
    variant_peak_time: float
    baseline_auc: float
    variant_auc: float
    aligned_points: int
    max_abs_difference: float | None
    max_rel_difference: float | None
    # Baseline points inside the variant's range left out because the
    # variant's interval around them spans (or the point lies on) a jump.
    skipped_points: int = 0


@dataclass(frozen=True, slots=True)
class DistributionMeasures:
    baseline_quantiles: tuple[float, float, float]
    variant_quantiles: tuple[float, float, float]
    ks_statistic: float

    @property
    def quantile_differences(self) -> tuple[float, float, float]:
        first, second = self.baseline_quantiles, self.variant_quantiles
        return (second[0] - first[0], second[1] - first[1], second[2] - first[2])


QUANTILE_LEVELS = (0.05, 0.5, 0.95)


def same_grid(first: Sequence[float], second: Sequence[float]) -> bool:
    return len(first) == len(second) and bool(
        np.allclose(first, second, rtol=_GRID_RTOL, atol=0.0)
    )


def aligned_variant(
    baseline_times: Sequence[float],
    variant_times: Sequence[float],
    variant_values: Sequence[float],
    alignment: Alignment,
    breaks: Sequence[float] = (),
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return baseline indices, variant values there, and skipped points.

    Shared grids need no interpolation. Otherwise each continuous segment of
    the variant, split at ``breaks``, is interpolated on its own, and only
    baseline points inside a segment's own extent are used.
    """
    base = np.asarray(baseline_times, dtype=float)
    empty = np.empty(0, dtype=int), np.empty(0), 0
    if same_grid(baseline_times, variant_times):
        return np.arange(base.size), np.asarray(variant_values, dtype=float), 0
    times = np.asarray(variant_times, dtype=float)
    values = np.asarray(variant_values, dtype=float)
    if alignment is Alignment.NATIVE or times.size < 2:
        return empty
    candidates = np.flatnonzero((base >= times[0]) & (base <= times[-1]))
    cuts = np.asarray(
        sorted(time for time in breaks if times[0] < time < times[-1]), dtype=float
    )
    # A point recorded exactly at a jump holds the post-jump value, so it
    # starts the next segment.
    segment_of_point = np.searchsorted(cuts, times, side="right")
    indices: list[np.ndarray] = []
    aligned: list[np.ndarray] = []
    for segment in np.unique(segment_of_point):
        members = segment_of_point == segment
        seg_t, seg_y = times[members], values[members]
        if seg_t.size < 2:
            continue
        inside = candidates[
            (base[candidates] >= seg_t[0]) & (base[candidates] <= seg_t[-1])
        ]
        if breaks:
            on_break = np.isclose(
                base[inside][:, None],
                np.asarray(breaks, dtype=float)[None, :],
                rtol=_GRID_RTOL,
                atol=0.0,
            ).any(axis=1)
            inside = inside[~on_break]
        if inside.size == 0:
            continue
        if alignment is Alignment.LINEAR:
            interpolated = np.interp(base[inside], seg_t, seg_y)
        else:
            interpolated = PchipInterpolator(seg_t, seg_y, extrapolate=False)(
                base[inside]
            )
        indices.append(inside)
        aligned.append(np.asarray(interpolated, dtype=float))
    if not indices:
        return np.empty(0, dtype=int), np.empty(0), int(candidates.size)
    used = np.concatenate(indices)
    return used, np.concatenate(aligned), int(candidates.size - used.size)


def trajectory_measures(
    baseline_times: Sequence[float],
    baseline_values: Sequence[float],
    variant_times: Sequence[float],
    variant_values: Sequence[float],
    alignment: Alignment,
    breaks: Sequence[float] = (),
) -> TrajectoryMeasures:
    base_t = np.asarray(baseline_times, dtype=float)
    base_y = np.asarray(baseline_values, dtype=float)
    var_t = np.asarray(variant_times, dtype=float)
    var_y = np.asarray(variant_values, dtype=float)
    indices, aligned, skipped = aligned_variant(
        baseline_times, variant_times, variant_values, alignment, breaks
    )
    if indices.size:
        differences = np.abs(aligned - base_y[indices])
        scale = np.abs(base_y[indices])
        nonzero = scale > 0
        max_abs: float | None = float(differences.max())
        max_rel: float | None = (
            float((differences[nonzero] / scale[nonzero]).max())
            if nonzero.any()
            else None
        )
    else:
        max_abs = max_rel = None
    first, second = int(np.argmax(base_y)), int(np.argmax(var_y))
    return TrajectoryMeasures(
        float(base_y[first]),
        float(base_t[first]),
        float(var_y[second]),
        float(var_t[second]),
        float(np.trapezoid(base_y, base_t)),
        float(np.trapezoid(var_y, var_t)),
        int(indices.size),
        max_abs,
        max_rel,
        skipped,
    )


def distribution_measures(
    baseline: Sequence[float], variant: Sequence[float]
) -> DistributionMeasures:
    first = np.asarray(baseline, dtype=float)
    second = np.asarray(variant, dtype=float)
    return DistributionMeasures(
        _quantiles(first),
        _quantiles(second),
        float(ks_2samp(first, second).statistic),
    )


def _quantiles(values: np.ndarray) -> tuple[float, float, float]:
    low, middle, high = np.quantile(values, QUANTILE_LEVELS)
    return float(low), float(middle), float(high)


@dataclass(frozen=True, slots=True)
class DiscontinuityProfile:
    """Where a model can jump: exact scheduled times, plus untimed causes."""

    times: tuple[float, ...]
    untimed: tuple[str, ...]
    # The unit of ``times``: the model's clock, independent of any result.
    time_unit: str | None = None

    def times_in(self, unit: str) -> tuple[float, ...]:
        """Express the jump times in another time unit, such as a baseline's."""
        conversion = unit_conversion(self.time_unit, unit)
        return self.times if conversion is None else conversion.apply(self.times)


def model_discontinuities(model: ModelIR, horizon: float) -> DiscontinuityProfile:
    """Classify a model's non-smooth behaviour for interpolation decisions.

    Scheduled doses, infusion windows and forcing calls have times the solver
    computes in advance. Root events, discrete updates, random draws and
    non-smooth expressions of time or state do not.
    """
    untimed: set[str] = set()
    if model.root_events:
        untimed.add("root events")
    if model.discrete_system is not None:
        untimed.add("discrete updates")
    static = _static_names(model)
    for expression in _solve_time_expressions(model):
        _scan(expression.to_json(), static, untimed)
    try:
        times = scheduled_discontinuity_times(model, horizon)
    except (ValueError, KeyError, TypeError, ArithmeticError):
        untimed.add("event or forcing times that depend on the solution")
        times = ()
    return DiscontinuityProfile(times, tuple(sorted(untimed)), model.time_unit)


def run_discontinuity_profile(
    root: str | Path,
    run_id: str,
    model_name: str,
    horizon: float,
    horizon_unit: str | None = None,
) -> DiscontinuityProfile:
    """Profile a Run's frozen model; an unreadable model is untimed.

    ``horizon`` is converted from ``horizon_unit`` (for example a result's time
    unit) into the model's own clock before jump times are computed.
    """
    try:
        with StudyRepository.open(root) as repository:
            inputs = ArtifactPublicationService(repository).inspect_inputs(run_id)
            source = next(
                item
                for item in inputs.manifest.files
                if item.role is InputRole.MODEL_SOURCE
            )
            text = inputs.read_file(repository.root, source).decode("utf-8")
        scanned = lex(SourceFile(source.logical_path, text))
        parsed = None if scanned.value is None else parse_tokens(scanned.value)
        if parsed is not None and parsed.value is not None:
            resolved = resolve_document(parsed.value, Path(source.logical_path).parent)
            program = build_program_ir(resolved)
        else:
            program = None
        models = (
            () if program is None or program.value is None else (program.value.models)
        )
        model = next(item for item in models if item.name == model_name)
    except (OSError, ValueError, StopIteration, RuntimeError):
        return DiscontinuityProfile((), ("model could not be analysed",))
    if horizon_unit is not None:
        try:
            conversion = unit_conversion(horizon_unit, model.time_unit)
        except UnitError:
            return DiscontinuityProfile(
                (), ("a clock that cannot be converted to the model's",)
            )
        if conversion is not None:
            (horizon,) = conversion.apply((horizon,))
    return model_discontinuities(model, horizon)


def _solve_time_expressions(model: ModelIR) -> tuple[ExpressionIR, ...]:
    """Expressions evaluated while integrating or reporting outputs."""
    return (
        *(derived.expression for derived in model.derived_values),
        *(term for equation in model.equations for term in equation.terms),
        *(expression for output in model.outputs for expression in output.expressions),
    )


def _static_names(model: ModelIR) -> frozenset[str]:
    """Parameters, and derived values built only from them, never change."""
    static = {parameter.name for parameter in model.parameters}
    changed = True
    while changed:
        changed = False
        for derived in model.derived_values:
            if (
                derived.name not in static
                and _names(derived.expression.to_json()) <= static
            ):
                static.add(derived.name)
                changed = True
    return frozenset(static)


def _names(node: object) -> set[str]:
    if isinstance(node, Mapping):
        found: set[str] = set()
        parts = node.get("parts")
        if node.get("kind") == "name" and isinstance(parts, list):
            found.add(".".join(str(part) for part in parts))
        for value in node.values():
            found |= _names(value)
        return found
    if isinstance(node, list | tuple):
        return set().union(*(_names(value) for value in node)) if node else set()
    return set()


def _scan(node: object, static: frozenset[str], untimed: set[str]) -> None:
    if isinstance(node, Mapping):
        kind = node.get("kind")
        name = node.get("name")
        varying = not _names(node) <= static
        if kind == "function_call" and isinstance(name, str):
            if name in ALWAYS_UNTIMED_FUNCTIONS:
                untimed.add(f"function {name}()")
            elif name in STATIC_ONLY_FUNCTIONS and varying:
                untimed.add(f"{name}() of a changing quantity")
        if kind == "binary_op" and node.get("operator") in _COMPARISONS and varying:
            untimed.add("comparisons of changing quantities")
        for value in node.values():
            _scan(value, static, untimed)
    elif isinstance(node, list | tuple):
        for value in node:
            _scan(value, static, untimed)
