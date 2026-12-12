"""The PK-metric function library.

A `metrics { }` block in any task (`scenario`, `montecarlo`, `sensitivity`,
`ensemble`) may name one of these whole-curve summary functions:
``name = auc(conc)``. Each is a pure reduction over a sampled ``TimeSeries``;
adding one (``cmin``, ``mrt``, ``cavg``, ``auc_last``, ...) is a single
`METRIC_FUNCTIONS` entry, with no parser/checker/enum changes.

This module is numpy-only (no SciPy backend import) so the checker can
import `METRIC_FUNCTION_NAMES` to validate a `metrics { }` block without
pulling the solver in. `kinedym.analysis_metrics` re-exports the dataclasses
and helpers for backward compatibility and adds the expression-evaluation
layer on top.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from kinedym.units import Unit, UnitSystem

__all__ = [
    "METRIC_FUNCTIONS",
    "METRIC_FUNCTION_NAMES",
    "MetricFunction",
    "PKMetricSummary",
    "TerminalRegression",
    "TimeSeries",
    "metric_result_unit",
    "summarize_pk_series",
    "terminal_elimination_rate_constant",
]


@dataclass(frozen=True, slots=True)
class TimeSeries:
    name: str
    times: np.ndarray
    values: np.ndarray
    # At a reset, values contains the state after the action and pre_values
    # contains its left limit. At smooth samples the two values agree.
    pre_values: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class TerminalRegression:
    rate_constant: float
    r_squared: float


@dataclass(frozen=True, slots=True)
class PKMetricSummary:
    name: str
    expression_label: str
    cmax: float
    tmax: float
    auc: float
    elimination_rate_constant: float | None
    elimination_rate_r_squared: float | None
    half_life: float | None
    clearance: float | None

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "expression_label": self.expression_label,
            "cmax": self.cmax,
            "tmax": self.tmax,
            "auc": self.auc,
            "elimination_rate_constant": self.elimination_rate_constant,
            "elimination_rate_r_squared": self.elimination_rate_r_squared,
            "half_life": self.half_life,
            "clearance": self.clearance,
        }


def _finite_samples(series: TimeSeries) -> tuple[np.ndarray, np.ndarray]:
    """Validate a complete sampled curve before a PK reduction."""
    if len(series.times) != len(series.values):
        msg = "times and values must have the same length"
        raise ValueError(msg)
    if len(series.times) < 2:
        msg = "a PK metric requires at least two time points"
        raise ValueError(msg)
    if not np.all(np.isfinite(series.times)) or np.any(np.diff(series.times) <= 0):
        raise ValueError("PK metric times must be finite and strictly increasing")
    if not np.all(np.isfinite(series.values)):
        raise ValueError("PK metric values must be finite")
    if series.pre_values is not None and (
        series.pre_values.shape != series.values.shape
        or not np.all(np.isfinite(series.pre_values))
    ):
        raise ValueError("PK metric left limits must match the finite samples")
    return (
        np.asarray(series.times, dtype=float),
        np.asarray(series.values, dtype=float),
    )


def terminal_elimination_rate_constant(
    times: np.ndarray,
    values: np.ndarray,
    *,
    terminal_points: int = 3,
    after_index: int = 0,
) -> TerminalRegression | None:
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if times.shape != values.shape or times.ndim != 1:
        raise ValueError(
            "terminal times and values must be matching one-dimensional arrays"
        )
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("terminal times must be finite and strictly increasing")
    if not np.all(np.isfinite(values)):
        raise ValueError("terminal values must be finite")
    if not isinstance(terminal_points, int) or terminal_points < 2:
        raise ValueError("terminal_points must be an integer >= 2")
    positive = np.asarray(values, dtype=float) > 0
    after_peak = np.arange(len(values)) >= after_index
    candidate_indexes = np.flatnonzero(positive & after_peak)
    if len(candidate_indexes) < 2:
        return None
    selected = candidate_indexes[-max(2, terminal_points) :]
    selected_times = np.asarray(times[selected], dtype=float)
    selected_logs = np.log(np.asarray(values[selected], dtype=float))
    if len(np.unique(selected_times)) < 2:
        return None
    if np.ptp(selected_logs) <= 1e-12:
        return None
    slope, intercept = np.polyfit(selected_times, selected_logs, 1)
    kel = -float(slope)
    if kel <= 0:
        return None
    predicted = slope * selected_times + intercept
    residuals = selected_logs - predicted
    ss_residual = float(np.sum(residuals**2))
    ss_total = float(np.sum((selected_logs - np.mean(selected_logs)) ** 2))
    r_squared = 1.0 if ss_total == 0.0 else 1.0 - ss_residual / ss_total
    if not math.isfinite(kel) or not math.isfinite(r_squared) or r_squared < 0.9:
        return None
    return TerminalRegression(rate_constant=kel, r_squared=r_squared)


def _terminal_regression(
    series: TimeSeries, *, terminal_points: int = 3
) -> TerminalRegression | None:
    finite_times, finite_values = _finite_samples(series)
    # Restrict candidate points to at-or-after the observed peak so a
    # non-monoexponential curve (oral absorption, multi-dose) does not return
    # a plausible-looking but physiologically wrong elimination rate from the
    # rising phase.
    after_index = int(np.argmax(_peak_values(series, finite_values)))
    return terminal_elimination_rate_constant(
        finite_times,
        finite_values,
        terminal_points=terminal_points,
        after_index=after_index,
    )


# --- the library ------------------------------------------------------------


def _peak_values(series: TimeSeries, values: np.ndarray) -> np.ndarray:
    return (
        values if series.pre_values is None else np.maximum(values, series.pre_values)
    )


def metric_auc(series: TimeSeries, *, dose: float | None = None) -> float:
    times, values = _finite_samples(series)
    if series.pre_values is not None:
        return float(
            np.sum(np.diff(times) * (values[:-1] / 2 + series.pre_values[1:] / 2))
        )
    return float(np.trapezoid(values, times))


def metric_cmax(series: TimeSeries, *, dose: float | None = None) -> float:
    _times, values = _finite_samples(series)
    return float(np.max(_peak_values(series, values)))


def metric_tmax(series: TimeSeries, *, dose: float | None = None) -> float:
    times, values = _finite_samples(series)
    return float(times[int(np.argmax(_peak_values(series, values)))])


def metric_elimination_rate_constant(
    series: TimeSeries, *, dose: float | None = None
) -> float | None:
    regression = _terminal_regression(series)
    return None if regression is None else regression.rate_constant


def metric_half_life(series: TimeSeries, *, dose: float | None = None) -> float | None:
    regression = _terminal_regression(series)
    if regression is None or regression.rate_constant <= 0:
        return None
    return math.log(2.0) / regression.rate_constant


def _clearance(dose: float | None, area: float) -> float | None:
    """Apparent clearance ``dose / AUC``, shared by the metric and the summary."""
    if dose is None:
        return None
    if not math.isfinite(dose) or dose <= 0:
        raise ValueError("dose must be finite and positive")
    return dose / area if area > 0 else None


def metric_clearance(series: TimeSeries, *, dose: float | None = None) -> float | None:
    return _clearance(dose, metric_auc(series))


def metric_auc_infinity(
    series: TimeSeries, *, dose: float | None = None
) -> float | None:
    """Sampled AUC plus the fitted terminal exponential tail.

    Requires a t=0 sample and an accepted declining
    terminal regression. This does not infer an unobserved initial area.
    """
    times, values = _finite_samples(series)
    if times[0] != 0:
        return None
    regression = _terminal_regression(series)
    if regression is None or values[-1] <= 0:
        return None
    return metric_auc(series) + float(values[-1]) / regression.rate_constant


def metric_clearance_infinity(
    series: TimeSeries, *, dose: float | None = None
) -> float | None:
    """Dose/AUC-infinity; apparent clearance unless bioavailability is known."""
    if dose is None:
        return None
    if not math.isfinite(dose) or dose <= 0:
        raise ValueError("dose must be finite and positive")
    area = metric_auc_infinity(series)
    return dose / area if area is not None and area > 0 else None


@dataclass(frozen=True, slots=True)
class MetricFunction:
    """One PK-metric library function: a pure reduction over a `TimeSeries`."""

    name: str
    summary: str
    compute: Callable[..., float | None]
    #: `clearance` needs the runtime-supplied dose; without one it is `null`.
    needs_dose: bool = False
    #: How the result's dimension relates to the argument's unit and the model
    #: time unit, so a `name [unit] = <metric>` target can be checked and the
    #: value converted. One of ``"value"`` (same as the argument),
    #: ``"time"``, ``"value_time"`` (argument x time, e.g. AUC),
    #: ``"per_time"`` (reciprocal time), or ``"unknown"`` (depends on the
    #: runtime dose unit -- a result-unit target is rejected).
    result_dimension: str = "value"


METRIC_FUNCTIONS: dict[str, MetricFunction] = {
    function.name: function
    for function in (
        MetricFunction("cmax", "maximum sampled value", metric_cmax),
        MetricFunction(
            "tmax",
            "time of the maximum sampled value",
            metric_tmax,
            result_dimension="time",
        ),
        MetricFunction(
            "auc",
            "trapezoidal area under the sampled curve",
            metric_auc,
            result_dimension="value_time",
        ),
        MetricFunction(
            "auc_last",
            "trapezoidal area under the sampled curve",
            metric_auc,
            result_dimension="value_time",
        ),
        MetricFunction(
            "auc_infinity",
            "sampled AUC plus an accepted terminal tail",
            metric_auc_infinity,
            result_dimension="value_time",
        ),
        MetricFunction(
            "clearance_infinity",
            "dose / auc_infinity (apparent clearance)",
            metric_clearance_infinity,
            needs_dose=True,
            result_dimension="unknown",
        ),
        MetricFunction(
            "elimination_rate_constant",
            "terminal log-linear slope over the last positive points",
            metric_elimination_rate_constant,
            result_dimension="per_time",
        ),
        MetricFunction(
            "half_life",
            "ln(2) / elimination_rate_constant when the terminal estimate is positive",
            metric_half_life,
            result_dimension="time",
        ),
        MetricFunction(
            "clearance",
            "dose / auc when a dose is supplied",
            metric_clearance,
            needs_dose=True,
            result_dimension="unknown",
        ),
    )
}

METRIC_FUNCTION_NAMES = frozenset(METRIC_FUNCTIONS)


def metric_result_unit(
    result_dimension: str,
    expression_unit: Unit | None,
    time_unit: Unit,
    unit_system: UnitSystem,
) -> Unit | None:
    """The natural unit of a metric result from its argument's unit and the
    model time unit.

    ``result_dimension`` is a ``MetricFunction.result_dimension`` spec (or
    ``""`` for a point evaluation, treated as ``"value"``). Returns ``None``
    when the argument unit is unknown or the metric is dose-dependent
    (``"unknown"``), in which case a ``name [unit] = ...`` target cannot be
    checked or applied.
    """
    if expression_unit is None:
        return None
    if result_dimension in {"value", ""}:
        return expression_unit
    if result_dimension == "time":
        return time_unit
    if result_dimension == "value_time":
        return unit_system.multiply(expression_unit, time_unit)
    if result_dimension == "per_time":
        return unit_system.divide(unit_system.parse("unitless"), time_unit)
    return None


def summarize_pk_series(
    series: TimeSeries,
    *,
    dose: float | None = None,
    terminal_points: int = 3,
) -> PKMetricSummary:
    """Every library metric at once, as a convenience bundle."""
    times, values = _finite_samples(series)
    peaks = _peak_values(series, values)
    max_index = int(np.argmax(peaks))
    regression = _terminal_regression(series, terminal_points=terminal_points)
    kel = None if regression is None else regression.rate_constant
    r_squared = None if regression is None else regression.r_squared
    half_life = None if kel is None or kel <= 0 else math.log(2.0) / kel
    auc = metric_auc(series)
    clearance = _clearance(dose, auc)
    return PKMetricSummary(
        name=series.name,
        expression_label=series.name,
        cmax=float(peaks[max_index]),
        tmax=float(times[max_index]),
        auc=auc,
        elimination_rate_constant=kel,
        elimination_rate_r_squared=r_squared,
        half_life=half_life,
        clearance=clearance,
    )
