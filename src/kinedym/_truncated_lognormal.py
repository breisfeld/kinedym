"""Normalized lognormal densities on natural-scale bounds.

All density paths share the same tail-stable normal interval probability,
including parameter-dependent bounds.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def logpdf(value: Any, parameters: Mapping[str, Any], xp: Any = np) -> Any:
    from scipy import special

    log_ndtr: Any = special.log_ndtr

    mean, sd = xp.asarray(parameters["meanlog"]), xp.asarray(parameters["sdlog"])
    lower = xp.asarray(parameters["lower"])
    upper = xp.asarray(parameters.get("upper", xp.inf))
    value = xp.asarray(value)
    valid = (
        xp.isfinite(mean)
        & xp.isfinite(sd)
        & (sd > 0)
        & xp.isfinite(lower)
        & (lower >= 0)
        & (xp.isfinite(upper) | (upper == xp.inf))
        & (upper > lower)
    )
    # Substitute before taking logs/dividing, so rejected dynamic parameters and
    # out-of-support proposals cannot contaminate the result with NaNs.
    mean = xp.where(valid, mean, 0.0)
    sd = xp.where(valid, sd, 1.0)
    lower = xp.where(valid, lower, 0.0)
    upper = xp.where(valid, upper, xp.inf)
    positive_lower = lower > 0
    finite_upper = xp.isfinite(upper)
    a = (xp.log(xp.where(positive_lower, lower, 1.0)) - mean) / sd
    b = (xp.log(xp.where(finite_upper, upper, 1.0)) - mean) / sd
    # Reflect intervals entirely above the mean into the lower tail. Subtract
    # log CDFs with expm1 rather than subtracting two probabilities near one.
    reflect = positive_lower & (a > 0)
    left = xp.where(reflect, -b, a)
    right = xp.where(reflect, -a, b)
    has_left = xp.where(reflect, finite_upper, positive_lower)
    has_right = xp.where(reflect, positive_lower, finite_upper)
    log_left = xp.where(has_left, log_ndtr(left), -xp.inf)
    log_right = xp.where(has_right, log_ndtr(right), 0.0)
    mass = log_right + xp.log(-xp.expm1(log_left - log_right))
    inside = xp.isfinite(value) & (value > 0) & (value >= lower) & (value <= upper)
    log_value = xp.log(xp.where(inside, value, 1.0))
    z = (log_value - mean) / sd
    density = -0.5 * z**2 - xp.log(sd) - 0.5 * np.log(2 * np.pi) - log_value - mass
    return xp.where(valid & inside & xp.isfinite(density), density, -xp.inf)


def initial(parameters: Mapping[str, Any], xp: Any = np) -> Any:
    """Choose an interior value in log space, even if the base median is outside."""
    mean, sd = parameters["meanlog"], parameters["sdlog"]
    lower = xp.asarray(parameters["lower"])
    upper = xp.asarray(parameters.get("upper", xp.inf))
    low = xp.log(xp.where(lower > 0, lower, 1.0))
    high = xp.log(xp.where(xp.isfinite(upper), upper, 1.0))
    low = xp.where(
        lower > 0, low, xp.where(xp.isfinite(upper), xp.minimum(mean, high), mean) - sd
    )
    high = xp.where(xp.isfinite(upper), high, xp.maximum(mean, low) + sd)
    margin = 0.25 * (high - low)
    return xp.exp(xp.clip(mean, low + margin, high - margin))


class ScipyTruncatedLogNormal:
    """SciPy-style adapter with stable density, quantiles, and sampling."""

    def __init__(self, parameters: Mapping[str, float]):
        from scipy import stats

        self.parameters = dict(parameters)
        mean, sd = parameters["meanlog"], parameters["sdlog"]
        lower, upper = parameters["lower"], parameters.get("upper", np.inf)
        a = (np.log(lower) - mean) / sd if lower > 0 else -np.inf
        b = (np.log(upper) - mean) / sd if np.isfinite(upper) else np.inf
        self.base = stats.truncnorm(a, b, loc=mean, scale=sd)

    def logpdf(self, value: Any) -> Any:
        return logpdf(value, self.parameters)

    def pdf(self, value: Any) -> Any:
        return np.exp(self.logpdf(value))

    def cdf(self, value: Any) -> Any:
        value = np.asarray(value)
        result = np.where(
            value > 0, self.base.cdf(np.log(np.where(value > 0, value, 1.0))), 0.0
        )
        return np.where(np.isnan(value), np.nan, result)

    def ppf(self, probabilities: Any) -> Any:
        return np.exp(self.base.ppf(probabilities))

    def rvs(self, size: int, random_state: Any) -> Any:
        return np.exp(self.base.rvs(size=size, random_state=random_state))
