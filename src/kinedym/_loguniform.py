"""Log-uniform priors and the explicit GNU MCSim 6.2 density convention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def log_ratio(lower: float, upper: float) -> float:
    """Compute log(upper/lower) without overflowing or losing close bounds."""
    width = upper - lower
    return (
        math.log1p(width / lower)
        if width <= lower
        else math.log(upper) - math.log(lower)
    )


def log_ratio_array(
    lower: NDArray[np.float64], upper: NDArray[np.float64]
) -> NDArray[np.float64]:
    width = upper - lower
    close = width <= lower
    relative = np.divide(width, lower, out=np.zeros_like(width), where=close)
    return np.where(close, np.log1p(relative), np.log(upper) - np.log(lower))


@dataclass(frozen=True)
class ScipyLogUniform:
    """Frozen distribution interface, with an optional legacy log-density.

    GNU MCSim 6.2 samples uniformly in log space but evaluates its MCMC prior
    as 1/(x*(upper-lower)), rather than 1/(x*log(upper/lower)). Retain that
    target explicitly for imports, including parameter-dependent bounds.
    CDFs, quantiles, and draws describe the normalized probability law.
    """

    lower: float
    upper: float
    mcsim: bool = False

    def logpdf(self, value: float | NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(value, dtype=float)
        inside = np.isfinite(values) & (values >= self.lower) & (values <= self.upper)
        safe = np.where(inside, values, self.lower)
        normalizer = (
            self.upper - self.lower if self.mcsim else log_ratio(self.lower, self.upper)
        )
        return np.where(inside, -np.log(safe) - math.log(normalizer), -np.inf)

    def pdf(self, value: float | NDArray[np.float64]) -> NDArray[np.float64]:
        return np.exp(self.logpdf(value))

    def cdf(self, value: float | NDArray[np.float64]) -> NDArray[np.float64]:
        values = np.asarray(value, dtype=float)
        safe = np.clip(values, self.lower, self.upper)
        return np.clip(
            log_ratio_array(np.full_like(safe, self.lower), safe)
            / log_ratio(self.lower, self.upper),
            0,
            1,
        )

    def ppf(self, probability: float | NDArray[np.float64]) -> NDArray[np.float64]:
        probabilities = np.asarray(probability, dtype=float)
        valid = (probabilities >= 0) & (probabilities <= 1)
        safe = np.where(valid, probabilities, 0.5)
        value = np.exp((1 - safe) * math.log(self.lower) + safe * math.log(self.upper))
        value = np.clip(value, self.lower, self.upper)
        value = np.where(probabilities == 0, self.lower, value)
        value = np.where(probabilities == 1, self.upper, value)
        return np.where(valid, value, np.nan)

    def rvs(self, size: int, random_state: np.random.Generator) -> NDArray[np.float64]:
        return self.ppf(random_state.uniform(size=size))
