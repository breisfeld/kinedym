"""Prepared scalar priors and array likelihoods for the random-walk target.

The existing SciPy dispatch remains the oracle and fallback. These kernels retain
all normalization constants, support checks and the existing noise conventions.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import betaln, gammaln, log_ndtr

from kinedym.ir import ErrorModelKind
from kinedym.likelihood_families import (
    family_policy,
    lognormal_log_density,
    noise_scale,
    pointwise_log_likelihood_numpy,
)

if TYPE_CHECKING:
    from kinedym.hierarchical import PriorSpec

_LOG_2PI = math.log(2.0 * math.pi)


def _normal_interval(a: float, b: float) -> float:
    # Reflect an upper-tail interval before subtracting log CDFs. This is the
    # same stable normalization used by the truncated-lognormal oracle.
    if a > 0:
        a, b = -b, -a
    left, right = float(log_ndtr(a)), float(log_ndtr(b))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(right + np.log(-np.expm1(left - right)))


def prepare_prior(spec: PriorSpec) -> Callable[[float], float]:
    from kinedym.hierarchical import _prior_scipy_distribution

    # Validate and construct the fallback once, with the owned definition.
    distribution = _prior_scipy_distribution(spec)
    p = spec.parameters
    family = spec.distribution
    lower, upper = -math.inf, math.inf
    logarithmic = family in {"lognormal", "trunclognormal"}
    fallback = False
    if family in {"normal", "halfnormal", "truncnormal"} or logarithmic:
        mean = p["meanlog"] if logarithmic else p.get("mean", 0.0)
        sd = p["sdlog"] if logarithmic else p["sd"]
        constant = -math.log(sd) - 0.5 * _LOG_2PI
        if family == "halfnormal":
            lower = 0.0
            constant += math.log(2.0)
        elif family in {"truncnormal", "trunclognormal"}:
            lower, upper = p.get("lower", 0.0), p.get("upper", math.inf)
            a = (
                (math.log(lower) - mean) / sd
                if logarithmic and lower > 0
                else (-math.inf if logarithmic else (lower - mean) / sd)
            )
            b = (math.log(upper) - mean) / sd if logarithmic else (upper - mean) / sd
            mass = _normal_interval(a, b)
            fallback = not math.isfinite(mass)
            constant -= mass

        def kernel(value: float) -> float:
            transformed = math.log(value) if logarithmic else value
            z = (transformed - mean) / sd
            return -0.5 * z * z + constant - (transformed if logarithmic else 0.0)

    elif family == "uniform":
        lower, upper = p["lower"], p["upper"]
        constant = -math.log(upper - lower)

        def kernel(value: float) -> float:
            return constant

    elif family in {"loguniform", "mcsim_loguniform"}:
        from kinedym._loguniform import log_ratio

        lower, upper = p["lower"], p["upper"]
        normalizer = (
            upper - lower if family == "mcsim_loguniform" else log_ratio(lower, upper)
        )
        constant = -math.log(normalizer)

        def kernel(value: float) -> float:
            return constant - math.log(value)

    elif family in {"gamma", "invgamma"}:
        shape = p["shape"]
        rate = p["rate"] if family == "gamma" else p["scale"]
        constant = shape * math.log(rate) - float(gammaln(shape))

        def kernel(value: float) -> float:
            if family == "gamma":
                return constant + (shape - 1) * math.log(value) - rate * value
            return constant - (shape + 1) * math.log(value) - rate / value

    elif family == "exponential":
        rate = p["rate"]
        constant = math.log(rate)

        def kernel(value: float) -> float:
            return constant - rate * value

    elif family == "beta":
        upper = 1.0
        alpha, beta = p["alpha"], p["beta"]
        constant = -float(betaln(alpha, beta))

        def kernel(value: float) -> float:
            # Preserve finite/infinite density at the closed upper endpoint.
            if value == 1.0:
                return float(distribution.logpdf(value))
            return (
                constant
                + (alpha - 1) * math.log(value)
                + (beta - 1) * math.log1p(-value)
            )

    else:

        def kernel(value: float) -> float:
            return float(distribution.logpdf(value))

    if fallback:
        # Preserve the oracle's behavior when the interval mass cannot be
        # resolved in floating point.
        def kernel(value: float) -> float:
            return float(distribution.logpdf(value))

    positive = spec.support == "positive"

    def logpdf(value: float) -> float:
        # SciPy checks these bounds after standardization; retain its rounding
        # at nextafter endpoints rather than imposing a different raw comparison.
        if family == "uniform":
            inside = 0.0 <= (value - lower) / (upper - lower) <= 1.0
        elif family == "truncnormal":
            inside = a <= (value - mean) / sd <= b
        else:
            inside = lower <= value <= upper
        if not math.isfinite(value) or (positive and value <= 0) or not inside:
            return -math.inf
        return kernel(value)

    return logpdf


def pointwise_log_likelihood(
    observed: np.ndarray,
    expected: np.ndarray,
    error_model: ErrorModelKind,
    sigma: float | np.ndarray,
    sigma_proportional: float,
    trials: np.ndarray | None,
) -> np.ndarray | None:
    if family_policy(error_model).noise_mode == "none":
        return pointwise_log_likelihood_numpy(
            observed, expected, error_model, sigma, sigma_proportional, trials
        )
    if not np.all(np.isfinite(expected)):
        return None
    with np.errstate(over="ignore", under="ignore"):
        scale: float | np.ndarray = noise_scale(
            error_model, expected, sigma, sigma_proportional, np
        )
    if np.any(np.asarray(scale) <= 0) or not np.all(np.isfinite(scale)):
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if error_model == ErrorModelKind.LOGNORMAL:
            if np.any(expected <= 0) or np.any(observed <= 0):
                return None
            values = lognormal_log_density(observed, expected, sigma)[0]
        else:
            values = -0.5 * ((observed - expected) / scale) ** 2 - 0.5 * _LOG_2PI
            values -= np.log(scale)
    return values if np.all(np.isfinite(values)) else None
