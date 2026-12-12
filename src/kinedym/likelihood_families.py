"""Shared observation-family rules for the NumPy/SciPy density kernels.

The family table owns prediction support, noise scaling, and trial requirements.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from kinedym.ir import ErrorModelKind

PredictionDomain = Literal[
    "real", "nonzero", "positive", "nonnegative", "unit_interval"
]
ObservationDomain = Literal["real", "positive", "count", "binary", "bounded_count"]
NoiseMode = Literal["absolute", "proportional", "combined", "none"]
PROPORTIONAL_LIKELIHOOD_SEMANTICS = "kinedym.proportional-gaussian/v2"
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_SMALLEST_NORMAL = float(np.finfo(np.float64).tiny)


@dataclass(frozen=True, slots=True)
class LikelihoodFamilyPolicy:
    prediction_domain: PredictionDomain
    noise_mode: NoiseMode
    observation_domain: ObservationDomain = "real"
    trials_required: bool = False
    relative_noise: bool = False


FAMILY_POLICIES: Mapping[ErrorModelKind, LikelihoodFamilyPolicy] = MappingProxyType(
    {
        ErrorModelKind.NORMAL: LikelihoodFamilyPolicy("real", "absolute"),
        ErrorModelKind.PROPORTIONAL: LikelihoodFamilyPolicy(
            "nonzero", "proportional", relative_noise=True
        ),
        ErrorModelKind.COMBINED: LikelihoodFamilyPolicy("real", "combined"),
        ErrorModelKind.LOGNORMAL: LikelihoodFamilyPolicy(
            "positive", "absolute", "positive", relative_noise=True
        ),
        ErrorModelKind.POISSON: LikelihoodFamilyPolicy("nonnegative", "none", "count"),
        ErrorModelKind.BINOMIAL: LikelihoodFamilyPolicy(
            "unit_interval", "none", "bounded_count", trials_required=True
        ),
        ErrorModelKind.BERNOULLI: LikelihoodFamilyPolicy(
            "unit_interval", "none", "binary"
        ),
    }
)

DISCRETE_ERROR_KINDS = frozenset(
    kind for kind, policy in FAMILY_POLICIES.items() if policy.noise_mode == "none"
)


def family_policy(kind: ErrorModelKind) -> LikelihoodFamilyPolicy:
    """Return the complete support/scale contract for an error family."""
    return FAMILY_POLICIES[kind]


def lognormal_log_density(
    observed: NDArray[np.float64],
    expected: NDArray[np.float64],
    sigma: float | NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lognormal pointwise log density and ``log(observed / expected)``.

    Positive finite inputs. The ratio form matches SciPy's evaluation order and
    is kept wherever the ratio is a normal float and the density finite, so
    ordinary-range results are unchanged. Elsewhere, an intermediate under- or
    overflow would reject a representable density, so the same algebra is
    evaluated in log space.
    """
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        ratio = observed / expected
        log_ratio = np.log(ratio)
        scaled_ratio = sigma * ratio
        values = (
            -0.5 * (log_ratio / sigma) ** 2
            - np.log(scaled_ratio)
            - _HALF_LOG_2PI
            - np.log(expected)
        )
        use_ratio = (
            (ratio >= _SMALLEST_NORMAL)
            & (scaled_ratio >= _SMALLEST_NORMAL)
            & np.isfinite(values)
        )
        if np.all(use_ratio):
            return values, log_ratio
        log_space = np.log(observed) - np.log(expected)
        fallback = (
            -0.5 * (log_space / sigma) ** 2
            - np.log(sigma)
            - _HALF_LOG_2PI
            - np.log(observed)
        )
    return (
        np.where(use_ratio, values, fallback),
        np.where(use_ratio, log_ratio, log_space),
    )


def lognormal_logpdf_log_space(
    value: float | NDArray[np.float64],
    meanlog: float | NDArray[np.float64],
    sdlog: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Lognormal log density written in logs; positive finite values only.

    SciPy evaluates ``value / exp(meanlog)``, which over- or underflows for a
    representable density at extreme ``meanlog`` or values. Callers keep the
    SciPy result where it is finite and use this where it is not.
    """
    with np.errstate(over="ignore", under="ignore"):
        log_value = np.log(value)
        z = (log_value - meanlog) / sdlog
        return np.asarray(-0.5 * z * z - np.log(sdlog) - log_value - _HALF_LOG_2PI)


def prediction_in_support(kind: ErrorModelKind, expected: Any, xp: Any) -> Any:
    """Elementwise prediction support under NumPy."""
    domain = family_policy(kind).prediction_domain
    valid = xp.isfinite(expected)
    if domain == "nonzero":
        return valid & (expected != 0.0)
    if domain == "positive":
        return valid & (expected > 0.0)
    if domain == "nonnegative":
        return valid & (expected >= 0.0)
    if domain == "unit_interval":
        return valid & (expected >= 0.0) & (expected <= 1.0)
    return valid


def noise_scale(
    kind: ErrorModelKind,
    expected: Any,
    sigma: Any,
    sigma_proportional: Any,
    xp: Any,
) -> Any:
    """Scale for continuous families; discrete families do not use noise."""
    mode = family_policy(kind).noise_mode
    if mode == "proportional":
        return sigma * xp.abs(expected)
    if mode == "combined":
        return sigma + sigma_proportional * xp.abs(expected)
    if mode == "absolute":
        return sigma
    raise ValueError(f"{kind.value} has no observation noise scale")


def validate_observations_numpy(
    kind: ErrorModelKind,
    observed: np.ndarray,
    trials: np.ndarray | None,
) -> None:
    """Validate an output's observed values and any required trial counts."""
    if observed.size == 0 or not np.all(np.isfinite(observed)):
        raise ValueError("observations must be nonempty and finite")
    domain = family_policy(kind).observation_domain
    if domain == "positive" and np.any(observed <= 0):
        raise ValueError("lognormal observations must be positive")
    if domain in {"count", "binary", "bounded_count"}:
        if np.any(observed < 0) or np.any(observed != np.floor(observed)):
            raise ValueError("count observations must be nonnegative integers")
        if domain == "binary" and np.any(observed > 1):
            raise ValueError("Bernoulli observations must be zero or one")
        if family_policy(kind).trials_required and (
            trials is None
            or not np.all(np.isfinite(trials))
            or np.any(trials < observed)
            or np.any(trials != np.floor(trials))
        ):
            raise ValueError("binomial trials must be finite integers >= observations")


def pointwise_log_likelihood_numpy(
    observed: np.ndarray,
    expected: np.ndarray,
    error_model: ErrorModelKind,
    sigma: float | np.ndarray,
    sigma_proportional: float,
    trials: np.ndarray | None,
) -> np.ndarray | None:
    """SciPy likelihood kernel with the shared prediction-support contract."""
    from scipy import stats

    if not np.all(prediction_in_support(error_model, expected, np)):
        return None
    if family_policy(error_model).trials_required and trials is None:
        raise ValueError("trials must be provided for binomial error model")
    match error_model:
        case (
            ErrorModelKind.NORMAL
            | ErrorModelKind.PROPORTIONAL
            | ErrorModelKind.COMBINED
        ):
            with np.errstate(over="ignore", under="ignore"):
                scale = noise_scale(
                    error_model, expected, sigma, sigma_proportional, np
                )
            if not np.all(np.isfinite(scale)) or np.any(np.asarray(scale) <= 0):
                return None
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                values = stats.norm.logpdf(observed, loc=expected, scale=scale)
        case ErrorModelKind.LOGNORMAL:
            if not np.all(observed > 0):
                return None
            with np.errstate(
                over="ignore", under="ignore", divide="ignore", invalid="ignore"
            ):
                values = stats.lognorm.logpdf(observed, s=sigma, scale=expected)
                ratio = observed / expected
                use_scipy = (
                    (ratio >= _SMALLEST_NORMAL)
                    & (sigma * ratio >= _SMALLEST_NORMAL)
                    & np.isfinite(values)
                )
            if not np.all(use_scipy):
                fallback, _ = lognormal_log_density(observed, expected, sigma)
                values = np.where(use_scipy, values, fallback)
        case ErrorModelKind.POISSON:
            values = stats.poisson.logpmf(observed, expected)
        case ErrorModelKind.BINOMIAL:
            assert trials is not None
            values = stats.binom.logpmf(observed, trials, expected)
        case ErrorModelKind.BERNOULLI:
            values = stats.bernoulli.logpmf(observed, expected)
    result = np.asarray(values, dtype=float)
    return result if np.all(np.isfinite(result)) else None


def pointwise_log_likelihood_by_output_numpy(
    observed: np.ndarray,
    expected: np.ndarray,
    output_indices: np.ndarray,
    error_models: Mapping[int, ErrorModelKind],
    sigma: float | np.ndarray,
    sigma_proportional: float | np.ndarray,
    trials: np.ndarray | None,
) -> np.ndarray | None:
    """Apply each output's family and noise parameters to its observation rows."""
    result = np.full(observed.shape, -np.inf, dtype=float)
    for output_index in np.unique(output_indices):
        mask = output_indices == output_index
        values = pointwise_log_likelihood_numpy(
            observed[mask],
            expected[mask],
            error_models.get(int(output_index), ErrorModelKind.NORMAL),
            float(sigma[int(output_index)]) if isinstance(sigma, np.ndarray) else sigma,
            (
                float(sigma_proportional[int(output_index)])
                if isinstance(sigma_proportional, np.ndarray)
                else sigma_proportional
            ),
            None if trials is None else trials[mask],
        )
        if values is None:
            return None
        result[mask] = values
    return result
