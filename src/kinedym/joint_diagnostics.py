"""Bounded, reproducible joint projections for retained-chain diagnostics.

These are additional scalar diagnostics, not a proof of joint convergence.
The lowest-variance directions expose narrow ridges; the highest-variance
directions screen broad collective movement. At most eight directions are
checked, with no random numbers or changes to sampler transitions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

JOINT_DIAGNOSTICS_POLICY = "pooled-reported-correlation-extremes/v1"
_PREFIX = "joint_pc["
_UNAVAILABLE = "joint_diagnostics_unavailable"


@dataclass(frozen=True, slots=True)
class JointDiagnosticSummary:
    """The affine transformations actually checked, on reported input units."""

    inputs: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    weights: Mapping[str, tuple[float, ...]]
    eigenvalues: Mapping[str, float]
    failure: str | None = None
    policy: str = JOINT_DIAGNOSTICS_POLICY

    def to_json(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "inputs": list(self.inputs),
            "center": list(self.center),
            "scale": list(self.scale),
            "weights": {name: list(value) for name, value in self.weights.items()},
            "eigenvalues": dict(self.eigenvalues),
            "failure": self.failure,
            "formula": "sum(weights[i] * (inputs[i] - center[i]) / scale[i])",
            "scope": (
                "At most four smallest and four largest pooled-correlation "
                "principal directions; nonlinear and other directions can still fail."
            ),
        }


@dataclass(frozen=True, slots=True)
class JointDiagnosticSamples:
    samples: Mapping[str, np.ndarray]
    summary: JointDiagnosticSummary | None

    @property
    def posterior_sd(self) -> dict[str, float]:
        return {
            name: float(np.std(values, ddof=1)) for name, values in self.samples.items()
        }


def joint_diagnostic_samples(
    samples: Mapping[str, np.ndarray],
) -> JointDiagnosticSamples:
    """Add deterministic projections without replacing marginal diagnostics.

    Input insertion order is the coordinate order. Centering/scaling is pooled
    across chains, never per-chain: per-chain normalization could conceal the
    between-chain differences the diagnostics must detect. Positive sites must
    already be transformed to their reported natural scale by the caller.
    """
    values = {name: np.asarray(array, dtype=float) for name, array in samples.items()}
    if any(name.startswith(_PREFIX) or name == _UNAVAILABLE for name in values):
        raise ValueError("joint diagnostic names are reserved")
    shapes = {array.shape for array in values.values()}
    if any(array.ndim != 2 for array in values.values()) or len(shapes) > 1:
        raise ValueError("joint diagnostics require matching (chain, draw) arrays")
    if len(values) < 2:
        return JointDiagnosticSamples(values, None)
    shape = next(iter(shapes))
    names = tuple(values)

    def unavailable(reason: str) -> JointDiagnosticSamples:
        # A constant sentinel has infinite R-hat and zero ESS in the shared
        # diagnostic implementation, so missing joint evidence fails closed.
        return JointDiagnosticSamples(
            {**values, _UNAVAILABLE: np.zeros(shape)},
            JointDiagnosticSummary(names, (), (), {}, {}, reason),
        )

    if shape[0] < 2 or shape[1] < 4:
        return unavailable("at least two chains and four draws are required")
    if any(not np.isfinite(array).all() for array in values.values()):
        return unavailable("reported coordinates contain nonfinite values")
    matrix = np.column_stack([array.reshape(-1) for array in values.values()])
    # Normalize before moments to avoid overflow when legal units are large.
    magnitude = np.max(np.abs(matrix), axis=0)
    if np.any(magnitude == 0):
        return unavailable("a reported coordinate is constant")
    normalized = matrix / magnitude
    center = np.mean(normalized, axis=0)
    centered = normalized - center
    scale = np.std(centered, axis=0, ddof=1)
    if np.any(scale == 0) or not np.isfinite(scale).all():
        return unavailable("a reported coordinate has no finite positive spread")
    standardized = centered / scale
    correlation = standardized.T @ standardized / (matrix.shape[0] - 1)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh((correlation + correlation.T) / 2)
    except np.linalg.LinAlgError:
        return unavailable("pooled correlation eigendecomposition failed")
    dimension = len(names)
    resolution = np.finfo(float).eps * dimension * float(np.max(eigenvalues))
    if not np.isfinite(eigenvalues).all() or np.min(eigenvalues) <= resolution:
        return unavailable("pooled correlation is numerically rank deficient")
    selected = sorted(
        set(range(min(4, dimension))) | set(range(max(0, dimension - 4), dimension))
    )
    weights: dict[str, tuple[float, ...]] = {}
    variances: dict[str, float] = {}
    for index in selected:
        vector = eigenvectors[:, index].copy()
        # Resolve the arbitrary eigenvector sign using the first largest loading.
        if vector[int(np.argmax(np.abs(vector)))] < 0:
            vector *= -1
        name = f"{_PREFIX}{index}]"
        values[name] = (standardized @ vector).reshape(shape)
        weights[name] = tuple(float(value) for value in vector)
        variances[name] = float(eigenvalues[index])
    with np.errstate(over="ignore", under="ignore"):
        natural_center = center * magnitude
        natural_scale = scale * magnitude
    if (
        not np.isfinite(natural_center).all()
        or not np.isfinite(natural_scale).all()
        or np.any(natural_scale <= 0)
    ):
        return unavailable("projection metadata is outside finite reported units")
    return JointDiagnosticSamples(
        values,
        JointDiagnosticSummary(
            names,
            tuple(float(value) for value in natural_center),
            tuple(float(value) for value in natural_scale),
            weights,
            variances,
        ),
    )
