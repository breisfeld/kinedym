"""Versioned Saltelli row provenance and typed pairwise Sobol results."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kinedym.sensitivity_options import SobolDesignPlan

SOBOL_DESIGN_SCHEMA = "kinedym.sobol-design/v1"
SOBOL_INTERACTIONS_SCHEMA = "kinedym.sobol-interactions/v1"


@dataclass(frozen=True, slots=True)
class SobolRowRole:
    base_sample: int
    matrix: str
    parameter: str | None


@dataclass(frozen=True, slots=True)
class SobolDesignProvenance:
    plan: SobolDesignPlan
    bounds: tuple[tuple[float, float], ...]
    parameter_groups: tuple[str, ...]
    row_roles: tuple[SobolRowRole, ...]
    schema: str = SOBOL_DESIGN_SCHEMA


@dataclass(frozen=True, slots=True)
class SobolInteraction:
    parameter_a: str
    parameter_b: str
    estimate: float | None
    confidence_half_width: float | None

    @property
    def label_a(self) -> str:
        return self.parameter_a

    @property
    def label_b(self) -> str:
        return self.parameter_b


@dataclass(frozen=True, slots=True)
class SobolInteractions:
    pairs: tuple[SobolInteraction, ...]
    schema: str = SOBOL_INTERACTIONS_SCHEMA


def sobol_design_provenance(
    samples: NDArray[np.float64],
    parameters: tuple[str, ...],
    plan: SobolDesignPlan,
    bounds: tuple[tuple[float, float], ...],
) -> SobolDesignProvenance:
    if samples.shape != (plan.evaluated_rows, plan.physical_parameter_count):
        raise ValueError("Sobol design dimensions differ from the evaluation plan")
    limits = np.asarray(bounds, dtype=float)
    if len(parameters) != plan.physical_parameter_count or limits.shape != (
        len(parameters),
        2,
    ):
        raise ValueError("Sobol bounds and parameter dimensions are inconsistent")
    if (
        not np.all(np.isfinite(samples))
        or not np.all(np.isfinite(limits))
        or np.any(limits[:, 1] <= limits[:, 0])
    ):
        raise ValueError("Sobol design requires finite rows and ordered bounds")
    if np.any(samples < limits[:, 0]) or np.any(samples > limits[:, 1]):
        raise ValueError("Sobol design falls outside its declared bounds")
    roles: list[SobolRowRole] = []
    for base in range(plan.base_sample_count):
        block = samples[base * plan.rows_per_sample : (base + 1) * plan.rows_per_sample]
        a, b = block[0], block[-1]
        roles.append(SobolRowRole(base, "A", None))
        for index, parameter in enumerate(parameters):
            expected = a.copy()
            expected[index] = b[index]
            if not np.array_equal(block[1 + index], expected):
                raise ValueError("Sobol AB row does not match its base matrices")
            roles.append(SobolRowRole(base, "AB", parameter))
        if plan.calc_second_order:
            for index, parameter in enumerate(parameters):
                expected = b.copy()
                expected[index] = a[index]
                if not np.array_equal(block[1 + len(parameters) + index], expected):
                    raise ValueError("Sobol BA row does not match its base matrices")
                roles.append(SobolRowRole(base, "BA", parameter))
        roles.append(SobolRowRole(base, "B", None))
    return SobolDesignProvenance(plan, bounds, parameters, tuple(roles))


def sobol_interactions(
    estimates: NDArray[np.float64],
    widths: NDArray[np.float64],
    parameters: tuple[str, ...],
) -> SobolInteractions:
    shape = (len(parameters), len(parameters))
    if estimates.shape != shape or widths.shape != shape:
        raise ValueError("Sobol second-order matrices differ from parameter dimensions")
    pairs: list[SobolInteraction] = []
    for left, parameter in enumerate(parameters):
        for right in range(left + 1, len(parameters)):
            value, half_width = (
                float(estimates[left, right]),
                float(widths[left, right]),
            )
            if np.isfinite(half_width) and half_width < 0:
                raise ValueError(
                    "Sobol interaction confidence half-width cannot be negative"
                )
            estimate = value if np.isfinite(value) else None
            width = (
                half_width if estimate is not None and np.isfinite(half_width) else None
            )
            pairs.append(
                SobolInteraction(parameter, parameters[right], estimate, width)
            )
    return SobolInteractions(tuple(pairs))
