"""Retained Morris geometry, row roles and versioned design provenance."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kinedym.sensitivity_options import MorrisDesignPlan

MORRIS_DESIGN_SCHEMA = "kinedym.morris-design/v1"


@dataclass(frozen=True, slots=True)
class MorrisRowRole:
    trajectory: int
    step: int
    changed_parameter: str | None


@dataclass(frozen=True, slots=True)
class MorrisDesignProvenance:
    plan: MorrisDesignPlan
    bounds: tuple[tuple[float, float], ...]
    parameter_groups: tuple[str, ...]
    row_roles: tuple[MorrisRowRole, ...]
    schema: str = MORRIS_DESIGN_SCHEMA


def morris_design_provenance(
    samples: NDArray[np.float64],
    parameters: tuple[str, ...],
    plan: MorrisDesignPlan,
    bounds: tuple[tuple[float, float], ...],
) -> MorrisDesignProvenance:
    if samples.shape != (plan.evaluated_rows, plan.physical_parameter_count):
        raise ValueError("Morris design dimensions differ from the evaluation plan")
    if len(parameters) != plan.physical_parameter_count or not np.all(
        np.isfinite(samples)
    ):
        raise ValueError("Morris design requires finite rows and matching parameters")
    limits = np.asarray(bounds, dtype=float)
    if (
        limits.shape != (len(parameters), 2)
        or not np.all(np.isfinite(limits))
        or np.any(limits[:, 1] <= limits[:, 0])
    ):
        raise ValueError("Morris bounds must be finite ordered parameter intervals")
    normalized = (samples - limits[:, 0]) / (limits[:, 1] - limits[:, 0])
    grid = normalized * (plan.num_levels - 1)
    if (
        np.any(normalized < -1e-10)
        or np.any(normalized > 1 + 1e-10)
        or not np.allclose(grid, np.rint(grid), atol=1e-7, rtol=0)
    ):
        raise ValueError("Morris design is inconsistent with its bounds or grid levels")
    delta = plan.num_levels / (2 * (plan.num_levels - 1))
    roles: list[MorrisRowRole] = []
    width = len(parameters) + 1
    for trajectory in range(plan.retained_trajectories):
        start = trajectory * width
        roles.append(MorrisRowRole(trajectory, 0, None))
        changed: set[int] = set()
        for step in range(1, width):
            indices = np.flatnonzero(samples[start + step] != samples[start + step - 1])
            if len(indices) != 1 or int(indices[0]) in changed:
                raise ValueError(
                    "Morris trajectory must change each parameter exactly once"
                )
            parameter = int(indices[0])
            distance = abs(
                normalized[start + step, parameter]
                - normalized[start + step - 1, parameter]
            )
            if not np.isclose(distance, delta, atol=1e-9, rtol=1e-7):
                raise ValueError(
                    "Morris trajectory step differs from the configured grid"
                )
            changed.add(parameter)
            roles.append(MorrisRowRole(trajectory, step, parameters[parameter]))
    # Version 1 is the ungrouped contract: one independent group per parameter.
    return MorrisDesignProvenance(plan, bounds, parameters, tuple(roles))
