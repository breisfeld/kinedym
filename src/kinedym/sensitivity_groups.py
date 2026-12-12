"""Explicit partitions of independent sensitivity inputs and typed group effects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

from kinedym.sensitivity_options import MorrisDesignPlan, SobolDesignPlan

GROUPING_SCHEMA = "kinedym.sensitivity-groups/v1"
GROUPED_SOBOL_SCHEMA = "kinedym.grouped-sobol/v1"
GROUPED_MORRIS_SCHEMA = "kinedym.grouped-morris/v1"
GROUPED_SOBOL_DESIGN_SCHEMA = "kinedym.sobol-design/v2"
GROUPED_MORRIS_DESIGN_SCHEMA = "kinedym.morris-design/v2"
INDEPENDENT_INPUTS = "independent_uniform_parameters"


@dataclass(frozen=True, slots=True)
class SensitivityGroup:
    name: str
    parameters: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("sensitivity group names must be non-empty text")
        if (
            not isinstance(self.parameters, tuple)
            or not self.parameters
            or any(not isinstance(name, str) or not name for name in self.parameters)
        ):
            raise ValueError("sensitivity groups require a non-empty parameter tuple")
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError(f"sensitivity group {self.name!r} repeats a parameter")

    def to_json(self) -> dict[str, object]:
        return {"name": self.name, "parameters": list(self.parameters)}


@dataclass(frozen=True, slots=True)
class SensitivityGrouping:
    groups: tuple[SensitivityGroup, ...]
    parameter_groups: tuple[str, ...]
    assumption: str = INDEPENDENT_INPUTS
    schema: str = GROUPING_SCHEMA

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(group.name for group in self.groups)

    @property
    def native_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.parameter_groups))

    @property
    def summary(self) -> tuple[str, ...]:
        return (
            "Group effects: "
            + "; ".join(
                f"{group.name} = {', '.join(group.parameters)}" for group in self.groups
            )
            + ".",
            "Groups pool independent input effects; correlated inputs are not "
            "supported.",
        )


def resolve_sensitivity_groups(
    parameters: tuple[str, ...], groups: tuple[SensitivityGroup, ...]
) -> SensitivityGrouping | None:
    if not groups:
        return None
    if len(set(parameters)) != len(parameters):
        raise ValueError("sensitivity parameter names must be unique")
    if len({group.name for group in groups}) != len(groups):
        raise ValueError("sensitivity group names must be unique")
    membership: dict[str, str] = {}
    for group in groups:
        for parameter in group.parameters:
            if parameter not in parameters:
                raise ValueError(
                    f"sensitivity group {group.name!r} references "
                    f"unvaried parameter {parameter!r}"
                )
            if parameter in membership:
                raise ValueError(
                    f"sensitivity parameter {parameter!r} belongs to more "
                    f"than one group"
                )
            membership[parameter] = group.name
    missing = sorted(set(parameters) - set(membership))
    if missing:
        raise ValueError(
            "sensitivity groups must cover every varied parameter; missing: "
            + ", ".join(missing)
        )
    return SensitivityGrouping(
        groups, tuple(membership[parameter] for parameter in parameters)
    )


class SensitivityProblem(TypedDict):
    num_vars: int
    names: list[str]
    bounds: list[list[float]]
    groups: NotRequired[list[str]]


@dataclass(frozen=True, slots=True)
class SobolGroupEffect:
    group: str
    first_order: float | None
    total_order: float | None
    first_order_half_width: float | None
    total_order_half_width: float | None


@dataclass(frozen=True, slots=True)
class GroupInteraction:
    group_a: str
    group_b: str
    estimate: float | None
    confidence_half_width: float | None

    @property
    def label_a(self) -> str:
        return self.group_a

    @property
    def label_b(self) -> str:
        return self.group_b


@dataclass(frozen=True, slots=True)
class GroupedSobolResult:
    effects: tuple[SobolGroupEffect, ...]
    second_order: tuple[GroupInteraction, ...] | None
    schema: str = GROUPED_SOBOL_SCHEMA


@dataclass(frozen=True, slots=True)
class MorrisGroupEffect:
    group: str
    mean: float | None
    mean_absolute: float | None
    sigma: float | None
    mean_absolute_half_width: float | None


@dataclass(frozen=True, slots=True)
class GroupedMorrisResult:
    effects: tuple[MorrisGroupEffect, ...]
    schema: str = GROUPED_MORRIS_SCHEMA


@dataclass(frozen=True, slots=True)
class GroupedSobolRowRole:
    base_sample: int
    matrix: str
    group: str | None


@dataclass(frozen=True, slots=True)
class GroupedSobolDesign:
    plan: SobolDesignPlan
    bounds: tuple[tuple[float, float], ...]
    grouping: SensitivityGrouping
    row_roles: tuple[GroupedSobolRowRole, ...]
    schema: str = GROUPED_SOBOL_DESIGN_SCHEMA


@dataclass(frozen=True, slots=True)
class GroupedMorrisRowRole:
    trajectory: int
    step: int
    group: str | None
    parameters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GroupedMorrisDesign:
    plan: MorrisDesignPlan
    bounds: tuple[tuple[float, float], ...]
    grouping: SensitivityGrouping
    row_roles: tuple[GroupedMorrisRowRole, ...]
    schema: str = GROUPED_MORRIS_DESIGN_SCHEMA


def grouped_sobol_samples(
    problem: SensitivityProblem,
    grouping: SensitivityGrouping,
    plan: SobolDesignPlan,
    seed: int | None,
) -> NDArray[np.float64]:
    from SALib.sample import sobol

    if len(grouping.names) == 1:
        # SALib's group detector treats one group as ungrouped. Obtain the
        # unchanged physical A/B base points through its public sampler, then
        # construct the joint group rows explicitly. No extra model rows run.
        physical: SensitivityProblem = {
            "num_vars": problem["num_vars"],
            "names": problem["names"],
            "bounds": problem["bounds"],
        }
        raw = np.asarray(
            sobol.sample(
                physical, plan.base_sample_count, calc_second_order=False, seed=seed
            ),
            dtype=float,
        )
        blocks = raw.reshape(
            plan.base_sample_count, problem["num_vars"] + 2, problem["num_vars"]
        )
        selected = [0, -1, 0, -1] if plan.calc_second_order else [0, -1, -1]
        return blocks[:, selected, :].reshape(plan.evaluated_rows, problem["num_vars"])
    raw = np.asarray(
        sobol.sample(
            problem,
            plan.base_sample_count,
            calc_second_order=plan.calc_second_order,
            seed=seed,
        ),
        dtype=float,
    )
    if raw.shape != (plan.evaluated_rows, problem["num_vars"]):
        raise ValueError("grouped Sobol sampler returned an unexpected shape")
    order = [grouping.native_names.index(name) for name in grouping.names]
    rows = [0, *(1 + index for index in order)]
    if plan.calc_second_order:
        rows.extend(1 + len(order) + index for index in order)
    rows.append(plan.rows_per_sample - 1)
    return raw.reshape(
        plan.base_sample_count, plan.rows_per_sample, problem["num_vars"]
    )[:, rows, :].reshape(plan.evaluated_rows, problem["num_vars"])


def _bounds(
    samples: NDArray[np.float64],
    parameters: tuple[str, ...],
    bounds: tuple[tuple[float, float], ...],
) -> NDArray[np.float64]:
    limits = np.asarray(bounds, dtype=float)
    if (
        limits.shape != (len(parameters), 2)
        or not np.all(np.isfinite(limits))
        or np.any(limits[:, 1] <= limits[:, 0])
        or not np.all(np.isfinite(samples))
    ):
        raise ValueError(
            "grouped design requires finite rows and ordered physical bounds"
        )
    normalized = np.asarray(
        (samples - limits[:, 0]) / (limits[:, 1] - limits[:, 0]), dtype=float
    )
    if np.any(normalized < -1e-10) or np.any(normalized > 1 + 1e-10):
        raise ValueError("grouped design falls outside its physical bounds")
    return normalized


def grouped_sobol_design(
    samples: NDArray[np.float64],
    parameters: tuple[str, ...],
    plan: SobolDesignPlan,
    bounds: tuple[tuple[float, float], ...],
    grouping: SensitivityGrouping,
) -> GroupedSobolDesign:
    if samples.shape != (
        plan.evaluated_rows,
        len(parameters),
    ) or plan.effective_group_count != len(grouping.names):
        raise ValueError("grouped Sobol design dimensions differ from the plan")
    _bounds(samples, parameters, bounds)
    roles: list[GroupedSobolRowRole] = []
    for base in range(plan.base_sample_count):
        block = samples[base * plan.rows_per_sample : (base + 1) * plan.rows_per_sample]
        a, b = block[0], block[-1]
        roles.append(GroupedSobolRowRole(base, "A", None))
        for matrix in ("AB", "BA") if plan.calc_second_order else ("AB",):
            for group_index, group in enumerate(grouping.names):
                expected = a.copy() if matrix == "AB" else b.copy()
                for column, owner in enumerate(grouping.parameter_groups):
                    if owner == group:
                        expected[column] = b[column] if matrix == "AB" else a[column]
                row = 1 + group_index + (len(grouping.names) if matrix == "BA" else 0)
                if not np.array_equal(block[row], expected):
                    raise ValueError(
                        "grouped Sobol hybrid row differs from group membership"
                    )
                roles.append(GroupedSobolRowRole(base, matrix, group))
        roles.append(GroupedSobolRowRole(base, "B", None))
    return GroupedSobolDesign(plan, bounds, grouping, tuple(roles))


def grouped_morris_design(
    samples: NDArray[np.float64],
    parameters: tuple[str, ...],
    plan: MorrisDesignPlan,
    bounds: tuple[tuple[float, float], ...],
    grouping: SensitivityGrouping,
) -> GroupedMorrisDesign:
    if samples.shape != (
        plan.evaluated_rows,
        len(parameters),
    ) or plan.effective_group_count != len(grouping.names):
        raise ValueError("grouped Morris design dimensions differ from the plan")
    normalized = _bounds(samples, parameters, bounds)
    grid = normalized * (plan.num_levels - 1)
    if not np.allclose(grid, np.rint(grid), rtol=0, atol=1e-7):
        raise ValueError("grouped Morris points differ from configured grid")
    delta = plan.num_levels / (2 * (plan.num_levels - 1))
    roles: list[GroupedMorrisRowRole] = []
    width = len(grouping.names) + 1
    for trajectory in range(plan.retained_trajectories):
        start = trajectory * width
        roles.append(GroupedMorrisRowRole(trajectory, 0, None, ()))
        seen: set[str] = set()
        for step in range(1, width):
            differences = normalized[start + step] - normalized[start + step - 1]
            changed = tuple(int(index) for index in np.flatnonzero(differences))
            if not changed:
                raise ValueError("grouped Morris step changes no inputs")
            group = grouping.parameter_groups[changed[0]]
            expected = tuple(
                index
                for index, owner in enumerate(grouping.parameter_groups)
                if owner == group
            )
            if (
                changed != expected
                or group in seen
                or not np.allclose(
                    np.abs(differences[list(changed)]), delta, rtol=1e-7, atol=1e-9
                )
            ):
                raise ValueError(
                    "grouped Morris step must change one complete group once"
                )
            seen.add(group)
            roles.append(
                GroupedMorrisRowRole(
                    trajectory,
                    step,
                    group,
                    tuple(parameters[index] for index in changed),
                )
            )
    return GroupedMorrisDesign(plan, bounds, grouping, tuple(roles))


def finite_group_value(value: float) -> float | None:
    return value if np.isfinite(value) else None


def grouped_sobol_result(
    values: NDArray[np.float64],
    estimates: NDArray[np.float64] | None,
    widths: NDArray[np.float64] | None,
    grouping: SensitivityGrouping,
) -> GroupedSobolResult:
    if values.shape != (4, len(grouping.names)):
        raise ValueError("grouped Sobol estimates differ from group count")
    effects = tuple(
        SobolGroupEffect(
            name, *(finite_group_value(float(value)) for value in values[:, index])
        )
        for index, name in enumerate(grouping.names)
    )
    pairs = None
    if estimates is not None and widths is not None:
        if (
            estimates.shape != (len(grouping.names), len(grouping.names))
            or widths.shape != estimates.shape
        ):
            raise ValueError("grouped Sobol pair matrices differ from group count")
        entries: list[GroupInteraction] = []
        for left, name in enumerate(grouping.names):
            for right in range(left + 1, len(grouping.names)):
                estimate = finite_group_value(float(estimates[left, right]))
                width = (
                    finite_group_value(float(widths[left, right]))
                    if estimate is not None
                    else None
                )
                if width is not None and width < 0:
                    raise ValueError("group interaction half-width cannot be negative")
                entries.append(
                    GroupInteraction(name, grouping.names[right], estimate, width)
                )
        pairs = tuple(entries)
    return GroupedSobolResult(effects, pairs)


def grouped_morris_result(
    values: NDArray[np.float64], grouping: SensitivityGrouping
) -> GroupedMorrisResult:
    if values.shape != (4, len(grouping.native_names)):
        raise ValueError("grouped Morris estimates differ from group count")
    effects: list[MorrisGroupEffect] = []
    for group in grouping.groups:
        column = grouping.native_names.index(group.name)
        mean, absolute, sigma, width = (
            finite_group_value(float(value)) for value in values[:, column]
        )
        if len(group.parameters) > 1:
            sigma = None
        effects.append(MorrisGroupEffect(group.name, mean, absolute, sigma, width))
    return GroupedMorrisResult(tuple(effects))
