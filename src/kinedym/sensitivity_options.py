"""Shared uncertainty contract for deterministic Sobol and Morris analyses."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, isfinite
from sys import maxsize

DEFAULT_BOOTSTRAP_RESAMPLES = 100
DEFAULT_CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_STREAM_POLICY = "sorted-metric-seedsequence/v1"
INTERVAL_SCOPE = "pointwise"


@dataclass(frozen=True, slots=True)
class MorrisPopulationConfirmationRequest:
    """Explicit extra random-trajectory budgets for an independent confirmation."""

    trajectories_per_batch: int
    batches: int

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("trajectories_per_batch", self.trajectories_per_batch, 1),
            ("batches", self.batches, 2),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")

    def to_json(self) -> dict[str, int]:
        return {
            "trajectories_per_batch": self.trajectories_per_batch,
            "batches": self.batches,
        }


@dataclass(frozen=True, slots=True)
class SensitivityUncertaintySettings:
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL

    def __post_init__(self) -> None:
        if (
            isinstance(self.bootstrap_resamples, bool)
            or not isinstance(self.bootstrap_resamples, int)
            or self.bootstrap_resamples < 2
        ):
            raise ValueError("bootstrap_resamples must be an integer of at least two")
        if (
            isinstance(self.confidence_level, bool)
            or not isinstance(self.confidence_level, (int, float))
            or not isfinite(self.confidence_level)
            or not 0 < self.confidence_level < 1
        ):
            raise ValueError(
                "confidence_level must be finite and strictly between zero and one"
            )


@dataclass(frozen=True, slots=True)
class SensitivityBootstrapStream:
    metric: str
    root_seed: int
    spawn_key: tuple[int, ...]
    bit_generator: str = "PCG64"


@dataclass(frozen=True, slots=True)
class MorrisDesignSettings:
    """Method-specific Morris controls; samples remains the candidate count."""

    num_levels: int = 4
    optimal_trajectories: int | None = None
    local_optimization: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_levels, bool)
            or not isinstance(self.num_levels, int)
            or self.num_levels < 2
            or self.num_levels % 2
        ):
            raise ValueError(
                "Morris num_levels must be an even integer of at least two"
            )
        if self.optimal_trajectories is not None and (
            isinstance(self.optimal_trajectories, bool)
            or not isinstance(self.optimal_trajectories, int)
            or self.optimal_trajectories < 2
        ):
            raise ValueError(
                "Morris optimal_trajectories must be an integer of at least two"
            )
        if not isinstance(self.local_optimization, bool):
            raise ValueError("Morris local_optimization must be true or false")

    def to_json(self) -> dict[str, object]:
        return {
            "num_levels": self.num_levels,
            "optimal_trajectories": self.optimal_trajectories,
            "local_optimization": self.local_optimization,
        }

    def selection(self, candidates: int) -> tuple[int, str, int | None]:
        if (
            isinstance(candidates, bool)
            or not isinstance(candidates, int)
            or candidates < 1
        ):
            raise ValueError(
                "Morris samples must be a positive integer candidate count"
            )
        retained = (
            self.optimal_trajectories
            if self.optimal_trajectories is not None
            else candidates
        )
        if retained > candidates:
            raise ValueError(
                "Morris optimal_trajectories cannot exceed samples "
                "(candidate trajectories)"
            )
        optimization = (
            "none"
            if retained == candidates
            else ("local" if self.local_optimization else "brute_force")
        )
        combinations = None
        if optimization == "brute_force":
            # These are SALib 1.5.2's own executable limits, checked before sampling.
            if retained > 10:
                raise ValueError(
                    "Morris brute-force selection supports at most ten "
                    "retained trajectories"
                )
            combinations = comb(candidates, retained)
            if combinations >= maxsize:
                raise ValueError(
                    "Morris brute-force number of combinations is too large"
                )
        return retained, optimization, combinations

    def resolve(
        self,
        candidates: int,
        parameter_count: int,
        metric_count: int,
        *,
        group_count: int | None = None,
    ) -> MorrisDesignPlan:
        if parameter_count < 1 or metric_count < 1:
            raise ValueError("Morris design requires parameters and metrics")
        retained, optimization, combinations = self.selection(candidates)
        effective = parameter_count if group_count is None else group_count
        if effective < 1 or effective > parameter_count:
            raise ValueError("invalid effective Morris group count")
        rows = retained * (effective + 1)
        return MorrisDesignPlan(
            num_levels=self.num_levels,
            optimal_trajectories=self.optimal_trajectories,
            local_optimization=self.local_optimization,
            optimization=optimization,
            candidate_trajectories=candidates,
            retained_trajectories=retained,
            physical_parameter_count=parameter_count,
            effective_group_count=effective,
            evaluated_rows=rows,
            retained_array_bytes=rows * (parameter_count + metric_count) * 8,
            candidate_design_bytes=candidates * (effective + 1) * parameter_count * 8,
            selection_combinations=combinations,
        )


@dataclass(frozen=True, slots=True)
class MorrisDesignPlan:
    num_levels: int
    optimal_trajectories: int | None
    local_optimization: bool
    optimization: str
    candidate_trajectories: int
    retained_trajectories: int
    physical_parameter_count: int
    effective_group_count: int
    evaluated_rows: int
    retained_array_bytes: int
    candidate_design_bytes: int
    selection_combinations: int | None

    @property
    def summary(self) -> tuple[str, ...]:
        lines = (
            f"Morris: {self.num_levels} grid levels; "
            f"{self.candidate_trajectories} candidate trajectories; "
            f"{self.retained_trajectories} retained; "
            f"selection: {self.optimization.replace('_', ' ')}.",
            f"Expected model evaluation rows: {self.evaluated_rows}.",
            "Retained numeric design/metric arrays: "
            f"{self.retained_array_bytes:,} bytes "
            "(excludes JSON, provenance and bootstrap storage).",
            f"Candidate numeric design: {self.candidate_design_bytes:,} bytes "
            "before selection.",
        )
        if self.selection_combinations is not None:
            return (
                *lines,
                f"Brute-force selection considers {self.selection_combinations:,} "
                "trajectory combinations.",
            )
        return lines


@dataclass(frozen=True, slots=True)
class SobolDesignSettings:
    """Method-specific Sobol settings; interactions require an expanded design."""

    calc_second_order: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.calc_second_order, bool):
            raise ValueError("Sobol calc_second_order must be true or false")

    def to_json(self) -> dict[str, object]:
        return {"calc_second_order": self.calc_second_order}

    def resolve(
        self,
        samples: int,
        parameter_count: int,
        metric_count: int,
        *,
        group_count: int | None = None,
    ) -> SobolDesignPlan:
        if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
            raise ValueError(
                "Sobol samples must be a positive integer base sample count"
            )
        if parameter_count < 1 or metric_count < 1:
            raise ValueError("Sobol design requires parameters and metrics")
        effective = parameter_count if group_count is None else group_count
        if effective < 1 or effective > parameter_count:
            raise ValueError("invalid effective Sobol group count")
        rows_per_sample = 2 * effective + 2 if self.calc_second_order else effective + 2
        rows = samples * rows_per_sample
        return SobolDesignPlan(
            self.calc_second_order,
            samples,
            parameter_count,
            effective,
            rows_per_sample,
            rows,
            rows * (parameter_count + metric_count) * 8,
        )


@dataclass(frozen=True, slots=True)
class SobolDesignPlan:
    calc_second_order: bool
    base_sample_count: int
    physical_parameter_count: int
    effective_group_count: int
    rows_per_sample: int
    evaluated_rows: int
    retained_array_bytes: int

    @property
    def summary(self) -> tuple[str, ...]:
        status = "enabled" if self.calc_second_order else "disabled"
        return (
            f"Sobol: {self.base_sample_count} base samples; "
            f"second-order interactions {status}; "
            f"{self.rows_per_sample} rows per base sample.",
            f"Expected model evaluation rows: {self.evaluated_rows}.",
            "Retained numeric design/metric arrays: "
            f"{self.retained_array_bytes:,} bytes "
            "(excludes JSON, provenance and bootstrap storage).",
        )


def validate_sobol_replication_budgets(base_samples: int, replicates: int) -> None:
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, int)
        or replicates < 2
    ):
        raise ValueError("Sobol replicates must be an integer of at least two")
    if (
        isinstance(base_samples, bool)
        or not isinstance(base_samples, int)
        or base_samples < 2
        or base_samples & (base_samples - 1)
    ):
        raise ValueError(
            "replicated Sobol samples must be a power of two of at least two"
        )


def validate_sobol_workers(workers: int) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("replicated Sobol workers must be a positive integer")
