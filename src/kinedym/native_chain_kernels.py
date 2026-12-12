"""Data-only kernel geometry for independently adapted native Mici chains."""

import math
from dataclasses import dataclass

LEGACY_HMC_TRAJECTORY_LENGTH = math.tau
HMC_GEOMETRY_REQUIRED = (
    "hmc requires explicit num_steps or trajectory_length; "
    "use nuts for automatic trajectory selection"
)


@dataclass(frozen=True, slots=True)
class NativeNutsKernel:
    max_tree_depth: int

    def __post_init__(self) -> None:
        if self.max_tree_depth < 1:
            raise ValueError("max_tree_depth must be positive")


@dataclass(frozen=True, slots=True)
class NativeHmcKernel:
    num_steps: int | None = None
    trajectory_length: float | None = None
    step_size: float = 1.0

    def __post_init__(self) -> None:
        if self.num_steps is not None and self.trajectory_length is not None:
            raise ValueError("HMC accepts trajectory_length or num_steps, not both")
        if self.num_steps is not None and self.num_steps < 1:
            raise ValueError("num_steps must be positive")
        if self.trajectory_length is not None and (
            not math.isfinite(self.trajectory_length) or self.trajectory_length <= 0
        ):
            raise ValueError("trajectory_length must be finite and positive")
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        if self.num_steps is None and self.trajectory_length is None:
            raise ValueError(HMC_GEOMETRY_REQUIRED)

    @property
    def effective_trajectory_length(self) -> float | None:
        if self.num_steps is not None:
            return None
        return self.trajectory_length


@dataclass(frozen=True, slots=True)
class NativeRandomHmcKernel:
    min_steps: int | None = None
    max_steps: int | None = None
    step_size: float = 1.0

    def __post_init__(self) -> None:
        if (self.min_steps is None) != (self.max_steps is None):
            raise ValueError("random_hmc accepts min_steps and max_steps together")
        if (
            self.min_steps is not None
            and self.max_steps is not None
            and (self.min_steps < 1 or self.max_steps <= self.min_steps)
        ):
            raise ValueError(
                "random HMC step bounds must satisfy 1 <= min_steps < max_steps"
            )
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")

    @property
    def step_bounds(self) -> tuple[int, int] | None:
        if self.min_steps is None or self.max_steps is None:
            return None
        return self.min_steps, self.max_steps


type NativeChainKernel = NativeNutsKernel | NativeHmcKernel | NativeRandomHmcKernel
