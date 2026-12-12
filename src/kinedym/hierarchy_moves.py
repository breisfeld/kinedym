"""Likelihood-preserving moves for additive hierarchies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


def _validate_shift(
    name: str, coordinates: tuple[int, ...], dimensions: int, proposal_sd: float
) -> None:
    if (
        not name
        or len(coordinates) < 2
        or len(set(coordinates)) != len(coordinates)
        or any(not isinstance(i, int) or not 0 <= i < dimensions for i in coordinates)
    ):
        raise ValueError("hierarchy shift requires distinct valid coordinates")
    if not np.isfinite(proposal_sd) or proposal_sd <= 0:
        raise ValueError("hierarchy shift proposal_sd must be finite and positive")


@dataclass(frozen=True, slots=True)
class HierarchyLocationShift:
    """Shift a location and compensate all its immediate group effects.

    For fixed scale w, x += delta and eta -= delta/w leave x+w*eta
    unchanged. Delta is drawn from a fixed symmetric Normal distribution.
    The map has determinant one, including when log(w) is a sampled coordinate:
    that coordinate is unchanged and the Jacobian is triangular. Thus the full
    target-density difference is the complete Metropolis log acceptance ratio.
    An intermediate group's location is itself a standardized effect. In that
    case, its own log scale converts delta to the corresponding offset change.
    Ordinary updates remain necessary; this move alone is not irreducible.
    """

    name: str
    location: int
    effects: tuple[int, ...]
    log_scale: int | None = None
    fixed_scale: float = 1.0
    proposal_sd: float = 0.25
    location_log_scale: int | None = None
    squared_jump_stat: ClassVar[str] = "retained_location_squared_jump"

    def validate(self, dimensions: int) -> None:
        if not self.effects:
            raise ValueError("location shift requires at least one group effect")
        indices = (self.location, *self.effects)
        if self.log_scale is not None:
            indices += (self.log_scale,)
        if self.location_log_scale is not None:
            indices += (self.location_log_scale,)
        _validate_shift(self.name, indices, dimensions, self.proposal_sd)
        if not np.isfinite(self.fixed_scale) or self.fixed_scale <= 0:
            raise ValueError("location shift fixed_scale must be finite and positive")

    def log_jacobian(self, _delta: float) -> float:
        return 0.0

    def propose(self, position: np.ndarray, delta: float) -> np.ndarray:
        proposal = position.copy()
        with np.errstate(
            over="ignore", under="ignore", divide="ignore", invalid="ignore"
        ):
            scale = (
                self.fixed_scale
                if self.log_scale is None
                else np.exp(position[self.log_scale])
            )
            location_scale = (
                1.0
                if self.location_log_scale is None
                else np.exp(position[self.location_log_scale])
            )
            proposal[self.location] += delta / location_scale
            proposal[list(self.effects)] -= delta / scale
        return proposal


@dataclass(frozen=True, slots=True)
class HierarchyScaleShift:
    """Change log scale while holding the physical group effects fixed.

    The forward move adds delta to log(omega) and multiplies standardized
    effects by exp(-delta). Its inverse uses -delta. The symmetric normal
    proposal contributes no density ratio. The log absolute determinant of
    the joint map on the position and signed proposal is -n_groups * delta.
    """

    name: str
    log_scale: int
    effects: tuple[int, ...]
    proposal_sd: float = 0.5
    squared_jump_stat: ClassVar[str] = "retained_log_scale_squared_jump"

    def validate(self, dimensions: int) -> None:
        _validate_shift(
            self.name, (self.log_scale, *self.effects), dimensions, self.proposal_sd
        )

    def log_jacobian(self, delta: float) -> float:
        return -len(self.effects) * delta

    def propose(self, position: np.ndarray, delta: float) -> np.ndarray:
        proposal = position.copy()
        proposal[self.log_scale] += delta
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            proposal[list(self.effects)] *= np.exp(-delta)
        return proposal


type HierarchyShift = HierarchyLocationShift | HierarchyScaleShift
