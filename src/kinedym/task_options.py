"""Typed task overrides and the integer rule shared with the DSL checker."""

from __future__ import annotations

from math import isfinite
from typing import TypedDict


class MonteCarloOverrides(TypedDict, total=False):
    samples: int
    seed: int


class EstimationOverrides(TypedDict, total=False):
    draws: int
    tune: int
    chains: int
    max_draws: int
    seed: int


def is_integer_at_least(value: float, minimum: int) -> bool:
    if isinstance(value, int):
        return not isinstance(value, bool) and value >= minimum
    return isfinite(value) and value.is_integer() and value >= minimum
