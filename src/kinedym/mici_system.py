"""Bound Mici cache identities to the lifetime of one sampling call."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import ReferenceType, ref

import numpy as np

if TYPE_CHECKING:
    from mici.matrices import PositiveDefiniteMatrix
    from mici.systems import EuclideanMetricSystem


@dataclass(frozen=True, slots=True)
class MiciSystemOwner:
    system: EuclideanMetricSystem
    _release_copies: Callable[[], None]

    @contextmanager
    def sampling(self) -> Iterator[None]:
        """Keep stage identities live until returned states have been detached."""
        try:
            yield
        finally:
            self._release_copies()


def owned_mici_system(
    value: Callable[[np.ndarray], float],
    gradient: Callable[[np.ndarray], tuple[np.ndarray, float]],
    *,
    metric: np.ndarray | PositiveDefiniteMatrix | None = None,
) -> MiciSystemOwner:
    """Keep warmup-stage System ids unique while their cached states are live.

    Mici deep-copies transitions at every stage, but state cache keys contain
    id(system), not an owning reference. Retain every system copy until this
    sampling scope ends. Returned states must first be detached from caches.
    Copies refer weakly to their owner, so the native
    target and callback closures are released when the caller's systems die.
    Mici remains lazily imported for non-Mici execution paths.
    """
    from mici.systems import EuclideanMetricSystem

    class OwnedSystem(EuclideanMetricSystem):
        def __init__(
            self,
            value: Callable[[np.ndarray], float],
            gradient: Callable[[np.ndarray], tuple[np.ndarray, float]],
            metric: np.ndarray | PositiveDefiniteMatrix | None,
            owner: OwnedSystem | None = None,
        ) -> None:
            super().__init__(value, grad_neg_log_dens=gradient, metric=metric)
            self._value_callback = value
            self._gradient_callback = gradient
            self._owner: ReferenceType[OwnedSystem] = ref(
                self if owner is None else owner
            )
            self._owned_copies: list[OwnedSystem] = []

        def __deepcopy__(self, memo: dict[int, object]) -> OwnedSystem:
            # deepcopy's memo is a heterogeneous identity table. We only add
            # our established System copy; no unknown memo values are read.
            owner = self._owner()
            if owner is None:
                raise RuntimeError("Mici stage system outlived its sampling owner")
            copied = OwnedSystem(
                self._value_callback,
                self._gradient_callback,
                deepcopy(self.metric, memo),
                owner,
            )
            memo[id(self)] = copied
            owner._owned_copies.append(copied)
            return copied

    system = OwnedSystem(value, gradient, metric)
    return MiciSystemOwner(system, system._owned_copies.clear)
