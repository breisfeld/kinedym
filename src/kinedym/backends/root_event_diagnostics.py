"""Shared diagnostics for root-event traces from ODE backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kinedym.ir import ModelIR

type RootEventTrace = tuple[tuple[float, str], ...]
type EventSignatureClassifier = Callable[[Mapping[str, float]], tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class RootEventOccurrence:
    """One root reset applied during a model solve."""

    time: float
    name: str


def terminal_root_occurrence(
    model: ModelIR, trace: Sequence[RootEventOccurrence]
) -> RootEventOccurrence | None:
    terminal_names = {event.name for event in model.root_events if event.terminal}
    return next(
        (event for event in reversed(trace) if event.name in terminal_names), None
    )


@dataclass(frozen=True, slots=True)
class RootEventDiagnostics:
    """Event-sequence and local ordering-boundary information for one solve."""

    event_signature: tuple[str, ...]
    closest_competing_event_gap: tuple[float, str, str] | None

    def is_near_event_order_boundary(self, tolerance: float) -> bool:
        """Whether competing roots are within a caller-selected time gap."""
        if not isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("event-order tolerance must be finite and nonnegative")
        gap = self.closest_competing_event_gap
        return gap is not None and gap[0] <= tolerance


@dataclass(frozen=True, slots=True)
class EventRegimeBoundaryBracket:
    """A bracket for a signature change along a parameter-space line segment."""

    left_fraction: float
    right_fraction: float
    left_signature: tuple[str, ...]
    right_signature: tuple[str, ...]


def locate_event_regime_boundary(
    classify: EventSignatureClassifier,
    left_parameters: Mapping[str, float],
    right_parameters: Mapping[str, float],
    *,
    fraction_tolerance: float = 1e-6,
    max_iterations: int = 64,
) -> EventRegimeBoundaryBracket:
    """Bisect a two-regime boundary along the line between two parameter sets.

    The classifier is typically a model solve returning its ``event_signature``.
    This locates a boundary on the supplied path; it does not measure global
    distance to the boundary or establish that no other regimes exist nearby.
    """
    if not isfinite(fraction_tolerance) or not 0.0 < fraction_tolerance < 1.0:
        raise ValueError("fraction tolerance must be finite and between zero and one")
    if max_iterations < 1:
        raise ValueError("maximum boundary-search iterations must be positive")
    if not left_parameters or left_parameters.keys() != right_parameters.keys():
        raise ValueError("boundary endpoints must have the same non-empty parameters")
    names = tuple(sorted(left_parameters))
    left = {name: float(left_parameters[name]) for name in names}
    right = {name: float(right_parameters[name]) for name in names}
    if not all(isfinite(value) for value in (*left.values(), *right.values())):
        raise ValueError("boundary endpoint parameters must be finite")

    left_signature = classify(left)
    right_signature = classify(right)
    if left_signature == right_signature:
        raise ValueError("boundary endpoints must have different event signatures")
    left_fraction = 0.0
    right_fraction = 1.0

    for _ in range(max_iterations):
        if right_fraction - left_fraction <= fraction_tolerance:
            break
        midpoint = (left_fraction + right_fraction) / 2.0
        parameters = {
            name: left[name] + midpoint * (right[name] - left[name]) for name in names
        }
        signature = classify(parameters)
        if signature == left_signature:
            left_fraction = midpoint
        elif signature == right_signature:
            right_fraction = midpoint
        else:
            raise ValueError(
                f"boundary path encountered a third event signature: {signature!r}"
            )

    return EventRegimeBoundaryBracket(
        left_fraction=left_fraction,
        right_fraction=right_fraction,
        left_signature=left_signature,
        right_signature=right_signature,
    )


def event_occupancy_from_signatures(
    signatures: Sequence[Sequence[str]],
) -> dict[str, int]:
    """Count draws whose event sequence includes each named root.

    Repeated firings inside one draw count once. A missing name has occupancy
    zero only after the caller supplies that name; this helper returns the
    observed names.
    """
    occupancy: dict[str, int] = {}
    for signature in signatures:
        for name in set(signature):
            occupancy[name] = occupancy.get(name, 0) + 1
    return occupancy


def diagnose_root_events(
    events: tuple[RootEventOccurrence, ...],
) -> RootEventDiagnostics:
    """Summarize a backend-independent root-event trace."""
    ordered = sorted(events, key=lambda event: event.time)
    candidates = (
        (later.time - earlier.time, earlier.name, later.name)
        for earlier, later in pairwise(ordered)
        if earlier.name != later.name
    )
    return RootEventDiagnostics(
        event_signature=tuple(event.name for event in events),
        closest_competing_event_gap=min(candidates, default=None),
    )


def root_event_occurrences(trace: RootEventTrace) -> tuple[RootEventOccurrence, ...]:
    """Convert a native ``(time, name)`` trace to shared event records."""
    return tuple(RootEventOccurrence(time, name) for time, name in trace)
