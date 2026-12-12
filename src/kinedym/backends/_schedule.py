from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import cast

from kinedym.ir import EventOperation

# The small epsilon nudge in repeat_until_count guards the boundary case
# where (until - first_time) / interval should land on an exact integer but
# floating-point division puts it just under (e.g. 8.999999999997 instead of
# 9.0), which would otherwise silently drop the last dose. Named so it can be
# pinned by a test against the value inlined into generate_module's generated
# standalone module (backends/scipy.py), which duplicates this function as a
# string literal rather than importing it -- the generated file is meant to
# run with no dependency on kinedym itself.
REPEAT_UNTIL_EPSILON = 1e-9


def repeat_until_count(first_time: float, until: float, interval: float) -> int:
    # Computing each dose time as first_time + index*interval (rather than
    # accumulating `current += interval` in a loop) avoids compounding
    # floating-point drift over a long schedule, which could otherwise add
    # or drop the final dose.
    if until < first_time:
        return 0
    return math.floor((until - first_time) / interval + REPEAT_UNTIL_EPSILON) + 1


TIME_TOLERANCE = 1e-15
# Limit the shift of a forcing edge to one millionth of the window.
WINDOW_COINCIDENCE_FRACTION = 1e-6


def apply_event_operation[Value](
    current: Value, operation: EventOperation, value: Value
) -> Value:
    if operation is EventOperation.ADD:
        return cast(Value, current + value)  # type: ignore[operator]
    if operation is EventOperation.MULTIPLY:
        return cast(Value, current * value)  # type: ignore[operator]
    return value


def time_eq(a: float, b: float) -> bool:
    # A computed events/checkpoint time and a caller-supplied `t_eval` point
    # come from independent floating-point computations, so they can be the
    # "same" nominal time without being bit-identical. Shared by both
    # backends' segmented solvers so an exact `==` bug fixed in one doesn't
    # silently persist in the other (see the 2026-09-02 round-2 review).
    return math.isclose(a, b, rel_tol=TIME_TOLERANCE, abs_tol=TIME_TOLERANCE)


#: Fraction of a discrete model's tick spacing within which a tick and an
#: output time coincide. It bounds the absolute schedule tolerance, so a tiny
#: spacing (e.g. 1e-16 h) cannot merge its first tick with time zero, and it
#: leaves the tolerance unchanged for any spacing above 1e-9.
TICK_COINCIDENCE_FRACTION = 1e-6


def discrete_tick_due(tick: float, target: float, every: float) -> bool:
    """Whether the discrete update at ``tick`` precedes output time ``target``."""
    tolerance = min(TIME_TOLERANCE, TICK_COINCIDENCE_FRACTION * every)
    return tick < target or math.isclose(
        tick, target, rel_tol=TIME_TOLERANCE, abs_tol=tolerance
    )


def time_lt(a: float, b: float) -> bool:
    return a < b and not time_eq(a, b)


def infusion_active(time: float, start: float, end: float) -> bool:
    """Whether a half-open forcing window contributes at ``time``.

    Use the post-boundary value at nominally equal times. Bound the snapping
    tolerance by the window width so short pulses retain distinct edges.
    """
    limit = (end - start) * WINDOW_COINCIDENCE_FRACTION
    after_start = time >= start or (start - time <= limit and time_eq(time, start))
    before_end = time < end and (end - time > limit or not time_eq(time, end))
    return after_start and before_end


# SciPy's Brent locator uses 4 machine epsilons for xtol and rtol.
# Allow that uncertainty on each of two independently located crossings.
ROOT_LOCALIZATION_EPSILON = 8.0 * math.ulp(1.0)


def root_time_tolerance(time: float) -> float:
    """Resolution for comparing roots on the numerical trajectory."""
    return ROOT_LOCALIZATION_EPSILON * (1.0 + abs(time))


def ordered_event_jumps[Value](
    events: Sequence[tuple[float, int, EventOperation, Value]],
) -> tuple[tuple[float, int, EventOperation, Value], ...]:
    """Group numerically equal times while preserving authored action order.

    Anchor each group at its earliest time to avoid chaining nearby but distinct
    boundaries. Keep source indices before sorting: raw floating-point ordering
    must not determine the order of simultaneous Add/Multiply/Replace actions.
    """
    ordered = sorted(enumerate(events), key=lambda item: item[1][0])
    result: list[tuple[float, int, EventOperation, Value]] = []
    start = 0
    while start < len(ordered):
        time = ordered[start][1][0]
        end = start + 1
        while end < len(ordered) and time_eq(ordered[end][1][0], time):
            end += 1
        for _, (_, target, operation, value) in sorted(
            ordered[start:end], key=lambda item: item[0]
        ):
            result.append((time, target, operation, value))
        start = end
    return tuple(result)


def align_event_checkpoints(
    checkpoints: Iterable[float], jump_times: Iterable[float]
) -> tuple[float, ...]:
    """Do not let a numerically equal input boundary report before a state jump."""
    jumps = sorted(jump_times)
    aligned: set[float] = set()
    for checkpoint in checkpoints:
        index = bisect_left(jumps, checkpoint)
        for jump in jumps[max(0, index - 1) : index + 1]:
            if time_eq(checkpoint, jump):
                checkpoint = jump
                break
        aligned.add(checkpoint)
    return tuple(sorted(aligned))


def validate_schedule_times(
    times: Sequence[float], *, event_name: str, kind: str
) -> None:
    # A `spikes`/`piecewise` schedule's row times must be finite and strictly
    # increasing. The checker rejects this at compile time when the times fold
    # to constants (CHECK057/CHECK061), but a time given by a parameter that is
    # only bound at solve time (e.g. varied in a Monte Carlo task) reaches here
    # unchecked -- a reversed or duplicate pair would otherwise build a
    # negative-width or overlapping input window and be silently mis-solved.
    for time in times:
        if not math.isfinite(time):
            msg = (
                f"event {event_name!r} has a non-finite `{kind}(...)` row "
                f"time ({time!r}); schedule times must be finite"
            )
            raise ValueError(msg)
    for earlier, later in pairwise(times):
        if not time_lt(earlier, later):
            msg = (
                f"event {event_name!r} has `{kind}(...)` row times that are "
                f"not strictly increasing ({earlier!r} then {later!r})"
            )
            raise ValueError(msg)


# Shared ODE solver tolerances: both backends must use the same values so a
# model isn't reported as "solved fine" by one and subtly wrong (or
# solver-failed) by the other purely because of a tolerance mismatch. SciPy's
# LSODA accepts rtol/atol in this shape.
SOLVER_RTOL = 1e-9
SOLVER_ATOL = 1e-12


def validate_observation_times(times: Sequence[float]) -> None:
    """Observation times are strictly increasing, finite, and relative to t=0."""
    if len(times) < 2 or any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError(
            "at least two finite nonnegative observation times are required"
        )
    if any(b <= a for a, b in pairwise(times)):
        raise ValueError("observation times must be strictly increasing")
