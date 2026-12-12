"""Typed helpers shared by event checking and semantic lowering."""

from __future__ import annotations

from kinedym.ir import EventOperation


def parse_event_operation(value: str | None) -> EventOperation | None:
    """Return the declared event operation, or ``None`` for invalid text."""
    if value is None:
        return EventOperation.ADD
    # Operations are case-insensitive: `add` and `Add` name the same operation.
    return next(
        (
            operation
            for operation in EventOperation
            if operation.value.lower() == value.lower()
        ),
        None,
    )
