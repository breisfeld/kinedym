"""Structured numerical integration failures shared by solver backends."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from kinedym.source import SourceSpan


class IntegrationError(RuntimeError):
    """A failed solve with bounded, inspectable numerical context.

    Parameter values are deliberately omitted: callers can inspect the model
    and input mapping without placing large or sensitive arrays in an error.
    """

    def __init__(
        self,
        message: str,
        *,
        backend: str,
        method: str,
        interval: tuple[float, float] | None = None,
        last_finite_state: Sequence[float] | None = None,
        status: str | int | None = None,
        time: float | None = None,
        state_name: str | None = None,
        source_span: SourceSpan | None = None,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.method = method
        self.interval = interval
        self.last_finite_state = (
            None
            if last_finite_state is None
            else tuple(float(value) for value in last_finite_state)
        )
        self.status = status
        self.time = time
        self.state_name = state_name
        self.source_span = source_span


def last_finite_state(values: Any) -> tuple[float, ...] | None:
    """Return the last fully finite trajectory row, if one exists."""
    import numpy as np

    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        return None
    rows = array[np.all(np.isfinite(array), axis=1)]
    return tuple(float(value) for value in rows[-1]) if len(rows) else None
