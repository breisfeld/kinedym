"""Queries of owned Nordsieck history from the native LSODA value backend."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kinedym.backends.dense_trajectory import DenseTrajectory, _Jump


@dataclass(frozen=True, slots=True)
class _NativeDensePiece:
    t_min: float
    t_max: float
    center: float
    scale: float
    coefficients: NDArray[np.float64]

    def __call__(self, times: NDArray[np.float64], /) -> NDArray[np.float64]:
        # liblsoda's intdy uses Horner evaluation in these coordinates. Its
        # hard-stop return uses the center state for a rounded nominal time.
        scaled = (np.minimum(times, self.center) - self.center) / self.scale
        return np.asarray(
            np.polynomial.polynomial.polyval(scaled, self.coefficients),
            dtype=np.float64,
        )


def build_native_trajectory(
    state_names: tuple[str, ...],
    history: NDArray[np.float64],
    initial: NDArray[np.float64],
    interval: NDArray[np.float64],
    max_steps: int,
) -> DenseTrajectory:
    """Read the step and reset records emitted by the generated dense solve."""
    history.setflags(write=False)
    if not np.isfinite(history).all():
        raise ValueError("native dense history contains non-finite values")
    start, stop = map(float, interval)
    knots = [start]
    pieces: list[_NativeDensePiece] = []
    jumps: list[_Jump] = []
    width = len(state_names)
    offset = 0
    while offset < len(history):
        order = float(history[offset])
        if order == -1:
            end = offset + 2 + 2 * width
            if end > len(history):
                raise ValueError("incomplete native dense reset record")
            time = float(history[offset + 1])
            if time != knots[-1]:
                raise ValueError("native dense reset is outside its step boundary")
            pre = tuple(map(float, history[offset + 2 : end - width]))
            post = tuple(map(float, history[end - width : end]))
            if jumps and jumps[-1].time == time:
                pre = jumps.pop().pre
            jumps.append(_Jump(time, pre, post))
        else:
            if not order.is_integer() or not 1 <= order <= 12:
                raise ValueError("invalid native dense interpolation order")
            rows = int(order) + 1
            end = offset + 4 + rows * width
            if end > len(history):
                raise ValueError("incomplete native dense step record")
            right, center, scale = map(float, history[offset + 1 : offset + 4])
            if scale <= 0.0:
                raise ValueError("invalid native dense interpolation scale")
            coefficients = history[offset + 4 : end].reshape(rows, width)
            pieces.append(
                _NativeDensePiece(knots[-1], right, center, scale, coefficients)
            )
            knots.append(right)
        offset = end
    if knots[-1] != stop:
        raise ValueError("native dense history does not cover the completed interval")
    return DenseTrajectory(
        state_names,
        tuple(knots),
        tuple(pieces),
        tuple(map(float, initial)),
        "native-lsoda",
        "LSODA",
        max_steps,
        tuple(jumps),
    )
