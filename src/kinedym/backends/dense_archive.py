"""Versioned numeric coefficients for portable, solver-free trajectory queries."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kinedym.backends.dense_trajectory import DenseTrajectory, _DensePiece, _Jump
from kinedym.backends.native_dense_trajectory import _NativeDensePiece
from kinedym.result_bundle import canonical_json_bytes

DENSE_TRAJECTORY_SCHEMA = "kinedym.dense-trajectory/v1"
DENSE_TRAJECTORY_ROLE = "dense-trajectory"

# Each method has a fixed numeric interpretation and a bounded coefficient count.
_METHODS = {
    "RK23": ("rk-power", 4, 4),
    "RK45": ("rk-power", 5, 5),
    "DOP853": ("alternating", 8, 8),
    "Radau": ("radau-power", 4, 4),
    "BDF": ("newton", 2, 6),
    "LSODA": ("lsoda-power", 2, 13),
}


@dataclass(frozen=True, slots=True)
class _PortablePiece:
    t_min: float
    t_max: float
    basis: str
    centers: NDArray[np.float64]
    scales: NDArray[np.float64]
    coefficients: NDArray[np.float64]

    def __call__(self, times: NDArray[np.float64], /) -> NDArray[np.float64]:
        if self.basis == "native-nordsieck":
            return _NativeDensePiece(
                self.t_min,
                self.t_max,
                float(self.centers[0]),
                float(self.scales[0]),
                self.coefficients,
            )(times)
        offsets = (times - self.centers[:, None]) / self.scales[:, None]
        if self.basis == "lsoda-power":
            powers = offsets ** np.arange(len(self.coefficients))[:, None]
            return np.asarray(self.coefficients.T @ powers, dtype=np.float64)
        base, coefficients = self.coefficients[0], self.coefficients[1:]
        if self.basis == "alternating":
            x = offsets.T
            values = np.zeros((len(times), len(base)))
            for index, row in enumerate(reversed(coefficients)):
                values += row
                values *= x if index % 2 == 0 else 1 - x
            return np.asarray((values + base).T, dtype=np.float64)
        if self.basis != "newton":
            offsets = np.repeat(offsets, len(coefficients), axis=0)
        values = coefficients.T @ np.cumprod(offsets, axis=0)
        if self.basis == "rk-power":
            values *= self.scales[0]
        return np.asarray(values + base[:, None], dtype=np.float64)


def _portable(piece: _DensePiece, left: float, right: float) -> _PortablePiece:
    # Only the writer needs to recognize a SciPy implementation's classes.
    from scipy.integrate._ivp.bdf import BdfDenseOutput
    from scipy.integrate._ivp.lsoda import LsodaDenseOutput
    from scipy.integrate._ivp.radau import RadauDenseOutput
    from scipy.integrate._ivp.rk import Dop853DenseOutput, RkDenseOutput

    centers: ArrayLike
    scales: ArrayLike
    if isinstance(piece, _PortablePiece):
        return piece
    if isinstance(piece, _NativeDensePiece):
        basis = "native-nordsieck"
        centers, scales, coefficients = (
            [piece.center],
            [piece.scale],
            piece.coefficients,
        )
    elif isinstance(piece, LsodaDenseOutput):
        basis = "lsoda-power"
        centers, scales, coefficients = [piece.t], [piece.h], piece.yh.T
    elif isinstance(piece, BdfDenseOutput):
        basis = "newton"
        centers, scales, coefficients = piece.t_shift, piece.denom, piece.D
    elif isinstance(piece, Dop853DenseOutput):
        basis = "alternating"
        centers, scales = [piece.t_old], [piece.h]
        coefficients = np.vstack((piece.y_old, piece.F))
    elif isinstance(piece, (RkDenseOutput, RadauDenseOutput)):
        basis = "rk-power" if isinstance(piece, RkDenseOutput) else "radau-power"
        centers, scales = [piece.t_old], [piece.h]
        coefficients = np.vstack((piece.y_old, piece.Q.T))
    else:
        raise ValueError("dense interpolant has no supported portable representation")
    return _PortablePiece(
        left,
        right,
        basis,
        np.asarray(centers, dtype=np.float64),
        np.asarray(scales, dtype=np.float64),
        np.asarray(coefficients, dtype=np.float64),
    )


def encode_dense_trajectory(trajectory: DenseTrajectory) -> bytes:
    """Store local coefficients and resets without serializing solver objects."""
    pieces = tuple(
        _portable(piece, left, right)
        for piece, (left, right) in zip(
            trajectory._pieces, pairwise(trajectory._knots), strict=True
        )
    )
    return (
        canonical_json_bytes(
            {
                "schema": DENSE_TRAJECTORY_SCHEMA,
                "backend": trajectory.backend,
                "method": trajectory.method,
                "max_steps": trajectory.max_steps,
                "state_names": list(trajectory.state_names),
                "initial": list(trajectory._initial),
                "knots": list(trajectory._knots),
                "pieces": [
                    {
                        "basis": piece.basis,
                        "centers": piece.centers.tolist(),
                        "scales": piece.scales.tolist(),
                        "coefficients": piece.coefficients.tolist(),
                    }
                    for piece in pieces
                ],
                "jumps": [
                    [jump.time, list(jump.pre), list(jump.post)]
                    for jump in trajectory._jumps
                ],
            }
        )
        + b"\n"
    )


def _array(values: object, shape: tuple[int, ...]) -> NDArray[np.float64]:
    if not isinstance(values, list) or len(values) != shape[0]:
        raise ValueError("invalid dense trajectory array shape")
    if len(shape) == 1:
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in values
        ):
            raise ValueError("dense trajectory arrays must contain numbers")
        try:
            array = np.asarray(values, dtype=np.float64)
        except OverflowError as error:
            raise ValueError("dense trajectory arrays must be finite") from error
    else:
        array = np.asarray([_array(row, shape[1:]) for row in values], dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("dense trajectory arrays must be finite")
    array.setflags(write=False)
    return array


def _record(value: object, fields: set[str]) -> Mapping[str, object]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("invalid dense trajectory record")
    return value


def decode_dense_trajectory(data: bytes) -> DenseTrajectory:
    """Validate and reconstruct a trajectory without compiling or solving a model."""
    payload = _record(
        json.loads(data),
        {
            "schema",
            "backend",
            "method",
            "max_steps",
            "state_names",
            "initial",
            "knots",
            "pieces",
            "jumps",
        },
    )
    if payload["schema"] != DENSE_TRAJECTORY_SCHEMA:
        raise ValueError("unsupported dense trajectory schema")
    backend, method = payload["backend"], payload["method"]
    if not isinstance(backend, str) or not isinstance(method, str):
        raise ValueError("invalid dense trajectory backend or method")
    if backend == "native-lsoda" and method == "LSODA":
        basis, low, high = "native-nordsieck", 2, 13
    elif backend in {"scipy", "scipy-prepared"} and method in _METHODS:
        basis, low, high = _METHODS[method]
    else:
        raise ValueError("unsupported dense trajectory backend or method")
    names, budget = payload["state_names"], payload["max_steps"]
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("invalid dense trajectory state names")
    width = len(names)
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError("invalid dense trajectory step budget")
    records, times, resets = payload["pieces"], payload["knots"], payload["jumps"]
    if (
        not isinstance(records, list)
        or len(records) > budget
        or not isinstance(resets, list)
        or len(resets) > len(records) + 1
    ):
        raise ValueError("invalid dense trajectory step or reset count")
    knots = tuple(map(float, _array(times, (len(records) + 1,))))
    pieces = []
    for item, (left, right) in zip(records, pairwise(knots), strict=True):
        record = _record(item, {"basis", "centers", "scales", "coefficients"})
        rows = record["coefficients"]
        if (
            record["basis"] != basis
            or not isinstance(rows, list)
            or not low <= len(rows) <= high
        ):
            raise ValueError("invalid dense interpolation basis or order")
        size = len(rows) - 1 if basis == "newton" else 1
        centers = _array(record["centers"], (size,))
        scales = _array(record["scales"], (size,))
        if np.any(scales <= 0):
            raise ValueError("dense interpolation scales must be positive")
        pieces.append(
            _PortablePiece(
                left,
                right,
                basis,
                centers,
                scales,
                _array(rows, (len(rows), width)),
            )
        )
    jumps = []
    for reset in resets:
        if not isinstance(reset, list) or len(reset) != 3:
            raise ValueError("invalid dense trajectory reset")
        jumps.append(
            _Jump(
                float(_array(reset[:1], (1,))[0]),
                tuple(map(float, _array(reset[1], (width,)))),
                tuple(map(float, _array(reset[2], (width,)))),
            )
        )
    return DenseTrajectory(
        tuple(names),
        knots,
        tuple(pieces),
        tuple(map(float, _array(payload["initial"], (width,)))),
        backend,
        method,
        budget,
        tuple(jumps),
    )
