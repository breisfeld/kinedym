"""Validated integration settings shared by DSL inspection and execution."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kinedym.backends._schedule import SOLVER_ATOL, SOLVER_RTOL
from kinedym.capabilities import SCIPY_METHODS as SCIPY_METHODS
from kinedym.capabilities import VECTORIZED_METHODS as VECTORIZED_METHODS
from kinedym.solver_tolerances import (
    AbsoluteTolerance,
    SensitivityAbsoluteTolerance,
    freeze_absolute_tolerance,
    freeze_sensitivity_tolerance,
)


@dataclass(frozen=True, slots=True)
class ScipySolverOptions:
    """Integrator settings for ``solve_model``.

    ``method``/``rtol``/``atol`` are passed to ``scipy.integrate.solve_ivp``
    (the default matches the shared ``SOLVER_RTOL``/``SOLVER_ATOL`` used by
    both backends). ``fixed_step`` switches to a hand-rolled explicit-Euler
    loop with that step size -- the mode discrete-time models need.
    """

    method: str = "LSODA"
    rtol: float = SOLVER_RTOL
    atol: float | Sequence[float] | Mapping[str, float] = SOLVER_ATOL
    fixed_step: float | None = None
    max_step: float = np.inf
    first_step: float | None = None
    jac: Any = None
    jac_sparsity: Any = None
    lband: int | None = None
    uband: int | None = None
    vectorized: bool = field(default=False, metadata={"omit_when_default": True})
    min_step: float = field(default=0.0, metadata={"omit_when_default": True})

    def __post_init__(self) -> None:
        if self.method not in SCIPY_METHODS:
            raise ValueError(
                f"unknown SciPy method {self.method!r}; expected one of "
                f"{', '.join(sorted(SCIPY_METHODS))}"
            )
        if not np.isfinite(self.rtol) or self.rtol <= 0:
            raise ValueError(
                f"solver rtol must be finite and positive, got {self.rtol!r}"
            )
        tolerances = (
            list(self.atol.values())
            if isinstance(self.atol, Mapping)
            else np.asarray(self.atol, dtype=float)
        )
        atol_array = np.asarray(tolerances, dtype=float)
        if (
            atol_array.ndim > 1
            or np.any(~np.isfinite(atol_array))
            or np.any(atol_array <= 0)
        ):
            raise ValueError("solver atol must contain finite positive values")
        if self.fixed_step is not None and (
            not np.isfinite(self.fixed_step) or self.fixed_step <= 0
        ):
            raise ValueError(
                f"solver fixed_step must be finite and positive, "
                f"got {self.fixed_step!r}"
            )
        if np.isnan(self.max_step) or self.max_step <= 0:
            raise ValueError("solver max_step must be positive")
        if not isinstance(self.vectorized, bool):
            raise ValueError("solver vectorized must be boolean")
        if self.vectorized and (
            self.method not in VECTORIZED_METHODS or self.fixed_step is not None
        ):
            raise ValueError("vectorized RHS requires adaptive Radau or BDF")
        if (
            isinstance(self.min_step, (bool, np.bool_))
            or not np.isfinite(self.min_step)
            or self.min_step < 0
        ):
            raise ValueError("solver min_step must be finite and nonnegative")
        if self.min_step > 0:
            if self.method != "LSODA" or self.fixed_step is not None:
                raise ValueError("positive min_step requires adaptive LSODA")
            if self.min_step > self.max_step or (
                self.first_step is not None and self.min_step > self.first_step
            ):
                raise ValueError("min_step cannot exceed max_step or first_step")
        if self.first_step is not None and (
            not np.isfinite(self.first_step) or self.first_step <= 0
        ):
            raise ValueError("solver first_step must be finite and positive")
        if self.jac is not None and self.method not in {"LSODA", "Radau", "BDF"}:
            raise ValueError("solver jac requires LSODA, Radau, or BDF")
        if self.jac is not None and self.method == "LSODA" and not callable(self.jac):
            raise ValueError("solver LSODA jac must be callable")
        if self.jac_sparsity is not None and self.method not in {"Radau", "BDF"}:
            raise ValueError("solver jac_sparsity requires Radau or BDF")
        if self.jac_sparsity is not None and self.jac is not None:
            raise ValueError("solver jac_sparsity cannot be combined with jac")
        if (self.lband is None) != (self.uband is None):
            raise ValueError("solver lband and uband must be supplied together")
        if self.lband is not None:
            if self.method != "LSODA":
                raise ValueError("solver lband/uband require LSODA")
            if (
                not isinstance(self.lband, int)
                or isinstance(self.lband, bool)
                or self.lband < 0
                or not isinstance(self.uband, int)
                or isinstance(self.uband, bool)
                or self.uband < 0
            ):
                raise ValueError("solver lband and uband must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class NativeValueSolverOptions:
    """Value-only LSODA settings for forward analyses and gradient-free estimation."""

    rtol: float = 1e-9
    atol: AbsoluteTolerance = 1e-12
    max_step: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.rtol) or self.rtol <= 0:
            raise ValueError("native value-only rtol must be finite and positive")
        object.__setattr__(self, "atol", freeze_absolute_tolerance(self.atol))
        if self.max_step is not None and (
            not math.isfinite(self.max_step) or self.max_step <= 0
        ):
            raise ValueError("native value-only max_step must be finite and positive")


@dataclass(frozen=True, slots=True)
class NativeNutsSolverOptions:
    """Backend and tolerances used by the bounded native gradient target."""

    rtol: float = 1e-9
    atol: AbsoluteTolerance = 1e-12
    sensitivity_rtol: float | None = None
    sensitivity_atol: SensitivityAbsoluteTolerance | None = None
    sensitivity_linear_solver: str = "shared_state"
    max_step: float | None = None

    def __post_init__(self) -> None:
        if self.sensitivity_rtol is None:
            object.__setattr__(self, "sensitivity_rtol", 1e-7)
        object.__setattr__(self, "atol", freeze_absolute_tolerance(self.atol))
        object.__setattr__(
            self,
            "sensitivity_atol",
            freeze_sensitivity_tolerance(
                1e-9 if self.sensitivity_atol is None else self.sensitivity_atol
            ),
        )
        if self.sensitivity_linear_solver not in {"dense_augmented", "shared_state"}:
            raise ValueError("unknown native NUTS sensitivity linear solver")
        if not math.isfinite(self.rtol) or self.rtol <= 0:
            raise ValueError("native NUTS rtol must be finite and positive")
        if self.sensitivity_rtol is not None and (
            not math.isfinite(self.sensitivity_rtol) or self.sensitivity_rtol <= 0
        ):
            raise ValueError("native NUTS sensitivity_rtol must be finite and positive")
        if self.max_step is not None and (
            not math.isfinite(self.max_step) or self.max_step <= 0
        ):
            raise ValueError("native NUTS max_step must be finite and positive")
