"""Bounded, in-memory interpolation for adaptive ODE solves.

Queries always return (time, state). The explicit column adapter is provided for
consumers using the generated backend's established (state, time) orientation.
Local interpolants terminate at input boundaries and state resets.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal, Never, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import DenseOutput, OdeSolution, OdeSolver

from kinedym.backends._schedule import time_eq
from kinedym.backends.errors import IntegrationError, last_finite_state
from kinedym.forcing import forcing_calls
from kinedym.instrumentation import record_solve_ivp_result
from kinedym.ir import ModelIR
from kinedym.stochastic_outputs import has_random_outputs


@dataclass(frozen=True, slots=True)
class DenseOutputOptions:
    """Opt into capture of at most ``max_steps`` local interpolants.

    This bounds the number of retained steps, not process RSS. Storage scales
    with state count and the selected method's interpolation order. The limit
    is checked before advancing another step; exceeding it fails the solve.
    """

    max_steps: int = 10_000

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, int)
            or self.max_steps <= 0
        ):
            raise ValueError("dense max_steps must be a positive integer")


def validate_dense_model(
    model: ModelIR, *, fixed_step: float | None, prepared: bool = False
) -> None:
    """Fail before solver creation for unsupported models."""
    if (
        fixed_step is not None
        or not model.states
        or model.discrete_system is not None
        or has_random_outputs(model)
    ):
        raise ValueError(
            "dense capture requires an adaptive deterministic model with states "
            "and no stochastic outputs"
        )
    if prepared and (model.events or model.root_events or forcing_calls(model)):
        raise ValueError(
            "prepared dense capture requires a model without scheduled or root events "
            "or forcing constructs; use solve_model"
        )


@dataclass(frozen=True, slots=True)
class _Jump:
    time: float
    pre: tuple[float, ...]
    post: tuple[float, ...]


class _DensePiece(Protocol):
    @property
    def t_min(self) -> float: ...

    @property
    def t_max(self) -> float: ...

    def __call__(self, times: NDArray[np.float64], /) -> NDArray[np.float64]: ...


@dataclass(frozen=True, slots=True, eq=False)
class DenseTrajectory:
    """Complete trajectory over ``interval``, held only in memory.

    Sample order and duplicates are preserved. Empty queries have shape
    ``(0, len(state_names))``. No extrapolation or solver rerun is permitted.
    Pre/post selects the state at the exact time of a reset. Coefficients are
    private and each returned array is independently owned by its caller.
    """

    state_names: tuple[str, ...]
    _knots: tuple[float, ...] = field(repr=False)
    _pieces: tuple[_DensePiece, ...] = field(repr=False)
    _initial: tuple[float, ...] = field(repr=False)
    backend: str
    method: str
    max_steps: int
    _jumps: tuple[_Jump, ...] = field(default=(), repr=False)
    _search_knots: NDArray[np.float64] = field(init=False, repr=False)
    _jump_times: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        DenseOutputOptions(self.max_steps)
        if (
            not self.state_names
            or len(set(self.state_names)) != len(self.state_names)
            or len(self._initial) != len(self.state_names)
            or not np.isfinite(self._initial).all()
            or not self._knots
            or not np.isfinite(self._knots).all()
            or len(self._pieces) != len(self._knots) - 1
            or len(self._pieces) > self.max_steps
            or any(
                right <= left
                for left, right in zip(self._knots[:-1], self._knots[1:], strict=True)
            )
        ):
            raise ValueError("invalid or incomplete dense trajectory")
        for index, piece in enumerate(self._pieces):
            left, right = self._knots[index : index + 2]
            # A located root can end the retained interval before the
            # polynomial's original right endpoint.
            if piece.t_min != left or not right <= piece.t_max < np.inf:
                raise ValueError("dense interpolants must cover consecutive steps")
        jump_times = tuple(jump.time for jump in self._jumps)
        if jump_times and (
            not set(self._knots).issuperset(jump_times)
            or any(right <= left for left, right in pairwise(jump_times))
        ):
            raise ValueError("dense jumps must be ordered and lie on step boundaries")
        knots = np.asarray(self._knots, dtype=np.float64)
        knots.setflags(write=False)
        object.__setattr__(self, "_search_knots", knots)
        object.__setattr__(self, "_jump_times", jump_times)

    @property
    def interval(self) -> tuple[float, float]:
        return self._knots[0], self._knots[-1]

    @property
    def step_count(self) -> int:
        return len(self._pieces)

    @property
    def reset_times(self) -> tuple[float, ...]:
        """Exact captured times with explicit pre- and post-reset states."""
        return self._jump_times

    def sample(
        self,
        times: Sequence[float] | NDArray[np.float64],
        *,
        side: Literal["pre", "post"] = "post",
    ) -> NDArray[np.float64]:
        if side not in {"pre", "post"}:
            raise ValueError("dense query side must be 'pre' or 'post'")
        if np.iscomplexobj(times):
            raise ValueError("dense query times must be real")
        query = np.asarray(times, dtype=np.float64)
        if query.ndim != 1 or not np.isfinite(query).all():
            raise ValueError("dense query times must be a finite one-dimensional grid")
        start, stop = self.interval
        if np.any(query < start) or np.any(query > stop):
            raise ValueError(
                f"dense query outside completed interval [{start}, {stop}]"
            )
        output = np.empty((len(query), len(self.state_names)), dtype=np.float64)
        if not self._pieces:
            output[:] = self._initial
        elif len(query):
            indices = np.clip(
                np.searchsorted(self._search_knots, query, side="left") - 1,
                0,
                self.step_count - 1,
            )
            for index in np.unique(indices):
                selected = indices == index
                output[selected] = self._pieces[int(index)](query[selected]).T
        if self._jumps and len(query):
            jump_times = np.asarray(self._jump_times)
            candidates = np.minimum(
                np.searchsorted(jump_times, query), len(self._jumps) - 1
            )
            for row in np.flatnonzero(query == jump_times[candidates]):
                jump = self._jumps[candidates[row]]
                output[row] = jump.pre if side == "pre" else jump.post
        if not np.isfinite(output).all():
            raise IntegrationError(
                "dense interpolation produced non-finite state values",
                backend=self.backend,
                method=self.method,
                interval=self.interval,
                last_finite_state=last_finite_state(output),
                status="non_finite_dense_output",
            )
        return output

    def _sample_observations(self, times: NDArray[np.float64]) -> NDArray[np.float64]:
        """Use the schedule tolerance for requested observations at resets."""
        if not self._jumps:
            return self.sample(times)
        aligned = times.copy()
        for row, time in enumerate(times):
            index = bisect_left(self._jump_times, float(time))
            for jump_time in self._jump_times[max(0, index - 1) : index + 1]:
                if time_eq(float(time), jump_time):
                    aligned[row] = jump_time
                    break
        return self.sample(aligned)

    def sample_columns(
        self,
        times: Sequence[float] | NDArray[np.float64],
        *,
        side: Literal["pre", "post"] = "post",
    ) -> NDArray[np.float64]:
        """Explicit adapter to the generated solver's (state, time) layout."""
        return self.sample(times, side=side).T.copy()

    def __reduce__(self) -> Never:
        raise TypeError(
            "dense trajectory objects are in-memory only; use a portable "
            "numeric coefficient archive instead of pickling interpolants"
        )


class DenseCapture:
    """Accumulate bounded interpolation and reset snapshots for one solve."""

    def __init__(
        self,
        start: float,
        initial: NDArray[np.float64],
        options: DenseOutputOptions,
        *,
        backend: str,
        method: str,
    ) -> None:
        self._initial = tuple(float(value) for value in initial)
        self._knots = [start]
        self._pieces: list[DenseOutput[np.float64]] = []
        self._jumps: list[_Jump] = []
        self._max_steps = options.max_steps
        self._backend = backend
        self._method = method

    def _check_budget(self, time: float, state: NDArray[np.float64]) -> None:
        if len(self._pieces) == self._max_steps:
            raise IntegrationError(
                "dense capture step limit exceeded; no complete trajectory returned",
                backend=self._backend,
                method=self._method,
                interval=(self._knots[0], time),
                last_finite_state=last_finite_state(state),
                status="dense_step_limit",
            )

    def integrate(self, solver: OdeSolver[np.float64]) -> NDArray[np.float64]:
        """Drive a public SciPy stepper over one continuous segment."""
        finite_state = last_finite_state(solver.y)
        status = solver.status
        try:
            while status == "running":
                self._check_budget(float(solver.t), solver.y)
                message = solver.step()
                status = solver.status
                if status == "failed" or not np.isfinite(solver.y).all():
                    raise IntegrationError(
                        message or "ODE integration produced a non-finite state",
                        backend=self._backend,
                        method=self._method,
                        interval=(self._knots[0], float(solver.t)),
                        last_finite_state=finite_state,
                        status=-1 if status == "failed" else "non_finite_state",
                    )
                finite_state = last_finite_state(solver.y)
                self._pieces.append(solver.dense_output())
                self._knots.append(float(solver.t))
        finally:
            record_solve_ivp_result(solver)
        return np.asarray(solver.y, dtype=np.float64).copy()

    def bounded_method(
        self, stepper: type[OdeSolver[np.float64]]
    ) -> type[OdeSolver[np.float64]]:
        """Retain the steps produced by solve_ivp's existing root locator."""

        def step(solver: OdeSolver[np.float64]) -> str | None:
            if solver.t != solver.t_bound:
                try:
                    self._check_budget(float(solver.t), solver.y)
                except IntegrationError:
                    # solve_ivp cannot publish its usual counters on this path.
                    record_solve_ivp_result(solver)
                    raise
            before = solver.y
            message = stepper.step(solver)
            if solver.status != "failed" and not np.isfinite(solver.y).all():
                record_solve_ivp_result(solver)
                raise IntegrationError(
                    "ODE integration produced a non-finite state",
                    backend=self._backend,
                    method=self._method,
                    interval=(self._knots[0], float(solver.t)),
                    last_finite_state=last_finite_state(before),
                    status="non_finite_state",
                )
            return message

        def dense_output(solver: OdeSolver[np.float64]) -> DenseOutput[np.float64]:
            piece = stepper.dense_output(solver)
            if piece.t_min < piece.t_max:
                self._pieces.append(piece)
                self._knots.append(float(piece.t_max))
            return piece

        return type(
            f"Bounded{stepper.__name__}",
            (stepper,),
            {"step": step, "dense_output": dense_output},
        )

    def complete_root_segment(
        self, times: NDArray[np.float64], *, alt_segment: bool
    ) -> OdeSolution[DenseOutput[np.float64]] | None:
        # solve_ivp selects the alternate knot convention for the concrete
        # BDF and LSODA classes. Restore it when a subclass drove the solve.
        solution = None
        if alt_segment and times[0] < times[-1]:
            solution = OdeSolution(
                times, self._pieces[1 - len(times) :], alt_segment=True
            )
        stop = float(times[-1])
        if stop < self._knots[-1]:
            # SciPy located the crossing inside the last accepted step. Keep
            # its polynomial for the in-range portion only.
            if stop == self._knots[-2]:
                self._pieces.pop()
                self._knots.pop()
            else:
                self._knots[-1] = stop
        return solution

    def record_jump(
        self, time: float, pre: NDArray[np.float64], post: NDArray[np.float64]
    ) -> None:
        before = tuple(float(value) for value in pre)
        if not np.isfinite(post).all():
            raise IntegrationError(
                "event produced a non-finite state",
                backend=self._backend,
                method=self._method,
                interval=(time, time),
                last_finite_state=before,
                status="non_finite_state",
            )
        if self._jumps and self._jumps[-1].time == time:
            # A reset can expose another root at the next segment's left
            # endpoint. Retain the first pre-state and final post-state.
            before = self._jumps.pop().pre
        self._jumps.append(_Jump(time, before, tuple(float(value) for value in post)))

    def finish(self, state_names: tuple[str, ...]) -> DenseTrajectory:
        return DenseTrajectory(
            state_names,
            tuple(self._knots),
            tuple(self._pieces),
            self._initial,
            self._backend,
            self._method,
            self._max_steps,
            tuple(self._jumps),
        )
