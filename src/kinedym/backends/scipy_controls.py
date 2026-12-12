"""Qualification and model validation for opt-in SciPy solver controls."""

from __future__ import annotations

import warnings
from functools import cache

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from kinedym.backends.solver_options import VECTORIZED_METHODS as VECTORIZED_METHODS
from kinedym.forcing import forcing_calls
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    UnaryOperator,
    UnaryOpIR,
    UnitAnnotatedIR,
)
from kinedym.math_builtins import MATH_BUILTINS
from kinedym.stochastic_outputs import has_random_outputs

_ELEMENTWISE_BINARY = frozenset(
    {
        BinaryOperator.ADD,
        BinaryOperator.SUBTRACT,
        BinaryOperator.MULTIPLY,
        BinaryOperator.DIVIDE,
        BinaryOperator.POWER,
    }
)
_ELEMENTWISE_CALLS = {"convert"} | {
    name
    for name, builtin in MATH_BUILTINS.items()
    if not builtin.non_smooth and name not in {"abs", "clamp", "mod"}
}

_MIN_STEP_CASES = (((1.0, 8.0), (0.5,), 2.0), ((0.0, 0.1), (1000.0, 1.0), 0.01))
MIN_STEP_UNAVAILABLE = (
    "positive min_step requires a SciPy LSODA runtime that passes the minimum-step "
    "probe (upstream scipy/scipy#26092)"
)


def vectorized_model_issue(model: ModelIR) -> str | None:
    """Return the first feature outside the array-safe deterministic RHS slice."""
    if (
        not model.states
        or model.discrete_system is not None
        or model.events
        or model.root_events
        or forcing_calls(model)
        or has_random_outputs(model)
    ):
        return (
            "vectorized RHS requires a smooth deterministic ODE without "
            "events or forcing"
        )
    pending = [
        *(item.expression for item in model.derived_values),
        *(term for equation in model.equations for term in equation.terms),
    ]
    while pending:
        expression = pending.pop()
        if isinstance(expression, (NumberIR, NameIR)):
            continue
        if isinstance(expression, UnitAnnotatedIR):
            pending.append(expression.expression)
        elif (
            isinstance(expression, BinaryOpIR)
            and expression.operator in _ELEMENTWISE_BINARY
        ):
            pending.extend((expression.left, expression.right))
        elif (
            isinstance(expression, UnaryOpIR)
            and expression.operator is not UnaryOperator.NOT
        ):
            pending.append(expression.operand)
        elif (
            isinstance(expression, FunctionCallIR)
            and expression.name in _ELEMENTWISE_CALLS
        ):
            pending.extend(expression.arguments)
        else:
            return (
                "vectorized RHS requires smooth elementwise expressions "
                "without conditional branches"
            )
    return None


@cache
def scipy_lsoda_min_step_available() -> bool:
    """Detect the ignored-floor regression on the loaded SciPy solver."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for interval, rates, floor in _MIN_STEP_CASES:
            decay = np.asarray(rates, dtype=np.float64)

            def rhs(
                time: float,
                state: NDArray[np.float64],
                decay: NDArray[np.float64] = decay,
            ) -> NDArray[np.float64]:
                return -decay * state

            normal = solve_ivp(
                rhs, interval, np.ones(len(decay)), method="LSODA", rtol=1e-7, atol=1e-9
            )
            failed = solve_ivp(
                rhs,
                interval,
                np.ones(len(decay)),
                method="LSODA",
                rtol=1e-7,
                atol=1e-9,
                min_step=floor,
            )
            if not normal.success or failed.status != -1 or failed.t[-1] >= interval[1]:
                return False
    return True


def generated_min_step_probe() -> list[str]:
    """Emit the same runtime behavior check in standalone modules."""
    return [
        "from functools import cache",
        "import warnings",
        "",
        f"_MIN_STEP_CASES = {_MIN_STEP_CASES!r}",
        f"_MIN_STEP_UNAVAILABLE = {MIN_STEP_UNAVAILABLE!r}",
        "",
        "@cache",
        "def _lsoda_min_step_available():",
        "    with warnings.catch_warnings():",
        "        warnings.simplefilter('ignore', UserWarning)",
        "        for interval, rates, floor in _MIN_STEP_CASES:",
        "            decay = np.asarray(rates, dtype=float)",
        "            def rhs(time, state):",
        "                return -decay * state",
        "            kwargs = dict(method='LSODA', rtol=1e-7, atol=1e-9)",
        "            normal = solve_ivp(rhs, interval, np.ones(len(decay)), **kwargs)",
        "            failed = solve_ivp(rhs, interval, np.ones(len(decay)),",
        "                               min_step=floor, **kwargs)",
        "            if (not normal.success or failed.status != -1",
        "                    or failed.t[-1] >= interval[1]):",
        "                return False",
        "    return True",
        "",
    ]
