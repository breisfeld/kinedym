"""Literal tolerance constructors used only within native integration options."""

import math

from kinedym.ir import ExpressionIR, FunctionCallIR, NameIR, NumberIR
from kinedym.solver_tolerances import (
    AbsoluteTolerance,
    SensitivityAbsoluteTolerance,
    ToleranceQuantity,
    ToleranceValue,
)


def _number(expression: ExpressionIR, option: str) -> ToleranceValue:
    if (
        not isinstance(expression, NumberIR)
        or not math.isfinite(expression.value)
        or expression.value <= 0
    ):
        raise ValueError(
            f"integration {option} entries must be positive finite numeric "
            "or quantity literals"
        )
    return (
        float(expression.value)
        if expression.unit is None
        else ToleranceQuantity(expression.value, expression.unit)
    )


def _name(expression: ExpressionIR, option: str) -> str:
    if not isinstance(expression, NameIR) or not expression.parts:
        raise ValueError(
            f"integration {option} keys must name integrated states/parameters"
        )
    return ".".join(expression.parts)


def _rows(
    call: FunctionCallIR, option: str
) -> tuple[tuple[ExpressionIR, ExpressionIR], ...]:
    if call.name != "tolerances" or call.named_arguments or len(call.arguments) % 2:
        raise ValueError(f"integration {option} expects tolerances(key -> value, ...)")
    return tuple(zip(call.arguments[::2], call.arguments[1::2], strict=True))


def _vector(call: FunctionCallIR, option: str) -> tuple[ToleranceValue, ...]:
    if call.named_arguments:
        raise ValueError(f"integration {option} vector accepts positional values only")
    return tuple(_number(value, option) for value in call.arguments)


def state_tolerance(expression: ExpressionIR) -> AbsoluteTolerance:
    """Lower scalar, native-state vector, or complete named state rows."""
    if not isinstance(expression, FunctionCallIR):
        return _number(expression, "atol")
    if expression.name == "vector":
        return _vector(expression, "atol")
    result: dict[str, ToleranceValue] = {}
    for key, value in _rows(expression, "atol"):
        name = _name(key, "atol")
        if name in result:
            raise ValueError(f"duplicate integration atol state {name!r}")
        result[name] = _number(value, "atol")
    return result


def sensitivity_tolerance(expression: ExpressionIR) -> SensitivityAbsoluteTolerance:
    """Tangent vectors are parameter-major; rows name partial physical dy/dp."""
    if not isinstance(expression, FunctionCallIR):
        return _number(expression, "sensitivity_atol")
    if expression.name == "vector":
        return _vector(expression, "sensitivity_atol")
    result: dict[tuple[str, str], ToleranceValue] = {}
    for key, value in _rows(expression, "sensitivity_atol"):
        if (
            not isinstance(key, FunctionCallIR)
            or key.name != "tangent"
            or key.named_arguments
            or len(key.arguments) != 2
        ):
            raise ValueError("sensitivity_atol keys must be tangent(state, parameter)")
        coordinate = tuple(_name(name, "sensitivity_atol") for name in key.arguments)
        state, parameter = coordinate
        pair = state, parameter
        if pair in result:
            raise ValueError(
                f"duplicate integration sensitivity_atol coordinate {pair!r}"
            )
        result[pair] = _number(value, "sensitivity_atol")
    return result
