"""Stable, source-location-independent labels for executable expressions."""

from collections.abc import Callable
from functools import partial

from kinedym.forcing import PIECEWISE_GATE
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    NumberIR,
    StringIR,
    UnaryOpIR,
    UnitAnnotatedIR,
    UnitLiteralIR,
)
from kinedym.presentation import format_number
from kinedym.units import display_unit_text


def human_expression_label(expression: ExpressionIR) -> str:
    """Render an expression for display with compact numbers and units."""
    return expression_label(expression, human=True)


def expression_label(expression: ExpressionIR, *, human: bool = False) -> str:
    if isinstance(expression, NameIR):
        return ".".join(expression.parts)
    if isinstance(expression, NumberIR):
        value = (
            format_number(expression.value)
            if human
            else format(expression.value, ".17g")
        )
        if expression.unit is None:
            return value
        unit = display_unit_text(expression.unit) if human else expression.unit
        return f"{value} [{unit}]"
    if isinstance(expression, StringIR):
        return repr(expression.value)
    if isinstance(expression, UnitLiteralIR):
        unit = display_unit_text(expression.unit) if human else expression.unit
        return f"[{unit}]"
    label = partial(expression_label, human=human)
    if isinstance(expression, UnitAnnotatedIR):
        unit = display_unit_text(expression.unit) if human else expression.unit
        return f"{label(expression.expression)} [{unit}]"
    if isinstance(expression, UnaryOpIR):
        return f"({expression.operator.value} {label(expression.operand)})"
    if isinstance(expression, BinaryOpIR):
        return (
            f"({label(expression.left)} {expression.operator.value} "
            f"{label(expression.right)})"
        )
    if isinstance(expression, FunctionCallIR):
        if expression.name == "select" and (
            piecewise := _piecewise_label(expression, label)
        ):
            return piecewise
        if (
            expression.name == "tolerances"
            and not expression.named_arguments
            and len(expression.arguments) % 2 == 0
            and all(
                isinstance(key, NameIR)
                or (isinstance(key, FunctionCallIR) and key.name == "tangent")
                for key in expression.arguments[::2]
            )
            and all(isinstance(value, NumberIR) for value in expression.arguments[1::2])
        ):
            rows = (
                f"{label(key)} -> {label(value)}"
                for key, value in zip(
                    expression.arguments[::2], expression.arguments[1::2], strict=True
                )
            )
            return f"tolerances({', '.join(rows)})"
        args = [label(value) for value in expression.arguments]
        args.extend(
            f"{key} = {label(value)}"
            for key, value in expression.named_arguments.items()
        )
        return f"{expression.name}({', '.join(args)})"
    raise TypeError(f"unsupported expression {type(expression).__name__}")


def _piecewise_label(
    expression: FunctionCallIR, label: Callable[[ExpressionIR], str]
) -> str | None:
    if not expression.arguments or len(expression.arguments) % 2 == 0:
        return None
    default = expression.arguments[-1]
    if not isinstance(default, NumberIR) or default.value != 0.0:
        return None
    rows: list[str] = []
    for condition, rate in zip(
        expression.arguments[:-1:2], expression.arguments[1::2], strict=True
    ):
        if (
            not isinstance(condition, BinaryOpIR)
            or condition.operator is not BinaryOperator.GREATER
        ):
            return None
        gate = condition.left
        if not isinstance(gate, FunctionCallIR) or gate.name != PIECEWISE_GATE:
            return None
        time = label(gate.named_arguments["start"])
        rows.append(f"{time} -> {label(rate)}")
    return f"piecewise({', '.join(reversed(rows))})" if rows else None
