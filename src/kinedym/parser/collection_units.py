"""Literal-only unit inheritance shared by typed schedule collections."""

from dataclasses import replace

from kinedym.ir import ExpressionIR, NumberIR, UnaryOperator, UnaryOpIR


def inherit_literal_unit(expression: ExpressionIR, unit: str) -> ExpressionIR:
    if isinstance(expression, NumberIR) and expression.unit is None:
        return replace(expression, unit=unit)
    if (
        isinstance(expression, UnaryOpIR)
        and expression.operator in {UnaryOperator.PLUS, UnaryOperator.MINUS}
        and isinstance(expression.operand, (NumberIR, UnaryOpIR))
    ):
        return replace(
            expression, operand=inherit_literal_unit(expression.operand, unit)
        )
    return expression
