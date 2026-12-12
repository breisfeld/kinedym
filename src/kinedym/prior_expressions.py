"""Finite, unit-aware expressions evaluated before inference starts.

Only fixed model parameters are in scope. This evaluator consumes the existing
expression IR; it does not add syntax or evaluate sampled/ODE-time quantities.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from kinedym.ir import (
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    NumberIR,
    ParameterIR,
    UnaryOpIR,
    UnitAnnotatedIR,
    UnitLiteralIR,
)
from kinedym.math_builtins import conversion_target
from kinedym.source import SourceSpan
from kinedym.units import Unit, UnitError, UnitSystem


@dataclass(frozen=True)
class PriorExpressionContext:
    parameters: Mapping[str, ParameterIR] = field(default_factory=dict)
    excluded: frozenset[str] = frozenset()
    # Compiled model expressions already contain numeric unit conversions.
    model_units: bool = False


class PriorExpressionError(ValueError):
    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        super().__init__(message)
        self.span = span


@dataclass(frozen=True)
class _Quantity:
    value: float
    unit: Unit | None = None


class _Evaluator:
    def __init__(self, context: PriorExpressionContext, system: UnitSystem) -> None:
        self.context = context
        self.system = system
        self.cache: dict[str, _Quantity] = {}
        self.active: set[str] = set()

    def convert(
        self, quantity: _Quantity, target: Unit | None, *, scale_only: bool = False
    ) -> _Quantity:
        if quantity.unit is None:
            return _Quantity(quantity.value, target)
        if target is None:
            raise ValueError("unit annotation has no available target parameter unit")
        try:
            scale, offset = self.system.conversion_parameters(quantity.unit, target)
        except UnitError as error:
            raise ValueError(
                f"unit [{quantity.unit.text}] is incompatible with [{target.text}]"
            ) from error
        return _Quantity(quantity.value * scale + (0 if scale_only else offset), target)

    def parameter(self, name: str) -> _Quantity:
        if name in self.context.excluded:
            raise ValueError(
                "prior expressions cannot reference fitted or covariate "
                f"parameter {name!r}"
            )
        if name in self.cache:
            return self.cache[name]
        parameter = self.context.parameters.get(name)
        if parameter is None:
            raise ValueError(
                "prior expressions may reference only fixed model parameters; "
                f"{name!r} is unavailable"
            )
        if name in self.active:
            raise ValueError(f"cyclic fixed-parameter dependency at {name!r}")
        self.active.add(name)
        try:
            result = self.evaluate(
                parameter.expression, units=not self.context.model_units
            )
            if parameter.unit is not None:
                result = self.convert(result, self.system.parse(parameter.unit))
            self.cache[name] = result
            return result
        finally:
            self.active.remove(name)

    def evaluate(
        self, expression: ExpressionIR, *, units: bool = True, scale_only: bool = False
    ) -> _Quantity:
        try:
            result = self._evaluate(expression, units=units, scale_only=scale_only)
            if not math.isfinite(result.value):
                raise ValueError("expression must be finite")
            return result
        except PriorExpressionError:
            raise
        except (ArithmeticError, TypeError, ValueError) as error:
            raise PriorExpressionError(str(error), expression.span) from error

    def _evaluate(
        self, expression: ExpressionIR, *, units: bool, scale_only: bool
    ) -> _Quantity:
        def evaluate(child: ExpressionIR) -> _Quantity:
            return self.evaluate(child, units=units, scale_only=scale_only)

        if isinstance(expression, NumberIR):
            return _Quantity(
                expression.value,
                self.system.parse(expression.unit)
                if units and expression.unit
                else None,
            )
        if isinstance(expression, UnitLiteralIR):
            return _Quantity(1.0, self.system.parse(expression.unit) if units else None)
        if isinstance(expression, UnitAnnotatedIR):
            result = evaluate(expression.expression)
            return (
                self.convert(
                    result, self.system.parse(expression.unit), scale_only=scale_only
                )
                if units
                else result
            )
        if isinstance(expression, FunctionCallIR) and expression.name == "convert":
            target_literal = conversion_target(expression)
            if target_literal is None:
                raise ValueError("expected `convert(value, [unit])`")
            source = evaluate(expression.arguments[0])
            if source.unit is None:
                raise ValueError(
                    "convert requires a source expression with known units"
                )
            return self.convert(
                source, self.system.parse(target_literal.unit), scale_only=scale_only
            )
        if isinstance(expression, NameIR):
            result = self.parameter(".".join(expression.parts))
            return result if units else _Quantity(result.value)
        if isinstance(expression, UnaryOpIR) and expression.operator in {"+", "-"}:
            result = evaluate(expression.operand)
            return _Quantity(
                -result.value if expression.operator == "-" else result.value,
                result.unit,
            )
        if isinstance(expression, BinaryOpIR) and expression.operator in {
            "+",
            "-",
            "*",
            "/",
            "^",
        }:
            left, right = evaluate(expression.left), evaluate(expression.right)
            if expression.operator in {"+", "-"}:
                target = left.unit or right.unit
                left = self.convert(left, target, scale_only=scale_only)
                right = self.convert(right, target, scale_only=scale_only)
                value = (
                    left.value + right.value
                    if expression.operator == "+"
                    else left.value - right.value
                )
                return _Quantity(value, target)
            if expression.operator == "*":
                unit = (
                    self.system.multiply(left.unit, right.unit)
                    if left.unit and right.unit
                    else left.unit or right.unit
                )
                return _Quantity(left.value * right.value, unit)
            if expression.operator == "/":
                unit = (
                    self.system.divide(
                        left.unit or self.system.parse("unitless"), right.unit
                    )
                    if right.unit
                    else left.unit
                )
                return _Quantity(left.value / right.value, unit)
            right = self.convert(right, self.system.parse("unitless"))
            # A percent exponent means its dimensionless numeric value.
            unit = self.system.power(left.unit, right.value) if left.unit else None
            return _Quantity(float(left.value**right.value), unit)
        if (
            isinstance(expression, FunctionCallIR)
            and expression.name in {"sqrt", "log", "exp", "abs"}
            and len(expression.arguments) == 1
            and not expression.named_arguments
        ):
            operand = evaluate(expression.arguments[0])
            if expression.name == "sqrt":
                return _Quantity(
                    math.sqrt(operand.value),
                    self.system.power(operand.unit, 0.5) if operand.unit else None,
                )
            if expression.name == "abs":
                return _Quantity(abs(operand.value), operand.unit)
            result_unit = operand.unit
            operand = self.convert(operand, self.system.parse("unitless"))
            function = math.log if expression.name == "log" else math.exp
            return _Quantity(
                function(operand.value), operand.unit if result_unit else None
            )
        raise ValueError(
            "use a static numeric expression: arithmetic, sqrt/log/exp/abs, convert(), "
            "and fixed model parameters"
        )


def prior_argument_value(
    value: object,
    name: str,
    *,
    expected_unit: Unit | None,
    unit_system: UnitSystem,
    scale_only: bool = False,
    context: PriorExpressionContext | None = None,
) -> float:
    """Evaluate one argument in its declared target units, with finite checks."""
    evaluator = _Evaluator(context or PriorExpressionContext(), unit_system)
    try:
        if isinstance(value, int | float) and not isinstance(value, bool):
            quantity = _Quantity(float(value))
        elif isinstance(value, ExpressionIR):
            quantity = evaluator.evaluate(value, scale_only=scale_only)
        else:
            raise ValueError("must be a static numeric expression")
        result = evaluator.convert(quantity, expected_unit, scale_only=scale_only).value
        if not math.isfinite(result):
            raise ValueError("must be finite")
        return float(result)
    except ValueError as error:
        raise PriorExpressionError(
            f"prior argument {name!r}: {error}",
            getattr(error, "span", None) or getattr(value, "span", None),
        ) from error
