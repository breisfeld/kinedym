"""Check and lower conditional arguments to numeric model-unit expressions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from kinedym.conditional import ConditionalDistributionSpec, references
from kinedym.distributions import SCALE_ARGUMENTS, distribution_argument_unit
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    NumberIR,
    UnaryOpIR,
    UnitAnnotatedIR,
    UnitLiteralIR,
)
from kinedym.math_builtins import conversion_target
from kinedym.prior_expressions import prior_argument_value
from kinedym.source import SourceSpan
from kinedym.units import Unit, UnitError, UnitSystem, default_unit_system


class ConditionalUnitError(ValueError):
    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        super().__init__(message)
        self.span = span


@dataclass(frozen=True)
class _Quantity:
    expression: ExpressionIR
    unit: Unit | None = None


class _Lowerer:
    def __init__(
        self,
        parameter_units: Mapping[str, str | Unit | None],
        system: UnitSystem,
        *,
        scale_only: bool,
    ) -> None:
        self.parameter_units = parameter_units
        self.system = system
        self.dimensionless = system.parse("unitless")
        self.scale_only = scale_only

    def convert(self, quantity: _Quantity, target: Unit | None) -> _Quantity:
        if quantity.unit is None:
            return _Quantity(quantity.expression, target)
        if target is None:
            raise ValueError("conditional target parameter unit is unavailable")
        try:
            scale, offset = self.system.conversion_parameters(quantity.unit, target)
        except UnitError as error:
            raise ValueError(
                f"unit [{quantity.unit.text}] is incompatible with [{target.text}]"
            ) from error
        expression = quantity.expression
        if scale != 1:
            expression = BinaryOpIR(
                BinaryOperator.MULTIPLY, expression, NumberIR(scale), expression.span
            )
        if offset and not self.scale_only:
            expression = BinaryOpIR(
                BinaryOperator.ADD, expression, NumberIR(offset), expression.span
            )
        return _Quantity(expression, target)

    def lower(self, expression: ExpressionIR) -> _Quantity:
        try:
            return self._lower(expression)
        except ConditionalUnitError:
            raise
        except ValueError as error:
            raise ConditionalUnitError(str(error), expression.span) from error

    def _lower(self, expression: ExpressionIR) -> _Quantity:
        if isinstance(expression, NumberIR):
            # Keep the finite-constant contract of the numeric evaluator.
            references(replace(expression, unit=None))
            return _Quantity(
                replace(expression, unit=None),
                self.system.parse(expression.unit) if expression.unit else None,
            )
        if isinstance(expression, UnitLiteralIR):
            return _Quantity(
                NumberIR(1, span=expression.span), self.system.parse(expression.unit)
            )
        if isinstance(expression, UnitAnnotatedIR):
            return self.convert(
                self.lower(expression.expression), self.system.parse(expression.unit)
            )
        if isinstance(expression, FunctionCallIR) and expression.name == "convert":
            target = conversion_target(expression)
            if target is None:
                raise ValueError("expected `convert(value, [unit])`")
            source = self.lower(expression.arguments[0])
            if source.unit is None:
                raise ValueError(
                    "convert requires a source expression with known units"
                )
            return self.convert(source, self.system.parse(target.unit))
        if isinstance(expression, NameIR) or (
            isinstance(expression, FunctionCallIR)
            and expression.name in {"population", "parent", "at"}
        ):
            _, name, _ = references(expression)[0]
            if name not in self.parameter_units:
                raise ValueError(f"unknown conditional parameter {name!r}")
            unit = self.parameter_units[name]
            return _Quantity(
                expression,
                self.system.parse(unit or "unitless")
                if not isinstance(unit, Unit)
                else unit,
            )
        if isinstance(expression, UnaryOpIR) and expression.operator in {"+", "-"}:
            value = self.lower(expression.operand)
            return _Quantity(replace(expression, operand=value.expression), value.unit)
        if isinstance(expression, BinaryOpIR):
            left, right = self.lower(expression.left), self.lower(expression.right)
            operator = expression.operator
            if operator in {"+", "-"}:
                unit = left.unit or right.unit
                left, right = self.convert(left, unit), self.convert(right, unit)
            elif operator == "*":
                unit = (
                    self.system.multiply(left.unit, right.unit)
                    if left.unit and right.unit
                    else left.unit or right.unit
                )
            elif operator == "/":
                unit = (
                    self.system.divide(left.unit or self.dimensionless, right.unit)
                    if right.unit
                    else left.unit
                )
            elif operator == "^":
                right = self.convert(right, self.dimensionless)
                unit = left.unit
                if unit is not None:
                    if self.system.compatible(unit, self.dimensionless):
                        left = self.convert(left, self.dimensionless)
                        unit = self.dimensionless
                    else:
                        try:
                            exponent = prior_argument_value(
                                right.expression,
                                "exponent",
                                expected_unit=self.dimensionless,
                                unit_system=self.system,
                            )
                        except ValueError as error:
                            raise ValueError(
                                "a dimensional conditional base requires "
                                "a constant exponent"
                            ) from error
                        unit = self.system.power(unit, exponent)
            else:
                raise ValueError("unsupported conditional arithmetic operator")
            return _Quantity(
                replace(expression, left=left.expression, right=right.expression), unit
            )
        if (
            isinstance(expression, FunctionCallIR)
            and expression.name in {"sqrt", "abs", "log", "exp"}
            and len(expression.arguments) == 1
            and not expression.named_arguments
        ):
            operand = self.lower(expression.arguments[0])
            unit = operand.unit
            if expression.name == "sqrt" and unit is not None:
                unit = self.system.power(unit, 0.5)
            elif expression.name in {"log", "exp"}:
                operand = self.convert(operand, self.dimensionless)
                # Pure numeric formulas may inherit the argument's unit. A
                # formula using a typed reference remains explicitly unitless.
                unit = self.dimensionless if unit is not None else None
            return _Quantity(replace(expression, arguments=(operand.expression,)), unit)
        raise ValueError(
            "unsupported conditional expression; use arithmetic, exp/log/sqrt/abs, "
            "convert(), population(), parent(), or at()"
        )


def prepare_conditional_distribution(
    call: FunctionCallIR,
    *,
    parameter: str,
    parameter_units: Mapping[str, str | Unit | None],
    unit_system: UnitSystem | None = None,
) -> ConditionalDistributionSpec:
    """Validate dimensions before lognormal normalization or sampler execution.

    Each scope of a parameter uses that model parameter's unit. Bare numeric
    expressions inherit the argument unit; typed references do not. The result
    contains only numeric IR and can be evaluated unchanged by NumPy.
    """
    if call.arguments:
        raise ConditionalUnitError(
            "conditional distribution arguments must be named", call.span
        )
    system = unit_system or default_unit_system()
    target = parameter_units.get(parameter) or "unitless"
    parameters: dict[str, ExpressionIR] = {}
    for name, expression in call.named_arguments.items():
        lowerer = _Lowerer(parameter_units, system, scale_only=name in SCALE_ARGUMENTS)
        expected = distribution_argument_unit(call.name.lower(), name, target, system)
        try:
            parameters[name] = lowerer.convert(
                lowerer.lower(expression), expected
            ).expression
        except ValueError as error:
            raise ConditionalUnitError(
                f"conditional argument {name!r}: {error}",
                getattr(error, "span", None) or expression.span,
            ) from error
    # gm is converted to the target's numeric unit before taking log. Thus
    # meanlog is the log of the value relative to one target unit.
    return ConditionalDistributionSpec(call.name, parameters)
