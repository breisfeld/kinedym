from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity, RelatedLocation
from kinedym.forcing import FORCING_NAMES, PIECEWISE_GATE
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    NumberIR,
    StringIR,
    UnaryOperator,
    UnaryOpIR,
    UnitAnnotatedIR,
    UnitLiteralIR,
)
from kinedym.math_builtins import (
    MATH_BUILTINS,
    MathBuiltin,
    MathUnitRule,
    conversion_target,
)
from kinedym.parser.input_schedule import input_schedule_call
from kinedym.source import SourceSpan
from kinedym.units import Unit, UnitError, UnitSystem


class DimensionStatus(StrEnum):
    KNOWN = "known"
    UNKNOWN = "unknown"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class DimensionResult:
    status: DimensionStatus
    unit: Unit | None = None
    diagnostics: tuple[Diagnostic, ...] = ()
    #: True when the expression is a boolean -- a comparison (`a < b`) or a
    #: boolean connective (`and`/`or`/`not`). A boolean is always
    #: dimensionless and coerces freely to the number 0/1 in arithmetic, but
    #: `and`/`or`/`not` (and, later, `select` conditions) require their
    #: operands to be booleans, so `k and x` for a numeric `k` is rejected --
    #: write `k != 0 and x`. Numeric expressions never carry this flag.
    is_boolean: bool = False

    @property
    def ok(self) -> bool:
        return self.status is not DimensionStatus.INVALID


class DimensionChecker:
    def __init__(
        self,
        symbols: dict[str, Unit],
        unit_system: UnitSystem | None = None,
        boolean_symbols: set[str] | None = None,
    ) -> None:
        self.symbols = symbols
        self.unit_system = unit_system or UnitSystem()
        # Names that resolve to a boolean expression (a derived alias of a
        # comparison/and/or/not). A reference to one carries the boolean flag
        # so it is accepted as a `select` condition or an and/or/not operand
        # instead of being re-inferred as a plain number (UNIT009).
        self._boolean_symbols = boolean_symbols or set()
        # `t` is the simulation-time symbol every model may reference; both
        # backends inject its value on each RHS evaluation. Its dimension is
        # the model time unit supplied in the symbol environment (hours for
        # legacy models) -- parsed once here rather than on every `t` reference.
        self._time_unit = symbols.get("t", self.unit_system.parse("h"))
        # Comparisons and boolean connectives produce a dimensionless 0/1.
        self._dimensionless_unit = self.unit_system.parse("unitless")

    def infer(self, expression: ExpressionIR) -> DimensionResult:
        if isinstance(expression, NumberIR):
            return self._infer_number(expression)
        if isinstance(expression, UnitLiteralIR):
            return self._infer_unit_literal(expression)
        if isinstance(expression, UnitAnnotatedIR):
            return self._infer_annotated(expression)
        if isinstance(expression, StringIR):
            return DimensionResult(status=DimensionStatus.UNKNOWN)
        if isinstance(expression, NameIR):
            return self._infer_name(expression)
        if isinstance(expression, UnaryOpIR):
            if expression.operator is UnaryOperator.NOT:
                return self._infer_not(expression)
            # A leading `+`/`-` on a boolean makes it an ordinary number
            # again (`-(a < b)`), so it never keeps the boolean flag.
            operand = self.infer(expression.operand)
            if operand.is_boolean:
                return DimensionResult(
                    status=operand.status,
                    unit=operand.unit,
                    diagnostics=operand.diagnostics,
                )
            return operand
        if isinstance(expression, BinaryOpIR):
            return self._infer_binary(expression)
        if isinstance(expression, FunctionCallIR):
            return self._infer_function_call(expression)
        return DimensionResult(status=DimensionStatus.UNKNOWN)

    def require_compatible(
        self,
        actual: Unit | None,
        expected: Unit,
        *,
        span_message: str,
        span_expression: ExpressionIR,
        related_locations: tuple[RelatedLocation, ...] = (),
    ) -> tuple[Diagnostic, ...]:
        if actual is None:
            return ()
        if self.unit_system.compatible(actual, expected):
            return ()
        return (
            Diagnostic(
                code="UNIT002",
                severity=DiagnosticSeverity.ERROR,
                message=(
                    f"{span_message}: expected [{expected.text}], got [{actual.text}]"
                ),
                span=span_expression.span,
                related_locations=related_locations,
            ),
        )

    def derivative_unit(self, state_unit: Unit, time_unit: str = "h") -> Unit:
        return self.unit_system.divide(state_unit, time_unit)

    def _infer_number(self, expression: NumberIR) -> DimensionResult:
        if expression.unit is None:
            return DimensionResult(status=DimensionStatus.UNKNOWN)
        try:
            return DimensionResult(
                status=DimensionStatus.KNOWN,
                unit=self.unit_system.parse(expression.unit),
            )
        except UnitError as error:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    Diagnostic(
                        code="UNIT001",
                        severity=DiagnosticSeverity.ERROR,
                        message=str(error),
                        span=expression.span,
                    ),
                ),
            )

    def _infer_unit_literal(self, expression: UnitLiteralIR) -> DimensionResult:
        try:
            return DimensionResult(
                status=DimensionStatus.KNOWN,
                unit=self.unit_system.parse(expression.unit),
            )
        except UnitError as error:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    Diagnostic(
                        code="UNIT001",
                        severity=DiagnosticSeverity.ERROR,
                        message=str(error),
                        span=expression.span,
                    ),
                ),
            )

    def _infer_annotated(self, expression: UnitAnnotatedIR) -> DimensionResult:
        inner = self.infer(expression.expression)
        try:
            target = self.unit_system.parse(expression.unit)
        except UnitError as error:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    *inner.diagnostics,
                    Diagnostic(
                        code="UNIT001",
                        severity=DiagnosticSeverity.ERROR,
                        message=str(error),
                        span=expression.span,
                    ),
                ),
            )
        if inner.unit is None:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN,
                unit=target,
                diagnostics=inner.diagnostics,
            )
        if not self.unit_system.compatible(inner.unit, target):
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    *inner.diagnostics,
                    Diagnostic(
                        code="UNIT002",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            f"unit annotation [{expression.unit}] is incompatible "
                            f"with [{inner.unit.text}]"
                        ),
                        span=expression.span,
                    ),
                ),
            )
        return DimensionResult(
            status=inner.status,
            unit=target,
            diagnostics=inner.diagnostics,
            is_boolean=inner.is_boolean,
        )

    def _infer_name(self, expression: NameIR) -> DimensionResult:
        if expression.parts == ("t",):
            return DimensionResult(status=DimensionStatus.KNOWN, unit=self._time_unit)
        name = ".".join(expression.parts)
        is_boolean = name in self._boolean_symbols
        unit = self.symbols.get(name)
        if unit is None:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN, is_boolean=is_boolean
            )
        return DimensionResult(
            status=DimensionStatus.KNOWN, unit=unit, is_boolean=is_boolean
        )

    def _infer_binary(self, expression: BinaryOpIR) -> DimensionResult:
        left = self.infer(expression.left)
        right = self.infer(expression.right)
        diagnostics = (*left.diagnostics, *right.diagnostics)
        if not left.ok or not right.ok:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=diagnostics,
            )
        match expression.operator:
            case (
                BinaryOperator.LESS
                | BinaryOperator.LESS_EQUAL
                | BinaryOperator.GREATER
                | BinaryOperator.GREATER_EQUAL
                | BinaryOperator.EQUAL
                | BinaryOperator.NOT_EQUAL
            ):
                return self._infer_comparison(expression, left, right, diagnostics)
            case BinaryOperator.AND | BinaryOperator.OR:
                return self._infer_boolean(expression, left, right, diagnostics)
            case BinaryOperator.POWER:
                if left.unit is None:
                    return DimensionResult(
                        status=DimensionStatus.UNKNOWN,
                        diagnostics=diagnostics,
                    )
                # Scale-bearing dimensionless units (kg/g, percent, degrees)
                # must be normalized before exponentiation, even for literals.
                if self._is_dimensionless(left.unit) and (
                    right.unit is None or self._is_dimensionless(right.unit)
                ):
                    return DimensionResult(
                        status=DimensionStatus.KNOWN,
                        unit=self.unit_system.parse("unitless"),
                        diagnostics=diagnostics,
                    )
                exponent_value = _numeric_literal_value(expression.right)
                if exponent_value is not None and right.unit is None:
                    return DimensionResult(
                        status=DimensionStatus.KNOWN,
                        unit=self.unit_system.power(left.unit, exponent_value),
                        diagnostics=diagnostics,
                    )
                return DimensionResult(
                    status=DimensionStatus.INVALID,
                    diagnostics=(
                        *diagnostics,
                        Diagnostic(
                            code="UNIT003",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                "exponent must be a dimensionless numeric literal "
                                "unless the base is dimensionless"
                            ),
                            span=expression.right.span,
                        ),
                    ),
                )

        if expression.operator in {BinaryOperator.MULTIPLY, BinaryOperator.DIVIDE}:
            # Bare numerical coefficients scale a quantity without changing
            # its dimension. Unknown *names* still defer inference.
            if left.unit is None and _is_numeric_literal(expression.left):
                left = DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=self.unit_system.parse("unitless"),
                )
            if right.unit is None and _is_numeric_literal(expression.right):
                right = DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=self.unit_system.parse("unitless"),
                )
        if left.unit is None or right.unit is None:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN,
                diagnostics=diagnostics,
            )

        match expression.operator:
            case BinaryOperator.ADD | BinaryOperator.SUBTRACT:
                if self.unit_system.compatible(left.unit, right.unit):
                    # "Left operand wins": when two compatible units are
                    # added/subtracted, the result unit is the left operand's
                    # unit.  This mirrors user expectation (the first unit
                    # written is the "dominant" one) and matches pint's
                    # behaviour for quantity addition.
                    return DimensionResult(
                        status=DimensionStatus.KNOWN,
                        unit=left.unit,
                        diagnostics=diagnostics,
                    )
                return DimensionResult(
                    status=DimensionStatus.INVALID,
                    diagnostics=(
                        *diagnostics,
                        Diagnostic(
                            code="UNIT002",
                            severity=DiagnosticSeverity.ERROR,
                            message=(
                                "incompatible units in additive expression: "
                                f"[{left.unit.text}] and [{right.unit.text}]"
                            ),
                            span=expression.span,
                        ),
                    ),
                )
            case BinaryOperator.MULTIPLY:
                return DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=self.unit_system.multiply(left.unit, right.unit),
                    diagnostics=diagnostics,
                )
            case BinaryOperator.DIVIDE:
                return DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=self.unit_system.divide(left.unit, right.unit),
                    diagnostics=diagnostics,
                )
            case BinaryOperator.POWER:
                raise AssertionError("power expressions are handled before this branch")

    def _infer_comparison(
        self,
        expression: BinaryOpIR,
        left: DimensionResult,
        right: DimensionResult,
        diagnostics: tuple[Diagnostic, ...],
    ) -> DimensionResult:
        # A comparison yields a dimensionless 0/1 regardless of the operand
        # dimensions, but the operands must be dimension-compatible. Semantic
        # lowering normalizes compatible scales before evaluating them.
        #
        # If an operand's dimension is not resolved yet (a derived value
        # whose own unit inference has not run), defer: report the result
        # dimension as UNKNOWN so `_infer_derived_units` retries this
        # expression once the operand resolves, rather than accepting it now
        # and never re-checking the operand units.
        if DimensionStatus.UNKNOWN in (left.status, right.status):
            return self._boolean_result(deferred=True, diagnostics=diagnostics)
        if (
            left.unit is not None
            and right.unit is not None
            and not self.unit_system.compatible(left.unit, right.unit)
        ):
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    *diagnostics,
                    Diagnostic(
                        code="UNIT008",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "incompatible units in comparison: "
                            f"[{left.unit.text}] and [{right.unit.text}]"
                        ),
                        span=expression.span,
                    ),
                ),
            )
        return self._boolean_result(deferred=False, diagnostics=diagnostics)

    def _boolean_result(
        self, *, deferred: bool, diagnostics: tuple[Diagnostic, ...]
    ) -> DimensionResult:
        # A boolean is always a dimensionless 0/1. `deferred` keeps the
        # result dimension UNKNOWN (so `_infer_derived_units` retries) while
        # still marking it boolean, so it is still accepted as an operand of
        # `and`/`or`/`not` within the same expression.
        if deferred:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN,
                diagnostics=diagnostics,
                is_boolean=True,
            )
        return DimensionResult(
            status=DimensionStatus.KNOWN,
            unit=self._dimensionless_unit,
            diagnostics=diagnostics,
            is_boolean=True,
        )

    def _require_boolean_operand(
        self,
        operand: DimensionResult,
        operator: str,
        span: SourceSpan | None,
    ) -> Diagnostic | None:
        # A boolean connective takes boolean operands only. An operand whose
        # dimension is KNOWN but which is not itself a boolean expression is
        # a number being used where a truth value is meant -- reject it and
        # point at the explicit `!= 0` form. An UNKNOWN operand (an
        # un-annotated name, say) is left alone, matching how the unit
        # checks treat unknowns elsewhere.
        if operand.is_boolean or operand.status is not DimensionStatus.KNOWN:
            return None
        detail = f" (got [{operand.unit.text}])" if operand.unit is not None else ""
        return Diagnostic(
            code="UNIT009",
            severity=DiagnosticSeverity.ERROR,
            message=(
                f"operand of '{operator}' must be a boolean expression -- a "
                f"comparison or another and/or/not{detail}; write `x != 0` to "
                "test a numeric value"
            ),
            span=span,
        )

    def _infer_boolean(
        self,
        expression: BinaryOpIR,
        left: DimensionResult,
        right: DimensionResult,
        diagnostics: tuple[Diagnostic, ...],
    ) -> DimensionResult:
        operator = expression.operator.value
        problems = tuple(
            problem
            for operand in (left, right)
            if (
                problem := self._require_boolean_operand(
                    operand, operator, expression.span
                )
            )
            is not None
        )
        if problems:
            return DimensionResult(
                status=DimensionStatus.INVALID, diagnostics=(*diagnostics, *problems)
            )
        deferred = DimensionStatus.UNKNOWN in (left.status, right.status)
        return self._boolean_result(deferred=deferred, diagnostics=diagnostics)

    def _infer_not(self, expression: UnaryOpIR) -> DimensionResult:
        operand = self.infer(expression.operand)
        if not operand.ok:
            return DimensionResult(
                status=DimensionStatus.INVALID, diagnostics=operand.diagnostics
            )
        problem = self._require_boolean_operand(operand, "not", expression.span)
        if problem is not None:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(*operand.diagnostics, problem),
            )
        return self._boolean_result(
            deferred=operand.status is DimensionStatus.UNKNOWN,
            diagnostics=operand.diagnostics,
        )

    def _infer_function_call(self, expression: FunctionCallIR) -> DimensionResult:
        if expression.name == "convert":
            return self._infer_convert(expression)
        if expression.name == "piecewise":
            return self._infer_piecewise_rate(expression)

        argument_results = [self.infer(argument) for argument in expression.arguments]
        named_results = [
            self.infer(argument) for argument in expression.named_arguments.values()
        ]
        diagnostics = tuple(
            diagnostic
            for result in (*argument_results, *named_results)
            for diagnostic in result.diagnostics
        )
        if any(not result.ok for result in (*argument_results, *named_results)):
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=diagnostics,
            )

        if expression.name in {"max", "min"}:
            if expression.named_arguments or not argument_results:
                return DimensionResult(
                    status=DimensionStatus.INVALID,
                    diagnostics=(
                        *diagnostics,
                        Diagnostic(
                            "CHECK052",
                            DiagnosticSeverity.ERROR,
                            f"invalid arguments for builtin '{expression.name}'",
                            expression.span,
                        ),
                    ),
                )
            known = [
                result.unit for result in argument_results if result.unit is not None
            ]
            if len(known) < 2:
                return DimensionResult(
                    status=DimensionStatus.UNKNOWN,
                    diagnostics=diagnostics,
                )
            first_unit = known[0]
            for unit in known[1:]:
                if not self.unit_system.compatible(first_unit, unit):
                    return DimensionResult(
                        status=DimensionStatus.INVALID,
                        diagnostics=(
                            *diagnostics,
                            Diagnostic(
                                code="UNIT002",
                                severity=DiagnosticSeverity.ERROR,
                                message=(
                                    f"function {expression.name} requires "
                                    "dimensionally compatible argument units"
                                ),
                                span=expression.span,
                            ),
                        ),
                    )
            return DimensionResult(
                status=DimensionStatus.KNOWN,
                unit=first_unit,
                diagnostics=diagnostics,
            )

        if expression.name in FORCING_NAMES:
            return self._infer_forcing_construct(
                expression, argument_results, named_results, diagnostics
            )
        math_builtin = MATH_BUILTINS.get(expression.name)
        if math_builtin is not None:
            return self._infer_math_builtin(
                expression, math_builtin, argument_results, diagnostics
            )

        if expression.name == "select":
            return self._infer_select(expression, argument_results, diagnostics)

        return DimensionResult(status=DimensionStatus.UNKNOWN, diagnostics=diagnostics)

    def _infer_piecewise_rate(
        self,
        expression: FunctionCallIR,
    ) -> DimensionResult:
        parsed = input_schedule_call(expression, expression.span)
        if not parsed.ok or parsed.value is None:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=parsed.diagnostics,
            )
        rows = parsed.value.rows
        row_dimensions = [(self.infer(time), self.infer(rate)) for time, rate in rows]
        columns = {
            key: self.infer(unit) for key, unit in expression.named_arguments.items()
        }
        dimensions = (
            *columns.values(),
            *(dimension for row in row_dimensions for dimension in row),
        )
        diagnostics = tuple(
            diagnostic
            for dimension in dimensions
            for diagnostic in dimension.diagnostics
        )
        if any(not dimension.ok for dimension in dimensions):
            return DimensionResult(DimensionStatus.INVALID, diagnostics=diagnostics)
        clock = columns.get("time_unit")
        if (
            clock is not None
            and clock.unit is not None
            and not self.unit_system.compatible(clock.unit, self._time_unit)
        ):
            return self._invalid_forcing_units("piecewise", diagnostics, expression)
        if any(
            ("time_unit" in columns and time.unit is None)
            or ("value_unit" in columns and rate.unit is None)
            for time, rate in row_dimensions
        ):
            return DimensionResult(
                DimensionStatus.INVALID,
                diagnostics=(
                    *diagnostics,
                    Diagnostic(
                        "CHECK061",
                        DiagnosticSeverity.ERROR,
                        "piecewise rows require known dimensions when column units "
                        "are declared. Only bare numeric entries inherit column units",
                        expression.span,
                    ),
                ),
            )
        previous = float("-inf")
        for (time, _), (result, _) in zip(rows, row_dimensions, strict=True):
            if result.unit is not None and not self.unit_system.compatible(
                result.unit, self._time_unit
            ):
                return self._invalid_forcing_units("piecewise", diagnostics, expression)
            if not isinstance(time, NumberIR):
                continue
            value = time.value
            if result.unit is not None:
                scale, offset = self.unit_system.conversion_parameters(
                    result.unit, self._time_unit
                )
                value = scale * value + offset
            if not isfinite(value) or value <= previous:
                return DimensionResult(
                    status=DimensionStatus.INVALID,
                    diagnostics=(
                        *diagnostics,
                        Diagnostic(
                            "CHECK057",
                            DiagnosticSeverity.ERROR,
                            "piecewise times must be finite and "
                            "strictly increasing in the model clock",
                            time.span,
                        ),
                    ),
                )
            previous = value
        value_units = [rate.unit for _, rate in row_dimensions if rate.unit is not None]
        rate_column = columns.get("value_unit")
        if rate_column is not None and rate_column.unit is not None:
            value_units.insert(0, rate_column.unit)
        if self._first_incompatible(value_units) is not None:
            return self._invalid_forcing_units("piecewise", diagnostics, expression)
        return DimensionResult(
            status=DimensionStatus.KNOWN if value_units else DimensionStatus.UNKNOWN,
            unit=value_units[0] if value_units else None,
            diagnostics=diagnostics,
        )

    def _infer_forcing_construct(
        self,
        expression: FunctionCallIR,
        arguments: list[DimensionResult],
        named: list[DimensionResult],
        diagnostics: tuple[Diagnostic, ...],
    ) -> DimensionResult:
        results = dict(zip(expression.named_arguments, named, strict=True))
        name = expression.name
        if name == PIECEWISE_GATE:
            return DimensionResult(
                status=DimensionStatus.KNOWN,
                unit=self._dimensionless_unit,
                diagnostics=diagnostics,
                is_boolean=True,
            )
        if (
            name in {"pulse", "step", "marker", "impulse", "exponential", "transit"}
            or name == "repeat"
        ):
            output = arguments[0] if arguments else None
        else:
            output = next(
                (result for result in arguments if result.unit is not None), None
            )
            known = [result.unit for result in arguments if result.unit is not None]
            if self._first_incompatible(known) is not None:
                return self._invalid_forcing_units(name, diagnostics, expression)
        if output is None or output.unit is None:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN, diagnostics=diagnostics
            )

        time_keys = {
            "pulse": {"start", "duration"},
            "step": {"start"},
            "impulse": {"time"},
            "marker": {"time"},
            "exponential": {"start", "duration"},
            "transit": {"start", "duration"},
            "repeat": {"every", "start"},
        }.get(name, set())
        for key in time_keys:
            result = results.get(key)
            if (
                result is not None
                and result.unit is not None
                and not self.unit_system.compatible(self._time_unit, result.unit)
            ):
                return self._invalid_forcing_units(name, diagnostics, expression)

        if name in {"exponential", "transit"}:
            rate = results.get("rate")
            if (
                rate is not None
                and rate.unit is not None
                and not self._is_dimensionless(
                    self.unit_system.multiply(self._time_unit, rate.unit)
                )
            ):
                return self._invalid_forcing_units(name, diagnostics, expression)
        for key in ({"compartments"} if name == "transit" else set()) | (
            {"count"} if name == "repeat" else set()
        ):
            result = results.get(key)
            if (
                result is not None
                and result.unit is not None
                and not self._is_dimensionless(result.unit)
            ):
                return self._invalid_forcing_units(name, diagnostics, expression)
        return DimensionResult(
            status=DimensionStatus.KNOWN,
            unit=output.unit,
            diagnostics=diagnostics,
        )

    def _invalid_forcing_units(
        self,
        name: str,
        diagnostics: tuple[Diagnostic, ...],
        expression: FunctionCallIR,
    ) -> DimensionResult:
        return DimensionResult(
            status=DimensionStatus.INVALID,
            diagnostics=(
                *diagnostics,
                Diagnostic(
                    code="UNIT007",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"forcing construct '{name}' has incompatible argument units"
                    ),
                    span=expression.span,
                ),
            ),
        )

    def _infer_select(
        self,
        expression: FunctionCallIR,
        argument_results: list[DimensionResult],
        diagnostics: tuple[Diagnostic, ...],
    ) -> DimensionResult:
        # Arguments are [c1, v1, c2, v2, ..., default] (odd count, enforced
        # by the parser). Conditions must be boolean; values (including the
        # default) must be mutually dimension-compatible, and
        # that shared unit is the type of the whole `select`.
        count = len(argument_results)
        if count < 1 or count % 2 == 0:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN, diagnostics=diagnostics
            )
        condition_expressions = expression.arguments[:-1:2]
        conditions = argument_results[:-1:2]
        values = [*argument_results[1:-1:2], argument_results[-1]]
        result_is_boolean = all(value.is_boolean for value in values)

        # Constraints that are already decidable are checked *before* any
        # deferral, so an unresolved argument in one row cannot suppress a
        # genuine error in another. A bare numeric literal condition (never a
        # boolean, even though its dimension is left UNKNOWN) and an
        # incompatibility among the value units that are already known are both
        # detectable now regardless of the rest.
        condition_problems = tuple(
            problem
            for condition_expression, condition in zip(
                condition_expressions, conditions, strict=True
            )
            if (
                problem := self._require_select_condition_boolean(
                    condition_expression, condition, expression.span
                )
            )
            is not None
        )
        if condition_problems:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(*diagnostics, *condition_problems),
            )

        known_value_units = [value.unit for value in values if value.unit is not None]
        incompatible = self._first_incompatible(known_value_units)
        if incompatible is not None:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    *diagnostics,
                    Diagnostic(
                        code="UNIT007",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "select branches have incompatible "
                            f"units: [{known_value_units[0].text}] and "
                            f"[{incompatible.text}]"
                        ),
                        span=expression.span,
                    ),
                ),
            )

        # With the decidable constraints cleared, defer the *result unit* while
        # any row remains unresolved so `_infer_derived_units` retries once the
        # operands resolve, rather than pinning the unit now from whichever
        # branches happen to be known and never re-checking the rest.
        if any(result.status is DimensionStatus.UNKNOWN for result in argument_results):
            return DimensionResult(
                status=DimensionStatus.UNKNOWN,
                diagnostics=diagnostics,
                is_boolean=result_is_boolean,
            )

        if not known_value_units:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN,
                diagnostics=diagnostics,
                is_boolean=result_is_boolean,
            )
        return DimensionResult(
            status=DimensionStatus.KNOWN,
            unit=known_value_units[0],
            diagnostics=diagnostics,
            is_boolean=result_is_boolean,
        )

    def _require_select_condition_boolean(
        self,
        condition_expression: ExpressionIR,
        condition: DimensionResult,
        span: SourceSpan | None,
    ) -> Diagnostic | None:
        # A `select` condition must be a boolean. `_require_boolean_operand`
        # rejects a KNOWN non-boolean, but a bare numeric literal is left
        # UNKNOWN by `_infer_number`, so it would otherwise slip through the
        # "unknowns are lenient" rule even though it is structurally never a
        # truth value. Reject that case explicitly here.
        if condition.is_boolean:
            return None
        if _is_numeric_literal(condition_expression):
            return Diagnostic(
                code="UNIT009",
                severity=DiagnosticSeverity.ERROR,
                message=(
                    "condition of 'select' must be a boolean expression -- a "
                    "comparison or another and/or/not; write `x != 0` to test a "
                    "numeric value"
                ),
                span=span,
            )
        return self._require_boolean_operand(condition, "select", span)

    def _is_dimensionless(self, unit: Unit) -> bool:
        return self.unit_system.dimension(unit) == "dimensionless"

    def _infer_math_builtin(
        self,
        expression: FunctionCallIR,
        builtin: MathBuiltin,
        argument_results: list[DimensionResult],
        diagnostics: tuple[Diagnostic, ...],
    ) -> DimensionResult:
        # Argument count is validated in compiler/semantic.py
        # (`_check_math_builtin_arity`, CHECK052); guard defensively so a
        # malformed call cannot raise an IndexError here.
        if len(argument_results) not in builtin.arities:
            return DimensionResult(
                status=DimensionStatus.UNKNOWN, diagnostics=diagnostics
            )
        known_units = [
            result.unit for result in argument_results if result.unit is not None
        ]
        # Defer while any argument's own dimension is still unresolved so
        # `_infer_derived_units` retries once it resolves. Finalizing a
        # dimensionless/compatible result now -- from only the arguments that
        # happen to be known -- would permanently accept the call even if a
        # later-resolved argument turns out dimensioned (e.g. `sin(alias)` where
        # `alias = V` resolves to a volume): the alias would silently bypass the
        # UNIT006 that a direct `sin(V)` catches.
        any_unresolved = any(
            result.status is DimensionStatus.UNKNOWN for result in argument_results
        )
        if any_unresolved and builtin.unit_rule in (
            MathUnitRule.DIMENSIONLESS,
            MathUnitRule.SQRT,
            MathUnitRule.PRESERVE,
            MathUnitRule.COMPATIBLE_TO_DIMENSIONLESS,
            MathUnitRule.COMPATIBLE_PRESERVE,
        ):
            return DimensionResult(
                status=DimensionStatus.UNKNOWN, diagnostics=diagnostics
            )

        match builtin.unit_rule:
            case MathUnitRule.DIMENSIONLESS:
                for result in argument_results:
                    if result.unit is not None and not self._is_dimensionless(
                        result.unit
                    ):
                        return DimensionResult(
                            status=DimensionStatus.INVALID,
                            diagnostics=(
                                *diagnostics,
                                Diagnostic(
                                    code="UNIT006",
                                    severity=DiagnosticSeverity.ERROR,
                                    message=(
                                        f"function '{expression.name}' requires a "
                                        "dimensionless argument, got "
                                        f"[{result.unit.text}]"
                                    ),
                                    span=expression.span,
                                ),
                            ),
                        )
                return DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=self.unit_system.parse("unitless"),
                    diagnostics=diagnostics,
                )

            case MathUnitRule.PRESERVE:
                argument_unit = known_units[0] if known_units else None
                if argument_unit is None:
                    return DimensionResult(
                        status=DimensionStatus.UNKNOWN, diagnostics=diagnostics
                    )
                return DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=argument_unit,
                    diagnostics=diagnostics,
                )

            case MathUnitRule.SQRT:
                argument_unit = known_units[0] if known_units else None
                if argument_unit is None:
                    return DimensionResult(
                        status=DimensionStatus.UNKNOWN, diagnostics=diagnostics
                    )
                return DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=self.unit_system.power(argument_unit, 0.5),
                    diagnostics=diagnostics,
                )

            case (
                MathUnitRule.COMPATIBLE_TO_DIMENSIONLESS
                | MathUnitRule.COMPATIBLE_PRESERVE
            ):
                incompatible = self._first_incompatible(known_units)
                if incompatible is not None:
                    return DimensionResult(
                        status=DimensionStatus.INVALID,
                        diagnostics=(
                            *diagnostics,
                            Diagnostic(
                                code="UNIT007",
                                severity=DiagnosticSeverity.ERROR,
                                message=(
                                    f"function '{expression.name}' requires "
                                    "dimensionally compatible arguments: "
                                    f"[{known_units[0].text}] and "
                                    f"[{incompatible.text}]"
                                ),
                                span=expression.span,
                            ),
                        ),
                    )
                if builtin.unit_rule is MathUnitRule.COMPATIBLE_TO_DIMENSIONLESS:
                    return DimensionResult(
                        status=DimensionStatus.KNOWN,
                        unit=self.unit_system.parse("unitless"),
                        diagnostics=diagnostics,
                    )
                if not known_units:
                    return DimensionResult(
                        status=DimensionStatus.UNKNOWN, diagnostics=diagnostics
                    )
                return DimensionResult(
                    status=DimensionStatus.KNOWN,
                    unit=known_units[0],
                    diagnostics=diagnostics,
                )

    def _first_incompatible(self, known_units: list[Unit]) -> Unit | None:
        # Returns the first argument unit dimensionally incompatible with the
        # first known argument unit. Compatible scales are normalized by the
        # compiler before backend execution.
        if not known_units:
            return None
        reference = known_units[0]
        for unit in known_units[1:]:
            if not self.unit_system.compatible(reference, unit):
                return unit
        return None

    def _infer_convert(self, expression: FunctionCallIR) -> DimensionResult:
        target = conversion_target(expression)
        if target is None:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    Diagnostic(
                        code="UNIT004",
                        severity=DiagnosticSeverity.ERROR,
                        message="expected `convert(value, [unit])`",
                        span=expression.span,
                    ),
                ),
            )

        source = self.infer(expression.arguments[0])
        if not source.ok:
            return source
        diagnostics = source.diagnostics
        try:
            target_unit = self.unit_system.parse(target.unit)
        except UnitError as error:
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    *diagnostics,
                    Diagnostic(
                        code="UNIT001",
                        severity=DiagnosticSeverity.ERROR,
                        message=str(error),
                        span=target.span,
                    ),
                ),
            )

        if source.unit is None:
            return DimensionResult(
                status=DimensionStatus.KNOWN,
                unit=target_unit,
                diagnostics=diagnostics,
            )
        if not self.unit_system.compatible(source.unit, target_unit):
            return DimensionResult(
                status=DimensionStatus.INVALID,
                diagnostics=(
                    *diagnostics,
                    Diagnostic(
                        code="UNIT002",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "convert requires compatible source and target units: "
                            f"[{source.unit.text}] and [{target_unit.text}]"
                        ),
                        span=expression.span,
                    ),
                ),
            )
        return DimensionResult(
            status=DimensionStatus.KNOWN,
            unit=target_unit,
            diagnostics=diagnostics,
        )


def _is_numeric_literal(expression: ExpressionIR) -> bool:
    # A bare number, or a sign applied to one (`-1`), is structurally a
    # numeric literal -- never a boolean -- regardless of whether it carries a
    # unit. Used to reject numeric `select` conditions that `_infer_number`
    # otherwise leaves UNKNOWN and thus unchecked.
    return _numeric_literal_value(expression) is not None


def _numeric_literal_value(expression: ExpressionIR) -> float | None:
    # A power exponent must structurally be a numeric literal, but the
    # parser represents a negative literal as UnaryOpIR(MINUS, NumberIR(...))
    # rather than a NumberIR carrying a negative value (see
    # parser/expressions.py). Without unwrapping that, an ordinary
    # reciprocal expression like "k^-1" was rejected as UNIT003 even though
    # it's dimensionally perfectly well-defined.
    if isinstance(expression, NumberIR):
        return expression.value
    if isinstance(expression, UnaryOpIR) and isinstance(expression.operand, NumberIR):
        sign = -1.0 if expression.operator is UnaryOperator.MINUS else 1.0
        return sign * expression.operand.value
    return None


def unit_text_from_expression(expression: ExpressionIR | None) -> str | None:
    if expression is None:
        return None
    if isinstance(expression, NameIR):
        return ".".join(expression.parts)
    if isinstance(expression, UnitLiteralIR):
        return expression.unit
    if isinstance(expression, UnitAnnotatedIR):
        return expression.unit
    if isinstance(expression, NumberIR):
        if expression.unit is None:
            return str(int(expression.value)) if expression.value.is_integer() else None
        return f"{expression.value:g} {expression.unit}"
    if isinstance(expression, BinaryOpIR):
        left = unit_text_from_expression(expression.left)
        right = unit_text_from_expression(expression.right)
        if left is None or right is None:
            return None
        match expression.operator:
            case BinaryOperator.MULTIPLY:
                return f"{left}*{right}"
            case BinaryOperator.DIVIDE:
                return f"{left}/{right}"
            case BinaryOperator.POWER:
                return f"{left}^{right}"
            case BinaryOperator.ADD | BinaryOperator.SUBTRACT:
                return None
    return None


def required_units(
    expression: ExpressionIR,
    expected: Unit,
    checker: DimensionChecker,
) -> dict[str, Unit]:
    """Units that names of unknown dimension need for `expression` to have `expected`.

    Works backwards through the expression: in `-k * x` that must be [mg/h]
    with `x` in [mg], `k` needs [1/h]. Only one unknown operand per product
    or quotient can be solved; anything else (unknown on both sides, a
    `select`, a non-literal exponent) contributes nothing, so the result is
    a hint, never a guess.
    """
    unit_system = checker.unit_system
    unitless = unit_system.parse("unitless")
    found: dict[str, Unit] = {}

    def known(node: ExpressionIR) -> Unit | None:
        if _is_numeric_literal(node) and getattr(node, "unit", None) is None:
            return unitless
        result = checker.infer(node)
        return result.unit if result.status is DimensionStatus.KNOWN else None

    def solve(node: ExpressionIR, target: Unit) -> None:
        if known(node) is not None:
            return
        if isinstance(node, NameIR):
            found.setdefault(".".join(node.parts), target)
        elif isinstance(node, UnaryOpIR) and node.operator is not UnaryOperator.NOT:
            solve(node.operand, target)
        elif isinstance(node, BinaryOpIR):
            left, right = known(node.left), known(node.right)
            match node.operator:
                case BinaryOperator.ADD | BinaryOperator.SUBTRACT:
                    solve(node.left, target)
                    solve(node.right, target)
                case BinaryOperator.MULTIPLY if right is not None:
                    solve(node.left, unit_system.divide(target, right))
                case BinaryOperator.MULTIPLY if left is not None:
                    solve(node.right, unit_system.divide(target, left))
                case BinaryOperator.DIVIDE if right is not None:
                    solve(node.left, unit_system.multiply(target, right))
                case BinaryOperator.DIVIDE if left is not None:
                    solve(node.right, unit_system.divide(left, target))
        elif isinstance(node, FunctionCallIR):
            builtin = MATH_BUILTINS.get(node.name)
            rule = None if builtin is None else builtin.unit_rule
            if rule is MathUnitRule.DIMENSIONLESS:
                for argument in node.arguments:
                    solve(argument, unitless)
            elif node.name in {"min", "max"} or rule in {
                MathUnitRule.PRESERVE,
                MathUnitRule.COMPATIBLE_PRESERVE,
            }:
                for argument in node.arguments:
                    solve(argument, target)

    solve(expression, expected)
    return found
