"""Checked-IR derivative lowering for the first E19 slice.

This module generates native C value and Jacobian functions for a deliberately
small subset: event-free models without derived values, direct numeric
parameters, and arithmetic expressions.  It is not yet a production backend and
does not claim forward sensitivities or complete target gradients.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from kinedym.backends.native_codegen import (
    _ORDERING_OPERATORS,
    _assert_supported,
    _expression_c,
    _native_outputs,
    _RepeatTangentIR,
    _SwitchIR,
)
from kinedym.backends.native_compiler import (
    NativeCompilerChoice,
    compile_native_library,
    native_library_name,
    resolve_native_compiler,
    selected_native_compiler,
)
from kinedym.backends.numeric_plan import NumericPlan
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    UnaryOperator,
    UnaryOpIR,
    UnitAnnotatedIR,
)


class NativeDerivativeCodegenError(ValueError):
    """The checked model is outside this first derivative-lowering slice."""


_SWITCHING_BINARY_OPERATORS = frozenset(
    {
        BinaryOperator.LESS,
        BinaryOperator.LESS_EQUAL,
        BinaryOperator.GREATER,
        BinaryOperator.GREATER_EQUAL,
        BinaryOperator.EQUAL,
        BinaryOperator.NOT_EQUAL,
        BinaryOperator.AND,
        BinaryOperator.OR,
    }
)
#: Builtins that are piecewise constant in their arguments or jump where an
#: argument crosses a threshold.
_SWITCHING_FUNCTIONS = frozenset({"mod", "floor", "ceil"})


def _references(
    expression: ExpressionIR,
    variable: str,
    derived_expressions: Mapping[str, ExpressionIR] | None,
) -> bool:
    """Whether ``expression`` varies with ``variable``.

    A ``_SwitchIR`` is held constant between located crossings, so it does
    not vary with any variable.
    """
    if isinstance(expression, _SwitchIR):
        return False
    if isinstance(expression, NameIR):
        name = ".".join(expression.parts)
        if derived_expressions is not None and name in derived_expressions:
            return _references(derived_expressions[name], variable, derived_expressions)
        return name == variable
    if isinstance(expression, UnitAnnotatedIR):
        return _references(expression.expression, variable, derived_expressions)
    if isinstance(expression, UnaryOpIR):
        return _references(expression.operand, variable, derived_expressions)
    if isinstance(expression, BinaryOpIR):
        return _references(
            expression.left, variable, derived_expressions
        ) or _references(expression.right, variable, derived_expressions)
    if isinstance(expression, FunctionCallIR):
        return any(
            _references(argument, variable, derived_expressions)
            for argument in (
                *expression.arguments,
                *expression.named_arguments.values(),
            )
        )
    return False


def _switching_derivative(
    expression: ExpressionIR,
    construct: str,
    variable: str,
    derived_expressions: Mapping[str, ExpressionIR] | None,
) -> ExpressionIR:
    """Return zero for a switch that does not move with ``variable``.

    A switch whose condition depends on a state or sensitivity parameter
    makes the right-hand side jump on a moving surface. Only the LSODA
    sensitivity solver locates such crossings and applies their corrections,
    and only for ordering comparisons, which it wraps in ``_SwitchIR``.
    """
    if _references(expression, variable, derived_expressions):
        located = (
            isinstance(expression, BinaryOpIR)
            and expression.operator in _ORDERING_OPERATORS
        )
        support = (
            "supported only by native LSODA forward sensitivities in models "
            "without root events"
            if located
            else "not supported by native derivatives"
        )
        raise NativeDerivativeCodegenError(
            f"{construct} depends on {variable!r}; switches that move with a "
            f"state or sampled parameter are {support}"
        )
    return NumberIR(0.0)


def _binary(
    operator: BinaryOperator, left: ExpressionIR, right: ExpressionIR
) -> BinaryOpIR:
    return BinaryOpIR(operator, left, right)


def _call(name: str, *arguments: ExpressionIR) -> FunctionCallIR:
    return FunctionCallIR(name, arguments)


def math_function_derivative(
    name: str,
    arguments: tuple[ExpressionIR, ...],
    derivatives: tuple[ExpressionIR, ...],
) -> ExpressionIR:
    """Chain-rule derivative of a smooth or piecewise-smooth math builtin.

    ``derivatives`` holds the derivative of each argument. ``abs`` and
    ``clamp`` use the one-sided derivative selected by comparison at their
    kinks.
    """
    multiply, divide = BinaryOperator.MULTIPLY, BinaryOperator.DIVIDE
    add, subtract = BinaryOperator.ADD, BinaryOperator.SUBTRACT
    one = NumberIR(1.0)
    if len(arguments) == 1:
        u, du = arguments[0], derivatives[0]
        if name in {"exp", "expm1"}:
            return _binary(multiply, _call("exp", u), du)
        if name == "log":
            return _binary(divide, du, u)
        if name in {"log10", "log2"}:
            base = 10.0 if name == "log10" else 2.0
            return _binary(
                divide, du, _binary(multiply, u, _call("log", NumberIR(base)))
            )
        if name == "log1p":
            return _binary(divide, du, _binary(add, one, u))
        if name == "sin":
            return _binary(multiply, _call("cos", u), du)
        if name == "cos":
            return UnaryOpIR(
                UnaryOperator.MINUS, _binary(multiply, _call("sin", u), du)
            )
        if name == "tan":
            cosine = _call("cos", u)
            return _binary(divide, du, _binary(multiply, cosine, cosine))
        if name in {"asin", "acos"}:
            root = _call("sqrt", _binary(subtract, one, _binary(multiply, u, u)))
            derivative = _binary(divide, du, root)
            if name == "acos":
                return UnaryOpIR(UnaryOperator.MINUS, derivative)
            return derivative
        if name == "atan":
            return _binary(divide, du, _binary(add, one, _binary(multiply, u, u)))
        if name == "sinh":
            return _binary(multiply, _call("cosh", u), du)
        if name == "cosh":
            return _binary(multiply, _call("sinh", u), du)
        if name == "tanh":
            cosh = _call("cosh", u)
            return _binary(divide, du, _binary(multiply, cosh, cosh))
        if name == "sqrt":
            return _binary(
                divide, du, _binary(multiply, NumberIR(2.0), _call("sqrt", u))
            )
        if name == "normal_cdf":
            density = _binary(
                multiply,
                NumberIR(0.3989422804014327),
                _call(
                    "exp",
                    _binary(multiply, NumberIR(-0.5), _binary(multiply, u, u)),
                ),
            )
            return _binary(multiply, density, du)
        if name == "abs":
            zero = NumberIR(0.0)
            sign = _binary(
                subtract,
                _binary(BinaryOperator.GREATER, u, zero),
                _binary(BinaryOperator.LESS, u, zero),
            )
            return _binary(multiply, sign, du)
    if len(arguments) == 2 and name in {"atan2", "hypot"}:
        first, second = arguments
        d_first, d_second = derivatives
        if name == "atan2":
            numerator = _binary(
                subtract,
                _binary(multiply, second, d_first),
                _binary(multiply, first, d_second),
            )
            denominator = _binary(
                add,
                _binary(multiply, first, first),
                _binary(multiply, second, second),
            )
            return _binary(divide, numerator, denominator)
        numerator = _binary(
            add,
            _binary(multiply, first, d_first),
            _binary(multiply, second, d_second),
        )
        return _binary(divide, numerator, _call("hypot", first, second))
    if len(arguments) == 3 and name == "clamp":
        value, lower, upper = arguments
        d_value, d_lower, d_upper = derivatives
        below = _binary(BinaryOperator.LESS, value, lower)
        above = _binary(BinaryOperator.GREATER, value, upper)
        inside = _binary(subtract, _binary(subtract, one, below), above)
        return _binary(
            add,
            _binary(
                add,
                _binary(multiply, below, d_lower),
                _binary(multiply, above, d_upper),
            ),
            _binary(multiply, inside, d_value),
        )
    raise NativeDerivativeCodegenError(
        f"function {name!r} has no native derivative rule"
    )


@dataclass(frozen=True, slots=True)
class NativeDerivativeArtifact:
    source_path: Path
    library_path: Path
    state_names: tuple[str, ...]
    parameter_names: tuple[str, ...]
    output_names: tuple[str, ...]
    state_units: tuple[str | None, ...]
    parameter_units: tuple[str | None, ...]
    output_units: tuple[str | None, ...]

    def derivative_manifest(self) -> dict[str, object]:
        return {
            "schema": "kinedym.native-derivative-artifact/v1",
            "state_names": list(self.state_names),
            "parameter_names": list(self.parameter_names),
            "output_names": list(self.output_names),
            "state_units": list(self.state_units),
            "parameter_units": list(self.parameter_units),
            "output_units": list(self.output_units),
            "buffer_order": "C row-major (last index fastest)",
        }


def _differentiate_expression(
    expression: ExpressionIR,
    variable: str,
    derived_expressions: dict[str, ExpressionIR] | None = None,
    *,
    repeat_call_indices: Mapping[int, int] | None = None,
    repeat_parameter_index: int | None = None,
) -> ExpressionIR:
    """Differentiate a supported checked-IR expression with respect to ``variable``."""
    if isinstance(expression, NumberIR | _SwitchIR):
        return NumberIR(0.0)
    if isinstance(expression, NameIR):
        name = ".".join(expression.parts)
        if derived_expressions is not None and name in derived_expressions:
            return _differentiate_expression(
                derived_expressions[name],
                variable,
                derived_expressions,
                repeat_call_indices=repeat_call_indices,
                repeat_parameter_index=repeat_parameter_index,
            )
        return NumberIR(1.0 if name == variable else 0.0)
    if isinstance(expression, UnitAnnotatedIR):
        return _differentiate_expression(
            expression.expression,
            variable,
            derived_expressions,
            repeat_call_indices=repeat_call_indices,
            repeat_parameter_index=repeat_parameter_index,
        )
    if isinstance(expression, UnaryOpIR):
        if expression.operator is UnaryOperator.NOT:
            return _switching_derivative(
                expression, "'not'", variable, derived_expressions
            )
        derivative = _differentiate_expression(
            expression.operand,
            variable,
            derived_expressions,
            repeat_call_indices=repeat_call_indices,
            repeat_parameter_index=repeat_parameter_index,
        )
        if expression.operator is UnaryOperator.PLUS:
            return derivative
        if expression.operator is UnaryOperator.MINUS:
            return UnaryOpIR(UnaryOperator.MINUS, derivative)
        raise NativeDerivativeCodegenError(
            f"unsupported unary operator: {expression.operator!r}"
        )
    if isinstance(expression, BinaryOpIR):
        if expression.operator in _SWITCHING_BINARY_OPERATORS:
            return _switching_derivative(
                expression,
                f"operator {expression.operator.value!r}",
                variable,
                derived_expressions,
            )
        left = expression.left
        right = expression.right
        left_derivative = _differentiate_expression(
            left,
            variable,
            derived_expressions,
            repeat_call_indices=repeat_call_indices,
            repeat_parameter_index=repeat_parameter_index,
        )
        right_derivative = _differentiate_expression(
            right,
            variable,
            derived_expressions,
            repeat_call_indices=repeat_call_indices,
            repeat_parameter_index=repeat_parameter_index,
        )
        if expression.operator in {BinaryOperator.ADD, BinaryOperator.SUBTRACT}:
            return BinaryOpIR(expression.operator, left_derivative, right_derivative)
        if expression.operator is BinaryOperator.MULTIPLY:
            return BinaryOpIR(
                BinaryOperator.ADD,
                BinaryOpIR(BinaryOperator.MULTIPLY, left_derivative, right),
                BinaryOpIR(BinaryOperator.MULTIPLY, left, right_derivative),
            )
        if expression.operator is BinaryOperator.DIVIDE:
            numerator = BinaryOpIR(
                BinaryOperator.SUBTRACT,
                BinaryOpIR(BinaryOperator.MULTIPLY, left_derivative, right),
                BinaryOpIR(BinaryOperator.MULTIPLY, left, right_derivative),
            )
            denominator = BinaryOpIR(BinaryOperator.MULTIPLY, right, right)
            return BinaryOpIR(BinaryOperator.DIVIDE, numerator, denominator)
        if expression.operator is BinaryOperator.POWER:
            if isinstance(right, NumberIR):
                exponent = float(right.value)
                power = BinaryOpIR(
                    BinaryOperator.POWER,
                    left,
                    NumberIR(exponent - 1.0),
                )
                return BinaryOpIR(
                    BinaryOperator.MULTIPLY,
                    NumberIR(exponent),
                    BinaryOpIR(BinaryOperator.MULTIPLY, power, left_derivative),
                )
            # d(a^b) = b * a^(b - 1) * da/dx + a^b * log(a) * db/dx. Each term
            # is emitted only when its factor depends on ``variable``, so a
            # fixed exponent keeps the power rule at a = 0. Where a^b is zero
            # the log term is its limit, zero.
            terms: list[ExpressionIR] = []
            if _references(left, variable, derived_expressions):
                terms.append(
                    BinaryOpIR(
                        BinaryOperator.MULTIPLY,
                        right,
                        BinaryOpIR(
                            BinaryOperator.MULTIPLY,
                            BinaryOpIR(
                                BinaryOperator.POWER,
                                left,
                                BinaryOpIR(
                                    BinaryOperator.SUBTRACT, right, NumberIR(1.0)
                                ),
                            ),
                            left_derivative,
                        ),
                    )
                )
            if _references(right, variable, derived_expressions):
                power = BinaryOpIR(BinaryOperator.POWER, left, right)
                log_term = BinaryOpIR(
                    BinaryOperator.MULTIPLY,
                    BinaryOpIR(
                        BinaryOperator.MULTIPLY,
                        power,
                        FunctionCallIR("log", (left,)),
                    ),
                    right_derivative,
                )
                terms.append(
                    FunctionCallIR(
                        "select",
                        (
                            BinaryOpIR(BinaryOperator.EQUAL, power, NumberIR(0.0)),
                            NumberIR(0.0),
                            log_term,
                        ),
                    )
                )
            if not terms:
                return NumberIR(0.0)
            if len(terms) == 1:
                return terms[0]
            return BinaryOpIR(BinaryOperator.ADD, terms[0], terms[1])
        raise NativeDerivativeCodegenError(
            f"unsupported binary operator: {expression.operator!r}"
        )
    if isinstance(expression, FunctionCallIR):
        if expression.name == "convert":
            return _differentiate_expression(
                expression.arguments[0],
                variable,
                derived_expressions,
                repeat_call_indices=repeat_call_indices,
                repeat_parameter_index=repeat_parameter_index,
            )
        if expression.name in {"pulse", "step"}:
            magnitude_derivative = _differentiate_expression(
                expression.arguments[0],
                variable,
                derived_expressions,
                repeat_call_indices=repeat_call_indices,
                repeat_parameter_index=repeat_parameter_index,
            )
            return FunctionCallIR(
                expression.name,
                (magnitude_derivative,),
                expression.named_arguments,
            )
        if expression.name == "sequence":
            # A sum of shapes differentiates term by term.
            return FunctionCallIR(
                "sequence",
                tuple(
                    _differentiate_expression(
                        part,
                        variable,
                        derived_expressions,
                        repeat_call_indices=repeat_call_indices,
                        repeat_parameter_index=repeat_parameter_index,
                    )
                    for part in expression.arguments
                ),
                {},
            )
        if expression.name == "repeat":
            if repeat_parameter_index is None:
                return NumberIR(0.0)
            if repeat_call_indices is None or id(expression) not in repeat_call_indices:
                raise NativeDerivativeCodegenError(
                    "repeat derivative requires a registered forcing helper"
                )
            return _RepeatTangentIR(
                repeat_call_indices[id(expression)], repeat_parameter_index
            )
        if expression.name == "select":
            # With conditions fixed in ``variable`` the selected row is
            # piecewise constant, so the derivative selects among the branch
            # derivatives. A condition that moves with ``variable`` makes the
            # right-hand side jump on a moving surface, which needs event
            # corrections that forward sensitivities do not apply.
            from kinedym.backends.numeric_plan import select_branches

            branches = tuple(select_branches(expression))
            for condition, _value in branches:
                _switching_derivative(
                    condition,
                    "a 'select' condition",
                    variable,
                    derived_expressions,
                )
            derivative_arguments: list[ExpressionIR] = []
            for condition, value in branches:
                derivative_arguments.append(condition)
                derivative_arguments.append(
                    _differentiate_expression(
                        value,
                        variable,
                        derived_expressions,
                        repeat_call_indices=repeat_call_indices,
                        repeat_parameter_index=repeat_parameter_index,
                    )
                )
            derivative_arguments.append(
                _differentiate_expression(
                    expression.arguments[-1],
                    variable,
                    derived_expressions,
                    repeat_call_indices=repeat_call_indices,
                    repeat_parameter_index=repeat_parameter_index,
                )
            )
            return FunctionCallIR("select", tuple(derivative_arguments))
        if expression.name in _SWITCHING_FUNCTIONS:
            return _switching_derivative(
                expression,
                f"function {expression.name!r}",
                variable,
                derived_expressions,
            )
        return math_function_derivative(
            expression.name,
            expression.arguments,
            tuple(
                _differentiate_expression(
                    argument,
                    variable,
                    derived_expressions,
                    repeat_call_indices=repeat_call_indices,
                    repeat_parameter_index=repeat_parameter_index,
                )
                for argument in expression.arguments
            ),
        )
    raise NativeDerivativeCodegenError(
        f"unsupported derivative expression node: {type(expression).__name__}"
    )


def _assert_derivative_supported(model: ModelIR) -> None:
    _assert_supported(model)


def _resolver(
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    derived_names: tuple[str, ...] = (),
) -> tuple[dict[str, int], Callable[[str], str]]:
    state_index = {name: index for index, name in enumerate(state_names)}
    parameter_index = {name: index for index, name in enumerate(parameter_names)}
    derived_index = {name: index for index, name in enumerate(derived_names)}

    def resolve(name: str) -> str:
        if name == "t":
            return "time"
        if name in state_index:
            return f"y_{state_index[name]}"
        if name in parameter_index:
            return f"p_{parameter_index[name]}"
        if name in derived_index:
            return f"d_{derived_index[name]}"
        raise NativeDerivativeCodegenError(f"unresolved derivative name: {name!r}")

    return state_index, resolve


def _derived_local_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    repeat_names: Mapping[int, str] | None = None,
) -> list[str]:
    _, resolve = _resolver(state_names, parameter_names, tuple(plan.derived_names))
    derived_by_name = {derived.name: derived for derived in model.derived_values}
    lines: list[str] = []
    for index, name in enumerate(plan.derived_names):
        expression = derived_by_name[name].expression
        value = _expression_c(expression, resolve, repeat_names)
        lines.append(f"    double d_{index} = {value};")
        lines.append(f"    (void)d_{index};")
    return lines


def _parameter_struct_lines(parameter_count: int) -> list[str]:
    lines = ["typedef struct {"]
    lines.extend(f"    double p_{index};" for index in range(parameter_count))
    lines.append("} KinedymNativeParameters;")
    return lines


def _rhs_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
) -> list[str]:
    state_index, resolve = _resolver(
        state_names, parameter_names, tuple(plan.derived_names)
    )
    lines = [
        "int kinedym_rhs(",
        "    double time,",
        "    const double *y,",
        "    double *dydt,",
        "    void *user_data",
        ") {",
        "    (void)time;",
        "    if (y == NULL || dydt == NULL || user_data == NULL) {",
        "        return -1;",
        "    }",
        "    const KinedymNativeParameters *parameters = "
        "        (const KinedymNativeParameters *)user_data;",
    ]
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(len(state_names)):
        lines.append(f"    double y_{index} = y[{index}];")
        lines.append(f"    (void)y_{index};")
    lines.extend(_derived_local_lines(model, plan, state_names, parameter_names))
    for equation in model.equations:
        target_index = state_index[equation.target]
        expression = " + ".join(_expression_c(term, resolve) for term in equation.terms)
        lines.append(f"    dydt[{target_index}] = {expression};")
    lines.extend(["    return 0;", "}", ""])
    return lines


def _output_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
) -> list[str]:
    _, resolve = _resolver(state_names, parameter_names, tuple(plan.derived_names))
    outputs = _native_outputs(model)
    lines = [
        "int kinedym_output(",
        "    double time,",
        "    const double *y,",
        "    const KinedymNativeParameters *parameters,",
        "    double *outputs",
        ") {",
        "    (void)time;",
        *(
            ["    if (parameters == NULL || outputs == NULL) {"]
            if not state_names
            else ["    if (y == NULL || parameters == NULL || outputs == NULL) {"]
        ),
        "        return -1;",
        "    }",
    ]
    if not state_names:
        lines.append("    (void)y;")
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(len(state_names)):
        lines.append(f"    double y_{index} = y[{index}];")
        lines.append(f"    (void)y_{index};")
    lines.extend(_derived_local_lines(model, plan, state_names, parameter_names))
    for output_index, (_, expression) in enumerate(outputs):
        lines.append(
            f"    outputs[{output_index}] = {_expression_c(expression, resolve)};"
        )
    lines.extend(["    return 0;", "}", ""])
    return lines


def _rhs_jacobian_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    *,
    repeat_names: Mapping[int, str] | None = None,
    repeat_call_indices: Mapping[int, int] | None = None,
) -> list[str]:
    state_index, resolve = _resolver(
        state_names, parameter_names, tuple(plan.derived_names)
    )
    derived_expressions = {
        derived.name: derived.expression for derived in model.derived_values
    }
    lines = [
        "int kinedym_rhs_jacobian(",
        "    double time,",
        "    const double *y,",
        "    const KinedymNativeParameters *parameters,",
        "    double *jacobian",
        ") {",
        "    (void)time;",
        "    if (y == NULL || parameters == NULL || jacobian == NULL) {",
        "        return -1;",
        "    }",
    ]
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(len(state_names)):
        lines.append(f"    double y_{index} = y[{index}];")
        lines.append(f"    (void)y_{index};")
    lines.extend(
        _derived_local_lines(model, plan, state_names, parameter_names, repeat_names)
    )
    for equation in model.equations:
        target_index = state_index[equation.target]
        for state_index_value, state_name in enumerate(state_names):
            derivative = " + ".join(
                _expression_c(
                    _differentiate_expression(
                        term,
                        state_name,
                        derived_expressions,
                        repeat_call_indices=repeat_call_indices,
                    ),
                    resolve,
                    repeat_names,
                )
                for term in equation.terms
            )
            lines.append(
                f"    jacobian[{target_index} * {len(state_names)} + "
                f"{state_index_value}] = {derivative};"
            )
    lines.extend(["    return 0;", "}", ""])
    return lines


def _rhs_parameter_jacobian_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    *,
    repeat_names: Mapping[int, str] | None = None,
    repeat_call_indices: Mapping[int, int] | None = None,
    selected_parameter_names: frozenset[str] | None = None,
) -> list[str]:
    state_index, resolve = _resolver(
        state_names, parameter_names, tuple(plan.derived_names)
    )
    derived_expressions = {
        derived.name: derived.expression for derived in model.derived_values
    }
    lines = [
        "int kinedym_rhs_parameter_jacobian(",
        "    double time,",
        "    const double *y,",
        "    const KinedymNativeParameters *parameters,",
        "    double *jacobian",
        ") {",
        "    (void)time;",
        "    if (y == NULL || parameters == NULL || jacobian == NULL) {",
        "        return -1;",
        "    }",
    ]
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(len(state_names)):
        lines.append(f"    double y_{index} = y[{index}];")
        lines.append(f"    (void)y_{index};")
    lines.extend(
        _derived_local_lines(model, plan, state_names, parameter_names, repeat_names)
    )
    for equation in model.equations:
        target_index = state_index[equation.target]
        for parameter_index_value, parameter_name in enumerate(parameter_names):
            if (
                selected_parameter_names is not None
                and parameter_name not in selected_parameter_names
            ):
                derivative = "0.0"
            else:
                derivative = " + ".join(
                    _expression_c(
                        _differentiate_expression(
                            term,
                            parameter_name,
                            derived_expressions,
                            repeat_call_indices=repeat_call_indices,
                            repeat_parameter_index=parameter_index_value,
                        ),
                        resolve,
                        repeat_names,
                    )
                    for term in equation.terms
                )
            lines.append(
                f"    jacobian[{target_index} * {len(parameter_names)} + "
                f"{parameter_index_value}] = {derivative};"
            )
    lines.extend(["    return 0;", "}", ""])
    return lines


def _output_jacobian_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    *,
    repeat_names: Mapping[int, str] | None = None,
    repeat_call_indices: Mapping[int, int] | None = None,
) -> list[str]:
    _, resolve = _resolver(state_names, parameter_names, tuple(plan.derived_names))
    derived_expressions = {
        derived.name: derived.expression for derived in model.derived_values
    }
    outputs = _native_outputs(model)
    lines = [
        "int kinedym_output_jacobian(",
        "    double time,",
        "    const double *y,",
        "    const KinedymNativeParameters *parameters,",
        "    double *jacobian",
        ") {",
        "    (void)time;",
        *(
            ["    if (parameters == NULL || jacobian == NULL) {"]
            if not state_names
            else ["    if (y == NULL || parameters == NULL || jacobian == NULL) {"]
        ),
        "        return -1;",
        "    }",
    ]
    if not state_names:
        lines.append("    (void)y;")
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(len(state_names)):
        lines.append(f"    double y_{index} = y[{index}];")
        lines.append(f"    (void)y_{index};")
    lines.extend(
        _derived_local_lines(model, plan, state_names, parameter_names, repeat_names)
    )
    for output_index, (_, expression) in enumerate(outputs):
        for state_index_value, state_name in enumerate(state_names):
            derivative = _expression_c(
                _differentiate_expression(
                    expression,
                    state_name,
                    derived_expressions,
                    repeat_call_indices=repeat_call_indices,
                ),
                resolve,
                repeat_names,
            )
            lines.append(
                f"    jacobian[{output_index} * {len(state_names)} + "
                f"{state_index_value}] = {derivative};"
            )
    lines.extend(["    return 0;", "}", ""])
    return lines


def _output_parameter_jacobian_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
    *,
    repeat_names: Mapping[int, str] | None = None,
    repeat_call_indices: Mapping[int, int] | None = None,
    selected_parameter_names: frozenset[str] | None = None,
) -> list[str]:
    _, resolve = _resolver(state_names, parameter_names, tuple(plan.derived_names))
    derived_expressions = {
        derived.name: derived.expression for derived in model.derived_values
    }
    outputs = _native_outputs(model)
    lines = [
        "int kinedym_output_parameter_jacobian(",
        "    double time,",
        "    const double *y,",
        "    const KinedymNativeParameters *parameters,",
        "    double *jacobian",
        ") {",
        "    (void)time;",
        *(
            ["    if (parameters == NULL || jacobian == NULL) {"]
            if not state_names
            else ["    if (y == NULL || parameters == NULL || jacobian == NULL) {"]
        ),
        "        return -1;",
        "    }",
    ]
    if not state_names:
        lines.append("    (void)y;")
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(len(state_names)):
        lines.append(f"    double y_{index} = y[{index}];")
        lines.append(f"    (void)y_{index};")
    lines.extend(
        _derived_local_lines(model, plan, state_names, parameter_names, repeat_names)
    )
    for output_index, (_, expression) in enumerate(outputs):
        for parameter_index_value, parameter_name in enumerate(parameter_names):
            if (
                selected_parameter_names is not None
                and parameter_name not in selected_parameter_names
            ):
                derivative = "0.0"
            else:
                derivative = _expression_c(
                    _differentiate_expression(
                        expression,
                        parameter_name,
                        derived_expressions,
                        repeat_call_indices=repeat_call_indices,
                        repeat_parameter_index=parameter_index_value,
                    ),
                    resolve,
                    repeat_names,
                )
            lines.append(
                f"    jacobian[{output_index} * {len(parameter_names)} + "
                f"{parameter_index_value}] = {derivative};"
            )
    lines.extend(["    return 0;", "}", ""])
    return lines


def _initial_jacobian_lines(
    model: ModelIR,
    plan: NumericPlan,
    state_names: tuple[str, ...],
    parameter_names: tuple[str, ...],
) -> list[str]:
    _, resolve = _resolver(state_names, parameter_names)
    lines = [
        "int kinedym_initial_jacobian(",
        "    const KinedymNativeParameters *parameters,",
        "    double *jacobian",
        ") {",
        "    if (parameters == NULL || jacobian == NULL) {",
        "        return -1;",
        "    }",
    ]
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for state_index_value, state in enumerate(model.states):
        for parameter_index_value, parameter_name in enumerate(parameter_names):
            derivative = _expression_c(
                _differentiate_expression(state.initial, parameter_name), resolve
            )
            lines.append(
                f"    jacobian[{state_index_value} * {len(parameter_names)} + "
                f"{parameter_index_value}] = {derivative};"
            )
    lines.extend(["    return 0;", "}", ""])
    return lines


def build_native_derivative_source(model: ModelIR, plan: NumericPlan) -> str:
    _assert_derivative_supported(model)
    state_names = plan.state_names
    parameter_names = plan.parameter_names
    lines = [
        "#include <math.h>",
        "#include <stddef.h>",
        "",
    ]
    lines.extend(_parameter_struct_lines(len(parameter_names)))
    lines.append("")
    lines.extend(_rhs_lines(model, plan, state_names, parameter_names))
    lines.extend(_output_lines(model, plan, state_names, parameter_names))
    lines.extend(_rhs_jacobian_lines(model, plan, state_names, parameter_names))
    lines.extend(
        _rhs_parameter_jacobian_lines(model, plan, state_names, parameter_names)
    )
    lines.extend(_output_jacobian_lines(model, plan, state_names, parameter_names))
    lines.extend(
        _output_parameter_jacobian_lines(model, plan, state_names, parameter_names)
    )
    lines.extend(_initial_jacobian_lines(model, plan, state_names, parameter_names))
    return "\n".join(lines)


def _compile(
    source_path: Path,
    library_path: Path,
    compiler: NativeCompilerChoice | None = None,
) -> None:
    compile_native_library(
        resolve_native_compiler(selected_native_compiler(compiler)),
        library_path,
        (source_path,),
    )


def _model_units(
    model: ModelIR,
) -> tuple[tuple[str | None, ...], tuple[str | None, ...], tuple[str | None, ...]]:
    state_units = tuple(state.unit for state in model.states)
    parameter_units = tuple(parameter.unit for parameter in model.parameters)
    output_units = tuple(output.unit for output in model.outputs)
    return state_units, parameter_units, output_units


def build_native_derivative_artifact(
    model: ModelIR,
    plan: NumericPlan,
    *,
    workdir: Path | None = None,
    compiler: NativeCompilerChoice | None = None,
) -> NativeDerivativeArtifact:
    workdir = workdir or Path(tempfile.mkdtemp(prefix="kinedym-native-derivatives-"))
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "native_derivatives.c"
    library_path = workdir / native_library_name("libnative_derivatives")
    source_path.write_text(build_native_derivative_source(model, plan))
    _compile(source_path, library_path, compiler)
    state_units, parameter_units, output_units = _model_units(model)
    return NativeDerivativeArtifact(
        source_path=source_path,
        library_path=library_path,
        state_names=plan.state_names,
        parameter_names=plan.parameter_names,
        output_names=tuple(name for name, _ in _native_outputs(model)),
        state_units=state_units,
        parameter_units=parameter_units,
        output_units=output_units,
    )
