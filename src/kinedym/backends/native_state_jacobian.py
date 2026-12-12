"""State-only differentiation for the value solver, independent of sensitivities.

Scheduled jumps do not require event derivatives here: the callback describes
only the smooth RHS between jumps. Nonsmooth state-dependent expressions must
select finite differences explicitly or through the preselected auto fallback.
"""

from __future__ import annotations

from kinedym.backends.native_codegen import _expression_c, _SwitchIR
from kinedym.backends.native_derivative_codegen import (
    NativeDerivativeCodegenError,
    _resolver,
    math_function_derivative,
)
from kinedym.backends.numeric_plan import NumericPlan
from kinedym.ir import (
    BinaryOperator as B,
)
from kinedym.ir import (
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    UnaryOpIR,
    UnitAnnotatedIR,
)
from kinedym.ir import (
    UnaryOperator as U,
)


def _constant(expr: ExpressionIR, value: float) -> bool:
    return isinstance(expr, NumberIR) and expr.value == value


def _binary(op: B, left: ExpressionIR, right: ExpressionIR) -> ExpressionIR:
    if op in {B.ADD, B.SUBTRACT} and _constant(right, 0):
        return left
    if op == B.ADD and _constant(left, 0):
        return right
    if op == B.SUBTRACT and _constant(left, 0):
        return UnaryOpIR(U.MINUS, right)
    if op == B.MULTIPLY:
        if _constant(left, 0) or _constant(right, 0):
            return NumberIR(0)
        if _constant(left, 1):
            return right
        if _constant(right, 1):
            return left
    if op == B.DIVIDE:
        if _constant(left, 0):
            return NumberIR(0)
        if _constant(right, 1):
            return left
    return BinaryOpIR(op, left, right)


def state_derivative(
    expression: ExpressionIR, variable: str, derived: dict[str, ExpressionIR]
) -> ExpressionIR:
    def diff(expr: ExpressionIR) -> ExpressionIR:
        return state_derivative(expr, variable, derived)

    if isinstance(expression, NumberIR | _SwitchIR):
        return NumberIR(0)
    if isinstance(expression, NameIR):
        name = ".".join(expression.parts)
        return (
            diff(derived[name])
            if name in derived
            else NumberIR(float(name == variable))
        )
    if isinstance(expression, UnitAnnotatedIR):
        return diff(expression.expression)
    if isinstance(expression, UnaryOpIR):
        derivative = diff(expression.operand)
        if _constant(derivative, 0):
            return derivative
        if expression.operator in {U.PLUS, U.MINUS}:
            return UnaryOpIR(expression.operator, derivative)
        raise NativeDerivativeCodegenError("state-dependent logical expression")
    if isinstance(expression, BinaryOpIR):
        a, b = expression.left, expression.right
        da, db = diff(a), diff(b)
        if _constant(da, 0) and _constant(db, 0):
            return NumberIR(0)
        op = expression.operator
        if op in {B.ADD, B.SUBTRACT}:
            return _binary(op, da, db)
        if op == B.MULTIPLY:
            return _binary(
                B.ADD, _binary(B.MULTIPLY, da, b), _binary(B.MULTIPLY, a, db)
            )
        if op == B.DIVIDE:
            if _constant(db, 0):
                return _binary(B.DIVIDE, da, b)
            return _binary(
                B.DIVIDE,
                _binary(
                    B.SUBTRACT, _binary(B.MULTIPLY, da, b), _binary(B.MULTIPLY, a, db)
                ),
                _binary(B.MULTIPLY, b, b),
            )
        if op == B.POWER and isinstance(b, NumberIR):
            if b.value == 0:
                return NumberIR(0)
            if b.value == 1:
                return da
            return _binary(
                B.MULTIPLY,
                b,
                _binary(B.MULTIPLY, BinaryOpIR(B.POWER, a, NumberIR(b.value - 1)), da),
            )
        if op == B.POWER:
            # Same rule as the parameter-derivative lowering: the log term is
            # emitted only for a state-dependent exponent and is zero where
            # a^b is zero.
            base_term = _binary(
                B.MULTIPLY,
                b,
                _binary(
                    B.MULTIPLY,
                    BinaryOpIR(B.POWER, a, BinaryOpIR(B.SUBTRACT, b, NumberIR(1))),
                    da,
                ),
            )
            if _constant(db, 0):
                return base_term
            power = BinaryOpIR(B.POWER, a, b)
            log_term = FunctionCallIR(
                "select",
                (
                    BinaryOpIR(B.EQUAL, power, NumberIR(0)),
                    NumberIR(0),
                    _binary(
                        B.MULTIPLY,
                        _binary(B.MULTIPLY, power, FunctionCallIR("log", (a,))),
                        db,
                    ),
                ),
            )
            return _binary(B.ADD, base_term, log_term)
        raise NativeDerivativeCodegenError(
            f"unsupported state derivative operator {op}"
        )
    if isinstance(expression, FunctionCallIR):
        if expression.name == "convert":
            return diff(expression.arguments[0])
        if expression.name == "select" and not expression.named_arguments:
            # The derivative selects among the branch derivatives. Like the
            # abs/clamp kinks, a state-dependent condition only needs the
            # derivative of the RHS between switches here.
            from kinedym.backends.numeric_plan import select_branches

            derivative_arguments: list[ExpressionIR] = []
            for condition, value in select_branches(expression):
                derivative_arguments.extend((condition, diff(value)))
            derivative_arguments.append(diff(expression.arguments[-1]))
            if all(_constant(d, 0) for d in derivative_arguments[1::2]) and (
                _constant(derivative_arguments[-1], 0)
            ):
                return NumberIR(0)
            return FunctionCallIR("select", tuple(derivative_arguments))
        derivatives = [
            diff(a)
            for a in (*expression.arguments, *expression.named_arguments.values())
        ]
        if all(_constant(d, 0) for d in derivatives):
            return NumberIR(0)
        if expression.name in {"pulse", "step"}:
            return FunctionCallIR(
                expression.name,
                (derivatives[0],),
                expression.named_arguments,
            )
        if expression.name == "sequence" and not expression.named_arguments:
            return FunctionCallIR("sequence", tuple(derivatives))
        if expression.named_arguments or expression.name in {"mod", "floor", "ceil"}:
            raise NativeDerivativeCodegenError(
                f"unsupported state-dependent function {expression.name}"
            )
        return math_function_derivative(
            expression.name,
            expression.arguments,
            tuple(derivatives),
        )
    raise NativeDerivativeCodegenError(
        f"unsupported state derivative {type(expression).__name__}"
    )


def state_jacobian_lines(
    model: ModelIR, plan: NumericPlan, repeat_names: dict[int, str] | None = None
) -> list[str]:
    states, parameters = plan.state_names, plan.parameter_names
    state_index, resolve = _resolver(states, parameters, tuple(plan.derived_names))
    derived = {d.name: d.expression for d in model.derived_values}
    lines = [
        "int kinedym_rhs_jacobian(double time, const double *y,",
        "    const KinedymNativeParameters *parameters, double *jacobian) {",
        "    (void)time;",
        "    if (!y || !parameters || !jacobian) return -1;",
    ]
    for i in range(len(parameters)):
        lines += [f"    double p_{i} = parameters->p_{i};", f"    (void)p_{i};"]
    for i in range(len(states)):
        lines += [f"    double y_{i} = y[{i}];", f"    (void)y_{i};"]
    for i, name in enumerate(plan.derived_names):
        value = _expression_c(derived[name], resolve, repeat_names)
        lines += [f"    double d_{i} = {value};", f"    (void)d_{i};"]
    for equation in model.equations:
        row = state_index[equation.target]
        for col, name in enumerate(states):
            terms = [
                _expression_c(state_derivative(t, name, derived), resolve, repeat_names)
                for t in equation.terms
            ]
            lines.append(
                f"    jacobian[{row * len(states) + col}] = {' + '.join(terms)};"
            )
    lines += [
        f"    for (int i=0; i<{len(states) ** 2}; i++)",
        "        if (!isfinite(jacobian[i])) return 1;",
        "    return 0;",
        "}",
    ]
    return lines
