"""Evaluate lowered scalar expressions and parameter defaults without a solver."""

from collections.abc import Callable, Mapping

import numpy as np

from kinedym.forcing import FORCING_NAMES, evaluate_forcing
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    StringIR,
    UnaryOperator,
    UnaryOpIR,
)
from kinedym.math_builtins import MATH_BUILTINS
from kinedym.parameter_binding import bind_parameter_overrides
from kinedym.stochastic_outputs import normal_random, previous_output, uniform_random


def _normal_cdf(value: float) -> float:
    from scipy.special import ndtr

    return float(ndtr(value))


_MATH_NUMPY: dict[str, Callable[..., float | np.float64]] = {
    "normal_random": normal_random,
    "uniform_random": uniform_random,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "log2": np.log2,
    "expm1": np.expm1,
    "log1p": np.log1p,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "normal_cdf": _normal_cdf,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "atan2": np.arctan2,
    "hypot": np.hypot,
    "mod": np.mod,
}


def parameter_environment(
    model: ModelIR,
    overrides: Mapping[str, float],
) -> dict[str, float]:
    checked = bind_parameter_overrides(model, overrides)
    env: dict[str, float] = {}
    for parameter in model.parameters:
        if parameter.name in checked:
            env[parameter.name] = checked[parameter.name]
        else:
            env[parameter.name] = eval_expression(parameter.expression, env)
    return env


def eval_expression(expression: ExpressionIR, env: Mapping[str, float]) -> float:
    if isinstance(expression, NumberIR):
        return expression.value
    if isinstance(expression, StringIR):
        msg = "string expressions cannot be evaluated numerically"
        raise TypeError(msg)
    if isinstance(expression, NameIR):
        name = ".".join(expression.parts)
        # `t` is the simulation-time symbol; the RHS/output environments
        # inject the current solve time under the key "time".
        if name == "t":
            return env["time"]
        return env[name]
    if isinstance(expression, UnaryOpIR):
        operand = eval_expression(expression.operand, env)
        match expression.operator:
            case UnaryOperator.PLUS:
                return operand
            case UnaryOperator.MINUS:
                return -operand
            case UnaryOperator.NOT:
                return 1.0 if operand == 0.0 else 0.0
    if isinstance(expression, BinaryOpIR):
        # `and`/`or` short-circuit: the right operand is only evaluated when
        # the left does not already decide the result.
        if expression.operator is BinaryOperator.AND:
            if eval_expression(expression.left, env) == 0.0:
                return 0.0
            return 1.0 if eval_expression(expression.right, env) != 0.0 else 0.0
        if expression.operator is BinaryOperator.OR:
            if eval_expression(expression.left, env) != 0.0:
                return 1.0
            return 1.0 if eval_expression(expression.right, env) != 0.0 else 0.0
        left = eval_expression(expression.left, env)
        right = eval_expression(expression.right, env)
        match expression.operator:
            case BinaryOperator.ADD:
                return left + right
            case BinaryOperator.SUBTRACT:
                return left - right
            case BinaryOperator.MULTIPLY:
                return left * right
            case BinaryOperator.DIVIDE:
                return left / right
            case BinaryOperator.POWER:
                return float(left**right)
            case BinaryOperator.LESS:
                return 1.0 if left < right else 0.0
            case BinaryOperator.LESS_EQUAL:
                return 1.0 if left <= right else 0.0
            case BinaryOperator.GREATER:
                return 1.0 if left > right else 0.0
            case BinaryOperator.GREATER_EQUAL:
                return 1.0 if left >= right else 0.0
            case BinaryOperator.EQUAL:
                return 1.0 if left == right else 0.0
            case BinaryOperator.NOT_EQUAL:
                return 1.0 if left != right else 0.0
    if isinstance(expression, FunctionCallIR):
        if expression.name == "previous_output":
            argument = expression.arguments[0]
            if not isinstance(argument, NameIR):
                raise ValueError("previous_output requires an output name")
            return previous_output(".".join(argument.parts))
        if expression.name in FORCING_NAMES:
            return float(evaluate_forcing(expression, env, eval_expression))
        if expression.name == "convert":
            return eval_expression(expression.arguments[0], env)
        if expression.name == "select":
            # args are [c1, v1, c2, v2, ..., default]; return the first
            # value whose condition is non-zero, else the default. Dead
            # branches are not evaluated.
            select_arguments = expression.arguments
            for index in range(0, len(select_arguments) - 1, 2):
                if eval_expression(select_arguments[index], env) != 0.0:
                    return eval_expression(select_arguments[index + 1], env)
            return eval_expression(select_arguments[-1], env)
        if expression.name == "max":
            return float(
                max(eval_expression(argument, env) for argument in expression.arguments)
            )
        if expression.name == "min":
            return float(
                min(eval_expression(argument, env) for argument in expression.arguments)
            )
        if expression.name in MATH_BUILTINS:
            arguments = [
                eval_expression(argument, env) for argument in expression.arguments
            ]
            if expression.name == "clamp":
                return float(np.clip(arguments[0], arguments[1], arguments[2]))
            return float(_MATH_NUMPY[expression.name](*arguments))
    msg = f"cannot evaluate expression of type {type(expression).__name__}"
    raise TypeError(msg)
