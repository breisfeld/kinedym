"""The closed set of mathematical builtin functions available in DSL
expressions, together with the dimensional-analysis rule for each.

This is the single source of truth shared by:

* :data:`kinedym.compiler.semantic._BUILTIN_FUNCTIONS` -- deciding a call
  target is a known builtin (and validating its argument count).
* :class:`kinedym.checker.units.DimensionChecker` -- inferring a call's
  result dimension and rejecting dimensionally invalid arguments.
* :mod:`kinedym.backends.scipy` -- the expression interpreter and the
  generated-module code emitter.

Keeping the names, arities, and unit rules in one table means the checker,
the backends, and the compiler cannot drift apart on what ``exp`` (etc.)
means.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from kinedym.ir import FunctionCallIR, UnitLiteralIR


def conversion_target(call: FunctionCallIR) -> UnitLiteralIR | None:
    """Return the bracketed target of a well-formed explicit conversion."""
    if len(call.arguments) != 2 or call.named_arguments:
        return None
    target = call.arguments[1]
    return target if isinstance(target, UnitLiteralIR) else None


class MathUnitRule(StrEnum):
    """How a builtin's argument dimensions map to its result dimension."""

    #: Every argument must be dimensionless (or of unknown dimension); the
    #: result is dimensionless. Covers ``exp``/``log``/trig/hyperbolic.
    DIMENSIONLESS = "dimensionless"
    #: A single argument of any dimension; the result carries that same
    #: dimension unchanged. Covers ``abs``/``floor``/``ceil``.
    PRESERVE = "preserve"
    #: A single argument of any dimension; the result dimension is the
    #: argument's dimension raised to the one-half power. Covers ``sqrt``.
    SQRT = "sqrt"
    #: Two or more arguments that must be mutually dimension-compatible
    #: (compatible scales are converted automatically); the result is
    #: dimensionless. Covers ``atan2``.
    COMPATIBLE_TO_DIMENSIONLESS = "compatible_to_dimensionless"
    #: Two or more arguments that must be mutually dimension-compatible
    #: (compatible scales are converted automatically); the result carries
    #: that shared dimension. Covers ``hypot``/``clamp``/``mod``.
    COMPATIBLE_PRESERVE = "compatible_preserve"


@dataclass(frozen=True, slots=True)
class MathBuiltin:
    name: str
    #: The accepted positional-argument counts. Math builtins never take
    #: named arguments.
    arities: tuple[int, ...]
    unit_rule: MathUnitRule
    #: True when the function has a zero or undefined derivative almost
    #: everywhere (``floor``/``ceil``). Differentiable-solver users are
    #: warned in the docs; the value is kept here so a future checker pass
    #: can surface it.
    non_smooth: bool = False


_DEFINITIONS: tuple[MathBuiltin, ...] = (
    MathBuiltin("exp", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("log", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("log10", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("log2", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("expm1", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("log1p", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("sin", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("cos", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("tan", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("asin", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("acos", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("atan", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("sinh", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("cosh", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("tanh", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin("normal_cdf", (1,), MathUnitRule.DIMENSIONLESS),
    MathBuiltin(
        "normal_random", (2,), MathUnitRule.COMPATIBLE_PRESERVE, non_smooth=True
    ),
    MathBuiltin(
        "uniform_random", (2,), MathUnitRule.COMPATIBLE_PRESERVE, non_smooth=True
    ),
    MathBuiltin("previous_output", (1,), MathUnitRule.PRESERVE, non_smooth=True),
    MathBuiltin("sqrt", (1,), MathUnitRule.SQRT),
    MathBuiltin("abs", (1,), MathUnitRule.PRESERVE),
    MathBuiltin("floor", (1,), MathUnitRule.PRESERVE, non_smooth=True),
    MathBuiltin("ceil", (1,), MathUnitRule.PRESERVE, non_smooth=True),
    MathBuiltin("atan2", (2,), MathUnitRule.COMPATIBLE_TO_DIMENSIONLESS),
    MathBuiltin("hypot", (2,), MathUnitRule.COMPATIBLE_PRESERVE),
    MathBuiltin("clamp", (3,), MathUnitRule.COMPATIBLE_PRESERVE),
    MathBuiltin("mod", (2,), MathUnitRule.COMPATIBLE_PRESERVE),
)

MATH_BUILTINS: dict[str, MathBuiltin] = {
    definition.name: definition for definition in _DEFINITIONS
}

#: Just the names, for fast membership tests.
MATH_BUILTIN_NAMES: frozenset[str] = frozenset(MATH_BUILTINS)
