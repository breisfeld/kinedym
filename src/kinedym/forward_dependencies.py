"""Parameter dependencies of lowered forward sampling expressions."""

from collections.abc import Mapping

from kinedym.checker.dependencies import (
    DependencyCycle,
    expression_dependencies,
    topological_sort,
)
from kinedym.ir import ModelIR, MonteCarloVariableIR


def distribution_dependencies(variable: MonteCarloVariableIR) -> set[str]:
    return {
        name
        for argument in (*variable.arguments, *variable.named_arguments.values())
        for name in expression_dependencies(argument)
    }


def parameter_formula_dependencies(model: ModelIR) -> dict[str, frozenset[str]]:
    return {
        parameter.name: expression_dependencies(parameter.expression)
        for parameter in model.parameters
    }


def monte_carlo_cycles(
    formulas: Mapping[str, frozenset[str]], distributions: Mapping[str, set[str]]
) -> tuple[DependencyCycle, ...]:
    # A sampled parameter uses its distribution in place of its formula.
    _, cycles = topological_sort({**formulas, **distributions})
    return cycles
