"""Substitute name references without changing expression evaluation order."""

from collections.abc import Collection, Mapping
from dataclasses import replace
from types import MappingProxyType

from kinedym.checker.dependencies import expression_dependencies
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import (
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    NameIR,
    UnaryOpIR,
    UnitAnnotatedIR,
)
from kinedym.stochastic_outputs import output_calls


def substitute_names(
    expression: ExpressionIR,
    mapping: Mapping[str, ExpressionIR],
    *,
    preserve_history_labels: bool = False,
) -> ExpressionIR:
    def visit(node: ExpressionIR) -> ExpressionIR:
        if isinstance(node, NameIR):
            return mapping.get(".".join(node.parts), node)
        if isinstance(node, UnitAnnotatedIR):
            return replace(node, expression=visit(node.expression))
        if isinstance(node, UnaryOpIR):
            return replace(node, operand=visit(node.operand))
        if isinstance(node, BinaryOpIR):
            return replace(node, left=visit(node.left), right=visit(node.right))
        if isinstance(node, FunctionCallIR) and not (
            preserve_history_labels and node.name == "previous_output"
        ):
            return replace(
                node,
                arguments=tuple(visit(argument) for argument in node.arguments),
                named_arguments=MappingProxyType(
                    {name: visit(value) for name, value in node.named_arguments.items()}
                ),
            )
        return node

    return visit(expression)


def resolve_readout_names(
    expression: ExpressionIR,
    aliases: Mapping[str, ExpressionIR],
    model_names: Collection[str],
    diagnostics: list[Diagnostic],
) -> ExpressionIR:
    """Resolve output aliases used as expressions inside a task readout."""
    if not aliases:
        return expression
    bindings = {}
    references = expression_dependencies(expression) - set(model_names)
    for name in sorted(references & aliases.keys()):
        definition = aliases[name]
        if next(output_calls(definition), None) is not None:
            diagnostics.append(
                Diagnostic(
                    "CHECK120",
                    DiagnosticSeverity.ERROR,
                    f"output {name!r} uses randomness or report history. "
                    "Select it by name in a report to evaluate it on report rows.",
                    expression.span,
                )
            )
        else:
            bindings[name] = definition
    if not bindings:
        return expression
    return substitute_names(expression, bindings, preserve_history_labels=True)
