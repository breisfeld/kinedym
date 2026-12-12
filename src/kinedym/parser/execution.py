"""Typed parsing helpers for task execution declarations."""

from __future__ import annotations

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import FunctionCallIR, NameIR
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.statement_patterns import parse_named_assignment

SCENARIO_STEP_OPTIONS = ("min_step", "max_step", "fixed_step", "first_step")
SCENARIO_INTEGRATION_OPTIONS = frozenset(
    (*SCENARIO_STEP_OPTIONS, "method", "rtol", "atol", "vectorized", "lband", "uband")
)
FORWARD_INTEGRATION_OPTIONS = {
    "lsoda": frozenset({"rtol", "atol", "max_step"}),
    "scipy": SCENARIO_INTEGRATION_OPTIONS,
}


def parse_call_statement(
    statement: StatementNode | None,
    diagnostics: list[Diagnostic] | None = None,
) -> FunctionCallIR | None:
    """Parse a named assignment whose value is a function call."""
    if statement is None or (assignment := parse_named_assignment(statement)) is None:
        return None
    result = parse_expression(assignment[1])
    if diagnostics is not None:
        diagnostics.extend(result.diagnostics)
    return result.value if isinstance(result.value, FunctionCallIR) else None


def is_integration_declaration(item: BlockNode | StatementNode) -> bool:
    if isinstance(item, BlockNode):
        return item.kind == "integration"
    return bool(item.tokens and item.tokens[0].text == "integration")


def read_setting_call(
    task: BlockNode,
    name: str,
    choices: tuple[str, ...],
    diagnostics: list[Diagnostic],
    *,
    code: str = "CHECK118",
) -> FunctionCallIR | None:
    """Read one assignment of named options to a supported setting."""
    declarations = [
        item
        for item in task.body
        if (isinstance(item, BlockNode) and item.kind == name)
        or (
            isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == name
        )
    ]
    for duplicate in declarations[1:]:
        diagnostics.append(
            Diagnostic(
                code,
                DiagnosticSeverity.ERROR,
                f"declare {name} once",
                duplicate.span,
            )
        )
    if not declarations:
        return None
    declaration = declarations[0]
    call = (
        parse_call_statement(declaration, diagnostics)
        if isinstance(declaration, StatementNode)
        else None
    )
    if call is None or call.name not in choices or call.arguments:
        diagnostics.append(
            Diagnostic(
                code,
                DiagnosticSeverity.ERROR,
                f"write {name} as a call to {' or '.join(choices)} with named options",
                declaration.span,
            )
        )
        return None
    return call


def read_scenario_integration(
    task: BlockNode, diagnostics: list[Diagnostic]
) -> FunctionCallIR | None:
    call = read_setting_call(
        task,
        "integration",
        tuple(FORWARD_INTEGRATION_OPTIONS),
        diagnostics,
        code="CHECK114",
    )
    if call is None:
        return None
    for name, expression in call.named_arguments.items():
        if name not in FORWARD_INTEGRATION_OPTIONS[call.name]:
            message = f"unknown scenario integration setting {name!r}"
        elif name == "method" and (
            not isinstance(expression, NameIR) or len(expression.parts) != 1
        ):
            message = "scenario integration method must be a SciPy method name"
        else:
            continue
        diagnostics.append(
            Diagnostic(
                "CHECK114",
                DiagnosticSeverity.ERROR,
                message,
                expression.span or call.span,
            )
        )
    return call
