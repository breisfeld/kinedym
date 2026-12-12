"""Shared typed parsing for estimation error-model declarations."""

from __future__ import annotations

from dataclasses import dataclass

from kinedym.ir import FunctionCallIR, NameIR, StringIR
from kinedym.lexer import TokenKind
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import StatementNode
from kinedym.source import SourceSpan


@dataclass(frozen=True, slots=True)
class ErrorDeclaration:
    name: str | None
    trials_column: str | None = None
    span: SourceSpan | None = None


def parse_error_declaration(statement: StatementNode) -> ErrorDeclaration | None:
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if (
        len(tokens) < 3
        or tokens[0].text != "error"
        or tokens[1].kind is not TokenKind.EQUAL
    ):
        return None
    value = parse_expression(tokens[2:]).value
    if isinstance(value, NameIR) and value.parts:
        return ErrorDeclaration(value.parts[0], span=statement.span)
    if isinstance(value, FunctionCallIR):
        trials = value.named_arguments.get("trials")
        return ErrorDeclaration(
            value.name,
            trials.value if isinstance(trials, StringIR) else None,
            statement.span,
        )
    return ErrorDeclaration(None, span=statement.span)
