"""Shared typed parsing for estimation prior declarations."""

from __future__ import annotations

from dataclasses import dataclass

from kinedym.ir import FunctionCallIR
from kinedym.lexer import TokenKind
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import StatementNode
from kinedym.source import SourceSpan


@dataclass(frozen=True, slots=True)
class PriorDeclaration:
    parameter: str
    distribution: FunctionCallIR
    span: SourceSpan | None


def parse_prior_declaration(statement: StatementNode) -> PriorDeclaration | None:
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    tilde = next(
        (index for index, token in enumerate(tokens) if token.kind is TokenKind.TILDE),
        None,
    )
    if tilde != 1:
        return None
    result = parse_expression(tokens[tilde + 1 :])
    if not isinstance(result.value, FunctionCallIR):
        return None
    return PriorDeclaration(tokens[0].text, result.value, statement.span)
