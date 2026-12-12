"""Shared typed parsing for estimation noise declarations."""

from __future__ import annotations

from dataclasses import dataclass

from kinedym.ir import ExpressionIR, FunctionCallIR
from kinedym.lexer import TokenKind
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import StatementNode
from kinedym.source import SourceSpan


@dataclass(frozen=True, slots=True)
class NoiseDeclaration:
    keyword: str
    distribution: FunctionCallIR | None = None
    value: ExpressionIR | None = None
    span: SourceSpan | None = None


def parse_noise_declaration(
    statement: StatementNode, *, keyword: str = "noise"
) -> NoiseDeclaration | None:
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if not tokens or tokens[0].text != keyword:
        return None
    tilde = next(
        (index for index, token in enumerate(tokens) if token.kind is TokenKind.TILDE),
        None,
    )
    if tilde is not None:
        value = parse_expression(tokens[tilde + 1 :]).value
        return NoiseDeclaration(
            keyword,
            distribution=value if isinstance(value, FunctionCallIR) else None,
            span=statement.span,
        )
    if len(tokens) >= 3 and tokens[1].kind is TokenKind.EQUAL:
        return NoiseDeclaration(
            keyword, value=parse_expression(tokens[2:]).value, span=statement.span
        )
    return NoiseDeclaration(keyword, span=statement.span)
