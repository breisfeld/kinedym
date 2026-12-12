"""Typed declarations for estimation-only scalar parameters."""

from kinedym.ir import LatentParameterIR
from kinedym.lexer import TokenKind
from kinedym.parser.nodes import StatementNode


def validate_latent_name(name: str) -> None:
    if not name.isidentifier() or name in {
        "time",
        "pi",
        "e",
        "true",
        "false",
        "and",
        "or",
        "not",
        "otherwise",
        "every",
        "until",
        "at",
    }:
        raise ValueError(f"invalid or reserved latent parameter name {name!r}")


def parse_latent_declaration(statement: StatementNode) -> LatentParameterIR:
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if (
        len(tokens) != 2
        or tokens[0].kind is not TokenKind.IDENT
        or tokens[1].kind is not TokenKind.UNIT
    ):
        raise ValueError(
            "latent declaration must be `name [unit]`; declare its prior in priors"
        )
    name = tokens[0].text
    validate_latent_name(name)
    return LatentParameterIR(name, tokens[1].text[1:-1].strip(), statement.span)
