"""Entries of an estimation task's ``coordinates { }`` block."""

from kinedym.ir import HierarchyCoordinateIR
from kinedym.lexer import TokenKind
from kinedym.parser.nodes import StatementNode

HIERARCHY_COORDINATES = ("centered", "noncentered")
_FORM = (
    "coordinates entry must be `parameter.level = centered|noncentered`; "
    "use `*` for any parameter or level, or a bare parameter for all its levels"
)


def parse_coordinate_entry(statement: StatementNode) -> HierarchyCoordinateIR:
    """Parse ``selector = coordinate``; selectors are ``p.l``, ``p``, ``*.l``, ``*``."""
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    names = (TokenKind.IDENT, TokenKind.STAR)
    if (
        len(tokens) == 3
        and tokens[0].kind in names
        and tokens[1].kind is TokenKind.EQUAL
        and tokens[2].kind is TokenKind.IDENT
    ):
        parameter_token, level_token = tokens[0], None
    elif (
        len(tokens) == 5
        and tokens[0].kind in names
        and tokens[1].kind is TokenKind.DOT
        and tokens[2].kind in names
        and tokens[3].kind is TokenKind.EQUAL
        and tokens[4].kind is TokenKind.IDENT
    ):
        parameter_token, level_token = tokens[0], tokens[2]
    else:
        raise ValueError(_FORM)
    coordinate = tokens[-1].text
    if coordinate not in HIERARCHY_COORDINATES:
        raise ValueError(
            f"unknown hierarchy coordinate {coordinate!r}; "
            "expected `centered` or `noncentered`"
        )
    return HierarchyCoordinateIR(
        parameter=(
            None if parameter_token.kind is TokenKind.STAR else parameter_token.text
        ),
        # A bare `*` selects every level of every parameter, like `*.*`.
        level=(
            None
            if level_token is None or level_token.kind is TokenKind.STAR
            else level_token.text
        ),
        coordinate=coordinate,
        span=statement.span,
    )
