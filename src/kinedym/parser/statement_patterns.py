"""Small syntactic-pattern helpers shared by the checker and the compiler.

Both packages walk the same parsed AST (BlockNode/StatementNode/Token) looking
for the same handful of statement/header shapes, including qualified names
and complete derivative assignments. Keeping exactly
one implementation of each here avoids the two packages' copies silently
drifting apart -- see the 2026-09-02 review's checker/compiler duplication
finding, which caught checker/model.py's copy of one of these using a looser,
buggier matching rule than compiler/semantic.py's.
"""

from __future__ import annotations

from dataclasses import replace

from kinedym.dsl_syntax import ANALYSIS_TARGET_KEYWORD
from kinedym.ir import ExpressionIR, NumberIR, UnitAnnotatedIR
from kinedym.lexer import Token, TokenKind
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.results import ParseResult

LEADING_ARITHMETIC_OPERATORS = frozenset(
    {TokenKind.PLUS, TokenKind.MINUS, TokenKind.STAR, TokenKind.SLASH, TokenKind.CARET}
)


def assigned_names(block: BlockNode) -> set[str]:
    """Names assigned or initialized anywhere inside a block tree."""
    names: set[str] = set()
    for item in block.body:
        if isinstance(item, BlockNode):
            names.update(assigned_names(item))
            continue
        tokens = tuple(
            token for token in item.tokens if token.kind is not TokenKind.NEWLINE
        )
        if tokens and tokens[0].text == "init":
            tokens = tokens[1:]
        if tokens and tokens[0].kind is TokenKind.IDENT:
            names.add(tokens[0].text)
    return names


def qualified_name(tokens: tuple[Token, ...]) -> str:
    return "".join(token.text for token in tokens if token.text.strip())


def is_qualified_name(tokens: tuple[Token, ...]) -> bool:
    """Whether tokens spell a simple or dotted identifier."""
    return len(tokens) % 2 == 1 and all(
        token.kind is (TokenKind.IDENT if index % 2 == 0 else TokenKind.DOT)
        for index, token in enumerate(tokens)
    )


def parse_named_assignment(
    statement: StatementNode,
) -> tuple[str, tuple[Token, ...]] | None:
    """Read a simple or qualified name followed by `= <expression>`."""
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    equals = next(
        (i for i, token in enumerate(tokens) if token.kind is TokenKind.EQUAL), -1
    )
    if equals < 1 or equals == len(tokens) - 1:
        return None
    target = tokens[:equals]
    if not is_qualified_name(target):
        return None
    return qualified_name(target), tokens[equals + 1 :]


def root_reset_target(block: BlockNode) -> str | None:
    """Read `reset <state>` without truncating a dotted state name."""
    tokens = tuple(token for token in block.header if token.text.strip())
    if not tokens or tokens[0].text != "reset":
        return None
    target = tokens[1:]
    if not is_qualified_name(target):
        return None
    return qualified_name(target)


def parse_init_statement(
    statement: StatementNode,
    *,
    require_declared_unit: bool = False,
) -> tuple[str, tuple[Token, ...]] | None:
    # `init <qualified name> = <rhs...>` or a state declaration's LHS unit.
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if len(tokens) < 4 or tokens[0].text != "init":
        return None
    try:
        equals_index = next(
            index for index, token in enumerate(tokens) if token.kind is TokenKind.EQUAL
        )
    except StopIteration:
        return None
    target = tokens[1:equals_index]
    if target and target[-1].kind is TokenKind.UNIT:
        target = target[:-1]
    elif require_declared_unit:
        return None
    if equals_index == len(tokens) - 1 or not is_qualified_name(target):
        return None
    return qualified_name(target), tokens[equals_index + 1 :]


_DERIVATIVE_OPERATORS = frozenset(
    {TokenKind.EQUAL, TokenKind.PLUS_EQUAL, TokenKind.MINUS_EQUAL}
)


def parse_derivative_statement(
    statement: StatementNode,
) -> tuple[str, TokenKind, tuple[Token, ...]] | None:
    # `d(<qualified target>)/dt <op> <rhs...>` where <op> is one of `=`,
    # `+=`, `-=`. Empty-text tokens (e.g. an interior NEWLINE swallowed into
    # a multi-line statement) are filtered first so the fixed offsets to `/`,
    # `dt`, and the operator stay stable.
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    texts = [token.text for token in tokens]
    if texts and texts[0] == "replace":
        tokens = tokens[1:]
        texts = texts[1:]
    apostrophe_index = next(
        (
            index
            for index, token in enumerate(tokens)
            if token.kind is TokenKind.APOSTROPHE
        ),
        None,
    )
    if apostrophe_index is not None:
        target_tokens = tokens[:apostrophe_index]
        operator_index = apostrophe_index + 1
    else:
        if len(texts) < 7 or texts[:2] != ["d", "("]:
            return None
        try:
            close_index = texts.index(")")
        except ValueError:
            return None
        if texts[close_index + 1 : close_index + 3] != ["/", "dt"]:
            return None
        target_tokens = tokens[2:close_index]
        operator_index = close_index + 3
    if operator_index + 1 >= len(tokens) or not is_qualified_name(target_tokens):
        return None
    operator_kind = tokens[operator_index].kind
    if operator_kind not in _DERIVATIVE_OPERATORS:
        return None
    return qualified_name(target_tokens), operator_kind, tokens[operator_index + 1 :]


def is_derivative_replacement(statement: StatementNode) -> bool:
    return any(token.text.strip() == "replace" for token in statement.tokens[:1])


def first_unit_token(statement: StatementNode) -> Token | None:
    return next(
        (token for token in statement.tokens if token.kind is TokenKind.UNIT), None
    )


def first_unit_text(statement: StatementNode) -> str | None:
    token = first_unit_token(statement)
    return None if token is None else token.text[1:-1].strip()


def split_commas(tokens: tuple[Token, ...]) -> tuple[tuple[Token, ...], ...]:
    groups: list[tuple[Token, ...]] = []
    start = 0
    depth = 0
    for index, token in enumerate(tokens):
        if token.text == "(":
            depth += 1
        elif token.text == ")":
            depth -= 1
        elif token.kind is TokenKind.COMMA and depth == 0:
            groups.append(tokens[start:index])
            start = index + 1
    groups.append(tokens[start:])
    return tuple(groups)


def sensitivity_interval_tokens(
    tokens: tuple[Token, ...],
) -> tuple[tuple[Token, ...], tuple[Token, ...]] | None:
    tokens = tuple(token for token in tokens if token.kind is not TokenKind.NEWLINE)
    if (
        len(tokens) < 4
        or tokens[0].kind is not TokenKind.LBRACKET
        or tokens[-1].kind is not TokenKind.RBRACKET
    ):
        return None
    bounds = split_commas(tokens[1:-1])
    if len(bounds) != 2 or not all(bounds):
        return None
    return bounds[0], bounds[1]


def metric_expression_tokens(
    statement: StatementNode,
) -> tuple[tuple[Token, ...], tuple[Token, ...]] | None:
    # `<name> [unit] = <expr...> at <time...>` (point-evaluation metrics).
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    texts = [token.text for token in tokens]
    try:
        equals_index = texts.index("=")
        at_index = texts.index("at", equals_index + 1)
    except ValueError:
        return None
    expression_tokens = tokens[equals_index + 1 : at_index]
    time_tokens = tokens[at_index + 1 :]
    if not expression_tokens or not time_tokens:
        return None
    return expression_tokens, time_tokens


def metric_declared_unit(statement: StatementNode) -> str | None:
    """The optional `[unit]` target on a `name [unit] = <metric>` entry."""
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if len(tokens) >= 2 and tokens[1].kind is TokenKind.UNIT:
        return tokens[1].text[1:-1].strip()
    return None


def metric_function_tokens(
    statement: StatementNode,
) -> tuple[Token, ...] | None:
    """The `<function>(expr)` tokens of a `name [unit] = <function>(expr)`
    entry, past the name and any `[unit]`. `None` if there is no `=`."""
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    try:
        equals_index = [token.text for token in tokens].index("=")
    except ValueError:
        return None
    return tokens[equals_index + 1 :]


def header_model_name(block: BlockNode) -> str | None:
    # `<kind> <name> for <model> { ... }` (sensitivity/analysis task headers).
    tokens = tuple(token for token in block.header if token.text.strip())
    if (
        len(tokens) == 4
        and tokens[1].kind is TokenKind.IDENT
        and tokens[2].text == ANALYSIS_TARGET_KEYWORD
        and tokens[3].kind is TokenKind.IDENT
    ):
        return tokens[3].text
    return None


def assignment_equals_index(statement: StatementNode) -> int | None:
    if len(statement.tokens) >= 3 and statement.tokens[1].kind is TokenKind.EQUAL:
        return 1
    if (
        len(statement.tokens) >= 4
        and statement.tokens[1].kind is TokenKind.UNIT
        and statement.tokens[2].kind is TokenKind.EQUAL
    ):
        return 2
    return None


def assignment_rhs_tokens(statement: StatementNode) -> tuple[Token, ...]:
    equals = assignment_equals_index(statement)
    return statement.tokens[equals + 1 :] if equals is not None else ()


def assignment_declared_unit(statement: StatementNode) -> str | None:
    if len(statement.tokens) >= 2 and statement.tokens[1].kind is TokenKind.UNIT:
        return statement.tokens[1].text[1:-1].strip()
    return None


def compartment_volume_statement(block: BlockNode) -> StatementNode | None:
    for item in block.body:
        if (
            isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == "volume"
            and assignment_equals_index(item) is not None
        ):
            return item
    return None


def parse_compartment_volume(statement: StatementNode) -> ParseResult[ExpressionIR]:
    """Read a volume expression in the scale of its declared unit, if present."""
    parsed = parse_expression(assignment_rhs_tokens(statement))
    declared = assignment_declared_unit(statement)
    expression = parsed.value
    if declared is None or expression is None:
        return parsed
    if isinstance(expression, NumberIR) and expression.unit is None:
        resolved: ExpressionIR = replace(expression, unit=declared)
    else:
        resolved = UnitAnnotatedIR(
            expression=expression, unit=declared, span=statement.tokens[1].span
        )
    return replace(parsed, value=resolved)
