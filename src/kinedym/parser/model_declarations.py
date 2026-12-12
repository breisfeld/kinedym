"""Lower model-level declarations to the existing semantic block structure."""

from __future__ import annotations

from dataclasses import dataclass, replace

from kinedym.diagnostics import (
    Diagnostic,
    DiagnosticSeverity,
    FixApplicability,
    SuggestedFix,
)
from kinedym.dsl_syntax import MODEL_SECTION_REPLACEMENTS
from kinedym.lexer import Token, TokenKind
from kinedym.parser.nodes import BlockNode, DocumentNode, StatementNode
from kinedym.parser.statement_patterns import (
    LEADING_ARITHMETIC_OPERATORS,
    assigned_names,
    is_qualified_name,
    parse_derivative_statement,
    parse_init_statement,
    qualified_name,
    split_commas,
)
from kinedym.parser.typed_events import lower_typed_events
from kinedym.source import SourceSpan

_DECLARATION_BLOCKS = {
    "param": "parameters",
    "let": "derived",
    "output": "outputs",
}
_LOCAL_BLOCKS = frozenset((*_DECLARATION_BLOCKS.values(), "dynamics", "compartments"))


@dataclass(frozen=True, slots=True)
class _LoweredModelSection(BlockNode):
    """A semantic section synthesized from flat declarations."""


def lower_model_declarations(
    document: DocumentNode,
    diagnostics: list[Diagnostic],
    invalid_names: set[str] | None = None,
) -> DocumentNode:
    """Lower flat declarations; record names whose declarations failed."""
    failed = set() if invalid_names is None else invalid_names
    return replace(
        document,
        body=tuple(
            _lower_model(item, diagnostics, failed)
            if isinstance(item, BlockNode) and item.kind == "model"
            else item
            for item in document.body
        ),
    )


def _lower_model(
    model: BlockNode, diagnostics: list[Diagnostic], invalid_names: set[str]
) -> BlockNode:
    model = lower_typed_events(model, diagnostics)
    items: list[BlockNode | StatementNode] = []
    blocks: dict[str, int] = {}
    declarations: dict[str, list[BlockNode | StatementNode]] = {}
    for position, item in enumerate(model.body):
        if isinstance(item, BlockNode):
            replacement = MODEL_SECTION_REPLACEMENTS.get(item.kind)
            if replacement is not None and not isinstance(item, _LoweredModelSection):
                invalid_names.update(assigned_names(item))
                guidance = (
                    " Declare sampling with `times` and `report` in a named `scenario`."
                    if item.kind == "outputs"
                    else ""
                )
                diagnostics.append(
                    Diagnostic(
                        "CHECK114",
                        DiagnosticSeverity.ERROR,
                        f"model `{item.kind}` sections have been removed. "
                        f"Use {replacement} directly in the model body.{guidance}",
                        item.header[0].span,
                    )
                )
                continue
            if item.header_text.startswith("replace generated "):
                declarations.setdefault("dynamics", []).append(item)
                continue
            if item.kind == "compartment":
                compartment = _lower_compartment(item, diagnostics)
                if compartment is not None:
                    declarations.setdefault("compartments", []).append(compartment)
                continue
            if item.kind in _LOCAL_BLOCKS:
                blocks.setdefault(item.kind, len(items))
            items.append(item)
            continue
        if not item.tokens:
            items.append(item)
            continue
        lead, *rest = item.tokens
        block = _DECLARATION_BLOCKS.get(lead.text)
        if lead.text == "output":
            outputs = _output_references(tuple(rest))
            if outputs:
                declarations.setdefault("outputs", []).extend(outputs)
                continue
        if block is not None:
            if not _valid_assignment(tuple(rest), allow_unit=lead.text != "output"):
                diagnostics.append(_invalid_declaration(item, lead.text))
                invalid_names.update(_declared_name(rest))
                continue
            statement = replace(item, tokens=tuple(rest))
        elif lead.text == "state":
            statement = replace(item, tokens=(replace(lead, text="init"), *rest))
            if parse_init_statement(statement, require_declared_unit=True) is None:
                diagnostics.append(_invalid_declaration(item, lead.text))
                invalid_names.update(_declared_name(rest))
                continue
            block = "dynamics"
        elif (lead.text == "d" and rest and rest[0].kind is TokenKind.LPAREN) or (
            lead.text == "replace" and parse_derivative_statement(item) is not None
        ):
            statement = item
            block = "dynamics"
        elif (
            lead.kind in LEADING_ARITHMETIC_OPERATORS
            and position > 0
            and isinstance(previous := model.body[position - 1], StatementNode)
            and parse_derivative_statement(previous) is not None
        ):
            # Keep a misplaced continuation with the balance diagnostics.
            statement = item
            block = "dynamics"
        elif (prime := _prime_derivative(item)) is not None:
            # Keep the balance for the completeness check to avoid a second
            # diagnostic about the same equation.
            diagnostics.append(prime)
            statement = item
            block = "dynamics"
        else:
            items.append(item)
            continue
        declarations.setdefault(block, []).append(statement)
    for kind, statements in declarations.items():
        index = blocks.get(kind)
        if index is None:
            span = statements[0].span
            items.append(
                _LoweredModelSection(
                    (Token(TokenKind.IDENT, kind, span),), tuple(statements), span
                )
            )
            continue
        explicit = items[index]
        assert isinstance(explicit, BlockNode)
        body = sorted(
            (*explicit.body, *statements), key=lambda item: item.span.start.offset
        )
        items[index] = replace(explicit, body=tuple(body))
    return replace(model, body=tuple(items))


def _output_references(tokens: tuple[Token, ...]) -> tuple[StatementNode, ...]:
    groups = split_commas(tuple(token for token in tokens if token.text.strip()))
    if not all(is_qualified_name(group) for group in groups):
        return ()
    statements: list[StatementNode] = []
    for group in groups:
        span = SourceSpan(
            group[0].span.filename, group[0].span.start, group[-1].span.end
        )
        name = Token(TokenKind.IDENT, qualified_name(group), span)
        equals = Token(TokenKind.EQUAL, "=", span)
        statements.append(StatementNode((name, equals, *group), span))
    return tuple(statements)


def _lower_compartment(
    block: BlockNode, diagnostics: list[Diagnostic]
) -> BlockNode | None:
    if len(block.header) != 2 or block.header[1].kind is not TokenKind.IDENT:
        diagnostics.append(
            Diagnostic(
                "CHECK114",
                DiagnosticSeverity.ERROR,
                "expected a named compartment block",
                block.span,
            )
        )
        return None
    volume: StatementNode | None = None
    for item in block.body:
        if (
            isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == "volume"
            and _valid_assignment(item.tokens, allow_unit=True)
        ):
            if volume is None:
                volume = item
                continue
            message = "compartment volume is already declared"
        else:
            message = "expected `volume [unit] = expression` in the compartment"
        diagnostics.append(
            Diagnostic("CHECK114", DiagnosticSeverity.ERROR, message, item.span)
        )
    body = () if volume is None else (volume,)
    return replace(block, header=block.header[1:], body=body)


def _valid_assignment(tokens: tuple[Token, ...], *, allow_unit: bool) -> bool:
    if len(tokens) < 3 or tokens[0].kind is not TokenKind.IDENT:
        return False
    equals = 2 if allow_unit and tokens[1].kind is TokenKind.UNIT else 1
    return equals + 1 < len(tokens) and tokens[equals].kind is TokenKind.EQUAL


def _prime_derivative(statement: StatementNode) -> Diagnostic | None:
    tokens = statement.tokens
    apostrophe = next(
        (i for i, token in enumerate(tokens) if token.kind is TokenKind.APOSTROPHE),
        None,
    )
    parsed = parse_derivative_statement(statement)
    if apostrophe is None or parsed is None:
        return None
    target = parsed[0]
    span = SourceSpan(
        tokens[0].span.filename, tokens[0].span.start, tokens[apostrophe].span.end
    )
    replacement = f"d({target})/dt"
    return Diagnostic(
        "CHECK114",
        DiagnosticSeverity.ERROR,
        f"write a model balance as `{replacement} = ...`",
        span,
        suggested_fixes=(
            SuggestedFix(
                "Use the flat balance form.",
                replacement,
                span,
                FixApplicability.MACHINE_APPLICABLE,
            ),
        ),
    )


def _declared_name(tokens: list[Token] | tuple[Token, ...]) -> tuple[str, ...]:
    return (tokens[0].text,) if tokens and tokens[0].kind is TokenKind.IDENT else ()


def _invalid_declaration(statement: StatementNode, keyword: str) -> Diagnostic:
    rest = statement.tokens[1:]
    if (
        keyword == "state"
        and _declared_name(rest)
        and not any(token.kind is TokenKind.UNIT for token in rest)
    ):
        name = rest[0].text
        return Diagnostic(
            "CHECK114",
            DiagnosticSeverity.ERROR,
            f"state '{name}' needs a unit: `state {name} [unit] = initial_value`",
            statement.span,
        )
    if keyword == "output":
        expected = "`output name[, name...]` or `output name = expression`"
    elif keyword == "state":
        expected = "`state name [unit] = initial_value`"
    else:
        expected = f"`{keyword} name = expression`"
    return Diagnostic(
        "CHECK114",
        DiagnosticSeverity.ERROR,
        f"expected {expected}",
        statement.span,
    )
