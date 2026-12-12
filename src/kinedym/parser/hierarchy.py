"""Resolve estimation hierarchy declarations and parameter assignments."""

from dataclasses import dataclass

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.lexer import Token, TokenKind
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.source import SourceSpan


@dataclass(frozen=True)
class HierarchyParameterDeclaration:
    block: BlockNode
    levels: tuple[str, ...]
    infer_spine_from_rows: bool


@dataclass(frozen=True)
class HierarchyDeclaration:
    parameters: tuple[HierarchyParameterDeclaration, ...]
    data_levels: tuple[str, ...]


def read_hierarchy(
    block: BlockNode, diagnostics: list[Diagnostic]
) -> HierarchyDeclaration:
    """Read a shared `nested` chain and optional named chains selected with `in`."""
    shared: tuple[str, ...] = ()
    named: dict[str, tuple[str, ...]] = {}
    for item in block.body:
        if not isinstance(item, StatementNode):
            continue
        tokens = item.tokens
        if not tokens or tokens[0].text != "nested":
            _error(
                diagnostics,
                "expected a nested declaration or parameter block",
                item.span,
            )
            continue
        has_assignment = len(tokens) >= 3 and tokens[2].kind is TokenKind.EQUAL
        if has_assignment and tokens[1].kind is not TokenKind.IDENT:
            _error(diagnostics, "named nesting requires a name before '='", item.span)
            continue
        levels = _level_chain(tokens[3:] if has_assignment else tokens[1:])
        if not levels:
            _error(
                diagnostics,
                "nested requires unique levels separated by '->'",
                item.span,
            )
        elif has_assignment:
            name = tokens[1].text
            if name in named:
                _error(diagnostics, f"duplicate nested declaration {name!r}", item.span)
            else:
                named[name] = levels
        elif shared:
            _error(diagnostics, "declare one shared nested chain", item.span)
        else:
            shared = levels

    parameters: list[HierarchyParameterDeclaration] = []
    explicit_levels: list[tuple[str, ...]] = []
    for item in block.body:
        if not isinstance(item, BlockNode) or not item.header:
            continue
        header = item.header
        if len(header) == 1:
            if shared:
                parameters.append(HierarchyParameterDeclaration(item, shared, True))
            else:
                _error(
                    diagnostics,
                    f"declare a shared nested chain for {header[0].text!r} "
                    "or use 'parameter in name' to select a named chain",
                    item.span,
                )
            continue
        if (
            len(header) != 3
            or header[1].text != "in"
            or header[2].kind is not TokenKind.IDENT
        ):
            _error(
                diagnostics,
                "expected 'parameter { ... }' or 'parameter in name { ... }'",
                item.span,
            )
            continue
        name = header[2].text
        selected = named.get(name)
        if selected is None:
            _error(diagnostics, f"unknown nested declaration {name!r}", header[2].span)
            continue
        parameters.append(HierarchyParameterDeclaration(item, selected, False))
        explicit_levels.append(selected)
    return HierarchyDeclaration(
        tuple(parameters), max((*explicit_levels, shared), key=len)
    )


def _level_chain(tokens: tuple[Token, ...]) -> tuple[str, ...]:
    if len(tokens) % 2 != 1:
        return ()
    if any(token.kind is not TokenKind.IDENT for token in tokens[::2]):
        return ()
    if any(token.kind is not TokenKind.ARROW for token in tokens[1::2]):
        return ()
    levels = tuple(token.text for token in tokens[::2])
    return levels if len(set(levels)) == len(levels) else ()


def _error(diagnostics: list[Diagnostic], message: str, span: SourceSpan) -> None:
    diagnostics.append(Diagnostic("CHECK046", DiagnosticSeverity.ERROR, message, span))
