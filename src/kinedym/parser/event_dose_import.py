"""Parse ``at = import(...) { col_mapping {...} }`` inside a timed event.

The CSV supplies time and value pairs, with a variable number of dose rows
per individual. The mapping binds each dose row to its estimation group.
"""

from __future__ import annotations

from dataclasses import dataclass

from kinedym.ir import FunctionCallIR, StringIR
from kinedym.lexer import TokenKind
from kinedym.parser.data_mapping import MappingDeclaration, parse_mapping_statement
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.source import SourceSpan


@dataclass(frozen=True, slots=True)
class EventDoseImportDeclaration:
    path: str
    time_column: str
    value_column: str
    level_mappings: tuple[MappingDeclaration, ...]
    span: SourceSpan | None = None


def parse_event_dose_import(block: BlockNode) -> EventDoseImportDeclaration | None:
    """Parse one ``at = import(...) { col_mapping {...} }`` block."""
    if block.kind != "at":
        return None
    tokens = tuple(token for token in block.header if token.text.strip())
    equals = next(
        (index for index, token in enumerate(tokens) if token.kind is TokenKind.EQUAL),
        None,
    )
    if equals is None:
        return None
    call = parse_expression(tokens[equals + 1 :]).value
    if not isinstance(call, FunctionCallIR) or call.name != "import":
        return None
    if not call.arguments or not isinstance(call.arguments[0], StringIR):
        return None
    path = call.arguments[0].value
    time_argument = call.named_arguments.get("time")
    value_argument = call.named_arguments.get("value")
    if not isinstance(time_argument, StringIR) or not isinstance(
        value_argument, StringIR
    ):
        return None
    mapping_block = next(
        (
            item
            for item in block.body
            if isinstance(item, BlockNode) and item.kind == "col_mapping"
        ),
        None,
    )
    level_mappings: list[MappingDeclaration] = []
    if mapping_block is not None:
        for statement in mapping_block.body:
            if not isinstance(statement, StatementNode):
                continue
            declaration = parse_mapping_statement(statement, include_unit=False)
            if declaration is not None:
                level_mappings.append(declaration)
    return EventDoseImportDeclaration(
        path,
        time_argument.value,
        value_argument.value,
        tuple(level_mappings),
        block.span,
    )
