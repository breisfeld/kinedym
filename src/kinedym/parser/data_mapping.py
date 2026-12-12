"""Shared typed parsing for tabular data-source declarations."""

from __future__ import annotations

from dataclasses import dataclass, replace

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.dsl_syntax import SOURCE_BINDING_KEYWORDS
from kinedym.ir import StringIR
from kinedym.lexer import TokenKind
from kinedym.parser.execution import parse_call_statement
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.statement_patterns import first_unit_text, qualified_name
from kinedym.source import SourceSpan


@dataclass(frozen=True, slots=True)
class MappingDeclaration:
    name: str
    column: str
    unit: str | None = None
    span: SourceSpan | None = None
    likelihood: BlockNode | None = None


@dataclass(frozen=True, slots=True)
class DataSourceDeclaration:
    path: str
    time_column: str
    time_unit: str | None
    observations: tuple[MappingDeclaration, ...]
    groups: tuple[MappingDeclaration, ...]


@dataclass(frozen=True, slots=True)
class ParameterSourceDeclaration:
    path: str
    parameters: tuple[MappingDeclaration, ...]


def parse_parameter_source(
    task: BlockNode, diagnostics: list[Diagnostic]
) -> ParameterSourceDeclaration | None:
    """Read the ensemble file and any explicit parameter-column bindings."""
    sources = [
        item
        for item in task.body
        if (isinstance(item, BlockNode) and item.kind == "parameters")
        or (
            isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == "parameters"
        )
    ]
    for repeated in sources[1:]:
        diagnostics.append(
            Diagnostic(
                "CHECK069",
                DiagnosticSeverity.ERROR,
                "declare one ensemble parameter source",
                repeated.span,
            )
        )
    source = sources[0] if sources else None
    header = (
        StatementNode(source.header, source.span)
        if isinstance(source, BlockNode)
        else source
    )
    call = parse_call_statement(header)
    if (
        call is None
        or call.name != "import"
        or len(call.arguments) != 1
        or call.named_arguments
        or not isinstance(path := call.arguments[0], StringIR)
        or not path.value
    ):
        diagnostics.append(
            Diagnostic(
                "CHECK069",
                DiagnosticSeverity.ERROR,
                'ensemble task must declare `parameters = import("file.csv")` '
                "with matching CSV headers or explicit parameter column bindings",
                task.span if source is None else source.span,
            )
        )
        return None
    bindings: dict[str, MappingDeclaration] = {}
    for item in source.body if isinstance(source, BlockNode) else ():
        if (
            not isinstance(item, StatementNode)
            or not item.tokens
            or item.tokens[0].text != "param"
            or (
                binding := parse_mapping_statement(
                    replace(item, tokens=item.tokens[1:])
                )
            )
            is None
            or not binding.column
        ):
            diagnostics.append(
                Diagnostic(
                    "CHECK069",
                    DiagnosticSeverity.ERROR,
                    'expected param name = "column" with optional [unit]',
                    item.span,
                )
            )
            continue
        if binding.name in bindings:
            diagnostics.append(
                Diagnostic(
                    "CHECK069",
                    DiagnosticSeverity.ERROR,
                    f"duplicate column binding for parameter {binding.name!r}",
                    item.span,
                )
            )
            continue
        bindings[binding.name] = binding
    return ParameterSourceDeclaration(path.value, tuple(bindings.values()))


class BoundObservation(BlockNode):
    """An observation with a likelihood attached during semantic checking."""

    __slots__ = ()


def parse_data_source(
    block: BlockNode, *, diagnostics: list[Diagnostic] | None = None
) -> DataSourceDeclaration | None:
    """Read a source. When checking authored syntax, report errors at the entry."""
    path = parse_expression(block.header[1:]).value
    if (
        block.kind != "source"
        or len(block.header) != 2
        or not isinstance(path, StringIR)
        or not path.value
    ):
        _source_error(diagnostics, 'expected source "path" { ... }', block.span)
        return None
    time: MappingDeclaration | None = None
    saw_time = False
    observations: dict[str, MappingDeclaration] = {}
    groups: dict[str, MappingDeclaration] = {}
    for item in block.body:
        if isinstance(item, BlockNode):
            if (
                isinstance(item, BoundObservation)
                and (binding := _bound_observation(item)) is not None
            ):
                observations[binding.name] = binding
            else:
                _source_error(
                    diagnostics,
                    "expected time, observe, or id in a data source",
                    item.span,
                )
            continue
        if not item.tokens:
            continue
        lead = item.tokens[0].text
        if lead == "time":
            if saw_time:
                _source_error(
                    diagnostics, "data source time is already declared", item.span
                )
                continue
            saw_time = True
            time = parse_mapping_statement(item)
            if time is None or time.name != "time" or not time.column:
                _source_error(diagnostics, 'expected time = "column" [unit]', item.span)
                time = None
            continue
        if lead not in SOURCE_BINDING_KEYWORDS:
            _source_error(diagnostics, f"unknown data source entry {lead!r}", item.span)
            continue
        binding = parse_mapping_statement(
            replace(item, tokens=item.tokens[1:]), include_unit=lead == "observe"
        )
        if binding is None or (lead == "id" and "." in binding.name):
            _source_error(diagnostics, f'expected {lead} name = "column"', item.span)
            continue
        mappings = observations if lead == "observe" else groups
        if binding.name in mappings:
            _source_error(
                diagnostics, f"duplicate {lead} for {binding.name!r}", item.span
            )
            continue
        mappings[binding.name] = binding
    if time is None:
        if not saw_time:
            _source_error(
                diagnostics, 'data source requires time = "column"', block.span
            )
        return None
    return DataSourceDeclaration(
        path.value,
        time.column,
        time.unit,
        tuple(observations.values()),
        tuple(groups.values()),
    )


def parse_mapping_statement(
    statement: StatementNode, *, include_unit: bool = True
) -> MappingDeclaration | None:
    """Parse one ``output = "column"`` mapping statement."""
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    equals = next(
        (index for index, token in enumerate(tokens) if token.kind is TokenKind.EQUAL),
        None,
    )
    if equals in (None, 0):
        return None
    lhs = tokens[:equals]
    if len(lhs) % 2 != 1 or any(
        token.kind is not (TokenKind.IDENT if index % 2 == 0 else TokenKind.DOT)
        for index, token in enumerate(lhs)
    ):
        return None
    value = parse_expression(tokens[equals + 1 :]).value
    if not isinstance(value, StringIR):
        return None
    if len(tokens) not in {equals + 2, equals + 3}:
        return None
    if not include_unit and len(tokens) == equals + 3:
        return None
    if len(tokens) == equals + 3 and tokens[equals + 2].kind is not TokenKind.UNIT:
        return None
    return MappingDeclaration(
        qualified_name(lhs),
        value.value,
        first_unit_text(statement) if include_unit else None,
        statement.span,
    )


def _bound_observation(block: BoundObservation) -> MappingDeclaration | None:
    """Read an observation after the compiler attaches its task likelihood."""
    if block.kind != "observe" or len(block.body) != 1:
        return None
    likelihood = block.body[0]
    if not isinstance(likelihood, BlockNode) or likelihood.kind != "likelihood":
        return None
    binding = parse_mapping_statement(StatementNode(block.header[1:], block.span))
    return replace(binding, likelihood=likelihood) if binding is not None else None


def _source_error(
    diagnostics: list[Diagnostic] | None, message: str, span: SourceSpan
) -> None:
    if diagnostics is not None:
        diagnostics.append(
            Diagnostic("CHECK045", DiagnosticSeverity.ERROR, message, span)
        )
