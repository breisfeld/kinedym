"""Typed parsing of report grids.

Time lists are schedule declarations, not general-purpose array expressions.
Only bare (optionally signed) numeric literals inherit the collection unit.
References and compound expressions retain their own dimensions.
"""

from __future__ import annotations

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import ExpressionIR, NumberIR, OutputScheduleIR
from kinedym.lexer import Token, TokenKind
from kinedym.parser.collection_units import inherit_literal_unit
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.statement_patterns import split_commas
from kinedym.results import ParseResult
from kinedym.source import SourceSpan


def task_times_statement(block: BlockNode, name: str = "times") -> StatementNode | None:
    return next(
        (
            item
            for item in block.body
            if isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == name
        ),
        None,
    )


def parse_metric_times(
    statement: StatementNode, *, model_time_unit: str
) -> ParseResult[OutputScheduleIR]:
    """Parse a metric horizon or a sampling grid for refinement."""
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if len(tokens) >= 3 and tokens[1].kind is TokenKind.EQUAL:
        if tokens[2].text == "until" and len(tokens) > 3:
            end = parse_expression(tokens[3:])
            return ParseResult(
                value=OutputScheduleIR(until=end.value, span=statement.span)
                if end.ok and end.value is not None
                else None,
                diagnostics=end.diagnostics,
            )
        if tokens[2].text == "every" or tokens[2].kind in {
            TokenKind.UNIT,
            TokenKind.LPAREN,
        }:
            return parse_report_times(statement, model_time_unit=model_time_unit)
    return ParseResult(
        value=None,
        diagnostics=(
            Diagnostic(
                "CHECK115",
                DiagnosticSeverity.ERROR,
                "write `metric_times = until end`, "
                "`metric_times = every interval until end`, "
                "or `metric_times = [unit](...)`",
                statement.span,
            ),
        ),
    )


def parse_report_times(
    statement: StatementNode, *, model_time_unit: str
) -> ParseResult[OutputScheduleIR]:
    """Parse the `times = ...` declaration for a scenario or report."""
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if len(tokens) < 3 or tokens[1].kind is not TokenKind.EQUAL:
        return ParseResult(
            value=None,
            diagnostics=(
                Diagnostic(
                    "CHECK115",
                    DiagnosticSeverity.ERROR,
                    "write `times = every ... until ...` or `times = [unit](...)`",
                    statement.span,
                ),
            ),
        )
    rhs = tokens[2:]
    if rhs[0].text == "points":
        count = parse_expression(rhs[1:2]).value
        if (
            len(rhs) < 4
            or rhs[2].text != "until"
            or not isinstance(count, NumberIR)
            or count.unit is not None
            or not count.value.is_integer()
            or count.value < 2
        ):
            return ParseResult(
                value=None,
                diagnostics=(
                    Diagnostic(
                        "CHECK115",
                        DiagnosticSeverity.ERROR,
                        "write `times = points count until end` with an integer "
                        "count of at least two",
                        statement.span,
                    ),
                ),
            )
        end = parse_expression(rhs[3:])
        return ParseResult(
            value=OutputScheduleIR(
                until=end.value, points=int(count.value), span=statement.span
            )
            if end.ok
            else None,
            diagnostics=end.diagnostics,
        )
    if rhs[0].text == "every":
        until = next(
            (index for index, token in enumerate(rhs) if token.text == "until"), 0
        )
        if until < 2 or until == len(rhs) - 1:
            return ParseResult(
                value=None,
                diagnostics=(
                    Diagnostic(
                        "CHECK115",
                        DiagnosticSeverity.ERROR,
                        "a regular grid requires `times = every interval until end`",
                        statement.span,
                    ),
                ),
            )
        interval = parse_expression(rhs[1:until])
        end = parse_expression(rhs[until + 1 :])
        return ParseResult(
            value=OutputScheduleIR(
                every=interval.value, until=end.value, span=statement.span
            )
            if interval.ok and end.ok
            else None,
            diagnostics=(*interval.diagnostics, *end.diagnostics),
        )

    time_unit = model_time_unit
    if rhs[0].kind is TokenKind.UNIT:
        time_unit, rhs = rhs[0].text[1:-1].strip(), rhs[1:]
    points = _parse_time_list(rhs, time_unit, statement.span, code="CHECK115")
    return ParseResult(
        value=OutputScheduleIR(
            times=points.value, time_unit=time_unit, span=statement.span
        )
        if points.ok and points.value is not None
        else None,
        diagnostics=points.diagnostics,
    )


def _parse_time_list(
    tokens: tuple[Token, ...], unit: str, span: SourceSpan, *, code: str
) -> ParseResult[tuple[ExpressionIR, ...]]:
    if (
        len(tokens) < 2
        or tokens[0].kind is not TokenKind.LPAREN
        or tokens[-1].kind is not TokenKind.RPAREN
    ):
        return ParseResult(
            value=None,
            diagnostics=(
                Diagnostic(
                    code,
                    DiagnosticSeverity.ERROR,
                    "schedule times require a parenthesized list, e.g. (0, 1, 2)",
                    span,
                ),
            ),
        )
    groups = split_commas(tokens[1:-1])
    if groups and not groups[-1]:
        groups = groups[:-1]  # A trailing comma is harmless.
    if not groups or any(not group for group in groups):
        return ParseResult(
            value=None,
            diagnostics=(
                Diagnostic(
                    code,
                    DiagnosticSeverity.ERROR,
                    "schedule times require a nonempty list without missing entries",
                    span,
                ),
            ),
        )
    values = [parse_expression(group) for group in groups]
    return ParseResult(
        value=tuple(
            inherit_literal_unit(value.value, unit)
            for value in values
            if value.ok and value.value is not None
        ),
        diagnostics=tuple(
            diagnostic for value in values for diagnostic in value.diagnostics
        ),
    )
