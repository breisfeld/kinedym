"""Shared parsing and literal-unit inheritance for scheduled input rows."""

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import FunctionCallIR, InputScheduleIR, UnitLiteralIR
from kinedym.parser.collection_units import inherit_literal_unit
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import StatementNode
from kinedym.results import ParseResult
from kinedym.source import SourceSpan


def parse_input_schedule(statement: StatementNode) -> ParseResult[InputScheduleIR]:
    result = parse_expression(statement.tokens[2:])
    call = result.value
    if not isinstance(call, FunctionCallIR) or call.name != "spikes":
        return ParseResult(value=None, diagnostics=result.diagnostics)
    schedule = input_schedule_call(call, statement.span)
    return ParseResult(
        value=schedule.value, diagnostics=(*result.diagnostics, *schedule.diagnostics)
    )


def input_schedule_call(
    call: FunctionCallIR, span: SourceSpan | None
) -> ParseResult[InputScheduleIR]:
    """Apply column units to literal entries in an already parsed row collection."""
    diagnostics: list[Diagnostic] = []
    units: dict[str, str] = {}
    for name, value in call.named_arguments.items():
        if name not in {"time_unit", "value_unit"} or not isinstance(
            value, UnitLiteralIR
        ):
            diagnostics.append(
                Diagnostic(
                    "CHECK109",
                    DiagnosticSeverity.ERROR,
                    "schedule column units must use `time_unit = [unit]` or "
                    "`value_unit = [unit]`",
                    value.span or span,
                )
            )
        else:
            units[name] = value.unit
    if len(call.arguments) < 2 or len(call.arguments) % 2:
        diagnostics.append(
            Diagnostic(
                "CHECK057",
                DiagnosticSeverity.ERROR,
                f"`{call.name}(...)` needs at least one `time -> value` row",
                span,
            )
        )
    rows = []
    for i in range(0, len(call.arguments) - 1, 2):
        time, value = call.arguments[i : i + 2]
        if "time_unit" in units:
            time = inherit_literal_unit(time, units["time_unit"])
        if "value_unit" in units:
            value = inherit_literal_unit(value, units["value_unit"])
        rows.append((time, value))
    return ParseResult(
        value=InputScheduleIR(
            rows=tuple(rows),
            time_unit=units.get("time_unit"),
            value_unit=units.get("value_unit"),
            span=span,
        ),
        diagnostics=tuple(diagnostics),
    )
