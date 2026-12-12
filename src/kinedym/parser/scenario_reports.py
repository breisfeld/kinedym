"""Parse shared and per-output report schedules in a named scenario."""

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.expression_format import expression_label
from kinedym.ir import OutputIR, OutputScheduleIR
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.output_schedule import parse_report_times, task_times_statement
from kinedym.parser.statement_patterns import split_commas
from kinedym.results import ParseResult


def _is_report(item: BlockNode | StatementNode) -> bool:
    if isinstance(item, BlockNode):
        return item.kind == "report"
    return bool(item.tokens) and item.tokens[0].text == "report"


def is_scenario_report(item: BlockNode | StatementNode) -> bool:
    return _is_report(item) or (
        isinstance(item, StatementNode)
        and bool(item.tokens)
        and item.tokens[0].text in {"times", "metric_times"}
    )


def has_scenario_reports(block: BlockNode) -> bool:
    return any(_is_report(item) for item in block.body)


def has_model_output_schedule(block: BlockNode) -> bool:
    return not has_scenario_reports(block) and task_times_statement(block) is not None


def metric_times_statement(block: BlockNode) -> StatementNode | None:
    """Select the metric bounds, separate from any explicit report grid."""
    return task_times_statement(block, "metric_times")


def parse_model_output_schedule(
    block: BlockNode, model_time_unit: str
) -> ParseResult[OutputScheduleIR]:
    statement = None if has_scenario_reports(block) else task_times_statement(block)
    if statement is None:
        return ParseResult(value=None)
    return parse_report_times(statement, model_time_unit=model_time_unit)


def parse_scenario_reports(
    block: BlockNode, model_time_unit: str
) -> ParseResult[tuple[OutputIR, ...]]:
    if not has_scenario_reports(block):
        return ParseResult(value=())
    diagnostics: list[Diagnostic] = []
    reports: list[OutputIR] = []
    seen: set[str] = set()
    used_shared = False

    def invalid(item: BlockNode | StatementNode, message: str) -> None:
        diagnostics.append(
            Diagnostic("CHECK115", DiagnosticSeverity.ERROR, message, item.span)
        )

    times = task_times_statement(block)
    shared = None
    if times is not None:
        parsed = parse_report_times(times, model_time_unit=model_time_unit)
        diagnostics.extend(parsed.diagnostics)
        shared = parsed.value

    for item in block.body:
        if isinstance(item, BlockNode):
            if item.kind != "report":
                continue
            if len(item.header) == 1:
                invalid(
                    item, "declare model-wide report times directly in the scenario"
                )
                continue
            if (
                len(item.body) != 1
                or not isinstance(setting := item.body[0], StatementNode)
                or not setting.tokens
                or setting.tokens[0].text != "times"
            ):
                invalid(item, "a report block requires one `times = ...` declaration")
                continue
            parsed = parse_report_times(setting, model_time_unit=model_time_unit)
            diagnostics.extend(parsed.diagnostics)
            plan = parsed.value
            selectors = item.header[1:]
        else:
            if not item.tokens or item.tokens[0].text != "report":
                continue
            selectors = item.tokens[1:]
            if any(token.text in {"at", "every", "until"} for token in selectors):
                invalid(
                    item,
                    "put the schedule in `times = ...` in the scenario or report block",
                )
                continue
            if times is None:
                invalid(
                    item, "report needs `times = ...` in the scenario or report block"
                )
            plan = shared
            used_shared = True
        if plan is None:
            continue
        groups = split_commas(tuple(token for token in selectors if token.text.strip()))
        if any(not group for group in groups):
            invalid(item, "report requires at least one output expression")
            continue
        for group in groups:
            expression = parse_expression(group)
            diagnostics.extend(expression.diagnostics)
            if not expression.ok or expression.value is None:
                continue
            label = expression_label(expression.value)
            if label in seen:
                invalid(item, f"duplicate scenario report {label!r}")
                continue
            seen.add(label)
            reports.append(
                OutputIR(
                    expressions=(expression.value,),
                    name=label,
                    at_times=plan.times,
                    every=plan.every,
                    until=plan.until,
                    points=plan.points,
                    schedule_unit=plan.time_unit,
                    span=item.span,
                )
            )
    if times is not None and not used_shared and not diagnostics:
        invalid(times, "scenario times need a report that uses the shared schedule")
    return ParseResult(value=tuple(reports), diagnostics=tuple(diagnostics))
