"""Lower model-level event triggers and actions for semantic checking."""

from __future__ import annotations

from dataclasses import dataclass, replace
from difflib import get_close_matches

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity, SuggestedFix
from kinedym.dsl_syntax import EVENT_ACTIONS, EVENT_CONDITION_KEYWORDS
from kinedym.lexer import Token, TokenKind
from kinedym.parser.expressions import parse_expression
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.statement_patterns import parse_named_assignment
from kinedym.source import SourceSpan

_REPEAT_BOUNDS = frozenset({"for", "until"})
_EVENT_PROPERTIES = EVENT_CONDITION_KEYWORDS | {"at"}


@dataclass(frozen=True, slots=True)
class _LoweredEvents(BlockNode):
    """A section synthesized from model-level event declarations."""


def lower_typed_events(model: BlockNode, diagnostics: list[Diagnostic]) -> BlockNode:
    retained: list[BlockNode | StatementNode] = []
    containers: dict[str, int] = {}
    events: dict[str, list[BlockNode]] = {"events": [], "root_events": []}
    reserved_names = {
        name
        for item in model.body
        if isinstance(item, BlockNode)
        for event in (item.body if isinstance(item, _LoweredEvents) else (item,))
        if isinstance(event, BlockNode)
        and event.kind == "event"
        and (name := event.name) is not None
    }
    for item in model.body:
        if isinstance(item, BlockNode):
            if item.kind == "event":
                kind, lowered = _lower_event(item, reserved_names, diagnostics)
                events[kind].extend(lowered)
                continue
            if item.kind in events:
                if not isinstance(item, _LoweredEvents):
                    message = (
                        "Use `event name` with an `at` trigger and `add`, `set`, "
                        "or `multiply` actions. For continuous inputs, add "
                        "a named `pulse` or `piecewise` rate to the balance."
                        if item.kind == "events"
                        else "Use `event name` with a `condition` and `add`, `set`, or "
                        "`multiply` actions in place of the `root_events` block."
                    )
                    _error(diagnostics, message, item.header[0].span)
                    continue
                containers.setdefault(item.kind, len(retained))
        retained.append(item)
    for kind, items in events.items():
        if not items:
            continue
        index = containers.get(kind)
        if index is None:
            span = items[0].span
            retained.append(
                _LoweredEvents(
                    (Token(TokenKind.IDENT, kind, span),), tuple(items), span
                )
            )
        else:
            container = retained[index]
            assert isinstance(container, BlockNode)
            body = sorted(
                (*container.body, *items), key=lambda item: item.span.start.offset
            )
            retained[index] = replace(container, body=tuple(body))
    return replace(model, body=tuple(retained))


def _lower_event(
    event: BlockNode, reserved_names: set[str], diagnostics: list[Diagnostic]
) -> tuple[str, tuple[BlockNode, ...]]:
    if len(event.header) != 2 or event.header[1].kind is not TokenKind.IDENT:
        _error(diagnostics, "expected event name { ... }", event.span)
        return "events", ()
    properties: dict[str, StatementNode] = {}
    trigger: BlockNode | StatementNode | None = None
    actions: list[tuple[str, tuple[Token, ...], tuple[Token, ...], SourceSpan]] = []
    first_diagnostic = len(diagnostics)
    for item in event.body:
        if isinstance(item, BlockNode):
            header = tuple(token.text for token in item.header if token.text.strip())
            if item.kind == "schedule":
                _error(
                    diagnostics,
                    "Use `at = import(...)` and an action with `event.value` "
                    "for an imported dose schedule.",
                    item.header[0].span,
                )
            elif header[:3] != ("at", "=", "import"):
                _error(diagnostics, "expected an `at = import(...)` block", item.span)
            elif trigger is not None:
                _error(diagnostics, "duplicate event property 'at'", item.span)
            else:
                trigger = item
            continue
        if not item.tokens:
            _error(
                diagnostics,
                "expected an event trigger property or explicit action",
                item.span,
            )
            continue
        lead = item.tokens[0]
        keyword = lead.text
        if keyword in EVENT_ACTIONS:
            assignment = replace(item, tokens=item.tokens[1:])
            parsed = parse_named_assignment(assignment)
            if parsed is None:
                _error(
                    diagnostics,
                    "use add, set, or multiply followed by state = expression",
                    item.span,
                )
                continue
            target = assignment.tokens[: _equals_index(assignment)]
            actions.append((EVENT_ACTIONS[keyword], target, parsed[1], item.span))
        elif keyword in _EVENT_PROPERTIES and parse_named_assignment(item) is None:
            _error(diagnostics, f"expected `{keyword} = expression`", item.span)
        elif keyword == "at":
            if trigger is not None:
                _error(diagnostics, "duplicate event property 'at'", item.span)
            else:
                trigger = item
        elif keyword == "absorption":
            _error(
                diagnostics,
                "Declare an explicit depot state for absorption. Deliver "
                "the dose with a model-level event or a forcing rate and "
                "include the release in both balances.",
                item.tokens[0].span,
            )
        elif keyword not in _EVENT_PROPERTIES:
            matches = get_close_matches(
                keyword, sorted(_EVENT_PROPERTIES), n=1, cutoff=0.8
            )
            diagnostics.append(
                Diagnostic(
                    "CHECK114",
                    DiagnosticSeverity.ERROR,
                    f"unknown event property {keyword!r}; use `at` or `condition` "
                    "to trigger the event and `add`, `set`, or `multiply` "
                    "followed by `state = expression` to change a state",
                    lead.span,
                    suggested_fixes=tuple(
                        SuggestedFix(f"Did you mean '{match}'?", match, lead.span)
                        for match in matches
                    ),
                )
            )
        elif keyword in properties:
            _error(diagnostics, f"duplicate event property {keyword!r}", item.span)
        else:
            properties[keyword] = item
    if len(diagnostics) > first_diagnostic:
        return "events", ()
    if (trigger is not None) == ("condition" in properties):
        _error(
            diagnostics,
            "an event requires exactly one trigger, at or condition",
            event.span,
        )
        return "events", ()
    if trigger is None:
        resets = tuple(
            BlockNode(
                (Token(TokenKind.IDENT, "reset", span), *target),
                (
                    _named(
                        "operation", (Token(TokenKind.IDENT, operation, span),), span
                    ),
                    _named("value", value, span),
                ),
                span,
            )
            for operation, target, value, span in actions
        )
        return "root_events", (
            replace(
                event,
                header=(replace(event.header[0], text="root"), event.header[1]),
                body=(*properties.values(), *resets),
            ),
        )
    for key, statement in properties.items():
        _error(
            diagnostics,
            f"{key} belongs to a condition-triggered event",
            statement.span,
        )
    if not actions:
        _error(
            diagnostics,
            "a scheduled event requires an explicit state action",
            event.span,
        )
        return "events", ()
    return "events", _scheduled_actions(
        event, trigger, actions, reserved_names, diagnostics
    )


def _scheduled_actions(
    event: BlockNode,
    trigger: BlockNode | StatementNode,
    actions: list[tuple[str, tuple[Token, ...], tuple[Token, ...], SourceSpan]],
    reserved_names: set[str],
    diagnostics: list[Diagnostic],
) -> tuple[BlockNode, ...]:
    schedule: tuple[StatementNode | BlockNode, ...]
    if isinstance(trigger, BlockNode):
        schedule = (trigger,)
        has_rows = True
    else:
        time = tuple(
            token
            for token in trigger.tokens[_equals_index(trigger) + 1 :]
            if token.text.strip()
        )
        has_rows = _has_schedule_rows(time)
        if time[0].text == "import":
            _error(
                diagnostics,
                "`at = import(...)` requires a `col_mapping` block "
                "with an individual column",
                trigger.span,
            )
            return ()
        if time[0].text == "every":
            repeated = _repeated_schedule(time, trigger.span, diagnostics)
            if repeated is None:
                return ()
            schedule = repeated
        elif has_rows:
            schedule = (
                _named(
                    "input",
                    (Token(TokenKind.IDENT, "spikes", trigger.span), *time),
                    trigger.span,
                ),
            )
        else:
            schedule = (_named("time", time, trigger.span),)
    events: list[BlockNode] = []
    for index, (operation, target, value, span) in enumerate(actions, 1):
        local_value = tuple(token.text for token in value) == ("event", ".", "value")
        if has_rows and not local_value:
            _error(
                diagnostics,
                "use `event.value` as the action value for a schedule with value rows",
                span,
            )
            continue
        if local_value and not has_rows:
            _error(
                diagnostics, "event.value requires scheduled time-to-value rows", span
            )
            continue
        name = event.header[1]
        if index > 1:
            suffix = index
            while f"{name.text}_action_{suffix}" in reserved_names:
                suffix += 1
            generated = f"{name.text}_action_{suffix}"
            reserved_names.add(generated)
            name = replace(name, text=generated)
        body: tuple[StatementNode | BlockNode, ...] = (
            _named("target", target, span),
            _named("operation", (Token(TokenKind.IDENT, operation, span),), span),
            *schedule,
        )
        if not has_rows:
            body = (*body, _named("value", value, span))
        events.append(replace(event, header=(event.header[0], name), body=body))
    return tuple(events)


def _repeated_schedule(
    tokens: tuple[Token, ...], span: SourceSpan, diagnostics: list[Diagnostic]
) -> tuple[StatementNode, ...] | None:
    # Lower into the same start and repeat properties as other scheduled doses.
    start_at = _after_expression(tokens[1:], frozenset({"from"}))
    if start_at is None:
        _error(
            diagnostics, "a repeating event requires `every interval from start`", span
        )
        return None
    interval = tokens[: start_at + 1]
    start_and_bound = tokens[start_at + 2 :]
    stop_at = _after_expression(start_and_bound, _REPEAT_BOUNDS)
    if stop_at is None or stop_at == len(start_and_bound) - 1:
        _error(
            diagnostics,
            "bound the repeating event with `for count` or `until end`",
            span,
        )
        return None
    bound = start_and_bound[stop_at:]
    if bound[0].text == "for":
        if len(bound) != 2 or bound[1].kind is not TokenKind.NUMBER:
            _error(
                diagnostics, "repeating event count requires an integer literal", span
            )
            return None
        bound = (*bound, Token(TokenKind.IDENT, "occurrences", bound[1].span))
    return (
        _named("start", start_and_bound[:stop_at], span),
        _named("repeat", (*interval, *bound), span),
    )


def _after_expression(
    tokens: tuple[Token, ...], keywords: frozenset[str]
) -> int | None:
    # An identifier inside an expression can also spell a scheduling keyword.
    return next(
        (
            index
            for index, token in enumerate(tokens)
            if index
            and token.kind is TokenKind.IDENT
            and token.text in keywords
            and parse_expression(tokens[:index]).ok
        ),
        None,
    )


def _has_schedule_rows(tokens: tuple[Token, ...]) -> bool:
    if tokens[0].kind is not TokenKind.LPAREN:
        return False
    depth = 0
    for token in tokens:
        if token.kind is TokenKind.LPAREN:
            depth += 1
        elif token.kind is TokenKind.RPAREN:
            depth -= 1
        elif token.kind is TokenKind.ARROW and depth == 1:
            return True
    return False


def _equals_index(statement: StatementNode) -> int:
    return next(
        index
        for index, token in enumerate(statement.tokens)
        if token.kind is TokenKind.EQUAL
    )


def _named(name: str, values: tuple[Token, ...], span: SourceSpan) -> StatementNode:
    return StatementNode(
        (
            Token(TokenKind.IDENT, name, span),
            Token(TokenKind.EQUAL, "=", span),
            *values,
        ),
        span,
    )


def _error(diagnostics: list[Diagnostic], message: str, span: SourceSpan) -> None:
    diagnostics.append(Diagnostic("CHECK114", DiagnosticSeverity.ERROR, message, span))
