"""Located edits of named DSL task settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from kinedym.diagnostics import Diagnostic
from kinedym.lexer.scanner import lex
from kinedym.lexer.tokens import Token
from kinedym.parser.execution import parse_call_statement
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.parser import parse_tokens
from kinedym.parser.statement_patterns import parse_named_assignment, split_commas
from kinedym.source import SourceFile, SourceSpan


@dataclass(frozen=True, slots=True)
class SettingsSourceEdit:
    span: SourceSpan
    replacement: str


@dataclass(frozen=True, slots=True)
class CallSettings:
    name: str
    callee: str
    tokens: tuple[Token, ...]
    options: dict[str, str]

    @classmethod
    def read(
        cls,
        name: str,
        statements: tuple[StatementNode, ...],
        source: SourceFile,
        *,
        default: str | None = None,
    ) -> CallSettings:
        matches = [item for item in statements if item.tokens[0].text == name]
        if not matches and default is not None:
            return cls(name, default, (), {})
        if len(matches) != 1:
            raise ValueError(f"The task needs one {name} declaration.")
        assignment = parse_named_assignment(matches[0])
        diagnostics: list[Diagnostic] = []
        call = parse_call_statement(matches[0], diagnostics)
        if (
            assignment is None
            or call is None
            or call.arguments
            or call.span is None
            or diagnostics
        ):
            raise ValueError(f"The task needs a valid {name} call with named options.")
        tokens = assignment[1]
        options = {
            group[0].text: source.text[
                group[2].span.start.offset : group[-1].span.end.offset
            ]
            for group in split_commas(tokens[2:-1])
            if group
        }
        return cls(name, call.name, tokens, options)

    def edits(
        self,
        source: SourceFile,
        updates: Mapping[str, str],
        *,
        before: SourceSpan,
    ) -> tuple[SettingsSourceEdit, ...]:
        new_values = [
            f"{name} = {value}"
            for name, value in updates.items()
            if name not in self.options and value
        ]
        if not self.tokens:
            if not new_values:
                return ()
            start = before.start
            leading = source.text[start.offset - start.column + 1 : start.offset]
            indent = leading if not leading.strip() else "  "
            return (
                SettingsSourceEdit(
                    source.span(start.offset, start.offset),
                    f"{self.name} = {self.callee}({', '.join(new_values)})\n{indent}",
                ),
            )

        arguments = self.tokens[2:-1]
        edits: list[SettingsSourceEdit] = []
        kept = False
        offset = 0
        for group in split_commas(arguments):
            if not group:
                continue
            name = group[0].text
            value = updates.get(name, self.options[name])
            end = group[-1].span.end.offset
            if offset and (not value or not kept):
                edits.append(SettingsSourceEdit(arguments[offset - 1].span, ""))
            if not value:
                edits.append(
                    SettingsSourceEdit(source.span(group[0].span.start.offset, end), "")
                )
            else:
                if value != self.options[name]:
                    edits.append(
                        SettingsSourceEdit(
                            source.span(group[2].span.start.offset, end), value
                        )
                    )
                kept = True
            offset += len(group) + 1

        if offset == len(arguments) and not kept and arguments:
            edits.append(SettingsSourceEdit(arguments[-1].span, ""))
        if new_values:
            opening = self.tokens[1].span.end.offset
            suffix = ", " if kept else ""
            edits.append(
                SettingsSourceEdit(
                    source.span(opening, opening), ", ".join(new_values) + suffix
                )
            )
        return tuple(edits)


def task_block(source: SourceFile, kind: str, task_name: str) -> BlockNode:
    for task in task_blocks(source, kind):
        if task.name == task_name:
            return task
    raise ValueError(f"The open model source does not declare {task_name}.")


def task_blocks(source: SourceFile, kind: str) -> tuple[BlockNode, ...]:
    scanned = lex(source)
    parsed = (
        None if not scanned.ok or scanned.value is None else parse_tokens(scanned.value)
    )
    if parsed is None or not parsed.ok or parsed.value is None:
        raise ValueError("Correct the model's syntax before editing its settings.")
    return tuple(
        item
        for item in parsed.value.body
        if isinstance(item, BlockNode) and item.kind == kind
    )


def task_statements(task: BlockNode) -> tuple[StatementNode, ...]:
    return tuple(
        item for item in task.body if isinstance(item, StatementNode) and item.tokens
    )


def edited_text(source: SourceFile, edits: tuple[SettingsSourceEdit, ...]) -> str:
    text = source.text
    for edit in sorted(
        edits,
        key=lambda item: (item.span.start.offset, item.span.end.offset),
        reverse=True,
    ):
        span = edit.span
        text = text[: span.start.offset] + edit.replacement + text[span.end.offset :]
    return text
