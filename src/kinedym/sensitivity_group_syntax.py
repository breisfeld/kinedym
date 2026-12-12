"""Shared checker/compiler parsing of explicit sensitivity group partitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.lexer import TokenKind
from kinedym.parser import BlockNode, StatementNode

if TYPE_CHECKING:
    from kinedym.sensitivity_groups import SensitivityGroup


def read_sensitivity_groups(
    task: BlockNode, parameters: tuple[str, ...], diagnostics: list[Diagnostic]
) -> tuple[SensitivityGroup, ...] | None:
    blocks = tuple(
        item
        for item in task.body
        if isinstance(item, BlockNode) and item.kind == "groups"
    )
    if not blocks:
        return ()

    from kinedym.sensitivity_groups import SensitivityGroup, resolve_sensitivity_groups

    try:
        if len(blocks) != 1 or not blocks[0].body:
            raise ValueError("sensitivity requires one non-empty groups block")
        groups: list[SensitivityGroup] = []
        for item in blocks[0].body:
            if not isinstance(item, StatementNode):
                raise ValueError("sensitivity groups must be named parameter lists")
            tokens = item.tokens
            # The established lexer treats a comma-free bracket as a unit.
            # Interpret that token as a singleton list only in this block,
            # validating its contents as an identifier rather than a unit.
            if (
                len(tokens) == 3
                and tokens[0].kind is TokenKind.IDENT
                and tokens[1].text == "="
                and tokens[2].kind is TokenKind.UNIT
            ):
                member = tokens[2].text[1:-1].strip()
                if not member.isidentifier():
                    raise ValueError(
                        "sensitivity group members must be parameter names"
                    )
                groups.append(SensitivityGroup(tokens[0].text, (member,)))
                continue
            if (
                len(tokens) < 5
                or tokens[0].kind is not TokenKind.IDENT
                or tokens[1].text != "="
                or tokens[2].text != "["
                or tokens[-1].text != "]"
            ):
                raise ValueError("sensitivity groups use name = [parameter, parameter]")
            members = tokens[3:-1]
            if len(members) % 2 != 1 or any(
                token.kind is not TokenKind.IDENT
                if index % 2 == 0
                else token.text != ","
                for index, token in enumerate(members)
            ):
                raise ValueError(
                    "sensitivity group members must be parameter names "
                    "separated by commas"
                )
            groups.append(
                SensitivityGroup(
                    tokens[0].text, tuple(token.text for token in members[::2])
                )
            )
        result = tuple(groups)
        resolve_sensitivity_groups(parameters, result)
        return result
    except ValueError as error:
        diagnostics.append(
            Diagnostic(
                "CHECK112", DiagnosticSeverity.ERROR, str(error), span=blocks[0].span
            )
        )
        return None
