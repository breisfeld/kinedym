"""Isolate optional Jacobian callback bodies before strict model lexing."""

from __future__ import annotations

from kinedym._mcsim_hierarchy import _ImportError
from kinedym.source import SourceFile, SourcePosition, SourceSpan


def _skip_noncode(text: str, position: int) -> int:
    if text[position] == "#" or text.startswith("//", position):
        end = text.find("\n", position)
        return len(text) if end < 0 else end + 1
    if text.startswith("/*", position):
        end = text.find("*/", position + 2)
        return len(text) if end < 0 else end + 2
    if text[position] in {'"', "'"}:
        quote = text[position]
        position += 1
        while position < len(text):
            if text[position] == "\\":
                position += 2
            elif text[position] == quote:
                return position + 1
            else:
                position += 1
        return len(text)
    return position


def mask_jacobian_bodies(source: SourceFile) -> str:
    """Keep callback headers, braces and source offsets; blank their C bodies.

    Only root-level Jacobian blocks qualify. Inline C elsewhere still reaches
    the normal strict importer and is rejected. Quotes and comments do not
    affect brace matching.
    """
    text = source.text
    result = list(text)
    position = 0
    depth = 0
    while position < len(text):
        following = _skip_noncode(text, position)
        if following != position:
            position = following
            continue
        char = text[position]
        if char.isalpha() or char == "_":
            start = position
            position += 1
            while position < len(text) and (
                text[position].isalnum() or text[position] == "_"
            ):
                position += 1
            if depth or text[start:position] != "Jacobian":
                continue
            opening = position
            while opening < len(text):
                if text[opening].isspace():
                    opening += 1
                    continue
                following = _skip_noncode(text, opening)
                if following != opening and text[opening] not in {'"', "'"}:
                    opening = following
                    continue
                break
            if opening >= len(text) or text[opening] != "{":
                continue
            end = opening + 1
            braces = 1
            while end < len(text) and braces:
                following = _skip_noncode(text, end)
                if following != end:
                    end = following
                    continue
                braces += text[end] == "{"
                braces -= text[end] == "}"
                end += 1
            if braces:
                line = text.count("\n", 0, start) + 1
                column = start - text.rfind("\n", 0, start)
                point = SourcePosition(start, line, column)
                raise _ImportError(
                    "MCSIM002",
                    "unclosed Jacobian block",
                    SourceSpan(source.filename, point, point),
                )
            for index in range(opening + 1, end - 1):
                if text[index] not in {"\r", "\n"}:
                    result[index] = " "
            position = end
        else:
            depth += char == "{"
            depth -= char == "}"
            position += 1
    return "".join(result)
