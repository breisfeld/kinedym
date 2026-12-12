from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SourcePosition:
    offset: int
    line: int
    column: int

    def to_json(self) -> dict[str, int]:
        return {
            "offset": self.offset,
            "line": self.line,
            "column": self.column,
        }


@dataclass(frozen=True, slots=True)
class SourceSpan:
    filename: str
    start: SourcePosition
    end: SourcePosition

    def to_json(self) -> dict[str, object]:
        return {
            "filename": self.filename,
            "start": self.start.to_json(),
            "end": self.end.to_json(),
        }


@dataclass(frozen=True, slots=True)
class SourceFile:
    filename: str
    text: str
    # Offset of the start of each line (line_starts[0] == 0 for line 1),
    # precomputed once here instead of re-scanning self.text[:offset] on
    # every position_at() call -- span() alone calls position_at() twice
    # per token, so that scan was effectively quadratic in source size for
    # a large file. Excluded from __init__/repr/eq: purely a derived cache.
    _line_starts: tuple[int, ...] = field(
        init=False, repr=False, compare=False, default=()
    )

    def __post_init__(self) -> None:
        starts = [0]
        starts.extend(index + 1 for index, char in enumerate(self.text) if char == "\n")
        object.__setattr__(self, "_line_starts", tuple(starts))

    @classmethod
    def from_path(cls, path: str | Path) -> SourceFile:
        source_path = Path(path)
        return cls(filename=str(source_path), text=source_path.read_text())

    def position_at(self, offset: int) -> SourcePosition:
        if offset < 0 or offset > len(self.text):
            msg = f"offset {offset} is outside source of length {len(self.text)}"
            raise ValueError(msg)

        line_index = bisect.bisect_right(self._line_starts, offset) - 1
        line = line_index + 1
        column = offset - self._line_starts[line_index] + 1
        return SourcePosition(offset=offset, line=line, column=column)

    def span(self, start: int, end: int) -> SourceSpan:
        if end < start:
            msg = f"span end {end} is before start {start}"
            raise ValueError(msg)

        return SourceSpan(
            filename=self.filename,
            start=self.position_at(start),
            end=self.position_at(end),
        )

    def line(self, line_number: int) -> str:
        """Return the text of the given line (1-indexed)."""
        if line_number < 1 or line_number > len(self._line_starts):
            msg = f"line {line_number} is out of range (1-{len(self._line_starts)})"
            raise ValueError(msg)
        start = self._line_starts[line_number - 1]
        if line_number < len(self._line_starts):
            end = self._line_starts[line_number] - 1
        else:
            end = len(self.text)
        return self.text[start:end]

    def excerpt(self, span: SourceSpan, context_lines: int = 1) -> str:
        """Return a formatted source excerpt for the given span.

        Returns lines like:
            3 |   parameters {
            4 |     k = 1 [1/h]
                  ^^^
            5 |   }
        """
        lines: list[str] = []
        start_line = max(1, span.start.line - context_lines)
        end_line = min(len(self._line_starts), span.end.line + context_lines)

        for line_num in range(start_line, end_line + 1):
            line_text = self.line(line_num)
            prefix = f"{line_num:3d} | "
            lines.append(f"{prefix}{line_text}")

            # Add caret/underline for the span on the affected line
            if span.start.line <= line_num <= span.end.line:
                col_start = span.start.column - 1 if line_num == span.start.line else 0
                col_end = (
                    span.end.column - 1 if line_num == span.end.line else len(line_text)
                )
                # Clamp to line length
                col_end = min(col_end, len(line_text))
                underline_len = max(1, col_end - col_start)
                caret_line = " " * len(prefix) + " " * col_start + "^" * underline_len
                lines.append(caret_line)

        return "\n".join(lines)
