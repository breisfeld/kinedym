"""Apply the machine-applicable fixes that diagnostics suggest to source text."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from kinedym.diagnostics import Diagnostic, SuggestedFix


@dataclass(frozen=True, slots=True)
class AppliedFix:
    """A fix that was applied, located in the text it was applied to."""

    code: str
    fix: SuggestedFix

    def to_json(self) -> dict[str, object]:
        return {"code": self.code, **self.fix.to_json()}


@dataclass(frozen=True, slots=True)
class FixedSource:
    text: str
    applied: tuple[AppliedFix, ...]


def apply_machine_fixes(
    filename: str, text: str, diagnostics: Iterable[Diagnostic]
) -> FixedSource:
    """Apply every machine-applicable fix located in `filename` to `text`."""
    return apply_fixes(
        filename,
        text,
        (
            (diagnostic.code, fix)
            for diagnostic in diagnostics
            for fix in diagnostic.suggested_fixes
        ),
    )


def apply_fixes(
    filename: str, text: str, fixes: Iterable[tuple[str, SuggestedFix]]
) -> FixedSource:
    """Apply the machine-applicable ones of `fixes` (diagnostic code, fix).

    Fixes in other files (imported sources) and fixes that need a person's
    review are left alone. When two fixes overlap, the earlier one wins;
    checking the result again reports the other if it still applies.
    """
    candidates = sorted(
        (
            (fix.span.start.offset, fix.span.end.offset, code, fix)
            for code, fix in fixes
            if fix.machine_applicable
            and fix.span is not None
            and fix.span.filename == filename
        ),
        key=lambda item: (item[0], item[1]),
    )
    applied: list[AppliedFix] = []
    pieces: list[str] = []
    cursor = 0
    for start, end, code, fix in candidates:
        if start < cursor or end > len(text):
            continue
        if any(prior.fix == fix for prior in applied):
            continue
        pieces.extend((text[cursor:start], fix.replacement or ""))
        cursor = end
        applied.append(AppliedFix(code, fix))
    pieces.append(text[cursor:])
    return FixedSource("".join(pieces), tuple(applied))
