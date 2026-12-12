from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, runtime_checkable

from kinedym.source import SourceFile, SourceSpan


class DiagnosticSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"
    NOTE = "note"
    CHECK = "check"


class FailureCategory(StrEnum):
    SOURCE = "source"
    INPUT_BINDING = "input_binding"
    SOLVER = "solver"
    QUALIFICATION = "qualification"

    @property
    def label(self) -> str:
        return self.value.replace("_", " ").capitalize()


class InputBindingError(ValueError):
    category = FailureCategory.INPUT_BINDING


class MissingInputError(FileNotFoundError):
    category = FailureCategory.INPUT_BINDING


class SolverConfigurationError(ValueError):
    category = FailureCategory.SOLVER


@runtime_checkable
class _CategorizedFailure(Protocol):
    @property
    def category(self) -> FailureCategory | None: ...


def failure_category(error: Exception) -> FailureCategory | None:
    if isinstance(error, _CategorizedFailure):
        category = error.category
        if isinstance(category, FailureCategory):
            return category
    return None


class FixApplicability(StrEnum):
    """Whether a suggested fix may be applied without a person reviewing it."""

    #: The edit is certainly what the source means; `kinedym check --fix`
    #: and the Workbench's Apply All Fixes apply it.
    MACHINE_APPLICABLE = "machine_applicable"
    #: A plausible edit (such as a spelling guess) that needs a person's choice.
    MAYBE_INCORRECT = "maybe_incorrect"


@dataclass(frozen=True, slots=True)
class SuggestedFix:
    message: str
    replacement: str | None = None
    span: SourceSpan | None = None
    applicability: FixApplicability = FixApplicability.MAYBE_INCORRECT

    @property
    def machine_applicable(self) -> bool:
        """True when this fix is a concrete edit that is safe to apply unreviewed."""
        return (
            self.applicability is FixApplicability.MACHINE_APPLICABLE
            and self.replacement is not None
            and self.span is not None
        )

    def to_json(self) -> dict[str, object]:
        return {
            "message": self.message,
            "replacement": self.replacement,
            "span": None if self.span is None else self.span.to_json(),
            "applicability": self.applicability.value,
        }


@dataclass(frozen=True, slots=True)
class RelatedLocation:
    message: str
    span: SourceSpan

    def to_json(self) -> dict[str, object]:
        return {
            "message": self.message,
            "span": self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    severity: DiagnosticSeverity
    message: str
    span: SourceSpan | None = None
    suggested_fixes: tuple[SuggestedFix, ...] = ()
    related_locations: tuple[RelatedLocation, ...] = ()
    category: FailureCategory | None = None

    def __post_init__(self) -> None:
        if self.category is not None or self.severity is not DiagnosticSeverity.ERROR:
            return
        if self.code.startswith(("LEX", "PARSE", "RES", "CHECK", "UNIT")):
            object.__setattr__(self, "category", FailureCategory.SOURCE)

    def located_message(self) -> str:
        """Format a single diagnostic for an exception or log."""
        text = f"{self.code} {self.message}"
        span = self.span
        if span is None:
            return text
        return f"{span.filename}:{span.start.line}:{span.start.column}: {text}"

    def to_json(self) -> dict[str, object]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "span": None if self.span is None else self.span.to_json(),
            "suggested_fixes": [fix.to_json() for fix in self.suggested_fixes],
            "related_locations": [
                location.to_json() for location in self.related_locations
            ],
        }

    def render(
        self,
        source: SourceFile | None = None,
        *,
        sources: Mapping[str, SourceFile] | None = None,
    ) -> str:
        location = ""
        if self.span is not None:
            location = (
                f" at {self.span.filename}:"
                f"{self.span.start.line}:{self.span.start.column}"
            )

        lines = [
            f"{self.severity.value.upper()} {self.code}{location}",
            f"  {self.message}",
        ]

        if self.span is not None:
            primary = (
                source if sources is None else sources.get(self.span.filename, source)
            )
            if primary is not None:
                lines.extend(("", primary.excerpt(self.span)))

        for fix in self.suggested_fixes:
            lines.append(f"  Fix: {fix.message}")
            if fix.replacement is not None and self.span is not None:
                lines.append(f"    Replace with: {fix.replacement}")
        for related in self.related_locations:
            lines.append(
                "  Related: "
                f"{related.message} at {related.span.filename}:"
                f"{related.span.start.line}:{related.span.start.column}"
            )
            related_source = (
                source if sources is None else sources.get(related.span.filename)
            )
            if (
                related_source is not None
                and related_source.filename == related.span.filename
            ):
                lines.append(related_source.excerpt(related.span, context_lines=0))
        return "\n".join(lines)


@dataclass(slots=True)
class DiagnosticBag:
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def add(self, diagnostic: Diagnostic) -> None:
        self.diagnostics.append(diagnostic)

    @property
    def has_errors(self) -> bool:
        return any(
            diagnostic.severity == DiagnosticSeverity.ERROR
            for diagnostic in self.diagnostics
        )

    def render(self, source: SourceFile | None = None) -> str:
        return "\n".join(diagnostic.render(source) for diagnostic in self.diagnostics)

    def to_json(self) -> list[dict[str, object]]:
        return [diagnostic.to_json() for diagnostic in self.diagnostics]
