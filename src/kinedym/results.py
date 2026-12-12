from __future__ import annotations

from dataclasses import dataclass

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity


@dataclass(frozen=True, slots=True)
class Result[T]:
    value: T | None
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def ok(self) -> bool:
        return not any(
            diagnostic.severity == DiagnosticSeverity.ERROR
            for diagnostic in self.diagnostics
        )


@dataclass(frozen=True, slots=True)
class ParseResult[T](Result[T]):
    pass


@dataclass(frozen=True, slots=True)
class CheckResult[T](Result[T]):
    pass


@dataclass(frozen=True, slots=True)
class BuildResult[T](Result[T]):
    pass


@dataclass(frozen=True, slots=True)
class ImportResult[T](Result[T]):
    pass


@dataclass(frozen=True, slots=True)
class GeneratedFile:
    path: str
    content: str

    def to_json(self) -> dict[str, str]:
        return {
            "path": self.path,
            "content": self.content,
        }


@dataclass(frozen=True, slots=True)
class GeneratedProject:
    files: tuple[GeneratedFile, ...]

    def to_json(self) -> dict[str, object]:
        return {"files": [file.to_json() for file in self.files]}
