"""Derive a Study's fixed analysis kind from model source text.

A Study has exactly one immutable ``AnalysisKind``.  When a Study is created
from a model source file (for example, a published library version), the
mode should be inferred from the analysis tasks the source declares rather
than asking the user to pick one.
"""

from __future__ import annotations

from pathlib import Path

from kinedym.checker import check_document
from kinedym.compiler import build_program_ir, resolve_document
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import ProgramIR
from kinedym.lexer.scanner import lex
from kinedym.parser.parser import parse_tokens
from kinedym.source import SourceFile
from kinedym.study_models import AnalysisKind
from kinedym.study_repository import StudyRepositoryError


def derive_analysis_kind(
    source_text: str, *, filename: str = "<source>"
) -> AnalysisKind:
    """Return the unique ``AnalysisKind`` declared by *source_text*.

    The source is compiled through the production lexer/parser/checker/lowering
    pipeline so the result matches what the engine would actually execute.
    If the source declares no analysis tasks, the Study defaults to
    ``AnalysisKind.SCENARIO``.  If the source declares tasks of more than one
    kind, ``StudyRepositoryError`` is raised because a Study may hold only one
    mode.

    Args:
        source_text: UTF-8 model source, typically the contents of a
            ``source.kdym`` file.
        filename: Optional filename for diagnostics.

    Returns:
        The inferred analysis kind.

    Raises:
        StudyRepositoryError: If the source cannot be compiled or if it declares
            tasks of multiple analysis kinds.
    """
    program = _compile_program_text(source_text, filename=filename)
    kinds = _declared_kinds(program)
    if len(kinds) > 1:
        raise StudyRepositoryError(
            f"model source declares multiple analysis kinds: "
            f"{', '.join(sorted(kind.value for kind in kinds))}; "
            f"create one Study per kind"
        )
    if len(kinds) == 1:
        return next(iter(kinds))
    return AnalysisKind.SCENARIO


def derive_analysis_kind_from_path(path: str | Path) -> AnalysisKind:
    """Convenience wrapper that reads *path* and derives its analysis kind."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise StudyRepositoryError("model source must be UTF-8") from error
    return derive_analysis_kind(text, filename=str(source))


def _compile_program_text(text: str, *, filename: str) -> ProgramIR:
    scanned = lex(SourceFile(filename, text))
    diagnostics = list(scanned.diagnostics)
    if scanned.value is None:
        raise StudyRepositoryError("model source could not be tokenized")
    parsed = parse_tokens(scanned.value)
    diagnostics.extend(parsed.diagnostics)
    if parsed.value is None:
        raise StudyRepositoryError("model source could not be parsed")
    resolution_diagnostics: list[Diagnostic] = []
    resolved = resolve_document(
        parsed.value, Path(filename).parent, diagnostics=resolution_diagnostics
    )
    diagnostics.extend(resolution_diagnostics)
    if any(
        item.severity is DiagnosticSeverity.ERROR for item in resolution_diagnostics
    ):
        raise StudyRepositoryError("model source has resolution errors")
    checked = check_document(resolved)
    diagnostics.extend(checked.diagnostics)
    if any(item.severity is DiagnosticSeverity.ERROR for item in diagnostics):
        raise StudyRepositoryError("model source has compiler errors")
    built = build_program_ir(resolved)
    diagnostics.extend(built.diagnostics)
    if built.value is None or any(
        item.severity is DiagnosticSeverity.ERROR for item in diagnostics
    ):
        raise StudyRepositoryError("model source could not be lowered")
    return built.value


def _declared_kinds(program: ProgramIR) -> frozenset[AnalysisKind]:
    kinds: set[AnalysisKind] = set()
    if program.scenario_tasks:
        kinds.add(AnalysisKind.SCENARIO)
    if program.montecarlo_tasks:
        kinds.add(AnalysisKind.MONTE_CARLO)
    if program.ensemble_tasks:
        kinds.add(AnalysisKind.ENSEMBLE)
    if program.sensitivity_tasks:
        kinds.add(AnalysisKind.SENSITIVITY)
    if program.estimation_tasks:
        kinds.add(AnalysisKind.ESTIMATION)
    return frozenset(kinds)
