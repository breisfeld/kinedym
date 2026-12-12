"""High-level compilation pipeline.

The convenience function ``compile_source`` bundles the full chain from
raw text to a typed ``ProgramIR``, including ``use`` resolution.
"""

from __future__ import annotations

from pathlib import Path

from kinedym.checker.model import check_document
from kinedym.compiler.document_resolver import resolve_document
from kinedym.compiler.semantic import build_program_ir
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import ProgramIR
from kinedym.lexer.scanner import lex
from kinedym.parser.parser import parse_tokens
from kinedym.results import BuildResult
from kinedym.source import SourceFile


def compile_source(
    source: SourceFile,
    base_dir: Path | None = None,
    *,
    loaded_sources: dict[str, str] | None = None,
) -> BuildResult[ProgramIR]:
    """Compile *source* into a ``ProgramIR``.

    This is a convenience wrapper around the full pipeline:

    1. Lex
    2. Parse
    3. Resolve ``use`` directives (via ``resolve_document``)
    4. Semantic check
    5. Build ``ProgramIR``

    All diagnostics from every stage are accumulated and returned.

    Args:
        source: The source to compile.
        base_dir: Directory against which ``use`` paths are resolved.
            Defaults to the parent directory of ``source.filename``.
        loaded_sources: Optional collector for the exact imported source text.

    Returns:
        A ``BuildResult`` whose ``value`` is ``ProgramIR`` on success and
        ``None`` if any stage produced an error diagnostic.
    """
    if base_dir is None:
        base_dir = Path(source.filename).parent
    # 1. Lex
    lexed = lex(source)
    diagnostics: list[Diagnostic] = list(lexed.diagnostics)
    if lexed.value is None or not lexed.ok:
        return BuildResult(value=None, diagnostics=tuple(diagnostics))
    # 2. Parse
    parsed = parse_tokens(lexed.value)
    diagnostics.extend(parsed.diagnostics)
    if parsed.value is None or not parsed.ok:
        return BuildResult(value=None, diagnostics=tuple(diagnostics))
    # 3. Resolve use directives
    resolution_diagnostics: list[Diagnostic] = []
    resolved = resolve_document(
        parsed.value,
        base_dir,
        diagnostics=resolution_diagnostics,
        loaded_sources=loaded_sources,
    )
    diagnostics.extend(resolution_diagnostics)
    if not all(
        d.severity is not DiagnosticSeverity.ERROR for d in resolution_diagnostics
    ):
        return BuildResult(value=None, diagnostics=tuple(diagnostics))
    # 4. Semantic check
    checked = check_document(resolved)
    diagnostics.extend(checked.diagnostics)
    if checked.value is None or not checked.ok:
        return BuildResult(value=None, diagnostics=tuple(diagnostics))
    # 5. Build ProgramIR
    built = build_program_ir(resolved)
    diagnostics.extend(built.diagnostics)
    return BuildResult(
        value=built.value,
        diagnostics=tuple(diagnostics),
    )
