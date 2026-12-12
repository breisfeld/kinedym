"""Resolve ``use`` directives in parsed documents by loading and merging
referenced model files.

A ``use`` statement imports a bare model definition from another ``.kdym``
file and renames it so that task blocks in the primary file can reference it.

    use "library/decay.kdym" as Decay
    scenario Default for Decay { ... }

After resolution the imported model block is inserted in place of the ``use``
statement with its name rewritten to the alias.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePath

from kinedym.compiler.source_context import (
    read_model_source,
    resolve_import_path,
    revision_source_context,
    source_base_directory,
)
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.lexer import Token, TokenKind
from kinedym.lexer.scanner import lex
from kinedym.parser.nodes import BlockNode, DocumentNode, StatementNode
from kinedym.parser.parser import parse_tokens
from kinedym.source import SourceFile, SourceSpan


@dataclass(frozen=True, slots=True)
class UseDirective:
    """One ``use "path" as Alias`` statement."""

    path: str
    alias: str
    span: SourceSpan


_TASK_BLOCK_KINDS = frozenset(
    {"scenario", "montecarlo", "ensemble", "sensitivity", "estimation"}
)


def parse_use_directive(statement: StatementNode) -> UseDirective | None:
    tokens = tuple(token for token in statement.tokens if token.text.strip())
    if len(tokens) < 4:
        return None
    if tokens[0].kind is not TokenKind.IDENT or tokens[0].text != "use":
        return None
    if tokens[1].kind is not TokenKind.STRING:
        return None
    if tokens[2].kind is not TokenKind.IDENT or tokens[2].text != "as":
        return None
    # Collect alias tokens: consecutive IDENTs after "as", ignoring trailing noise.
    alias_tokens: list[Token] = []
    for token in tokens[3:]:
        if token.kind is TokenKind.IDENT:
            alias_tokens.append(token)
        else:
            break
    if not alias_tokens:
        return None
    path_text = tokens[1].text
    if len(path_text) >= 2 and path_text[0] == path_text[-1] == '"':
        path = path_text[1:-1]
    else:
        path = path_text
    alias = "".join(token.text for token in alias_tokens)
    return UseDirective(path=path, alias=alias, span=statement.span)


def _find_use_statements(document: DocumentNode) -> tuple[UseDirective, ...]:
    uses: list[UseDirective] = []
    for item in document.body:
        if isinstance(item, StatementNode):
            use = parse_use_directive(item)
            if use is not None:
                uses.append(use)
    return tuple(uses)


def _load_document(
    path: PurePath,
    use_span: SourceSpan,
    diagnostics: list[Diagnostic],
    loaded_sources: dict[str, str] | None,
) -> DocumentNode | None:
    try:
        text = read_model_source(path)
    except (OSError, UnicodeError) as exc:
        diagnostics.append(
            Diagnostic(
                code="RES001",
                severity=DiagnosticSeverity.ERROR,
                message=f"could not read {str(path)!r}: {exc}",
                span=use_span,
            )
        )
        return None
    if loaded_sources is not None:
        previous = loaded_sources.setdefault(str(path), text)
        if previous != text:
            diagnostics.append(
                Diagnostic(
                    code="RES006",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"model source changed during resolution: {path}",
                    span=use_span,
                )
            )
            return None
    source = SourceFile(str(path), text)
    lexed = lex(source)
    diagnostics.extend(lexed.diagnostics)
    if lexed.value is None or not lexed.ok:
        return None
    parsed = parse_tokens(lexed.value)
    diagnostics.extend(parsed.diagnostics)
    return parsed.value if parsed.ok else None


def _rename_model(block: BlockNode, alias: str) -> BlockNode:
    """Rewrite ``model <OldName> { ... }`` to ``model <Alias> { ... }``."""
    if not block.header:
        return block
    header_tokens = list(block.header)
    if len(header_tokens) >= 2 and header_tokens[0].text == "model":
        old_name_token = header_tokens[1]
        new_token = Token(TokenKind.IDENT, alias, old_name_token.span)
        header_tokens[1] = new_token
    return BlockNode(
        header=tuple(header_tokens),
        body=block.body,
        span=block.span,
    )


def resolve_document(
    primary: DocumentNode,
    base_dir: Path,
    *,
    diagnostics: list[Diagnostic] | None = None,
    loaded_sources: dict[str, str] | None = None,
    source_aliases: dict[str, str] | None = None,
) -> DocumentNode:
    """Resolve all ``use`` directives in *primary* and return a merged document.

    Imported model blocks are inserted at the position of their ``use``
    statements, with the model name rewritten to the alias.  If resolution
    fails for a particular ``use`` statement (missing file, invalid contents,
    circular import, …) the statement is omitted and an error diagnostic is
    emitted, but resolution continues for the remaining statements.

    Args:
        primary: The parsed primary document.
        base_dir: Directory against which ``use`` paths are resolved.
        diagnostics: Optional list to append resolution diagnostics into.
            If ``None`` a fresh list is created internally.

    Returns:
        A new ``DocumentNode`` with ``use`` statements replaced by imported
        model blocks.  The original *primary* is not modified.
    """
    if diagnostics is None:
        diagnostics = []
    with revision_source_context(base_dir):
        return _resolve_document_recursive(
            primary,
            source_base_directory(base_dir),
            diagnostics,
            visited=set(),
            loaded_sources=loaded_sources,
            source_aliases=source_aliases,
        )


def _resolve_document_recursive(
    document: DocumentNode,
    base_dir: PurePath,
    diagnostics: list[Diagnostic],
    *,
    visited: set[str],
    loaded_sources: dict[str, str] | None,
    source_aliases: dict[str, str] | None,
) -> DocumentNode:
    """Recursively resolve ``use`` directives in *document*."""
    uses = _find_use_statements(document)
    if not uses:
        return document

    imports_by_index: dict[int, tuple[BlockNode | StatementNode, ...]] = {}
    use_indices: set[int] = set()

    for index, item in enumerate(document.body):
        if not isinstance(item, StatementNode):
            continue
        use = parse_use_directive(item)
        if use is None:
            continue
        use_indices.add(index)
        resolved_path = resolve_import_path(base_dir / use.path, source_aliases)
        path_str = str(resolved_path)
        if path_str in visited:
            diagnostics.append(
                Diagnostic(
                    code="RES005",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"circular use detected: {use.path!r} "
                        f"(resolved to {path_str!r})"
                    ),
                    span=item.span,
                )
            )
            continue
        used_doc = _load_document(resolved_path, item.span, diagnostics, loaded_sources)
        if used_doc is None:
            continue
        # Validate the raw used document: exactly one model and zero tasks.
        raw_models = [
            block
            for block in used_doc.body
            if isinstance(block, BlockNode) and block.kind == "model"
        ]
        raw_tasks = [
            block
            for block in used_doc.body
            if isinstance(block, BlockNode) and block.kind in _TASK_BLOCK_KINDS
        ]
        if len(raw_models) != 1:
            diagnostics.append(
                Diagnostic(
                    code="RES003",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"use {use.path!r} must contain exactly one model block, "
                        f"found {len(raw_models)}"
                    ),
                    span=item.span,
                )
            )
            continue
        if raw_tasks:
            task_kinds = ", ".join(sorted({task.kind for task in raw_tasks}))
            diagnostics.append(
                Diagnostic(
                    code="RES004",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"use {use.path!r} contains task blocks ({task_kinds}); "
                        f"used files must be bare model definitions"
                    ),
                    span=item.span,
                )
            )
            continue
        original_name = raw_models[0].name
        # Recursively resolve imports in the used document first.
        resolved_used = _resolve_document_recursive(
            used_doc,
            resolved_path.parent,
            diagnostics,
            visited=visited | {path_str},
            loaded_sources=loaded_sources,
            source_aliases=source_aliases,
        )
        # Build the imported blocks: rename the primary model, keep the rest.
        imported_blocks: list[BlockNode | StatementNode] = []
        for block in resolved_used.body:
            if (
                isinstance(block, BlockNode)
                and block.kind == "model"
                and block.name == original_name
            ):
                imported_blocks.append(_rename_model(block, use.alias))
            else:
                imported_blocks.append(block)
        imports_by_index[index] = tuple(imported_blocks)

    new_body: list[BlockNode | StatementNode] = []
    for index, item in enumerate(document.body):
        if index in use_indices:
            if index in imports_by_index:
                new_body.extend(imports_by_index[index])
            # If import failed, omit the use statement.
        else:
            new_body.append(item)

    return DocumentNode(body=tuple(new_body), span=document.span)
