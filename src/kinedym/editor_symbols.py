"""Completion scopes from imported model declarations, even during editing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from kinedym.checker.model import model_observable_names
from kinedym.compiler import compile_source
from kinedym.compiler.document_resolver import parse_use_directive, resolve_document
from kinedym.lexer import TokenKind
from kinedym.lexer.scanner import lex
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.parser.parser import parse_tokens
from kinedym.parser.statement_patterns import header_model_name
from kinedym.source import SourceFile, SourceSpan


@dataclass(frozen=True, slots=True)
class ObservationScope:
    source: str
    start_line: int
    end_line: int
    names: frozenset[str]

    def to_json(self) -> dict[str, str | int | list[str]]:
        return {
            "source": self.source,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "names": sorted(self.names),
        }


@dataclass(frozen=True, slots=True)
class ImportedModelRename:
    text: str
    locations: tuple[SourceSpan, ...]
    replacement: str


def rename_imported_model(
    source: SourceFile, offset: int, replacement: str
) -> ImportedModelRename:
    """Rename one import alias and all task headers referencing it."""
    spelling = lex(SourceFile(source.filename, replacement))
    if (
        not spelling.ok
        or spelling.value is None
        or len(spelling.value) != 2
        or spelling.value[0].kind is not TokenKind.IDENT
        or spelling.value[0].text != replacement
    ):
        raise ValueError("Enter one model identifier for the new alias.")
    scanned = lex(source)
    parsed = None if scanned.value is None else parse_tokens(scanned.value)
    if not scanned.ok or parsed is None or not parsed.ok or parsed.value is None:
        raise ValueError("Fix source syntax issues before renaming an import alias.")
    aliases: dict[str, SourceSpan] = {}
    for item in parsed.value.body:
        if isinstance(item, StatementNode):
            use = parse_use_directive(item)
            if use is not None and len(item.tokens) == 4:
                aliases[use.alias] = item.tokens[3].span
    references = {name: [span] for name, span in aliases.items()}
    for item in parsed.value.body:
        if (
            isinstance(item, BlockNode)
            and item.kind
            in {"scenario", "ensemble", "montecarlo", "sensitivity", "estimation"}
            and (model := header_model_name(item)) is not None
            and model in references
        ):
            header = tuple(token for token in item.header if token.text.strip())
            references[model].append(header[3].span)
    target = next(
        (
            name
            for name, locations in references.items()
            if any(span.start.offset <= offset <= span.end.offset for span in locations)
        ),
        None,
    )
    if target is None:
        raise ValueError(
            "Place the cursor on an import alias or a task's imported model name."
        )
    if target == replacement:
        return ImportedModelRename(source.text, (), replacement)
    imported_before: dict[str, str] = {}
    if not compile_source(source, loaded_sources=imported_before).ok:
        raise ValueError("Fix model validation issues before renaming an import alias.")
    locations = tuple(sorted(references[target], key=lambda span: span.start.offset))
    renamed = source.text
    for span in reversed(locations):
        renamed = (
            renamed[: span.start.offset] + replacement + renamed[span.end.offset :]
        )
    imported_after: dict[str, str] = {}
    checked = compile_source(
        SourceFile(source.filename, renamed), loaded_sources=imported_after
    )
    if not checked.ok:
        detail = next(
            (item.message for item in checked.diagnostics if item.severity == "error"),
            "The revised source could not be compiled.",
        )
        raise ValueError(f"Choose another alias. {detail}")
    if imported_before != imported_after:
        raise ValueError(
            "An imported file changed while checking the rename. Try again."
        )
    return ImportedModelRename(renamed, locations, replacement)


def imported_observation_scopes(source: SourceFile) -> tuple[ObservationScope, ...]:
    """Resolve imported model names for estimation tasks in a partial buffer."""
    tokens = lex(source).value
    if tokens is None:
        return ()
    primary = parse_tokens(tokens).value
    if primary is None:
        return ()
    tasks = [
        (block, target)
        for block in primary.body
        if isinstance(block, BlockNode)
        and block.kind == "estimation"
        and (target := header_model_name(block)) is not None
    ]
    uses = tuple(
        item
        for item in primary.body
        if isinstance(item, StatementNode)
        and item.tokens
        and item.tokens[0].text == "use"
    )
    if not tasks or not uses:
        return ()
    try:
        resolved = resolve_document(
            replace(primary, body=uses), Path(source.filename).absolute().parent
        )
    except (OSError, RuntimeError, ValueError):
        # Completion remains available in the local buffer if a revision's
        # captured sources cannot be opened.
        return ()
    local_models = {
        block.name
        for block in primary.body
        if isinstance(block, BlockNode) and block.kind == "model"
    }
    models: dict[str, list[BlockNode]] = {}
    targets = {target for _, target in tasks} - local_models
    for block in resolved.body:
        if (
            isinstance(block, BlockNode)
            and block.kind == "model"
            and block.name in targets
        ):
            assert block.name is not None
            models.setdefault(block.name, []).append(block)
    unique = {name: blocks[0] for name, blocks in models.items() if len(blocks) == 1}
    if not unique:
        return ()
    names = model_observable_names(replace(resolved, body=tuple(unique.values())))
    return tuple(
        ObservationScope(
            unique[target].span.filename,
            task.span.start.line,
            task.span.end.line,
            names[target],
        )
        for task, target in tasks
        if target in names
    )
