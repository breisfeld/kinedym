"""Closed-world source loading for captured scientific executions."""

from __future__ import annotations

import hashlib
import json
import ntpath
import posixpath
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

from kinedym.diagnostics import Diagnostic
from kinedym.source import SourceFile

SOURCE_CLOSURE_PATH = "_kinedym/source-closure.json"
SOURCE_CLOSURE_SCHEMA = "kinedym.source-closure/v1"
REVISION_SOURCE_CLOSURE_FILENAME = "_source-closure.json"


@dataclass(frozen=True, slots=True)
class SourceClosure:
    primary_filename: str
    files: Mapping[str, str]
    aliases: Mapping[str, str]


_SOURCE_CLOSURE: ContextVar[SourceClosure | None] = ContextVar(
    "kinedym_source_closure", default=None
)


def source_base_directory(default: Path) -> PurePath:
    closure = _SOURCE_CLOSURE.get()
    return (
        _frozen_path(closure.primary_filename).parent
        if closure is not None and closure.primary_filename
        else default
    )


def _frozen_path(filename: str) -> PurePath:
    windows = PureWindowsPath(filename)
    if windows.is_absolute() and (
        windows.drive.endswith(":") or filename.startswith("\\\\")
    ):
        return windows
    return PurePosixPath(filename)


def resolve_import_path(path: PurePath, aliases: dict[str, str] | None) -> PurePath:
    closure = _SOURCE_CLOSURE.get()
    if closure is None:
        live = Path(path)
        target = live.resolve()
        if aliases is not None:
            # Store the spelling used by the import as well as its target when
            # they differ. Nested imports are relative to the target directory.
            absolute = live.absolute()
            if str(_normalize_import_path(absolute)) != str(target):
                aliases[str(absolute)] = str(target)
        return target
    target_name = closure.aliases.get(str(path))
    if target_name is None:
        return _normalize_import_path(path)
    if aliases is not None:
        aliases[str(path)] = target_name
    return _frozen_path(target_name)


def _normalize_import_path(path: PurePath) -> PurePath:
    if isinstance(path, PureWindowsPath):
        return PureWindowsPath(ntpath.normpath(path))
    return PurePosixPath(posixpath.normpath(path))


def read_model_source(path: PurePath) -> str:
    closure = _SOURCE_CLOSURE.get()
    if closure is None:
        return Path(path).read_text(encoding="utf-8")
    filename = str(path)
    if filename not in closure.files:
        raise OSError(f"model source is not declared in frozen inputs: {filename}")
    return closure.files[filename]


@contextmanager
def revision_source_context(directory: Path) -> Iterator[None]:
    capsule = directory / REVISION_SOURCE_CLOSURE_FILENAME
    if _SOURCE_CLOSURE.get() is not None or not capsule.is_file():
        yield
        return
    with frozen_source_context(
        (directory / "source.kdym").read_bytes(), capsule.read_bytes()
    ):
        yield


def capture_source_closure(source: SourceFile) -> bytes | None:
    with revision_source_context(Path(source.filename).parent):
        return _capture_source_closure(source)


def _capture_source_closure(source: SourceFile) -> bytes | None:
    """Capture the exact transitive files read by the production resolver."""
    from kinedym.compiler.document_resolver import resolve_document
    from kinedym.lexer.scanner import lex
    from kinedym.parser.parser import parse_tokens

    scanned = lex(source)
    if not scanned.ok or scanned.value is None:
        return None
    parsed = parse_tokens(scanned.value)
    if not parsed.ok or parsed.value is None:
        return None
    files: dict[str, str] = {}
    aliases: dict[str, str] = {}
    diagnostics: list[Diagnostic] = []
    source_path = Path(source.filename)
    base_dir = source_path.parent
    current = _SOURCE_CLOSURE.get()
    if current is None:
        base_dir = base_dir.resolve()
    resolve_document(
        parsed.value,
        base_dir,
        diagnostics=diagnostics,
        loaded_sources=files,
        source_aliases=aliases,
    )
    if diagnostics:
        raise ValueError("; ".join(item.message for item in diagnostics))
    if not files:
        return None
    primary_filename = (
        current.primary_filename
        if current is not None
        else str(base_dir / source_path.name)
    )
    payload: dict[str, str | dict[str, str]] = {
        "schema": SOURCE_CLOSURE_SCHEMA,
        "primary_filename": primary_filename,
        "primary_sha256": hashlib.sha256(source.text.encode("utf-8")).hexdigest(),
        "files": files,
    }
    if aliases:
        payload["aliases"] = aliases
    return json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")


def validate_source_closure(primary: bytes, captured: bytes | None) -> None:
    """Refuse a verification claim for historical Runs with unfrozen imports."""
    if captured is None and b"use" not in primary:
        return
    from kinedym.compiler.document_resolver import resolve_document
    from kinedym.lexer.scanner import lex
    from kinedym.parser.parser import parse_tokens

    with frozen_source_context(primary, captured):
        scanned = lex(SourceFile("frozen-model.kdym", primary.decode("utf-8")))
        parsed = None if scanned.value is None else parse_tokens(scanned.value)
        if parsed is None or parsed.value is None:
            return
        diagnostics: list[Diagnostic] = []
        resolve_document(parsed.value, Path("."), diagnostics=diagnostics)
        if diagnostics:
            raise ValueError(
                "source import closure is incomplete: "
                + "; ".join(item.message for item in diagnostics)
            )


@contextmanager
def frozen_source_context(primary: bytes, captured: bytes | None) -> Iterator[None]:
    """Never fall back to external files, including for legacy incomplete Runs."""
    filename = ""
    files: dict[str, str] = {}
    aliases: dict[str, str] = {}
    if captured is not None:
        payload: object = json.loads(captured)
        if not isinstance(payload, dict) or set(payload) - {"aliases"} != {
            "schema",
            "primary_filename",
            "primary_sha256",
            "files",
        }:
            raise ValueError("invalid frozen source closure")
        if (
            payload["schema"] != SOURCE_CLOSURE_SCHEMA
            or payload["primary_sha256"] != hashlib.sha256(primary).hexdigest()
        ):
            raise ValueError("frozen source closure differs from primary source")
        raw_filename: object = payload["primary_filename"]
        raw_files: object = payload["files"]
        if not isinstance(raw_filename, str) or not isinstance(raw_files, dict):
            raise ValueError("invalid frozen source closure fields")
        filename = raw_filename
        for key, value in raw_files.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError("frozen model sources must be text")
            files[key] = value
        raw_aliases: object = payload.get("aliases", {})
        if not isinstance(raw_aliases, dict):
            raise ValueError("invalid frozen source aliases")
        for key, value in raw_aliases.items():
            if (
                not isinstance(key, str)
                or not isinstance(value, str)
                or value not in files
            ):
                raise ValueError("frozen source alias must name a captured file")
            aliases[key] = value
    token = _SOURCE_CLOSURE.set(SourceClosure(filename, files, aliases))
    try:
        yield
    finally:
        _SOURCE_CLOSURE.reset(token)
