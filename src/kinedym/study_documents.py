"""Immutable, verified JSON documents stored within a portable Study."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from kinedym._filesystem import sync_directory
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.study_models import StudyModelError
from kinedym.study_repository import StudyRepository


@dataclass(frozen=True, slots=True)
class StudyDocument:
    relative_path: str
    byte_count: int
    sha256: str
    payload: Mapping[str, object]


class StudyDocumentService:
    """Publish and verify immutable application documents under a Study root."""

    def publish_json(
        self,
        study_root: str | Path,
        relative_path: str,
        payload: Mapping[str, object],
    ) -> StudyDocument:
        root = _study_root(study_root)
        relative = _safe_relative_path(relative_path)
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise StudyModelError(f"Study document already exists: {relative_path}")
        content = canonical_json_bytes(payload) + b"\n"
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            sync_directory(path.parent)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        return StudyDocument(
            relative.as_posix(), len(content), sha256_bytes(content), payload
        )

    def load_json(
        self,
        study_root: str | Path,
        relative_path: str,
        *,
        expected_sha256: str | None = None,
    ) -> StudyDocument:
        root = _study_root(study_root)
        relative = _safe_relative_path(relative_path)
        path = root / relative
        content = path.read_bytes()
        digest = sha256_bytes(content)
        if expected_sha256 is not None and digest != expected_sha256:
            raise StudyModelError(
                f"Study document hash differs from expected value: {relative_path}"
            )
        try:
            value: object = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise StudyModelError(
                f"Study document is not valid JSON: {relative_path}"
            ) from error
        if not isinstance(value, Mapping) or not all(
            isinstance(key, str) for key in value
        ):
            raise StudyModelError(
                f"Study document must contain a JSON object: {relative_path}"
            )
        return StudyDocument(relative.as_posix(), len(content), digest, value)

    def list_json(
        self, study_root: str | Path, relative_directory: str
    ) -> tuple[StudyDocument, ...]:
        root = _study_root(study_root)
        directory = _safe_relative_path(relative_directory)
        path = root / directory
        if not path.is_dir():
            return ()
        return tuple(
            self.load_json(study_root, item.relative_to(root).as_posix())
            for item in sorted(
                path.glob("*.json"), key=lambda candidate: candidate.name
            )
        )


def _study_root(study_root: str | Path) -> Path:
    with StudyRepository.open(study_root) as repository:
        return repository.root


def _safe_relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise StudyModelError(f"unsafe Study document path: {value!r}")
    return path
