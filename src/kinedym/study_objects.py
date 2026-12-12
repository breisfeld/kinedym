"""Durable, immutable, content-addressed input objects for project services."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from kinedym.result_bundle import sha256_bytes, sha256_file
from kinedym.study_repository import StudyRepositoryError


def store_input_object(root: Path, data: bytes) -> Path:
    digest = sha256_bytes(data)
    directory = root / "objects" / "sha256" / digest[:2]
    for parent in (root / "objects", root / "objects" / "sha256", directory):
        if parent.is_symlink():
            raise StudyRepositoryError(
                "input object storage must not traverse symlinks"
            )
        parent.mkdir(exist_ok=True)
    destination = directory / digest
    if destination.exists() or destination.is_symlink():
        _verify(destination, digest)
        return destination
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            _verify(destination, digest)
        for parent in (directory, directory.parent, directory.parent.parent, root):
            sync_input_directory(parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def _verify(path: Path, expected: str) -> None:
    if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
        raise StudyRepositoryError("existing immutable input object is corrupt")


def write_input_file(path: Path, data: bytes) -> None:
    """Create an input document durably without replacing existing frozen bytes."""
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    sync_input_directory(path.parent)


def sync_input_directory(path: Path) -> None:
    # Directory descriptors are unsupported on some delivery platforms.
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
