"""Persistent, atomic cache for generated native ODE artifacts (E08).

A cache entry is a directory named by the artifact identity.  Writes are
staged inside the cache root and moved into place with one atomic directory
rename, so another process never observes a partially written artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from kinedym.backends.native_compiler import native_library_name


class NativeArtifactCacheError(RuntimeError):
    """The native artifact cache could not store or load an artifact."""


@dataclass(frozen=True, slots=True)
class NativeOdeArtifact:
    source_path: Path
    library_path: Path


class NativeOdeArtifactCache:
    """Atomic file-backed cache for generated C source and shared libraries."""

    _IDENTITY_PATTERN = re.compile(r"^[0-9a-f]{64}$")

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, identity: str) -> Path:
        if not self._IDENTITY_PATTERN.fullmatch(identity):
            raise NativeArtifactCacheError(
                f"invalid native artifact identity: {identity!r}"
            )
        return self.root / identity

    def get(self, identity: str) -> NativeOdeArtifact | None:
        entry = self._entry_path(identity)
        source = entry / "native_ode.c"
        library = entry / native_library_name("libnative_ode")
        if source.is_file() and library.is_file():
            return NativeOdeArtifact(source_path=source, library_path=library)
        return None

    @contextmanager
    def _writer_lock(self) -> Iterator[None]:
        """Serialize cache publication across processes on the host OS."""
        lock_path = self.root / ".lock"
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if sys.platform == "win32":
                import msvcrt

                # msvcrt can lock beyond EOF, so contending writers need not
                # initialize the lock file before taking the lock.
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)

    def cleanup_stale_staging(self, *, max_age_seconds: float = 86_400.0) -> int:
        """Remove abandoned staging directories left by interrupted writers.

        Only directories beginning with ``.native-artifact-`` are considered.
        A staging directory is removed only when it is older than
        ``max_age_seconds``; this avoids deleting a build that another process
        is currently creating.  Returns the number of removed directories.
        """
        if max_age_seconds < 0:
            raise NativeArtifactCacheError("max_age_seconds must be nonnegative")
        removed = 0
        now = time.time()
        for path in self.root.glob(".native-artifact-*"):
            if not path.is_dir():
                continue
            try:
                age = now - path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age >= max_age_seconds:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        return removed

    def put(
        self,
        identity: str,
        source_path: Path,
        library_path: Path,
    ) -> NativeOdeArtifact:
        """Atomically publish a generated source/library pair.

        The source and library are copied to a staging directory under the
        cache root, then the directory is renamed into its final identity-keyed
        location.  A cross-process writer lock plus the existing-entry check
        make concurrent identical builds idempotent rather than racy.
        """
        source_path = Path(source_path)
        library_path = Path(library_path)
        if not source_path.is_file() or not library_path.is_file():
            raise NativeArtifactCacheError(
                "source and library paths must exist before caching"
            )

        entry = self._entry_path(identity)
        with self._writer_lock():
            existing = self.get(identity)
            if existing is not None:
                return existing

            staging = Path(tempfile.mkdtemp(prefix=".native-artifact-", dir=self.root))
            try:
                staged_source = staging / "native_ode.c"
                staged_library = staging / native_library_name("libnative_ode")
                shutil.copy2(source_path, staged_source)
                shutil.copy2(library_path, staged_library)

                # Only the final rename exposes the artifact to other
                # processes.  The writer lock above prevents another process
                # from creating the same entry between the check and rename.
                staging.replace(entry)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise

            return NativeOdeArtifact(
                source_path=entry / "native_ode.c",
                library_path=entry / native_library_name("libnative_ode"),
            )


def native_artifact_identity(manifest: Mapping[str, object]) -> str:
    """Canonical SHA-256 identity for an artifact manifest."""
    encoded = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
