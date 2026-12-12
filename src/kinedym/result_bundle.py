"""Versioned, content-addressed result-bundle primitives.

This module deliberately handles only bundle structure and integrity. Runtime
provenance capture and replay orchestration will build on these primitives in
later phases.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA = "kinedym.result-bundle/v1"
#: A manifest lists artifact hashes; anything this large is not a manifest.
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024

__all__ = [
    "SCHEMA",
    "ArtifactRecord",
    "BundleError",
    "BundleManifest",
    "BundleVerification",
    "build_manifest",
    "canonical_json_bytes",
    "collect_artifacts",
    "sha256_bytes",
    "sha256_file",
    "verify_bundle",
    "write_bundle",
]


class BundleError(ValueError):
    """A bundle is malformed or cannot be safely constructed."""


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    path: str
    sha256: str
    bytes: int
    role: str

    def to_json(self) -> dict[str, object]:
        return {
            "sha256": self.sha256,
            "bytes": self.bytes,
            "role": self.role,
        }


@dataclass(frozen=True, slots=True)
class BundleManifest:
    bundle_id: str
    created_at: str
    reproducibility: str
    project: Mapping[str, object]
    run: Mapping[str, object]
    artifacts: tuple[ArtifactRecord, ...]
    root_hash: str
    schema: str = SCHEMA
    status: str = "complete"

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "bundle_id": self.bundle_id,
            "created_at": self.created_at,
            "status": self.status,
            "reproducibility": self.reproducibility,
            "project": dict(self.project),
            "run": dict(self.run),
            "artifacts": {
                artifact.path: artifact.to_json() for artifact in self.artifacts
            },
            "root_hash": self.root_hash,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> BundleManifest:
        if payload.get("schema") != SCHEMA:
            raise BundleError(f"unsupported bundle schema {payload.get('schema')!r}")
        raw_artifacts = payload.get("artifacts")
        if not isinstance(raw_artifacts, Mapping):
            raise BundleError("manifest artifacts must be an object")
        artifacts = tuple(
            ArtifactRecord(
                path=_safe_path(path),
                sha256=_required_string(record, "sha256", path),
                bytes=_required_nonnegative_int(record, "bytes", path),
                role=_required_string(record, "role", path),
            )
            for path, record in sorted(raw_artifacts.items())
            if isinstance(path, str) and isinstance(record, Mapping)
        )
        if len(artifacts) != len(raw_artifacts):
            raise BundleError("each manifest artifact must be an object")
        project = payload.get("project")
        run = payload.get("run")
        if not isinstance(project, Mapping) or not isinstance(run, Mapping):
            raise BundleError("manifest project and run must be objects")
        return cls(
            bundle_id=_required_string(payload, "bundle_id", "manifest"),
            created_at=_required_string(payload, "created_at", "manifest"),
            reproducibility=_required_string(payload, "reproducibility", "manifest"),
            project=project,
            run=run,
            artifacts=artifacts,
            root_hash=_required_string(payload, "root_hash", "manifest"),
            status=_required_string(payload, "status", "manifest"),
        )


@dataclass(frozen=True, slots=True)
class BundleVerification:
    path: Path
    manifest: BundleManifest | None
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors and self.manifest is not None

    def to_json(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "ok": self.ok,
            "errors": list(self.errors),
            "manifest": None if self.manifest is None else self.manifest.to_json(),
        }


def canonical_json_bytes(value: object) -> bytes:
    """Serialize JSON with stable ordering and no insignificant whitespace."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_artifacts(
    root: str | Path,
    *,
    roles: Mapping[str, str] | None = None,
) -> tuple[ArtifactRecord, ...]:
    """Hash files beneath ``root`` while excluding the generated manifest."""
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise BundleError(f"bundle staging directory does not exist: {root}")
    role_map = roles or {}
    artifacts: list[ArtifactRecord] = []
    for path in sorted(item for item in root_path.rglob("*") if item.is_file()):
        relative = _safe_path(path.relative_to(root_path).as_posix())
        if relative == "manifest.json":
            continue
        artifacts.append(
            ArtifactRecord(
                path=relative,
                sha256=sha256_file(path),
                bytes=path.stat().st_size,
                role=role_map.get(relative, "artifact"),
            )
        )
    return tuple(artifacts)


def build_manifest(
    staging_dir: str | Path,
    *,
    bundle_id: str,
    created_at: str,
    reproducibility: str,
    project: Mapping[str, object],
    run: Mapping[str, object],
    roles: Mapping[str, str] | None = None,
) -> BundleManifest:
    artifacts = collect_artifacts(staging_dir, roles=roles)
    return BundleManifest(
        bundle_id=bundle_id,
        created_at=created_at,
        reproducibility=reproducibility,
        project=project,
        run=run,
        artifacts=artifacts,
        root_hash=_root_hash(artifacts),
    )


def write_bundle(
    staging_dir: str | Path,
    archive_path: str | Path,
    manifest: BundleManifest,
) -> BundleManifest:
    """Write ``manifest.json`` and a deterministic ZIP archive."""
    staging = Path(staging_dir).resolve()
    actual = collect_artifacts(
        staging, roles={artifact.path: artifact.role for artifact in manifest.artifacts}
    )
    if actual != manifest.artifacts:
        raise BundleError("staging artifacts do not match the supplied manifest")
    manifest_path = staging / "manifest.json"
    manifest_path.write_bytes(canonical_json_bytes(manifest.to_json()) + b"\n")
    archive = Path(archive_path)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as output:
        for path in sorted(item for item in staging.rglob("*") if item.is_file()):
            relative = _safe_path(path.relative_to(staging).as_posix())
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            output.writestr(info, path.read_bytes())
    return manifest


def verify_bundle(path: str | Path) -> BundleVerification:
    archive = Path(path)
    errors: list[str] = []
    try:
        with zipfile.ZipFile(archive) as source:
            names = [_safe_path(name) for name in source.namelist()]
            if len(names) != len(set(names)):
                errors.append("archive contains duplicate paths")
            if "manifest.json" not in names:
                return BundleVerification(archive, None, ("manifest.json is missing",))
            if source.getinfo("manifest.json").file_size > MAX_MANIFEST_BYTES:
                return BundleVerification(
                    archive, None, ("manifest.json exceeds the manifest size limit",)
                )
            payload = json.loads(source.read("manifest.json"))
            if not isinstance(payload, Mapping):
                return BundleVerification(
                    archive, None, ("manifest.json must contain a JSON object",)
                )
            manifest = BundleManifest.from_json(payload)
            expected = {artifact.path: artifact for artifact in manifest.artifacts}
            actual_names = set(names) - {"manifest.json"}
            if actual_names != set(expected):
                missing = sorted(set(expected) - actual_names)
                extra = sorted(actual_names - set(expected))
                if missing:
                    errors.append(f"missing artifacts: {', '.join(missing)}")
                if extra:
                    errors.append(f"unlisted artifacts: {', '.join(extra)}")
            actual_records: list[ArtifactRecord] = []
            for name, expected_record in expected.items():
                if name not in actual_names:
                    continue
                digest, size = _member_digest(source, name)
                actual = ArtifactRecord(
                    path=name,
                    sha256=digest,
                    bytes=size,
                    role=expected_record.role,
                )
                actual_records.append(actual)
                if actual.sha256 != expected_record.sha256:
                    errors.append(f"hash mismatch: {name}")
                if actual.bytes != expected_record.bytes:
                    errors.append(f"size mismatch: {name}")
            if _root_hash(
                tuple(sorted(actual_records, key=lambda item: item.path))
            ) != (manifest.root_hash):
                errors.append("root hash mismatch")
            return BundleVerification(archive, manifest, tuple(errors))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, BundleError) as error:
        errors.append(str(error))
        return BundleVerification(archive, None, tuple(errors))


def _member_digest(source: zipfile.ZipFile, name: str) -> tuple[str, int]:
    """Hash one member in chunks so memory does not scale with its size."""
    digest = hashlib.sha256()
    size = 0
    with source.open(name) as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _root_hash(artifacts: tuple[ArtifactRecord, ...]) -> str:
    payload = [
        {
            "path": artifact.path,
            **artifact.to_json(),
        }
        for artifact in sorted(artifacts, key=lambda item: item.path)
    ]
    return sha256_bytes(canonical_json_bytes(payload))


def _safe_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise BundleError(f"unsafe bundle path {value!r}")
    return value


def _required_string(value: Mapping[str, Any], key: str, context: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result:
        raise BundleError(f"{context}.{key} must be a non-empty string")
    return result


def _required_nonnegative_int(value: Mapping[str, Any], key: str, context: str) -> int:
    result = value.get(key)
    if not isinstance(result, int) or isinstance(result, bool) or result < 0:
        raise BundleError(f"{context}.{key} must be a non-negative integer")
    return result
