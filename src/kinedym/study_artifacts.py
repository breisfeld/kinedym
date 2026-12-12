"""Crash-recoverable artifact publication for Study Runs."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from uuid import UUID

from kinedym.compiler.source_context import SOURCE_CLOSURE_PATH, validate_source_closure
from kinedym.reproducibility import ReproducibilityEnvironment
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes, sha256_file
from kinedym.run_ownership import RunLease
from kinedym.study_models import RunRecord, RunState, StudyArtifact, StudyModelError
from kinedym.study_repository import StudyRepository
from kinedym.study_snapshot import (
    InputRole,
    ResolvedExecutionConfiguration,
    RunInputManifest,
    SnapshottedFile,
    run_input_digests,
)

RUN_PUBLICATION_MANIFEST_SCHEMA = "kinedym.run-publication/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ArtifactPublicationError(RuntimeError):
    """A Run cannot be safely published or reconciled."""


class PublicationBoundary(StrEnum):
    BEFORE_MANIFEST_WRITE = "before_manifest_write"
    AFTER_MANIFEST_WRITE = "after_manifest_write"
    BEFORE_RENAME = "before_rename"
    AFTER_RENAME = "after_rename"
    BEFORE_DATABASE_COMMIT = "before_database_commit"
    AFTER_DATABASE_COMMIT = "after_database_commit"


class RecoveryAction(StrEnum):
    RECONCILED = "reconciled"
    INTERRUPTED = "interrupted"
    VERIFIED = "verified"
    CORRUPT = "corrupt"
    ORPHANED = "orphaned"


@dataclass(frozen=True, slots=True)
class ArtifactDeclaration:
    artifact_id: str
    logical_path: str
    role: str
    media_type: str

    def __post_init__(self) -> None:
        _uuid(self.artifact_id, "artifact_id")
        _safe_artifact_path(self.logical_path)
        _nonempty(self.role, "artifact role")
        _nonempty(self.media_type, "artifact media type")


@dataclass(frozen=True, slots=True)
class RunPublicationManifest:
    run_id: str
    request_sha256: str
    input_manifest_sha256: str
    artifacts: tuple[StudyArtifact, ...]
    schema: str = RUN_PUBLICATION_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RUN_PUBLICATION_MANIFEST_SCHEMA:
            raise StudyModelError(
                f"unsupported Run publication manifest schema {self.schema!r}"
            )
        _uuid(self.run_id, "run_id")
        _digest(self.request_sha256, "request_sha256")
        _digest(self.input_manifest_sha256, "input_manifest_sha256")
        artifact_ids = [artifact.artifact_id for artifact in self.artifacts]
        paths = [artifact.path for artifact in self.artifacts]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise StudyModelError("publication artifact IDs must be unique")
        if len(paths) != len(set(paths)):
            raise StudyModelError("publication artifact paths must be unique")
        if any(artifact.run_id != self.run_id for artifact in self.artifacts):
            raise StudyModelError("publication artifacts must belong to its Run")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "request_sha256": self.request_sha256,
            "input_manifest_sha256": self.input_manifest_sha256,
            "artifacts": [artifact.to_json() for artifact in self.artifacts],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> RunPublicationManifest:
        context = "Run publication manifest"
        _fields(
            payload,
            {
                "schema",
                "run_id",
                "request_sha256",
                "input_manifest_sha256",
                "artifacts",
            },
            context,
        )
        raw_artifacts = _array(payload, "artifacts", context)
        artifacts: list[StudyArtifact] = []
        for index, value in enumerate(raw_artifacts):
            if not isinstance(value, Mapping):
                raise StudyModelError(f"{context}.artifacts[{index}] must be an object")
            artifacts.append(StudyArtifact.from_json(value))
        return cls(
            schema=_string(payload, "schema", context),
            run_id=_string(payload, "run_id", context),
            request_sha256=_string(payload, "request_sha256", context),
            input_manifest_sha256=_string(payload, "input_manifest_sha256", context),
            artifacts=tuple(artifacts),
        )


@dataclass(frozen=True, slots=True)
class RecoveryRecord:
    run_id: str
    action: RecoveryAction
    detail: str


FaultHook = Callable[[PublicationBoundary], None]


@dataclass(frozen=True, slots=True)
class RunInputInspection:
    """Digest-bound input metadata, independent of output completion."""

    manifest: RunInputManifest
    configuration: ResolvedExecutionConfiguration
    environment: ReproducibilityEnvironment
    staged: bool

    def file_path(self, root: Path, captured: SnapshottedFile) -> Path:
        """Locate a declared frozen input without falling back to its original."""
        if captured not in self.manifest.files:
            raise ArtifactPublicationError("input is not declared in this manifest")
        if PurePosixPath(captured.snapshot_path).parts[:3] != (
            "runs",
            self.manifest.run_id,
            "inputs",
        ):
            raise ArtifactPublicationError("input path is outside Run inputs")
        path = (
            _staged_path(root, self.manifest.run_id, captured.snapshot_path)
            if self.staged
            else root / captured.snapshot_path
        )
        _require_regular_run_file(root, path)
        return path

    def read_file(self, root: Path, captured: SnapshottedFile) -> bytes:
        data = self.file_path(root, captured).read_bytes()
        if len(data) != captured.byte_count or sha256_bytes(data) != captured.sha256:
            raise ArtifactPublicationError("frozen input checksum mismatch")
        return data


class ArtifactPublicationService:
    """Publish one fully staged Run directory with a recoverable two-step commit."""

    def __init__(self, repository: StudyRepository):
        self._repository = repository

    def stage_artifact(
        self,
        run_id: str,
        declaration: ArtifactDeclaration,
        content: bytes,
    ) -> StudyArtifact:
        run = self._require_run(run_id)
        if run.state in _TERMINAL_STATES:
            raise ArtifactPublicationError(
                f"cannot stage an artifact for {run.state.value} Run {run_id}"
            )
        relative = f"runs/{run_id}/artifacts/{declaration.logical_path}"
        destination = _staged_path(self._repository.root, run_id, relative)
        if destination.exists():
            raise ArtifactPublicationError(f"artifact is already staged: {relative}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        _write_new_durable(destination, content)
        return StudyArtifact(
            artifact_id=declaration.artifact_id,
            run_id=run_id,
            path=relative,
            role=declaration.role,
            media_type=declaration.media_type,
            byte_count=len(content),
            sha256=sha256_bytes(content),
        )

    def stage_artifact_file(
        self,
        run_id: str,
        declaration: ArtifactDeclaration,
        source: str | Path,
    ) -> StudyArtifact:
        run = self._require_run(run_id)
        if run.state in _TERMINAL_STATES:
            raise ArtifactPublicationError(
                f"cannot stage an artifact for {run.state.value} Run {run_id}"
            )
        source_path = Path(source).absolute()
        if source_path.is_symlink() or not source_path.is_file():
            raise ArtifactPublicationError(
                f"artifact source is missing or unsafe: {source}"
            )
        relative = f"runs/{run_id}/artifacts/{declaration.logical_path}"
        destination = _staged_path(self._repository.root, run_id, relative)
        if destination.exists():
            raise ArtifactPublicationError(f"artifact is already staged: {relative}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest, byte_count = _copy_new_durable(source_path, destination)
        return StudyArtifact(
            artifact_id=declaration.artifact_id,
            run_id=run_id,
            path=relative,
            role=declaration.role,
            media_type=declaration.media_type,
            byte_count=byte_count,
            sha256=digest,
        )

    def publish(
        self,
        run_id: str,
        artifacts: Sequence[StudyArtifact],
        *,
        fault_hook: FaultHook | None = None,
    ) -> RunPublicationManifest:
        run = self._require_run(run_id)
        if run.state is not RunState.STAGING:
            raise ArtifactPublicationError(
                f"Run {run_id} must be in staging state, not {run.state.value}"
            )
        staging = self._repository.root / ".staging" / run_id
        published = self._repository.root / "runs" / run_id
        if not staging.is_dir():
            raise ArtifactPublicationError(
                f"Run staging directory does not exist: {staging}"
            )
        if published.exists():
            raise ArtifactPublicationError(
                f"Run publication directory exists: {published}"
            )
        input_manifest_path = staging / "inputs" / "manifest.json"
        input_manifest = _load_input_manifest(input_manifest_path)
        if input_manifest.run_id != run_id:
            raise ArtifactPublicationError("input manifest belongs to another Run")
        if input_manifest.reproducibility_digest != run.request_sha256:
            raise ArtifactPublicationError(
                "Run request digest does not match input manifest"
            )
        _verify_input_snapshot(self._repository.root, input_manifest, staged=True)
        ordered = tuple(sorted(artifacts, key=lambda item: item.path))
        self._verify_staged_artifacts(run_id, ordered)
        manifest = RunPublicationManifest(
            run_id=run_id,
            request_sha256=run.request_sha256,
            input_manifest_sha256=sha256_file(input_manifest_path),
            artifacts=ordered,
        )
        manifest_path = staging / "manifest.json"
        _notify(fault_hook, PublicationBoundary.BEFORE_MANIFEST_WRITE)
        _write_new_durable(
            manifest_path, canonical_json_bytes(manifest.to_json()) + b"\n"
        )
        _sync_directory(staging)
        _notify(fault_hook, PublicationBoundary.AFTER_MANIFEST_WRITE)
        _notify(fault_hook, PublicationBoundary.BEFORE_RENAME)
        published.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, published)
        _sync_directory(published.parent)
        _notify(fault_hook, PublicationBoundary.AFTER_RENAME)
        _notify(fault_hook, PublicationBoundary.BEFORE_DATABASE_COMMIT)
        self._register_completed(run, manifest)
        _notify(fault_hook, PublicationBoundary.AFTER_DATABASE_COMMIT)
        return manifest

    def verify_published(self, run_id: str) -> RunPublicationManifest:
        published = self._repository.root / "runs" / run_id
        manifest = _load_publication_manifest(published / "manifest.json")
        if manifest.run_id != run_id:
            raise ArtifactPublicationError(
                "publication manifest belongs to another Run"
            )
        run = self._require_run(run_id)
        if manifest.request_sha256 != run.request_sha256:
            raise ArtifactPublicationError(
                "publication request digest differs from Run"
            )
        input_manifest_path = published / "inputs" / "manifest.json"
        if (
            not input_manifest_path.is_file()
            or sha256_file(input_manifest_path) != manifest.input_manifest_sha256
        ):
            raise ArtifactPublicationError(
                "published input manifest is missing or changed"
            )
        input_manifest = _load_input_manifest(input_manifest_path)
        _verify_input_snapshot(self._repository.root, input_manifest, staged=False)
        self._verify_published_artifacts(run_id, manifest.artifacts)
        return manifest

    def inspect_inputs(
        self, run_id: str, *, verify_files: bool = True
    ) -> RunInputInspection:
        """Verify input metadata against submission, optionally hashing input files.

        Metadata-only inspection is for history labels. It does not establish
        that the frozen source/data bytes are still intact.
        """
        run = self._require_run(run_id)
        root = self._repository.root
        published = root / "runs" / run_id
        staging = root / ".staging" / run_id
        if published.exists() and staging.exists():
            raise ArtifactPublicationError("Run has both staged and published inputs")
        staged = not published.exists()
        directory = staging if staged else published
        manifest_path = directory / "inputs" / "manifest.json"
        _require_regular_run_file(root, manifest_path)
        manifest = _load_input_manifest(manifest_path)
        if manifest.run_id != run_id:
            raise ArtifactPublicationError("input manifest belongs to another Run")

        def physical(relative: str) -> Path:
            if PurePosixPath(relative).parts[:3] != ("runs", run_id, "inputs"):
                raise ArtifactPublicationError("input path is outside Run inputs")
            path = _staged_path(root, run_id, relative) if staged else root / relative
            _require_regular_run_file(root, path)
            return path

        configuration_payload = _read_object(
            physical(manifest.resolved_configuration_path)
        )
        environment_payload = _read_object(physical(manifest.environment_path))
        if sha256_bytes(canonical_json_bytes(configuration_payload)) != (
            manifest.resolved_configuration_sha256
        ):
            raise ArtifactPublicationError("resolved configuration bytes changed")
        if sha256_bytes(canonical_json_bytes(environment_payload)) != (
            manifest.environment_sha256
        ):
            raise ArtifactPublicationError("reproducibility environment bytes changed")
        configuration = ResolvedExecutionConfiguration.from_json(configuration_payload)
        environment = ReproducibilityEnvironment.from_json(environment_payload)
        if configuration.configuration_id != run.configuration_id:
            raise ArtifactPublicationError(
                "input configuration belongs to another analysis"
            )
        digests = run_input_digests(
            configuration, manifest.files, manifest.environment_sha256
        )
        if digests != (manifest.input_digest, manifest.reproducibility_digest) or (
            manifest.reproducibility_digest != run.request_sha256
        ):
            raise ArtifactPublicationError("input digests differ from Run submission")
        paths = [
            manifest.resolved_configuration_path,
            manifest.environment_path,
            *(item.snapshot_path for item in manifest.files),
        ]
        if len(paths) != len(set(paths)):
            raise ArtifactPublicationError("input snapshot paths must be unique")
        for path in paths:
            # Validate containment even for metadata-only history inspection.
            if PurePosixPath(path).parts[:3] != ("runs", run_id, "inputs"):
                raise ArtifactPublicationError("input path is outside Run inputs")
            if verify_files:
                physical(path)
        if verify_files:
            _verify_input_snapshot(root, manifest, staged=staged)
        return RunInputInspection(manifest, configuration, environment, staged)

    def recover(self, *, only_unowned: bool = False) -> tuple[RecoveryRecord, ...]:
        """Reconcile abandoned executions while holding their ownership leases."""
        with ExitStack() as owners:
            skip: set[str] = set()
            if only_unowned:
                for run in self._repository.list_runs():
                    if run.state in {
                        RunState.COMPLETED,
                        RunState.FAILED,
                        RunState.CANCELLED,
                    } or (
                        run.state is RunState.INTERRUPTED
                        and not (self._repository.root / "runs" / run.run_id).is_dir()
                    ):
                        skip.add(run.run_id)
                        continue
                    lease = RunLease.acquire(self._repository.root, run.run_id)
                    if lease is None:
                        skip.add(run.run_id)
                    else:
                        owners.callback(lease.close)
            return self._recover(skip)

    def _recover(self, skip: set[str]) -> tuple[RecoveryRecord, ...]:
        records: list[RecoveryRecord] = []
        staging_root = self._repository.root / ".staging"
        if staging_root.is_dir():
            for directory in sorted(staging_root.iterdir()):
                if not directory.is_dir() or not _is_uuid(directory.name):
                    continue
                if directory.name in skip:
                    continue
                run = self._repository.get_run(directory.name)
                if run is None:
                    records.append(
                        RecoveryRecord(
                            directory.name,
                            RecoveryAction.ORPHANED,
                            "staging directory has no Run record",
                        )
                    )
                elif run.state is RunState.COMPLETED:
                    records.append(
                        RecoveryRecord(
                            run.run_id,
                            RecoveryAction.CORRUPT,
                            f"{run.state.value} Run still has a staging directory",
                        )
                    )
                elif run.state in {
                    RunState.INTERRUPTED,
                    RunState.FAILED,
                    RunState.CANCELLED,
                }:
                    records.append(
                        RecoveryRecord(
                            run.run_id,
                            RecoveryAction.VERIFIED,
                            f"preserved partial files for {run.state.value} Run",
                        )
                    )
                else:
                    interrupted = replace(
                        run, state=RunState.INTERRUPTED, finished_at=_utc_now()
                    )
                    self._repository.update_run(interrupted)
                    records.append(
                        RecoveryRecord(
                            run.run_id,
                            RecoveryAction.INTERRUPTED,
                            "preserved unpublished staging files",
                        )
                    )
        runs_root = self._repository.root / "runs"
        if runs_root.is_dir():
            for directory in sorted(runs_root.iterdir()):
                if not directory.is_dir() or not _is_uuid(directory.name):
                    continue
                if directory.name in skip:
                    continue
                run = self._repository.get_run(directory.name)
                if run is None:
                    records.append(
                        RecoveryRecord(
                            directory.name,
                            RecoveryAction.ORPHANED,
                            "published directory has no Run record",
                        )
                    )
                    continue
                try:
                    manifest = self.verify_published(run.run_id)
                except (ArtifactPublicationError, OSError, StudyModelError) as error:
                    records.append(
                        RecoveryRecord(run.run_id, RecoveryAction.CORRUPT, str(error))
                    )
                    continue
                indexed = self._repository.find_artifacts(run.run_id)
                if run.state is RunState.COMPLETED and indexed == manifest.artifacts:
                    records.append(
                        RecoveryRecord(
                            run.run_id,
                            RecoveryAction.VERIFIED,
                            "published manifest and database agree",
                        )
                    )
                    continue
                if indexed:
                    records.append(
                        RecoveryRecord(
                            run.run_id,
                            RecoveryAction.CORRUPT,
                            "database has a partial or conflicting artifact set",
                        )
                    )
                    continue
                self._register_completed(run, manifest)
                records.append(
                    RecoveryRecord(
                        run.run_id,
                        RecoveryAction.RECONCILED,
                        "indexed verified publication and completed Run",
                    )
                )
        handled = {record.run_id for record in records}
        for run in self._repository.list_runs():
            if run.run_id in skip or run.run_id in handled:
                continue
            if run.state in {
                RunState.CREATED,
                RunState.QUEUED,
                RunState.VALIDATING,
                RunState.RUNNING,
                RunState.STAGING,
                RunState.CANCELLING,
            }:
                self._repository.update_run(
                    replace(run, state=RunState.INTERRUPTED, finished_at=_utc_now())
                )
                records.append(
                    RecoveryRecord(
                        run.run_id,
                        RecoveryAction.INTERRUPTED,
                        "execution owner exited before publication",
                    )
                )
        return tuple(records)

    def _register_completed(
        self, run: RunRecord, manifest: RunPublicationManifest
    ) -> None:
        if run.state is RunState.COMPLETED:
            if self._repository.find_artifacts(run.run_id) != manifest.artifacts:
                raise ArtifactPublicationError(
                    "completed Run artifact index differs from publication manifest"
                )
            return
        if run.state in {RunState.FAILED, RunState.CANCELLED}:
            raise ArtifactPublicationError(
                f"cannot complete {run.state.value} Run {run.run_id}"
            )
        with self._repository.transaction():
            for artifact in manifest.artifacts:
                self._repository.add_artifact(artifact)
            self._repository.update_run(
                replace(run, state=RunState.COMPLETED, finished_at=_utc_now())
            )

    def _require_run(self, run_id: str) -> RunRecord:
        _uuid(run_id, "run_id")
        run = self._repository.get_run(run_id)
        if run is None:
            raise ArtifactPublicationError(f"unknown Run {run_id}")
        return run

    def _verify_staged_artifacts(
        self, run_id: str, artifacts: Sequence[StudyArtifact]
    ) -> None:
        self._verify_artifact_records(run_id, artifacts)
        expected = {
            _staged_path(self._repository.root, run_id, artifact.path).resolve()
            for artifact in artifacts
        }
        artifact_root = self._repository.root / ".staging" / run_id / "artifacts"
        actual = _regular_files(artifact_root)
        if actual != expected:
            raise ArtifactPublicationError(_file_set_error(expected, actual))
        for artifact in artifacts:
            _verify_file(
                _staged_path(self._repository.root, run_id, artifact.path), artifact
            )

    def _verify_published_artifacts(
        self, run_id: str, artifacts: Sequence[StudyArtifact]
    ) -> None:
        self._verify_artifact_records(run_id, artifacts)
        expected = {
            (self._repository.root / artifact.path).resolve() for artifact in artifacts
        }
        artifact_root = self._repository.root / "runs" / run_id / "artifacts"
        actual = _regular_files(artifact_root)
        if actual != expected:
            raise ArtifactPublicationError(_file_set_error(expected, actual))
        for artifact in artifacts:
            _verify_file(self._repository.root / artifact.path, artifact)

    @staticmethod
    def _verify_artifact_records(
        run_id: str, artifacts: Sequence[StudyArtifact]
    ) -> None:
        ids = [artifact.artifact_id for artifact in artifacts]
        paths = [artifact.path for artifact in artifacts]
        if len(ids) != len(set(ids)) or len(paths) != len(set(paths)):
            raise ArtifactPublicationError("artifact IDs and paths must be unique")
        prefix = ("runs", run_id, "artifacts")
        for artifact in artifacts:
            if artifact.run_id != run_id:
                raise ArtifactPublicationError("artifact belongs to another Run")
            if PurePosixPath(artifact.path).parts[:3] != prefix:
                raise ArtifactPublicationError(
                    f"artifact path is outside Run artifact directory: {artifact.path}"
                )


_TERMINAL_STATES = {
    RunState.COMPLETED,
    RunState.FAILED,
    RunState.CANCELLED,
    RunState.INTERRUPTED,
}


def _load_input_manifest(path: Path) -> RunInputManifest:
    try:
        return RunInputManifest.from_json(_read_object(path))
    except (OSError, StudyModelError) as error:
        raise ArtifactPublicationError(f"invalid input manifest: {error}") from error


def _load_publication_manifest(path: Path) -> RunPublicationManifest:
    try:
        return RunPublicationManifest.from_json(_read_object(path))
    except (OSError, StudyModelError) as error:
        raise ArtifactPublicationError(
            f"invalid publication manifest: {error}"
        ) from error


def _read_object(path: Path) -> Mapping[str, object]:
    import json

    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyModelError("manifest must be a JSON object")
    return value


def _write_new_durable(path: Path, content: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    _sync_directory(path.parent)


def _copy_new_durable(source: Path, destination: Path) -> tuple[str, int]:
    before = source.stat()
    digest = hashlib.sha256()
    byte_count = 0
    with source.open("rb") as source_handle, destination.open("xb") as target_handle:
        while chunk := source_handle.read(1024 * 1024):
            target_handle.write(chunk)
            digest.update(chunk)
            byte_count += len(chunk)
        target_handle.flush()
        os.fsync(target_handle.fileno())
    after = source.stat()
    if (
        before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or byte_count != after.st_size
    ):
        destination.unlink(missing_ok=True)
        raise ArtifactPublicationError(f"artifact changed while being staged: {source}")
    _sync_directory(destination.parent)
    return digest.hexdigest(), byte_count


def _sync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _staged_path(root: Path, run_id: str, published_path: str) -> Path:
    relative = PurePosixPath(published_path)
    if relative.parts[:2] != ("runs", run_id):
        raise ArtifactPublicationError(
            f"published path is outside Run {run_id}: {published_path}"
        )
    return root / ".staging" / run_id / Path(*relative.parts[2:])


def _regular_files(root: Path) -> set[Path]:
    if not root.exists():
        return set()
    files: set[Path] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ArtifactPublicationError(f"artifact path is a symlink: {path}")
        if path.is_file():
            files.add(path.resolve())
    return files


def _require_regular_run_file(root: Path, path: Path) -> None:
    if (
        path.is_symlink()
        or any(
            (root / parent).is_symlink() for parent in path.relative_to(root).parents
        )
        or not path.is_file()
    ):
        raise ArtifactPublicationError(
            f"Run input is missing or unsafe: {path.relative_to(root).as_posix()}"
        )


def _verify_file(path: Path, artifact: StudyArtifact) -> None:
    if path.is_symlink() or not path.is_file():
        raise ArtifactPublicationError(
            f"artifact is missing or unsafe: {artifact.path}"
        )
    stat = path.stat()
    if stat.st_size != artifact.byte_count or sha256_file(path) != artifact.sha256:
        raise ArtifactPublicationError(f"artifact bytes changed: {artifact.path}")


def _verify_input_snapshot(
    root: Path, manifest: RunInputManifest, *, staged: bool
) -> None:
    def physical(published_path: str) -> Path:
        if staged:
            return _staged_path(root, manifest.run_id, published_path)
        return root / published_path

    expected = {
        physical(manifest.resolved_configuration_path).resolve(),
        physical(manifest.environment_path).resolve(),
        *(physical(item.snapshot_path).resolve() for item in manifest.files),
    }
    input_root = (
        root / ".staging" / manifest.run_id / "inputs"
        if staged
        else root / "runs" / manifest.run_id / "inputs"
    )
    actual = _regular_files(input_root)
    manifest_path = (input_root / "manifest.json").resolve()
    if actual - {manifest_path} != expected:
        raise ArtifactPublicationError(
            _file_set_error(expected, actual - {manifest_path})
        )
    for item in manifest.files:
        path = physical(item.snapshot_path)
        if path.stat().st_size != item.byte_count or sha256_file(path) != item.sha256:
            raise ArtifactPublicationError(
                f"snapshotted input bytes changed: {item.snapshot_path}"
            )
    primary = next(
        item for item in manifest.files if item.role is InputRole.MODEL_SOURCE
    )
    closure = next(
        (
            item
            for item in manifest.files
            if item.logical_path == SOURCE_CLOSURE_PATH
            and item.role is InputRole.INCLUDE
        ),
        None,
    )
    try:
        validate_source_closure(
            physical(primary.snapshot_path).read_bytes(),
            None if closure is None else physical(closure.snapshot_path).read_bytes(),
        )
    except ValueError as error:
        raise ArtifactPublicationError(str(error)) from error
    configuration = _read_object(physical(manifest.resolved_configuration_path))
    if sha256_bytes(canonical_json_bytes(configuration)) != (
        manifest.resolved_configuration_sha256
    ):
        raise ArtifactPublicationError("resolved configuration bytes changed")
    environment = _read_object(physical(manifest.environment_path))
    if sha256_bytes(canonical_json_bytes(environment)) != manifest.environment_sha256:
        raise ArtifactPublicationError("reproducibility environment bytes changed")


def _file_set_error(expected: set[Path], actual: set[Path]) -> str:
    missing = sorted(str(path) for path in expected - actual)
    extra = sorted(str(path) for path in actual - expected)
    details = []
    if missing:
        details.append(f"missing: {', '.join(missing)}")
    if extra:
        details.append(f"undeclared: {', '.join(extra)}")
    return f"artifact file set differs ({'; '.join(details)})"


def _notify(hook: FaultHook | None, boundary: PublicationBoundary) -> None:
    if hook is not None:
        hook(boundary)


def _safe_artifact_path(value: str) -> None:
    if "\\" in value:
        raise StudyModelError("artifact logical path must use POSIX separators")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or "." in path.parts or ".." in path.parts:
        raise StudyModelError(f"unsafe artifact logical path {value!r}")
    if path.as_posix() != value:
        raise StudyModelError(f"artifact logical path is not canonical: {value!r}")


def _fields(payload: Mapping[str, object], required: set[str], context: str) -> None:
    actual = set(payload)
    if actual != required:
        missing = sorted(required - actual)
        unknown = sorted(actual - required)
        detail = []
        if missing:
            detail.append(f"missing fields: {', '.join(missing)}")
        if unknown:
            detail.append(f"unknown fields: {', '.join(unknown)}")
        raise StudyModelError(f"{context} has {'; '.join(detail)}")


def _array(payload: Mapping[str, object], key: str, context: str) -> Sequence[object]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"{context}.{key} must be an array")
    return value


def _string(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise StudyModelError(f"{context}.{key} must be a string")
    return value


def _nonempty(value: str, field: str) -> None:
    if not value or value != value.strip():
        raise StudyModelError(f"{field} must be non-empty without outer whitespace")


def _digest(value: str, field: str) -> None:
    if _SHA256.fullmatch(value) is None:
        raise StudyModelError(f"{field} must be a lowercase SHA-256 digest")


def _uuid(value: str, field: str) -> None:
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise StudyModelError(f"{field} must be a UUID") from error
    if str(parsed) != value:
        raise StudyModelError(f"{field} must use canonical lowercase UUID syntax")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _is_uuid(value: str) -> bool:
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


__all__ = [
    "RUN_PUBLICATION_MANIFEST_SCHEMA",
    "ArtifactDeclaration",
    "ArtifactPublicationError",
    "ArtifactPublicationService",
    "PublicationBoundary",
    "RecoveryAction",
    "RecoveryRecord",
    "RunPublicationManifest",
]
