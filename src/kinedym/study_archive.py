"""Whole-Study integrity checks and safe deterministic archive transport."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import tempfile
import zipfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from kinedym.analysis_editor import AnalysisEditorService, AnalysisVersionDocument
from kinedym.analysis_restore import AnalysisRestoreService
from kinedym.posterior_transfer import posterior_source_directory
from kinedym.result_bundle import (
    BundleError,
    BundleManifest,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    verify_bundle,
)
from kinedym.scenario_replay import ScenarioReplayService
from kinedym.study_artifacts import ArtifactPublicationError, ArtifactPublicationService
from kinedym.study_models import AnalysisKind, RunState, SnapshotStatus, StudyModelError
from kinedym.study_repository import (
    DATABASE_NAME,
    MANIFEST_NAME,
    StudyRepository,
    StudyRepositoryError,
)
from kinedym.study_snapshot import InputRole, RunInputManifest

STUDY_ARCHIVE_SCHEMA = "kinedym.study-archive/v1"
STUDY_ARCHIVE_MANIFEST = "archive-manifest.json"
STUDY_ARCHIVE_SUFFIX = ".kstudy.zip"
DEFAULT_MAX_ARCHIVE_FILES = 100_000
DEFAULT_MAX_UNCOMPRESSED_BYTES = 20 * 1024 * 1024 * 1024


class StudyArchiveError(RuntimeError):
    """A Study or result archive is unsafe, corrupt, or inconsistent."""


@dataclass(frozen=True, slots=True)
class StudyArchiveFile:
    path: str
    byte_count: int
    sha256: str

    def __post_init__(self) -> None:
        _safe_path(self.path)
        if isinstance(self.byte_count, bool) or self.byte_count < 0:
            raise StudyArchiveError("archive file byte_count must be non-negative")
        if len(self.sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.sha256
        ):
            raise StudyArchiveError("archive file sha256 must be lowercase SHA-256")

    def to_json(self) -> dict[str, object]:
        return {
            "path": self.path,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> StudyArchiveFile:
        _fields(payload, {"path", "byte_count", "sha256"}, "archive file")
        byte_count = payload.get("byte_count")
        if isinstance(byte_count, bool) or not isinstance(byte_count, int):
            raise StudyArchiveError("archive file.byte_count must be an integer")
        return cls(
            path=_string(payload, "path", "archive file"),
            byte_count=byte_count,
            sha256=_string(payload, "sha256", "archive file"),
        )


@dataclass(frozen=True, slots=True)
class StudyArchiveManifest:
    study_id: str
    files: tuple[StudyArchiveFile, ...]
    root_sha256: str
    schema: str = STUDY_ARCHIVE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != STUDY_ARCHIVE_SCHEMA:
            raise StudyArchiveError(f"unsupported Study archive schema {self.schema!r}")
        paths = [item.path for item in self.files]
        if len(paths) != len(set(paths)):
            raise StudyArchiveError("Study archive file paths must be unique")
        if self.root_sha256 != _archive_root(self.files):
            raise StudyArchiveError("Study archive root hash does not match files")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "study_id": self.study_id,
            "files": [item.to_json() for item in self.files],
            "root_sha256": self.root_sha256,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> StudyArchiveManifest:
        context = "Study archive manifest"
        _fields(payload, {"schema", "study_id", "files", "root_sha256"}, context)
        files: list[StudyArchiveFile] = []
        for index, value in enumerate(_array(payload, "files", context)):
            if not isinstance(value, Mapping):
                raise StudyArchiveError(f"{context}.files[{index}] must be an object")
            files.append(StudyArchiveFile.from_json(value))
        return cls(
            schema=_string(payload, "schema", context),
            study_id=_string(payload, "study_id", context),
            files=tuple(files),
            root_sha256=_string(payload, "root_sha256", context),
        )


@dataclass(frozen=True, slots=True)
class StudyVerification:
    root: Path
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def verify_study(root: str | Path) -> StudyVerification:
    """Verify persisted records and all immutable bytes without changing state."""
    study_root = Path(root).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    if not study_root.is_dir():
        return StudyVerification(study_root, ("Study directory does not exist",), ())
    for path in study_root.rglob("*"):
        if path.is_symlink():
            errors.append(
                f"symlink is not allowed in Study: {path.relative_to(study_root)}"
            )
    if errors:
        return StudyVerification(study_root, tuple(errors), tuple(warnings))
    with tempfile.TemporaryDirectory(prefix="kinedym-verify-") as scratch:
        try:
            repository = StudyRepository.open(
                study_root, records_root=_snapshot_records(study_root, scratch)
            )
        except (OSError, sqlite3.Error, ValueError, StudyRepositoryError) as error:
            return StudyVerification(study_root, (str(error),), ())
        return _verify_opened_study(study_root, repository)


def _snapshot_records(study_root: Path, scratch: str) -> Path:
    """Copy the mutable Study records so verification cannot change them.

    Opening a repository can upgrade its schema or manifest mirror, so it opens
    this copy. The database is read through a read-only connection using
    SQLite's online backup, which stays consistent while another process
    writes. Registered immutable files are always checked in ``study_root``.
    """
    manifest = study_root / MANIFEST_NAME
    database = study_root / DATABASE_NAME
    if not manifest.is_file() or not database.is_file():
        raise StudyRepositoryError(f"not a Study directory: {study_root}")
    target = Path(scratch)
    shutil.copyfile(manifest, target / MANIFEST_NAME)
    with (
        _closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as source,
        _closing(sqlite3.connect(target / DATABASE_NAME)) as copy,
    ):
        source.backup(copy)
    return target


@contextmanager
def _closing(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    # sqlite3.Connection's own context manager commits but does not close.
    try:
        yield connection
    finally:
        connection.close()


def _verify_opened_study(
    study_root: Path, repository: StudyRepository
) -> StudyVerification:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        model_ids: set[str] = set()
        for model in repository.list_model_revisions():
            model_ids.add(
                repository.model_identity_for_revision(model.revision_id).model_id
            )
            if repository.get_model_user_metadata(model.revision_id) is None:
                errors.append(
                    f"model revision {model.revision_id} has no model metadata"
                )
            _verify_registered_file(
                study_root,
                model.source_path,
                model.byte_count,
                model.sha256,
                errors,
            )
        for dataset in repository.list_dataset_revisions():
            path = study_root / dataset.source_path
            if dataset.snapshot_status is SnapshotStatus.EXTERNAL_UNVERIFIED:
                warnings.append(
                    f"dataset {dataset.revision_id} is external and unverified"
                )
            elif not path.exists():
                errors.append(f"registered file is missing: {dataset.source_path}")
            else:
                _verify_registered_file(
                    study_root,
                    dataset.source_path,
                    dataset.byte_count,
                    dataset.sha256,
                    errors,
                )
        publication = ArtifactPublicationService(repository)
        run_ids = {run.run_id for run in repository.list_runs()}
        for run in repository.list_runs():
            if repository.get_run_user_metadata(run.run_id) is None:
                errors.append(f"Run {run.run_id} has no user metadata")
            try:
                repository.get_run_facts(run.run_id)
            except (ValueError, sqlite3.Error, StudyRepositoryError) as error:
                errors.append(f"Run {run.run_id} facts: {error}")
            published = study_root / "runs" / run.run_id
            staged = study_root / ".staging" / run.run_id
            if run.state is RunState.COMPLETED:
                try:
                    publication.verify_published(run.run_id)
                except (ArtifactPublicationError, OSError, StudyModelError) as error:
                    errors.append(f"Run {run.run_id}: {error}")
            elif published.exists():
                errors.append(
                    f"non-completed Run {run.run_id} has a published directory"
                )
            elif staged.exists():
                warnings.append(
                    f"Run {run.run_id} has preserved {run.state.value} staging files"
                )
        _verify_model_restores(repository, model_ids, errors)
        _verify_analysis_history(repository, errors)
        for run in repository.list_runs():
            before = None
            try:
                while derivations := repository.run_derivations(
                    run.run_id, before=before
                ):
                    for derivation in derivations:
                        ScenarioReplayService.verify_derivation(repository, derivation)
                    last = derivations[-1]
                    before = (last.created_at, last.derivation_id)
            except (OSError, ValueError, sqlite3.Error, StudyRepositoryError) as error:
                errors.append(f"Run derivation from {run.run_id}: {error}")
        _verify_saved_comparisons(repository, errors)
        _report_orphan_run_directories(study_root / "runs", run_ids, errors)
        _report_orphan_run_directories(study_root / ".staging", run_ids, errors)
    finally:
        repository.close()
    return StudyVerification(study_root, tuple(errors), tuple(warnings))


def _verify_saved_comparisons(repository: StudyRepository, errors: list[str]) -> None:
    for comparison_id in repository.saved_comparisons_without_revisions():
        errors.append(f"saved comparison {comparison_id} has no revisions")
    before = None
    lineages: set[str] = set()
    try:
        # Each page read re-verifies identity, lineage and pinned evidence.
        while revisions := repository.comparison_revision_history(before=before):
            for revision in revisions:
                if revision.comparison_id not in lineages:
                    lineages.add(revision.comparison_id)
                    repository.latest_comparison_revision(revision.comparison_id)
            last = revisions[-1]
            before = (last.created_at, last.revision_id)
    except (OSError, ValueError, sqlite3.Error, StudyRepositoryError) as error:
        errors.append(f"Saved comparison: {error}")


def _verify_analysis_history(repository: StudyRepository, errors: list[str]) -> None:
    service = AnalysisEditorService()
    for configuration in repository.list_configurations():
        try:
            recovery = repository.get_analysis_recovery(configuration.configuration_id)
            if recovery is not None:
                current = repository.get_analysis_draft(configuration.configuration_id)
                if recovery.base_generation > current.generation:
                    raise StudyModelError(
                        "recovery has a future configuration generation"
                    )
                if recovery.configuration is not None and (
                    recovery.configuration.study_id != repository.study.study_id
                    or recovery.configuration.kind is not configuration.kind
                    or repository.get_model_revision(
                        recovery.configuration.model_revision_id
                    )
                    is None
                ):
                    raise StudyModelError(
                        "analysis recovery has invalid identity or model"
                    )
            before = None
            while versions := repository.analysis_versions(
                configuration.configuration_id, before=before
            ):
                for version in versions:
                    if (
                        repository.get_analysis_version_metadata(version.version_id)
                        is None
                    ):
                        raise StudyModelError("analysis version has no label metadata")
                    document = service.load_version(repository.root, version.version_id)
                    for dataset_id in document.resolved.dataset_revision_ids:
                        if repository.get_dataset_revision(dataset_id) is None:
                            raise StudyModelError(
                                "analysis version references a missing dataset"
                            )
                    if document.configuration.kind is AnalysisKind.POSTERIOR_PREDICTIVE:
                        _verify_version_posterior(repository.root, document)
                last = versions[-1]
                before = (last.created_at, last.version_id)
            generation = 0
            while events := repository.analysis_restore_events(
                configuration.configuration_id, after_generation=generation
            ):
                for event in events:
                    AnalysisRestoreService().verify_event(repository, event)
                generation = events[-1].generation
            generation = 0
            while combined := repository.scenario_restore_events(
                configuration.configuration_id, after_generation=generation
            ):
                generation = combined[-1].generation
        except (
            OSError,
            ValueError,
            sqlite3.Error,
            StudyRepositoryError,
            ArtifactPublicationError,
        ) as error:
            errors.append(f"Analysis {configuration.configuration_id}: {error}")


def _verify_version_posterior(root: Path, document: AnalysisVersionDocument) -> None:
    values = {item.name: item.value for item in document.configuration.values}
    captured = {item.name: item.value for item in document.resolved.values}
    study_id = values.get("source_study_id")
    run_id = values.get("source_run_id")
    artifact_id = values.get("source_artifact_id")
    if (
        (study_id is not None and not isinstance(study_id, str))
        or not isinstance(run_id, str)
        or not isinstance(artifact_id, str)
        or study_id != captured.get("source_study_id")
        or run_id != captured.get("source_run_id")
        or artifact_id != captured.get("source_artifact_id")
    ):
        raise StudyModelError("analysis version has inconsistent posterior bindings")
    source_root = (
        root if study_id is None else posterior_source_directory(root, study_id)
    )
    with (
        tempfile.TemporaryDirectory(prefix="kinedym-verify-posterior-") as scratch,
        StudyRepository.open(
            source_root, records_root=_snapshot_records(source_root, scratch)
        ) as source,
    ):
        run = source.get_run(run_id)
        artifact = source.get_artifact(artifact_id)
        configuration = (
            None if run is None else source.get_configuration(run.configuration_id)
        )
        if (
            run is None
            or run.state is not RunState.COMPLETED
            or (study_id is not None and source.study.study_id != study_id)
            or configuration is None
            or configuration.kind is not AnalysisKind.ESTIMATION
            or artifact is None
            or artifact.run_id != run_id
            or artifact.role != "posterior-samples"
        ):
            raise StudyModelError("analysis version references a missing posterior")
        ArtifactPublicationService(source).verify_published(run_id)


def _verify_model_restores(
    repository: StudyRepository, model_ids: set[str], errors: list[str]
) -> None:
    for model_id in model_ids:
        generation = 0
        try:
            while events := repository.model_restore_events(
                model_id, after_generation=generation
            ):
                for event in events:
                    draft = repository.get_model_draft(model_id)
                    source = repository.get_model_revision(event.source_revision_id)
                    target = repository.model_identity_for_revision(
                        event.target_revision_id
                    )
                    if (
                        target.model_id != model_id
                        or source is None
                        or source.sha256 != event.source_sha256
                        or draft is None
                        or draft.generation < event.generation
                    ):
                        raise StudyModelError(
                            "restore event has inconsistent model lineage"
                        )
                    if draft.generation == event.generation and (
                        draft.text is None
                        or sha256_bytes(draft.text.encode("utf-8"))
                        != event.source_sha256
                    ):
                        raise StudyModelError(
                            "restore event differs from its current draft"
                        )
                    if event.source_run_id is not None:
                        run = repository.get_run(event.source_run_id)
                        if run is None or run.state is not RunState.COMPLETED:
                            raise StudyModelError("restore source Run is not completed")
                        path = (
                            repository.root
                            / "runs"
                            / run.run_id
                            / "inputs"
                            / "manifest.json"
                        )
                        manifest = RunInputManifest.from_json(
                            _read_json_bytes(path.read_bytes())
                        )
                        if not any(
                            item.role is InputRole.MODEL_SOURCE
                            and item.revision_id == event.source_revision_id
                            and item.sha256 == event.source_sha256
                            for item in manifest.files
                        ):
                            raise StudyModelError(
                                "restore origin differs from its source Run"
                            )
                generation = events[-1].generation
        except (OSError, ValueError, StudyRepositoryError, StudyArchiveError) as error:
            errors.append(f"model {model_id} restore history: {error}")


def related_studies(root: str | Path) -> tuple[Path, ...]:
    """Return a Study and the related Studies stored alongside it."""
    path = Path(root)
    directory = path / "related-studies"
    companions = (
        tuple(sorted(child for child in directory.iterdir() if child.is_dir()))
        if directory.is_dir()
        else ()
    )
    return (path, *companions)


def study_archive_output_path(path: str | Path) -> Path:
    """Resolve an export name to a canonical Study archive filename."""
    output = Path(path)
    if output.name.casefold().endswith(STUDY_ARCHIVE_SUFFIX):
        return output
    if output.suffix.casefold() == ".kstudy":
        return output.with_name(f"{output.name}.zip")
    if output.name and not output.suffix:
        return output.with_name(f"{output.name}{STUDY_ARCHIVE_SUFFIX}")
    raise StudyArchiveError(
        f"Study archive filename must end in {STUDY_ARCHIVE_SUFFIX}"
    )


def study_import_destination(path: str | Path) -> Path:
    """Resolve the destination name for a Study imported through a user interface."""
    destination = Path(path)
    if destination.suffix.casefold() == ".kstudy":
        return destination
    if destination.name and not destination.suffix:
        return destination.with_name(f"{destination.name}.kstudy")
    raise StudyArchiveError("Imported Study directory name must end in .kstudy")


def _study_archive_path(path: str | Path) -> Path:
    archive = Path(path)
    if not archive.name.casefold().endswith(STUDY_ARCHIVE_SUFFIX):
        raise StudyArchiveError(
            f"Study archive filename must end in {STUDY_ARCHIVE_SUFFIX}"
        )
    return archive.resolve()


def export_study_archive(
    repository: StudyRepository, archive_path: str | Path
) -> StudyArchiveManifest:
    """Export a verified SQLite snapshot and owned files as a deterministic ZIP."""
    archive = _study_archive_path(archive_path)
    if archive.exists():
        raise StudyArchiveError(f"archive destination already exists: {archive}")
    with tempfile.TemporaryDirectory(prefix="kinedym-study-export-") as temporary:
        snapshot_root = Path(temporary) / "snapshot.kstudy"
        copied = repository.copy_to(snapshot_root)
        copied.close()
        # Closing the last WAL connection can leave sidecars on disk. Convert
        # the private backup to a single database file before verifying it.
        with _closing(sqlite3.connect(snapshot_root / DATABASE_NAME)) as connection:
            mode = connection.execute("PRAGMA journal_mode = DELETE").fetchone()
            if mode != ("delete",):
                raise StudyArchiveError(
                    "could not finalize the Study database snapshot"
                )
        staging = snapshot_root / ".staging"
        if staging.exists() and any(staging.iterdir()):
            raise StudyArchiveError("cannot export a Study with staged Run files")
        verification = verify_study(snapshot_root)
        if not verification.ok:
            raise StudyArchiveError(
                f"Study verification failed: {'; '.join(verification.errors)}"
            )
        files = _collect_archive_files(snapshot_root)
        manifest = StudyArchiveManifest(
            study_id=repository.study.study_id,
            files=files,
            root_sha256=_archive_root(files),
        )
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary_archive = archive.with_name(f".{archive.name}.partial")
        try:
            with zipfile.ZipFile(
                temporary_archive,
                "x",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            ) as output:
                _write_zip_member(
                    output,
                    STUDY_ARCHIVE_MANIFEST,
                    canonical_json_bytes(manifest.to_json()) + b"\n",
                )
                for record in files:
                    _write_zip_member_streamed(
                        output, record.path, snapshot_root / record.path
                    )
            os.replace(temporary_archive, archive)
        except (OSError, zipfile.BadZipFile):
            temporary_archive.unlink(missing_ok=True)
            raise
        return manifest


def import_study_archive(
    archive_path: str | Path,
    destination: str | Path,
    *,
    max_files: int = DEFAULT_MAX_ARCHIVE_FILES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> StudyRepository:
    """Verify and extract a Study archive, publishing only the complete directory."""
    archive = _study_archive_path(archive_path)
    target = Path(destination).resolve()
    _require_new_destination(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        with zipfile.ZipFile(archive) as source:
            members = _validated_members(
                source,
                max_files=max_files,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
            member_by_name = {member.filename: member for member in members}
            if STUDY_ARCHIVE_MANIFEST not in member_by_name:
                raise StudyArchiveError(f"{STUDY_ARCHIVE_MANIFEST} is missing")
            manifest = StudyArchiveManifest.from_json(
                _read_json_bytes(source.read(STUDY_ARCHIVE_MANIFEST))
            )
            expected = {record.path: record for record in manifest.files}
            actual = set(member_by_name) - {STUDY_ARCHIVE_MANIFEST}
            if actual != set(expected):
                raise StudyArchiveError(_set_difference(expected.keys(), actual))
            for path, record in expected.items():
                _extract_verified(source, member_by_name[path], temporary, record)
        for companion in related_studies(temporary)[1:]:
            checked = verify_study(companion)
            if not checked.ok:
                raise StudyArchiveError(
                    "companion Study verification failed: " + "; ".join(checked.errors)
                )
        verification = verify_study(temporary)
        if not verification.ok:
            raise StudyArchiveError(
                f"imported Study verification failed: {'; '.join(verification.errors)}"
            )
        with StudyRepository.open(temporary) as repository:
            if repository.study.study_id != manifest.study_id:
                raise StudyArchiveError("archive Study ID does not match study.json")
        os.replace(temporary, target)
        return StudyRepository.open(target)
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        zipfile.BadZipFile,
        StudyArchiveError,
        StudyRepositoryError,
    ):
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def import_result_bundle(
    archive_path: str | Path,
    destination: str | Path,
    *,
    max_files: int = DEFAULT_MAX_ARCHIVE_FILES,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> BundleManifest:
    """Safely extract an existing verified `.kresult.zip` into a fresh directory."""
    archive = Path(archive_path).resolve()
    target = Path(destination).resolve()
    _require_new_destination(target)
    # Enforce declared member quotas before verification decompresses anything.
    try:
        with zipfile.ZipFile(archive) as source:
            _validated_members(
                source,
                max_files=max_files,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
    except (OSError, zipfile.BadZipFile) as error:
        raise StudyArchiveError(
            f"result bundle verification failed: {error}"
        ) from error
    verification = verify_bundle(archive)
    if not verification.ok or verification.manifest is None:
        raise StudyArchiveError(
            f"result bundle verification failed: {'; '.join(verification.errors)}"
        )
    manifest = verification.manifest
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        with zipfile.ZipFile(archive) as source:
            members = _validated_members(
                source,
                max_files=max_files,
                max_uncompressed_bytes=max_uncompressed_bytes,
            )
            expected = {record.path: record for record in manifest.artifacts}
            for member in members:
                if member.filename == "manifest.json":
                    _extract_member(source, member, temporary / member.filename)
                    continue
                record = expected.get(member.filename)
                if record is None:
                    raise StudyArchiveError(
                        f"unlisted result bundle member: {member.filename}"
                    )
                destination_path = temporary / member.filename
                _extract_member(source, member, destination_path)
                if (
                    destination_path.stat().st_size != record.bytes
                    or sha256_file(destination_path) != record.sha256
                ):
                    raise StudyArchiveError(
                        f"result bundle member changed: {member.filename}"
                    )
        os.replace(temporary, target)
        return manifest
    except (OSError, ValueError, zipfile.BadZipFile, BundleError, StudyArchiveError):
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _verify_registered_file(
    root: Path,
    relative: str,
    expected_size: int,
    expected_hash: str,
    errors: list[str],
) -> None:
    path = root / relative
    if path.is_symlink() or not path.is_file():
        errors.append(f"registered file is missing or unsafe: {relative}")
        return
    if path.stat().st_size != expected_size:
        errors.append(f"registered file size mismatch: {relative}")
    if sha256_file(path) != expected_hash:
        errors.append(f"registered file hash mismatch: {relative}")


def _report_orphan_run_directories(
    root: Path, run_ids: set[str], errors: list[str]
) -> None:
    if not root.is_dir():
        return
    for path in root.iterdir():
        if path.is_dir() and path.name not in run_ids:
            errors.append(f"orphan Run directory: {path.relative_to(root.parent)}")


def _collect_archive_files(root: Path) -> tuple[StudyArchiveFile, ...]:
    records: list[StudyArchiveFile] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise StudyArchiveError(f"refusing to archive symlink: {path}")
        if not path.is_file():
            continue
        relative = _safe_path(path.relative_to(root).as_posix())
        records.append(
            StudyArchiveFile(relative, path.stat().st_size, sha256_file(path))
        )
    return tuple(records)


def _archive_root(files: Sequence[StudyArchiveFile]) -> str:
    payload = [record.to_json() for record in sorted(files, key=lambda item: item.path)]
    return sha256_bytes(canonical_json_bytes(payload))


def _validated_members(
    source: zipfile.ZipFile, *, max_files: int, max_uncompressed_bytes: int
) -> tuple[zipfile.ZipInfo, ...]:
    members = tuple(source.infolist())
    if len(members) > max_files:
        raise StudyArchiveError("archive contains too many members")
    names = [_safe_path(member.filename) for member in members]
    if len(names) != len(set(names)):
        raise StudyArchiveError("archive contains duplicate paths")
    total = 0
    for member in members:
        if member.is_dir():
            raise StudyArchiveError(
                f"archive contains explicit directory: {member.filename}"
            )
        if member.flag_bits & 1:
            raise StudyArchiveError(f"archive member is encrypted: {member.filename}")
        mode = member.external_attr >> 16
        kind = stat.S_IFMT(mode)
        if member.create_system == 3 and mode and kind not in {0, stat.S_IFREG}:
            raise StudyArchiveError(
                f"archive member is not a regular file: {member.filename}"
            )
        total += member.file_size
        if total > max_uncompressed_bytes:
            raise StudyArchiveError("archive exceeds uncompressed size limit")
    return members


def _extract_verified(
    source: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    root: Path,
    record: StudyArchiveFile,
) -> None:
    destination = root / record.path
    _extract_member(source, member, destination)
    if (
        destination.stat().st_size != record.byte_count
        or sha256_file(destination) != record.sha256
    ):
        raise StudyArchiveError(f"archive member changed: {record.path}")


def _extract_member(
    source: zipfile.ZipFile, member: zipfile.ZipInfo, destination: Path
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open(member) as input_handle, destination.open("xb") as output_handle:
        shutil.copyfileobj(input_handle, output_handle, length=1024 * 1024)


def _write_zip_member(output: zipfile.ZipFile, path: str, content: bytes) -> None:
    info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    output.writestr(info, content)


def _write_zip_member_streamed(
    output: zipfile.ZipFile, arcname: str, source: Path
) -> None:
    """Add a regular file to a ZIP archive without loading it into memory.

    ``force_zip64=True`` is used because the final size is not known until the
    file has been compressed, so the ZIP64 extra field is written up front.
    This makes the archive safe for files larger than 4 GiB.
    """
    info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    with (
        source.open("rb") as source_handle,
        output.open(info, "w", force_zip64=True) as destination_handle,
    ):
        shutil.copyfileobj(source_handle, destination_handle, length=1024 * 1024)


def _require_new_destination(path: Path) -> None:
    if path.exists():
        raise StudyArchiveError(f"import destination already exists: {path}")


def _safe_path(value: str) -> str:
    if "\\" in value:
        raise StudyArchiveError(f"unsafe archive path {value!r}")
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or "." in path.parts
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise StudyArchiveError(f"unsafe archive path {value!r}")
    return value


def _set_difference(expected: Iterable[str], actual: set[str]) -> str:
    expected_set = set(expected)
    missing = sorted(expected_set - actual)
    extra = sorted(actual - expected_set)
    details: list[str] = []
    if missing:
        details.append(f"missing: {', '.join(missing)}")
    if extra:
        details.append(f"unlisted: {', '.join(extra)}")
    return f"archive file set differs ({'; '.join(details)})"


def _read_json_bytes(content: bytes) -> Mapping[str, object]:
    value: object = json.loads(content)
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyArchiveError("archive manifest must be a JSON object")
    return value


def _fields(payload: Mapping[str, object], required: set[str], context: str) -> None:
    actual = set(payload)
    if actual != required:
        missing = sorted(required - actual)
        unknown = sorted(actual - required)
        details: list[str] = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown: {', '.join(unknown)}")
        raise StudyArchiveError(f"{context} fields differ ({'; '.join(details)})")


def _array(payload: Mapping[str, object], key: str, context: str) -> Sequence[object]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyArchiveError(f"{context}.{key} must be an array")
    return value


def _string(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise StudyArchiveError(f"{context}.{key} must be a non-empty string")
    return value


__all__ = [
    "DEFAULT_MAX_ARCHIVE_FILES",
    "DEFAULT_MAX_UNCOMPRESSED_BYTES",
    "STUDY_ARCHIVE_MANIFEST",
    "STUDY_ARCHIVE_SCHEMA",
    "STUDY_ARCHIVE_SUFFIX",
    "StudyArchiveError",
    "StudyArchiveFile",
    "StudyArchiveManifest",
    "StudyVerification",
    "export_study_archive",
    "import_result_bundle",
    "import_study_archive",
    "related_studies",
    "study_archive_output_path",
    "study_import_destination",
    "verify_study",
]
