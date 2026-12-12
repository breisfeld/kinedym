"""Project-local shared model library: publish, version, and reuse models.

A library model is a project-level named object with an editable draft pointer
and immutable published versions.  Each version points to an existing
``ModelRevision``; the model source bytes are copied to a library path so the
version survives changes to the originating Study.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym._filesystem import sync_directory
from kinedym.analysis_kind import derive_analysis_kind
from kinedym.model_editor import ModelEditorService
from kinedym.result_bundle import sha256_bytes
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    LibraryModel,
    LibraryVersion,
    ModelRevision,
    ModelUserMetadata,
    Study,
)
from kinedym.study_repository import StudyRepository


class ModelLibraryError(RuntimeError):
    """A library operation is invalid or the requested model is unavailable."""


@dataclass(frozen=True, slots=True)
class CreatedStudyFromLibrary:
    """Result of materialising a new Study from a published library version."""

    study_id: str
    model_revision_id: str
    configuration_id: str


class ModelLibraryService:
    """Manage project-local library models without depending on Qt."""

    def __init__(self, editor_service: ModelEditorService | None = None) -> None:
        self._editor_service = editor_service or ModelEditorService()

    def create_library_model(
        self,
        root: str | Path,
        name: str,
        draft_revision_id: str | None = None,
        notes: str | None = None,
    ) -> LibraryModel:
        """Create a new empty or draft-backed library model."""
        clean_name = name.strip()
        if not clean_name:
            raise ModelLibraryError("library model name must not be empty")
        clean_notes = None if notes is None else notes.strip() or None
        with StudyRepository.open(root) as repository:
            if draft_revision_id is not None:
                revision = repository.get_model_revision(draft_revision_id)
                if revision is None:
                    raise ModelLibraryError(
                        f"unknown draft revision {draft_revision_id}"
                    )
            model = LibraryModel(
                str(uuid4()),
                repository.study.study_id,
                clean_name,
                draft_revision_id,
                datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                clean_notes,
            )
            repository.add_library_model(model)
        return model

    def update_library_model(
        self,
        root: str | Path,
        model_id: str,
        name: str | None = None,
        notes: str | None = None,
        draft_revision_id: str | None = None,
    ) -> LibraryModel:
        """Update mutable library model metadata."""
        with StudyRepository.open(root) as repository:
            current = repository.get_library_model(model_id)
            if current is None:
                raise ModelLibraryError(f"unknown library model {model_id}")
            if draft_revision_id is not None:
                revision = repository.get_model_revision(draft_revision_id)
                if revision is None:
                    raise ModelLibraryError(
                        f"unknown draft revision {draft_revision_id}"
                    )
            updated = LibraryModel(
                current.model_id,
                current.study_id,
                name.strip() if name is not None else current.name,
                draft_revision_id
                if draft_revision_id is not None
                else current.draft_revision_id,
                current.created_at,
                _clean_notes(notes) if notes is not None else current.notes,
            )
            repository.update_library_model(updated)
        return updated

    def publish_version(
        self,
        root: str | Path,
        model_id: str,
        revision_id: str,
        name: str | None = None,
        notes: str | None = None,
    ) -> LibraryVersion:
        """Publish an immutable version of a library model."""
        clean_name = None if name is None else name.strip() or None
        clean_notes = None if notes is None else notes.strip() or None
        with StudyRepository.open(root) as repository:
            model = repository.get_library_model(model_id)
            if model is None:
                raise ModelLibraryError(f"unknown library model {model_id}")
            revision = repository.get_model_revision(revision_id)
            if revision is None:
                raise ModelLibraryError(f"unknown model revision {revision_id}")
            library_revision = self._copy_revision_to_library(repository.root, revision)
            version = LibraryVersion(
                str(uuid4()),
                model_id,
                library_revision.revision_id,
                datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                clean_name,
                clean_notes,
            )
            repository.add_library_version(version)
        return version

    def list_library_models(
        self, root: str | Path, *, text: str = "", limit: int = 200
    ) -> tuple[LibraryModel, ...]:
        with StudyRepository.open(root) as repository:
            return repository.list_library_models(text=text, limit=limit)

    def list_library_versions(
        self, root: str | Path, model_id: str, *, text: str = "", limit: int = 200
    ) -> tuple[LibraryVersion, ...]:
        with StudyRepository.open(root) as repository:
            return repository.list_library_versions(model_id, text=text, limit=limit)

    def get_library_version(
        self, root: str | Path, version_id: str
    ) -> tuple[LibraryVersion, ModelRevision]:
        with StudyRepository.open(root) as repository:
            version = repository.get_library_version(version_id)
            if version is None:
                raise ModelLibraryError(f"unknown library version {version_id}")
            revision = repository.get_model_revision(version.revision_id)
            if revision is None:
                raise ModelLibraryError(
                    f"library version {version_id} references missing revision"
                )
            return version, revision

    def create_study_from_library_version(
        self,
        source_root: str | Path,
        version_id: str,
        destination_root: str | Path,
        name: str,
        kind: AnalysisKind | None = None,
        analysis_name: str | None = None,
    ) -> CreatedStudyFromLibrary:
        """Materialise a new Study directory from a published library version.

        The Study's fixed ``AnalysisKind`` is derived from the model source
        unless *kind* is supplied explicitly.  Raising an error when the
        source declares multiple kinds preserves the single-mode Study rule.
        """
        version, revision = self.get_library_version(source_root, version_id)
        with StudyRepository.open(source_root) as repository:
            model = repository.get_library_model(version.model_id)
            if model is None:
                raise ModelLibraryError(
                    f"library version {version_id} has no owning model"
                )
        source = Path(source_root).resolve()
        destination = Path(destination_root).resolve()
        if destination == source:
            raise ModelLibraryError(
                "destination Study directory must differ from the source project"
            )
        if destination.exists() and any(destination.iterdir()):
            raise ModelLibraryError(
                f"destination Study directory is not empty: {destination}"
            )
        document = self._editor_service.load_revision(source, revision.revision_id)
        data = document.text.encode("utf-8")
        digest = sha256_bytes(data)
        if digest != revision.sha256:
            raise ModelLibraryError("library revision text does not match its digest")

        derived_kind = kind or derive_analysis_kind(
            document.text, filename=document.filename
        )
        destination.mkdir(parents=True, exist_ok=True)
        try:
            with StudyRepository.create(
                destination,
                Study(str(uuid4()), name.strip(), _utc_now(), derived_kind),
            ) as repository:
                library_path = f"library/models/{revision.revision_id}/source.kdym"
                library_file = repository.root / library_path
                library_file.parent.mkdir(parents=True, exist_ok=True)
                _write_immutable(library_file, data)
                library_revision = ModelRevision(
                    revision.revision_id,
                    repository.study.study_id,
                    library_path,
                    revision.sha256,
                    revision.byte_count,
                    revision.compiler_version,
                    revision.created_at,
                )
                analysis_name_clean = (
                    analysis_name.strip()
                    if analysis_name is not None
                    else f"{model.name} {derived_kind.value}"
                )
                configuration = AnalysisConfiguration(
                    str(uuid4()),
                    repository.study.study_id,
                    analysis_name_clean,
                    derived_kind,
                    library_revision.revision_id,
                    (),
                )
                with repository.transaction():
                    repository.add_model(
                        library_revision,
                        ModelUserMetadata(
                            library_revision.revision_id,
                            model.name,
                            model.notes,
                        ),
                    )
                    repository.add_configuration(configuration)
                    repository.set_active_configuration(configuration.configuration_id)
                return CreatedStudyFromLibrary(
                    repository.study.study_id,
                    library_revision.revision_id,
                    configuration.configuration_id,
                )
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise

    def _copy_revision_to_library(
        self, root: Path, revision: ModelRevision
    ) -> ModelRevision:
        """Copy a model revision's source into the library subtree.

        The new revision keeps the same revision ID and hash so that immutable
        references remain stable, but stores the bytes under ``library/`` so
        the library version is independent of the originating Study.
        """
        source = root / revision.source_path
        data = source.read_bytes()
        if sha256_bytes(data) != revision.sha256 or len(data) != revision.byte_count:
            raise ModelLibraryError(
                f"model revision {revision.revision_id} source does not match its hash"
            )
        library_path = f"library/models/{revision.revision_id}/source.kdym"
        library_file = root / library_path
        if library_file.exists():
            existing = library_file.read_bytes()
            if sha256_bytes(existing) == revision.sha256:
                return ModelRevision(
                    revision.revision_id,
                    revision.study_id,
                    library_path,
                    revision.sha256,
                    revision.byte_count,
                    revision.compiler_version,
                    revision.created_at,
                )
            raise ModelLibraryError(
                f"library path {library_path} exists with different content"
            )
        library_file.parent.mkdir(parents=True, exist_ok=True)
        _write_immutable(library_file, data)
        return ModelRevision(
            revision.revision_id,
            revision.study_id,
            library_path,
            revision.sha256,
            revision.byte_count,
            revision.compiler_version,
            revision.created_at,
        )


def _clean_notes(notes: str | None) -> str | None:
    return None if notes is None else notes.strip() or None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _write_immutable(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
