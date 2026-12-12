"""Verified model-only restore previews and atomic working-draft replacement."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import unified_diff
from pathlib import Path
from uuid import uuid4

from kinedym.model_editor import ModelEditorService, ValidationResult
from kinedym.result_bundle import sha256_bytes
from kinedym.run_detail import IntegrityState, RunDetailService
from kinedym.study_models import ModelDraft, ModelRestoreEvent
from kinedym.study_repository import (
    DraftConflictError,
    StudyRepository,
    StudyRepositoryError,
)
from kinedym.study_snapshot import InputRole


@dataclass(frozen=True, slots=True)
class ModelWorkingState:
    model_id: str
    revision_id: str
    generation: int
    text: str
    has_recovery: bool


@dataclass(frozen=True, slots=True)
class ModelRestorePreview:
    study_id: str
    model_id: str
    target_revision_id: str
    expected_generation: int
    source_revision_id: str
    source_run_id: str | None
    source_sha256: str
    current_text: str
    source_text: str
    source_diff: str
    replaces_draft: bool
    validation: ValidationResult


@dataclass(frozen=True, slots=True)
class ModelRestoreResult:
    draft: ModelDraft
    event: ModelRestoreEvent
    validation: ValidationResult


class ModelRestoreService:
    """Copy historical source into recovery state without changing history."""

    def preview_revision(
        self,
        study_root: str | Path,
        source_revision_id: str,
        target_revision_id: str,
    ) -> ModelRestorePreview:
        with StudyRepository.open(study_root) as repository:
            return self.preview_in_repository(
                repository, source_revision_id, None, target_revision_id
            )

    def preview_run(
        self,
        study_root: str | Path,
        source_run_id: str,
        target_revision_id: str,
    ) -> ModelRestorePreview:
        with StudyRepository.open(study_root) as repository:
            return self.preview_in_repository(
                repository, None, source_run_id, target_revision_id
            )

    def apply(
        self,
        study_root: str | Path,
        preview: ModelRestorePreview,
        *,
        replace_current: bool = False,
    ) -> ModelRestoreResult:
        with (
            StudyRepository.open(study_root) as repository,
            repository.transaction(),
        ):
            return self.apply_in_repository(
                repository, preview, replace_current=replace_current
            )

    def apply_in_repository(
        self,
        repository: StudyRepository,
        preview: ModelRestorePreview,
        *,
        replace_current: bool = False,
    ) -> ModelRestoreResult:
        """Recheck and apply inside the caller's active transaction."""
        repository.require_transaction()
        if preview.study_id != repository.study.study_id:
            raise StudyRepositoryError("restore preview belongs to another project")
        fresh = self.preview_in_repository(
            repository,
            preview.source_revision_id if preview.source_run_id is None else None,
            preview.source_run_id,
            preview.target_revision_id,
        )
        if fresh != preview:
            raise DraftConflictError(
                "restore preview changed; preview again before applying"
            )
        if preview.replaces_draft and not replace_current:
            raise StudyRepositoryError(
                "restore replaces an existing draft; explicit replacement is required"
            )
        return self.commit_preview(repository, fresh)

    @staticmethod
    def commit_preview(
        repository: StudyRepository,
        preview: ModelRestorePreview,
    ) -> ModelRestoreResult:
        """Write after the transaction owner regenerates the approved preview.

        Composition need not repeat compiler work after checking all components.
        Repository writes still enforce the draft token and source digest.
        """
        repository.require_transaction()
        draft = repository.save_model_draft(
            preview.model_id,
            preview.target_revision_id,
            preview.source_text,
            expected_generation=preview.expected_generation,
        )
        event = ModelRestoreEvent(
            str(uuid4()),
            preview.model_id,
            draft.generation,
            preview.target_revision_id,
            preview.source_revision_id,
            preview.source_run_id,
            preview.source_sha256,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        repository.add_model_restore_event(event)
        return ModelRestoreResult(draft, event, preview.validation)

    @staticmethod
    def working_state(
        repository: StudyRepository,
        target_revision_id: str,
    ) -> ModelWorkingState:
        """Read current recovery and its token without compiling historical input."""
        identity = repository.model_identity_for_revision(target_revision_id)
        draft = repository.get_model_draft(identity.model_id)
        target_id = target_revision_id if draft is None else draft.base_revision_id
        generation = 0 if draft is None else draft.generation
        current = (
            _revision_text(repository, target_id)
            if draft is None or draft.text is None
            else draft.text
        )
        return ModelWorkingState(
            identity.model_id,
            target_id,
            generation,
            current,
            draft is not None and draft.text is not None,
        )

    @staticmethod
    def preview_in_repository(
        repository: StudyRepository,
        source_revision_id: str | None,
        source_run_id: str | None,
        target_revision_id: str,
    ) -> ModelRestorePreview:
        working = ModelRestoreService.working_state(repository, target_revision_id)
        if source_run_id is not None:
            detail = RunDetailService().load(repository.root, source_run_id)
            if (
                detail.integrity is not IntegrityState.VERIFIED
                or detail.input_manifest is None
            ):
                raise StudyRepositoryError("restore requires a verified completed Run")
            captured = next(
                item
                for item in detail.input_manifest.files
                if item.role is InputRole.MODEL_SOURCE
            )
            if captured.revision_id is None:
                raise StudyRepositoryError("Run model source has no revision identity")
            source_revision_id = captured.revision_id
            text = _read_verified(
                repository.root,
                captured.snapshot_path,
                captured.sha256,
                captured.byte_count,
            )
        elif source_revision_id is not None:
            text = _revision_text(repository, source_revision_id)
        else:
            raise StudyRepositoryError("restore source must identify a version or Run")
        revision = repository.get_model_revision(source_revision_id)
        if revision is None or sha256_bytes(text.encode("utf-8")) != revision.sha256:
            raise StudyRepositoryError(
                "restore source differs from its registered revision"
            )
        validation = ModelEditorService().validate(revision.source_path, text)
        diff = "".join(
            unified_diff(
                working.text.splitlines(keepends=True),
                text.splitlines(keepends=True),
                fromfile="current draft",
                tofile="historical source",
            )
        )
        return ModelRestorePreview(
            repository.study.study_id,
            working.model_id,
            working.revision_id,
            working.generation,
            source_revision_id,
            source_run_id,
            revision.sha256,
            working.text,
            text,
            diff,
            working.has_recovery and working.text != text,
            validation,
        )


def _revision_text(repository: StudyRepository, revision_id: str) -> str:
    revision = repository.get_model_revision(revision_id)
    if revision is None:
        raise StudyRepositoryError(f"unknown model revision {revision_id}")
    return _read_verified(
        repository.root, revision.source_path, revision.sha256, revision.byte_count
    )


def _read_verified(root: Path, relative: str, digest: str, byte_count: int) -> str:
    path = root / relative
    if path.is_symlink() or any(
        (root / parent).is_symlink() for parent in Path(relative).parents
    ):
        raise StudyRepositoryError("restore source must not use symlinks")
    data = path.read_bytes()
    if len(data) != byte_count or sha256_bytes(data) != digest:
        raise StudyRepositoryError("restore source checksum mismatch")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise StudyRepositoryError("restore source must be UTF-8") from error
