"""Verified settings-only restore into scenario recovery, with immutable origins."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from difflib import unified_diff
from pathlib import Path
from uuid import uuid4

from kinedym.analysis_editor import AnalysisEditorService
from kinedym.model_editor import ModelEditorService
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.run_detail import IntegrityState, RunDetailService
from kinedym.scenario_configuration import (
    ScenarioConfigurationService,
    has_complete_scenario_settings,
    resolved_scenario_values,
)
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    AnalysisRecovery,
    AnalysisRestoreEvent,
    ConfigurationValue,
)
from kinedym.study_repository import (
    DraftConflictError,
    StudyRepository,
    StudyRepositoryError,
)
from kinedym.study_snapshot import ResolvedExecutionConfiguration


@dataclass(frozen=True, slots=True)
class AnalysisWorkingState:
    saved: AnalysisConfiguration
    configuration_generation: int
    recovery_generation: int
    values: tuple[ConfigurationValue, ...]
    has_recovery: bool


@dataclass(frozen=True, slots=True)
class AnalysisRestorePreview:
    study_id: str
    configuration: AnalysisConfiguration
    configuration_generation: int
    recovery_generation: int
    source_version_id: str | None
    source_run_id: str | None
    source_sha256: str
    current_values: tuple[ConfigurationValue, ...]
    settings_diff: str
    replaces_draft: bool
    source_text: str | None
    validation_error: str | None


@dataclass(frozen=True, slots=True)
class AnalysisRestoreResult:
    recovery: AnalysisRecovery
    event: AnalysisRestoreEvent
    validation_error: str | None


class AnalysisRestoreService:
    """Copy solver settings while retaining the target analysis and model binding.

    An optional source buffer validates the mix that a caller is editing. It is
    never saved or restored here. Callers must compare that buffer again before
    applying a preview; execution always validates its actual source separately.
    """

    def preview_version(
        self,
        root: str | Path,
        source_version_id: str,
        configuration_id: str,
        *,
        source_text: str | None = None,
    ) -> AnalysisRestorePreview:
        with StudyRepository.open(root) as repository:
            return self.preview_in_repository(
                repository, source_version_id, None, configuration_id, source_text
            )

    def preview_run(
        self,
        root: str | Path,
        source_run_id: str,
        configuration_id: str,
        *,
        source_text: str | None = None,
    ) -> AnalysisRestorePreview:
        with StudyRepository.open(root) as repository:
            return self.preview_in_repository(
                repository, None, source_run_id, configuration_id, source_text
            )

    def apply(
        self,
        root: str | Path,
        preview: AnalysisRestorePreview,
        *,
        replace_current: bool = False,
    ) -> AnalysisRestoreResult:
        with StudyRepository.open(root) as repository, repository.transaction():
            return self.apply_in_repository(
                repository, preview, replace_current=replace_current
            )

    def apply_in_repository(
        self,
        repository: StudyRepository,
        preview: AnalysisRestorePreview,
        *,
        replace_current: bool = False,
    ) -> AnalysisRestoreResult:
        """Recheck and apply inside the caller's active transaction."""
        repository.require_transaction()
        fresh = self.preview_in_repository(
            repository,
            preview.source_version_id,
            preview.source_run_id,
            preview.configuration.configuration_id,
            preview.source_text,
        )
        if fresh != preview:
            raise DraftConflictError("restore preview changed; preview again")
        if preview.replaces_draft and not replace_current:
            raise StudyRepositoryError(
                "restore replaces recovery settings; explicit replacement required"
            )
        return self.commit_preview(repository, fresh)

    @staticmethod
    def commit_preview(
        repository: StudyRepository,
        preview: AnalysisRestorePreview,
    ) -> AnalysisRestoreResult:
        """Write an approved preview rechecked by this transaction's owner."""
        repository.require_transaction()
        recovery = repository.save_analysis_recovery(
            preview.configuration.configuration_id,
            preview.configuration,
            expected_generation=preview.recovery_generation,
            expected_configuration_generation=preview.configuration_generation,
        )
        event = AnalysisRestoreEvent(
            str(uuid4()),
            preview.configuration,
            recovery.base_generation,
            recovery.generation,
            preview.source_version_id,
            preview.source_run_id,
            preview.source_sha256,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        repository.add_analysis_restore_event(event)
        return AnalysisRestoreResult(recovery, event, preview.validation_error)

    def verify_event(
        self, repository: StudyRepository, event: AnalysisRestoreEvent
    ) -> None:
        """Verify historical origin independently of today's mutable recovery."""
        resolved = self.source_configuration(
            repository, event.source_version_id, event.source_run_id
        )
        saved = repository.get_analysis_draft(event.configuration.configuration_id)
        recovery = repository.get_analysis_recovery(
            event.configuration.configuration_id
        )
        if (
            event.configuration.study_id != repository.study.study_id
            or event.configuration.kind is not AnalysisKind.SCENARIO
            or event.base_generation > saved.generation
            or recovery is None
            or event.generation > recovery.generation
            or repository.get_model_revision(event.configuration.model_revision_id)
            is None
            or event.source_sha256 != _resolved_digest(resolved)
            or _ordered_values(event.configuration.values)
            != _ordered_values(resolved.values)
        ):
            raise StudyRepositoryError("analysis restore origin is inconsistent")

    @staticmethod
    def source_configuration(
        repository: StudyRepository,
        version_id: str | None,
        run_id: str | None,
    ) -> ResolvedExecutionConfiguration:
        if (version_id is None) == (run_id is None):
            raise StudyRepositoryError("restore requires exactly one version or Run")
        if version_id is not None:
            resolved = (
                AnalysisEditorService()
                .load_version(repository.root, version_id)
                .resolved
            )
        elif run_id is not None:
            detail = RunDetailService().load(repository.root, run_id)
            if (
                detail.integrity is not IntegrityState.VERIFIED
                or detail.resolved_configuration is None
            ):
                raise StudyRepositoryError("restore requires a verified completed Run")
            resolved = detail.resolved_configuration
        else:
            raise StudyRepositoryError("missing restore source")
        if resolved.task.kind is not AnalysisKind.SCENARIO:
            raise StudyRepositoryError("settings restore currently supports scenarios")
        # Dataset/posterior bindings require their own component restore contract.
        if resolved.dataset_revision_ids:
            raise StudyRepositoryError(
                "scenario settings restore cannot copy data bindings"
            )
        _ordered_values(resolved.values)
        return resolved

    @staticmethod
    def working_state(
        repository: StudyRepository,
        configuration_id: str,
    ) -> AnalysisWorkingState:
        """Read current settings and tokens independently of a historical source."""
        draft = repository.get_analysis_draft(configuration_id)
        saved = draft.configuration
        if saved.kind is not AnalysisKind.SCENARIO:
            raise StudyRepositoryError("restore target must be a scenario")
        recovery = repository.get_analysis_recovery(configuration_id)
        current = saved
        if recovery is not None and recovery.configuration is not None:
            if (
                recovery.base_generation != draft.generation
                or recovery.configuration.model_revision_id != saved.model_revision_id
                or recovery.configuration.kind is not saved.kind
            ):
                raise DraftConflictError("target recovery is stale; resolve it first")
            current = recovery.configuration
        current_values = current.values
        # Invalid recovery can still be explicitly replaced by valid values.
        with suppress(StudyRepositoryError):
            current_values = resolved_scenario_values(current_values)
        return AnalysisWorkingState(
            saved,
            draft.generation,
            0 if recovery is None else recovery.generation,
            current_values,
            recovery is not None and recovery.configuration is not None,
        )

    def preview_in_repository(
        self,
        repository: StudyRepository,
        version_id: str | None,
        run_id: str | None,
        configuration_id: str,
        source_text: str | None,
    ) -> AnalysisRestorePreview:
        resolved = self.source_configuration(repository, version_id, run_id)
        working = self.working_state(repository, configuration_id)
        saved = working.saved
        values = _ordered_values(resolved.values)
        updated = replace(saved, values=values)
        validation_error = None
        try:
            # Resolve against the retained model, using the same compiler and
            # solver checks as execution. Invalid mixes remain editable recovery.
            if source_text is None:
                ModelEditorService().load_revision(
                    repository.root, saved.model_revision_id
                )
            ScenarioConfigurationService().resolve(
                repository.root,
                configuration_id,
                run_overrides=values,
                expected_generation=working.configuration_generation,
                source_text=source_text,
            )
        except DraftConflictError:
            raise
        except (OSError, ValueError, StudyRepositoryError) as error:
            validation_error = str(error)
        diff = "".join(
            unified_diff(
                _settings_text(working.values).splitlines(keepends=True),
                _settings_text(values).splitlines(keepends=True),
                fromfile="current settings draft",
                tofile="historical settings",
            )
        )
        return AnalysisRestorePreview(
            repository.study.study_id,
            updated,
            working.configuration_generation,
            working.recovery_generation,
            version_id,
            run_id,
            _resolved_digest(resolved),
            working.values,
            diff,
            working.has_recovery
            and _settings_text(working.values) != _settings_text(values),
            source_text,
            validation_error,
        )


def _ordered_values(
    values: tuple[ConfigurationValue, ...],
) -> tuple[ConfigurationValue, ...]:
    if not has_complete_scenario_settings(values):
        raise StudyRepositoryError("restore source has incomplete scenario settings")
    return resolved_scenario_values(values)


def _resolved_digest(resolved: ResolvedExecutionConfiguration) -> str:
    return sha256_bytes(canonical_json_bytes(resolved.to_json()))


def _settings_text(values: tuple[ConfigurationValue, ...]) -> str:
    return (
        "\n".join(
            canonical_json_bytes(item.to_json()).decode("utf-8")
            for item in sorted(values, key=lambda item: item.name)
        )
        + "\n"
    )
