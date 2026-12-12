"""Atomic model-and-settings recovery restoration for existing scenarios."""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym.analysis_editor import canonical_version_document
from kinedym.analysis_restore import (
    AnalysisRestorePreview,
    AnalysisRestoreResult,
    AnalysisRestoreService,
)
from kinedym.model_restore import (
    ModelRestorePreview,
    ModelRestoreResult,
    ModelRestoreService,
)
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.scenario_configuration import ScenarioConfigurationService
from kinedym.study_models import (
    AnalysisVersion,
    AnalysisVersionMetadata,
    ModelRevision,
    ModelUserMetadata,
    ScenarioRestoreEvent,
)
from kinedym.study_objects import store_input_object
from kinedym.study_repository import (
    DraftConflictError,
    StudyRepository,
    StudyRepositoryError,
)


@dataclass(frozen=True, slots=True)
class ScenarioRestorePreview:
    model: ModelRestorePreview
    analysis: AnalysisRestorePreview


@dataclass(frozen=True, slots=True)
class ScenarioRestoreResult:
    model: ModelRestoreResult
    analysis: AnalysisRestoreResult
    event: ScenarioRestoreEvent


@dataclass(frozen=True, slots=True)
class ScenarioCheckpoint:
    """A named settings version pinned to an explicit snapshot of current source."""

    model: ModelRevision
    analysis: AnalysisVersion


class ScenarioRestoreService:
    """Compose the component services under one transaction and one approval."""

    def preview_version(
        self,
        root: str | Path,
        source_version_id: str,
        configuration_id: str,
    ) -> ScenarioRestorePreview:
        with StudyRepository.open(root) as repository:
            return self.preview_in_repository(
                repository, source_version_id, None, configuration_id
            )

    def preview_run(
        self,
        root: str | Path,
        source_run_id: str,
        configuration_id: str,
    ) -> ScenarioRestorePreview:
        with StudyRepository.open(root) as repository:
            return self.preview_in_repository(
                repository, None, source_run_id, configuration_id
            )

    @staticmethod
    def preview_in_repository(
        repository: StudyRepository,
        source_version_id: str | None,
        source_run_id: str | None,
        configuration_id: str,
    ) -> ScenarioRestorePreview:
        analyses = AnalysisRestoreService()
        resolved = analyses.source_configuration(
            repository, source_version_id, source_run_id
        )
        target = repository.get_analysis_draft(configuration_id).configuration
        model = ModelRestoreService().preview_in_repository(
            repository,
            resolved.model_revision_id if source_run_id is None else None,
            source_run_id,
            target.model_revision_id,
        )
        if model.target_revision_id != target.model_revision_id:
            raise DraftConflictError(
                "the model draft is based on another revision; "
                "align the target analysis and model editor before restoring both"
            )
        analysis = analyses.preview_in_repository(
            repository,
            source_version_id,
            source_run_id,
            configuration_id,
            model.source_text,
        )
        return ScenarioRestorePreview(model, analysis)

    def apply(
        self,
        root: str | Path,
        preview: ScenarioRestorePreview,
        *,
        replace_current: bool = False,
    ) -> ScenarioRestoreResult:
        with StudyRepository.open(root) as repository, repository.transaction():
            fresh = self._require_fresh(repository, preview)
            if (
                fresh.model.replaces_draft or fresh.analysis.replaces_draft
            ) and not replace_current:
                raise StudyRepositoryError(
                    "combined restore requires explicit replacement"
                )
            model = ModelRestoreService.commit_preview(repository, fresh.model)
            analysis = AnalysisRestoreService.commit_preview(repository, fresh.analysis)
            event = ScenarioRestoreEvent(
                str(uuid4()),
                analysis.recovery.configuration_id,
                analysis.recovery.generation,
                model.event.event_id,
                analysis.event.event_id,
                _timestamp(),
            )
            repository.add_scenario_restore_event(event)
            return ScenarioRestoreResult(model, analysis, event)

    def save_current(
        self,
        root: str | Path,
        preview: ScenarioRestorePreview,
        label: str,
    ) -> ScenarioCheckpoint:
        """Preserve both current components, leaving their drafts/bases intact.

        Immutable bytes are written before atomic registration. A failed or
        interrupted registration may leave unreferenced content objects, but
        never a partly registered pair or a changed recovery token.
        """
        metadata = AnalysisVersionMetadata(str(uuid4()), label.strip())
        with StudyRepository.open(root) as repository:
            current = (
                ScenarioConfigurationService()
                .resolve(
                    repository.root,
                    preview.analysis.configuration.configuration_id,
                    run_overrides=preview.analysis.current_values,
                    expected_generation=preview.analysis.configuration_generation,
                    source_text=preview.model.current_text,
                )
                .configuration
            )
            data = preview.model.current_text.encode("utf-8")
            path = store_input_object(repository.root, data)
            model = ModelRevision(
                str(uuid4()),
                repository.study.study_id,
                path.relative_to(repository.root).as_posix(),
                sha256_bytes(data),
                len(data),
                importlib.metadata.version("kinedym"),
                _timestamp(),
            )
            configuration = replace(
                preview.analysis.configuration,
                model_revision_id=model.revision_id,
                values=current.values,
            )
            document = canonical_version_document(
                configuration, replace(current, model_revision_id=model.revision_id)
            )
            settings = canonical_json_bytes(document.to_json())
            store_input_object(repository.root, settings)
            version = AnalysisVersion(
                metadata.version_id,
                configuration.configuration_id,
                model.revision_id,
                _timestamp(),
                sha256_bytes(settings),
                len(settings),
            )
            with repository.transaction():
                self._require_current(repository, preview)
                parent_metadata = repository.get_model_user_metadata(
                    preview.model.target_revision_id
                )
                if parent_metadata is None:
                    raise DraftConflictError("target model metadata is unavailable")
                repository.add_model(
                    model,
                    ModelUserMetadata(
                        model.revision_id, parent_metadata.name, parent_metadata.notes
                    ),
                    model_id=preview.model.model_id,
                )
                repository.add_analysis_version(version, metadata)
            return ScenarioCheckpoint(model, version)

    @staticmethod
    def _require_current(
        repository: StudyRepository,
        preview: ScenarioRestorePreview,
    ) -> None:
        """Checkpoint the approved current pair; history is rechecked at apply.

        The current pair was compiled before writing immutable objects. Its
        unchanged tokens and exact source/settings establish that validation
        still applies, without recompiling the unrelated historical pair.
        """
        analysis = AnalysisRestoreService.working_state(
            repository, preview.analysis.configuration.configuration_id
        )
        model = ModelRestoreService.working_state(
            repository, analysis.saved.model_revision_id
        )
        if (
            preview.model.study_id != repository.study.study_id
            or preview.analysis.study_id != repository.study.study_id
            or replace(preview.analysis.configuration, values=analysis.saved.values)
            != analysis.saved
            or model.model_id != preview.model.model_id
            or model.revision_id != preview.model.target_revision_id
            or model.generation != preview.model.expected_generation
            or model.text != preview.model.current_text
            or analysis.configuration_generation
            != preview.analysis.configuration_generation
            or analysis.recovery_generation != preview.analysis.recovery_generation
            or analysis.values != preview.analysis.current_values
        ):
            raise DraftConflictError(
                "current model/settings pair changed; preview again"
            )

    def _require_fresh(
        self,
        repository: StudyRepository,
        preview: ScenarioRestorePreview,
    ) -> ScenarioRestorePreview:
        fresh = self.preview_in_repository(
            repository,
            preview.analysis.source_version_id,
            preview.analysis.source_run_id,
            preview.analysis.configuration.configuration_id,
        )
        if fresh != preview:
            raise DraftConflictError("combined restore preview changed; preview again")
        return fresh


def _timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
