"""Create derived Studies that record immutable lineage to their origin."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym.compiler.source_context import (
    REVISION_SOURCE_CLOSURE_FILENAME,
    SOURCE_CLOSURE_PATH,
    capture_source_closure,
    frozen_source_context,
)
from kinedym.model_editor import ModelEditorService
from kinedym.result_bundle import sha256_bytes, sha256_file
from kinedym.run_detail import IntegrityState, RunDetailService
from kinedym.scenario_configuration import (
    has_complete_scenario_settings,
    validate_scenario_values,
)
from kinedym.source import SourceFile
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ModelRevision,
    ModelUserMetadata,
    RunState,
    Study,
    StudyDerivationKind,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import InputRole


class StudyLineageError(RuntimeError):
    """A Study derivation or lineage query is invalid."""


@dataclass(frozen=True, slots=True)
class CreatedStudy:
    """Result of creating a derived Study."""

    study_id: str
    root: Path
    configuration_id: str
    model_revision_id: str

    def to_json(self) -> dict[str, object]:
        return {
            "study_id": self.study_id,
            "root": str(self.root),
            "configuration_id": self.configuration_id,
            "model_revision_id": self.model_revision_id,
        }


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class StudyLineageService:
    """Headless service for branching Studies and recording their origin."""

    def __init__(self, editor_service: ModelEditorService | None = None) -> None:
        self._editor_service = editor_service or ModelEditorService()

    def branch_from_draft(
        self,
        source_root: str | Path,
        destination_root: str | Path,
        name: str,
        *,
        configuration_id: str | None = None,
    ) -> CreatedStudy:
        """Create a new Study from the current editable state of a source Study.

        The new Study keeps the same analysis kind and copies the chosen (or
        active) analysis configuration and its bound model revision. No runs,
        comparisons, or history are copied.
        """
        source = Path(source_root).resolve()
        destination = Path(destination_root).resolve()
        if destination == source:
            raise StudyLineageError(
                "destination Study directory must differ from the source Study"
            )
        if destination.exists() and any(destination.iterdir()):
            raise StudyLineageError(
                f"destination Study directory is not empty: {destination}"
            )

        with StudyRepository.open(source) as source_repository:
            source_study = source_repository.study
            if configuration_id is None:
                active_row = source_repository._connection.execute(
                    "SELECT configuration_id FROM active_configurations "
                    "WHERE study_id = ?",
                    (source_study.study_id,),
                ).fetchone()
                if active_row is None:
                    raise StudyLineageError("source Study has no active configuration")
                configuration_id = str(active_row[0])
            draft = source_repository.get_analysis_draft(configuration_id)
            source_configuration = draft.configuration
            source_model = source_repository.get_model_revision(
                source_configuration.model_revision_id
            )
            if source_model is None:
                raise StudyLineageError(
                    f"source configuration references missing model revision "
                    f"{source_configuration.model_revision_id}"
                )
            source_metadata = source_repository.get_model_user_metadata(
                source_model.revision_id
            )
            model_name = (
                source_metadata.name
                if source_metadata is not None
                else source_configuration.name
            )
            source_path = source / source_model.source_path
            data = source_path.read_bytes()
            closure = capture_source_closure(
                SourceFile(str(source_path), data.decode("utf-8"))
            )
            if sha256_bytes(data) != source_model.sha256:
                raise StudyLineageError("source model revision does not match its hash")

        study = Study(
            str(uuid4()),
            name.strip(),
            _utc_now(),
            source_study.analysis_kind,
            parent_study_id=source_study.study_id,
            derivation_kind=StudyDerivationKind.BRANCH_FROM_DRAFT,
        )
        destination.mkdir(parents=True, exist_ok=True)
        try:
            with StudyRepository.create(destination, study) as repository:
                model_path = f"models/{source_model.revision_id}/source.kdym"
                model_file = repository.root / model_path
                model_file.parent.mkdir(parents=True, exist_ok=True)
                model_file.write_bytes(data)
                if closure is not None:
                    model_file.with_name(REVISION_SOURCE_CLOSURE_FILENAME).write_bytes(
                        closure
                    )
                model = ModelRevision(
                    source_model.revision_id,
                    repository.study.study_id,
                    model_path,
                    source_model.sha256,
                    source_model.byte_count,
                    source_model.compiler_version,
                    source_model.created_at,
                )
                configuration = AnalysisConfiguration(
                    str(uuid4()),
                    repository.study.study_id,
                    source_configuration.name,
                    source_configuration.kind,
                    model.revision_id,
                    source_configuration.values,
                )
                with repository.transaction():
                    repository.add_model(
                        model,
                        ModelUserMetadata(model.revision_id, model_name),
                    )
                    repository.add_configuration(configuration)
                    repository.set_active_configuration(configuration.configuration_id)
                return CreatedStudy(
                    repository.study.study_id,
                    repository.root,
                    configuration.configuration_id,
                    model.revision_id,
                )
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise

    def branch_from_run(
        self,
        source_root: str | Path,
        run_id: str,
        destination_root: str | Path,
        name: str,
    ) -> CreatedStudy:
        """Create a new Study from the verified frozen inputs of one Run.

        The new Study keeps the same analysis kind and binds an editable
        configuration seeded from the Run's resolved settings. The Run's frozen
        model source is copied so the branch remains independent of later edits.
        """
        source = Path(source_root).resolve()
        destination = Path(destination_root).resolve()
        if destination == source:
            raise StudyLineageError(
                "destination Study directory must differ from the source Study"
            )
        if destination.exists() and any(destination.iterdir()):
            raise StudyLineageError(
                f"destination Study directory is not empty: {destination}"
            )

        try:
            detail = RunDetailService().load(source, run_id)
        except StudyRepositoryError as error:
            raise StudyLineageError(str(error)) from error
        resolved = detail.resolved_configuration
        manifest = detail.input_manifest
        if (
            detail.run.state is not RunState.COMPLETED
            or detail.integrity is not IntegrityState.VERIFIED
            or resolved is None
            or manifest is None
        ):
            raise StudyLineageError(
                "Run has no verified completed inputs to branch from"
            )
        model_snapshot = next(
            item for item in manifest.files if item.role is InputRole.MODEL_SOURCE
        )
        if model_snapshot.revision_id != resolved.model_revision_id:
            raise StudyLineageError("Run model snapshot does not match its settings")

        with StudyRepository.open(source) as source_repository:
            source_study = source_repository.study
            source_model = source_repository.get_model_revision(
                resolved.model_revision_id
            )
            if source_model is None or source_model.sha256 != model_snapshot.sha256:
                raise StudyLineageError(
                    "the Run's model revision is unavailable or has changed"
                )
            if sha256_file(source / source_model.source_path) != source_model.sha256:
                raise StudyLineageError("the saved model revision has changed")
            source_metadata = source_repository.get_model_user_metadata(
                source_model.revision_id
            )
            model_name = (
                source_metadata.name
                if source_metadata is not None
                else detail.configuration_name
            )
            data = (source / source_model.source_path).read_bytes()
            captured_closure = next(
                (
                    item
                    for item in manifest.files
                    if item.logical_path == SOURCE_CLOSURE_PATH
                ),
                None,
            )
            closure = (
                None
                if captured_closure is None
                else (source / captured_closure.snapshot_path).read_bytes()
            )
            with frozen_source_context(data, closure):
                capture_source_closure(
                    SourceFile(
                        str(source / source_model.source_path), data.decode("utf-8")
                    )
                )

            if resolved.task.kind is AnalysisKind.SCENARIO:
                if not has_complete_scenario_settings(resolved.values):
                    raise StudyLineageError(
                        "Run predates complete recording of executed solver settings"
                    )
                validate_scenario_values(resolved.values)

        study = Study(
            str(uuid4()),
            name.strip(),
            _utc_now(),
            resolved.task.kind,
            parent_study_id=source_study.study_id,
            derivation_kind=StudyDerivationKind.BRANCH_FROM_RUN,
        )
        destination.mkdir(parents=True, exist_ok=True)
        try:
            with StudyRepository.create(destination, study) as repository:
                model_path = f"models/{source_model.revision_id}/source.kdym"
                model_file = repository.root / model_path
                model_file.parent.mkdir(parents=True, exist_ok=True)
                model_file.write_bytes(data)
                if closure is not None:
                    model_file.with_name(REVISION_SOURCE_CLOSURE_FILENAME).write_bytes(
                        closure
                    )
                model = ModelRevision(
                    source_model.revision_id,
                    repository.study.study_id,
                    model_path,
                    source_model.sha256,
                    source_model.byte_count,
                    source_model.compiler_version,
                    source_model.created_at,
                )
                configuration_name = (
                    f"{detail.user_metadata.simulation_name} (branch)"
                    if detail.user_metadata is not None
                    else f"{detail.configuration_name} (branch)"
                )
                configuration = AnalysisConfiguration(
                    str(uuid4()),
                    repository.study.study_id,
                    configuration_name,
                    resolved.task.kind,
                    model.revision_id,
                    resolved.values,
                )
                with repository.transaction():
                    repository.add_model(
                        model,
                        ModelUserMetadata(model.revision_id, model_name),
                    )
                    repository.add_configuration(configuration)
                    repository.set_active_configuration(configuration.configuration_id)
                return CreatedStudy(
                    repository.study.study_id,
                    repository.root,
                    configuration.configuration_id,
                    model.revision_id,
                )
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise

    def preview_mode_change(
        self,
        source_root: str | Path,
        kind: AnalysisKind,
    ) -> tuple[AnalysisConfiguration, tuple[str, ...]]:
        """Preview a new-Study mode change from the current Study draft.

        Returns the configuration that would be created in the derived Study and
        a list of warnings describing which settings transfer and which do not.
        Currently only the model revision and configuration name are preserved;
        per-kind value transfer is handled by callers that know both modes.
        """
        source = Path(source_root).resolve()
        with StudyRepository.open(source) as source_repository:
            source_study = source_repository.study
            if source_study.analysis_kind is kind:
                raise StudyLineageError(
                    "mode change requires a different analysis kind"
                )
            active_row = source_repository._connection.execute(
                "SELECT configuration_id FROM active_configurations WHERE study_id = ?",
                (source_study.study_id,),
            ).fetchone()
            if active_row is None:
                raise StudyLineageError("source Study has no active configuration")
            draft = source_repository.get_analysis_draft(str(active_row[0]))
            source_configuration = draft.configuration
            warnings = [
                f"Changing mode from {source_study.analysis_kind.value} to "
                f"{kind.value}; solver settings are not transferred automatically."
            ]
            preview = AnalysisConfiguration(
                str(uuid4()),
                str(uuid4()),
                source_configuration.name,
                kind,
                source_configuration.model_revision_id,
                (),
            )
            return preview, tuple(warnings)

    def derive_for_mode_change(
        self,
        source_root: str | Path,
        kind: AnalysisKind,
        destination_root: str | Path,
        name: str,
    ) -> CreatedStudy:
        """Create a new Study with a different analysis kind from the source draft.

        The model revision is copied and the configuration name is preserved, but
        solver-specific values are intentionally not transferred across modes.
        """
        source = Path(source_root).resolve()
        destination = Path(destination_root).resolve()
        if destination == source:
            raise StudyLineageError(
                "destination Study directory must differ from the source Study"
            )
        if destination.exists() and any(destination.iterdir()):
            raise StudyLineageError(
                f"destination Study directory is not empty: {destination}"
            )

        with StudyRepository.open(source) as source_repository:
            source_study = source_repository.study
            if source_study.analysis_kind is kind:
                raise StudyLineageError(
                    "mode change requires a different analysis kind"
                )
            active_row = source_repository._connection.execute(
                "SELECT configuration_id FROM active_configurations WHERE study_id = ?",
                (source_study.study_id,),
            ).fetchone()
            if active_row is None:
                raise StudyLineageError("source Study has no active configuration")
            draft = source_repository.get_analysis_draft(str(active_row[0]))
            source_configuration = draft.configuration
            source_model = source_repository.get_model_revision(
                source_configuration.model_revision_id
            )
            if source_model is None:
                raise StudyLineageError(
                    f"source configuration references missing model revision "
                    f"{source_configuration.model_revision_id}"
                )
            source_metadata = source_repository.get_model_user_metadata(
                source_model.revision_id
            )
            model_name = (
                source_metadata.name
                if source_metadata is not None
                else source_configuration.name
            )
            source_path = source / source_model.source_path
            data = source_path.read_bytes()
            closure = capture_source_closure(
                SourceFile(str(source_path), data.decode("utf-8"))
            )
            if sha256_bytes(data) != source_model.sha256:
                raise StudyLineageError("source model revision does not match its hash")
            derived_kind = kind

        study = Study(
            str(uuid4()),
            name.strip(),
            _utc_now(),
            derived_kind,
            parent_study_id=source_study.study_id,
            derivation_kind=StudyDerivationKind.MODE_CHANGE,
        )
        destination.mkdir(parents=True, exist_ok=True)
        try:
            with StudyRepository.create(destination, study) as repository:
                model_path = f"models/{source_model.revision_id}/source.kdym"
                model_file = repository.root / model_path
                model_file.parent.mkdir(parents=True, exist_ok=True)
                model_file.write_bytes(data)
                if closure is not None:
                    model_file.with_name(REVISION_SOURCE_CLOSURE_FILENAME).write_bytes(
                        closure
                    )
                model = ModelRevision(
                    source_model.revision_id,
                    repository.study.study_id,
                    model_path,
                    source_model.sha256,
                    source_model.byte_count,
                    source_model.compiler_version,
                    source_model.created_at,
                )
                configuration = AnalysisConfiguration(
                    str(uuid4()),
                    repository.study.study_id,
                    source_configuration.name,
                    derived_kind,
                    model.revision_id,
                    (),
                )
                with repository.transaction():
                    repository.add_model(
                        model,
                        ModelUserMetadata(model.revision_id, model_name),
                    )
                    repository.add_configuration(configuration)
                    repository.set_active_configuration(configuration.configuration_id)
                return CreatedStudy(
                    repository.study.study_id,
                    repository.root,
                    configuration.configuration_id,
                    model.revision_id,
                )
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise


__all__ = [
    "CreatedStudy",
    "StudyLineageError",
    "StudyLineageService",
]
