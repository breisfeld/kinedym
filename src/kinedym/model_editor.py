"""Framework-neutral model editing, validation, formatting, and revision saves."""

from __future__ import annotations

import importlib.metadata
import os
import sqlite3
import tempfile
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym._filesystem import sync_directory
from kinedym.compiler import compile_source
from kinedym.compiler.source_context import (
    REVISION_SOURCE_CLOSURE_FILENAME,
    capture_source_closure,
)
from kinedym.diagnostics import (
    Diagnostic,
    DiagnosticSeverity,
    RelatedLocation,
    SuggestedFix,
)
from kinedym.formatter import format_source
from kinedym.ir import ProgramIR
from kinedym.model_description import describe_models
from kinedym.result_bundle import sha256_bytes
from kinedym.results import BuildResult
from kinedym.scenario_configuration import ScenarioConfigurationService
from kinedym.source import SourceFile, SourceSpan
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisDraft,
    AnalysisKind,
    ConfigurationValue,
    ModelDraft,
    ModelRevision,
    ModelUserMetadata,
    Study,
    Variant,
)
from kinedym.study_objects import write_input_file
from kinedym.study_repository import (
    DraftConflictError,
    StudyRepository,
    StudyRepositoryError,
)

DECAY_STARTER = """model Decay {
  time_unit = [h]
  param k [1/h] = 0.2
  state amount [mg] = 100
  d(amount)/dt = -k * amount
}

scenario Baseline for Decay {
  times = every 1 [h] until 24 [h]
  report amount
}
"""


@dataclass(frozen=True, slots=True)
class EditorDiagnostic:
    code: str
    severity: str
    message: str
    start_offset: int | None
    end_offset: int | None
    line: int | None
    column: int | None
    span: SourceSpan | None = None
    related_locations: tuple[RelatedLocation, ...] = ()
    suggested_fixes: tuple[SuggestedFix, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelDocument:
    revision_id: str
    filename: str
    text: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid: bool
    diagnostics: tuple[EditorDiagnostic, ...]
    sources: tuple[SourceFile, ...] = ()


@dataclass(frozen=True, slots=True)
class FormatResult:
    text: str | None
    diagnostics: tuple[EditorDiagnostic, ...]
    sources: tuple[SourceFile, ...] = ()


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    model_revision: ModelRevision
    configuration: AnalysisConfiguration


class ModelEditorService:
    """Use the production compiler pipeline without exposing compiler objects."""

    def load_draft(self, study_root: str | Path, revision_id: str) -> ModelDraft | None:
        """Read recovery state separately from immutable source inspection."""
        with StudyRepository.open(study_root) as repository:
            identity = repository.model_identity_for_revision(revision_id)
            return repository.get_model_draft(identity.model_id)

    def save_draft(
        self,
        study_root: str | Path,
        base_revision_id: str,
        text: str | None,
        *,
        expected_generation: int,
    ) -> ModelDraft:
        """Save even invalid recovery text; null text deliberately discards it."""
        with StudyRepository.open(study_root) as repository:
            identity = repository.model_identity_for_revision(base_revision_id)
            return repository.save_model_draft(
                identity.model_id,
                base_revision_id,
                text,
                expected_generation=expected_generation,
            )

    def load_revision(self, study_root: str | Path, revision_id: str) -> ModelDocument:
        with StudyRepository.open(study_root) as repository:
            revision = repository.get_model_revision(revision_id)
            if revision is None:
                raise StudyRepositoryError(f"unknown model revision: {revision_id}")
            path = repository.root / revision.source_path
            data = path.read_bytes()
            if sha256_bytes(data) != revision.sha256:
                raise StudyRepositoryError(
                    f"model revision checksum mismatch: {revision.source_path}"
                )
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as error:
                raise StudyRepositoryError(
                    f"model revision is not UTF-8: {revision.source_path}"
                ) from error
            return ModelDocument(
                revision_id=revision.revision_id,
                filename=str(path),
                text=text,
                sha256=revision.sha256,
            )

    def validate(self, filename: str, text: str) -> ValidationResult:
        result, sources = _compile_for_editor(filename, text)
        return ValidationResult(
            valid=result.ok,
            diagnostics=tuple(_diagnostic_view(item) for item in result.diagnostics),
            sources=sources,
        )

    def inspect(self, filename: str, text: str) -> FormatResult:
        """Describe the executable model from the selected source snapshot."""
        result, sources = _compile_for_editor(filename, text)
        return FormatResult(
            text=None
            if result.value is None or not result.ok
            else describe_models(result.value),
            diagnostics=tuple(_diagnostic_view(item) for item in result.diagnostics),
            sources=sources,
        )

    def format(self, filename: str, text: str) -> FormatResult:
        source = SourceFile(filename, text)
        result = format_source(source)
        return FormatResult(
            text=result.value,
            diagnostics=tuple(_diagnostic_view(item) for item in result.diagnostics),
            sources=(source,) if result.diagnostics else (),
        )

    def save_revision(
        self,
        study_root: str | Path,
        filename: str,
        text: str,
        parent_revision_id: str,
        *,
        expected_draft_generation: int | None = None,
        bind_analysis: AnalysisDraft | None = None,
        derived_analysis_id: str | None = None,
        expected_variants: tuple[Variant, ...] = (),
    ) -> ModelRevision:
        if (
            bind_analysis is not None
            and bind_analysis.configuration.model_revision_id != parent_revision_id
        ):
            raise StudyRepositoryError("the selected analysis uses a different model")
        with StudyRepository.open(study_root) as repository:
            parent = repository.get_model_revision(parent_revision_id)
            if parent is None:
                raise StudyRepositoryError("parent model revision is unavailable")
            filename = str(repository.root / parent.source_path)
        validation = self.validate(filename, text)
        if not validation.valid:
            raise StudyRepositoryError(
                "model source has errors and cannot become an immutable revision"
            )
        closure = capture_source_closure(SourceFile(filename, text))
        data = text.encode("utf-8")
        revision_id = str(uuid4())
        relative_path = f"models/{revision_id}/source.kdym"
        with StudyRepository.open(study_root) as repository:
            destination = repository.root / relative_path
            _write_immutable(destination, data)
            if closure is not None:
                write_input_file(
                    destination.with_name(REVISION_SOURCE_CLOSURE_FILENAME), closure
                )
            revision = ModelRevision(
                revision_id=revision_id,
                study_id=repository.study.study_id,
                source_path=relative_path,
                sha256=sha256_bytes(data),
                byte_count=len(data),
                compiler_version=importlib.metadata.version("kinedym"),
                created_at=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            )
            try:
                with repository.transaction():
                    if any(
                        repository.get_variant(variant.variant_id) != variant
                        for variant in expected_variants
                    ):
                        raise DraftConflictError(
                            "The variant or an ancestor changed. "
                            "Review the source again."
                        )
                    identity = repository.model_identity_for_revision(
                        parent_revision_id
                    )
                    metadata = repository.get_model_user_metadata(parent_revision_id)
                    if metadata is None:
                        raise StudyRepositoryError(
                            f"parent model revision {parent_revision_id} "
                            "has no model metadata"
                        )
                    repository.add_model(
                        revision,
                        ModelUserMetadata(revision_id, metadata.name, metadata.notes),
                        model_id=identity.model_id,
                    )
                    if bind_analysis is not None:
                        configuration = replace(
                            bind_analysis.configuration, model_revision_id=revision_id
                        )
                        if derived_analysis_id is not None:
                            repository.require_configuration_generation(
                                configuration.configuration_id, bind_analysis.generation
                            )
                            repository.add_configuration(
                                replace(
                                    configuration, configuration_id=derived_analysis_id
                                )
                            )
                        else:
                            repository.update_configuration(
                                configuration,
                                expected_generation=bind_analysis.generation,
                            )
                        if (
                            derived_analysis_id is None
                            and configuration.kind is AnalysisKind.SCENARIO
                        ):
                            repository.set_active_scenario_run(
                                configuration.configuration_id, None
                            )
                    if expected_draft_generation is not None:
                        repository.save_model_draft(
                            identity.model_id,
                            revision_id,
                            None,
                            expected_generation=expected_draft_generation,
                        )
            except (OSError, sqlite3.Error, StudyRepositoryError, ValueError):
                destination.unlink(missing_ok=True)
                destination.with_name(REVISION_SOURCE_CLOSURE_FILENAME).unlink(
                    missing_ok=True
                )
                destination.parent.rmdir()
                raise
            return revision

    def create_scenario_study(
        self,
        destination: str | Path,
        source_path: str | Path | SourceFile | None = None,
        *,
        task_name: str | None = None,
    ) -> RegisteredModel:
        """Capture a model file, scratch buffer, or starter in a new Study."""
        target = Path(destination).absolute()
        if target.exists() or target.is_symlink():
            raise StudyRepositoryError(f"Study destination already exists: {target}")
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}-", dir=target.parent
        ) as temporary:
            staging = Path(temporary)
            source: str | Path | SourceFile
            if source_path is None:
                source = SourceFile(str(staging / "Decay.kdym"), DECAY_STARTER)
                task_name = "Baseline" if task_name is None else task_name
            else:
                source = source_path
            filename = source.filename if isinstance(source, SourceFile) else source
            study = Study(
                str(uuid4()),
                target.stem.strip() or "Model Study",
                datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                AnalysisKind.SCENARIO,
            )
            staged_study = staging / "study"
            with StudyRepository.create(staged_study, study):
                pass
            registered = self.register_model(
                staged_study, source, Path(filename).stem, "Baseline scenario"
            )
            if task_name is not None:
                configuration = replace(
                    registered.configuration,
                    values=(ConfigurationValue("task", task_name),),
                )
                with StudyRepository.open(staged_study) as repository:
                    repository.update_configuration(configuration)
                ScenarioConfigurationService().resolve(
                    staged_study,
                    configuration.configuration_id,
                    allow_incomplete_solver=True,
                )
                registered = replace(registered, configuration=configuration)
            if target.exists() or target.is_symlink():
                raise StudyRepositoryError(
                    f"Study destination already exists: {target}"
                )
            staged_study.rename(target)
            sync_directory(target.parent)
        return registered

    def register_model(
        self,
        study_root: str | Path,
        source_path: str | Path | SourceFile,
        model_name: str,
        analysis_name: str,
        notes: str | None = None,
        kind: AnalysisKind | None = None,
    ) -> RegisteredModel:
        """Validate and register a model with its first analysis.

        The first analysis has `kind`, or the Study's preferred kind.
        """
        clean_model_name = model_name.strip()
        if not clean_model_name:
            raise StudyRepositoryError("model name must not be empty")
        clean_analysis_name = analysis_name.strip()
        if not clean_analysis_name:
            raise StudyRepositoryError("initial analysis name must not be empty")
        clean_notes = None if notes is None else notes.strip() or None
        if isinstance(source_path, SourceFile):
            source = source_path
        else:
            path = Path(source_path).resolve()
            try:
                source = SourceFile(str(path), path.read_text(encoding="utf-8"))
            except UnicodeDecodeError as error:
                raise StudyRepositoryError("model source must be UTF-8") from error
        validation = self.validate(source.filename, source.text)
        if not validation.valid:
            messages = "; ".join(
                diagnostic.message
                for diagnostic in validation.diagnostics
                if diagnostic.severity == DiagnosticSeverity.ERROR.value
            )
            raise StudyRepositoryError(f"model source is invalid: {messages}")

        closure = capture_source_closure(source)
        data = source.text.encode("utf-8")
        revision_id = str(uuid4())
        configuration_id = str(uuid4())
        relative_path = f"models/{revision_id}/source.kdym"
        with StudyRepository.open(study_root) as repository:
            destination = repository.root / relative_path
            _write_immutable(destination, data)
            if closure is not None:
                write_input_file(
                    destination.with_name(REVISION_SOURCE_CLOSURE_FILENAME), closure
                )
            created_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            revision = ModelRevision(
                revision_id,
                repository.study.study_id,
                relative_path,
                sha256_bytes(data),
                len(data),
                importlib.metadata.version("kinedym"),
                created_at,
            )
            configuration = AnalysisConfiguration(
                configuration_id,
                repository.study.study_id,
                clean_analysis_name,
                kind or repository.study.analysis_kind,
                revision_id,
                (),
            )
            try:
                with repository.transaction():
                    repository.add_model(
                        revision,
                        ModelUserMetadata(revision_id, clean_model_name, clean_notes),
                    )
                    repository.add_configuration(configuration)
                    repository.set_active_configuration(configuration.configuration_id)
            except (OSError, sqlite3.Error, StudyRepositoryError, ValueError):
                destination.unlink(missing_ok=True)
                destination.with_name(REVISION_SOURCE_CLOSURE_FILENAME).unlink(
                    missing_ok=True
                )
                destination.parent.rmdir()
                raise
        return RegisteredModel(revision, configuration)


def _compile_for_editor(
    filename: str, text: str
) -> tuple[BuildResult[ProgramIR], tuple[SourceFile, ...]]:
    source = SourceFile(filename, text)
    imports: dict[str, str] = {}
    result = compile_source(source, loaded_sources=imports)
    paths = {
        diagnostic.span.filename
        for diagnostic in result.diagnostics
        if diagnostic.span is not None
    }
    paths.update(
        location.span.filename
        for diagnostic in result.diagnostics
        for location in diagnostic.related_locations
    )
    paths.update(
        fix.span.filename
        for diagnostic in result.diagnostics
        for fix in diagnostic.suggested_fixes
        if fix.span is not None
    )
    sources = tuple(
        SourceFile(path, content)
        for path, content in imports.items()
        if path in paths and path != filename
    )
    return result, (source, *sources) if filename in paths else sources


def _diagnostic_view(diagnostic: Diagnostic) -> EditorDiagnostic:
    span = diagnostic.span
    return EditorDiagnostic(
        code=diagnostic.code,
        severity=diagnostic.severity.value,
        message=diagnostic.message,
        start_offset=None if span is None else span.start.offset,
        end_offset=None if span is None else span.end.offset,
        line=None if span is None else span.start.line,
        column=None if span is None else span.start.column,
        span=span,
        related_locations=diagnostic.related_locations,
        suggested_fixes=diagnostic.suggested_fixes,
    )


def _write_immutable(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True)
    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
