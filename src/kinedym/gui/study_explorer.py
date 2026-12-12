"""Typed, GUI-framework-neutral Study explorer application service."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from kinedym._filesystem import sync_directory
from kinedym.analysis_registry import _load_program
from kinedym.compiler.source_context import (
    REVISION_SOURCE_CLOSURE_FILENAME,
    capture_source_closure,
    validate_source_closure,
)
from kinedym.estimation_analysis import EstimationAnalysisConfigurationService
from kinedym.estimation_preflight import estimation_input_roles
from kinedym.forward_analysis import ForwardAnalysisConfigurationService
from kinedym.result_bundle import sha256_bytes, sha256_file
from kinedym.scenario_replay import REPLAYABLE_KINDS
from kinedym.source import SourceFile
from kinedym.study_archive import (
    StudyArchiveManifest,
    export_study_archive,
    import_study_archive,
    verify_study,
)
from kinedym.study_artifacts import (
    ArtifactPublicationError,
    ArtifactPublicationService,
    RecoveryRecord,
)
from kinedym.study_lineage import StudyLineageError, StudyLineageService
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ComparisonKind,
    ConfigurationValue,
    DatasetRevision,
    ModelRevision,
    ModelUserMetadata,
    RunRecord,
    RunState,
    RunUserMetadata,
    SnapshotStatus,
    Study,
    StudyDerivationKind,
    StudyLifecycleState,
)
from kinedym.study_objects import write_input_file
from kinedym.study_repository import (
    BOOKMARK_TAG,
    StudyRepository,
    StudyRepositoryError,
)
from kinedym.study_retention import StudyRetentionService
from kinedym.study_snapshot import InputRole


class ExplorerNodeKind(StrEnum):
    """Semantic node kinds understood by UI adapters."""

    GROUP = "group"
    MODEL = "model"
    MODEL_REVISION = "model_revision"
    DATASET = "dataset"
    ANALYSIS = "analysis"
    DECLARED_TASK = "declared_task"
    ANALYSIS_VERSION = "analysis_version"
    VARIANT = "variant"
    RUN = "run"
    ARTIFACT = "artifact"
    RUN_COMPONENT = "run_component"
    RESULTS = "results"
    RESULT_VIEW = "result_view"
    COMPARISON = "comparison"


@dataclass(frozen=True, slots=True)
class ExplorerNode:
    """Serializable tree node with no GUI-framework state."""

    kind: ExplorerNodeKind
    entity_id: str | None
    title: str
    detail: str
    children: tuple[ExplorerNode, ...] = ()
    description: str = ""
    related_id: str | None = None
    retry_supported: bool = False
    replay_supported: bool = False
    tags: tuple[str, ...] = ()
    declared_task: DeclaredTask | None = None


@dataclass(frozen=True, slots=True)
class StudyExplorerSnapshot:
    """One consistent view of the Study navigation hierarchy."""

    study_id: str
    study_name: str
    study_kind: AnalysisKind
    lifecycle_state: StudyLifecycleState
    root: str
    groups: tuple[ExplorerNode, ...]
    active_configuration_id: str | None = None
    run_count: int = 0
    recovery: tuple[RecoveryRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class StudyExplorerSearchResult:
    """Filtered explorer hierarchy and the number of direct matches."""

    snapshot: StudyExplorerSnapshot
    match_count: int


@dataclass(frozen=True, slots=True)
class CreatedAnalysis:
    snapshot: StudyExplorerSnapshot
    configuration_id: str


@dataclass(frozen=True, slots=True)
class AnalysisTemplate:
    """One executable task declared by a checked model revision."""

    kind: AnalysisKind
    task_name: str
    model_name: str
    required_dataset_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DeclaredTask:
    """A declaration and its available Study inputs, before creating an analysis."""

    model_revision_id: str
    template: AnalysisTemplate
    dataset_revision_ids: tuple[str, ...]
    requirements: tuple[str, ...] = ()


class StudyExplorerService:
    """Open and copy Studies and produce immutable explorer view models."""

    def open_study(self, root: str | Path) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            recovery = ArtifactPublicationService(repository).recover(only_unowned=True)
            return replace(self._snapshot(repository), recovery=recovery)

    def available_analysis_templates(
        self, root: str | Path, model_revision_id: str
    ) -> tuple[AnalysisTemplate, ...]:
        """Return the executable tasks declared by this model revision."""
        program = _load_program(root, model_revision_id)
        models = {model.name: model for model in program.models}
        templates = [
            AnalysisTemplate(kind, task.name, task.model, ())
            for kind, tasks in (
                (AnalysisKind.SCENARIO, program.scenario_tasks),
                (AnalysisKind.MONTE_CARLO, program.montecarlo_tasks),
                (AnalysisKind.SENSITIVITY, program.sensitivity_tasks),
            )
            for task in tasks
        ]
        templates.extend(
            AnalysisTemplate(
                AnalysisKind.ENSEMBLE, task.name, task.model, (task.parameters_path,)
            )
            for task in program.ensemble_tasks
        )
        templates.extend(
            AnalysisTemplate(
                AnalysisKind.ESTIMATION,
                task.name,
                task.model,
                tuple(estimation_input_roles(task, models[task.model])),
            )
            for task in program.estimation_tasks
        )
        return tuple(
            sorted(templates, key=lambda item: (item.kind.value, item.task_name))
        )

    def with_declared_tasks(
        self, snapshot: StudyExplorerSnapshot, cancelled: Callable[[], bool]
    ) -> StudyExplorerSnapshot:
        """Discover checked declarations and available bindings off the Qt thread."""
        if cancelled():
            return snapshot
        with StudyRepository.open(snapshot.root) as repository:
            datasets = repository.list_dataset_revisions()
        verified: dict[str, bool] = {}

        def decorate(node: ExplorerNode) -> ExplorerNode:
            if cancelled() or node.kind not in {
                ExplorerNodeKind.MODEL,
                ExplorerNodeKind.MODEL_REVISION,
                ExplorerNodeKind.GROUP,
            }:
                return node
            children = tuple(decorate(child) for child in node.children)
            if node.entity_id is None or node.kind is ExplorerNodeKind.GROUP:
                return replace(node, children=children)
            try:
                templates = self.available_analysis_templates(
                    snapshot.root, node.entity_id
                )
            except (OSError, ValueError, StudyRepositoryError):
                return replace(node, children=children)
            return replace(
                node,
                children=(
                    *children,
                    *(
                        _declared_task_node(
                            snapshot, node.entity_id, template, datasets, verified
                        )
                        for template in templates
                        if not cancelled()
                    ),
                ),
            )

        return replace(
            snapshot, groups=tuple(decorate(node) for node in snapshot.groups)
        )

    def create_declared_analysis(
        self,
        root: str | Path,
        model_revision_id: str,
        name: str,
        kind: AnalysisKind,
        task_name: str,
        dataset_revision_ids: tuple[str, ...] = (),
        *,
        reuse_existing: bool = False,
    ) -> CreatedAnalysis:
        templates = tuple(
            template
            for template in self.available_analysis_templates(root, model_revision_id)
            if template.kind is kind and template.task_name == task_name
        )
        if len(templates) != 1:
            raise StudyRepositoryError(
                f"model does not declare one {kind.value} task named {task_name!r}"
            )
        clean_name = name.strip()
        if not clean_name:
            raise StudyRepositoryError("analysis name must not be empty")
        with StudyRepository.open(root) as repository:
            task = DeclaredTask(model_revision_id, templates[0], dataset_revision_ids)
            if kind is not repository.study.analysis_kind:
                return self._linked_declared_analysis(
                    repository, task, clean_name, reuse_existing
                )
            configuration_id = _save_declared_configuration(
                repository, task, clean_name, reuse_existing=reuse_existing
            )
            return CreatedAnalysis(self._snapshot(repository), configuration_id)

    def _linked_declared_analysis(
        self,
        source: StudyRepository,
        task: DeclaredTask,
        name: str,
        reuse_existing: bool,
    ) -> CreatedAnalysis:
        """Publish a child Study only after its copied inputs pass preflight."""
        kind = task.template.kind
        if source.study.lifecycle_state is StudyLifecycleState.ARCHIVED:
            raise StudyRepositoryError("Restore this Study before running a task.")
        model = source.get_model_revision(task.model_revision_id)
        metadata = source.get_model_user_metadata(task.model_revision_id)
        if model is None or metadata is None:
            raise StudyRepositoryError("The declared task's model revision is missing.")
        datasets = _bound_datasets(source, task)
        model_path = source.root / model.source_path
        model_bytes = _verified_input(model_path, model.byte_count, model.sha256)
        closure = capture_source_closure(
            SourceFile(str(model_path), model_bytes.decode("utf-8"))
        )
        validate_source_closure(model_bytes, closure)
        relative_model = f"models/{model.revision_id}/source.kdym"
        identity = sha256_bytes(",".join(task.dataset_revision_ids).encode("ascii"))[
            :16
        ]
        directory = source.root / "related-studies"
        target = directory / f"{kind.value}-{model.revision_id}-{identity}"
        if directory.is_symlink() or target.is_symlink():
            raise StudyRepositoryError("Linked Study paths must not use symlinks.")
        if target.exists():
            with StudyRepository.open(target) as repository:
                if (
                    repository.study.parent_study_id != source.study.study_id
                    or repository.study.analysis_kind is not kind
                    or repository.get_model_revision(model.revision_id)
                    != replace(
                        model,
                        study_id=repository.study.study_id,
                        source_path=relative_model,
                    )
                    or any(
                        repository.get_dataset_revision(revision.revision_id)
                        != replace(revision, study_id=repository.study.study_id)
                        for revision in datasets
                    )
                ):
                    raise StudyRepositoryError("The linked Study has different inputs.")
                linked_model = target / relative_model
                _verified_input(linked_model, model.byte_count, model.sha256)
                linked_closure = linked_model.with_name(
                    REVISION_SOURCE_CLOSURE_FILENAME
                )
                linked_bytes = (
                    linked_closure.read_bytes() if linked_closure.is_file() else None
                )
                if closure != linked_bytes:
                    raise StudyRepositoryError(
                        "The linked Study has different model imports."
                    )
                configuration_id = _save_declared_configuration(
                    repository, task, name, reuse_existing=reuse_existing
                )
                return CreatedAnalysis(self._snapshot(repository), configuration_id)

        study = Study(
            str(uuid4()),
            f"{source.study.name} · {analysis_mode_label(kind)}",
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            kind,
            parent_study_id=source.study.study_id,
            derivation_kind=StudyDerivationKind.MODE_CHANGE,
        )
        with TemporaryDirectory(
            prefix=".linked-study-", dir=source.root.parent
        ) as temporary:
            staged = Path(temporary) / "study"
            with StudyRepository.create(staged, study) as repository:
                model_copy = staged / relative_model
                model_copy.parent.mkdir(parents=True)
                write_input_file(model_copy, model_bytes)
                if closure is not None:
                    write_input_file(
                        model_copy.with_name(REVISION_SOURCE_CLOSURE_FILENAME), closure
                    )
                repository.add_model(
                    replace(model, study_id=study.study_id, source_path=relative_model),
                    metadata,
                )
                for revision in datasets:
                    dataset_copy = staged / revision.source_path
                    dataset_copy.parent.mkdir(parents=True, exist_ok=True)
                    write_input_file(
                        dataset_copy,
                        _verified_input(
                            source.root / revision.source_path,
                            revision.byte_count,
                            revision.sha256,
                        ),
                    )
                    repository.add_dataset_revision(
                        replace(revision, study_id=study.study_id)
                    )
                configuration_id = _save_declared_configuration(repository, task, name)
            directory.mkdir(exist_ok=True)
            staged.rename(target)
            sync_directory(directory)
        return CreatedAnalysis(self.open_study(target), configuration_id)

    def create_study(
        self,
        root: str | Path,
        name: str,
        kind: AnalysisKind = AnalysisKind.SCENARIO,
    ) -> StudyExplorerSnapshot:
        study = Study(
            str(uuid4()),
            name,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            kind,
        )
        with StudyRepository.create(root, study) as repository:
            return self._snapshot(repository)

    def import_study(
        self, archive: str | Path, destination: str | Path
    ) -> StudyExplorerSnapshot:
        with import_study_archive(archive, destination) as repository:
            return self._snapshot(repository)

    def archive_study(self, root: str | Path) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            repository.archive_study()
            return self._snapshot(repository)

    def unarchive_study(self, root: str | Path) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            repository.unarchive_study()
            return self._snapshot(repository)

    def export_study(
        self, root: str | Path, archive: str | Path
    ) -> StudyArchiveManifest:
        """Export a verified portable Study archive."""
        with StudyRepository.open(root) as repository:
            return export_study_archive(repository, archive)

    def quarantine_run(
        self,
        root: str | Path,
        run_id: str,
        *,
        quarantine_root: str | Path | None = None,
    ) -> tuple[StudyExplorerSnapshot, Path]:
        with StudyRepository.open(root) as repository:
            path = StudyRetentionService(repository).quarantine_run(
                run_id, quarantine_root=quarantine_root
            )
            return self._snapshot(repository), path

    def reclaimable_objects(
        self, root: str | Path
    ) -> tuple[StudyExplorerSnapshot, frozenset[str], frozenset[str], frozenset[str]]:
        with StudyRepository.open(root) as repository:
            report = StudyRetentionService(repository).reclaimable_objects()
            return (
                self._snapshot(repository),
                report.relative_paths,
                report.run_ids,
                report.artifact_ids,
            )

    def garbage_collect(
        self,
        root: str | Path,
        *,
        dry_run: bool = False,
        quarantine_root: str | Path | None = None,
    ) -> tuple[StudyExplorerSnapshot, dict[str, object]]:
        with StudyRepository.open(root) as repository:
            service = StudyRetentionService(repository)
            if dry_run:
                report = service.reclaimable_objects()
                result: dict[str, object] = {
                    "dry_run": True,
                    "relative_paths": sorted(report.relative_paths),
                    "run_ids": sorted(report.run_ids),
                    "artifact_ids": sorted(report.artifact_ids),
                }
            else:
                deleted = service.delete_reclaimable(quarantine_root=quarantine_root)
                result = {
                    "dry_run": False,
                    "removed_paths": deleted.removed_paths,
                    "removed_runs": deleted.removed_runs,
                    "removed_artifacts": deleted.removed_artifacts,
                    "quarantined_paths": deleted.quarantined_paths,
                }
            return self._snapshot(repository), result

    def add_dataset(
        self, root: str | Path, source_path: str | Path, name: str
    ) -> StudyExplorerSnapshot:
        clean_name = name.strip()
        if not clean_name:
            raise StudyRepositoryError("dataset name must not be empty")
        source = Path(source_path)
        data = source.read_bytes()
        revision_id = str(uuid4())
        relative_path = f"datasets/{revision_id}/{source.name}"
        with StudyRepository.open(root) as repository:
            destination = repository.root / relative_path
            _write_snapshot(destination, data)
            revision = DatasetRevision(
                revision_id,
                repository.study.study_id,
                clean_name,
                relative_path,
                sha256_bytes(data),
                len(data),
                SnapshotStatus.SNAPSHOTTED,
                datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            )
            try:
                repository.add_dataset_revision(revision)
            except (OSError, sqlite3.Error, StudyRepositoryError, ValueError):
                destination.unlink(missing_ok=True)
                destination.parent.rmdir()
                raise
            return self._snapshot(repository)

    def create_scenario_analysis(
        self, root: str | Path, model_revision_id: str, name: str
    ) -> CreatedAnalysis:
        clean_name = name.strip()
        if not clean_name:
            raise StudyRepositoryError("analysis name must not be empty")
        with StudyRepository.open(root) as repository:
            if repository.get_model_revision(model_revision_id) is None:
                raise StudyRepositoryError(
                    f"unknown model revision {model_revision_id}"
                )
            configuration = AnalysisConfiguration(
                str(uuid4()),
                repository.study.study_id,
                clean_name,
                AnalysisKind.SCENARIO,
                model_revision_id,
                (),
            )
            with repository.transaction():
                repository.add_configuration(configuration)
                repository.set_active_configuration(configuration.configuration_id)
            return CreatedAnalysis(
                self._snapshot(repository), configuration.configuration_id
            )

    def update_run_user_metadata(
        self,
        root: str | Path,
        run_id: str,
        simulation_name: str,
        notes: str | None,
    ) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            repository.set_run_user_metadata(
                RunUserMetadata(run_id, simulation_name.strip(), notes)
            )
            return self._snapshot(repository)

    def update_model_user_metadata(
        self,
        root: str | Path,
        model_revision_id: str,
        name: str,
        notes: str | None,
    ) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            repository.set_model_user_metadata(
                ModelUserMetadata(model_revision_id, name.strip(), notes)
            )
            return self._snapshot(repository)

    def rename_analysis(
        self, root: str | Path, configuration_id: str, name: str
    ) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            repository.rename_analysis(configuration_id, name)
            return self._snapshot(repository)

    def update_run_tags(
        self, root: str | Path, run_id: str, tags: tuple[str, ...]
    ) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            repository.set_run_tags(run_id, tags)
            return self._snapshot(repository)

    def update_saved_comparison_metadata(
        self, root: str | Path, comparison_id: str, name: str, notes: str | None
    ) -> StudyExplorerSnapshot:
        with StudyRepository.open(root) as repository:
            repository.update_saved_comparison_metadata(comparison_id, name, notes)
            return self._snapshot(repository)

    def copy_study(
        self, source: str | Path, destination: str | Path
    ) -> StudyExplorerSnapshot:
        with (
            StudyRepository.open(source) as repository,
            repository.copy_to(destination) as copied,
        ):
            return self._snapshot(copied)

    def keep_study(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        model_drafts: dict[str, str],
        analysis_draft: tuple[AnalysisConfiguration, int] | None,
    ) -> Path:
        """Publish a verified Study copy, including any live recovery drafts."""
        root = Path(source).resolve()
        destination = Path(destination).expanduser().absolute()
        target = destination.parent.resolve() / destination.name
        if target.is_relative_to(root):
            raise StudyRepositoryError("Choose a location outside the temporary Study.")
        if target.exists() or target.is_symlink():
            raise StudyRepositoryError(f"Study destination already exists: {target}")
        with TemporaryDirectory(
            prefix=f".{target.name}-", dir=target.parent
        ) as temporary:
            staged = Path(temporary) / "study"
            with (
                StudyRepository.open(root) as source_repository,
                source_repository.copy_to(staged) as copy,
            ):
                for revision_id, text in model_drafts.items():
                    identity = copy.model_identity_for_revision(revision_id)
                    current = copy.get_model_draft(identity.model_id)
                    copy.save_model_draft(
                        identity.model_id,
                        revision_id,
                        text,
                        expected_generation=0
                        if current is None
                        else current.generation,
                    )
                if analysis_draft is not None:
                    configuration, generation = analysis_draft
                    recovery = copy.get_analysis_recovery(
                        configuration.configuration_id
                    )
                    copy.save_analysis_recovery(
                        configuration.configuration_id,
                        configuration,
                        expected_generation=0
                        if recovery is None
                        else recovery.generation,
                        expected_configuration_generation=generation,
                    )
            verification = verify_study(staged)
            if not verification.ok:
                raise StudyRepositoryError("\n".join(verification.errors))
            if target.exists() or target.is_symlink():
                raise StudyRepositoryError(
                    f"Study destination already exists: {target}"
                )
            staged.rename(target)
            sync_directory(target.parent)
        return target

    def branch_from_draft(
        self,
        source: str | Path,
        destination: str | Path,
        name: str,
        *,
        configuration_id: str | None = None,
    ) -> StudyExplorerSnapshot:
        try:
            created = StudyLineageService().branch_from_draft(
                source, destination, name, configuration_id=configuration_id
            )
        except StudyLineageError as error:
            raise StudyRepositoryError(str(error)) from error
        with StudyRepository.open(destination) as repository:
            if created.study_id != repository.study.study_id:
                raise StudyRepositoryError("derived Study ID mismatch")
            return self._snapshot(repository)

    def branch_from_run(
        self,
        source: str | Path,
        run_id: str,
        destination: str | Path,
        name: str,
    ) -> StudyExplorerSnapshot:
        try:
            created = StudyLineageService().branch_from_run(
                source, run_id, destination, name
            )
        except StudyLineageError as error:
            raise StudyRepositoryError(str(error)) from error
        with StudyRepository.open(destination) as repository:
            if created.study_id != repository.study.study_id:
                raise StudyRepositoryError("derived Study ID mismatch")
            return self._snapshot(repository)

    def derive_for_mode_change(
        self,
        source: str | Path,
        kind: AnalysisKind,
        destination: str | Path,
        name: str,
    ) -> StudyExplorerSnapshot:
        try:
            created = StudyLineageService().derive_for_mode_change(
                source, kind, destination, name
            )
        except StudyLineageError as error:
            raise StudyRepositoryError(str(error)) from error
        with StudyRepository.open(destination) as repository:
            if created.study_id != repository.study.study_id:
                raise StudyRepositoryError("derived Study ID mismatch")
            return self._snapshot(repository)

    def preview_mode_change(
        self, source: str | Path, kind: AnalysisKind
    ) -> tuple[AnalysisConfiguration, tuple[str, ...]]:
        try:
            return StudyLineageService().preview_mode_change(source, kind)
        except StudyLineageError as error:
            raise StudyRepositoryError(str(error)) from error

    def search(
        self, snapshot: StudyExplorerSnapshot, query: str
    ) -> StudyExplorerSearchResult:
        """Return matching nodes with their ancestors retained for context."""
        terms = tuple(part.casefold() for part in query.split())
        if not terms:
            return StudyExplorerSearchResult(snapshot, 0)

        matches = 0

        def filtered(node: ExplorerNode) -> ExplorerNode | None:
            nonlocal matches
            searchable = " ".join(
                (
                    node.kind.value,
                    node.entity_id or "",
                    node.title,
                    node.detail,
                    node.description,
                    (node.related_id or "")
                    if node.kind is ExplorerNodeKind.ANALYSIS
                    else "",
                )
            ).casefold()
            node_matches = all(term in searchable for term in terms)
            if node_matches:
                matches += 1
            children = tuple(
                child_result
                for child in node.children
                if (child_result := filtered(child)) is not None
            )
            if not node_matches and not children:
                return None
            return replace(
                node,
                children=node.children
                if node_matches
                and node.kind
                in {
                    ExplorerNodeKind.MODEL,
                    ExplorerNodeKind.MODEL_REVISION,
                    ExplorerNodeKind.ANALYSIS,
                }
                else children,
            )

        groups = tuple(
            result
            for group in snapshot.groups
            if (result := filtered(group)) is not None
        )
        return StudyExplorerSearchResult(
            StudyExplorerSnapshot(
                study_id=snapshot.study_id,
                study_name=snapshot.study_name,
                study_kind=snapshot.study_kind,
                lifecycle_state=snapshot.lifecycle_state,
                root=snapshot.root,
                groups=groups,
                active_configuration_id=snapshot.active_configuration_id,
                run_count=snapshot.run_count,
            ),
            matches,
        )

    def _snapshot(self, repository: StudyRepository) -> StudyExplorerSnapshot:
        configurations = repository.list_configurations()
        runs = repository.run_history(limit=50)
        run_count = repository.count_runs()
        configurations_by_id = {
            configuration.configuration_id: configuration
            for configuration in configurations
        }
        visible_revisions = {
            item.revision_id: item
            for item in repository.list_model_revisions(include_run_snapshots=False)
        }
        saved_revisions = frozenset(visible_revisions)
        for configuration in configurations:
            if configuration.model_revision_id not in visible_revisions:
                referenced = repository.get_model_revision(
                    configuration.model_revision_id
                )
                if referenced is not None:
                    visible_revisions[referenced.revision_id] = referenced
        revisions_by_model: dict[str, list[ModelRevision]] = {}
        for revision in visible_revisions.values():
            owner = repository.model_identity_for_revision(revision.revision_id)
            revisions_by_model.setdefault(owner.model_id, []).append(revision)
        active_id = repository.active_configuration_id()
        active_configuration = next(
            (item for item in configurations if item.configuration_id == active_id),
            None,
        )
        if active_configuration is None and runs:
            active_configuration = configurations_by_id.get(runs[0].configuration_id)
        if active_configuration is None and configurations:
            active_configuration = min(
                configurations,
                key=lambda item: (
                    item.kind is not AnalysisKind.SCENARIO,
                    item.name.casefold(),
                    item.configuration_id,
                ),
            )
        dataset_revisions = repository.list_dataset_revisions()
        datasets_by_id = {
            revision.revision_id: revision for revision in dataset_revisions
        }
        by_revision: dict[str, list[ExplorerNode]] = {}
        for configuration in configurations:
            detail = analysis_mode_label(configuration.kind)
            if configuration == active_configuration:
                detail += " · Current"
            by_revision.setdefault(configuration.model_revision_id, []).append(
                ExplorerNode(
                    ExplorerNodeKind.ANALYSIS,
                    configuration.configuration_id,
                    configuration.name,
                    detail,
                    _analysis_version_nodes(repository, configuration.configuration_id),
                    related_id=configuration.kind.value,
                )
            )
        current_nodes = _human_ordered_nodes(
            _model_node(repository, model_id, revisions, saved_revisions, by_revision)
            for model_id, revisions in revisions_by_model.items()
        )
        run_nodes = tuple(
            self._run_node(
                repository,
                run,
                configurations_by_id,
                datasets_by_id,
                include_artifacts=run_count <= 50,
            )
            for run in runs
        )
        groups = (
            *current_nodes,
            *self._comparison_groups(repository),
            ExplorerNode(
                ExplorerNodeKind.GROUP,
                None,
                "Run History",
                _item_count(run_count)
                if run_count <= 50
                else f"Latest 50 of {run_count} Runs",
                run_nodes,
                _group_description("Runs", len(run_nodes)),
            ),
        )
        return StudyExplorerSnapshot(
            study_id=repository.study.study_id,
            study_name=repository.study.name,
            study_kind=repository.study.analysis_kind,
            lifecycle_state=repository.study.lifecycle_state,
            root=str(repository.root),
            groups=groups,
            active_configuration_id=(
                active_configuration.configuration_id if active_configuration else None
            ),
            run_count=run_count,
        )

    @staticmethod
    def _comparison_groups(
        repository: StudyRepository,
    ) -> tuple[ExplorerNode, ...]:
        """Show the newest saved comparisons; absent until one is saved."""
        total = repository.count_saved_comparisons()
        if total == 0:
            return ()
        nodes: list[ExplorerNode] = []
        for comparison in repository.saved_comparisons(limit=50):
            latest = repository.latest_comparison_revision(comparison.comparison_id)
            if latest is None:
                raise StudyRepositoryError(
                    f"saved comparison {comparison.comparison_id} has no revisions"
                )
            revisions = repository.count_comparison_revisions(
                comparison_id=comparison.comparison_id
            )
            names = []
            for run_id in (latest.baseline_run_id, latest.variant_run_id):
                metadata = repository.get_run_user_metadata(run_id)
                names.append(run_id if metadata is None else metadata.simulation_name)
            nodes.append(
                ExplorerNode(
                    ExplorerNodeKind.COMPARISON,
                    comparison.comparison_id,
                    comparison.name,
                    " · ".join(
                        (
                            "Trajectories"
                            if comparison.kind is ComparisonKind.SCENARIO
                            else "Distributions",
                            " ↔ ".join(names),
                            "1 revision"
                            if revisions == 1
                            else f"{revisions} revisions",
                            f"saved {_friendly_date(latest.created_at)}",
                        )
                    ),
                    description="" if comparison.notes is None else comparison.notes,
                    related_id=latest.revision_id,
                )
            )
        return (
            ExplorerNode(
                ExplorerNodeKind.GROUP,
                None,
                "Saved Comparisons",
                _item_count(total) if total <= 50 else f"Latest 50 of {total}",
                tuple(nodes),
                _group_description("saved comparisons", len(nodes)),
            ),
        )

    @staticmethod
    def _run_node(
        repository: StudyRepository,
        run: RunRecord,
        configurations: dict[str, AnalysisConfiguration],
        datasets: dict[str, DatasetRevision],
        *,
        include_artifacts: bool = True,
    ) -> ExplorerNode:
        artifacts = tuple(
            ExplorerNode(
                ExplorerNodeKind.ARTIFACT,
                artifact.artifact_id,
                _friendly_words(artifact.role),
                f"{artifact.media_type} · {_friendly_size(artifact.byte_count)}",
                related_id=run.run_id,
            )
            for artifact in (
                repository.find_artifacts(run.run_id) if include_artifacts else ()
            )
        )
        configuration = configurations.get(run.configuration_id)
        if configuration is None:
            raise StudyRepositoryError(
                f"Run {run.run_id} references a missing analysis configuration"
            )
        analysis_name = configuration.name
        try:
            captured_inputs = ArtifactPublicationService(repository).inspect_inputs(
                run.run_id, verify_files=False
            )
        except (ArtifactPublicationError, OSError, ValueError):
            captured_inputs = None
        input_nodes = tuple(
            ExplorerNode(
                ExplorerNodeKind.RUN_COMPONENT,
                run.run_id,
                datasets[captured.revision_id].name
                if captured.revision_id in datasets
                else captured.logical_path,
                "Frozen input snapshot",
                related_id="Resolved inputs",
            )
            for captured in (
                () if captured_inputs is None else captured_inputs.manifest.files
            )
            if captured.role in {InputRole.DATASET, InputRole.ARTIFACT}
        )
        components = (
            ExplorerNode(
                ExplorerNodeKind.RUN_COMPONENT,
                run.run_id,
                "Model snapshot",
                "Captured with this Run",
                related_id="Resolved inputs",
            ),
            ExplorerNode(
                ExplorerNodeKind.RUN_COMPONENT,
                run.run_id,
                "Analysis settings",
                f"{analysis_name} · "
                + (
                    "Captured settings unavailable"
                    if captured_inputs is None
                    else _friendly_words(captured_inputs.configuration.task.kind.value)
                ),
                related_id="Resolved inputs",
            ),
            ExplorerNode(
                ExplorerNodeKind.RUN_COMPONENT,
                run.run_id,
                "Input snapshots",
                "Frozen input metadata unavailable"
                if captured_inputs is None
                else _item_count(len(input_nodes)),
                input_nodes,
                related_id="Resolved inputs",
            ),
            ExplorerNode(
                ExplorerNodeKind.RUN_COMPONENT,
                run.run_id,
                "Outputs",
                _item_count(
                    len(artifacts)
                    if include_artifacts
                    else repository.count_artifacts(run.run_id)
                ),
                artifacts,
                related_id="Artifacts",
            ),
            ExplorerNode(
                ExplorerNodeKind.RUN_COMPONENT,
                run.run_id,
                "Environment & provenance",
                "Captured with this Run",
                related_id="Environment",
            ),
        )
        metadata = repository.get_run_user_metadata(run.run_id)
        title = (
            metadata.simulation_name if metadata is not None else f"{analysis_name} Run"
        )
        timing = _friendly_date(run.created_at)
        if run.finished_at is not None:
            timing = f"{timing} · {_friendly_duration(run.created_at, run.finished_at)}"
        tags = repository.get_tags(run.run_id)
        return ExplorerNode(
            ExplorerNodeKind.RUN,
            run.run_id,
            title,
            # The state stays first; Workbench actions read it from this prefix.
            f"{_friendly_words(run.state.value)} · Analysis: {analysis_name} · "
            f"{timing}{_tag_summary(tags)}",
            components,
            "" if metadata is None or metadata.notes is None else metadata.notes,
            run.configuration_id,
            configuration.kind is AnalysisKind.SCENARIO,
            captured_inputs is not None
            and captured_inputs.configuration.task.kind in REPLAYABLE_KINDS
            and run.state
            in {
                RunState.COMPLETED,
                RunState.FAILED,
                RunState.CANCELLED,
                RunState.INTERRUPTED,
            },
            tags,
        )


def _tag_summary(tags: tuple[str, ...]) -> str:
    labels = tuple(tag for tag in tags if tag != BOOKMARK_TAG)
    return ("" if BOOKMARK_TAG not in tags else " · ★ Bookmarked") + (
        f" · Tags: {', '.join(labels)}" if labels else ""
    )


def _verified_input(path: Path, byte_count: int, digest: str) -> bytes:
    data = path.read_bytes()
    if len(data) != byte_count or sha256_bytes(data) != digest:
        raise StudyRepositoryError(f"Input checksum mismatch for {path.name}.")
    return data


def _bound_datasets(
    repository: StudyRepository, task: DeclaredTask
) -> tuple[DatasetRevision, ...]:
    paths = task.template.required_dataset_paths
    if len(task.dataset_revision_ids) != len(paths):
        raise StudyRepositoryError(
            "Select one dataset revision for each required file."
        )
    if len(set(task.dataset_revision_ids)) != len(paths):
        raise StudyRepositoryError(
            "Select a distinct dataset revision for each required file."
        )
    datasets: list[DatasetRevision] = []
    for path, identifier in zip(paths, task.dataset_revision_ids, strict=True):
        dataset = repository.get_dataset_revision(identifier)
        filename = Path(path).name
        if (
            dataset is None
            or dataset.snapshot_status is not SnapshotStatus.SNAPSHOTTED
            or Path(dataset.source_path).name != filename
        ):
            raise StudyRepositoryError(
                f"{path!r} requires a verified snapshot of {filename!r}."
            )
        datasets.append(dataset)
    return tuple(datasets)


def _save_declared_configuration(
    repository: StudyRepository,
    task: DeclaredTask,
    name: str,
    *,
    reuse_existing: bool = False,
) -> str:
    kind = task.template.kind
    if repository.study.lifecycle_state is StudyLifecycleState.ARCHIVED:
        raise StudyRepositoryError("Restore this Study before running a task.")
    datasets = _bound_datasets(repository, task)
    values = [ConfigurationValue("task", task.template.task_name)]
    if kind is AnalysisKind.ENSEMBLE:
        values.append(
            ConfigurationValue("dataset_revision_id", datasets[0].revision_id)
        )
    elif kind is AnalysisKind.ESTIMATION:
        values.extend(
            ConfigurationValue(f"dataset_revision_id:{path}", dataset.revision_id)
            for path, dataset in zip(
                task.template.required_dataset_paths, datasets, strict=True
            )
        )
    candidate = AnalysisConfiguration(
        str(uuid4()),
        repository.study.study_id,
        name,
        kind,
        task.model_revision_id,
        tuple(values),
    )
    if kind is AnalysisKind.ESTIMATION:
        EstimationAnalysisConfigurationService().inspect_configuration(
            repository, candidate
        )
    elif kind is not AnalysisKind.SCENARIO:
        ForwardAnalysisConfigurationService().inspect_configuration(
            repository, candidate
        )
    with repository.transaction():
        existing = (
            next(
                (
                    saved
                    for saved in repository.list_configurations()
                    if saved.model_revision_id == candidate.model_revision_id
                    and saved.kind is kind
                    and saved.values == candidate.values
                ),
                None,
            )
            if reuse_existing
            else None
        )
        configuration = existing or candidate
        if existing is None:
            repository.add_configuration(configuration)
        repository.set_active_configuration(configuration.configuration_id)
    return configuration.configuration_id


def _declared_task_node(
    snapshot: StudyExplorerSnapshot,
    model_revision_id: str,
    template: AnalysisTemplate,
    datasets: tuple[DatasetRevision, ...],
    verified: dict[str, bool],
) -> ExplorerNode:
    issues: list[str] = []
    bindings: list[str] = []
    for logical_path in template.required_dataset_paths:
        filename = Path(logical_path).name
        matches: list[str] = []
        for dataset in datasets:
            if (
                dataset.snapshot_status is not SnapshotStatus.SNAPSHOTTED
                or Path(dataset.source_path).name != filename
            ):
                continue
            key = dataset.revision_id
            if key not in verified:
                path = Path(snapshot.root) / dataset.source_path
                try:
                    verified[key] = (
                        path.stat().st_size == dataset.byte_count
                        and sha256_file(path) == dataset.sha256
                    )
                except OSError:
                    verified[key] = False
            if verified[key]:
                matches.append(key)
        if not matches:
            issues.append(f"Import a verified snapshot of {logical_path}.")
        elif len(matches) > 1 or matches[0] in bindings:
            issues.append(f"Choose the dataset revision for {logical_path}.")
        else:
            bindings.append(matches[0])
    linked = template.kind is not snapshot.study_kind
    if snapshot.lifecycle_state is StudyLifecycleState.ARCHIVED:
        detail = "Archived Study"
    elif issues:
        detail = "Needs data"
    else:
        detail = "Linked Study" if linked else "Ready"
    return ExplorerNode(
        ExplorerNodeKind.DECLARED_TASK,
        None,
        template.task_name,
        f"{analysis_mode_label(template.kind)} · {detail}",
        description="\n".join(issues),
        related_id=model_revision_id,
        declared_task=DeclaredTask(
            model_revision_id, template, tuple(bindings), tuple(issues)
        ),
    )


def _model_node(
    repository: StudyRepository,
    model_id: str,
    revisions: list[ModelRevision],
    saved_revisions: frozenset[str],
    analyses: dict[str, list[ExplorerNode]],
) -> ExplorerNode:
    ordered = sorted(
        revisions,
        key=lambda revision: (
            revision.revision_id in saved_revisions,
            revision.created_at,
            revision.revision_id,
        ),
        reverse=True,
    )
    nodes: list[ExplorerNode] = []
    for revision in ordered:
        metadata = repository.get_model_user_metadata(revision.revision_id)
        if metadata is None:
            raise StudyRepositoryError(
                f"model revision {revision.revision_id} has no model metadata"
            )
        nodes.append(
            ExplorerNode(
                ExplorerNodeKind.MODEL_REVISION,
                revision.revision_id,
                metadata.name,
                _friendly_date(revision.created_at),
                description=metadata.notes or "",
            )
        )
    current, *earlier = nodes
    children = _human_ordered_nodes(
        analysis
        for revision in ordered
        for analysis in analyses.get(revision.revision_id, ())
    )
    if earlier:
        children += (
            ExplorerNode(
                ExplorerNodeKind.GROUP,
                None,
                "Earlier model revisions",
                _item_count(len(earlier)),
                tuple(earlier),
                related_id=model_id,
            ),
        )
    return replace(
        current,
        kind=ExplorerNodeKind.MODEL,
        detail="Model",
        children=children,
        related_id=model_id,
    )


def _analysis_version_nodes(
    repository: StudyRepository, configuration_id: str
) -> tuple[ExplorerNode, ...]:
    nodes: list[ExplorerNode] = []
    for version in repository.analysis_versions(configuration_id):
        metadata = repository.get_analysis_version_metadata(version.version_id)
        if metadata is None:
            raise StudyRepositoryError("Analysis version has no label metadata")
        nodes.append(
            ExplorerNode(
                ExplorerNodeKind.ANALYSIS_VERSION,
                version.version_id,
                metadata.label,
                _friendly_date(version.created_at),
                description=metadata.notes or "",
                related_id=configuration_id,
            )
        )
    return tuple(nodes)


def analysis_mode_label(kind: AnalysisKind) -> str:
    return {
        AnalysisKind.SCENARIO: "Scenario",
        AnalysisKind.ENSEMBLE: "Ensemble",
        AnalysisKind.MONTE_CARLO: "Monte Carlo",
        AnalysisKind.SENSITIVITY: "Sensitivity",
        AnalysisKind.ESTIMATION: "Estimation",
        AnalysisKind.POSTERIOR_PREDICTIVE: "Posterior predictive",
    }[kind]


def _friendly_words(value: str) -> str:
    return value.replace("_", " ").capitalize()


def _human_ordered_nodes(nodes: Iterable[ExplorerNode]) -> tuple[ExplorerNode, ...]:
    return tuple(
        sorted(
            nodes,
            key=lambda node: (
                node.title.casefold(),
                node.title,
                "" if node.entity_id is None else node.entity_id,
            ),
        )
    )


def _friendly_date(value: str) -> str:
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return timestamp.strftime("%b %d, %Y %H:%M UTC")


def _friendly_size(byte_count: int) -> str:
    if byte_count < 1_000:
        return f"{byte_count} bytes"
    if byte_count < 1_000_000:
        return f"{byte_count / 1_000:.1f} kB"
    return f"{byte_count / 1_000_000:.1f} MB"


def _friendly_duration(start: str, finish: str) -> str:
    started = datetime.fromisoformat(start.replace("Z", "+00:00"))
    finished = datetime.fromisoformat(finish.replace("Z", "+00:00"))
    seconds = int((finished - started).total_seconds())
    minutes, remaining = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {remaining}s"
    if minutes:
        return f"{minutes}m {remaining}s"
    return f"{remaining}s"


def _item_count(count: int) -> str:
    return f"{count} item" if count == 1 else f"{count} items"


def _group_description(entity: str, count: int) -> str:
    if count == 0:
        if entity == "Runs":
            return "No Runs yet. Open a saved analysis and run it to create history."
        return f"No {entity} yet. Use the available action below to get started."
    return f"Browse the Study's {entity} and select an item to see available actions."


def explorer_nodes(
    snapshot: StudyExplorerSnapshot,
    kind: ExplorerNodeKind,
    *other_kinds: ExplorerNodeKind,
) -> tuple[ExplorerNode, ...]:
    """Return nodes of the requested kinds independently of their positions."""
    kinds = (kind, *other_kinds)

    def descendants(node: ExplorerNode) -> tuple[ExplorerNode, ...]:
        nested = tuple(child for item in node.children for child in descendants(item))
        return ((node,) if node.kind in kinds else ()) + nested

    return tuple(node for group in snapshot.groups for node in descendants(group))


def _write_snapshot(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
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
