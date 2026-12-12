"""Shared lifecycle for provenance-complete Study Run execution."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym.compiler.source_context import SOURCE_CLOSURE_PATH, frozen_source_context
from kinedym.reproducibility import (
    ReproducibilityEnvironment,
    capture_reproducibility_environment,
)
from kinedym.result_bundle import sha256_bytes
from kinedym.run_ownership import RunLease
from kinedym.study_models import (
    RunRecord,
    RunState,
    RunUserMetadata,
    StudyModelError,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import (
    DeclaredInputGuard,
    InputRole,
    InputSnapshotService,
    ResolvedExecutionConfiguration,
    RunInputManifest,
    SnapshotError,
    SnapshotSource,
    SnapshottedFile,
    _staging_path,
)


@dataclass(frozen=True, slots=True)
class StudyRunContext:
    run: RunRecord
    input_manifest: RunInputManifest
    input_guard: DeclaredInputGuard
    owner: RunLease | None = None

    @contextmanager
    def source_context(self, root: Path) -> Iterator[None]:
        primary = next(
            f for f in self.input_manifest.files if f.role is InputRole.MODEL_SOURCE
        )
        closure = next(
            (
                f
                for f in self.input_manifest.files
                if f.logical_path == SOURCE_CLOSURE_PATH and f.role is InputRole.INCLUDE
            ),
            None,
        )
        with frozen_source_context(
            self.read_input(root, primary),
            None if closure is None else self.read_input(root, closure),
        ):
            yield

    def read_input(self, root: Path, captured: SnapshottedFile) -> bytes:
        """Read and verify a declared frozen input before artifact publication."""
        if self.run.run_id != self.input_manifest.run_id:
            raise SnapshotError(
                "Run context and input manifest refer to different Runs"
            )
        return read_captured_input(root, self.input_manifest, captured, published=False)


def read_captured_input(
    root: Path,
    manifest: RunInputManifest,
    captured: SnapshottedFile,
    *,
    published: bool,
) -> bytes:
    """Read a declared Run input and check its captured bytes."""
    if captured not in manifest.files:
        raise SnapshotError("input is not declared in this Run manifest")
    staged = _staging_path(root, manifest.run_id, captured.snapshot_path)
    path = root / captured.snapshot_path if published else staged
    if path.is_symlink() or any(
        (root / parent).is_symlink() for parent in path.relative_to(root).parents
    ):
        raise SnapshotError("frozen input must not use symlinks")
    data = path.read_bytes()
    if len(data) != captured.byte_count or sha256_bytes(data) != captured.sha256:
        raise SnapshotError("frozen input checksum mismatch")
    return data


class StudyRunLifecycleService:
    """Apply one consistent snapshot and state protocol across front ends."""

    def begin(
        self,
        repository: StudyRepository,
        configuration: ResolvedExecutionConfiguration,
        sources: tuple[SnapshotSource, ...],
        *,
        project_root: str | Path,
        run_id: str | None = None,
        simulation_name: str | None = None,
        notes: str | None = None,
        environment: ReproducibilityEnvironment | None = None,
    ) -> StudyRunContext:
        saved_configuration = repository.get_configuration(
            configuration.configuration_id
        )
        if saved_configuration is None:
            raise StudyRepositoryError(
                f"unknown configuration {configuration.configuration_id}"
            )
        execution_id = str(uuid4()) if run_id is None else run_id
        if repository.get_run(execution_id) is not None:
            raise StudyRepositoryError(
                "Run ID is already registered; reruns require a new ID"
            )
        owner = RunLease.acquire(repository.root, execution_id)
        if owner is None:
            raise StudyRepositoryError("Run is owned by another executor")
        manifest, guard = InputSnapshotService(repository).snapshot(
            execution_id,
            configuration,
            sources,
            capture_reproducibility_environment(project_root)
            if environment is None
            else environment,
        )
        run = RunRecord(
            execution_id,
            repository.study.study_id,
            configuration.configuration_id,
            RunState.QUEUED,
            _utc_now(),
            manifest.reproducibility_digest,
        )
        repository.add_run(
            run,
            RunUserMetadata(
                run.run_id,
                f"{saved_configuration.name} Run"
                if simulation_name is None
                else simulation_name,
                notes,
            ),
        )
        running = replace(run, state=RunState.RUNNING)
        repository.update_run(running)
        return StudyRunContext(running, manifest, guard, owner)

    def stage(self, repository: StudyRepository, run_id: str) -> RunRecord:
        return self._transition(
            repository, run_id, expected=RunState.RUNNING, target=RunState.STAGING
        )

    def fail(self, repository: StudyRepository, run_id: str) -> RunRecord:
        run = _run(repository, run_id)
        if run.state in {RunState.COMPLETED, RunState.FAILED}:
            return run
        if run.state not in {
            RunState.QUEUED,
            RunState.VALIDATING,
            RunState.RUNNING,
            RunState.STAGING,
            RunState.CANCELLING,
        }:
            raise StudyModelError(
                f"cannot fail Run {run_id} from state {run.state.value}"
            )
        failed = replace(run, state=RunState.FAILED, finished_at=_utc_now())
        repository.update_run(failed)
        return failed

    def interrupt(self, repository: StudyRepository, run_id: str) -> RunRecord:
        run = _run(repository, run_id)
        if run.state in {
            RunState.COMPLETED,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.INTERRUPTED,
        }:
            return run
        interrupted = replace(run, state=RunState.INTERRUPTED, finished_at=_utc_now())
        repository.update_run(interrupted)
        return interrupted

    @staticmethod
    def _transition(
        repository: StudyRepository,
        run_id: str,
        *,
        expected: RunState,
        target: RunState,
    ) -> RunRecord:
        run = _run(repository, run_id)
        if run.state is not expected:
            raise StudyModelError(
                f"Run {run_id} must be {expected.value}, not {run.state.value}"
            )
        changed = replace(run, state=target)
        repository.update_run(changed)
        return changed


def _run(repository: StudyRepository, run_id: str) -> RunRecord:
    run = repository.get_run(run_id)
    if run is None:
        raise StudyRepositoryError(f"unknown Run {run_id}")
    return run


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
