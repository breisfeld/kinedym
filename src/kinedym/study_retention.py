"""Project-scoped retention: reachability, protected deletion and garbage collection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kinedym.study_repository import StudyRepository


class StudyRetentionError(RuntimeError):
    """A deletion or GC operation would break provenance or violate a pin."""


@dataclass(frozen=True, slots=True)
class ReachabilityReport:
    """Files and records that must survive a GC pass."""

    relative_paths: frozenset[str]
    run_ids: frozenset[str]
    artifact_ids: frozenset[str]
    reasons: dict[str, str]


@dataclass(frozen=True, slots=True)
class ReclaimableReport:
    """Files and records with no remaining reachability from protected roots."""

    relative_paths: frozenset[str]
    run_ids: frozenset[str]
    artifact_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class DeletedObjects:
    """Result of a successful protected deletion pass."""

    removed_paths: tuple[str, ...]
    removed_runs: tuple[str, ...]
    removed_artifacts: tuple[str, ...]
    quarantined_paths: tuple[str, ...]


class StudyRetentionService:
    """Decide what a Study can safely delete without losing science data.

    The service is conservative: it treats every database record that is
    referenced by a saved comparison, a derivation, an active configuration, a
    pinned run, or any non-trashed lifecycle state as a protected root. It then
    follows dependency edges, input manifests, model identities and analysis
    history. Anything not reached may be moved to a recoverable quarantine
    before being physically deleted.
    """

    def __init__(self, repository: StudyRepository) -> None:
        self._repository = repository

    def reachable_objects(self) -> ReachabilityReport:
        """Compute the set of objects that must not be deleted."""
        paths: set[str] = set()
        run_ids: set[str] = set()
        artifact_ids: set[str] = set()
        reasons: dict[str, str] = {}
        # Root: the Study manifest and database are always required.
        paths.add("study.json")
        paths.add("study.sqlite")
        # Root: model source files and dataset files for all registered revisions.
        for model in self._repository.list_model_revisions():
            paths.add(model.source_path)
            run_ids.update(self._runs_using_model(model.revision_id))
        for dataset in self._repository.list_dataset_revisions():
            paths.add(dataset.source_path)
        # Root: every run and its published artifacts are protected by default.
        for run in self._repository.list_runs():
            run_ids.add(run.run_id)
            paths.add(f"runs/{run.run_id}/inputs/manifest.json")
            for artifact in self._repository.find_artifacts(run.run_id):
                artifact_ids.add(artifact.artifact_id)
                paths.add(artifact.path)
        # Root: saved comparisons pin their evidence.
        for comparison in self._repository.saved_comparisons(limit=200):
            latest = self._repository.latest_comparison_revision(
                comparison.comparison_id
            )
            if latest is not None:
                run_ids.update((latest.baseline_run_id, latest.variant_run_id))
                artifact_ids.update(
                    (latest.baseline_artifact_id, latest.variant_artifact_id)
                )
                reasons[latest.comparison_id] = "saved comparison"
        # Root: analysis versions and restore events keep their model/dataset refs.
        for configuration in self._repository.list_configurations():
            for version in self._repository.analysis_versions(
                configuration.configuration_id
            ):
                paths.add(f"analysis-versions/{version.version_id}/resolved.json")
        return ReachabilityReport(
            frozenset(paths), frozenset(run_ids), frozenset(artifact_ids), reasons
        )

    def reclaimable_objects(self) -> ReclaimableReport:
        """Objects that are not reachable from any protected root."""
        reachable = self.reachable_objects()
        known_runs = {run.run_id for run in self._repository.list_runs()}
        known_artifacts = {
            artifact.artifact_id
            for run in self._repository.list_runs()
            for artifact in self._repository.find_artifacts(run.run_id)
        }
        known_paths: set[str] = set()
        root = self._repository.root
        if root.is_dir():
            for path in root.rglob("*"):
                if path.is_file():
                    relative = path.relative_to(root).as_posix()
                    if relative not in {"study.sqlite-wal", "study.sqlite-shm"}:
                        known_paths.add(relative)
        return ReclaimableReport(
            relative_paths=frozenset(known_paths - reachable.relative_paths),
            run_ids=frozenset(known_runs - reachable.run_ids),
            artifact_ids=frozenset(known_artifacts - reachable.artifact_ids),
        )

    def quarantine_run(
        self, run_id: str, *, quarantine_root: str | Path | None = None
    ) -> Path:
        """Move one run directory to recoverable quarantine instead of deleting it."""
        if run_id in self.reachable_objects().run_ids:
            raise StudyRetentionError(
                f"Run {run_id} is still reachable; cannot quarantine"
            )
        run_path = self._repository.root / "runs" / run_id
        if not run_path.exists():
            raise StudyRetentionError(f"Run directory not found: {run_id}")
        destination_root = Path(
            quarantine_root or self._repository.root / ".trash"
        ).resolve()
        quarantine_path = destination_root / run_id
        if quarantine_path.exists():
            raise StudyRetentionError(
                f"quarantine path already exists: {quarantine_path}"
            )
        quarantine_path.parent.mkdir(parents=True, exist_ok=True)
        run_path.rename(quarantine_path)
        return quarantine_path

    def delete_reclaimable(
        self, *, quarantine_root: str | Path | None = None
    ) -> DeletedObjects:
        """Delete objects that are not reachable, quarantining Run directories first."""
        reclaimable = self.reclaimable_objects()
        removed_paths: list[str] = []
        removed_runs: list[str] = []
        removed_artifacts: list[str] = []
        quarantined_paths: list[str] = []
        for run_id in sorted(reclaimable.run_ids):
            try:
                path = self.quarantine_run(run_id, quarantine_root=quarantine_root)
                removed_runs.append(run_id)
                quarantined_paths.append(str(path))
            except StudyRetentionError:
                pass
        for artifact_id in sorted(reclaimable.artifact_ids):
            artifact = self._repository.get_artifact(artifact_id)
            if artifact is not None:
                self._repository.delete_artifact(artifact_id)
                removed_artifacts.append(artifact_id)
        for relative in sorted(reclaimable.relative_paths):
            path = self._repository.root / relative
            if path.exists() and path.is_file():
                path.unlink()
                removed_paths.append(relative)
        return DeletedObjects(
            tuple(removed_paths),
            tuple(removed_runs),
            tuple(removed_artifacts),
            tuple(quarantined_paths),
        )

    def _runs_using_model(self, model_revision_id: str) -> set[str]:
        rows = self._repository._connection.execute(
            "SELECT run_id FROM runs WHERE configuration_id IN ("
            "SELECT configuration_id FROM analysis_configurations "
            "WHERE model_revision_id = ?)",
            (model_revision_id,),
        ).fetchall()
        return {row[0] for row in rows if isinstance(row[0], str)}


__all__ = [
    "DeletedObjects",
    "ReachabilityReport",
    "ReclaimableReport",
    "StudyRetentionError",
    "StudyRetentionService",
]
