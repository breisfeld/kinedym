"""Verified, framework-neutral detail model for one Study Run."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from kinedym.reproducibility import ReproducibilityEnvironment
from kinedym.study_artifacts import (
    ArtifactPublicationError,
    ArtifactPublicationService,
    RunInputInspection,
)
from kinedym.study_models import (
    RunDerivation,
    RunRecord,
    RunState,
    RunUserMetadata,
    StudyArtifact,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import (
    ResolvedExecutionConfiguration,
    RunInputManifest,
)


class IntegrityState(StrEnum):
    """Whether persisted Run output is safe to use as scientific evidence."""

    VERIFIED = "verified"
    CORRUPT = "corrupt"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class ArtifactDetail:
    artifact: StudyArtifact
    integrity: IntegrityState
    detail: str


@dataclass(frozen=True, slots=True)
class PartialFileDetail:
    """Observed unpublished bytes, without an invented artifact ID or checksum."""

    path: str
    byte_count: int
    text_preview: str | None
    preview_truncated: bool


@dataclass(frozen=True, slots=True)
class RunDetail:
    run: RunRecord
    configuration_name: str
    model_name: str
    user_metadata: RunUserMetadata | None
    integrity: IntegrityState
    integrity_detail: str
    artifacts: tuple[ArtifactDetail, ...]
    input_manifest: RunInputManifest | None
    resolved_configuration: ResolvedExecutionConfiguration | None
    environment: ReproducibilityEnvironment | None
    input_integrity: IntegrityState = IntegrityState.INCOMPLETE
    input_integrity_detail: str = "Frozen inputs have not been verified."
    partial_files: tuple[PartialFileDetail, ...] = ()
    inspection_warnings: tuple[str, ...] = ()
    derivation: RunDerivation | None = None


class RunDetailService:
    """Inspect frozen inputs independently from completed scientific outputs."""

    def load(self, study_root: str | Path, run_id: str) -> RunDetail:
        with StudyRepository.open(study_root) as repository:
            run = repository.get_run(run_id)
            if run is None:
                raise StudyRepositoryError(f"unknown Run {run_id}")
            configuration = repository.get_configuration(run.configuration_id)
            configuration_name = (
                run.configuration_id if configuration is None else configuration.name
            )
            model_name = "Unavailable (frozen inputs not verified)"
            user_metadata = repository.get_run_user_metadata(run_id)
            derivation = repository.derivation_for_run(run_id)
            artifacts = repository.find_artifacts(run_id)
            if run.state is not RunState.COMPLETED:
                detail = RunDetail(
                    run,
                    configuration_name,
                    model_name,
                    user_metadata,
                    IntegrityState.INCOMPLETE,
                    f"Run is {run.state.value}; no completed publication is trusted.",
                    tuple(
                        ArtifactDetail(
                            artifact,
                            IntegrityState.INCOMPLETE,
                            "Artifact belongs to an incomplete Run.",
                        )
                        for artifact in artifacts
                    ),
                    None,
                    None,
                    None,
                    derivation=derivation,
                )
                return self._incomplete(repository, detail)
            try:
                publication = ArtifactPublicationService(repository).verify_published(
                    run_id
                )
                published_by_id = {
                    artifact.artifact_id: artifact for artifact in publication.artifacts
                }
                indexed_by_id = {
                    artifact.artifact_id: artifact for artifact in artifacts
                }
                if published_by_id != indexed_by_id:
                    raise ArtifactPublicationError(
                        "publication artifacts differ from the database index"
                    )
                inputs = ArtifactPublicationService(repository).inspect_inputs(
                    run_id, verify_files=False
                )
            except (ArtifactPublicationError, OSError, ValueError) as error:
                error_detail = str(error)
                return RunDetail(
                    run,
                    configuration_name,
                    model_name,
                    user_metadata,
                    IntegrityState.CORRUPT,
                    error_detail,
                    tuple(
                        ArtifactDetail(artifact, IntegrityState.CORRUPT, error_detail)
                        for artifact in artifacts
                    ),
                    None,
                    None,
                    None,
                    IntegrityState.INCOMPLETE,
                    "Inputs unavailable because publication verification failed.",
                    derivation=derivation,
                )
            captured_model_metadata = repository.get_model_user_metadata(
                inputs.configuration.model_revision_id
            )
            if captured_model_metadata is not None:
                model_name = captured_model_metadata.name
            else:
                model_name = inputs.configuration.task.model
            return RunDetail(
                run,
                configuration_name,
                model_name,
                user_metadata,
                IntegrityState.VERIFIED,
                "Publication manifest, inputs, and artifacts match their hashes.",
                tuple(
                    ArtifactDetail(
                        artifact,
                        IntegrityState.VERIFIED,
                        "Byte count and SHA-256 verified.",
                    )
                    for artifact in artifacts
                ),
                inputs.manifest,
                inputs.configuration,
                inputs.environment,
                IntegrityState.VERIFIED,
                "Frozen input metadata and bytes match the Run submission.",
                derivation=derivation,
            )

    @staticmethod
    def _incomplete(repository: StudyRepository, detail: RunDetail) -> RunDetail:
        inputs: RunInputInspection | None = None
        try:
            inputs = ArtifactPublicationService(repository).inspect_inputs(
                detail.run.run_id
            )
            input_integrity = IntegrityState.VERIFIED
            input_detail = "Frozen input metadata and bytes match the Run submission."
        except (ArtifactPublicationError, OSError, ValueError) as error:
            input_integrity = IntegrityState.CORRUPT
            input_detail = str(error)
        partial_files, warnings = _partial_files(repository.root, detail.run.run_id)
        metadata = (
            None
            if inputs is None
            else repository.get_model_user_metadata(
                inputs.configuration.model_revision_id
            )
        )
        return replace(
            detail,
            model_name=(
                detail.model_name
                if inputs is None
                else inputs.configuration.task.model
                if metadata is None
                else metadata.name
            ),
            input_manifest=None if inputs is None else inputs.manifest,
            resolved_configuration=None if inputs is None else inputs.configuration,
            environment=None if inputs is None else inputs.environment,
            input_integrity=input_integrity,
            input_integrity_detail=input_detail,
            partial_files=partial_files,
            inspection_warnings=warnings,
        )


def _partial_files(
    root: Path, run_id: str
) -> tuple[tuple[PartialFileDetail, ...], tuple[str, ...]]:
    """Bound directory work and text reads; never deserialize binary checkpoints."""
    files: list[PartialFileDetail] = []
    warnings: list[str] = []
    remaining_entries = 200
    preview_budget = 65536
    for directory in (root / ".staging" / run_id, root / "runs" / run_id):
        artifacts = directory / "artifacts"
        if artifacts.is_symlink() or any(
            (root / parent).is_symlink()
            for parent in artifacts.relative_to(root).parents
        ):
            warnings.append(
                "Partial output directory uses a symlink; inspection refused."
            )
            continue
        if not artifacts.exists():
            continue

        pending = [artifacts]
        while pending:
            parent = pending.pop()
            if parent.is_symlink():
                warnings.append("Unsafe partial output directory skipped.")
                continue
            try:
                # scandir streams directory entries; os.walk would first materialize
                # an arbitrarily large directory before the inspection limit applies.
                with os.scandir(parent) as entries:
                    for entry in entries:
                        if remaining_entries == 0:
                            warnings.append(
                                "Partial output listing truncated at 200 entries."
                            )
                            return tuple(files), tuple(warnings)
                        remaining_entries -= 1
                        path = Path(entry.path)
                        try:
                            if entry.is_symlink():
                                warnings.append(
                                    "Unsafe partial output skipped: "
                                    f"{path.relative_to(root)}"
                                )
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                pending.append(path)
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                warnings.append(
                                    f"Nonregular partial output skipped: {entry.name}"
                                )
                                continue
                            size = entry.stat(follow_symlinks=False).st_size
                            preview = None
                            truncated = False
                            if path.suffix.lower() in {".json", ".txt", ".log"}:
                                limit = min(16384, preview_budget)
                                with path.open("rb") as handle:
                                    content = handle.read(limit)
                                preview_budget -= len(content)
                                preview = content.decode("utf-8", errors="replace")
                                truncated = size > len(content)
                            files.append(
                                PartialFileDetail(
                                    path.relative_to(root).as_posix(),
                                    size,
                                    preview,
                                    truncated,
                                )
                            )
                        except OSError as error:
                            warnings.append(
                                f"Partial output could not be inspected: {error}"
                            )
            except OSError as error:
                warnings.append(f"Partial output could not be inspected: {error}")
    return tuple(files), tuple(warnings)
