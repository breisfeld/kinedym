"""Portable, verified posterior transfers between Studies."""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ConfigurationValue,
    Study,
    StudyArtifact,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError


def posterior_source_directory(root: Path, study_id: str) -> Path:
    UUID(study_id)
    path = root / "posterior-sources" / study_id
    if path.is_symlink() or path.parent.is_symlink():
        raise StudyRepositoryError("posterior source must not use symlinks")
    return path


def source_study_root(root: Path, study_id: str) -> Path:
    path = posterior_source_directory(root, study_id)
    with StudyRepository.open(path) as repository:
        if repository.study.study_id != study_id:
            raise StudyRepositoryError("imported posterior Study identity differs")
    return path


def imported_artifact(root: Path, artifact_id: str) -> StudyArtifact | None:
    """Look up only explicit Study-owned imports, never an external search path."""
    directory = root / "posterior-sources"
    if not directory.is_dir():
        return None
    matches: list[StudyArtifact] = []
    for child in directory.iterdir():
        if not child.is_dir():
            continue
        source = source_study_root(root, child.name)
        with StudyRepository.open(source) as repository:
            artifact = repository.get_artifact(artifact_id)
        if artifact is not None:
            matches.append(artifact)
    if len(matches) > 1:
        raise StudyRepositoryError("posterior artifact identity is ambiguous")
    return matches[0] if matches else None


class PosteriorTransferService:
    def import_source(
        self, target: str | Path, source: str | Path, run_id: str, artifact_id: str
    ) -> str:
        """Preserve the complete verified estimation Study alongside prediction."""
        from kinedym.estimation_result import EstimationResultService
        from kinedym.run_detail import RunDetailService
        from kinedym.study_archive import export_study_archive, import_study_archive

        source_root = Path(source).resolve()
        detail = RunDetailService().load(source_root, run_id)
        result = EstimationResultService().load(source_root, detail)
        if result is None or result.samples_artifact_id != artifact_id:
            raise StudyRepositoryError(
                "posterior transfer requires verified estimation samples"
            )
        with StudyRepository.open(source_root) as repository:
            study_id = repository.study.study_id
            destination = Path(target).resolve() / "posterior-sources" / study_id
            with tempfile.TemporaryDirectory(prefix="kinedym-posterior-") as temporary:
                archive = Path(temporary) / "source.kstudy.zip"
                export_study_archive(repository, archive)
                with import_study_archive(archive, destination):
                    pass
        # Recheck the imported copy. Every subsequent resolution verifies it again.
        imported = RunDetailService().load(destination, run_id)
        if EstimationResultService().load(destination, imported) is None:
            raise StudyRepositoryError("imported posterior could not be verified")
        return study_id

    def create_prediction_study(
        self,
        source: str | Path,
        destination: str | Path,
        run_id: str,
        artifact_id: str,
        *,
        times: str,
        outputs: str,
        configuration_id: str | None = None,
    ) -> AnalysisConfiguration:
        from kinedym.posterior_predictive import PosteriorPredictiveConfigurationService

        target = Path(destination).resolve()
        if target.exists():
            raise StudyRepositoryError("prediction Study destination already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}-", dir=target.parent
        ) as temporary:
            staged = Path(temporary) / "study"
            configuration = self._create_prediction_study(
                source,
                staged,
                run_id,
                artifact_id,
                times=times,
                outputs=outputs,
                configuration_id=configuration_id,
            )
            PosteriorPredictiveConfigurationService().resolve(
                staged, configuration.configuration_id
            )
            os.replace(staged, target)
        return configuration

    def _create_prediction_study(
        self,
        source: str | Path,
        destination: str | Path,
        run_id: str,
        artifact_id: str,
        *,
        times: str,
        outputs: str,
        configuration_id: str | None = None,
    ) -> AnalysisConfiguration:
        """Create a prediction Study with a local, relocatable posterior reference."""
        from kinedym.study_artifacts import ArtifactPublicationService
        from kinedym.study_snapshot import InputRole

        source_root = Path(source).resolve()
        root = Path(destination).resolve()
        with StudyRepository.open(source_root) as repository:
            inspection = ArtifactPublicationService(repository).inspect_inputs(run_id)
            revision = repository.get_model_revision(
                inspection.configuration.model_revision_id
            )
            if revision is None:
                raise StudyRepositoryError("estimation model revision is missing")
            primary = next(
                item
                for item in inspection.manifest.files
                if item.role is InputRole.MODEL_SOURCE
            )
            model_bytes = (source_root / primary.snapshot_path).read_bytes()
            if revision.sha256 != primary.sha256:
                raise StudyRepositoryError(
                    "estimation source differs from its model revision"
                )
            metadata = repository.get_model_user_metadata(revision.revision_id)
            if metadata is None:
                raise StudyRepositoryError("estimation model metadata is missing")
            name = repository.study.name
        study = Study(
            str(uuid4()),
            f"{name} predictions",
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            AnalysisKind.POSTERIOR_PREDICTIVE,
        )
        with StudyRepository.create(root, study) as repository:
            model = root / revision.source_path
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes(model_bytes)
            repository.add_model(replace(revision, study_id=study.study_id), metadata)
        source_id = self.import_source(root, source_root, run_id, artifact_id)
        configuration = AnalysisConfiguration(
            str(uuid4()) if configuration_id is None else configuration_id,
            study.study_id,
            "Posterior prediction",
            AnalysisKind.POSTERIOR_PREDICTIVE,
            revision.revision_id,
            (
                ConfigurationValue("source_run_id", run_id),
                ConfigurationValue("source_artifact_id", artifact_id),
                ConfigurationValue("source_study_id", source_id),
                ConfigurationValue("times", times),
                ConfigurationValue("outputs", outputs),
            ),
        )
        with StudyRepository.open(root) as repository:
            repository.add_configuration(configuration)
        return configuration
