"""Shared recovery and named settings milestones for existing analysis services."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym.estimation_analysis import EstimationAnalysisConfigurationService
from kinedym.forward_analysis import ForwardAnalysisConfigurationService
from kinedym.model_editor import ModelEditorService
from kinedym.parser.execution import SCENARIO_INTEGRATION_OPTIONS
from kinedym.posterior_predictive import PosteriorPredictiveConfigurationService
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.scenario_configuration import (
    ScenarioConfigurationService,
    ScenarioPreview,
    scenario_task_name,
)
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    AnalysisRecovery,
    AnalysisVersion,
    AnalysisVersionMetadata,
    ConfigurationValue,
    StudyModelError,
)
from kinedym.study_objects import store_input_object
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import ResolvedExecutionConfiguration

ANALYSIS_VERSION_DOCUMENT_SCHEMA = "kinedym.analysis-version-document/v1"


@dataclass(frozen=True, slots=True)
class AnalysisVersionDocument:
    """Pinned editable intent plus resolved defaults, without execution claims."""

    configuration: AnalysisConfiguration
    resolved: ResolvedExecutionConfiguration
    schema: str = ANALYSIS_VERSION_DOCUMENT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != ANALYSIS_VERSION_DOCUMENT_SCHEMA:
            raise StudyModelError("unsupported analysis version document schema")
        if (
            self.configuration.configuration_id != self.resolved.configuration_id
            or self.configuration.model_revision_id != self.resolved.model_revision_id
            or self.configuration.kind is not self.resolved.task.kind
        ):
            raise StudyModelError("analysis version intent and resolved inputs differ")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "configuration": self.configuration.to_json(),
            "resolved": self.resolved.to_json(),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> AnalysisVersionDocument:
        if set(payload) != {"schema", "configuration", "resolved"}:
            raise StudyModelError("invalid analysis version document fields")
        schema = payload["schema"]
        configuration = payload["configuration"]
        resolved = payload["resolved"]
        if not isinstance(schema, str):
            raise StudyModelError("analysis version schema must be text")
        if not isinstance(configuration, Mapping) or not all(
            isinstance(key, str) for key in configuration
        ):
            raise StudyModelError("analysis version configuration must be an object")
        if not isinstance(resolved, Mapping) or not all(
            isinstance(key, str) for key in resolved
        ):
            raise StudyModelError("analysis version resolved inputs must be an object")
        return cls(
            AnalysisConfiguration.from_json(configuration),
            ResolvedExecutionConfiguration.from_json(resolved),
            schema,
        )


@dataclass(frozen=True, slots=True)
class ScenarioSaveResult:
    preview: ScenarioPreview
    recovery: AnalysisRecovery


def canonical_version_document(
    configuration: AnalysisConfiguration, resolved: ResolvedExecutionConfiguration
) -> AnalysisVersionDocument:
    """Named settings are mappings; canonicalize ordering without changing types."""
    return AnalysisVersionDocument(
        replace(
            configuration,
            values=tuple(sorted(configuration.values, key=lambda value: value.name)),
        ),
        replace(
            resolved,
            values=tuple(sorted(resolved.values, key=lambda value: value.name)),
        ),
    )


class AnalysisEditorService:
    """Keep recovery, saved settings, milestones, and immutable Runs separate."""

    def load_recovery(
        self, root: str | Path, configuration_id: str
    ) -> AnalysisRecovery | None:
        with StudyRepository.open(root) as repository:
            return repository.get_analysis_recovery(configuration_id)

    def save_recovery(
        self,
        root: str | Path,
        configuration_id: str,
        configuration: AnalysisConfiguration | None,
        *,
        expected_generation: int,
        expected_configuration_generation: int,
    ) -> AnalysisRecovery:
        with StudyRepository.open(root) as repository:
            return repository.save_analysis_recovery(
                configuration_id,
                configuration,
                expected_generation=expected_generation,
                expected_configuration_generation=expected_configuration_generation,
            )

    def save_scenario(
        self,
        root: str | Path,
        configuration_id: str,
        values: tuple[ConfigurationValue, ...],
        *,
        expected_generation: int,
        expected_recovery_generation: int,
    ) -> ScenarioSaveResult:
        """Validate with the existing resolver; commit settings and clear together."""
        resolver = ScenarioConfigurationService()
        baseline = resolver.resolve(
            root,
            configuration_id,
            expected_generation=expected_generation,
            allow_incomplete_solver=True,
        )
        preview = resolver.resolve(
            root,
            configuration_id,
            run_overrides=values,
            expected_generation=expected_generation,
        )
        with StudyRepository.open(root) as repository, repository.transaction():
            saved = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            ).configuration
            settings = preview.configuration.values
            if scenario_task_name(saved.values) is not None:
                explicit = {item.name for item in (*saved.values, *values)}
                settings = tuple(
                    item
                    for item in settings
                    if item.name in explicit
                    or item.name not in SCENARIO_INTEGRATION_OPTIONS
                )
            updated = replace(saved, values=settings)
            repository.update_configuration(
                updated, expected_generation=expected_generation
            )
            current = repository.get_analysis_draft(configuration_id)
            recovery = repository.save_analysis_recovery(
                configuration_id,
                None,
                expected_generation=expected_recovery_generation,
                expected_configuration_generation=current.generation,
            )
            if baseline.configuration != preview.configuration:
                repository.set_active_scenario_run(configuration_id, None)
            return ScenarioSaveResult(
                replace(preview, configuration_generation=current.generation), recovery
            )

    def create_version(
        self,
        root: str | Path,
        configuration_id: str,
        label: str,
        *,
        notes: str | None = None,
        expected_generation: int | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
        variant_id: str | None = None,
    ) -> AnalysisVersion:
        """Save a valid settings milestone without changing saved settings or recovery.

        Scenario overrides capture the current form. Other modes capture saved
        task bindings and their pinned DSL; they do not reinterpret a posterior.
        """
        version_id = str(uuid4())
        metadata = AnalysisVersionMetadata(version_id, label.strip(), notes)
        with StudyRepository.open(root) as repository:
            draft = repository.get_analysis_draft(
                configuration_id, expected_generation=expected_generation
            )
            configuration = draft.configuration
            ModelEditorService().load_revision(
                repository.root, configuration.model_revision_id
            )
        if configuration.kind is AnalysisKind.SCENARIO:
            resolved = (
                ScenarioConfigurationService()
                .resolve(
                    root,
                    configuration_id,
                    variant_id,
                    run_overrides,
                    expected_generation=draft.generation,
                )
                .configuration
            )
            configuration = replace(configuration, values=resolved.values)
        else:
            if run_overrides or variant_id is not None:
                raise StudyRepositoryError(
                    "declared-analysis milestones require saved task bindings"
                )
            if configuration.kind is AnalysisKind.ESTIMATION:
                resolved = (
                    EstimationAnalysisConfigurationService()
                    .resolve(root, configuration_id)
                    .configuration
                )
            elif configuration.kind is AnalysisKind.POSTERIOR_PREDICTIVE:
                resolved = (
                    PosteriorPredictiveConfigurationService()
                    .resolve(root, configuration_id)
                    .configuration
                )
            else:
                resolved = (
                    ForwardAnalysisConfigurationService()
                    .resolve(root, configuration_id)
                    .configuration
                )
        document = canonical_version_document(configuration, resolved)
        data = canonical_json_bytes(document.to_json())
        with StudyRepository.open(root) as repository:
            ModelEditorService().load_revision(
                repository.root, configuration.model_revision_id
            )
            store_input_object(repository.root, data)
            version = AnalysisVersion(
                version_id,
                configuration_id,
                configuration.model_revision_id,
                datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                sha256_bytes(data),
                len(data),
            )
            with repository.transaction():
                repository.require_configuration_generation(
                    configuration_id, draft.generation
                )
                repository.add_analysis_version(version, metadata)
            return version

    def load_version(
        self, root: str | Path, version_id: str
    ) -> AnalysisVersionDocument:
        with StudyRepository.open(root) as repository:
            version = repository.get_analysis_version(version_id)
            if version is None:
                raise StudyRepositoryError("unknown analysis version")
            path = (
                repository.root
                / "objects"
                / "sha256"
                / version.sha256[:2]
                / version.sha256
            )
            if path.is_symlink() or any(
                (repository.root / parent).is_symlink()
                for parent in path.relative_to(repository.root).parents
            ):
                raise StudyRepositoryError(
                    "analysis version object must not traverse symlinks"
                )
            data = path.read_bytes()
            if len(data) != version.byte_count or sha256_bytes(data) != version.sha256:
                raise StudyRepositoryError("analysis version checksum mismatch")
            payload: object = json.loads(data)
            if not isinstance(payload, Mapping) or not all(
                isinstance(key, str) for key in payload
            ):
                raise StudyModelError("analysis version object must be an object")
            document = AnalysisVersionDocument.from_json(payload)
            if (
                document.configuration.configuration_id != version.configuration_id
                or document.configuration.model_revision_id != version.model_revision_id
                or document.configuration.study_id != repository.study.study_id
            ):
                raise StudyRepositoryError(
                    "analysis version object differs from its identity"
                )
            return document
