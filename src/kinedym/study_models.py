"""Strict, versioned records for the headless Kinedym Study layer."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import PurePosixPath
from uuid import UUID

from kinedym.study_types import AnalysisKind, RunState

STUDY_SCHEMA = "kinedym.study/v1"
ANALYSIS_CONFIGURATION_SCHEMA = "kinedym.analysis-configuration/v1"
ANALYSIS_DRAFT_SCHEMA = "kinedym.analysis-draft/v1"
ANALYSIS_RECOVERY_SCHEMA = "kinedym.analysis-recovery/v1"
ANALYSIS_VERSION_SCHEMA = "kinedym.analysis-version/v1"
ANALYSIS_VERSION_METADATA_SCHEMA = "kinedym.analysis-version-metadata/v1"
ANALYSIS_RESTORE_EVENT_SCHEMA = "kinedym.analysis-restore-event/v1"
SCENARIO_RESTORE_EVENT_SCHEMA = "kinedym.scenario-restore-event/v1"
RUN_DERIVATION_SCHEMA = "kinedym.run-derivation/v1"
SAVED_COMPARISON_SCHEMA = "kinedym.saved-comparison/v1"
COMPARISON_REVISION_SCHEMA = "kinedym.comparison-revision/v1"
RUN_FACTS_SCHEMA = "kinedym.run-facts/v1"
SCENARIO_REPLAY_APPROVAL_SCHEMA = "kinedym.scenario-replay-approval/v1"
RUN_RECORD_SCHEMA = "kinedym.study-run/v2"
RUN_USER_METADATA_SCHEMA = "kinedym.run-user-metadata/v1"
ARTIFACT_RECORD_SCHEMA = "kinedym.study-artifact/v1"
MODEL_REVISION_SCHEMA = "kinedym.model-revision/v1"
MODEL_USER_METADATA_SCHEMA = "kinedym.model-user-metadata/v1"
MODEL_IDENTITY_SCHEMA = "kinedym.model-identity/v1"
MODEL_RESTORE_EVENT_SCHEMA = "kinedym.model-restore-event/v1"
MODEL_DRAFT_SCHEMA = "kinedym.model-draft/v1"
DATASET_REVISION_SCHEMA = "kinedym.dataset-revision/v1"
VARIANT_SCHEMA = "kinedym.analysis-variant/v1"
DEPENDENCY_EDGE_SCHEMA = "kinedym.dependency-edge/v1"
LIBRARY_MODEL_SCHEMA = "kinedym.library-model/v1"
LIBRARY_VERSION_SCHEMA = "kinedym.library-version/v1"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_WARNING_CODE = re.compile(r"[a-z][a-z0-9_]*")


class StudyModelError(ValueError):
    """A persisted Study record is malformed or uses an unsupported schema."""


class StudyLifecycleState(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class StudyDerivationKind(StrEnum):
    """How one Study was created from another Study or one of its executions."""

    BRANCH_FROM_DRAFT = "branch_from_draft"
    BRANCH_FROM_RUN = "branch_from_run"
    MODE_CHANGE = "mode_change"


class RunDerivationKind(StrEnum):
    FROZEN_RERUN = "frozen_rerun"
    SCENARIO_FORK = "scenario_fork"


class ComparisonKind(StrEnum):
    SCENARIO = "scenario"
    FORWARD = "forward"


# Each comparison kind has exactly one approved transformation. Interpolation,
# unit conversion and uncertainty reinterpretation are deliberately absent.
# Version 2 converts compatible units, adds summary measures and, for
# scenarios only, records an explicit alignment (see kinedym.comparison_analysis).
COMPARISON_TRANSFORMATIONS: Mapping[ComparisonKind, tuple[str, int]] = {
    ComparisonKind.SCENARIO: ("matched-series-overlay", 2),
    ComparisonKind.FORWARD: ("matched-metric-ecdf", 2),
}
SCENARIO_ALIGNMENTS = frozenset({"native", "linear", "pchip"})


class QuantityRole(StrEnum):
    OUTPUT = "output"
    STATE = "state"
    METRIC = "metric"
    PARAMETER = "parameter"


class SnapshotStatus(StrEnum):
    SNAPSHOTTED = "snapshotted"
    EXTERNAL_UNVERIFIED = "external_unverified"


class DependencyKind(StrEnum):
    USED_MODEL = "used_model"
    USED_DATASET = "used_dataset"
    DERIVED_FROM = "derived_from"
    INITIALIZED_FROM_POSTERIOR = "initialized_from_posterior"
    COMPARED_WITH = "compared_with"


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    """Stable model identity shared by explicitly related source revisions."""

    model_id: str
    study_id: str
    created_at: str
    schema: str = MODEL_IDENTITY_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, MODEL_IDENTITY_SCHEMA, "model identity")
        _uuid(self.model_id, "model_id")
        _uuid(self.study_id, "study_id")
        _utc_timestamp(self.created_at, "created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "study_id": self.study_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ModelIdentity:
        context = "model identity"
        _fields(
            payload, {"schema", "model_id", "study_id", "created_at"}, set(), context
        )
        return cls(
            model_id=_string(payload, "model_id", context),
            study_id=_string(payload, "study_id", context),
            created_at=_string(payload, "created_at", context),
            schema=_string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class ModelDraft:
    """Recovery text with an optimistic token; null text is a discard tombstone."""

    model_id: str
    base_revision_id: str
    text: str | None
    generation: int
    updated_at: str
    schema: str = MODEL_DRAFT_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, MODEL_DRAFT_SCHEMA, "model draft")
        _uuid(self.model_id, "model_id")
        _uuid(self.base_revision_id, "base_revision_id")
        _nonnegative_int(self.generation, "generation")
        if self.generation == 0:
            raise StudyModelError("persisted draft generation must be positive")
        if self.text is not None and not isinstance(self.text, str):
            raise StudyModelError("model draft text must be a string or null")
        _utc_timestamp(self.updated_at, "updated_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "base_revision_id": self.base_revision_id,
            "text": self.text,
            "generation": self.generation,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ModelDraft:
        context = "model draft"
        _fields(
            payload,
            {
                "schema",
                "model_id",
                "base_revision_id",
                "text",
                "generation",
                "updated_at",
            },
            set(),
            context,
        )
        return cls(
            model_id=_string(payload, "model_id", context),
            base_revision_id=_string(payload, "base_revision_id", context),
            text=_optional_string(payload, "text", context),
            generation=_integer(payload, "generation", context),
            updated_at=_string(payload, "updated_at", context),
            schema=_string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class ConfigurationValue:
    """One typed configuration value with an optional validated unit."""

    name: str
    value: str | int | float | bool
    unit: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.name, "configuration value name")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise StudyModelError(f"configuration value {self.name!r} must be finite")
        if self.unit is not None:
            _validate_unit(self.unit, self.name)

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {"name": self.name, "value": self.value}
        if self.unit is not None:
            payload["unit"] = self.unit
        return payload

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ConfigurationValue:
        _fields(payload, {"name", "value"}, {"unit"}, "configuration value")
        name = _string(payload, "name", "configuration value")
        value = payload["value"]
        if not isinstance(value, str | int | float | bool):
            raise StudyModelError(
                f"configuration value {name!r} must be a string, number, or boolean"
            )
        unit = _optional_string(payload, "unit", f"configuration value {name!r}")
        return cls(name=name, value=value, unit=unit)


@dataclass(frozen=True, slots=True)
class Study:
    """A named scientific investigation with shared models, data and history.

    `analysis_kind` records the original or preferred kind for initial setup.
    Each saved analysis has its own kind.
    """

    study_id: str
    name: str
    created_at: str
    analysis_kind: AnalysisKind
    lifecycle_state: StudyLifecycleState = StudyLifecycleState.ACTIVE
    parent_study_id: str | None = None
    derivation_kind: StudyDerivationKind | None = None
    schema: str = STUDY_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, STUDY_SCHEMA, "Study")
        _uuid(self.study_id, "study_id")
        _nonempty(self.name, "study name")
        _utc_timestamp(self.created_at, "created_at")
        if not isinstance(self.analysis_kind, AnalysisKind):
            raise StudyModelError("study analysis_kind must be an AnalysisKind")
        if not isinstance(self.lifecycle_state, StudyLifecycleState):
            raise StudyModelError("study lifecycle_state must be a StudyLifecycleState")
        if self.parent_study_id is not None:
            _uuid(self.parent_study_id, "parent_study_id")
        if self.derivation_kind is not None:
            if not isinstance(self.derivation_kind, StudyDerivationKind):
                raise StudyModelError(
                    "study derivation_kind must be a StudyDerivationKind"
                )
            if self.parent_study_id is None:
                raise StudyModelError("derived Study must name a parent_study_id")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "study_id": self.study_id,
            "name": self.name,
            "created_at": self.created_at,
            "analysis_kind": self.analysis_kind.value,
            "lifecycle_state": self.lifecycle_state.value,
            "parent_study_id": self.parent_study_id,
            "derivation_kind": (
                None if self.derivation_kind is None else self.derivation_kind.value
            ),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> Study:
        _fields(
            payload,
            {"schema", "study_id", "name", "created_at", "analysis_kind"},
            {"lifecycle_state", "parent_study_id", "derivation_kind"},
            "Study",
        )
        lifecycle = _optional_string(payload, "lifecycle_state", "Study")
        parent = _optional_string(payload, "parent_study_id", "Study")
        derivation = _optional_string(payload, "derivation_kind", "Study")
        return cls(
            schema=_string(payload, "schema", "Study"),
            study_id=_string(payload, "study_id", "Study"),
            name=_string(payload, "name", "Study"),
            created_at=_string(payload, "created_at", "Study"),
            analysis_kind=AnalysisKind(_string(payload, "analysis_kind", "Study")),
            lifecycle_state=StudyLifecycleState(lifecycle)
            if lifecycle is not None
            else StudyLifecycleState.ACTIVE,
            parent_study_id=parent,
            derivation_kind=StudyDerivationKind(derivation)
            if derivation is not None
            else None,
        )


@dataclass(frozen=True, slots=True)
class ModelRestoreEvent:
    """Immutable origin of one explicitly restored model draft generation."""

    event_id: str
    model_id: str
    generation: int
    target_revision_id: str
    source_revision_id: str
    source_run_id: str | None
    source_sha256: str
    created_at: str
    schema: str = MODEL_RESTORE_EVENT_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, MODEL_RESTORE_EVENT_SCHEMA, "model restore event")
        for name, value in (
            ("event_id", self.event_id),
            ("model_id", self.model_id),
            ("target_revision_id", self.target_revision_id),
            ("source_revision_id", self.source_revision_id),
        ):
            _uuid(value, name)
        if self.source_run_id is not None:
            _uuid(self.source_run_id, "source_run_id")
        _nonnegative_int(self.generation, "generation")
        if self.generation == 0:
            raise StudyModelError("restored draft generation must be positive")
        _digest(self.source_sha256, "source_sha256")
        _utc_timestamp(self.created_at, "created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "event_id": self.event_id,
            "model_id": self.model_id,
            "generation": self.generation,
            "target_revision_id": self.target_revision_id,
            "source_revision_id": self.source_revision_id,
            "source_run_id": self.source_run_id,
            "source_sha256": self.source_sha256,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ModelRestoreEvent:
        context = "model restore event"
        _fields(
            payload,
            {
                "schema",
                "event_id",
                "model_id",
                "generation",
                "target_revision_id",
                "source_revision_id",
                "source_run_id",
                "source_sha256",
                "created_at",
            },
            set(),
            context,
        )
        return cls(
            _string(payload, "event_id", context),
            _string(payload, "model_id", context),
            _integer(payload, "generation", context),
            _string(payload, "target_revision_id", context),
            _string(payload, "source_revision_id", context),
            _optional_string(payload, "source_run_id", context),
            _string(payload, "source_sha256", context),
            _string(payload, "created_at", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class ModelRevision:
    revision_id: str
    study_id: str
    source_path: str
    sha256: str
    byte_count: int
    compiler_version: str
    created_at: str
    schema: str = MODEL_REVISION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, MODEL_REVISION_SCHEMA, "model revision")
        _uuid(self.revision_id, "revision_id")
        _uuid(self.study_id, "study_id")
        _safe_relative_path(self.source_path, "model source path")
        _digest(self.sha256, "sha256")
        _nonnegative_int(self.byte_count, "byte_count")
        _nonempty(self.compiler_version, "compiler_version")
        _utc_timestamp(self.created_at, "created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "revision_id": self.revision_id,
            "study_id": self.study_id,
            "source_path": self.source_path,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "compiler_version": self.compiler_version,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ModelRevision:
        context = "model revision"
        _fields(
            payload,
            {
                "schema",
                "revision_id",
                "study_id",
                "source_path",
                "sha256",
                "byte_count",
                "compiler_version",
                "created_at",
            },
            set(),
            context,
        )
        return cls(
            revision_id=_string(payload, "revision_id", context),
            study_id=_string(payload, "study_id", context),
            source_path=_string(payload, "source_path", context),
            sha256=_string(payload, "sha256", context),
            byte_count=_integer(payload, "byte_count", context),
            compiler_version=_string(payload, "compiler_version", context),
            created_at=_string(payload, "created_at", context),
            schema=_string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class ModelUserMetadata:
    """Human-authored identity for one immutable model revision."""

    model_revision_id: str
    name: str
    notes: str | None = None
    schema: str = MODEL_USER_METADATA_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, MODEL_USER_METADATA_SCHEMA, "Model user metadata")
        _uuid(self.model_revision_id, "model_revision_id")
        _nonempty(self.name, "model name")
        if self.notes is not None and self.notes != self.notes.strip():
            raise StudyModelError("Model notes must not have outer whitespace")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "model_revision_id": self.model_revision_id,
            "name": self.name,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ModelUserMetadata:
        context = "Model user metadata"
        _fields(
            payload,
            {"schema", "model_revision_id", "name", "notes"},
            set(),
            context,
        )
        return cls(
            schema=_string(payload, "schema", context),
            model_revision_id=_string(payload, "model_revision_id", context),
            name=_string(payload, "name", context),
            notes=_optional_string(payload, "notes", context),
        )


@dataclass(frozen=True, slots=True)
class LibraryModel:
    """A project-level named model with an editable draft and immutable versions."""

    model_id: str
    study_id: str
    name: str
    draft_revision_id: str | None
    created_at: str
    notes: str | None = None
    schema: str = LIBRARY_MODEL_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, LIBRARY_MODEL_SCHEMA, "library model")
        _uuid(self.model_id, "model_id")
        _uuid(self.study_id, "study_id")
        _nonempty(self.name, "library model name")
        if self.draft_revision_id is not None:
            _uuid(self.draft_revision_id, "draft_revision_id")
        _utc_timestamp(self.created_at, "created_at")
        if self.notes is not None and self.notes != self.notes.strip():
            raise StudyModelError("library model notes must not have outer whitespace")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "model_id": self.model_id,
            "study_id": self.study_id,
            "name": self.name,
            "draft_revision_id": self.draft_revision_id,
            "created_at": self.created_at,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> LibraryModel:
        context = "library model"
        _fields(
            payload,
            {
                "schema",
                "model_id",
                "study_id",
                "name",
                "draft_revision_id",
                "created_at",
                "notes",
            },
            set(),
            context,
        )
        return cls(
            schema=_string(payload, "schema", context),
            model_id=_string(payload, "model_id", context),
            study_id=_string(payload, "study_id", context),
            name=_string(payload, "name", context),
            draft_revision_id=_optional_string(payload, "draft_revision_id", context),
            created_at=_string(payload, "created_at", context),
            notes=_optional_string(payload, "notes", context),
        )


@dataclass(frozen=True, slots=True)
class LibraryVersion:
    """An immutable published version of a library model."""

    version_id: str
    model_id: str
    revision_id: str
    published_at: str
    name: str | None
    notes: str | None
    schema: str = LIBRARY_VERSION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, LIBRARY_VERSION_SCHEMA, "library version")
        _uuid(self.version_id, "version_id")
        _uuid(self.model_id, "model_id")
        _uuid(self.revision_id, "revision_id")
        _utc_timestamp(self.published_at, "published_at")
        if self.name is not None:
            _nonempty(self.name, "library version name")
        if self.notes is not None and self.notes != self.notes.strip():
            raise StudyModelError(
                "library version notes must not have outer whitespace"
            )

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "version_id": self.version_id,
            "model_id": self.model_id,
            "revision_id": self.revision_id,
            "published_at": self.published_at,
            "name": self.name,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> LibraryVersion:
        context = "library version"
        _fields(
            payload,
            {
                "schema",
                "version_id",
                "model_id",
                "revision_id",
                "published_at",
                "name",
                "notes",
            },
            set(),
            context,
        )
        return cls(
            schema=_string(payload, "schema", context),
            version_id=_string(payload, "version_id", context),
            model_id=_string(payload, "model_id", context),
            revision_id=_string(payload, "revision_id", context),
            published_at=_string(payload, "published_at", context),
            name=_optional_string(payload, "name", context),
            notes=_optional_string(payload, "notes", context),
        )


@dataclass(frozen=True, slots=True)
class DatasetRevision:
    revision_id: str
    study_id: str
    name: str
    source_path: str
    sha256: str
    byte_count: int
    snapshot_status: SnapshotStatus
    created_at: str
    schema: str = DATASET_REVISION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, DATASET_REVISION_SCHEMA, "dataset revision")
        _uuid(self.revision_id, "revision_id")
        _uuid(self.study_id, "study_id")
        _nonempty(self.name, "dataset name")
        _safe_relative_path(self.source_path, "dataset source path")
        _digest(self.sha256, "sha256")
        _nonnegative_int(self.byte_count, "byte_count")
        _utc_timestamp(self.created_at, "created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "revision_id": self.revision_id,
            "study_id": self.study_id,
            "name": self.name,
            "source_path": self.source_path,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "snapshot_status": self.snapshot_status.value,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> DatasetRevision:
        context = "dataset revision"
        _fields(
            payload,
            {
                "schema",
                "revision_id",
                "study_id",
                "name",
                "source_path",
                "sha256",
                "byte_count",
                "snapshot_status",
                "created_at",
            },
            set(),
            context,
        )
        status_text = _string(payload, "snapshot_status", context)
        try:
            status = SnapshotStatus(status_text)
        except ValueError as error:
            raise StudyModelError(
                f"unsupported snapshot status {status_text!r}"
            ) from error
        return cls(
            revision_id=_string(payload, "revision_id", context),
            study_id=_string(payload, "study_id", context),
            name=_string(payload, "name", context),
            source_path=_string(payload, "source_path", context),
            sha256=_string(payload, "sha256", context),
            byte_count=_integer(payload, "byte_count", context),
            snapshot_status=status,
            created_at=_string(payload, "created_at", context),
            schema=_string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class AnalysisConfiguration:
    configuration_id: str
    study_id: str
    name: str
    kind: AnalysisKind
    model_revision_id: str
    values: tuple[ConfigurationValue, ...]
    schema: str = ANALYSIS_CONFIGURATION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, ANALYSIS_CONFIGURATION_SCHEMA, "analysis configuration")
        _uuid(self.configuration_id, "configuration_id")
        _uuid(self.study_id, "study_id")
        _uuid(self.model_revision_id, "model_revision_id")
        _nonempty(self.name, "configuration name")
        names = [item.name for item in self.values]
        if len(names) != len(set(names)):
            raise StudyModelError("configuration value names must be unique")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "configuration_id": self.configuration_id,
            "study_id": self.study_id,
            "name": self.name,
            "kind": self.kind.value,
            "model_revision_id": self.model_revision_id,
            "values": [item.to_json() for item in self.values],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> AnalysisConfiguration:
        _fields(
            payload,
            {
                "schema",
                "configuration_id",
                "study_id",
                "name",
                "kind",
                "model_revision_id",
                "values",
            },
            set(),
            "analysis configuration",
        )
        kind_text = _string(payload, "kind", "analysis configuration")
        try:
            kind = AnalysisKind(kind_text)
        except ValueError as error:
            raise StudyModelError(f"unsupported analysis kind {kind_text!r}") from error
        raw_values = _array(payload, "values", "analysis configuration")
        values: list[ConfigurationValue] = []
        for index, value in enumerate(raw_values):
            if not isinstance(value, Mapping):
                raise StudyModelError(f"configuration value {index} must be an object")
            values.append(ConfigurationValue.from_json(value))
        return cls(
            schema=_string(payload, "schema", "analysis configuration"),
            configuration_id=_string(
                payload, "configuration_id", "analysis configuration"
            ),
            study_id=_string(payload, "study_id", "analysis configuration"),
            name=_string(payload, "name", "analysis configuration"),
            kind=kind,
            model_revision_id=_string(
                payload, "model_revision_id", "analysis configuration"
            ),
            values=tuple(values),
        )


@dataclass(frozen=True, slots=True)
class AnalysisDraft:
    """One editable analysis configuration and its optimistic write token."""

    configuration: AnalysisConfiguration
    generation: int
    schema: str = ANALYSIS_DRAFT_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, ANALYSIS_DRAFT_SCHEMA, "analysis draft")
        _nonnegative_int(self.generation, "generation")
        if self.generation == 0:
            raise StudyModelError("analysis draft generation must be positive")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "configuration": self.configuration.to_json(),
            "generation": self.generation,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> AnalysisDraft:
        context = "analysis draft"
        _fields(payload, {"schema", "configuration", "generation"}, set(), context)
        configuration = payload.get("configuration")
        if not isinstance(configuration, Mapping) or not all(
            isinstance(key, str) for key in configuration
        ):
            raise StudyModelError("analysis draft configuration must be an object")
        return cls(
            AnalysisConfiguration.from_json(configuration),
            _integer(payload, "generation", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class AnalysisRecovery:
    """Unsaved settings, independently tokened from the saved configuration."""

    configuration_id: str
    base_generation: int
    generation: int
    updated_at: str
    configuration: AnalysisConfiguration | None
    schema: str = ANALYSIS_RECOVERY_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, ANALYSIS_RECOVERY_SCHEMA, "analysis recovery")
        _uuid(self.configuration_id, "configuration_id")
        for name, value in (
            ("base_generation", self.base_generation),
            ("generation", self.generation),
        ):
            _nonnegative_int(value, name)
            if value == 0:
                raise StudyModelError(f"{name} must be positive")
        _utc_timestamp(self.updated_at, "updated_at")
        if (
            self.configuration is not None
            and self.configuration.configuration_id != self.configuration_id
        ):
            raise StudyModelError("recovery belongs to another analysis")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "configuration_id": self.configuration_id,
            "base_generation": self.base_generation,
            "generation": self.generation,
            "updated_at": self.updated_at,
            "configuration": None
            if self.configuration is None
            else self.configuration.to_json(),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> AnalysisRecovery:
        context = "analysis recovery"
        _fields(
            payload,
            {
                "schema",
                "configuration_id",
                "base_generation",
                "generation",
                "updated_at",
                "configuration",
            },
            set(),
            context,
        )
        configuration = payload["configuration"]
        if configuration is not None and (
            not isinstance(configuration, Mapping)
            or not all(isinstance(key, str) for key in configuration)
        ):
            raise StudyModelError(
                "analysis recovery configuration must be an object or null"
            )
        return cls(
            _string(payload, "configuration_id", context),
            _integer(payload, "base_generation", context),
            _integer(payload, "generation", context),
            _string(payload, "updated_at", context),
            None
            if configuration is None
            else AnalysisConfiguration.from_json(configuration),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class AnalysisRestoreEvent:
    """Immutable origin of a settings-only recovery replacement."""

    event_id: str
    configuration: AnalysisConfiguration
    base_generation: int
    generation: int
    source_version_id: str | None
    source_run_id: str | None
    source_sha256: str
    created_at: str
    schema: str = ANALYSIS_RESTORE_EVENT_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, ANALYSIS_RESTORE_EVENT_SCHEMA, "analysis restore event")
        _uuid(self.event_id, "event_id")
        if (self.source_version_id is None) == (self.source_run_id is None):
            raise StudyModelError("restore must identify exactly one version or Run")
        for name, identifier in (
            ("source_version_id", self.source_version_id),
            ("source_run_id", self.source_run_id),
        ):
            if identifier is not None:
                _uuid(identifier, name)
        for name, value in (
            ("base_generation", self.base_generation),
            ("generation", self.generation),
        ):
            _nonnegative_int(value, name)
            if value == 0:
                raise StudyModelError(f"{name} must be positive")
        _digest(self.source_sha256, "restore source sha256")
        _utc_timestamp(self.created_at, "created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "event_id": self.event_id,
            "configuration": self.configuration.to_json(),
            "base_generation": self.base_generation,
            "generation": self.generation,
            "source_version_id": self.source_version_id,
            "source_run_id": self.source_run_id,
            "source_sha256": self.source_sha256,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> AnalysisRestoreEvent:
        context = "analysis restore event"
        _fields(
            payload,
            {
                "schema",
                "event_id",
                "configuration",
                "base_generation",
                "generation",
                "source_version_id",
                "source_run_id",
                "source_sha256",
                "created_at",
            },
            set(),
            context,
        )
        configuration = payload["configuration"]
        if not isinstance(configuration, Mapping) or not all(
            isinstance(key, str) for key in configuration
        ):
            raise StudyModelError("restored configuration must be an object")
        return cls(
            _string(payload, "event_id", context),
            AnalysisConfiguration.from_json(configuration),
            _integer(payload, "base_generation", context),
            _integer(payload, "generation", context),
            _optional_string(payload, "source_version_id", context),
            _optional_string(payload, "source_run_id", context),
            _string(payload, "source_sha256", context),
            _string(payload, "created_at", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class ScenarioRestoreEvent:
    """Link the two component origins committed by one combined restore."""

    event_id: str
    configuration_id: str
    generation: int
    model_event_id: str
    analysis_event_id: str
    created_at: str
    schema: str = SCENARIO_RESTORE_EVENT_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, SCENARIO_RESTORE_EVENT_SCHEMA, "scenario restore event")
        for name, identifier in (
            ("event_id", self.event_id),
            ("configuration_id", self.configuration_id),
            ("model_event_id", self.model_event_id),
            ("analysis_event_id", self.analysis_event_id),
        ):
            _uuid(identifier, name)
        _nonnegative_int(self.generation, "generation")
        if self.generation == 0:
            raise StudyModelError("restore generation must be positive")
        _utc_timestamp(self.created_at, "created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "event_id": self.event_id,
            "configuration_id": self.configuration_id,
            "generation": self.generation,
            "model_event_id": self.model_event_id,
            "analysis_event_id": self.analysis_event_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ScenarioRestoreEvent:
        context = "scenario restore event"
        _fields(
            payload,
            {
                "schema",
                "event_id",
                "configuration_id",
                "generation",
                "model_event_id",
                "analysis_event_id",
                "created_at",
            },
            set(),
            context,
        )
        return cls(
            _string(payload, "event_id", context),
            _string(payload, "configuration_id", context),
            _integer(payload, "generation", context),
            _string(payload, "model_event_id", context),
            _string(payload, "analysis_event_id", context),
            _string(payload, "created_at", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class AnalysisVersion:
    """An explicit immutable settings milestone; identity is not its content hash."""

    version_id: str
    configuration_id: str
    model_revision_id: str
    created_at: str
    sha256: str
    byte_count: int
    schema: str = ANALYSIS_VERSION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, ANALYSIS_VERSION_SCHEMA, "analysis version")
        _uuid(self.version_id, "version_id")
        _uuid(self.configuration_id, "configuration_id")
        _uuid(self.model_revision_id, "model_revision_id")
        _utc_timestamp(self.created_at, "created_at")
        _digest(self.sha256, "analysis version sha256")
        _nonnegative_int(self.byte_count, "byte_count")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "version_id": self.version_id,
            "configuration_id": self.configuration_id,
            "model_revision_id": self.model_revision_id,
            "created_at": self.created_at,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> AnalysisVersion:
        context = "analysis version"
        _fields(
            payload,
            {
                "schema",
                "version_id",
                "configuration_id",
                "model_revision_id",
                "created_at",
                "sha256",
                "byte_count",
            },
            set(),
            context,
        )
        return cls(
            _string(payload, "version_id", context),
            _string(payload, "configuration_id", context),
            _string(payload, "model_revision_id", context),
            _string(payload, "created_at", context),
            _string(payload, "sha256", context),
            _integer(payload, "byte_count", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class AnalysisVersionMetadata:
    version_id: str
    label: str
    notes: str | None = None
    schema: str = ANALYSIS_VERSION_METADATA_SCHEMA

    def __post_init__(self) -> None:
        _schema(
            self.schema, ANALYSIS_VERSION_METADATA_SCHEMA, "analysis version metadata"
        )
        _uuid(self.version_id, "version_id")
        _nonempty(self.label, "version label")
        if self.notes is not None and not isinstance(self.notes, str):
            raise StudyModelError("version notes must be text or null")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "version_id": self.version_id,
            "label": self.label,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> AnalysisVersionMetadata:
        context = "analysis version metadata"
        _fields(payload, {"schema", "version_id", "label", "notes"}, set(), context)
        return cls(
            _string(payload, "version_id", context),
            _string(payload, "label", context),
            _optional_string(payload, "notes", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class RunRecord:
    run_id: str
    study_id: str
    configuration_id: str
    state: RunState
    created_at: str
    request_sha256: str
    finished_at: str | None = None
    schema: str = RUN_RECORD_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, RUN_RECORD_SCHEMA, "Run record")
        _uuid(self.run_id, "run_id")
        _uuid(self.study_id, "study_id")
        _uuid(self.configuration_id, "configuration_id")
        _utc_timestamp(self.created_at, "created_at")
        _digest(self.request_sha256, "request_sha256")
        terminal = self.state in {
            RunState.COMPLETED,
            RunState.FAILED,
            RunState.CANCELLED,
            RunState.INTERRUPTED,
        }
        if terminal != (self.finished_at is not None):
            requirement = "must" if terminal else "must not"
            raise StudyModelError(
                f"finished_at {requirement} be set for {self.state.value} Run"
            )
        if self.finished_at is not None:
            _utc_timestamp(self.finished_at, "finished_at")
            if _parsed_utc(self.finished_at) < _parsed_utc(self.created_at):
                raise StudyModelError("finished_at must not precede created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "study_id": self.study_id,
            "configuration_id": self.configuration_id,
            "state": self.state.value,
            "created_at": self.created_at,
            "request_sha256": self.request_sha256,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> RunRecord:
        _fields(
            payload,
            {
                "schema",
                "run_id",
                "study_id",
                "configuration_id",
                "state",
                "created_at",
                "request_sha256",
                "finished_at",
            },
            set(),
            "Run record",
        )
        state_text = _string(payload, "state", "Run record")
        try:
            state = RunState(state_text)
        except ValueError as error:
            raise StudyModelError(f"unsupported Run state {state_text!r}") from error
        return cls(
            schema=_string(payload, "schema", "Run record"),
            run_id=_string(payload, "run_id", "Run record"),
            study_id=_string(payload, "study_id", "Run record"),
            configuration_id=_string(payload, "configuration_id", "Run record"),
            state=state,
            created_at=_string(payload, "created_at", "Run record"),
            request_sha256=_string(payload, "request_sha256", "Run record"),
            finished_at=_optional_string(payload, "finished_at", "Run record"),
        )


@dataclass(frozen=True, slots=True)
class RunUserMetadata:
    """Human-authored identity for one Run, separate from provenance."""

    run_id: str
    simulation_name: str
    notes: str | None = None
    schema: str = RUN_USER_METADATA_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, RUN_USER_METADATA_SCHEMA, "Run user metadata")
        _uuid(self.run_id, "run_id")
        _nonempty(self.simulation_name, "simulation name")
        if self.notes is not None and self.notes != self.notes.strip():
            raise StudyModelError("Run notes must not have outer whitespace")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "simulation_name": self.simulation_name,
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> RunUserMetadata:
        context = "Run user metadata"
        _fields(
            payload,
            {"schema", "run_id", "simulation_name", "notes"},
            set(),
            context,
        )
        return cls(
            schema=_string(payload, "schema", context),
            run_id=_string(payload, "run_id", context),
            simulation_name=_string(payload, "simulation_name", context),
            notes=_optional_string(payload, "notes", context),
        )


@dataclass(frozen=True, slots=True)
class StudyArtifact:
    artifact_id: str
    run_id: str
    path: str
    role: str
    media_type: str
    byte_count: int
    sha256: str
    schema: str = ARTIFACT_RECORD_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, ARTIFACT_RECORD_SCHEMA, "artifact record")
        _uuid(self.artifact_id, "artifact_id")
        _uuid(self.run_id, "run_id")
        _safe_relative_path(self.path, "artifact path")
        _nonempty(self.role, "artifact role")
        _nonempty(self.media_type, "artifact media_type")
        if isinstance(self.byte_count, bool) or self.byte_count < 0:
            raise StudyModelError("artifact byte_count must be a non-negative integer")
        _digest(self.sha256, "sha256")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "artifact_id": self.artifact_id,
            "run_id": self.run_id,
            "path": self.path,
            "role": self.role,
            "media_type": self.media_type,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> StudyArtifact:
        _fields(
            payload,
            {
                "schema",
                "artifact_id",
                "run_id",
                "path",
                "role",
                "media_type",
                "byte_count",
                "sha256",
            },
            set(),
            "artifact record",
        )
        byte_count = payload["byte_count"]
        if isinstance(byte_count, bool) or not isinstance(byte_count, int):
            raise StudyModelError("artifact byte_count must be an integer")
        return cls(
            schema=_string(payload, "schema", "artifact record"),
            artifact_id=_string(payload, "artifact_id", "artifact record"),
            run_id=_string(payload, "run_id", "artifact record"),
            path=_string(payload, "path", "artifact record"),
            role=_string(payload, "role", "artifact record"),
            media_type=_string(payload, "media_type", "artifact record"),
            byte_count=byte_count,
            sha256=_string(payload, "sha256", "artifact record"),
        )


@dataclass(frozen=True, slots=True)
class Variant:
    variant_id: str
    configuration_id: str
    name: str
    parent_variant_id: str | None
    overrides: tuple[ConfigurationValue, ...]
    schema: str = VARIANT_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, VARIANT_SCHEMA, "analysis variant")
        _uuid(self.variant_id, "variant_id")
        _uuid(self.configuration_id, "configuration_id")
        _nonempty(self.name, "variant name")
        if self.parent_variant_id is not None:
            _uuid(self.parent_variant_id, "parent_variant_id")
            if self.parent_variant_id == self.variant_id:
                raise StudyModelError("variant cannot be its own parent")
        names = [item.name for item in self.overrides]
        if len(names) != len(set(names)):
            raise StudyModelError("variant override names must be unique")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "variant_id": self.variant_id,
            "configuration_id": self.configuration_id,
            "name": self.name,
            "parent_variant_id": self.parent_variant_id,
            "overrides": [item.to_json() for item in self.overrides],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> Variant:
        context = "analysis variant"
        _fields(
            payload,
            {
                "schema",
                "variant_id",
                "configuration_id",
                "name",
                "parent_variant_id",
                "overrides",
            },
            set(),
            context,
        )
        raw_overrides = _array(payload, "overrides", context)
        overrides: list[ConfigurationValue] = []
        for index, value in enumerate(raw_overrides):
            if not isinstance(value, Mapping):
                raise StudyModelError(f"variant override {index} must be an object")
            overrides.append(ConfigurationValue.from_json(value))
        return cls(
            variant_id=_string(payload, "variant_id", context),
            configuration_id=_string(payload, "configuration_id", context),
            name=_string(payload, "name", context),
            parent_variant_id=_optional_string(payload, "parent_variant_id", context),
            overrides=tuple(overrides),
            schema=_string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class ScenarioReplayApproval:
    """Bind a reviewed replay request to its source inputs and current environment."""

    study_id: str
    configuration_id: str
    source_run_id: str
    source_request_sha256: str
    input_digest: str
    environment_sha256: str
    allow_environment_changes: bool = False
    schema: str = SCENARIO_REPLAY_APPROVAL_SCHEMA

    def __post_init__(self) -> None:
        _schema(
            self.schema, SCENARIO_REPLAY_APPROVAL_SCHEMA, "scenario replay approval"
        )
        for name, value in (
            ("study_id", self.study_id),
            ("configuration_id", self.configuration_id),
            ("source_run_id", self.source_run_id),
        ):
            _uuid(value, name)
        for name, value in (
            ("source request SHA-256", self.source_request_sha256),
            ("input digest", self.input_digest),
            ("environment SHA-256", self.environment_sha256),
        ):
            _digest(value, name)
        if not isinstance(self.allow_environment_changes, bool):
            raise StudyModelError("environment change approval must be boolean")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "study_id": self.study_id,
            "configuration_id": self.configuration_id,
            "source_run_id": self.source_run_id,
            "source_request_sha256": self.source_request_sha256,
            "input_digest": self.input_digest,
            "environment_sha256": self.environment_sha256,
            "allow_environment_changes": self.allow_environment_changes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ScenarioReplayApproval:
        context = "scenario replay approval"
        _fields(
            payload,
            {
                "schema",
                "study_id",
                "configuration_id",
                "source_run_id",
                "source_request_sha256",
                "input_digest",
                "environment_sha256",
                "allow_environment_changes",
            },
            set(),
            context,
        )
        allowed = payload["allow_environment_changes"]
        if not isinstance(allowed, bool):
            raise StudyModelError("environment change approval must be boolean")
        return cls(
            _string(payload, "study_id", context),
            _string(payload, "configuration_id", context),
            _string(payload, "source_run_id", context),
            _string(payload, "source_request_sha256", context),
            _string(payload, "input_digest", context),
            _string(payload, "environment_sha256", context),
            allowed,
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class RunDerivation:
    """Immutable lineage for a frozen rerun or an editable scenario fork."""

    derivation_id: str
    source_run_id: str
    source_request_sha256: str
    source_input_digest: str
    kind: RunDerivationKind
    target_run_id: str | None
    target_configuration_id: str | None
    target_version_id: str | None
    created_at: str
    schema: str = RUN_DERIVATION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, RUN_DERIVATION_SCHEMA, "Run derivation")
        _uuid(self.derivation_id, "derivation_id")
        _uuid(self.source_run_id, "source_run_id")
        _digest(self.source_request_sha256, "source request SHA-256")
        _digest(self.source_input_digest, "source input digest")
        _utc_timestamp(self.created_at, "created_at")
        for name, value in (
            ("target_run_id", self.target_run_id),
            ("target_configuration_id", self.target_configuration_id),
            ("target_version_id", self.target_version_id),
        ):
            if value is not None:
                _uuid(value, name)
        if self.kind is RunDerivationKind.FROZEN_RERUN:
            if (
                self.target_run_id is None
                or self.target_run_id == self.source_run_id
                or self.target_configuration_id is not None
                or self.target_version_id is not None
            ):
                raise StudyModelError(
                    "frozen rerun requires a distinct target Run only"
                )
        elif self.kind is RunDerivationKind.SCENARIO_FORK:
            if (
                self.target_run_id is not None
                or self.target_configuration_id is None
                or self.target_version_id is None
            ):
                raise StudyModelError(
                    "scenario fork requires a target analysis and origin version"
                )
        else:
            raise StudyModelError("unsupported Run derivation kind")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "derivation_id": self.derivation_id,
            "source_run_id": self.source_run_id,
            "source_request_sha256": self.source_request_sha256,
            "source_input_digest": self.source_input_digest,
            "kind": self.kind.value,
            "target_run_id": self.target_run_id,
            "target_configuration_id": self.target_configuration_id,
            "target_version_id": self.target_version_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> RunDerivation:
        context = "Run derivation"
        _fields(
            payload,
            {
                "schema",
                "derivation_id",
                "source_run_id",
                "source_request_sha256",
                "source_input_digest",
                "kind",
                "target_run_id",
                "target_configuration_id",
                "target_version_id",
                "created_at",
            },
            set(),
            context,
        )
        return cls(
            _string(payload, "derivation_id", context),
            _string(payload, "source_run_id", context),
            _string(payload, "source_request_sha256", context),
            _string(payload, "source_input_digest", context),
            RunDerivationKind(_string(payload, "kind", context)),
            _optional_string(payload, "target_run_id", context),
            _optional_string(payload, "target_configuration_id", context),
            _optional_string(payload, "target_version_id", context),
            _string(payload, "created_at", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class SavedComparison:
    """Stable identity and human label for a sequence of comparison revisions."""

    comparison_id: str
    study_id: str
    kind: ComparisonKind
    name: str
    notes: str | None
    created_at: str
    schema: str = SAVED_COMPARISON_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, SAVED_COMPARISON_SCHEMA, "saved comparison")
        _uuid(self.comparison_id, "comparison_id")
        _uuid(self.study_id, "study_id")
        if not isinstance(self.kind, ComparisonKind):
            raise StudyModelError("unsupported comparison kind")
        _nonempty(self.name, "comparison name")
        if self.notes is not None and (
            not self.notes or self.notes != self.notes.strip()
        ):
            raise StudyModelError(
                "comparison notes must be non-empty without outer whitespace"
            )
        _utc_timestamp(self.created_at, "created_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "comparison_id": self.comparison_id,
            "study_id": self.study_id,
            "kind": self.kind.value,
            "name": self.name,
            "notes": self.notes,
            "created_at": self.created_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> SavedComparison:
        context = "saved comparison"
        _fields(
            payload,
            {
                "schema",
                "comparison_id",
                "study_id",
                "kind",
                "name",
                "notes",
                "created_at",
            },
            set(),
            context,
        )
        return cls(
            _string(payload, "comparison_id", context),
            _string(payload, "study_id", context),
            _comparison_kind(_string(payload, "kind", context)),
            _string(payload, "name", context),
            _optional_string(payload, "notes", context),
            _string(payload, "created_at", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class ComparisonRevision:
    """Immutable baseline/variant evidence and method for one saved comparison."""

    revision_id: str
    comparison_id: str
    study_id: str
    kind: ComparisonKind
    baseline_run_id: str
    baseline_artifact_id: str
    baseline_artifact_sha256: str
    variant_run_id: str
    variant_artifact_id: str
    variant_artifact_sha256: str
    transformation: str
    transformation_version: int
    warnings: tuple[tuple[str, str], ...]
    parent_revision_id: str | None
    created_at: str
    # Scenario revisions name their alignment; forward revisions have none.
    alignment: str | None = None
    schema: str = COMPARISON_REVISION_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, COMPARISON_REVISION_SCHEMA, "comparison revision")
        for name, value in (
            ("revision_id", self.revision_id),
            ("comparison_id", self.comparison_id),
            ("study_id", self.study_id),
            ("baseline_run_id", self.baseline_run_id),
            ("baseline_artifact_id", self.baseline_artifact_id),
            ("variant_run_id", self.variant_run_id),
            ("variant_artifact_id", self.variant_artifact_id),
        ):
            _uuid(value, name)
        if self.parent_revision_id is not None:
            _uuid(self.parent_revision_id, "parent_revision_id")
            if self.parent_revision_id == self.revision_id:
                raise StudyModelError("comparison revision cannot be its own parent")
        if not isinstance(self.kind, ComparisonKind):
            raise StudyModelError("unsupported comparison kind")
        _digest(self.baseline_artifact_sha256, "baseline artifact SHA-256")
        _digest(self.variant_artifact_sha256, "variant artifact SHA-256")
        if self.baseline_run_id == self.variant_run_id:
            raise StudyModelError("comparison requires two distinct Runs")
        if self.baseline_artifact_id == self.variant_artifact_id:
            raise StudyModelError("comparison requires two distinct artifacts")
        if (
            isinstance(self.transformation_version, bool)
            or (
                self.transformation,
                self.transformation_version,
            )
            != COMPARISON_TRANSFORMATIONS[self.kind]
        ):
            raise StudyModelError(
                f"unsupported {self.kind.value} comparison transformation"
            )
        if (self.kind is ComparisonKind.SCENARIO) != (
            self.alignment in SCENARIO_ALIGNMENTS
        ) or (self.kind is ComparisonKind.FORWARD and self.alignment is not None):
            raise StudyModelError(
                "scenario comparisons require an alignment; others accept none"
            )
        for code, message in self.warnings:
            if _WARNING_CODE.fullmatch(code) is None:
                raise StudyModelError("comparison warning code is malformed")
            _nonempty(message, "comparison warning message")
        _utc_timestamp(self.created_at, "created_at")

    @property
    def pair(self) -> tuple[str, str, str, str]:
        return (
            self.baseline_run_id,
            self.baseline_artifact_id,
            self.variant_run_id,
            self.variant_artifact_id,
        )

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "revision_id": self.revision_id,
            "comparison_id": self.comparison_id,
            "study_id": self.study_id,
            "kind": self.kind.value,
            "baseline": {
                "run_id": self.baseline_run_id,
                "artifact_id": self.baseline_artifact_id,
                "artifact_sha256": self.baseline_artifact_sha256,
            },
            "variant": {
                "run_id": self.variant_run_id,
                "artifact_id": self.variant_artifact_id,
                "artifact_sha256": self.variant_artifact_sha256,
            },
            "transformation": self.transformation,
            "transformation_version": self.transformation_version,
            "warnings": [
                {"code": code, "message": message} for code, message in self.warnings
            ],
            "parent_revision_id": self.parent_revision_id,
            "created_at": self.created_at,
            "alignment": self.alignment,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ComparisonRevision:
        context = "comparison revision"
        _fields(
            payload,
            {
                "schema",
                "revision_id",
                "comparison_id",
                "study_id",
                "kind",
                "baseline",
                "variant",
                "transformation",
                "transformation_version",
                "warnings",
                "parent_revision_id",
                "created_at",
                "alignment",
            },
            set(),
            context,
        )
        sources: list[tuple[str, str, str]] = []
        for role in ("baseline", "variant"):
            source = _object(payload, role, context)
            source_context = f"{context}.{role}"
            _fields(
                source,
                {"run_id", "artifact_id", "artifact_sha256"},
                set(),
                source_context,
            )
            sources.append(
                (
                    _string(source, "run_id", source_context),
                    _string(source, "artifact_id", source_context),
                    _string(source, "artifact_sha256", source_context),
                )
            )
        warnings: list[tuple[str, str]] = []
        for item in _array(payload, "warnings", context):
            if not isinstance(item, Mapping):
                raise StudyModelError(f"{context}.warnings entries must be objects")
            warning_context = f"{context}.warnings"
            _fields(item, {"code", "message"}, set(), warning_context)
            warnings.append(
                (
                    _string(item, "code", warning_context),
                    _string(item, "message", warning_context),
                )
            )
        return cls(
            _string(payload, "revision_id", context),
            _string(payload, "comparison_id", context),
            _string(payload, "study_id", context),
            _comparison_kind(_string(payload, "kind", context)),
            *sources[0],
            *sources[1],
            _string(payload, "transformation", context),
            _integer(payload, "transformation_version", context),
            tuple(warnings),
            _optional_string(payload, "parent_revision_id", context),
            _string(payload, "created_at", context),
            _optional_string(payload, "alignment", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class RunQuantity:
    """One named result quantity a Run reports, such as an output or metric."""

    name: str
    role: QuantityRole
    unit: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.name, "quantity name")
        if not isinstance(self.role, QuantityRole):
            raise StudyModelError("unsupported quantity role")
        if self.unit is not None:
            _nonempty(self.unit, "quantity unit")

    def to_json(self) -> dict[str, object]:
        return {"name": self.name, "role": self.role.value, "unit": self.unit}


@dataclass(frozen=True, slots=True)
class RunFacts:
    """Searchable facts derived from one Run's verified frozen inputs and results.

    Facts are an index: they can always be rebuilt from the Run's files, and a
    Run without facts is unknown rather than non-matching.
    """

    run_id: str
    model_revision_id: str
    model_id: str
    seed: int | None
    deterministic: bool
    results_indexed: bool
    quantities: tuple[RunQuantity, ...]
    indexed_at: str
    schema: str = RUN_FACTS_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, RUN_FACTS_SCHEMA, "Run facts")
        _uuid(self.run_id, "run_id")
        _uuid(self.model_revision_id, "model_revision_id")
        _uuid(self.model_id, "model_id")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise StudyModelError("Run facts seed must be an integer or null")
        if self.deterministic != (self.seed is None):
            raise StudyModelError("only stochastic Runs have a seed")
        if not self.results_indexed and self.quantities:
            raise StudyModelError("quantities require indexed results")
        keys = [(item.role, item.name) for item in self.quantities]
        if len(keys) != len(set(keys)) or keys != sorted(keys):
            raise StudyModelError("Run quantities must be unique and ordered")
        _utc_timestamp(self.indexed_at, "indexed_at")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "model_revision_id": self.model_revision_id,
            "model_id": self.model_id,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "results_indexed": self.results_indexed,
            "quantities": [item.to_json() for item in self.quantities],
            "indexed_at": self.indexed_at,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> RunFacts:
        context = "Run facts"
        _fields(
            payload,
            {
                "schema",
                "run_id",
                "model_revision_id",
                "model_id",
                "seed",
                "deterministic",
                "results_indexed",
                "quantities",
                "indexed_at",
            },
            set(),
            context,
        )
        seed = payload.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise StudyModelError(f"{context}.seed must be an integer or null")
        flags = []
        for key in ("deterministic", "results_indexed"):
            value = payload.get(key)
            if not isinstance(value, bool):
                raise StudyModelError(f"{context}.{key} must be a boolean")
            flags.append(value)
        quantities = []
        for item in _array(payload, "quantities", context):
            if not isinstance(item, Mapping):
                raise StudyModelError(f"{context}.quantities entries must be objects")
            _fields(item, {"name", "role", "unit"}, set(), f"{context}.quantities")
            try:
                role = QuantityRole(_string(item, "role", context))
            except ValueError as error:
                raise StudyModelError("unsupported quantity role") from error
            quantities.append(
                RunQuantity(
                    _string(item, "name", context),
                    role,
                    _optional_string(item, "unit", context),
                )
            )
        return cls(
            _string(payload, "run_id", context),
            _string(payload, "model_revision_id", context),
            _string(payload, "model_id", context),
            seed,
            flags[0],
            flags[1],
            tuple(quantities),
            _string(payload, "indexed_at", context),
            _string(payload, "schema", context),
        )


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    edge_id: str
    study_id: str
    source_id: str
    target_id: str
    kind: DependencyKind
    schema: str = DEPENDENCY_EDGE_SCHEMA

    def __post_init__(self) -> None:
        _schema(self.schema, DEPENDENCY_EDGE_SCHEMA, "dependency edge")
        _uuid(self.edge_id, "edge_id")
        _uuid(self.study_id, "study_id")
        _uuid(self.source_id, "source_id")
        _uuid(self.target_id, "target_id")
        if self.source_id == self.target_id:
            raise StudyModelError("dependency edge cannot reference itself")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "edge_id": self.edge_id,
            "study_id": self.study_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "kind": self.kind.value,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> DependencyEdge:
        context = "dependency edge"
        _fields(
            payload,
            {"schema", "edge_id", "study_id", "source_id", "target_id", "kind"},
            set(),
            context,
        )
        kind_text = _string(payload, "kind", context)
        try:
            kind = DependencyKind(kind_text)
        except ValueError as error:
            raise StudyModelError(
                f"unsupported dependency kind {kind_text!r}"
            ) from error
        return cls(
            edge_id=_string(payload, "edge_id", context),
            study_id=_string(payload, "study_id", context),
            source_id=_string(payload, "source_id", context),
            target_id=_string(payload, "target_id", context),
            kind=kind,
            schema=_string(payload, "schema", context),
        )


def _fields(
    payload: Mapping[str, object],
    required: set[str],
    optional: set[str],
    context: str,
) -> None:
    fields = set(payload)
    missing = sorted(required - fields)
    unknown = sorted(fields - required - optional)
    if missing:
        raise StudyModelError(f"{context} is missing fields: {', '.join(missing)}")
    if unknown:
        raise StudyModelError(f"{context} has unknown fields: {', '.join(unknown)}")


def _string(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise StudyModelError(f"{context}.{key} must be a string")
    return value


def _integer(payload: Mapping[str, object], key: str, context: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise StudyModelError(f"{context}.{key} must be an integer")
    return value


def _optional_string(
    payload: Mapping[str, object], key: str, context: str
) -> str | None:
    value = payload.get(key)
    if value is not None and not isinstance(value, str):
        raise StudyModelError(f"{context}.{key} must be a string or null")
    return value


def _array(payload: Mapping[str, object], key: str, context: str) -> Sequence[object]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"{context}.{key} must be an array")
    return value


def _object(
    payload: Mapping[str, object], key: str, context: str
) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping) or not all(
        isinstance(item, str) for item in value
    ):
        raise StudyModelError(f"{context}.{key} must be an object")
    return value


def _comparison_kind(value: str) -> ComparisonKind:
    try:
        return ComparisonKind(value)
    except ValueError as error:
        raise StudyModelError(f"unsupported comparison kind {value!r}") from error


def _schema(actual: str, expected: str, context: str) -> None:
    if actual != expected:
        raise StudyModelError(
            f"unsupported {context} schema {actual!r}; expected {expected!r}"
        )


def _uuid(value: str, field: str) -> None:
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise StudyModelError(f"{field} must be a UUID") from error
    if str(parsed) != value:
        raise StudyModelError(f"{field} must use canonical lowercase UUID syntax")


def _utc_timestamp(value: str, field: str) -> None:
    if not value.endswith("Z"):
        raise StudyModelError(f"{field} must be an RFC 3339 UTC timestamp ending in Z")
    try:
        parsed = datetime.fromisoformat(f"{value[:-1]}+00:00")
    except ValueError as error:
        raise StudyModelError(f"{field} must be an RFC 3339 timestamp") from error
    if parsed.utcoffset() != UTC.utcoffset(parsed):
        raise StudyModelError(f"{field} must be in UTC")


def _parsed_utc(value: str) -> datetime:
    return datetime.fromisoformat(f"{value[:-1]}+00:00")


def _digest(value: str, field: str) -> None:
    if _SHA256.fullmatch(value) is None:
        raise StudyModelError(f"{field} must be a lowercase SHA-256 digest")


def _nonempty(value: str, field: str) -> None:
    if not value or value != value.strip():
        raise StudyModelError(f"{field} must be non-empty without outer whitespace")


def _safe_relative_path(value: str, field: str) -> None:
    if "\\" in value:
        raise StudyModelError(f"{field} must use POSIX separators")
    path = PurePosixPath(value)
    if not value or path.is_absolute() or "." in path.parts or ".." in path.parts:
        raise StudyModelError(f"unsafe Study-relative {field} {value!r}")
    if path.as_posix() != value:
        raise StudyModelError(f"{field} is not canonical: {value!r}")


def _nonnegative_int(value: int, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise StudyModelError(f"{field} must be a non-negative integer")


def _validate_unit(unit: str, name: str) -> None:
    from kinedym.units import UnitError, default_unit_system

    if not unit or unit != unit.strip():
        raise StudyModelError(f"configuration value {name!r} has an invalid unit")
    try:
        default_unit_system().parse(unit)
    except UnitError as error:
        raise StudyModelError(
            f"configuration value {name!r} has an invalid unit: {unit!r}"
        ) from error


__all__ = [
    "ANALYSIS_CONFIGURATION_SCHEMA",
    "ANALYSIS_DRAFT_SCHEMA",
    "ANALYSIS_RESTORE_EVENT_SCHEMA",
    "ARTIFACT_RECORD_SCHEMA",
    "COMPARISON_REVISION_SCHEMA",
    "COMPARISON_TRANSFORMATIONS",
    "DATASET_REVISION_SCHEMA",
    "DEPENDENCY_EDGE_SCHEMA",
    "LIBRARY_MODEL_SCHEMA",
    "LIBRARY_VERSION_SCHEMA",
    "MODEL_DRAFT_SCHEMA",
    "MODEL_IDENTITY_SCHEMA",
    "MODEL_REVISION_SCHEMA",
    "MODEL_USER_METADATA_SCHEMA",
    "RUN_DERIVATION_SCHEMA",
    "RUN_FACTS_SCHEMA",
    "RUN_RECORD_SCHEMA",
    "RUN_USER_METADATA_SCHEMA",
    "SAVED_COMPARISON_SCHEMA",
    "SCENARIO_ALIGNMENTS",
    "SCENARIO_REPLAY_APPROVAL_SCHEMA",
    "SCENARIO_RESTORE_EVENT_SCHEMA",
    "STUDY_SCHEMA",
    "VARIANT_SCHEMA",
    "AnalysisConfiguration",
    "AnalysisDraft",
    "AnalysisKind",
    "AnalysisRestoreEvent",
    "ComparisonKind",
    "ComparisonRevision",
    "ConfigurationValue",
    "DatasetRevision",
    "DependencyEdge",
    "DependencyKind",
    "LibraryModel",
    "LibraryVersion",
    "ModelDraft",
    "ModelIdentity",
    "ModelRevision",
    "ModelUserMetadata",
    "QuantityRole",
    "RunDerivation",
    "RunDerivationKind",
    "RunFacts",
    "RunQuantity",
    "RunRecord",
    "RunState",
    "RunUserMetadata",
    "SavedComparison",
    "ScenarioReplayApproval",
    "ScenarioRestoreEvent",
    "SnapshotStatus",
    "Study",
    "StudyArtifact",
    "StudyDerivationKind",
    "StudyLifecycleState",
    "StudyModelError",
    "Variant",
]
