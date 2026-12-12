"""Compare the resolved settings of two Runs or named versions, without results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from kinedym.analysis_editor import AnalysisEditorService
from kinedym.run_detail import IntegrityState, RunDetailService
from kinedym.study_models import ConfigurationValue, StudyModelError
from kinedym.study_repository import StudyRepository
from kinedym.study_snapshot import ResolvedExecutionConfiguration


class SettingsSourceKind(StrEnum):
    RUN = "run"
    ANALYSIS_VERSION = "analysis_version"


class SettingStatus(StrEnum):
    SAME = "same"
    CHANGED = "changed"
    BASELINE_ONLY = "baseline_only"
    VARIANT_ONLY = "variant_only"


@dataclass(frozen=True, slots=True)
class SettingsSource:
    kind: SettingsSourceKind
    identifier: str
    name: str
    label: str
    resolved: ResolvedExecutionConfiguration


@dataclass(frozen=True, slots=True)
class SettingRow:
    section: str
    name: str
    baseline: str | None
    variant: str | None

    @property
    def status(self) -> SettingStatus:
        if self.baseline == self.variant:
            return SettingStatus.SAME
        if self.variant is None:
            return SettingStatus.BASELINE_ONLY
        if self.baseline is None:
            return SettingStatus.VARIANT_ONLY
        return SettingStatus.CHANGED


@dataclass(frozen=True, slots=True)
class SettingsComparison:
    baseline: SettingsSource
    variant: SettingsSource
    rows: tuple[SettingRow, ...]

    @property
    def differences(self) -> tuple[SettingRow, ...]:
        return tuple(row for row in self.rows if row.status is not SettingStatus.SAME)


class SettingsComparisonService:
    """Compare verified captured settings exactly; no units are converted."""

    def __init__(
        self,
        detail_service: RunDetailService | None = None,
        editor_service: AnalysisEditorService | None = None,
    ) -> None:
        self._detail_service = detail_service or RunDetailService()
        self._editor_service = editor_service or AnalysisEditorService()

    def compare(
        self,
        root: str | Path,
        baseline: tuple[SettingsSourceKind, str],
        variant: tuple[SettingsSourceKind, str],
    ) -> SettingsComparison:
        if baseline == variant:
            raise StudyModelError("settings comparison requires two distinct sources")
        first = self.load_source(root, *baseline)
        second = self.load_source(root, *variant)
        with StudyRepository.open(root) as repository:
            first_rows = _flatten(repository, first.resolved)
            second_rows = _flatten(repository, second.resolved)
        keys = list(first_rows)
        keys.extend(key for key in second_rows if key not in first_rows)
        return SettingsComparison(
            first,
            second,
            tuple(
                SettingRow(*key, first_rows.get(key), second_rows.get(key))
                for key in keys
            ),
        )

    def load_source(
        self, root: str | Path, kind: SettingsSourceKind, identifier: str
    ) -> SettingsSource:
        if kind is SettingsSourceKind.RUN:
            detail = self._detail_service.load(root, identifier)
            if (
                detail.resolved_configuration is None
                or detail.input_integrity is not IntegrityState.VERIFIED
            ):
                raise StudyModelError(
                    f"Run {identifier} has no verified captured settings: "
                    f"{detail.input_integrity_detail}"
                )
            name = (
                detail.configuration_name
                if detail.user_metadata is None
                else detail.user_metadata.simulation_name
            )
            return SettingsSource(
                kind,
                identifier,
                name,
                f"{name} ({detail.run.state.value})",
                detail.resolved_configuration,
            )
        document = self._editor_service.load_version(root, identifier)
        with StudyRepository.open(root) as repository:
            metadata = repository.get_analysis_version_metadata(identifier)
        label = identifier if metadata is None else metadata.label
        return SettingsSource(
            kind,
            identifier,
            label,
            f"{label} ({document.configuration.name} version)",
            document.resolved,
        )


def _flatten(
    repository: StudyRepository, resolved: ResolvedExecutionConfiguration
) -> dict[tuple[str, str], str]:
    """Return ordered, display-ready settings keyed by (section, name)."""
    rows: dict[tuple[str, str], str] = {}
    task = resolved.task
    rows[("Task", "Analysis mode")] = task.kind.value
    rows[("Task", "Task")] = task.name
    rows[("Task", "Model declaration")] = task.model
    revision = repository.get_model_revision(resolved.model_revision_id)
    model_metadata = repository.get_model_user_metadata(resolved.model_revision_id)
    rows[("Model", "Model")] = (
        resolved.model_revision_id if model_metadata is None else model_metadata.name
    )
    # Different revisions with identical bytes are the same source.
    rows[("Model", "Source SHA-256")] = (
        "unavailable" if revision is None else revision.sha256
    )
    datasets: list[str] = []
    for revision_id in resolved.dataset_revision_ids:
        dataset = repository.get_dataset_revision(revision_id)
        datasets.append(
            revision_id if dataset is None else f"{dataset.name} · {dataset.sha256}"
        )
    rows[("Data", "Datasets")] = "\n".join(sorted(datasets)) or "none"
    engine = resolved.engine
    rows[("Engine", "Solver")] = engine.solver
    rows[("Engine", "Integrator")] = engine.integrator or "none"
    rows[("Engine", "Sampler")] = engine.sampler or "none"
    for option in sorted(engine.options, key=lambda item: item.name):
        rows[("Engine", option.name)] = _value_text(option)
    randomness = resolved.randomness
    rows[("Randomness", "Algorithm")] = randomness.algorithm or "deterministic"
    rows[("Randomness", "Seed")] = (
        "none" if randomness.seed is None else str(randomness.seed)
    )
    rows[("Randomness", "Streams")] = ", ".join(randomness.streams) or "none"
    rows[("Outputs", "Formats")] = ", ".join(sorted(resolved.outputs)) or "none"
    for value in sorted(resolved.values, key=lambda item: item.name):
        rows[("Settings", value.name)] = _value_text(value)
    return rows


def _value_text(value: ConfigurationValue) -> str:
    text = json.dumps(value.value, ensure_ascii=False)
    return text if value.unit is None else f"{text} [{value.unit}]"
