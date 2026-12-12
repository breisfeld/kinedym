"""Shared capture of transient analysis settings and automatic model sources."""

from __future__ import annotations

import importlib.metadata
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from kinedym.result_bundle import sha256_bytes
from kinedym.study_models import (
    AnalysisConfiguration,
    ConfigurationValue,
    ModelRevision,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError
from kinedym.study_snapshot import ResolvedExecutionConfiguration


def transient_configuration(
    configuration: AnalysisConfiguration, overrides: tuple[ConfigurationValue, ...]
) -> AnalysisConfiguration:
    names = [item.name for item in overrides]
    if len(names) != len(set(names)):
        raise StudyRepositoryError("duplicate run override settings")
    values = {item.name: item for item in configuration.values}
    values.update((item.name, item) for item in overrides)
    return replace(configuration, values=tuple(values.values()))


def require_same_resolution(
    rebuilt: ResolvedExecutionConfiguration, captured: ResolvedExecutionConfiguration
) -> None:
    """Refuse a frozen rerun this version would interpret differently."""
    if rebuilt == captured:
        return
    first, second = rebuilt.to_json(), captured.to_json()
    differing = sorted(key for key in second if first.get(key) != second[key])
    raise StudyRepositoryError(
        "this version of Kinedym resolves the captured task differently "
        f"({', '.join(differing)}); a frozen rerun would change its meaning"
    )


def register_run_source(
    repository: StudyRepository, base_revision_id: str, text: str, blob: Path
) -> ModelRevision:
    """Register or reuse automatic source identity within a submission transaction."""
    base = repository.get_model_revision(base_revision_id)
    if base is None:
        raise StudyRepositoryError("base model revision is unavailable")
    data = text.encode("utf-8")
    digest = sha256_bytes(data)
    if digest == base.sha256:
        return base
    snapshot = repository.find_model_run_snapshot(base.revision_id, digest)
    if snapshot is None:
        snapshot = ModelRevision(
            str(uuid4()),
            repository.study.study_id,
            blob.relative_to(repository.root).as_posix(),
            digest,
            len(data),
            importlib.metadata.version("kinedym"),
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        repository.add_model_run_snapshot(snapshot, base.revision_id)
    return snapshot
