"""Derive searchable Run facts from verified frozen inputs and results."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kinedym.run_detail import IntegrityState, RunDetail, RunDetailService
from kinedym.study_models import (
    QuantityRole,
    RunFacts,
    RunQuantity,
    RunState,
    StudyModelError,
)
from kinedym.study_repository import StudyRepository, StudyRepositoryError


@dataclass(frozen=True, slots=True)
class RunIndexReport:
    indexed: tuple[str, ...]
    # (Run ID, reason) for Runs left unknown, e.g. inputs that do not verify.
    unindexed: tuple[tuple[str, str], ...]
    stopped: bool = False


class RunFactsService:
    """Index Runs only from files that verify; never infer missing facts."""

    def __init__(self, detail_service: RunDetailService | None = None) -> None:
        self._detail_service = detail_service or RunDetailService()

    def facts_for(self, root: str | Path, run_id: str) -> RunFacts | None:
        """Return facts from verified files, or None when inputs do not verify."""
        detail = self._detail_service.load(root, run_id)
        resolved = detail.resolved_configuration
        if resolved is None or detail.input_integrity is not IntegrityState.VERIFIED:
            return None
        with StudyRepository.open(root) as repository:
            model_id = repository.model_identity_for_revision(
                resolved.model_revision_id
            ).model_id
        results_indexed = (
            detail.run.state is RunState.COMPLETED
            and detail.integrity is IntegrityState.VERIFIED
        )
        return RunFacts(
            run_id,
            resolved.model_revision_id,
            model_id,
            resolved.randomness.seed,
            resolved.randomness.seed is None,
            results_indexed,
            _quantities(root, detail) if results_indexed else (),
            datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z"),
        )

    def index_missing(
        self,
        root: str | Path,
        *,
        batch: int = 50,
        should_stop: Callable[[], bool] | None = None,
    ) -> RunIndexReport:
        """Index every finished Run without facts, in bounded batches."""
        indexed: list[str] = []
        unindexed: list[tuple[str, str]] = []
        cursor: tuple[str, str] | None = None
        while True:
            with StudyRepository.open(root) as repository:
                pending = repository.runs_without_facts(after=cursor, limit=batch)
            if not pending:
                return RunIndexReport(tuple(indexed), tuple(unindexed))
            for position in pending:
                if should_stop is not None and should_stop():
                    return RunIndexReport(tuple(indexed), tuple(unindexed), True)
                run_id = position[1]
                try:
                    facts = self.facts_for(root, run_id)
                except (OSError, ValueError, StudyRepositoryError) as error:
                    unindexed.append((run_id, f"{type(error).__name__}: {error}"))
                    continue
                if facts is None:
                    unindexed.append((run_id, "frozen inputs do not verify"))
                else:
                    with StudyRepository.open(root) as repository:
                        repository.set_run_facts(facts)
                    indexed.append(run_id)
            cursor = pending[-1]


def _quantities(root: str | Path, detail: RunDetail) -> tuple[RunQuantity, ...]:
    found: dict[tuple[QuantityRole, str], str | None] = {}
    for item in detail.artifacts:
        artifact = item.artifact
        if (
            item.integrity is not IntegrityState.VERIFIED
            or artifact.media_type != "application/json"
        ):
            continue
        payload: object = json.loads((Path(root) / artifact.path).read_bytes())
        if not isinstance(payload, Mapping):
            raise StudyModelError(f"artifact {artifact.artifact_id} is not an object")
        for role, name, unit in _named_quantities(payload):
            found.setdefault((role, name), unit)
    return tuple(
        RunQuantity(name, role, unit) for (role, name), unit in sorted(found.items())
    )


def _named_quantities(
    payload: Mapping[str, object],
) -> tuple[tuple[QuantityRole, str, str | None], ...]:
    schema = payload.get("schema")
    rows: list[tuple[QuantityRole, str, str | None]] = []
    if schema == "kinedym.study-scenario-result/v2":
        for key, role in (
            ("outputs", QuantityRole.OUTPUT),
            ("states", QuantityRole.STATE),
        ):
            for name, series in _mapping(payload.get(key)).items():
                rows.append((role, name, _unit(_mapping(series).get("unit"))))
    elif schema == "kinedym.study-forward-result/v1":
        result = _mapping(payload.get("result"))
        units = _mapping(result.get("metric_units"))
        for name in _mapping(result.get("metric_values")):
            rows.append((QuantityRole.METRIC, name, _unit(units.get(name))))
    elif schema == "kinedym.study-estimation-result/v1":
        # Parameters are spread over population-level and hierarchical nodes;
        # diagnostic keys use internal sampler names and are deliberately ignored.
        result = _mapping(payload.get("result"))
        for key in ("population", "nodes"):
            entries = result.get(key)
            for entry in entries if isinstance(entries, list) else ():
                parameter = _mapping(entry).get("parameter")
                if isinstance(parameter, str) and parameter:
                    rows.append((QuantityRole.PARAMETER, parameter, None))
    return tuple(rows)


def _unit(value: object) -> str | None:
    """Results store an undeclared unit as an empty string."""
    return value.strip() or None if isinstance(value, str) else None


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        return {}
    return value
