"""Bounded metadata history shared by the Workbench and headless clients."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import UUID

from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.study_models import RunState
from kinedym.study_repository import (
    HistoryOrder,
    RunFactFilter,
    StudyRepository,
    StudyRepositoryError,
    history_sort_key,
)

type HistoryCursor = tuple[str, str]

__all__ = [
    "HistoryCursor",
    "HistoryEntry",
    "HistoryKind",
    "HistoryOrder",
    "HistoryPage",
    "HistoryQuery",
    "StudyHistoryService",
    "history_timestamp",
]


class HistoryKind(StrEnum):
    RUNS = "runs"
    ANALYSIS_VERSIONS = "analysis_versions"
    MODEL_REVISIONS = "model_revisions"
    COMPARISON_REVISIONS = "comparison_revisions"
    UNIFIED = "unified"


@dataclass(frozen=True, slots=True)
class HistoryQuery:
    kind: HistoryKind = HistoryKind.RUNS
    configuration_id: str | None = None
    state: RunState | None = None
    text: str = ""
    limit: int = 50
    model_id: str | None = None
    include_run_snapshots: bool = False
    comparison_id: str | None = None
    order: HistoryOrder = HistoryOrder.NEWEST
    created_from: str | None = None
    created_before: str | None = None
    tag: str | None = None
    seed: int | None = None
    quantity: str | None = None

    @property
    def fact_filter(self) -> RunFactFilter:
        return RunFactFilter(
            self.model_id if self.kind is HistoryKind.RUNS else None,
            self.seed,
            self.quantity,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.kind, HistoryKind):
            raise ValueError("unsupported history kind")
        if not isinstance(self.order, HistoryOrder):
            raise ValueError("unsupported history order")
        if self.order is HistoryOrder.NAME and self.kind not in (
            HistoryKind.RUNS,
            HistoryKind.UNIFIED,
        ):
            raise ValueError("only Run history can be ordered by name")
        if self.kind is HistoryKind.UNIFIED and (
            self.configuration_id is not None
            or self.state is not None
            or self.model_id is not None
            or self.include_run_snapshots
            or self.comparison_id is not None
            or self.tag is not None
            or self.seed is not None
            or self.quantity is not None
        ):
            raise ValueError("unified timeline accepts only text and date filters")
        if self.tag is not None and (
            self.kind is not HistoryKind.RUNS or not self.tag.strip()
        ):
            raise ValueError("tag filters require Run history and a non-empty tag")
        for bound in (self.created_from, self.created_before):
            if bound is not None and _canonical_utc(bound) != bound:
                raise ValueError("history dates must be canonical UTC timestamps")
        if (
            self.created_from is not None
            and self.created_before is not None
            and self.created_from >= self.created_before
        ):
            raise ValueError("history date range must end after it starts")
        if (
            self.comparison_id is not None
            and str(UUID(self.comparison_id)) != self.comparison_id
        ):
            raise ValueError("comparison ID must be a canonical UUID")
        if self.kind is HistoryKind.COMPARISON_REVISIONS:
            if self.configuration_id is not None or self.state is not None:
                raise ValueError(
                    "comparison history accepts no analysis or Run state filter"
                )
        elif self.comparison_id is not None:
            raise ValueError("comparison filters require comparison history")
        if self.model_id is not None and str(UUID(self.model_id)) != self.model_id:
            raise ValueError("model ID must be a canonical UUID")
        if not isinstance(self.include_run_snapshots, bool):
            raise ValueError("snapshot selection must be a boolean")
        if self.kind is HistoryKind.MODEL_REVISIONS:
            if (
                self.model_id is None
                or self.configuration_id is not None
                or self.state is not None
            ):
                raise ValueError(
                    "model history requires a model and no analysis or Run state"
                )
        elif self.include_run_snapshots or (
            self.model_id is not None and self.kind is not HistoryKind.RUNS
        ):
            raise ValueError("model filters require model or Run history")
        if self.kind is not HistoryKind.RUNS and (
            self.seed is not None or self.quantity is not None
        ):
            raise ValueError("seed and quantity filters require Run history")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError("seed filter must be an integer")
        if self.quantity is not None and not self.quantity.strip():
            raise ValueError("quantity filter must be non-empty")
        if (
            self.configuration_id is not None
            and str(UUID(self.configuration_id)) != self.configuration_id
        ):
            raise ValueError("analysis ID must be a canonical UUID")
        if self.state is not None and not isinstance(self.state, RunState):
            raise ValueError("unsupported Run state")
        if self.kind is HistoryKind.ANALYSIS_VERSIONS and (
            self.configuration_id is None or self.state is not None
        ):
            raise ValueError("version history requires an analysis and no Run state")
        if (
            isinstance(self.limit, bool)
            or not isinstance(self.limit, int)
            or not 1 <= self.limit <= 100
        ):
            raise ValueError("history page size must be 1..100")
        if not isinstance(self.text, str):
            raise ValueError("history search must be text")


def history_timestamp(value: datetime) -> str:
    """Format an aware time as the canonical UTC text stored in history rows."""
    if value.tzinfo is None:
        raise ValueError("history dates must include a time zone")
    return (
        value.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")
    )


def _canonical_utc(value: str) -> str:
    if not value.endswith("Z"):
        raise ValueError("history dates must be UTC timestamps ending in Z")
    return history_timestamp(datetime.fromisoformat(f"{value[:-1]}+00:00"))


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    entity_id: str
    name: str
    created_at: str
    analysis_name: str
    state: RunState | None
    notes: str | None
    sha256: str
    kind: HistoryKind = HistoryKind.RUNS
    kind_label: str = "Named version"
    model_id: str | None = None
    comparison_id: str | None = None
    configuration_id: str | None = None
    tags: tuple[str, ...] = ()
    provenance: str | None = None

    @property
    def cursor(self) -> HistoryCursor:
        return self.created_at, self.entity_id


@dataclass(frozen=True, slots=True)
class HistoryPage:
    study_id: str
    entries: tuple[HistoryEntry, ...]
    total: int
    next_cursor: HistoryCursor | None
    # Runs whose facts are not indexed; they cannot match model/seed/quantity.
    unknown_facts: int = 0


class StudyHistoryService:
    """List registered metadata; file verification stays with detail/restore."""

    def load(
        self,
        root: str | Path,
        query: HistoryQuery,
        *,
        before: HistoryCursor | None = None,
    ) -> HistoryPage:
        with StudyRepository.open(root) as repository, repository.transaction():
            configuration = (
                None
                if query.configuration_id is None
                else repository.get_configuration(query.configuration_id)
            )
            if query.configuration_id is not None and configuration is None:
                raise StudyRepositoryError("unknown history analysis")
            entries: list[HistoryEntry] = []
            unknown = 0
            if query.kind is HistoryKind.UNIFIED:
                entries = self._load_unified(repository, query, before=before)
                total = len(entries)
                has_more = total > query.limit
                if has_more:
                    total = self._count_unified(repository, query)
                return HistoryPage(
                    repository.study.study_id,
                    tuple(entries[: query.limit]),
                    total,
                    entries[query.limit - 1].cursor if has_more else None,
                    unknown,
                )
            if query.kind is HistoryKind.RUNS:
                runs = repository.run_history(
                    configuration_id=query.configuration_id,
                    state=query.state,
                    text=query.text,
                    before=before,
                    limit=query.limit + 1,
                    order=query.order,
                    created_from=query.created_from,
                    created_before=query.created_before,
                    tag=query.tag,
                    facts=query.fact_filter,
                )
                total = repository.count_runs(
                    configuration_id=query.configuration_id,
                    state=query.state,
                    text=query.text,
                    created_from=query.created_from,
                    created_before=query.created_before,
                    tag=query.tag,
                    facts=query.fact_filter,
                )
                if query.fact_filter.active:
                    unknown = repository.count_runs_without_facts()
                has_more = len(runs) > query.limit
                for run in runs[: query.limit]:
                    analysis = repository.get_configuration(run.configuration_id)
                    if analysis is None:
                        raise StudyRepositoryError("history Run has no analysis")
                    metadata = repository.get_run_user_metadata(run.run_id)
                    entries.append(
                        HistoryEntry(
                            run.run_id,
                            run.run_id
                            if metadata is None
                            else metadata.simulation_name,
                            run.created_at,
                            analysis.name,
                            run.state,
                            None if metadata is None else metadata.notes,
                            run.request_sha256,
                            kind=HistoryKind.RUNS,
                            tags=repository.get_tags(run.run_id),
                        )
                    )
            elif query.kind is HistoryKind.ANALYSIS_VERSIONS:
                if configuration is None:
                    raise StudyRepositoryError("version history requires an analysis")
                versions = repository.analysis_versions(
                    configuration.configuration_id,
                    text=query.text,
                    before=before,
                    limit=query.limit + 1,
                    order=query.order,
                    created_from=query.created_from,
                    created_before=query.created_before,
                )
                total = repository.count_analysis_versions(
                    configuration.configuration_id,
                    text=query.text,
                    created_from=query.created_from,
                    created_before=query.created_before,
                )
                has_more = len(versions) > query.limit
                for version in versions[: query.limit]:
                    label = repository.get_analysis_version_metadata(version.version_id)
                    if label is None:
                        raise StudyRepositoryError(
                            "analysis version has no label metadata"
                        )
                    entries.append(
                        HistoryEntry(
                            version.version_id,
                            label.label,
                            version.created_at,
                            configuration.name,
                            None,
                            label.notes,
                            version.sha256,
                            kind=HistoryKind.ANALYSIS_VERSIONS,
                        )
                    )
            elif query.kind is HistoryKind.COMPARISON_REVISIONS:
                comparisons = repository.comparison_revision_history(
                    comparison_id=query.comparison_id,
                    text=query.text,
                    before=before,
                    limit=query.limit + 1,
                    order=query.order,
                    created_from=query.created_from,
                    created_before=query.created_before,
                )
                total = repository.count_comparison_revisions(
                    comparison_id=query.comparison_id,
                    text=query.text,
                    created_from=query.created_from,
                    created_before=query.created_before,
                )
                has_more = len(comparisons) > query.limit
                latest: dict[str, str | None] = {}
                for compared in comparisons[: query.limit]:
                    saved = repository.get_saved_comparison(compared.comparison_id)
                    if saved is None:
                        raise StudyRepositoryError(
                            "comparison revision has no identity"
                        )
                    if saved.comparison_id not in latest:
                        newest = repository.latest_comparison_revision(
                            saved.comparison_id
                        )
                        latest[saved.comparison_id] = (
                            None if newest is None else newest.revision_id
                        )
                    names = []
                    for run_id in (compared.baseline_run_id, compared.variant_run_id):
                        run_metadata = repository.get_run_user_metadata(run_id)
                        names.append(
                            run_id
                            if run_metadata is None
                            else run_metadata.simulation_name
                        )
                    entries.append(
                        HistoryEntry(
                            compared.revision_id,
                            saved.name,
                            compared.created_at,
                            " ↔ ".join(names),
                            None,
                            saved.notes,
                            sha256_bytes(canonical_json_bytes(compared.to_json())),
                            kind=HistoryKind.COMPARISON_REVISIONS,
                            kind_label="Latest revision"
                            if latest[saved.comparison_id] == compared.revision_id
                            else "Earlier revision",
                            comparison_id=saved.comparison_id,
                        )
                    )
            else:
                if query.model_id is None:
                    raise StudyRepositoryError("model history requires a model")
                revisions = repository.model_revision_history(
                    query.model_id,
                    include_run_snapshots=query.include_run_snapshots,
                    text=query.text,
                    before=before,
                    limit=query.limit + 1,
                    order=query.order,
                    created_from=query.created_from,
                    created_before=query.created_before,
                )
                total = repository.count_model_revisions(
                    query.model_id,
                    include_run_snapshots=query.include_run_snapshots,
                    text=query.text,
                    created_from=query.created_from,
                    created_before=query.created_before,
                )
                has_more = len(revisions) > query.limit
                for revision in revisions[: query.limit]:
                    model_metadata = repository.get_model_user_metadata(
                        revision.revision_id
                    )
                    if model_metadata is None:
                        raise StudyRepositoryError(
                            "model revision has no label metadata"
                        )
                    entries.append(
                        HistoryEntry(
                            revision.revision_id,
                            model_metadata.name,
                            revision.created_at,
                            "",
                            None,
                            model_metadata.notes,
                            revision.sha256,
                            kind=HistoryKind.MODEL_REVISIONS,
                            kind_label="Saved revision"
                            if repository.model_run_snapshot_base(revision.revision_id)
                            is None
                            else "Run snapshot",
                            model_id=query.model_id,
                        )
                    )
            return HistoryPage(
                repository.study.study_id,
                tuple(entries),
                total,
                (
                    (history_sort_key(entries[-1].name), entries[-1].entity_id)
                    if query.order is HistoryOrder.NAME
                    else entries[-1].cursor
                )
                if has_more
                else None,
                unknown,
            )

    def _load_unified(
        self,
        repository: StudyRepository,
        query: HistoryQuery,
        *,
        before: HistoryCursor | None,
    ) -> list[HistoryEntry]:
        """Collect and merge the four history streams for a unified timeline."""
        limit = query.limit + 1
        order = query.order
        text = query.text
        created_from = query.created_from
        created_before = query.created_before

        runs = repository.run_history(
            text=text,
            before=before,
            limit=limit,
            order=order,
            created_from=created_from,
            created_before=created_before,
        )
        versions = repository.all_analysis_versions(
            text=text,
            before=before,
            limit=limit,
            order=order,
            created_from=created_from,
            created_before=created_before,
        )
        revisions = repository.all_model_revisions(
            include_run_snapshots=True,
            text=text,
            before=before,
            limit=limit,
            order=order,
            created_from=created_from,
            created_before=created_before,
        )
        comparisons = repository.comparison_revision_history(
            text=text,
            before=before,
            limit=limit,
            order=order,
            created_from=created_from,
            created_before=created_before,
        )

        entries: list[HistoryEntry] = []
        for run in runs:
            analysis = repository.get_configuration(run.configuration_id)
            if analysis is None:
                raise StudyRepositoryError("history Run has no analysis")
            model_revision = repository.get_model_revision(analysis.model_revision_id)
            model_name = analysis.model_revision_id
            if model_revision is not None:
                model_metadata = repository.get_model_user_metadata(
                    model_revision.revision_id
                )
                if model_metadata is not None:
                    model_name = model_metadata.name
            metadata = repository.get_run_user_metadata(run.run_id)
            entries.append(
                HistoryEntry(
                    run.run_id,
                    run.run_id if metadata is None else metadata.simulation_name,
                    run.created_at,
                    analysis.name,
                    run.state,
                    None if metadata is None else metadata.notes,
                    run.request_sha256,
                    kind=HistoryKind.RUNS,
                    kind_label="Run",
                    configuration_id=run.configuration_id,
                    tags=repository.get_tags(run.run_id),
                    provenance=f"{analysis.name} / {model_name}",
                )
            )
        for version in versions:
            label = repository.get_analysis_version_metadata(version.version_id)
            if label is None:
                raise StudyRepositoryError("analysis version has no label metadata")
            configuration = repository.get_configuration(version.configuration_id)
            configuration_name = (
                configuration.name
                if configuration is not None
                else version.configuration_id
            )
            entries.append(
                HistoryEntry(
                    version.version_id,
                    label.label,
                    version.created_at,
                    configuration_name,
                    None,
                    label.notes,
                    version.sha256,
                    kind=HistoryKind.ANALYSIS_VERSIONS,
                    kind_label="Analysis version",
                    configuration_id=version.configuration_id,
                    provenance=configuration_name,
                )
            )
        for revision in revisions:
            model_metadata = repository.get_model_user_metadata(revision.revision_id)
            if model_metadata is None:
                raise StudyRepositoryError("model revision has no label metadata")
            identity = repository.model_identity_for_revision(revision.revision_id)
            base_run_id = repository.model_run_snapshot_base(revision.revision_id)
            snapshot_note = ""
            if base_run_id is not None:
                run_metadata = repository.get_run_user_metadata(base_run_id)
                run_name = (
                    base_run_id
                    if run_metadata is None
                    else run_metadata.simulation_name
                )
                snapshot_note = f" (snapshot of {run_name})"
            entries.append(
                HistoryEntry(
                    revision.revision_id,
                    model_metadata.name,
                    revision.created_at,
                    "",
                    None,
                    model_metadata.notes,
                    revision.sha256,
                    kind=HistoryKind.MODEL_REVISIONS,
                    kind_label="Run snapshot"
                    if base_run_id is not None
                    else "Model revision",
                    model_id=identity.model_id,
                    provenance=f"{model_metadata.name}{snapshot_note}",
                )
            )
        latest: dict[str, str | None] = {}
        for compared in comparisons:
            saved = repository.get_saved_comparison(compared.comparison_id)
            if saved is None:
                raise StudyRepositoryError("comparison revision has no identity")
            if saved.comparison_id not in latest:
                newest = repository.latest_comparison_revision(saved.comparison_id)
                latest[saved.comparison_id] = (
                    None if newest is None else newest.revision_id
                )
            names = []
            for run_id in (compared.baseline_run_id, compared.variant_run_id):
                run_metadata = repository.get_run_user_metadata(run_id)
                names.append(
                    run_id if run_metadata is None else run_metadata.simulation_name
                )
            entries.append(
                HistoryEntry(
                    compared.revision_id,
                    saved.name,
                    compared.created_at,
                    " ↔ ".join(names),
                    None,
                    saved.notes,
                    sha256_bytes(canonical_json_bytes(compared.to_json())),
                    kind=HistoryKind.COMPARISON_REVISIONS,
                    kind_label="Latest revision"
                    if latest[saved.comparison_id] == compared.revision_id
                    else "Earlier revision",
                    comparison_id=saved.comparison_id,
                    provenance=" ↔ ".join(names),
                )
            )

        reverse = order is HistoryOrder.NEWEST
        entries.sort(
            key=lambda entry: (entry.created_at, entry.entity_id), reverse=reverse
        )
        return entries

    def _count_unified(self, repository: StudyRepository, query: HistoryQuery) -> int:
        """Return the total number of matching entities across all history kinds."""
        return (
            repository.count_runs(
                text=query.text,
                created_from=query.created_from,
                created_before=query.created_before,
            )
            + repository.count_all_analysis_versions(
                text=query.text,
                created_from=query.created_from,
                created_before=query.created_before,
            )
            + repository.count_all_model_revisions(
                include_run_snapshots=True,
                text=query.text,
                created_from=query.created_from,
                created_before=query.created_before,
            )
            + repository.count_comparison_revisions(
                text=query.text,
                created_from=query.created_from,
                created_before=query.created_before,
            )
        )
