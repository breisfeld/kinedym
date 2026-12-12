"""SQLite-backed repository for portable Kinedym Study directories."""

from __future__ import annotations

import json
import os
import random
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from kinedym.result_bundle import canonical_json_bytes, sha256_bytes
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisDraft,
    AnalysisRecovery,
    AnalysisRestoreEvent,
    AnalysisVersion,
    AnalysisVersionMetadata,
    ComparisonKind,
    ComparisonRevision,
    DatasetRevision,
    DependencyEdge,
    LibraryModel,
    LibraryVersion,
    ModelDraft,
    ModelIdentity,
    ModelRestoreEvent,
    ModelRevision,
    ModelUserMetadata,
    RunDerivation,
    RunDerivationKind,
    RunFacts,
    RunRecord,
    RunState,
    RunUserMetadata,
    SavedComparison,
    ScenarioRestoreEvent,
    Study,
    StudyArtifact,
    StudyDerivationKind,
    StudyLifecycleState,
    Variant,
)
from kinedym.study_types import HistoryOrder

DATABASE_NAME = "study.sqlite"
MANIFEST_NAME = "study.json"
MIGRATION_VERSION = 7
# SQLite application_id marking a Kinedym Study database ("KDMS" in ASCII).
# Pre-release databases lack it, so they cannot be mistaken for version 1.
APPLICATION_ID = 0x4B444D53
# A bookmark is an ordinary tag with a reserved name and dedicated UI.
BOOKMARK_TAG = "bookmarked"
MAX_TAG_LENGTH = 64
# Seconds a writer waits for another process's SQLite write lock. Stated
# explicitly because the busy handler otherwise comes from sqlite3.connect's
# own default, which this module must not depend on implicitly.
BUSY_TIMEOUT_SECONDS = 5.0
# Additional attempts to acquire the write lock once SQLite reports it busy,
# with exponential backoff plus jitter so competing writers do not resynchronise
# on the same instant. Only the lock acquisition is retried: a failed BEGIN has
# run no caller work, whereas a failed COMMIT is ambiguous and is never retried.
LOCK_ACQUIRE_ATTEMPTS = 3
LOCK_ACQUIRE_BACKOFF_SECONDS = 0.05


class StudyRepositoryError(RuntimeError):
    """A Study directory or repository operation is invalid."""


class DraftConflictError(StudyRepositoryError):
    """Another client saved or discarded the working draft since it was read."""


@dataclass(frozen=True, slots=True)
class RunFactFilter:
    """Exact matches on indexed Run facts; any unset field is unconstrained."""

    model_id: str | None = None
    seed: int | None = None
    quantity: str | None = None

    @property
    def active(self) -> bool:
        return (self.model_id, self.seed, self.quantity) != (None, None, None)


class RunEventKind(StrEnum):
    BASELINE = "baseline"
    REGISTERED = "registered"
    UPDATED = "updated"


@dataclass(frozen=True, slots=True)
class RunEvent:
    """One committed Run observation; baseline events do not reconstruct history."""

    event_id: int
    recorded_at: str
    kind: RunEventKind
    run: RunRecord


class StudyRepository:
    """Own one SQLite connection and its portable Study root.

    Concurrency contract. A Study directory is expected to have **one writing
    process at a time**: the Workbench, its execution worker subprocesses, and
    any ``kinedym study`` invocation all target the same file, and SQLite WAL
    only arbitrates between database writers. WAL coordinates *metadata*, not
    the external immutable objects and staged files this repository references.
    Those are made safe separately and without locks -- objects publish by
    ``os.link`` onto a content-addressed name, Run directories by ``os.replace``
    of a staged tree -- so two processes racing to publish the same bytes
    converge on one object rather than corrupting one. What WAL does not cover
    is read-modify-write over several statements: callers must keep each
    transaction short and must not assume a second writer sees an intermediate
    state. Concurrent readers are supported.
    """

    def __init__(self, root: Path, connection: sqlite3.Connection, study: Study):
        self.root = root
        self._connection = connection
        self._study = study
        self._transaction_active = False

    @classmethod
    def create(cls, root: str | Path, study: Study) -> StudyRepository:
        path = Path(root)
        if path.exists() and any(path.iterdir()):
            raise StudyRepositoryError(f"Study directory is not empty: {path}")
        path.mkdir(parents=True, exist_ok=True)
        connection = _connect(path / DATABASE_NAME)
        try:
            _initialize_schema(connection)
            kind = (
                None if study.derivation_kind is None else study.derivation_kind.value
            )
            connection.execute(
                "INSERT INTO studies ("
                " study_id, name, analysis_kind, lifecycle_state, parent_study_id, "
                " derivation_kind, payload"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    study.study_id,
                    study.name,
                    study.analysis_kind.value,
                    study.lifecycle_state.value,
                    study.parent_study_id,
                    kind,
                    _encode(study.to_json()),
                ),
            )
            connection.commit()
            (path / MANIFEST_NAME).write_bytes(
                canonical_json_bytes(study.to_json()) + b"\n"
            )
        except Exception:
            connection.close()
            raise
        return cls(path.resolve(), connection, study)

    @classmethod
    def open(
        cls, root: str | Path, *, records_root: str | Path | None = None
    ) -> StudyRepository:
        """Open a Study, upgrading its schema and manifest mirror if needed.

        ``records_root`` reads the manifest and database from a copy instead,
        so any upgrade is applied there, while ``root`` still locates every
        registered file. Verification uses this to leave the Study unchanged.
        """
        path = Path(root).resolve()
        records = path if records_root is None else Path(records_root).resolve()
        manifest_path = records / MANIFEST_NAME
        database_path = records / DATABASE_NAME
        if not manifest_path.is_file() or not database_path.is_file():
            raise StudyRepositoryError(f"not a Study directory: {path}")
        manifest = _decode(manifest_path.read_text(encoding="utf-8"))
        connection = _connect(database_path)
        try:
            _initialize_schema(connection)
            if isinstance(manifest, dict) and "analysis_kind" not in manifest:
                # A version 1 manifest predates the Study's fixed mode. The
                # database is authoritative, so take the Study from there and
                # upgrade the manifest mirror.
                study = cls._study_from_database(connection, manifest)
                _write_migrated_manifest(manifest_path, study)
            elif isinstance(manifest, dict) and "lifecycle_state" not in manifest:
                # A version 3 manifest predates Study lifecycle state. Default
                # the field and verify the database agrees on every other value
                # before upgrading the manifest mirror.
                study = Study.from_json(manifest)
                row = connection.execute(
                    "SELECT payload FROM studies WHERE study_id = ?",
                    (study.study_id,),
                ).fetchone()
                if row is None or _text_cell(row, 0) != _encode(study.to_json()):
                    raise StudyRepositoryError("study.json does not match study.sqlite")
                _write_migrated_manifest(manifest_path, study)
            else:
                study = Study.from_json(manifest)
                row = connection.execute(
                    "SELECT payload FROM studies WHERE study_id = ?",
                    (study.study_id,),
                ).fetchone()
                if row is None or _text_cell(row, 0) != _encode(study.to_json()):
                    raise StudyRepositoryError("study.json does not match study.sqlite")
        except Exception:
            connection.close()
            raise
        return cls(path, connection, study)

    @staticmethod
    def _study_from_database(connection: sqlite3.Connection, manifest: object) -> Study:
        """Read the authoritative Study row for a version 1 manifest."""
        if not isinstance(manifest, dict):
            raise StudyRepositoryError("study.json is not a Study manifest")
        study_id = manifest.get("study_id")
        if not isinstance(study_id, str):
            raise StudyRepositoryError("study.json has no study_id")
        row = connection.execute(
            "SELECT payload FROM studies WHERE study_id = ?", (study_id,)
        ).fetchone()
        if row is None:
            raise StudyRepositoryError("study.json does not match study.sqlite")
        return Study.from_json(_decode(_text_cell(row, 0)))

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> StudyRepository:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def migration_version(self) -> int:
        row = self._connection.execute("PRAGMA user_version").fetchone()
        if row is None:
            raise StudyRepositoryError("could not read Study database version")
        value = row[0]
        if isinstance(value, bool) or not isinstance(value, int):
            raise StudyRepositoryError("Study database version is invalid")
        return value

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._transaction_active:
            raise StudyRepositoryError("nested Study transactions are not supported")
        self._begin_write("begin a Study transaction")
        self._transaction_active = True
        try:
            yield
        except Exception:
            self._connection.rollback()
            raise
        else:
            self._commit_write("commit a Study transaction")
        finally:
            self._transaction_active = False

    def _begin_write(self, action: str) -> None:
        for attempt in range(LOCK_ACQUIRE_ATTEMPTS):
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as error:
                if not _is_lock_contention(error) or (
                    attempt == LOCK_ACQUIRE_ATTEMPTS - 1
                ):
                    raise StudyRepositoryError(_write_failure(action, error)) from error
                time.sleep(
                    LOCK_ACQUIRE_BACKOFF_SECONDS * 2**attempt * (0.5 + random.random())
                )

    def _commit_write(self, action: str) -> None:
        try:
            self._connection.commit()
        except sqlite3.OperationalError as error:
            raise StudyRepositoryError(_write_failure(action, error)) from error

    def require_transaction(self) -> None:
        """Reject component writes before they can commit outside their owner."""
        if not self._transaction_active:
            raise StudyRepositoryError("operation requires an active Study transaction")

    def add_model(
        self,
        revision: ModelRevision,
        metadata: ModelUserMetadata,
        *,
        model_id: str | None = None,
    ) -> None:
        """Atomically add an immutable revision and its required identity."""
        if metadata.model_revision_id != revision.revision_id:
            raise StudyRepositoryError(
                "model metadata must identify the model revision being added"
            )
        if not self._transaction_active:
            with self.transaction():
                self.add_model(revision, metadata, model_id=model_id)
            return
        self._require_study(revision.study_id)
        if model_id is None:
            identity = ModelIdentity(
                str(uuid4()), revision.study_id, revision.created_at
            )
            model_id = identity.model_id
            self._insert(
                "model_identities",
                ("model_id", "study_id", "payload"),
                (model_id, identity.study_id, _encode(identity.to_json())),
            )
        elif self.get_model_identity(model_id) is None:
            raise StudyRepositoryError(f"unknown model {model_id}")
        self._insert(
            "model_revisions",
            ("revision_id", "study_id", "payload"),
            (revision.revision_id, revision.study_id, _encode(revision.to_json())),
        )
        self.set_model_user_metadata(metadata)
        self._insert(
            "model_revision_models",
            ("revision_id", "model_id", "created_at"),
            (revision.revision_id, model_id, revision.created_at),
        )

    def get_model_identity(self, model_id: str) -> ModelIdentity | None:
        payload = self._payload("model_identities", "model_id", model_id)
        return None if payload is None else ModelIdentity.from_json(payload)

    def list_model_identities(self) -> tuple[ModelIdentity, ...]:
        return tuple(
            ModelIdentity.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM model_identities ORDER BY model_id", ()
            )
        )

    def model_identity_for_revision(self, revision_id: str) -> ModelIdentity:
        row = self._connection.execute(
            "SELECT identities.payload FROM model_identities AS identities "
            "JOIN model_revision_models AS revisions USING (model_id) "
            "WHERE revisions.revision_id = ?",
            (revision_id,),
        ).fetchone()
        if row is None:
            raise StudyRepositoryError(f"unknown model revision {revision_id}")
        return ModelIdentity.from_json(_decode(_text_cell(row, 0)))

    def add_model_restore_event(self, event: ModelRestoreEvent) -> None:
        """Record restore origin in the same transaction as the draft replacement."""
        if not self._transaction_active:
            raise StudyRepositoryError("restore events require a draft transaction")
        draft = self.get_model_draft(event.model_id)
        if (
            draft is None
            or draft.generation != event.generation
            or draft.base_revision_id != event.target_revision_id
            or draft.text is None
            or sha256_bytes(draft.text.encode("utf-8")) != event.source_sha256
        ):
            raise StudyRepositoryError(
                "restore event does not match the restored draft"
            )
        source = self.get_model_revision(event.source_revision_id)
        if source is None or source.sha256 != event.source_sha256:
            raise StudyRepositoryError(
                "restore event does not match its source revision"
            )
        self._insert(
            "model_restore_events",
            (
                "event_id",
                "model_id",
                "generation",
                "target_revision_id",
                "source_revision_id",
                "source_run_id",
                "payload",
            ),
            (
                event.event_id,
                event.model_id,
                event.generation,
                event.target_revision_id,
                event.source_revision_id,
                event.source_run_id,
                _encode(event.to_json()),
            ),
        )

    def get_model_restore_event(self, event_id: str) -> ModelRestoreEvent:
        payload = self._payload("model_restore_events", "event_id", event_id)
        if payload is None:
            raise StudyRepositoryError("unknown model restore event")
        event = ModelRestoreEvent.from_json(payload)
        events = self.model_restore_events(
            event.model_id, after_generation=event.generation - 1, limit=1
        )
        if events != (event,) or event.event_id != event_id:
            raise StudyRepositoryError("model restore differs from its indexes")
        return event

    def model_restore_events(
        self, model_id: str, *, after_generation: int = 0, limit: int = 50
    ) -> tuple[ModelRestoreEvent, ...]:
        if isinstance(after_generation, bool) or after_generation < 0:
            raise StudyRepositoryError("restore cursor must be non-negative")
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("restore page size must be between 1 and 200")
        if self.get_model_identity(model_id) is None:
            raise StudyRepositoryError(f"unknown model {model_id}")
        rows = self._connection.execute(
            "SELECT event_id, generation, target_revision_id, source_revision_id, "
            "source_run_id, payload FROM model_restore_events "
            "WHERE model_id = ? AND generation > ? ORDER BY generation LIMIT ?",
            (model_id, after_generation, limit),
        ).fetchall()
        events: list[ModelRestoreEvent] = []
        for row in rows:
            event = ModelRestoreEvent.from_json(_decode(_text_cell(row, 5)))
            generation: object = row[1]
            source_run_id = None if row[4] is None else _text_cell(row, 4)
            if (
                isinstance(generation, bool)
                or not isinstance(generation, int)
                or event.generation != generation
                or event.model_id != model_id
                or event.event_id != _text_cell(row, 0)
                or event.target_revision_id != _text_cell(row, 2)
                or event.source_revision_id != _text_cell(row, 3)
                or event.source_run_id != source_run_id
            ):
                raise StudyRepositoryError("restore event differs from its index")
            events.append(event)
        return tuple(events)

    def get_model_draft(self, model_id: str) -> ModelDraft | None:
        if self.get_model_identity(model_id) is None:
            raise StudyRepositoryError(f"unknown model {model_id}")
        payload = self._payload("model_drafts", "model_id", model_id)
        return None if payload is None else ModelDraft.from_json(payload)

    def save_model_draft(
        self,
        model_id: str,
        base_revision_id: str,
        text: str | None,
        *,
        expected_generation: int,
    ) -> ModelDraft:
        """Atomically autosave text, or discard it, without creating a version."""
        if isinstance(expected_generation, bool) or expected_generation < 0:
            raise StudyRepositoryError("expected draft generation must be non-negative")
        if not self._transaction_active:
            with self.transaction():
                return self.save_model_draft(
                    model_id,
                    base_revision_id,
                    text,
                    expected_generation=expected_generation,
                )
        if self.model_identity_for_revision(base_revision_id).model_id != model_id:
            raise StudyRepositoryError("draft base revision belongs to another model")
        saved = self.get_model_draft(model_id)
        generation = 0 if saved is None else saved.generation
        if generation != expected_generation:
            raise DraftConflictError(
                f"model draft changed: expected generation {expected_generation}, "
                f"found {generation}; reload before replacing the draft"
            )
        draft = ModelDraft(
            model_id,
            base_revision_id,
            text,
            generation + 1,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        self._connection.execute(
            "INSERT INTO model_drafts "
            "(model_id, base_revision_id, generation, payload) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(model_id) DO UPDATE SET "
            "base_revision_id = excluded.base_revision_id, "
            "generation = excluded.generation, payload = excluded.payload",
            (model_id, base_revision_id, draft.generation, _encode(draft.to_json())),
        )
        return draft

    def model_run_snapshot_base(self, revision_id: str) -> str | None:
        row = self._connection.execute(
            "SELECT base_revision_id FROM model_run_snapshots WHERE revision_id = ?",
            (revision_id,),
        ).fetchone()
        return None if row is None else _text_cell(row, 0)

    def get_model_revision(self, revision_id: str) -> ModelRevision | None:
        payload = self._payload("model_revisions", "revision_id", revision_id)
        return None if payload is None else ModelRevision.from_json(payload)

    def list_model_revisions(
        self, *, include_run_snapshots: bool = True
    ) -> tuple[ModelRevision, ...]:
        condition = (
            ""
            if include_run_snapshots
            else (
                "WHERE NOT EXISTS (SELECT 1 FROM model_run_snapshots AS snapshots "
                "WHERE snapshots.revision_id = model_revisions.revision_id) "
            )
        )
        return tuple(
            ModelRevision.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM model_revisions "
                + condition
                + "ORDER BY revision_id",
                (),
            )
        )

    def model_revision_history(
        self,
        model_id: str,
        *,
        include_run_snapshots: bool = False,
        text: str = "",
        before: tuple[str, str] | None = None,
        limit: int = 50,
        order: HistoryOrder = HistoryOrder.NEWEST,
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> tuple[ModelRevision, ...]:
        """Read a bounded page for one stable model identity."""
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("model revision page size must be 1..200")
        if self.get_model_identity(model_id) is None:
            raise StudyRepositoryError(f"unknown model {model_id}")
        where, parameters = _model_history_filter(model_id, include_run_snapshots, text)
        where, parameters = _date_filter(
            where, parameters, "links.created_at", created_from, created_before
        )
        page, ordering, page_parameters = _keyset(
            _time_order(order), "links.created_at", "links.revision_id", before
        )
        where += page
        parameters += page_parameters
        rows = self._connection.execute(
            "SELECT v.revision_id, v.study_id, links.created_at, v.payload "
            "FROM model_revision_models AS links "
            "JOIN model_revisions AS v USING (revision_id) "
            "LEFT JOIN model_user_metadata AS m ON m.model_revision_id = v.revision_id "
            f"WHERE {where} ORDER BY {ordering} LIMIT ?",
            (*parameters, limit),
        )
        revisions: list[ModelRevision] = []
        for row in rows.fetchall():
            revision = ModelRevision.from_json(_decode(_text_cell(row, 3)))
            if (revision.revision_id, revision.study_id, revision.created_at) != tuple(
                row[:3]
            ) or revision.study_id != self.study.study_id:
                raise StudyRepositoryError("model history differs from its indexes")
            revisions.append(revision)
        return tuple(revisions)

    def count_model_revisions(
        self,
        model_id: str,
        *,
        include_run_snapshots: bool = False,
        text: str = "",
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> int:
        if self.get_model_identity(model_id) is None:
            raise StudyRepositoryError(f"unknown model {model_id}")
        where, parameters = _model_history_filter(model_id, include_run_snapshots, text)
        where, parameters = _date_filter(
            where, parameters, "links.created_at", created_from, created_before
        )
        return _count_cell(
            self._connection.execute(
                "SELECT COUNT(*) FROM model_revision_models AS links "
                "JOIN model_revisions AS v USING (revision_id) "
                "LEFT JOIN model_user_metadata AS m "
                "ON m.model_revision_id = v.revision_id "
                f"WHERE {where}",
                parameters,
            ).fetchone()
        )

    def all_model_revisions(
        self,
        *,
        include_run_snapshots: bool = True,
        text: str = "",
        before: tuple[str, str] | None = None,
        limit: int = 50,
        order: HistoryOrder = HistoryOrder.NEWEST,
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> tuple[ModelRevision, ...]:
        """Read a bounded page of model revisions across all model identities."""
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("model revision page size must be 1..200")
        where, parameters = _unified_model_history_filter(include_run_snapshots, text)
        where, parameters = _date_filter(
            where, parameters, "links.created_at", created_from, created_before
        )
        page, ordering, page_parameters = _keyset(
            _time_order(order), "links.created_at", "links.revision_id", before
        )
        where += page
        parameters += page_parameters
        rows = self._connection.execute(
            "SELECT v.revision_id, v.study_id, links.created_at, v.payload "
            "FROM model_revision_models AS links "
            "JOIN model_revisions AS v USING (revision_id) "
            "LEFT JOIN model_user_metadata AS m ON m.model_revision_id = v.revision_id "
            f"WHERE {where} ORDER BY {ordering} LIMIT ?",
            (*parameters, limit),
        )
        revisions: list[ModelRevision] = []
        for row in rows.fetchall():
            revision = ModelRevision.from_json(_decode(_text_cell(row, 3)))
            if (revision.revision_id, revision.study_id, revision.created_at) != tuple(
                row[:3]
            ) or revision.study_id != self.study.study_id:
                raise StudyRepositoryError("model history differs from its indexes")
            revisions.append(revision)
        return tuple(revisions)

    def count_all_model_revisions(
        self,
        *,
        include_run_snapshots: bool = True,
        text: str = "",
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> int:
        where, parameters = _unified_model_history_filter(include_run_snapshots, text)
        where, parameters = _date_filter(
            where, parameters, "links.created_at", created_from, created_before
        )
        return _count_cell(
            self._connection.execute(
                "SELECT COUNT(*) FROM model_revision_models AS links "
                "JOIN model_revisions AS v USING (revision_id) "
                "LEFT JOIN model_user_metadata AS m "
                "ON m.model_revision_id = v.revision_id "
                f"WHERE {where}",
                parameters,
            ).fetchone()
        )

    def find_model_run_snapshot(
        self, base_revision_id: str, digest: str
    ) -> ModelRevision | None:
        row = self._connection.execute(
            "SELECT revision_id FROM model_run_snapshots "
            "WHERE base_revision_id = ? AND source_sha256 = ?",
            (base_revision_id, digest),
        ).fetchone()
        return None if row is None else self.get_model_revision(_text_cell(row, 0))

    def add_model_run_snapshot(
        self, revision: ModelRevision, base_revision_id: str
    ) -> None:
        if not self._transaction_active:
            raise StudyRepositoryError(
                "run source registration requires a submission transaction"
            )
        identity = self.model_identity_for_revision(base_revision_id)
        metadata = self.get_model_user_metadata(base_revision_id)
        if metadata is None:
            raise StudyRepositoryError("base revision has no model metadata")
        self.add_model(
            revision,
            ModelUserMetadata(revision.revision_id, metadata.name, metadata.notes),
            model_id=identity.model_id,
        )
        self._insert(
            "model_run_snapshots",
            ("revision_id", "base_revision_id", "source_sha256"),
            (revision.revision_id, base_revision_id, revision.sha256),
        )

    def set_model_user_metadata(self, metadata: ModelUserMetadata) -> None:
        """Create or replace the human-authored model name and notes."""
        if self.get_model_revision(metadata.model_revision_id) is None:
            raise StudyRepositoryError(
                f"unknown model revision {metadata.model_revision_id}"
            )
        self._connection.execute(
            "INSERT INTO model_user_metadata (model_revision_id, payload) "
            "VALUES (?, ?) ON CONFLICT(model_revision_id) DO UPDATE SET "
            "payload = excluded.payload",
            (metadata.model_revision_id, _encode(metadata.to_json())),
        )
        self._commit_if_needed()

    def get_model_user_metadata(
        self, model_revision_id: str
    ) -> ModelUserMetadata | None:
        payload = self._payload(
            "model_user_metadata", "model_revision_id", model_revision_id
        )
        return None if payload is None else ModelUserMetadata.from_json(payload)

    def add_library_model(self, model: LibraryModel) -> None:
        """Create a new library model entry."""
        self._require_study(model.study_id)
        self._insert(
            "library_models",
            ("model_id", "study_id", "draft_revision_id", "name", "payload"),
            (
                model.model_id,
                model.study_id,
                model.draft_revision_id,
                model.name,
                _encode(model.to_json()),
            ),
        )

    def get_library_model(self, model_id: str) -> LibraryModel | None:
        payload = self._payload("library_models", "model_id", model_id)
        return None if payload is None else LibraryModel.from_json(payload)

    def update_library_model(self, model: LibraryModel) -> None:
        """Update mutable library model metadata and draft pointer."""
        if self.get_library_model(model.model_id) is None:
            raise StudyRepositoryError(f"unknown library model {model.model_id}")
        self._require_study(model.study_id)
        cursor = self._connection.execute(
            "UPDATE library_models SET draft_revision_id = ?, name = ?, payload = ? "
            "WHERE model_id = ?",
            (
                model.draft_revision_id,
                model.name,
                _encode(model.to_json()),
                model.model_id,
            ),
        )
        self._require_updated(cursor, "library model", model.model_id)
        self._commit_if_needed()

    def list_library_models(
        self, *, text: str = "", limit: int = 200
    ) -> tuple[LibraryModel, ...]:
        if isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise StudyRepositoryError("library model page size must be 1..1000")
        where = "study_id = ?"
        parameters: tuple[str, ...] = (self.study.study_id,)
        for term in text.split():
            where += (
                " AND instr(kinedym_casefold(model_id || ' ' || name || ' ' || "
                "coalesce(json_extract(payload, '$.notes'), '')), "
                "kinedym_casefold(?)) > 0"
            )
            parameters += (term,)
        return tuple(
            LibraryModel.from_json(payload)
            for payload in self._payloads(
                f"SELECT payload FROM library_models WHERE {where} "
                "ORDER BY name, model_id LIMIT ?",
                (*parameters, limit),
            )
        )

    def add_library_version(self, version: LibraryVersion) -> None:
        """Publish an immutable library version tied to an existing revision."""
        if self.get_library_model(version.model_id) is None:
            raise StudyRepositoryError(
                f"library version belongs to unknown model {version.model_id}"
            )
        if self.get_model_revision(version.revision_id) is None:
            raise StudyRepositoryError(
                f"library version references unknown revision {version.revision_id}"
            )
        columns = (
            "version_id",
            "model_id",
            "revision_id",
            "name",
            "published_at",
            "payload",
        )
        self._insert(
            "library_versions",
            columns,
            (
                version.version_id,
                version.model_id,
                version.revision_id,
                version.name,
                version.published_at,
                _encode(version.to_json()),
            ),
        )

    def get_library_version(self, version_id: str) -> LibraryVersion | None:
        payload = self._payload("library_versions", "version_id", version_id)
        return None if payload is None else LibraryVersion.from_json(payload)

    def list_library_versions(
        self, model_id: str, *, text: str = "", limit: int = 200
    ) -> tuple[LibraryVersion, ...]:
        if self.get_library_model(model_id) is None:
            raise StudyRepositoryError(f"unknown library model {model_id}")
        if isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise StudyRepositoryError("library version page size must be 1..1000")
        where = "model_id = ?"
        parameters: tuple[str, ...] = (model_id,)
        for term in text.split():
            where += (
                " AND instr(kinedym_casefold(version_id || ' ' || revision_id || "
                "' ' || coalesce(name, '') || ' ' || "
                "coalesce(json_extract(payload, '$.notes'), '')), "
                "kinedym_casefold(?)) > 0"
            )
            parameters += (term,)
        return tuple(
            LibraryVersion.from_json(payload)
            for payload in self._payloads(
                f"SELECT payload FROM library_versions WHERE {where} "
                "ORDER BY published_at DESC, version_id LIMIT ?",
                (*parameters, limit),
            )
        )

    def add_dataset_revision(self, revision: DatasetRevision) -> None:
        self._require_study(revision.study_id)
        self._insert(
            "dataset_revisions",
            ("revision_id", "study_id", "name", "payload"),
            (
                revision.revision_id,
                revision.study_id,
                revision.name,
                _encode(revision.to_json()),
            ),
        )

    def get_dataset_revision(self, revision_id: str) -> DatasetRevision | None:
        payload = self._payload("dataset_revisions", "revision_id", revision_id)
        return None if payload is None else DatasetRevision.from_json(payload)

    def find_dataset_revisions(self, name: str) -> tuple[DatasetRevision, ...]:
        return tuple(
            DatasetRevision.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM dataset_revisions "
                "WHERE name = ? ORDER BY revision_id",
                (name,),
            )
        )

    def list_dataset_revisions(self) -> tuple[DatasetRevision, ...]:
        return tuple(
            DatasetRevision.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM dataset_revisions ORDER BY revision_id", ()
            )
        )

    def add_configuration(self, configuration: AnalysisConfiguration) -> None:
        self._require_study(configuration.study_id)
        self._insert(
            "analysis_configurations",
            (
                "configuration_id",
                "study_id",
                "model_revision_id",
                "name",
                "kind",
                "payload",
            ),
            (
                configuration.configuration_id,
                configuration.study_id,
                configuration.model_revision_id,
                configuration.name,
                configuration.kind.value,
                _encode(configuration.to_json()),
            ),
        )

    def update_configuration(
        self,
        configuration: AnalysisConfiguration,
        *,
        expected_generation: int | None = None,
    ) -> None:
        if not self._transaction_active:
            with self.transaction():
                self.update_configuration(
                    configuration, expected_generation=expected_generation
                )
            return
        if expected_generation is not None:
            self.require_configuration_generation(
                configuration.configuration_id, expected_generation
            )
        self._require_study(configuration.study_id)
        current = self.get_configuration(configuration.configuration_id)
        if current is not None and configuration.kind is not current.kind:
            raise StudyRepositoryError(
                "analysis kind cannot change; create a new Analysis of that kind"
            )
        cursor = self._connection.execute(
            "UPDATE analysis_configurations SET model_revision_id = ?, name = ?, "
            "payload = ? WHERE configuration_id = ?",
            (
                configuration.model_revision_id,
                configuration.name,
                _encode(configuration.to_json()),
                configuration.configuration_id,
            ),
        )
        self._require_updated(
            cursor, "analysis configuration", configuration.configuration_id
        )
        self._commit_if_needed()

    def get_analysis_draft(
        self, configuration_id: str, *, expected_generation: int | None = None
    ) -> AnalysisDraft:
        """Read configuration and generation in one consistent database row."""
        row = self._connection.execute(
            "SELECT payload, generation FROM analysis_configurations "
            "WHERE configuration_id = ?",
            (configuration_id,),
        ).fetchone()
        if row is None:
            raise StudyRepositoryError(
                f"unknown analysis configuration {configuration_id}"
            )
        generation = row[1]
        if isinstance(generation, bool) or not isinstance(generation, int):
            raise StudyRepositoryError("analysis draft generation must be an integer")
        if expected_generation is not None:
            if isinstance(expected_generation, bool) or expected_generation < 1:
                raise StudyRepositoryError(
                    "expected analysis generation must be positive"
                )
            if generation != expected_generation:
                raise DraftConflictError(
                    "analysis settings changed: "
                    f"expected generation {expected_generation}, found {generation}; "
                    "reload saved settings before saving or running"
                )
        return AnalysisDraft(
            AnalysisConfiguration.from_json(_decode(_text_cell(row, 0))), generation
        )

    def require_configuration_generation(
        self, configuration_id: str, expected: int
    ) -> None:
        self.get_analysis_draft(configuration_id, expected_generation=expected)

    def get_analysis_recovery(self, configuration_id: str) -> AnalysisRecovery | None:
        if self.get_configuration(configuration_id) is None:
            raise StudyRepositoryError(f"unknown analysis {configuration_id}")
        row = self._connection.execute(
            "SELECT payload, base_generation, generation, model_revision_id "
            "FROM analysis_recoveries WHERE configuration_id = ?",
            (configuration_id,),
        ).fetchone()
        if row is None:
            return None
        recovery = AnalysisRecovery.from_json(_decode(_text_cell(row, 0)))
        model_id = (
            None
            if recovery.configuration is None
            else recovery.configuration.model_revision_id
        )
        if (
            recovery.configuration_id,
            recovery.base_generation,
            recovery.generation,
            model_id,
        ) != (configuration_id, row[1], row[2], row[3]):
            raise StudyRepositoryError("analysis recovery differs from its indexes")
        if (
            recovery.configuration is not None
            and recovery.configuration.study_id != self.study.study_id
        ):
            raise StudyRepositoryError("analysis recovery belongs to another project")
        return recovery

    def save_analysis_recovery(
        self,
        configuration_id: str,
        configuration: AnalysisConfiguration | None,
        *,
        expected_generation: int,
        expected_configuration_generation: int,
    ) -> AnalysisRecovery:
        if isinstance(expected_generation, bool) or expected_generation < 0:
            raise StudyRepositoryError(
                "expected recovery generation must be non-negative"
            )
        if not self._transaction_active:
            with self.transaction():
                return self.save_analysis_recovery(
                    configuration_id,
                    configuration,
                    expected_generation=expected_generation,
                    expected_configuration_generation=expected_configuration_generation,
                )
        saved = self.get_analysis_draft(
            configuration_id, expected_generation=expected_configuration_generation
        ).configuration
        if configuration is not None and (
            configuration.configuration_id != configuration_id
            or configuration.study_id != self.study.study_id
            or configuration.kind is not saved.kind
        ):
            raise StudyRepositoryError(
                "recovery configuration belongs to another analysis or kind"
            )
        current = self.get_analysis_recovery(configuration_id)
        generation = 0 if current is None else current.generation
        if generation != expected_generation:
            raise DraftConflictError(
                f"analysis recovery changed: expected {expected_generation}, "
                f"found {generation}"
            )
        recovery = AnalysisRecovery(
            configuration_id,
            expected_configuration_generation,
            generation + 1,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            configuration,
        )
        self._connection.execute(
            "INSERT INTO analysis_recoveries (configuration_id, base_generation, "
            "generation, model_revision_id, payload) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(configuration_id) DO UPDATE SET "
            "base_generation = excluded.base_generation, "
            "generation = excluded.generation, "
            "model_revision_id = excluded.model_revision_id, "
            "payload = excluded.payload",
            (
                configuration_id,
                recovery.base_generation,
                recovery.generation,
                None if configuration is None else configuration.model_revision_id,
                _encode(recovery.to_json()),
            ),
        )
        return recovery

    def add_analysis_restore_event(self, event: AnalysisRestoreEvent) -> None:
        if not self._transaction_active:
            raise StudyRepositoryError("restore events require a draft transaction")
        recovery = self.get_analysis_recovery(event.configuration.configuration_id)
        if (
            recovery is None
            or recovery.configuration != event.configuration
            or recovery.base_generation != event.base_generation
            or recovery.generation != event.generation
        ):
            raise StudyRepositoryError("restore event does not match its recovery")
        self._insert(
            "analysis_restore_events",
            (
                "event_id",
                "configuration_id",
                "generation",
                "model_revision_id",
                "source_version_id",
                "source_run_id",
                "payload",
            ),
            (
                event.event_id,
                event.configuration.configuration_id,
                event.generation,
                event.configuration.model_revision_id,
                event.source_version_id,
                event.source_run_id,
                _encode(event.to_json()),
            ),
        )

    def get_analysis_restore_event(self, event_id: str) -> AnalysisRestoreEvent:
        payload = self._payload("analysis_restore_events", "event_id", event_id)
        if payload is None:
            raise StudyRepositoryError("unknown analysis restore event")
        event = AnalysisRestoreEvent.from_json(payload)
        events = self.analysis_restore_events(
            event.configuration.configuration_id,
            after_generation=event.generation - 1,
            limit=1,
        )
        if events != (event,) or event.event_id != event_id:
            raise StudyRepositoryError("analysis restore differs from its indexes")
        return event

    def analysis_restore_events(
        self, configuration_id: str, *, after_generation: int = 0, limit: int = 50
    ) -> tuple[AnalysisRestoreEvent, ...]:
        if isinstance(after_generation, bool) or after_generation < 0:
            raise StudyRepositoryError("restore cursor must be non-negative")
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("restore page size must be between 1 and 200")
        self.get_analysis_draft(configuration_id)
        rows = self._connection.execute(
            "SELECT event_id, generation, model_revision_id, source_version_id, "
            "source_run_id, payload FROM analysis_restore_events "
            "WHERE configuration_id = ? AND generation > ? ORDER BY generation LIMIT ?",
            (configuration_id, after_generation, limit),
        ).fetchall()
        events: list[AnalysisRestoreEvent] = []
        for row in rows:
            event = AnalysisRestoreEvent.from_json(_decode(_text_cell(row, 5)))
            if (
                event.event_id,
                event.generation,
                event.configuration.model_revision_id,
                event.source_version_id,
                event.source_run_id,
            ) != tuple(row[:5]) or (
                event.configuration.configuration_id != configuration_id
                or event.configuration.study_id != self.study.study_id
            ):
                raise StudyRepositoryError("analysis restore differs from its indexes")
            events.append(event)
        return tuple(events)

    def add_scenario_restore_event(self, event: ScenarioRestoreEvent) -> None:
        self.require_transaction()
        self.verify_scenario_restore_event(event)
        self._insert(
            "scenario_restore_events",
            (
                "event_id",
                "configuration_id",
                "generation",
                "model_event_id",
                "analysis_event_id",
                "payload",
            ),
            (
                event.event_id,
                event.configuration_id,
                event.generation,
                event.model_event_id,
                event.analysis_event_id,
                _encode(event.to_json()),
            ),
        )

    def verify_scenario_restore_event(self, event: ScenarioRestoreEvent) -> None:
        model = self.get_model_restore_event(event.model_event_id)
        analysis = self.get_analysis_restore_event(event.analysis_event_id)
        if (
            analysis.configuration.configuration_id != event.configuration_id
            or analysis.generation != event.generation
            or model.target_revision_id != analysis.configuration.model_revision_id
            or model.source_run_id != analysis.source_run_id
        ):
            raise StudyRepositoryError("combined restore component origins disagree")
        if analysis.source_version_id is not None:
            version = self.get_analysis_version(analysis.source_version_id)
            if version is None or version.model_revision_id != model.source_revision_id:
                raise StudyRepositoryError("combined restore source version disagrees")

    def scenario_restore_events(
        self, configuration_id: str, *, after_generation: int = 0, limit: int = 50
    ) -> tuple[ScenarioRestoreEvent, ...]:
        if isinstance(after_generation, bool) or after_generation < 0:
            raise StudyRepositoryError("restore cursor must be non-negative")
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("restore page size must be between 1 and 200")
        self.get_analysis_draft(configuration_id)
        rows = self._connection.execute(
            "SELECT event_id, generation, model_event_id, analysis_event_id, payload "
            "FROM scenario_restore_events WHERE configuration_id = ? "
            "AND generation > ? ORDER BY generation LIMIT ?",
            (configuration_id, after_generation, limit),
        ).fetchall()
        events: list[ScenarioRestoreEvent] = []
        for row in rows:
            event = ScenarioRestoreEvent.from_json(_decode(_text_cell(row, 4)))
            if (
                event.event_id,
                event.generation,
                event.model_event_id,
                event.analysis_event_id,
            ) != tuple(row[:4]) or event.configuration_id != configuration_id:
                raise StudyRepositoryError("combined restore differs from its indexes")
            self.verify_scenario_restore_event(event)
            events.append(event)
        return tuple(events)

    def add_analysis_version(
        self, version: AnalysisVersion, metadata: AnalysisVersionMetadata
    ) -> None:
        if not self._transaction_active:
            with self.transaction():
                self.add_analysis_version(version, metadata)
            return
        if metadata.version_id != version.version_id:
            raise StudyRepositoryError("version metadata identifies another version")
        self._insert(
            "analysis_versions",
            (
                "version_id",
                "configuration_id",
                "model_revision_id",
                "created_at",
                "payload",
            ),
            (
                version.version_id,
                version.configuration_id,
                version.model_revision_id,
                version.created_at,
                _encode(version.to_json()),
            ),
        )
        self.set_analysis_version_metadata(metadata)

    def get_analysis_version(self, version_id: str) -> AnalysisVersion | None:
        row = self._connection.execute(
            "SELECT payload, configuration_id, model_revision_id, created_at "
            "FROM analysis_versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if row is None:
            return None
        version = AnalysisVersion.from_json(_decode(_text_cell(row, 0)))
        if (
            version.version_id,
            version.configuration_id,
            version.model_revision_id,
            version.created_at,
        ) != (version_id, row[1], row[2], row[3]):
            raise StudyRepositoryError("analysis version differs from its indexes")
        return version

    def analysis_versions(
        self,
        configuration_id: str,
        *,
        before: tuple[str, str] | None = None,
        limit: int = 50,
        text: str = "",
        order: HistoryOrder = HistoryOrder.NEWEST,
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> tuple[AnalysisVersion, ...]:
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("analysis version page size must be 1..200")
        if self.get_configuration(configuration_id) is None:
            raise StudyRepositoryError(f"unknown analysis {configuration_id}")
        where, parameters = _version_history_filter(configuration_id, text)
        where, parameters = _date_filter(
            where, parameters, "v.created_at", created_from, created_before
        )
        page, ordering, page_parameters = _keyset(
            _time_order(order), "v.created_at", "v.version_id", before
        )
        rows = self._connection.execute(
            "SELECT v.version_id FROM analysis_versions AS v "
            "LEFT JOIN analysis_version_metadata AS m USING (version_id) "
            f"WHERE {where}{page} ORDER BY {ordering} LIMIT ?",
            (*parameters, *page_parameters, limit),
        )
        versions: list[AnalysisVersion] = []
        for row in rows.fetchall():
            version = self.get_analysis_version(_text_cell(row, 0))
            if version is None:
                raise StudyRepositoryError(
                    "analysis version disappeared while reading history"
                )
            versions.append(version)
        return tuple(versions)

    def count_analysis_versions(
        self,
        configuration_id: str,
        *,
        text: str = "",
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> int:
        if self.get_configuration(configuration_id) is None:
            raise StudyRepositoryError(f"unknown analysis {configuration_id}")
        where, parameters = _version_history_filter(configuration_id, text)
        where, parameters = _date_filter(
            where, parameters, "v.created_at", created_from, created_before
        )
        row = self._connection.execute(
            "SELECT COUNT(*) FROM analysis_versions AS v "
            "LEFT JOIN analysis_version_metadata AS m USING (version_id) "
            f"WHERE {where}",
            parameters,
        ).fetchone()
        return _count_cell(row)

    def all_analysis_versions(
        self,
        *,
        before: tuple[str, str] | None = None,
        limit: int = 50,
        text: str = "",
        order: HistoryOrder = HistoryOrder.NEWEST,
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> tuple[AnalysisVersion, ...]:
        """Read a bounded page of analysis versions across all configurations."""
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("analysis version page size must be 1..200")
        where, parameters = _unified_version_history_filter(text)
        where, parameters = _date_filter(
            where, parameters, "v.created_at", created_from, created_before
        )
        page, ordering, page_parameters = _keyset(
            _time_order(order), "v.created_at", "v.version_id", before
        )
        rows = self._connection.execute(
            "SELECT v.version_id FROM analysis_versions AS v "
            "LEFT JOIN analysis_version_metadata AS m USING (version_id) "
            f"WHERE {where}{page} ORDER BY {ordering} LIMIT ?",
            (*parameters, *page_parameters, limit),
        )
        versions: list[AnalysisVersion] = []
        for row in rows.fetchall():
            version = self.get_analysis_version(_text_cell(row, 0))
            if version is None:
                raise StudyRepositoryError(
                    "analysis version disappeared while reading history"
                )
            versions.append(version)
        return tuple(versions)

    def count_all_analysis_versions(
        self,
        *,
        text: str = "",
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> int:
        where, parameters = _unified_version_history_filter(text)
        where, parameters = _date_filter(
            where, parameters, "v.created_at", created_from, created_before
        )
        row = self._connection.execute(
            "SELECT COUNT(*) FROM analysis_versions AS v "
            "LEFT JOIN analysis_version_metadata AS m USING (version_id) "
            f"WHERE {where}",
            parameters,
        ).fetchone()
        return _count_cell(row)

    def get_analysis_version_metadata(
        self, version_id: str
    ) -> AnalysisVersionMetadata | None:
        payload = self._payload("analysis_version_metadata", "version_id", version_id)
        if payload is None:
            return None
        metadata = AnalysisVersionMetadata.from_json(payload)
        if metadata.version_id != version_id:
            raise StudyRepositoryError(
                "analysis version metadata identifies another version"
            )
        return metadata

    def set_analysis_version_metadata(self, metadata: AnalysisVersionMetadata) -> None:
        if self.get_analysis_version(metadata.version_id) is None:
            raise StudyRepositoryError("unknown analysis version")
        self._connection.execute(
            "INSERT INTO analysis_version_metadata (version_id, payload) VALUES (?, ?) "
            "ON CONFLICT(version_id) DO UPDATE SET payload = excluded.payload",
            (metadata.version_id, _encode(metadata.to_json())),
        )
        self._commit_if_needed()

    def active_scenario_run(self, configuration_id: str) -> str | None:
        row = self._connection.execute(
            "SELECT run_id FROM active_scenario_runs WHERE configuration_id = ?",
            (configuration_id,),
        ).fetchone()
        return None if row is None else _text_cell(row, 0)

    def active_configuration_id(self) -> str | None:
        row = self._connection.execute(
            "SELECT configuration_id FROM active_configurations WHERE study_id = ?",
            (self.study.study_id,),
        ).fetchone()
        return None if row is None else _text_cell(row, 0)

    def set_active_configuration(self, configuration_id: str) -> None:
        configuration = self.get_configuration(configuration_id)
        if configuration is None or configuration.study_id != self.study.study_id:
            raise StudyRepositoryError(f"unknown analysis {configuration_id}")
        self._connection.execute(
            "INSERT INTO active_configurations (study_id, configuration_id) "
            "VALUES (?, ?) ON CONFLICT(study_id) "
            "DO UPDATE SET configuration_id = excluded.configuration_id",
            (self.study.study_id, configuration_id),
        )
        self._commit_if_needed()

    def set_active_scenario_run(
        self, configuration_id: str, run_id: str | None
    ) -> None:
        configuration = self.get_configuration(configuration_id)
        if configuration is None:
            raise StudyRepositoryError(f"unknown analysis {configuration_id}")
        if run_id is None:
            self._connection.execute(
                "DELETE FROM active_scenario_runs WHERE configuration_id = ?",
                (configuration_id,),
            )
        else:
            run = self.get_run(run_id)
            if run is None or run.study_id != configuration.study_id:
                raise StudyRepositoryError("Run does not belong to this Study")
            if run.state is not RunState.COMPLETED:
                raise StudyRepositoryError("only a completed Run can be active")
            self._connection.execute(
                "INSERT INTO active_scenario_runs (configuration_id, run_id) "
                "VALUES (?, ?) ON CONFLICT(configuration_id) "
                "DO UPDATE SET run_id = excluded.run_id",
                (configuration_id, run_id),
            )
        self._commit_if_needed()

    def rename_analysis(
        self, configuration_id: str, name: str
    ) -> AnalysisConfiguration:
        """Change only the human-readable identity of a saved analysis."""
        if not self._transaction_active:
            with self.transaction():
                return self.rename_analysis(configuration_id, name)
        configuration = self.get_configuration(configuration_id)
        if configuration is None:
            raise StudyRepositoryError(f"unknown analysis {configuration_id}")
        renamed = replace(configuration, name=name.strip())
        self.update_configuration(renamed)
        return renamed

    def get_configuration(self, configuration_id: str) -> AnalysisConfiguration | None:
        payload = self._payload(
            "analysis_configurations", "configuration_id", configuration_id
        )
        return None if payload is None else AnalysisConfiguration.from_json(payload)

    def find_configurations(self, name: str) -> tuple[AnalysisConfiguration, ...]:
        return tuple(
            AnalysisConfiguration.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM analysis_configurations "
                "WHERE name = ? ORDER BY configuration_id",
                (name,),
            )
        )

    def list_configurations(self) -> tuple[AnalysisConfiguration, ...]:
        return tuple(
            AnalysisConfiguration.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM analysis_configurations ORDER BY configuration_id",
                (),
            )
        )

    def add_variant(self, variant: Variant) -> None:
        self._insert(
            "variants",
            (
                "variant_id",
                "configuration_id",
                "parent_variant_id",
                "name",
                "payload",
            ),
            (
                variant.variant_id,
                variant.configuration_id,
                variant.parent_variant_id,
                variant.name,
                _encode(variant.to_json()),
            ),
        )

    def update_variant(self, variant: Variant) -> None:
        cursor = self._connection.execute(
            "UPDATE variants SET parent_variant_id = ?, name = ?, payload = ? "
            "WHERE variant_id = ? AND configuration_id = ?",
            (
                variant.parent_variant_id,
                variant.name,
                _encode(variant.to_json()),
                variant.variant_id,
                variant.configuration_id,
            ),
        )
        self._require_updated(cursor, "variant", variant.variant_id)
        self._commit_if_needed()

    def get_variant(self, variant_id: str) -> Variant | None:
        payload = self._payload("variants", "variant_id", variant_id)
        return None if payload is None else Variant.from_json(payload)

    def find_variants(self, name: str) -> tuple[Variant, ...]:
        return tuple(
            Variant.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM variants WHERE name = ? ORDER BY variant_id",
                (name,),
            )
        )

    def list_variants(self) -> tuple[Variant, ...]:
        return tuple(
            Variant.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM variants ORDER BY variant_id", ()
            )
        )

    def add_run(self, run: RunRecord, metadata: RunUserMetadata) -> None:
        """Atomically add one Run record and its required human identity."""
        if metadata.run_id != run.run_id:
            raise StudyRepositoryError(
                "Run metadata must identify the Run record being added"
            )
        if not self._transaction_active:
            with self.transaction():
                self.add_run(run, metadata)
            return
        self._require_study(run.study_id)
        self._insert(
            "runs",
            ("run_id", "study_id", "configuration_id", "state", "payload"),
            (
                run.run_id,
                run.study_id,
                run.configuration_id,
                run.state.value,
                _encode(run.to_json()),
            ),
        )
        self.set_run_user_metadata(metadata)

    def update_run(self, run: RunRecord) -> None:
        """Update lifecycle fields while preserving frozen submission identity."""
        if not self._transaction_active:
            with self.transaction():
                self.update_run(run)
            return
        self._require_study(run.study_id)
        saved = self.get_run(run.run_id)
        if saved is None:
            raise StudyRepositoryError(f"unknown Run {run.run_id}")
        if replace(saved, state=run.state, finished_at=run.finished_at) != run:
            raise StudyRepositoryError("Run submission fields are immutable")
        if saved == run:
            return
        cursor = self._connection.execute(
            "UPDATE runs SET state = ?, payload = ? "
            "WHERE run_id = ? AND study_id = ? AND configuration_id = ?",
            (
                run.state.value,
                _encode(run.to_json()),
                run.run_id,
                run.study_id,
                run.configuration_id,
            ),
        )
        self._require_updated(cursor, "Run", run.run_id)
        self._commit_if_needed()

    def run_events(
        self, run_id: str, *, after: int = 0, limit: int = 50
    ) -> tuple[RunEvent, ...]:
        """Read committed events in order using a bounded event-ID cursor."""
        if after < 0 or not 1 <= limit <= 1000:
            raise StudyRepositoryError(
                "event cursor must be non-negative and limit 1..1000"
            )
        if self.get_run(run_id) is None:
            raise StudyRepositoryError(f"unknown Run {run_id}")
        rows = self._connection.execute(
            "SELECT event_id, recorded_at, kind, payload FROM run_events "
            "WHERE run_id = ? AND event_id > ? ORDER BY event_id LIMIT ?",
            (run_id, after, limit),
        ).fetchall()
        events: list[RunEvent] = []
        for row in rows:
            event_id = row[0]
            if isinstance(event_id, bool) or not isinstance(event_id, int):
                raise StudyRepositoryError("stored event ID must be an integer")
            events.append(
                RunEvent(
                    event_id,
                    _text_cell(row, 1),
                    RunEventKind(_text_cell(row, 2)),
                    RunRecord.from_json(_decode(_text_cell(row, 3))),
                )
            )
        return tuple(events)

    def get_run(self, run_id: str) -> RunRecord | None:
        payload = self._payload("runs", "run_id", run_id)
        return None if payload is None else RunRecord.from_json(payload)

    def find_runs(self, state: RunState) -> tuple[RunRecord, ...]:
        runs = tuple(
            RunRecord.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM runs WHERE state = ?",
                (state.value,),
            )
        )
        return _newest_runs_first(runs)

    def list_runs(self) -> tuple[RunRecord, ...]:
        runs = tuple(
            RunRecord.from_json(payload)
            for payload in self._payloads("SELECT payload FROM runs", ())
        )
        return _newest_runs_first(runs)

    def run_history(
        self,
        *,
        configuration_id: str | None = None,
        state: RunState | None = None,
        text: str = "",
        before: tuple[str, str] | None = None,
        limit: int = 50,
        order: HistoryOrder = HistoryOrder.NEWEST,
        created_from: str | None = None,
        created_before: str | None = None,
        tag: str | None = None,
        facts: RunFactFilter | None = None,
    ) -> tuple[RunRecord, ...]:
        """Read a bounded indexed page without opening any Run files.

        ``before`` is the previous page's last ``(key, run_id)``, where the key
        is the creation time, or ``history_sort_key`` of the name for
        ``HistoryOrder.NAME``.
        """
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("Run history page size must be 1..200")
        where, parameters = _run_history_filter(
            configuration_id, state, text, created_from, created_before, tag, facts
        )
        key = (
            "m.sort_name"
            if order is HistoryOrder.NAME
            else "json_extract(r.payload, '$.created_at')"
        )
        # Name order reads the metadata index, whose tie-breaker is its own run_id.
        identifier = "m.run_id" if order is HistoryOrder.NAME else "r.run_id"
        page, ordering, page_parameters = _keyset(order, key, identifier, before)
        joins = _run_history_joins(text, order)
        rows = self._connection.execute(
            "SELECT r.run_id, r.configuration_id, r.state, r.payload"
            + (", m.sort_name, m.payload" if order is HistoryOrder.NAME else "")
            + f" FROM runs AS r {joins}WHERE {where}{page} "
            f"ORDER BY {ordering} LIMIT ?",
            (*parameters, *page_parameters, limit),
        ).fetchall()
        runs: list[RunRecord] = []
        for row in rows:
            run = RunRecord.from_json(_decode(_text_cell(row, 3)))
            if (run.run_id, run.configuration_id, run.state.value) != tuple(row[:3]):
                raise StudyRepositoryError("Run history differs from its indexes")
            if order is HistoryOrder.NAME:
                metadata = RunUserMetadata.from_json(_decode(_text_cell(row, 5)))
                if history_sort_key(metadata.simulation_name) != row[4]:
                    raise StudyRepositoryError("Run name differs from its index")
            runs.append(run)
        return tuple(runs)

    def count_runs(
        self,
        *,
        configuration_id: str | None = None,
        state: RunState | None = None,
        text: str = "",
        created_from: str | None = None,
        created_before: str | None = None,
        tag: str | None = None,
        facts: RunFactFilter | None = None,
    ) -> int:
        where, parameters = _run_history_filter(
            configuration_id, state, text, created_from, created_before, tag, facts
        )
        joins = _run_history_joins(text, HistoryOrder.NEWEST)
        row = self._connection.execute(
            f"SELECT COUNT(*) FROM runs AS r {joins}WHERE {where}",
            parameters,
        ).fetchone()
        return _count_cell(row)

    def set_run_facts(self, facts: RunFacts) -> None:
        """Replace one Run's derived facts and quantity index atomically."""
        if self.get_run(facts.run_id) is None:
            raise StudyRepositoryError(f"unknown Run {facts.run_id}")
        identity = self.model_identity_for_revision(facts.model_revision_id)
        if identity.model_id != facts.model_id:
            raise StudyRepositoryError("Run facts name a different model identity")
        with self.transaction():
            self._connection.execute(
                "DELETE FROM run_facts WHERE run_id = ?", (facts.run_id,)
            )
            self._connection.execute(
                "INSERT INTO run_facts (run_id, model_id, seed, indexed_at, payload) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    facts.run_id,
                    facts.model_id,
                    facts.seed,
                    facts.indexed_at,
                    _encode(facts.to_json()),
                ),
            )
            self._connection.executemany(
                "INSERT INTO run_quantities (run_id, role, name) VALUES (?, ?, ?)",
                (
                    (facts.run_id, item.role.value, item.name)
                    for item in facts.quantities
                ),
            )

    def get_run_facts(self, run_id: str) -> RunFacts | None:
        row = self._connection.execute(
            "SELECT model_id, seed, indexed_at, payload FROM run_facts "
            "WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        facts = RunFacts.from_json(_decode(_text_cell(row, 3)))
        quantities = self._connection.execute(
            "SELECT role, name FROM run_quantities WHERE run_id = ? "
            "ORDER BY role, name",
            (run_id,),
        ).fetchall()
        if (
            facts.run_id != run_id
            or (facts.model_id, facts.seed, facts.indexed_at) != tuple(row[:3])
            or [(item.role.value, item.name) for item in facts.quantities]
            != [tuple(item) for item in quantities]
        ):
            raise StudyRepositoryError("Run facts differ from their indexes")
        return facts

    def runs_without_facts(
        self, *, after: tuple[str, str] | None = None, limit: int = 50
    ) -> tuple[tuple[str, str], ...]:
        """Return ``(created_at, run_id)`` of finished, unindexed Runs, oldest first.

        ``after`` continues past Runs a caller could not index, so unverifiable
        Runs stay unknown without being revisited in the same pass.
        """
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("Run facts page size must be 1..200")
        created = "json_extract(r.payload, '$.created_at')"
        page = "" if after is None else f" AND ({created}, r.run_id) > (?, ?)"
        rows = self._connection.execute(
            f"SELECT {created}, r.run_id FROM runs AS r WHERE r.state IN "
            "('completed', 'failed', 'cancelled', 'interrupted') AND NOT EXISTS "
            "(SELECT 1 FROM run_facts AS f WHERE f.run_id = r.run_id)"
            f"{page} ORDER BY {created}, r.run_id LIMIT ?",
            (*(() if after is None else after), limit),
        ).fetchall()
        return tuple((_text_cell(row, 0), _text_cell(row, 1)) for row in rows)

    def count_runs_without_facts(self) -> int:
        return _count_cell(
            self._connection.execute(
                "SELECT COUNT(*) FROM runs AS r WHERE NOT EXISTS "
                "(SELECT 1 FROM run_facts AS f WHERE f.run_id = r.run_id)"
            ).fetchone()
        )

    def quantity_names(self, *, limit: int = 200) -> tuple[str, ...]:
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("quantity page size must be 1..200")
        rows = self._connection.execute(
            "SELECT DISTINCT name FROM run_quantities ORDER BY name LIMIT ?",
            (limit,),
        ).fetchall()
        return tuple(_text_cell(row, 0) for row in rows)

    def indexed_seeds(self, *, limit: int = 200) -> tuple[int, ...]:
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("seed page size must be 1..200")
        rows = self._connection.execute(
            "SELECT DISTINCT seed FROM run_facts WHERE seed IS NOT NULL "
            "ORDER BY seed LIMIT ?",
            (limit,),
        ).fetchall()
        seeds: list[int] = []
        for row in rows:
            value = row[0]
            if isinstance(value, bool) or not isinstance(value, int):
                raise StudyRepositoryError("indexed seed must be an integer")
            seeds.append(value)
        return tuple(seeds)

    def run_tags(self, *, limit: int = 200) -> tuple[str, ...]:
        """Return distinct tags applied to Runs, in code-point order."""
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("tag page size must be 1..200")
        rows = self._connection.execute(
            "SELECT DISTINCT tags.tag FROM entity_tags AS tags "
            "JOIN runs ON runs.run_id = tags.entity_id ORDER BY tags.tag LIMIT ?",
            (limit,),
        ).fetchall()
        return tuple(_text_cell(row, 0) for row in rows)

    def count_artifacts(self, run_id: str) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM artifacts WHERE run_id = ?", (run_id,)
        ).fetchone()
        return _count_cell(row)

    def set_run_user_metadata(self, metadata: RunUserMetadata) -> None:
        """Create or replace the human-authored label and notes for one Run."""
        if self.get_run(metadata.run_id) is None:
            raise StudyRepositoryError(f"unknown Run {metadata.run_id}")
        self._connection.execute(
            "INSERT INTO run_user_metadata (run_id, payload, sort_name) "
            "VALUES (?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET "
            "payload = excluded.payload, sort_name = excluded.sort_name",
            (
                metadata.run_id,
                _encode(metadata.to_json()),
                history_sort_key(metadata.simulation_name),
            ),
        )
        self._commit_if_needed()

    def get_run_user_metadata(self, run_id: str) -> RunUserMetadata | None:
        payload = self._payload("run_user_metadata", "run_id", run_id)
        return None if payload is None else RunUserMetadata.from_json(payload)

    def add_artifact(self, artifact: StudyArtifact) -> None:
        self._insert(
            "artifacts",
            ("artifact_id", "run_id", "role", "payload"),
            (
                artifact.artifact_id,
                artifact.run_id,
                artifact.role,
                _encode(artifact.to_json()),
            ),
        )

    def get_artifact(self, artifact_id: str) -> StudyArtifact | None:
        payload = self._payload("artifacts", "artifact_id", artifact_id)
        return None if payload is None else StudyArtifact.from_json(payload)

    def find_artifacts(self, run_id: str) -> tuple[StudyArtifact, ...]:
        return tuple(
            StudyArtifact.from_json(payload)
            for payload in self._payloads(
                "SELECT payload FROM artifacts WHERE run_id = ? ORDER BY artifact_id",
                (run_id,),
            )
        )

    def add_run_derivation(self, derivation: RunDerivation) -> None:
        self.require_transaction()
        self._verify_run_derivation(derivation)
        self._insert(
            "run_derivations",
            (
                "derivation_id",
                "source_run_id",
                "target_run_id",
                "target_configuration_id",
                "target_version_id",
                "created_at",
                "payload",
            ),
            (
                derivation.derivation_id,
                derivation.source_run_id,
                derivation.target_run_id,
                derivation.target_configuration_id,
                derivation.target_version_id,
                derivation.created_at,
                _encode(derivation.to_json()),
            ),
        )

    def _verify_run_derivation(self, derivation: RunDerivation) -> None:
        source = self.get_run(derivation.source_run_id)
        if source is None or source.request_sha256 != derivation.source_request_sha256:
            raise StudyRepositoryError("derivation source submission differs")
        if derivation.kind is RunDerivationKind.FROZEN_RERUN:
            target = (
                None
                if derivation.target_run_id is None
                else self.get_run(derivation.target_run_id)
            )
            if target is None or target.configuration_id != source.configuration_id:
                raise StudyRepositoryError(
                    "rerun target does not match its source analysis"
                )
        elif derivation.target_version_id is not None:
            if derivation.target_configuration_id == source.configuration_id:
                raise StudyRepositoryError("fork requires an independent analysis")
            version = self.get_analysis_version(derivation.target_version_id)
            if (
                version is None
                or version.configuration_id != derivation.target_configuration_id
            ):
                raise StudyRepositoryError(
                    "fork origin version does not match its analysis"
                )

    def run_derivations(
        self,
        source_run_id: str,
        *,
        before: tuple[str, str] | None = None,
        limit: int = 50,
    ) -> tuple[RunDerivation, ...]:
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("derivation page size must be 1..200")
        if self.get_run(source_run_id) is None:
            raise StudyRepositoryError("unknown derivation source Run")
        where = "source_run_id = ?"
        parameters: tuple[str | int, ...] = (source_run_id,)
        if before is not None:
            where += " AND (created_at, derivation_id) < (?, ?)"
            parameters += before
        rows = self._connection.execute(
            f"SELECT derivation_id FROM run_derivations WHERE {where} "
            "ORDER BY created_at DESC, derivation_id DESC LIMIT ?",
            (*parameters, limit),
        ).fetchall()
        return tuple(self.get_run_derivation(_text_cell(row, 0)) for row in rows)

    def get_run_derivation(self, derivation_id: str) -> RunDerivation:
        row = self._connection.execute(
            "SELECT source_run_id, target_run_id, target_configuration_id, "
            "target_version_id, created_at, payload FROM run_derivations "
            "WHERE derivation_id = ?",
            (derivation_id,),
        ).fetchone()
        if row is None:
            raise StudyRepositoryError("unknown Run derivation")
        derivation = RunDerivation.from_json(_decode(_text_cell(row, 5)))
        if derivation.derivation_id != derivation_id or (
            derivation.source_run_id,
            derivation.target_run_id,
            derivation.target_configuration_id,
            derivation.target_version_id,
            derivation.created_at,
        ) != tuple(row[:5]):
            raise StudyRepositoryError("derivation differs from its indexes")
        self._verify_run_derivation(derivation)
        return derivation

    def derivation_for_run(self, run_id: str) -> RunDerivation | None:
        row = self._connection.execute(
            "SELECT derivation_id FROM run_derivations WHERE target_run_id = ?",
            (run_id,),
        ).fetchone()
        return None if row is None else self.get_run_derivation(_text_cell(row, 0))

    def add_saved_comparison(self, comparison: SavedComparison) -> None:
        """Register a comparison identity; its first revision must follow."""
        self.require_transaction()
        self._require_study(comparison.study_id)
        self._insert(
            "saved_comparisons",
            ("comparison_id", "study_id", "kind", "created_at", "payload"),
            (
                comparison.comparison_id,
                comparison.study_id,
                comparison.kind.value,
                comparison.created_at,
                _encode(comparison.to_json()),
            ),
        )

    def get_saved_comparison(self, comparison_id: str) -> SavedComparison | None:
        row = self._connection.execute(
            "SELECT study_id, kind, created_at, payload FROM saved_comparisons "
            "WHERE comparison_id = ?",
            (comparison_id,),
        ).fetchone()
        if row is None:
            return None
        comparison = SavedComparison.from_json(_decode(_text_cell(row, 3)))
        if (
            comparison.comparison_id != comparison_id
            or (
                comparison.study_id,
                comparison.kind.value,
                comparison.created_at,
            )
            != tuple(row[:3])
            or comparison.study_id != self.study.study_id
        ):
            raise StudyRepositoryError("saved comparison differs from its indexes")
        return comparison

    def count_saved_comparisons(self) -> int:
        return _count_cell(
            self._connection.execute(
                "SELECT COUNT(*) FROM saved_comparisons"
            ).fetchone()
        )

    def update_saved_comparison_metadata(
        self, comparison_id: str, name: str, notes: str | None
    ) -> SavedComparison:
        """Change only the human-authored name and notes; revisions are untouched."""
        current = self.get_saved_comparison(comparison_id)
        if current is None:
            raise StudyRepositoryError(f"unknown saved comparison {comparison_id}")
        stripped = None if notes is None else notes.strip()
        updated = replace(current, name=name.strip(), notes=stripped or None)
        cursor = self._connection.execute(
            "UPDATE saved_comparisons SET payload = ? WHERE comparison_id = ?",
            (_encode(updated.to_json()), comparison_id),
        )
        self._require_updated(cursor, "saved comparison", comparison_id)
        self._commit_if_needed()
        return updated

    def saved_comparisons(
        self, *, kind: ComparisonKind | None = None, limit: int = 200
    ) -> tuple[SavedComparison, ...]:
        """Read the newest saved comparison identities, optionally of one kind."""
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("saved comparison page size must be 1..200")
        where = "1 = 1" if kind is None else "kind = ?"
        parameters: tuple[str, ...] = () if kind is None else (kind.value,)
        rows = self._connection.execute(
            f"SELECT comparison_id FROM saved_comparisons WHERE {where} "
            "ORDER BY created_at DESC, comparison_id DESC LIMIT ?",
            (*parameters, limit),
        ).fetchall()
        comparisons: list[SavedComparison] = []
        for row in rows:
            comparison = self.get_saved_comparison(_text_cell(row, 0))
            if comparison is None:
                raise StudyRepositoryError("saved comparison disappeared")
            comparisons.append(comparison)
        return tuple(comparisons)

    def add_comparison_revision(self, revision: ComparisonRevision) -> None:
        """Append one revision after the comparison's current latest revision."""
        self.require_transaction()
        self.verify_comparison_revision(revision)
        latest = self.latest_comparison_revision(revision.comparison_id)
        if (None if latest is None else latest.revision_id) != (
            revision.parent_revision_id
        ):
            raise DraftConflictError(
                "saved comparison has a newer revision; reopen it and save again"
            )
        if latest is not None and latest.pair == revision.pair:
            raise StudyRepositoryError(
                "comparison revision is unchanged from its latest revision"
            )
        self._insert(
            "comparison_revisions",
            (
                "revision_id",
                "comparison_id",
                "baseline_run_id",
                "baseline_artifact_id",
                "variant_run_id",
                "variant_artifact_id",
                "parent_revision_id",
                "created_at",
                "payload",
            ),
            (
                revision.revision_id,
                revision.comparison_id,
                *revision.pair,
                revision.parent_revision_id,
                revision.created_at,
                _encode(revision.to_json()),
            ),
        )

    def verify_comparison_revision(self, revision: ComparisonRevision) -> None:
        """Check identity, lineage and pinned evidence without reading artifacts."""
        comparison = self.get_saved_comparison(revision.comparison_id)
        if comparison is None:
            raise StudyRepositoryError("unknown saved comparison")
        if revision.study_id != comparison.study_id:
            raise StudyRepositoryError("comparison revision belongs to another Study")
        if revision.kind is not comparison.kind:
            raise StudyRepositoryError("comparison revision kind differs")
        if revision.created_at < comparison.created_at:
            raise StudyRepositoryError("comparison revision predates its comparison")
        if revision.parent_revision_id is not None:
            parent = self._comparison_revision_payload(revision.parent_revision_id)
            if (
                parent.comparison_id != revision.comparison_id
                or parent.created_at > revision.created_at
            ):
                raise StudyRepositoryError(
                    "comparison revision parent has inconsistent lineage"
                )
        for run_id, artifact_id, sha256 in (
            (
                revision.baseline_run_id,
                revision.baseline_artifact_id,
                revision.baseline_artifact_sha256,
            ),
            (
                revision.variant_run_id,
                revision.variant_artifact_id,
                revision.variant_artifact_sha256,
            ),
        ):
            run = self.get_run(run_id)
            if run is None or run.state is not RunState.COMPLETED:
                raise StudyRepositoryError(f"comparison Run {run_id} is not completed")
            artifact = self.get_artifact(artifact_id)
            if artifact is None or artifact.run_id != run_id:
                raise StudyRepositoryError(
                    f"artifact {artifact_id} is not owned by comparison Run {run_id}"
                )
            if artifact.sha256 != sha256:
                raise StudyRepositoryError(
                    f"artifact {artifact_id} differs from the saved comparison"
                )

    def get_comparison_revision(self, revision_id: str) -> ComparisonRevision:
        revision = self._comparison_revision_payload(revision_id)
        self.verify_comparison_revision(revision)
        return revision

    def latest_comparison_revision(
        self, comparison_id: str
    ) -> ComparisonRevision | None:
        rows = self._connection.execute(
            "SELECT r.revision_id FROM comparison_revisions AS r "
            "WHERE r.comparison_id = ? AND NOT EXISTS ("
            "SELECT 1 FROM comparison_revisions AS child "
            "WHERE child.parent_revision_id = r.revision_id)",
            (comparison_id,),
        ).fetchall()
        if len(rows) > 1:
            raise StudyRepositoryError("saved comparison has divergent revisions")
        return (
            None if not rows else self.get_comparison_revision(_text_cell(rows[0], 0))
        )

    def comparison_revision_history(
        self,
        *,
        comparison_id: str | None = None,
        text: str = "",
        before: tuple[str, str] | None = None,
        limit: int = 50,
        order: HistoryOrder = HistoryOrder.NEWEST,
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> tuple[ComparisonRevision, ...]:
        """Read a bounded page of saved comparison revisions."""
        if isinstance(limit, bool) or not 1 <= limit <= 200:
            raise StudyRepositoryError("comparison history page size must be 1..200")
        if (
            comparison_id is not None
            and self.get_saved_comparison(comparison_id) is None
        ):
            raise StudyRepositoryError(f"unknown saved comparison {comparison_id}")
        where, parameters = _comparison_history_filter(comparison_id, text)
        where, parameters = _date_filter(
            where, parameters, "r.created_at", created_from, created_before
        )
        page, ordering, page_parameters = _keyset(
            _time_order(order), "r.created_at", "r.revision_id", before
        )
        rows = self._connection.execute(
            f"SELECT r.revision_id {_COMPARISON_HISTORY_JOINS}WHERE {where}{page} "
            f"ORDER BY {ordering} LIMIT ?",
            (*parameters, *page_parameters, limit),
        ).fetchall()
        return tuple(self.get_comparison_revision(_text_cell(row, 0)) for row in rows)

    def count_comparison_revisions(
        self,
        *,
        comparison_id: str | None = None,
        text: str = "",
        created_from: str | None = None,
        created_before: str | None = None,
    ) -> int:
        if (
            comparison_id is not None
            and self.get_saved_comparison(comparison_id) is None
        ):
            raise StudyRepositoryError(f"unknown saved comparison {comparison_id}")
        where, parameters = _comparison_history_filter(comparison_id, text)
        where, parameters = _date_filter(
            where, parameters, "r.created_at", created_from, created_before
        )
        return _count_cell(
            self._connection.execute(
                f"SELECT COUNT(*) {_COMPARISON_HISTORY_JOINS}WHERE {where}",
                parameters,
            ).fetchone()
        )

    def saved_comparisons_without_revisions(self) -> tuple[str, ...]:
        """Return identities left without a first revision; a valid Study has none."""
        rows = self._connection.execute(
            "SELECT comparison_id FROM saved_comparisons AS c WHERE NOT EXISTS ("
            "SELECT 1 FROM comparison_revisions AS r "
            "WHERE r.comparison_id = c.comparison_id) "
            "ORDER BY comparison_id LIMIT 200"
        ).fetchall()
        return tuple(_text_cell(row, 0) for row in rows)

    def _comparison_revision_payload(self, revision_id: str) -> ComparisonRevision:
        row = self._connection.execute(
            "SELECT comparison_id, baseline_run_id, baseline_artifact_id, "
            "variant_run_id, variant_artifact_id, parent_revision_id, created_at, "
            "payload FROM comparison_revisions WHERE revision_id = ?",
            (revision_id,),
        ).fetchone()
        if row is None:
            raise StudyRepositoryError(f"unknown comparison revision {revision_id}")
        revision = ComparisonRevision.from_json(_decode(_text_cell(row, 7)))
        if revision.revision_id != revision_id or (
            revision.comparison_id,
            *revision.pair,
            revision.parent_revision_id,
            revision.created_at,
        ) != tuple(row[:7]):
            raise StudyRepositoryError("comparison revision differs from its indexes")
        return revision

    def add_dependency_edge(self, edge: DependencyEdge) -> None:
        self._require_study(edge.study_id)
        self._insert(
            "dependency_edges",
            ("edge_id", "study_id", "source_id", "target_id", "kind", "payload"),
            (
                edge.edge_id,
                edge.study_id,
                edge.source_id,
                edge.target_id,
                edge.kind.value,
                _encode(edge.to_json()),
            ),
        )

    def get_dependency_edge(self, edge_id: str) -> DependencyEdge | None:
        payload = self._payload("dependency_edges", "edge_id", edge_id)
        return None if payload is None else DependencyEdge.from_json(payload)

    def find_dependency_edges(
        self, *, source_id: str | None = None, target_id: str | None = None
    ) -> tuple[DependencyEdge, ...]:
        clauses: list[str] = []
        parameters: list[str] = []
        if source_id is not None:
            clauses.append("source_id = ?")
            parameters.append(source_id)
        if target_id is not None:
            clauses.append("target_id = ?")
            parameters.append(target_id)
        where = "" if not clauses else f" WHERE {' AND '.join(clauses)}"
        return tuple(
            DependencyEdge.from_json(payload)
            for payload in self._payloads(
                f"SELECT payload FROM dependency_edges{where} ORDER BY edge_id",
                tuple(parameters),
            )
        )

    def set_tags(self, entity_id: str, tags: Sequence[str]) -> None:
        normalized = tuple(sorted(set(tags)))
        if any(not tag or tag != tag.strip() for tag in normalized):
            raise StudyRepositoryError(
                "tags must be non-empty without outer whitespace"
            )
        with self.transaction():
            self._connection.execute(
                "DELETE FROM entity_tags WHERE entity_id = ?", (entity_id,)
            )
            self._connection.executemany(
                "INSERT INTO entity_tags (entity_id, tag) VALUES (?, ?)",
                ((entity_id, tag) for tag in normalized),
            )

    def get_tags(self, entity_id: str) -> tuple[str, ...]:
        rows = self._connection.execute(
            "SELECT tag FROM entity_tags WHERE entity_id = ? ORDER BY tag",
            (entity_id,),
        ).fetchall()
        return tuple(_text_cell(row, 0) for row in rows)

    def set_run_tags(self, run_id: str, tags: Sequence[str]) -> tuple[str, ...]:
        """Replace one Run's tags; tags never change scientific records."""
        if self.get_run(run_id) is None:
            raise StudyRepositoryError(f"unknown Run {run_id}")
        normalized = normalize_tags(tags)
        self.set_tags(run_id, normalized)
        return normalized

    def find_ids_by_tag(self, tag: str) -> tuple[str, ...]:
        rows = self._connection.execute(
            "SELECT entity_id FROM entity_tags WHERE tag = ? ORDER BY entity_id",
            (tag,),
        ).fetchall()
        return tuple(_text_cell(row, 0) for row in rows)

    def delete_artifact(self, artifact_id: str) -> None:
        self._delete("artifacts", "artifact_id", artifact_id)

    def delete_dependency_edge(self, edge_id: str) -> None:
        self._delete("dependency_edges", "edge_id", edge_id)

    def delete_variant(self, variant_id: str) -> None:
        self._delete("variants", "variant_id", variant_id)

    def copy_to(self, destination: str | Path) -> StudyRepository:
        target = Path(destination)
        if target.exists() and any(target.iterdir()):
            raise StudyRepositoryError(f"copy destination is not empty: {target}")
        target.mkdir(parents=True, exist_ok=True)
        for child in self.root.iterdir():
            if child.name in {
                DATABASE_NAME,
                ".run-owners",
                f"{DATABASE_NAME}-shm",
                f"{DATABASE_NAME}-wal",
                MANIFEST_NAME,
            }:
                continue
            if child.is_symlink():
                raise StudyRepositoryError(f"refusing to copy symlink: {child}")
            target_child = target / child.name
            if child.is_dir():
                shutil.copytree(child, target_child)
            elif child.is_file():
                shutil.copy2(child, target_child)
        (target / MANIFEST_NAME).write_bytes(
            canonical_json_bytes(self.study.to_json()) + b"\n"
        )
        destination_connection = _connect(target / DATABASE_NAME)
        try:
            self._connection.backup(destination_connection)
        finally:
            destination_connection.close()
        return StudyRepository.open(target)

    def archive_study(self) -> Study:
        """Hide the Study from ordinary listings without deleting any data.

        Archiving is reversible through ``unarchive_study``. Both update the
        manifest mirror so the on-disk Study directory remains self-describing.
        """
        if not self._transaction_active:
            with self.transaction():
                return self.archive_study()
        archived = replace(self.study, lifecycle_state=StudyLifecycleState.ARCHIVED)
        self._update_study(archived)
        return archived

    def unarchive_study(self) -> Study:
        """Restore an archived Study to active visibility."""
        if not self._transaction_active:
            with self.transaction():
                return self.unarchive_study()
        active = replace(self.study, lifecycle_state=StudyLifecycleState.ACTIVE)
        self._update_study(active)
        return active

    def _update_study(self, study: Study) -> None:
        """Persist a mutated Study identity and refresh the cached instance."""
        self._require_study(study.study_id)
        cursor = self._connection.execute(
            "UPDATE studies SET "
            "name = ?, analysis_kind = ?, lifecycle_state = ?, "
            "parent_study_id = ?, derivation_kind = ?, payload = ? "
            "WHERE study_id = ?",
            (
                study.name,
                study.analysis_kind.value,
                study.lifecycle_state.value,
                study.parent_study_id,
                None if study.derivation_kind is None else study.derivation_kind.value,
                _encode(study.to_json()),
                study.study_id,
            ),
        )
        if cursor.rowcount != 1:
            raise StudyRepositoryError("study row was not updated")
        (self.root / MANIFEST_NAME).write_bytes(
            canonical_json_bytes(study.to_json()) + b"\n"
        )
        self._study = study
        self._commit_if_needed()

    @property
    def study(self) -> Study:
        return self._study

    def _require_study(self, study_id: str) -> None:
        if study_id != self.study.study_id:
            raise StudyRepositoryError(
                f"record belongs to Study {study_id}, not {self.study.study_id}"
            )

    def _insert(
        self, table: str, columns: tuple[str, ...], values: tuple[object, ...]
    ) -> None:
        placeholders = ", ".join("?" for _ in values)
        self._connection.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )
        self._commit_if_needed()

    def _delete(self, table: str, id_column: str, entity_id: str) -> None:
        cursor = self._connection.execute(
            f"DELETE FROM {table} WHERE {id_column} = ?", (entity_id,)
        )
        self._require_updated(cursor, table, entity_id)
        self._connection.execute(
            "DELETE FROM entity_tags WHERE entity_id = ?", (entity_id,)
        )
        self._commit_if_needed()

    def _payload(
        self, table: str, id_column: str, entity_id: str
    ) -> Mapping[str, object] | None:
        row = self._connection.execute(
            f"SELECT payload FROM {table} WHERE {id_column} = ?", (entity_id,)
        ).fetchone()
        return None if row is None else _decode(_text_cell(row, 0))

    def _payloads(
        self, statement: str, parameters: tuple[object, ...]
    ) -> tuple[Mapping[str, object], ...]:
        rows = self._connection.execute(statement, parameters).fetchall()
        return tuple(_decode(_text_cell(row, 0)) for row in rows)

    def _commit_if_needed(self) -> None:
        if not self._transaction_active:
            self._commit_write("commit a Study change")

    @staticmethod
    def _require_updated(cursor: sqlite3.Cursor, entity: str, entity_id: str) -> None:
        if cursor.rowcount != 1:
            raise StudyRepositoryError(f"unknown {entity} {entity_id}")


def _write_migrated_manifest(path: Path, study: Study) -> None:
    """Replace an old manifest only after its complete successor is durable."""
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        temporary.chmod(path.stat().st_mode & 0o777)
        temporary.write_bytes(canonical_json_bytes(study.to_json()) + b"\n")
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        # Directory descriptors are not available on every delivery platform.
        try:
            directory = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_SECONDS)
    connection.create_function(
        "kinedym_casefold", 1, _history_casefold, deterministic=True
    )
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def _is_lock_contention(error: sqlite3.OperationalError) -> bool:
    """Report whether SQLite refused a statement because the database is busy."""
    detail = str(error)
    return "locked" in detail or "busy" in detail


def _write_failure(action: str, error: sqlite3.OperationalError) -> str:
    """Describe a failed SQLite write as a Study-level error.

    Lock and I/O failures are reported separately so that a second process
    writing the same Study is distinguishable from a damaged database.
    """
    detail = str(error)
    if _is_lock_contention(error):
        return (
            f"could not {action}: another process holds this Study's write lock "
            f"after {BUSY_TIMEOUT_SECONDS:g}s; retry once that writer finishes"
        )
    if "readonly" in detail or "disk i/o" in detail:
        return (
            f"could not {action}: SQLite reported {detail!r}; check filesystem health"
        )
    return f"could not {action}: SQLite reported {detail!r}"


def _newest_runs_first(runs: tuple[RunRecord, ...]) -> tuple[RunRecord, ...]:
    return tuple(
        sorted(runs, key=lambda run: (run.created_at, run.run_id), reverse=True)
    )


def _run_history_filter(
    configuration_id: str | None,
    state: RunState | None,
    text: str,
    created_from: str | None = None,
    created_before: str | None = None,
    tag: str | None = None,
    facts: RunFactFilter | None = None,
) -> tuple[str, tuple[str, ...]]:
    where = "1 = 1"
    parameters: tuple[str, ...] = ()
    if facts is not None:
        # Unindexed Runs have unknown facts, so they never match a fact filter.
        if facts.model_id is not None:
            where += (
                " AND EXISTS (SELECT 1 FROM run_facts AS model_facts WHERE "
                "model_facts.run_id = r.run_id AND model_facts.model_id = ?)"
            )
            parameters += (facts.model_id,)
        if facts.seed is not None:
            where += (
                " AND EXISTS (SELECT 1 FROM run_facts AS seed_facts WHERE "
                "seed_facts.run_id = r.run_id AND seed_facts.seed = ?)"
            )
            parameters += (str(facts.seed),)
        if facts.quantity is not None:
            where += (
                " AND EXISTS (SELECT 1 FROM run_quantities AS quantities WHERE "
                "quantities.run_id = r.run_id AND quantities.name = ?)"
            )
            parameters += (facts.quantity,)
    if configuration_id is not None:
        where += " AND r.configuration_id = ?"
        parameters += (configuration_id,)
    if state is not None:
        where += " AND r.state = ?"
        parameters += (state.value,)
    if tag is not None:
        where += (
            " AND EXISTS (SELECT 1 FROM entity_tags AS selected "
            "WHERE selected.entity_id = r.run_id AND selected.tag = ?)"
        )
        parameters += (tag,)
    for term in text.split():
        where += (
            " AND (instr(kinedym_casefold(r.run_id || ' ' || "
            "r.configuration_id || ' ' || "
            "r.state || ' ' || coalesce(c.name, '') || ' ' || "
            "coalesce(json_extract(m.payload, '$.simulation_name'), '') || ' ' || "
            "coalesce(json_extract(m.payload, '$.notes'), '')), "
            "kinedym_casefold(?)) > 0 "
            "OR EXISTS (SELECT 1 FROM entity_tags AS tags WHERE "
            "tags.entity_id = r.run_id AND instr(kinedym_casefold(tags.tag), "
            "kinedym_casefold(?)) > 0))"
        )
        parameters += (term, term)
    return _date_filter(
        where,
        parameters,
        "json_extract(r.payload, '$.created_at')",
        created_from,
        created_before,
    )


def _run_history_joins(text: str, order: HistoryOrder) -> str:
    analyses = (
        "LEFT JOIN analysis_configurations AS c USING (configuration_id) "
        if text.strip()
        else ""
    )
    if order is HistoryOrder.NAME:
        # Every Run has required metadata, so the inner join keeps all rows.
        return "JOIN run_user_metadata AS m USING (run_id) " + analyses
    if not text.strip():
        return ""
    return "LEFT JOIN run_user_metadata AS m USING (run_id) " + analyses


def _date_filter(
    where: str,
    parameters: tuple[str, ...],
    column: str,
    created_from: str | None,
    created_before: str | None,
) -> tuple[str, tuple[str, ...]]:
    """Add an inclusive start and exclusive end on canonical UTC timestamps."""
    if created_from is not None:
        where += f" AND {column} >= ?"
        parameters += (created_from,)
    if created_before is not None:
        where += f" AND {column} < ?"
        parameters += (created_before,)
    return where, parameters


def _keyset(
    order: HistoryOrder,
    key: str,
    identifier: str,
    before: tuple[str, str] | None,
) -> tuple[str, str, tuple[str, ...]]:
    """Return the page predicate, ORDER BY clause and cursor parameters."""
    descending = order is HistoryOrder.NEWEST
    direction = "DESC" if descending else "ASC"
    ordering = f"{key} {direction}, {identifier} {direction}"
    if before is None:
        return "", ordering, ()
    comparison = "<" if descending else ">"
    return f" AND ({key}, {identifier}) {comparison} (?, ?)", ordering, before


def _time_order(order: HistoryOrder) -> HistoryOrder:
    if order is HistoryOrder.NAME:
        raise StudyRepositoryError("only Run history can be ordered by name")
    return order


def normalize_tags(tags: Sequence[str]) -> tuple[str, ...]:
    """Strip, de-duplicate and validate user tags in code-point order."""
    normalized = tuple(sorted({tag.strip() for tag in tags if tag.strip()}))
    for tag in normalized:
        if len(tag) > MAX_TAG_LENGTH:
            raise StudyRepositoryError(
                f"tag {tag!r} is longer than {MAX_TAG_LENGTH} characters"
            )
        if "," in tag or any(not character.isprintable() for character in tag):
            raise StudyRepositoryError(
                f"tag {tag!r} must not contain commas or control characters"
            )
    return normalized


def history_sort_key(name: str) -> str:
    """Unicode-aware, locale-independent key used to order names."""
    return name.casefold()


def _initialize_schema(connection: sqlite3.Connection) -> None:
    """Create the schema in a new, empty database or migrate to the current version.

    Version 1 databases are migrated forward through each schema version.
    Databases from earlier pre-release schemas are not upgraded; those Studies
    must be recreated or re-imported from a current archive.
    """
    while True:
        version = _pragma_integer(connection, "user_version")
        application = _pragma_integer(connection, "application_id")
        if application == APPLICATION_ID:
            if version == MIGRATION_VERSION:
                return
            if version > MIGRATION_VERSION:
                raise StudyRepositoryError(
                    f"unsupported future Study database version {version}"
                )
            if version == 1:
                _migrate_1_to_2(connection)
                continue
            if version == 2:
                _migrate_2_to_3(connection)
                continue
            if version == 3:
                _migrate_3_to_4(connection)
                continue
            if version == 4:
                _migrate_4_to_5(connection)
                continue
            if version == 5:
                _migrate_5_to_6(connection)
                continue
            if version == 6:
                _migrate_6_to_7(connection)
                continue
        elif application == 0:
            objects = connection.execute("SELECT COUNT(*) FROM sqlite_master")
            if _count_cell(objects.fetchone()) == 0:
                try:
                    connection.executescript(
                        f"BEGIN IMMEDIATE;\n{_SCHEMA}"
                        f"PRAGMA application_id = {APPLICATION_ID};\n"
                        f"PRAGMA user_version = {MIGRATION_VERSION};\nCOMMIT;"
                    )
                except Exception:
                    connection.rollback()
                    raise
                return
            # application_id was introduced at the same time as the version-1 to
            # version-2 migration. Databases with application_id == 0 and
            # user_version == 1 are pre-release version-1 Studies that are
            # upgraded through the normal migration chain.
            if version == 1:
                _migrate_1_to_2(connection)
                continue
        raise StudyRepositoryError(
            "Study database is from an unsupported pre-release schema or is not a "
            "Kinedym Study; recreate the Study or import a current archive"
        )


def _migrate_1_to_2(connection: sqlite3.Connection) -> None:
    """Add the Study's fixed analysis mode to a version 1 database.

    The mode is derived from the Study's own configurations. A Study whose
    configurations disagree about the mode, or that has none at all, cannot be
    migrated without inventing provenance, so the migration refuses it and
    names the Study.
    """
    rows = connection.execute(
        "SELECT study_id, json_extract(payload, '$.kind') FROM analysis_configurations"
    ).fetchall()
    kinds_by_study: dict[str, set[str]] = {}
    for study_id, kind in rows:
        if not isinstance(study_id, str) or not isinstance(kind, str):
            raise StudyRepositoryError(
                "Study database version 1 has an unreadable analysis kind; "
                "recreate the Study or import a current archive"
            )
        kinds_by_study.setdefault(study_id, set()).add(kind)

    # Rebuilding the tables needs foreign keys off, and that pragma cannot be
    # changed inside a transaction. Legacy table renaming keeps SQLite from
    # rejecting the intermediate state where other tables reference a table
    # that is being replaced.
    connection.execute("PRAGMA foreign_keys = OFF")
    connection.execute("PRAGMA legacy_alter_table = ON")
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("ALTER TABLE studies ADD COLUMN analysis_kind TEXT")
            for (study_id,) in connection.execute(
                "SELECT study_id FROM studies"
            ).fetchall():
                kinds = kinds_by_study.get(study_id, set())
                if len(kinds) != 1:
                    raise StudyRepositoryError(
                        f"Study {study_id} cannot be migrated to a fixed analysis "
                        f"mode: its configurations declare "
                        f"{sorted(kinds) or 'no mode'}. Recreate the Study with an "
                        "explicit mode."
                    )
                kind = next(iter(kinds))
                connection.execute(
                    "UPDATE studies SET analysis_kind = ? WHERE study_id = ?",
                    (kind, study_id),
                )
                # The stored payload mirrors the Study, so it gains the mode
                # too; otherwise the row and its payload would disagree.
                row = connection.execute(
                    "SELECT payload FROM studies WHERE study_id = ?", (study_id,)
                ).fetchone()
                payload = json.loads(_text_cell(row, 0))
                payload["analysis_kind"] = kind
                connection.execute(
                    "UPDATE studies SET payload = ? WHERE study_id = ?",
                    (_encode(payload), study_id),
                )
            connection.execute(
                "ALTER TABLE analysis_configurations ADD COLUMN kind TEXT"
            )
            connection.execute(
                "UPDATE analysis_configurations SET kind = "
                "json_extract(payload, '$.kind')"
            )
            _rebuild_with_analysis_kind(connection)
            connection.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            connection.execute("PRAGMA user_version = 2")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    finally:
        connection.execute("PRAGMA legacy_alter_table = OFF")
        connection.execute("PRAGMA foreign_keys = ON")


def _migrate_2_to_3(connection: sqlite3.Connection) -> None:
    """Add project-local model library tables to a version 2 database."""
    try:
        # executescript commits a preceding transaction in legacy mode. Begin
        # inside the script so the schema and version update commit together.
        connection.executescript("BEGIN IMMEDIATE;\n" + _LIBRARY_SCHEMA)
        connection.execute("PRAGMA user_version = 3")
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def _migrate_3_to_4(connection: sqlite3.Connection) -> None:
    """Add Study lifecycle state so ordinary UI actions archive instead of delete."""
    connection.execute("PRAGMA foreign_keys = OFF")
    connection.execute("PRAGMA legacy_alter_table = ON")
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                "ALTER TABLE studies ADD COLUMN lifecycle_state TEXT "
                "NOT NULL DEFAULT 'active' "
                "CHECK (lifecycle_state IN ('active', 'archived'))"
            )
            for (study_id,) in connection.execute(
                "SELECT study_id FROM studies"
            ).fetchall():
                row = connection.execute(
                    "SELECT payload FROM studies WHERE study_id = ?", (study_id,)
                ).fetchone()
                payload = json.loads(_text_cell(row, 0))
                payload["lifecycle_state"] = "active"
                connection.execute(
                    "UPDATE studies SET payload = ? WHERE study_id = ?",
                    (_encode(payload), study_id),
                )
            connection.execute("PRAGMA user_version = 4")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    finally:
        connection.execute("PRAGMA legacy_alter_table = OFF")
        connection.execute("PRAGMA foreign_keys = ON")


def _migrate_4_to_5(connection: sqlite3.Connection) -> None:
    """Add Study parent/derivation lineage so branches record their origin."""
    kinds = "', '".join(item.value for item in StudyDerivationKind)
    connection.execute("PRAGMA foreign_keys = OFF")
    connection.execute("PRAGMA legacy_alter_table = ON")
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("ALTER TABLE studies ADD COLUMN parent_study_id TEXT")
            connection.execute(
                "ALTER TABLE studies ADD COLUMN derivation_kind TEXT "
                f"CHECK (derivation_kind IN ('{kinds}'))"
            )
            connection.execute(
                "CREATE INDEX studies_parent ON studies(parent_study_id)"
            )
            for (study_id,) in connection.execute(
                "SELECT study_id FROM studies"
            ).fetchall():
                row = connection.execute(
                    "SELECT payload FROM studies WHERE study_id = ?", (study_id,)
                ).fetchone()
                payload = json.loads(_text_cell(row, 0))
                payload.setdefault("parent_study_id", None)
                payload.setdefault("derivation_kind", None)
                connection.execute(
                    "UPDATE studies SET payload = ? WHERE study_id = ?",
                    (_encode(payload), study_id),
                )
            connection.execute("PRAGMA user_version = 5")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    finally:
        connection.execute("PRAGMA legacy_alter_table = OFF")
        connection.execute("PRAGMA foreign_keys = ON")


def _migrate_5_to_6(connection: sqlite3.Connection) -> None:
    """Add all tables introduced after the version-1 to version-5 chain.

    The original pre-release migration chain stopped at version 5. Later
    development added variants, dataset revisions, model identities, run facts,
    saved comparisons, and many append-only event tables. This migration
    creates every missing object from the current schema and backfills the
    model-identity mapping required for Run fact indexing.
    """
    ddl = _SCHEMA
    ddl = ddl.replace("CREATE TRIGGER ", "CREATE TRIGGER IF NOT EXISTS ")
    ddl = ddl.replace("CREATE UNIQUE INDEX ", "CREATE UNIQUE INDEX IF NOT EXISTS ")
    ddl = ddl.replace("CREATE INDEX ", "CREATE INDEX IF NOT EXISTS ")
    ddl = ddl.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ")

    connection.execute("PRAGMA foreign_keys = OFF")
    connection.execute("PRAGMA legacy_alter_table = ON")
    try:
        try:
            # executescript commits a preceding transaction in legacy mode;
            # begin inside the script so DDL and backfill share one transaction.
            connection.executescript("BEGIN IMMEDIATE;\n" + ddl)
            for revision_id, study_id, payload_text in connection.execute(
                "SELECT revision_id, study_id, payload FROM model_revisions "
                "WHERE revision_id NOT IN "
                "(SELECT revision_id FROM model_revision_models)"
            ).fetchall():
                revision = ModelRevision.from_json(_decode(payload_text))
                created_at = revision.created_at
                model_id = str(uuid4())
                identity_payload = {
                    "schema": "kinedym.model-identity/v1",
                    "model_id": model_id,
                    "study_id": study_id,
                    "created_at": created_at,
                }
                connection.execute(
                    "INSERT INTO model_identities (model_id, study_id, payload) "
                    "VALUES (?, ?, ?)",
                    (model_id, study_id, _encode(identity_payload)),
                )
                connection.execute(
                    "INSERT INTO model_revision_models "
                    "(revision_id, model_id, created_at) "
                    "VALUES (?, ?, ?)",
                    (revision_id, model_id, created_at),
                )
            if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise StudyRepositoryError("migration would leave broken references")
            connection.execute("PRAGMA user_version = 6")
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    finally:
        connection.execute("PRAGMA legacy_alter_table = OFF")
        connection.execute("PRAGMA foreign_keys = ON")


def _migrate_6_to_7(connection: sqlite3.Connection) -> None:
    """Allow different analysis kinds in one Study without rewriting records."""
    try:
        connection.executescript(
            "BEGIN IMMEDIATE;\n"
            "DROP TRIGGER IF EXISTS "
            "analysis_configurations_kind_matches_study_insert;\n"
            "DROP TRIGGER IF EXISTS "
            "analysis_configurations_kind_matches_study_update;\n"
            "DROP TRIGGER IF EXISTS analysis_configurations_kind_immutable;\n"
            f"{_ANALYSIS_KIND_TRIGGER}\n"
            "PRAGMA user_version = 7;\nCOMMIT;"
        )
    except Exception:
        connection.rollback()
        raise


def _rebuild_with_analysis_kind(connection: sqlite3.Connection) -> None:
    """Recreate the two tables so the new columns carry NOT NULL and CHECK."""
    kinds = (
        "'scenario', 'ensemble', 'montecarlo', 'sensitivity', 'estimation', "
        "'posterior_predictive'"
    )
    statements = (
        f"""
        CREATE TABLE studies_v2 (
            study_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            analysis_kind TEXT NOT NULL CHECK (analysis_kind IN ({kinds})),
            payload TEXT NOT NULL
        )
        """,
        """
        INSERT INTO studies_v2 (study_id, name, analysis_kind, payload)
            SELECT study_id, name, analysis_kind, payload FROM studies
        """,
        "DROP TABLE studies",
        "ALTER TABLE studies_v2 RENAME TO studies",
        f"""
        CREATE TABLE analysis_configurations_v2 (
            configuration_id TEXT PRIMARY KEY,
            study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
            model_revision_id TEXT NOT NULL
                REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
            name TEXT NOT NULL,
            kind TEXT NOT NULL CHECK (kind IN ({kinds})),
            payload TEXT NOT NULL,
            generation INTEGER NOT NULL DEFAULT 1 CHECK (generation > 0)
        )
        """,
        """
        INSERT INTO analysis_configurations_v2 (
            configuration_id, study_id, model_revision_id, name, kind, payload,
            generation
        )
            SELECT configuration_id, study_id, model_revision_id, name, kind,
                   payload, generation FROM analysis_configurations
        """,
        "DROP TABLE analysis_configurations",
        "ALTER TABLE analysis_configurations_v2 RENAME TO analysis_configurations",
        "CREATE INDEX analysis_configurations_name ON analysis_configurations(name)",
        """
        CREATE TRIGGER analysis_configurations_kind_matches_study_insert
        BEFORE INSERT ON analysis_configurations
        WHEN NEW.kind <> (
            SELECT analysis_kind FROM studies WHERE study_id = NEW.study_id
        )
        BEGIN
            SELECT RAISE(
                ABORT, 'analysis configuration kind must match its Study kind'
            );
        END
        """,
        """
        CREATE TRIGGER analysis_configurations_kind_matches_study_update
        BEFORE UPDATE OF kind, study_id ON analysis_configurations
        WHEN NEW.kind <> (
            SELECT analysis_kind FROM studies WHERE study_id = NEW.study_id
        )
        BEGIN
            SELECT RAISE(
                ABORT, 'analysis configuration kind must match its Study kind'
            );
        END
        """,
    )
    for statement in statements:
        connection.execute(statement)


def _pragma_integer(connection: sqlite3.Connection, name: str) -> int:
    row = connection.execute(f"PRAGMA {name}").fetchone()
    if row is None or isinstance(row[0], bool) or not isinstance(row[0], int):
        raise StudyRepositoryError(f"Study database {name} is invalid")
    return row[0]


def _model_history_filter(
    model_id: str, include_run_snapshots: bool, text: str
) -> tuple[str, tuple[str, ...]]:
    where = "links.model_id = ?"
    parameters: tuple[str, ...] = (model_id,)
    if not include_run_snapshots:
        where += (
            " AND NOT EXISTS (SELECT 1 FROM model_run_snapshots AS snapshots "
            "WHERE snapshots.revision_id = links.revision_id)"
        )
    for term in text.split():
        where += (
            " AND instr(kinedym_casefold(v.revision_id || ' ' || "
            "json_extract(v.payload, '$.sha256') || ' ' || "
            "coalesce(json_extract(m.payload, '$.name'), '') || ' ' || "
            "coalesce(json_extract(m.payload, '$.notes'), '')), "
            "kinedym_casefold(?)) > 0"
        )
        parameters += (term,)
    return where, parameters


def _unified_model_history_filter(
    include_run_snapshots: bool, text: str
) -> tuple[str, tuple[str, ...]]:
    where = "1 = 1"
    parameters: tuple[str, ...] = ()
    if not include_run_snapshots:
        where += (
            " AND NOT EXISTS (SELECT 1 FROM model_run_snapshots AS snapshots "
            "WHERE snapshots.revision_id = links.revision_id)"
        )
    for term in text.split():
        where += (
            " AND instr(kinedym_casefold(v.revision_id || ' ' || "
            "json_extract(v.payload, '$.sha256') || ' ' || "
            "coalesce(json_extract(m.payload, '$.name'), '') || ' ' || "
            "coalesce(json_extract(m.payload, '$.notes'), '')), "
            "kinedym_casefold(?)) > 0"
        )
        parameters += (term,)
    return where, parameters


def _comparison_history_filter(
    comparison_id: str | None, text: str
) -> tuple[str, tuple[str, ...]]:
    where = "1 = 1"
    parameters: tuple[str, ...] = ()
    if comparison_id is not None:
        where += " AND r.comparison_id = ?"
        parameters += (comparison_id,)
    for term in text.split():
        where += (
            " AND instr(kinedym_casefold(r.revision_id || ' ' || "
            "r.comparison_id || ' ' || r.baseline_run_id || ' ' || "
            "r.variant_run_id || ' ' || "
            "json_extract(c.payload, '$.name') || ' ' || "
            "coalesce(json_extract(c.payload, '$.notes'), '') || ' ' || "
            "coalesce(json_extract(bm.payload, '$.simulation_name'), '') || ' ' || "
            "coalesce(json_extract(vm.payload, '$.simulation_name'), '')), "
            "kinedym_casefold(?)) > 0"
        )
        parameters += (term,)
    return where, parameters


_COMPARISON_HISTORY_JOINS = (
    "FROM comparison_revisions AS r "
    "JOIN saved_comparisons AS c USING (comparison_id) "
    "LEFT JOIN run_user_metadata AS bm ON bm.run_id = r.baseline_run_id "
    "LEFT JOIN run_user_metadata AS vm ON vm.run_id = r.variant_run_id "
)


def _version_history_filter(
    configuration_id: str, text: str
) -> tuple[str, tuple[str, ...]]:
    where = "v.configuration_id = ?"
    parameters: tuple[str, ...] = (configuration_id,)
    for term in text.split():
        where += (
            " AND instr(kinedym_casefold(v.version_id || ' ' || "
            "v.model_revision_id || ' ' || "
            "coalesce(json_extract(m.payload, '$.label'), '') || ' ' || "
            "coalesce(json_extract(m.payload, '$.notes'), '')), "
            "kinedym_casefold(?)) > 0"
        )
        parameters += (term,)
    return where, parameters


def _unified_version_history_filter(text: str) -> tuple[str, tuple[str, ...]]:
    where = "1 = 1"
    parameters: tuple[str, ...] = ()
    for term in text.split():
        where += (
            " AND instr(kinedym_casefold(v.version_id || ' ' || "
            "v.model_revision_id || ' ' || "
            "coalesce(json_extract(m.payload, '$.label'), '') || ' ' || "
            "coalesce(json_extract(m.payload, '$.notes'), '')), "
            "kinedym_casefold(?)) > 0"
        )
        parameters += (term,)
    return where, parameters


def _count_cell(row: sqlite3.Row | tuple[object, ...] | None) -> int:
    if row is None or isinstance(value := row[0], bool) or not isinstance(value, int):
        raise StudyRepositoryError("history count must be an integer")
    return value


def _history_casefold(value: str) -> str:
    return value.casefold()


def _encode(payload: Mapping[str, object]) -> str:
    return canonical_json_bytes(payload).decode("utf-8")


def _decode(text: str) -> Mapping[str, object]:
    value: object = json.loads(text)
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyRepositoryError("stored record must be a JSON object")
    return value


def _text_cell(row: sqlite3.Row | tuple[object, ...], index: int) -> str:
    value = row[index]
    if not isinstance(value, str):
        raise StudyRepositoryError("stored database value must be text")
    return value


# Library tables added in migration 2 -> 3 and included in fresh databases.
_LIBRARY_SCHEMA = """
CREATE TABLE library_models (
    model_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    draft_revision_id TEXT REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    name TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX library_models_name ON library_models(name);
CREATE INDEX library_models_study ON library_models(study_id);
CREATE TABLE library_versions (
    version_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL
        REFERENCES library_models(model_id) ON DELETE RESTRICT,
    revision_id TEXT NOT NULL
        REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    name TEXT,
    published_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX library_versions_model
    ON library_versions(model_id, published_at, version_id);
CREATE TRIGGER library_versions_no_update BEFORE UPDATE ON library_versions BEGIN
    SELECT RAISE(ABORT, 'library versions are append-only');
END;
CREATE TRIGGER library_versions_no_delete BEFORE DELETE ON library_versions BEGIN
    SELECT RAISE(ABORT, 'library versions are append-only');
END;
"""

# The complete schema; a new Study database is created from it in one step.
_ANALYSIS_KIND_TRIGGER = """
CREATE TRIGGER analysis_configurations_kind_immutable
BEFORE UPDATE OF kind ON analysis_configurations
WHEN NEW.kind <> OLD.kind
BEGIN
    SELECT RAISE(ABORT, 'analysis configuration kind cannot change');
END;
"""


_SCHEMA = (
    """
CREATE TABLE studies (
    study_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    analysis_kind TEXT NOT NULL CHECK (analysis_kind IN (
        'scenario', 'ensemble', 'montecarlo', 'sensitivity', 'estimation',
        'posterior_predictive'
    )),
    lifecycle_state TEXT NOT NULL DEFAULT 'active' CHECK (lifecycle_state IN (
        'active', 'archived'
    )),
    parent_study_id TEXT,
    derivation_kind TEXT CHECK (derivation_kind IN (
        'branch_from_draft', 'branch_from_run', 'mode_change'
    )),
    payload TEXT NOT NULL
);
CREATE INDEX studies_parent ON studies(parent_study_id);
CREATE TABLE model_revisions (
    revision_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    payload TEXT NOT NULL
);
CREATE TABLE dataset_revisions (
    revision_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    name TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX dataset_revisions_name ON dataset_revisions(name);
CREATE TABLE analysis_configurations (
    configuration_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    model_revision_id TEXT NOT NULL REFERENCES model_revisions(revision_id)
        ON DELETE RESTRICT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN (
        'scenario', 'ensemble', 'montecarlo', 'sensitivity', 'estimation',
        'posterior_predictive'
    )),
    payload TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 1 CHECK (generation > 0)
);
CREATE INDEX analysis_configurations_name ON analysis_configurations(name);
"""
    + _ANALYSIS_KIND_TRIGGER
    + """
CREATE TABLE variants (
    variant_id TEXT PRIMARY KEY,
    configuration_id TEXT NOT NULL REFERENCES analysis_configurations(configuration_id)
        ON DELETE RESTRICT,
    parent_variant_id TEXT REFERENCES variants(variant_id) ON DELETE RESTRICT,
    name TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX variants_name ON variants(name);
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    configuration_id TEXT NOT NULL REFERENCES analysis_configurations(configuration_id)
        ON DELETE RESTRICT,
    state TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX runs_state ON runs(state);
CREATE TABLE artifacts (
    artifact_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    role TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE dependency_edges (
    edge_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    UNIQUE(source_id, target_id, kind)
);
CREATE INDEX dependency_edges_source ON dependency_edges(source_id);
CREATE INDEX dependency_edges_target ON dependency_edges(target_id);
CREATE TABLE entity_tags (
    entity_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    PRIMARY KEY (entity_id, tag)
);
CREATE TABLE run_user_metadata (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    payload TEXT NOT NULL,
    sort_name TEXT NOT NULL DEFAULT ''
);
CREATE TABLE model_user_metadata (
    model_revision_id TEXT PRIMARY KEY
        REFERENCES model_revisions(revision_id) ON DELETE CASCADE,
    payload TEXT NOT NULL
);
CREATE TABLE active_scenario_runs (
    configuration_id TEXT PRIMARY KEY
        REFERENCES analysis_configurations(configuration_id) ON DELETE CASCADE,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT
);
CREATE TABLE active_configurations (
    study_id TEXT PRIMARY KEY REFERENCES studies(study_id) ON DELETE CASCADE,
    configuration_id TEXT NOT NULL
        REFERENCES analysis_configurations(configuration_id) ON DELETE RESTRICT
);
CREATE TABLE run_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    kind TEXT NOT NULL CHECK (kind IN ('baseline', 'registered', 'updated')),
    payload TEXT NOT NULL
);
CREATE INDEX run_events_run_id ON run_events(run_id, event_id);
CREATE TRIGGER run_events_no_update BEFORE UPDATE ON run_events BEGIN
    SELECT RAISE(ABORT, 'Run events are append-only');
END;
CREATE TRIGGER run_events_no_delete BEFORE DELETE ON run_events BEGIN
    SELECT RAISE(ABORT, 'Run events are append-only');
END;
CREATE TRIGGER runs_immutable_submission BEFORE UPDATE ON runs
WHEN NEW.run_id IS NOT OLD.run_id
    OR NEW.study_id IS NOT OLD.study_id
    OR NEW.configuration_id IS NOT OLD.configuration_id
    OR json_extract(NEW.payload, '$.run_id')
        IS NOT json_extract(OLD.payload, '$.run_id')
    OR json_extract(NEW.payload, '$.study_id')
        IS NOT json_extract(OLD.payload, '$.study_id')
    OR json_extract(NEW.payload, '$.configuration_id')
        IS NOT json_extract(OLD.payload, '$.configuration_id')
    OR json_extract(NEW.payload, '$.created_at')
        IS NOT json_extract(OLD.payload, '$.created_at')
    OR json_extract(NEW.payload, '$.request_sha256')
        IS NOT json_extract(OLD.payload, '$.request_sha256')
    OR json_extract(NEW.payload, '$.schema')
        IS NOT json_extract(OLD.payload, '$.schema')
BEGIN
    SELECT RAISE(ABORT, 'Run submission fields are immutable');
END;
CREATE TRIGGER runs_journal_insert AFTER INSERT ON runs BEGIN
    INSERT INTO run_events (run_id, kind, payload)
        VALUES (NEW.run_id, 'registered', NEW.payload);
END;
CREATE TRIGGER runs_journal_update AFTER UPDATE ON runs
WHEN NEW.payload IS NOT OLD.payload BEGIN
    INSERT INTO run_events (run_id, kind, payload)
        VALUES (NEW.run_id, 'updated', NEW.payload);
END;
CREATE TABLE model_identities (
    model_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    payload TEXT NOT NULL
);
CREATE TABLE model_revision_models (
    revision_id TEXT PRIMARY KEY
        REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    model_id TEXT NOT NULL REFERENCES model_identities(model_id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX model_revision_models_model ON model_revision_models(model_id);
CREATE TABLE model_drafts (
    model_id TEXT PRIMARY KEY
        REFERENCES model_identities(model_id) ON DELETE RESTRICT,
    base_revision_id TEXT NOT NULL
        REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    generation INTEGER NOT NULL CHECK (generation > 0),
    payload TEXT NOT NULL
);
CREATE TRIGGER analysis_configuration_generation
AFTER UPDATE OF payload ON analysis_configurations
WHEN NEW.payload IS NOT OLD.payload BEGIN
    UPDATE analysis_configurations SET generation = OLD.generation + 1
        WHERE configuration_id = NEW.configuration_id;
END;
CREATE TRIGGER analysis_variant_insert_generation AFTER INSERT ON variants BEGIN
    UPDATE analysis_configurations SET generation = generation + 1
        WHERE configuration_id = NEW.configuration_id;
END;
CREATE TRIGGER analysis_variant_update_generation AFTER UPDATE ON variants
WHEN NEW.payload IS NOT OLD.payload BEGIN
    UPDATE analysis_configurations SET generation = generation + 1
        WHERE configuration_id IN (NEW.configuration_id, OLD.configuration_id);
END;
CREATE TRIGGER analysis_variant_delete_generation AFTER DELETE ON variants BEGIN
    UPDATE analysis_configurations SET generation = generation + 1
        WHERE configuration_id = OLD.configuration_id;
END;
CREATE TABLE model_run_snapshots (
    revision_id TEXT PRIMARY KEY
        REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    base_revision_id TEXT NOT NULL
        REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    source_sha256 TEXT NOT NULL,
    UNIQUE (base_revision_id, source_sha256)
);
CREATE TABLE model_restore_events (
    event_id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL REFERENCES model_identities(model_id),
    generation INTEGER NOT NULL CHECK (generation > 0),
    target_revision_id TEXT NOT NULL
        REFERENCES model_revisions(revision_id),
    source_revision_id TEXT NOT NULL
        REFERENCES model_revisions(revision_id),
    source_run_id TEXT REFERENCES runs(run_id),
    payload TEXT NOT NULL,
    UNIQUE (model_id, generation)
);
CREATE TRIGGER model_restore_events_no_update
BEFORE UPDATE ON model_restore_events BEGIN
    SELECT RAISE(ABORT, 'model restore events are append-only');
END;
CREATE TRIGGER model_restore_events_no_delete
BEFORE DELETE ON model_restore_events BEGIN
    SELECT RAISE(ABORT, 'model restore events are append-only');
END;
CREATE TABLE analysis_recoveries (
    configuration_id TEXT PRIMARY KEY
        REFERENCES analysis_configurations(configuration_id) ON DELETE RESTRICT,
    base_generation INTEGER NOT NULL CHECK (base_generation > 0),
    generation INTEGER NOT NULL CHECK (generation > 0),
    model_revision_id TEXT
        REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    payload TEXT NOT NULL
);
CREATE TABLE analysis_versions (
    version_id TEXT PRIMARY KEY,
    configuration_id TEXT NOT NULL
        REFERENCES analysis_configurations(configuration_id) ON DELETE RESTRICT,
    model_revision_id TEXT NOT NULL
        REFERENCES model_revisions(revision_id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX analysis_versions_history
    ON analysis_versions(configuration_id, created_at, version_id);
CREATE TABLE analysis_version_metadata (
    version_id TEXT PRIMARY KEY
        REFERENCES analysis_versions(version_id) ON DELETE RESTRICT,
    payload TEXT NOT NULL
);
CREATE TRIGGER analysis_versions_no_update BEFORE UPDATE ON analysis_versions BEGIN
    SELECT RAISE(ABORT, 'analysis versions are append-only');
END;
CREATE TRIGGER analysis_versions_no_delete BEFORE DELETE ON analysis_versions BEGIN
    SELECT RAISE(ABORT, 'analysis versions are append-only');
END;
CREATE TABLE analysis_restore_events (
    event_id TEXT PRIMARY KEY,
    configuration_id TEXT NOT NULL
        REFERENCES analysis_configurations(configuration_id) ON DELETE RESTRICT,
    generation INTEGER NOT NULL CHECK (generation > 0),
    model_revision_id TEXT NOT NULL REFERENCES model_revisions(revision_id),
    source_version_id TEXT REFERENCES analysis_versions(version_id),
    source_run_id TEXT REFERENCES runs(run_id),
    payload TEXT NOT NULL,
    CHECK ((source_version_id IS NULL) != (source_run_id IS NULL)),
    UNIQUE (configuration_id, generation)
);
CREATE TRIGGER analysis_restore_events_no_update
BEFORE UPDATE ON analysis_restore_events BEGIN
    SELECT RAISE(ABORT, 'analysis restores are append-only');
END;
CREATE TRIGGER analysis_restore_events_no_delete
BEFORE DELETE ON analysis_restore_events BEGIN
    SELECT RAISE(ABORT, 'analysis restores are append-only');
END;
CREATE TABLE scenario_restore_events (
    event_id TEXT PRIMARY KEY,
    configuration_id TEXT NOT NULL
        REFERENCES analysis_configurations(configuration_id) ON DELETE RESTRICT,
    generation INTEGER NOT NULL CHECK (generation > 0),
    model_event_id TEXT NOT NULL UNIQUE
        REFERENCES model_restore_events(event_id) ON DELETE RESTRICT,
    analysis_event_id TEXT NOT NULL UNIQUE
        REFERENCES analysis_restore_events(event_id) ON DELETE RESTRICT,
    payload TEXT NOT NULL,
    UNIQUE(configuration_id, generation)
);
CREATE TRIGGER scenario_restore_events_no_update
BEFORE UPDATE ON scenario_restore_events BEGIN
    SELECT RAISE(ABORT, 'combined restores are append-only');
END;
CREATE TRIGGER scenario_restore_events_no_delete
BEFORE DELETE ON scenario_restore_events BEGIN
    SELECT RAISE(ABORT, 'combined restores are append-only');
END;
CREATE TABLE run_derivations (
    derivation_id TEXT PRIMARY KEY,
    source_run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    target_run_id TEXT UNIQUE REFERENCES runs(run_id) ON DELETE RESTRICT,
    target_configuration_id TEXT UNIQUE
        REFERENCES analysis_configurations(configuration_id) ON DELETE RESTRICT,
    target_version_id TEXT UNIQUE
        REFERENCES analysis_versions(version_id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    CHECK ((target_run_id IS NOT NULL AND target_configuration_id IS NULL
            AND target_version_id IS NULL)
        OR (target_run_id IS NULL AND target_configuration_id IS NOT NULL
            AND target_version_id IS NOT NULL))
);
CREATE INDEX run_derivations_history
    ON run_derivations (source_run_id, created_at, derivation_id);
CREATE TRIGGER run_derivations_no_update BEFORE UPDATE ON run_derivations BEGIN
    SELECT RAISE(ABORT, 'Run derivations are append-only');
END;
CREATE TRIGGER run_derivations_no_delete BEFORE DELETE ON run_derivations BEGIN
    SELECT RAISE(ABORT, 'Run derivations are append-only');
END;
CREATE INDEX runs_history ON runs (json_extract(payload, '$.created_at'), run_id);
CREATE INDEX runs_analysis_history
    ON runs (configuration_id, json_extract(payload, '$.created_at'), run_id);
CREATE INDEX runs_state_history
    ON runs (state, json_extract(payload, '$.created_at'), run_id);
CREATE INDEX artifacts_run ON artifacts(run_id);
CREATE INDEX model_revision_history
    ON model_revision_models(model_id, created_at, revision_id);
CREATE TABLE saved_comparisons (
    comparison_id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(study_id) ON DELETE RESTRICT,
    kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX saved_comparisons_recent
    ON saved_comparisons(kind, created_at, comparison_id);
CREATE TABLE comparison_revisions (
    revision_id TEXT PRIMARY KEY,
    comparison_id TEXT NOT NULL
        REFERENCES saved_comparisons(comparison_id) ON DELETE RESTRICT,
    baseline_run_id TEXT NOT NULL
        REFERENCES runs(run_id) ON DELETE RESTRICT,
    baseline_artifact_id TEXT NOT NULL
        REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    variant_run_id TEXT NOT NULL
        REFERENCES runs(run_id) ON DELETE RESTRICT,
    variant_artifact_id TEXT NOT NULL
        REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    parent_revision_id TEXT UNIQUE
        REFERENCES comparison_revisions(revision_id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    CHECK (baseline_run_id <> variant_run_id)
);
CREATE UNIQUE INDEX comparison_revisions_root
    ON comparison_revisions(comparison_id)
    WHERE parent_revision_id IS NULL;
CREATE INDEX comparison_revisions_history
    ON comparison_revisions(comparison_id, created_at, revision_id);
CREATE INDEX comparison_revisions_recent
    ON comparison_revisions(created_at, revision_id);
CREATE TRIGGER comparison_revisions_no_update
BEFORE UPDATE ON comparison_revisions BEGIN
    SELECT RAISE(ABORT, 'comparison revisions are append-only');
END;
CREATE TRIGGER comparison_revisions_no_delete
BEFORE DELETE ON comparison_revisions BEGIN
    SELECT RAISE(ABORT, 'comparison revisions are append-only');
END;
CREATE TRIGGER saved_comparisons_no_delete BEFORE DELETE ON saved_comparisons BEGIN
    SELECT RAISE(ABORT, 'saved comparisons cannot be deleted');
END;
CREATE TRIGGER saved_comparisons_fixed_identity
BEFORE UPDATE OF comparison_id, study_id, kind, created_at ON saved_comparisons BEGIN
    SELECT RAISE(ABORT, 'saved comparison identity is immutable');
END;
CREATE INDEX run_user_metadata_name_order ON run_user_metadata(sort_name, run_id);
CREATE TABLE run_facts (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    model_id TEXT NOT NULL REFERENCES model_identities(model_id) ON DELETE RESTRICT,
    seed INTEGER,
    indexed_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX run_facts_model ON run_facts(model_id, run_id);
CREATE INDEX run_facts_seed ON run_facts(seed, run_id);
CREATE TABLE run_quantities (
    run_id TEXT NOT NULL REFERENCES run_facts(run_id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    name TEXT NOT NULL,
    PRIMARY KEY (run_id, role, name)
);
CREATE INDEX run_quantities_name ON run_quantities(name, run_id);
"""
)
_SCHEMA += _LIBRARY_SCHEMA


__all__ = [
    "APPLICATION_ID",
    "BOOKMARK_TAG",
    "DATABASE_NAME",
    "MANIFEST_NAME",
    "MAX_TAG_LENGTH",
    "MIGRATION_VERSION",
    "DraftConflictError",
    "HistoryOrder",
    "RunEvent",
    "RunEventKind",
    "RunFactFilter",
    "StudyRepository",
    "StudyRepositoryError",
    "history_sort_key",
    "normalize_tags",
]
