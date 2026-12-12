"""Portable saved plot and table specifications pinned to immutable evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from uuid import UUID, uuid4

from kinedym.run_detail import IntegrityState, RunDetailService
from kinedym.study_documents import StudyDocumentService
from kinedym.study_models import StudyModelError

SAVED_VIEW_SCHEMA = "kinedym.saved-view/v1"


class SavedViewKind(StrEnum):
    PLOT = "plot"
    TABLE = "table"


SavedOptionValue = str | int | float | bool


@dataclass(frozen=True, slots=True)
class SavedViewSource:
    run_id: str
    artifact_id: str

    def __post_init__(self) -> None:
        _uuid(self.run_id, "saved view Run ID")
        _uuid(self.artifact_id, "saved view artifact ID")

    def to_json(self) -> dict[str, object]:
        return {"run_id": self.run_id, "artifact_id": self.artifact_id}

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> SavedViewSource:
        _fields(payload, {"run_id", "artifact_id"}, "saved view source")
        return cls(
            _text(payload, "run_id", "saved view source"),
            _text(payload, "artifact_id", "saved view source"),
        )


@dataclass(frozen=True, slots=True)
class SavedViewOption:
    name: str
    value: SavedOptionValue

    def __post_init__(self) -> None:
        if not self.name:
            raise StudyModelError("saved view option name must be non-empty")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise StudyModelError("saved view option value must be finite")

    def to_json(self) -> dict[str, object]:
        return {"name": self.name, "value": self.value}

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> SavedViewOption:
        _fields(payload, {"name", "value"}, "saved view option")
        value = payload.get("value")
        if not isinstance(value, str | int | float | bool):
            raise StudyModelError("saved view option value has unsupported type")
        return cls(_text(payload, "name", "saved view option"), value)


@dataclass(frozen=True, slots=True)
class SavedViewSpec:
    view_id: str
    title: str
    kind: SavedViewKind
    renderer: str
    sources: tuple[SavedViewSource, ...]
    transformation: str
    transformation_version: str
    options: tuple[SavedViewOption, ...] = ()
    schema: str = SAVED_VIEW_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SAVED_VIEW_SCHEMA:
            raise StudyModelError(f"unsupported saved view schema {self.schema!r}")
        _uuid(self.view_id, "saved view ID")
        for value, name in (
            (self.title, "title"),
            (self.renderer, "renderer"),
            (self.transformation, "transformation"),
            (self.transformation_version, "transformation version"),
        ):
            if not value:
                raise StudyModelError(f"saved view {name} must be non-empty")
        if not self.sources:
            raise StudyModelError("saved view requires at least one source")
        source_ids = [(item.run_id, item.artifact_id) for item in self.sources]
        if len(source_ids) != len(set(source_ids)):
            raise StudyModelError("saved view sources must be unique")
        option_names = [item.name for item in self.options]
        if len(option_names) != len(set(option_names)):
            raise StudyModelError("saved view option names must be unique")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "view_id": self.view_id,
            "title": self.title,
            "kind": self.kind.value,
            "renderer": self.renderer,
            "sources": [item.to_json() for item in self.sources],
            "transformation": self.transformation,
            "transformation_version": self.transformation_version,
            "options": [item.to_json() for item in self.options],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> SavedViewSpec:
        _fields(
            payload,
            {
                "schema",
                "view_id",
                "title",
                "kind",
                "renderer",
                "sources",
                "transformation",
                "transformation_version",
                "options",
            },
            "saved view",
        )
        if payload.get("schema") != SAVED_VIEW_SCHEMA:
            raise StudyModelError("unsupported saved view schema")
        try:
            kind = SavedViewKind(_text(payload, "kind", "saved view"))
        except ValueError as error:
            raise StudyModelError("unsupported saved view kind") from error
        return cls(
            _text(payload, "view_id", "saved view"),
            _text(payload, "title", "saved view"),
            kind,
            _text(payload, "renderer", "saved view"),
            tuple(
                SavedViewSource.from_json(_mapping(item, "saved view source"))
                for item in _array(payload, "sources", "saved view")
            ),
            _text(payload, "transformation", "saved view"),
            _text(payload, "transformation_version", "saved view"),
            tuple(
                SavedViewOption.from_json(_mapping(item, "saved view option"))
                for item in _array(payload, "options", "saved view")
            ),
            _text(payload, "schema", "saved view"),
        )


class SavedViewService:
    """Persist immutable specifications after verifying every source artifact."""

    def create(
        self,
        study_root: str | Path,
        *,
        title: str,
        kind: SavedViewKind,
        renderer: str,
        sources: tuple[SavedViewSource, ...],
        transformation: str,
        transformation_version: str,
        options: tuple[SavedViewOption, ...] = (),
        view_id: str | None = None,
    ) -> SavedViewSpec:
        specification = SavedViewSpec(
            str(uuid4()) if view_id is None else view_id,
            title,
            kind,
            renderer,
            sources,
            transformation,
            transformation_version,
            options,
        )
        self._verify_sources(study_root, specification)
        path = _view_path(study_root, specification.view_id)
        relative = path.relative_to(Path(study_root).resolve()).as_posix()
        StudyDocumentService().publish_json(
            study_root, relative, specification.to_json()
        )
        return specification

    def load(self, study_root: str | Path, view_id: str) -> SavedViewSpec:
        path = _view_path(study_root, view_id)
        relative = path.relative_to(Path(study_root).resolve()).as_posix()
        document = StudyDocumentService().load_json(study_root, relative)
        specification = SavedViewSpec.from_json(document.payload)
        if specification.view_id != view_id:
            raise StudyModelError("saved view file belongs to another view")
        self._verify_sources(study_root, specification)
        return specification

    def list(self, study_root: str | Path) -> tuple[SavedViewSpec, ...]:
        documents = StudyDocumentService().list_json(study_root, "reports/views")
        specifications = tuple(
            self.load(study_root, Path(document.relative_path).stem)
            for document in documents
        )
        view_ids = [specification.view_id for specification in specifications]
        if len(view_ids) != len(set(view_ids)):
            raise StudyModelError("saved view catalog contains duplicate IDs")
        return specifications

    def sha256(self, study_root: str | Path, view_id: str) -> str:
        self.load(study_root, view_id)
        path = _view_path(study_root, view_id)
        relative = path.relative_to(Path(study_root).resolve()).as_posix()
        return StudyDocumentService().load_json(study_root, relative).sha256

    @staticmethod
    def _verify_sources(study_root: str | Path, specification: SavedViewSpec) -> None:
        service = RunDetailService()
        for source in specification.sources:
            detail = service.load(study_root, source.run_id)
            if detail.integrity is not IntegrityState.VERIFIED:
                raise StudyModelError(
                    f"saved view source Run {source.run_id} is not verified"
                )
            matches = tuple(
                item
                for item in detail.artifacts
                if item.integrity is IntegrityState.VERIFIED
                and item.artifact.artifact_id == source.artifact_id
            )
            if len(matches) != 1:
                raise StudyModelError(
                    f"artifact {source.artifact_id} is not owned by source Run "
                    f"{source.run_id}"
                )


def _view_path(study_root: str | Path, view_id: str) -> Path:
    _uuid(view_id, "saved view ID")
    return Path(study_root).resolve() / "reports" / "views" / f"{view_id}.json"


def _uuid(value: str, context: str) -> None:
    try:
        UUID(value)
    except ValueError as error:
        raise StudyModelError(f"{context} must be a UUID") from error


def _fields(payload: Mapping[str, object], expected: set[str], context: str) -> None:
    if set(payload) != expected:
        raise StudyModelError(f"{context} fields are malformed")


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise StudyModelError(f"{context} must be an object")
    return value


def _array(payload: Mapping[str, object], key: str, context: str) -> Sequence[object]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"{context} {key} must be an array")
    return value


def _text(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise StudyModelError(f"{context} {key} must be non-empty text")
    return value
