"""Portable report specifications composed from immutable saved views."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from uuid import UUID, uuid4

from kinedym.gui.saved_views import SavedViewService
from kinedym.study_documents import StudyDocumentService
from kinedym.study_models import StudyModelError

REPORT_SPEC_SCHEMA = "kinedym.report-spec/v1"


class ReportBlockKind(StrEnum):
    TEXT = "text"
    VIEW = "view"


@dataclass(frozen=True, slots=True)
class ReportViewReference:
    view_id: str
    specification_sha256: str

    def __post_init__(self) -> None:
        _uuid(self.view_id, "report view ID")
        if len(self.specification_sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in self.specification_sha256
        ):
            raise StudyModelError("report view specification hash must be SHA-256")

    def to_json(self) -> dict[str, object]:
        return {
            "view_id": self.view_id,
            "specification_sha256": self.specification_sha256,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ReportViewReference:
        _fields(
            payload,
            {"view_id", "specification_sha256"},
            "report view reference",
        )
        return cls(
            _text(payload, "view_id", "report view reference"),
            _text(payload, "specification_sha256", "report view reference"),
        )


@dataclass(frozen=True, slots=True)
class ReportBlock:
    kind: ReportBlockKind
    title: str
    body: str
    view: ReportViewReference | None = None

    def __post_init__(self) -> None:
        if not self.title:
            raise StudyModelError("report block title must be non-empty")
        if self.kind is ReportBlockKind.TEXT:
            if not self.body:
                raise StudyModelError("report text block body must be non-empty")
            if self.view is not None:
                raise StudyModelError("report text block cannot reference a view")
        elif self.view is None:
            raise StudyModelError("report view block requires a view reference")

    def to_json(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "title": self.title,
            "body": self.body,
            "view": None if self.view is None else self.view.to_json(),
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ReportBlock:
        _fields(payload, {"kind", "title", "body", "view"}, "report block")
        try:
            kind = ReportBlockKind(_text(payload, "kind", "report block"))
        except ValueError as error:
            raise StudyModelError("unsupported report block kind") from error
        view_value = payload.get("view")
        view = (
            None
            if view_value is None
            else ReportViewReference.from_json(
                _mapping(view_value, "report view reference")
            )
        )
        return cls(
            kind,
            _text(payload, "title", "report block"),
            _string(payload, "body", "report block"),
            view,
        )


@dataclass(frozen=True, slots=True)
class ReportSpec:
    report_id: str
    title: str
    notes: str
    blocks: tuple[ReportBlock, ...]
    schema: str = REPORT_SPEC_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != REPORT_SPEC_SCHEMA:
            raise StudyModelError(f"unsupported report schema {self.schema!r}")
        _uuid(self.report_id, "report ID")
        if not self.title:
            raise StudyModelError("report title must be non-empty")
        if not self.blocks:
            raise StudyModelError("report requires at least one block")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "report_id": self.report_id,
            "title": self.title,
            "notes": self.notes,
            "blocks": [block.to_json() for block in self.blocks],
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ReportSpec:
        _fields(
            payload,
            {"schema", "report_id", "title", "notes", "blocks"},
            "report",
        )
        if payload.get("schema") != REPORT_SPEC_SCHEMA:
            raise StudyModelError("unsupported report schema")
        return cls(
            _text(payload, "report_id", "report"),
            _text(payload, "title", "report"),
            _string(payload, "notes", "report"),
            tuple(
                ReportBlock.from_json(_mapping(item, "report block"))
                for item in _array(payload, "blocks", "report")
            ),
            _text(payload, "schema", "report"),
        )


class ReportSpecService:
    """Create and reopen immutable reports after validating pinned views."""

    def view_reference(
        self, study_root: str | Path, view_id: str
    ) -> ReportViewReference:
        view = SavedViewService().load(study_root, view_id)
        return ReportViewReference(
            view.view_id, SavedViewService().sha256(study_root, view.view_id)
        )

    def create(
        self,
        study_root: str | Path,
        *,
        title: str,
        notes: str,
        blocks: tuple[ReportBlock, ...],
        report_id: str | None = None,
    ) -> ReportSpec:
        specification = ReportSpec(
            str(uuid4()) if report_id is None else report_id,
            title,
            notes,
            blocks,
        )
        self._verify_views(study_root, specification)
        path = _report_path(study_root, specification.report_id)
        relative = path.relative_to(Path(study_root).resolve()).as_posix()
        StudyDocumentService().publish_json(
            study_root, relative, specification.to_json()
        )
        return specification

    def load(self, study_root: str | Path, report_id: str) -> ReportSpec:
        path = _report_path(study_root, report_id)
        relative = path.relative_to(Path(study_root).resolve()).as_posix()
        document = StudyDocumentService().load_json(study_root, relative)
        specification = ReportSpec.from_json(document.payload)
        if specification.report_id != report_id:
            raise StudyModelError("report file belongs to another report")
        self._verify_views(study_root, specification)
        return specification

    def sha256(self, study_root: str | Path, report_id: str) -> str:
        self.load(study_root, report_id)
        path = _report_path(study_root, report_id)
        relative = path.relative_to(Path(study_root).resolve()).as_posix()
        return StudyDocumentService().load_json(study_root, relative).sha256

    @staticmethod
    def _verify_views(study_root: str | Path, specification: ReportSpec) -> None:
        service = SavedViewService()
        for block in specification.blocks:
            if block.view is None:
                continue
            if (
                service.sha256(study_root, block.view.view_id)
                != block.view.specification_sha256
            ):
                raise StudyModelError(
                    f"saved view {block.view.view_id} does not match report hash"
                )


def _report_path(study_root: str | Path, report_id: str) -> Path:
    _uuid(report_id, "report ID")
    return Path(study_root).resolve() / "reports" / report_id / "report.json"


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
    value = _string(payload, key, context)
    if not value:
        raise StudyModelError(f"{context} {key} must be non-empty text")
    return value


def _string(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise StudyModelError(f"{context} {key} must be text")
    return value
