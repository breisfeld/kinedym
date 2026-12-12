"""Framework-neutral report composer state and commands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kinedym.gui.report_specs import (
    ReportBlock,
    ReportBlockKind,
    ReportSpec,
    ReportSpecService,
)
from kinedym.gui.saved_views import SavedViewService, SavedViewSpec
from kinedym.study_models import StudyModelError


@dataclass(frozen=True, slots=True)
class ReportComposerSnapshot:
    available_views: tuple[SavedViewSpec, ...]
    blocks: tuple[ReportBlock, ...]


class ReportComposerModel:
    """Manage ordered report blocks while keeping persistence immutable."""

    def __init__(self, study_root: str | Path) -> None:
        self.study_root = Path(study_root).resolve()
        self._available_views = SavedViewService().list(self.study_root)
        self._blocks: list[ReportBlock] = []

    @property
    def snapshot(self) -> ReportComposerSnapshot:
        return ReportComposerSnapshot(self._available_views, tuple(self._blocks))

    def refresh_views(self) -> ReportComposerSnapshot:
        self._available_views = SavedViewService().list(self.study_root)
        return self.snapshot

    def add_text(self, title: str, body: str) -> ReportComposerSnapshot:
        self._blocks.append(ReportBlock(ReportBlockKind.TEXT, title, body))
        return self.snapshot

    def add_view(
        self, view_id: str, *, title: str | None = None, caption: str = ""
    ) -> ReportComposerSnapshot:
        matches = tuple(
            view for view in self._available_views if view.view_id == view_id
        )
        if len(matches) != 1:
            raise StudyModelError(
                f"saved view is not in the composer catalog: {view_id}"
            )
        view = matches[0]
        reference = ReportSpecService().view_reference(self.study_root, view.view_id)
        self._blocks.append(
            ReportBlock(
                ReportBlockKind.VIEW,
                view.title if title is None else title,
                caption,
                reference,
            )
        )
        return self.snapshot

    def remove(self, index: int) -> ReportComposerSnapshot:
        self._require_index(index)
        del self._blocks[index]
        return self.snapshot

    def move(self, index: int, destination: int) -> ReportComposerSnapshot:
        self._require_index(index)
        self._require_index(destination)
        block = self._blocks.pop(index)
        self._blocks.insert(destination, block)
        return self.snapshot

    def create_report(self, *, title: str, notes: str) -> ReportSpec:
        return ReportSpecService().create(
            self.study_root,
            title=title,
            notes=notes,
            blocks=tuple(self._blocks),
        )

    def _require_index(self, index: int) -> None:
        if not 0 <= index < len(self._blocks):
            raise StudyModelError(f"report block index is out of range: {index}")
