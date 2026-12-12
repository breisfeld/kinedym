"""Nonblocking recovery writes for the existing Workbench model editor."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from kinedym.model_editor import ModelEditorService
from kinedym.study_models import ModelDraft


class ModelDraftAutosave(QObject):
    """Serialize immutable requests off-thread and observe results on the Qt thread."""

    failed = Signal(str)
    settled = Signal()

    def __init__(
        self,
        root: str | Path,
        revision_id: str,
        source_text: str,
        draft: ModelDraft | None,
        service: ModelEditorService,
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self._root = Path(root)
        self._revision_id = revision_id
        self._source_text = source_text
        self._service = service
        self._generation = 0 if draft is None else draft.generation
        self._desired_text = None if draft is None else draft.text
        self._has_recovery = self._desired_text is not None
        self._dirty = False
        self._blocked = False
        self._closed = False
        self._paused = False
        self._synchronizing = False
        self._future: Future[ModelDraft] | None = None
        self._requested: tuple[str, str | None] | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="model-draft"
        )
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(750)
        self._debounce.timeout.connect(self.flush)
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def source_text(self) -> str:
        return self._source_text

    def synchronize(self) -> None:
        """Finish pending writes, then pause and notify on the GUI thread."""
        if self._blocked or self._closed or self._paused:
            raise RuntimeError("Recovery autosave is unavailable; reopen the editor.")
        self._synchronizing = True
        self.flush()
        QTimer.singleShot(0, self._settle)

    def _settle(self) -> None:
        if (
            self._synchronizing
            and not self._closed
            and not self._blocked
            and self._future is None
            and not self._dirty
        ):
            self._synchronizing = False
            self._paused = True
            self.settled.emit()

    def resume(self) -> None:
        self._synchronizing = False
        self._paused = False
        self.flush()

    def accept_restored_draft(self, draft: ModelDraft) -> None:
        """Adopt only the generation committed by this editor's restore."""
        self._require_paused()
        if (
            draft.base_revision_id != self._revision_id
            or draft.generation != self._generation + 1
        ):
            raise RuntimeError(
                "Restored draft does not match this editor's generation."
            )
        self._generation = draft.generation
        self._desired_text = draft.text
        self._has_recovery = draft.text is not None
        self._dirty = False

    def accept_saved_version(
        self, revision_id: str, text: str, generation: int
    ) -> None:
        self._require_paused()
        if generation != self._generation + 1:
            raise RuntimeError("Saved version does not match this editor's generation.")
        self._revision_id = revision_id
        self._source_text = text
        self._generation = generation
        self._desired_text = None
        self._has_recovery = False
        self._dirty = False

    def _require_paused(self) -> None:
        if (
            not self._paused
            or self._future is not None
            or self._closed
            or self._blocked
        ):
            raise RuntimeError("Recovery writes must be settled before restoration.")

    def text_changed(self, text: str) -> None:
        if self._closed:
            return
        desired = None if text == self._source_text else text
        if desired == self._desired_text:
            return
        self._desired_text = desired
        self._dirty = True
        if not self._blocked and not self._paused:
            self._debounce.start()

    def version_saved(self, revision_id: str, text: str) -> None:
        """Queue a token-checked recovery clear after any in-flight autosave."""
        self._revision_id = revision_id
        self._source_text = text
        self._desired_text = None
        self._dirty = True
        self.flush()

    def flush(self) -> None:
        """Submit immediately without waiting for the write or touching any widget."""
        self._debounce.stop()
        if (
            self._closed
            or self._blocked
            or self._paused
            or not self._dirty
            or self._future is not None
        ):
            return
        self._requested = (self._revision_id, self._desired_text)
        self._future = self._executor.submit(
            self._service.save_draft,
            self._root,
            self._revision_id,
            self._desired_text,
            expected_generation=self._generation,
        )
        self._poll.start()

    def _observe(self) -> None:
        future = self._future
        if future is None or not future.done():
            return
        self._future = None
        self._poll.stop()
        try:
            draft = future.result()
        except Exception as error:
            # Never retry a stale token or silently replace another client's draft.
            self._blocked = True
            self.failed.emit(
                f"Recovery autosave stopped: {error}. Your editor is unchanged."
            )
            return
        self._generation = draft.generation
        self._has_recovery = draft.text is not None
        self._dirty = self._requested != (self._revision_id, self._desired_text)
        if self._dirty:
            self.flush()
        self._settle()

    def close(self, *, discard: bool) -> Future[ModelDraft] | None:
        """Finish queued writes in order; an explicit discard cannot resurrect edits."""
        if self._closed:
            return None
        self._closed = True
        self._debounce.stop()
        self._poll.stop()
        result: Future[ModelDraft] | None = None
        if not self._blocked and (
            self._dirty or self._future is not None or (discard and self._has_recovery)
        ):
            # The final task follows the in-flight task on the same single writer.
            # It uses that task's token, never a freshly loaded token from a peer.
            result = self._executor.submit(
                _finish,
                self._service,
                self._root,
                self._revision_id,
                None if discard else self._desired_text,
                self._generation,
                self._future,
            )
        self._executor.shutdown(wait=False)
        return result


def _finish(
    service: ModelEditorService,
    root: Path,
    revision_id: str,
    text: str | None,
    generation: int,
    previous: Future[ModelDraft] | None,
) -> ModelDraft:
    if previous is not None:
        generation = previous.result().generation
    return service.save_draft(root, revision_id, text, expected_generation=generation)
