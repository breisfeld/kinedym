"""Restore preview widgets and typed background requests for the Workbench."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from enum import StrEnum

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from kinedym.model_editor import ModelEditorService
from kinedym.model_restore import (
    ModelRestorePreview,
    ModelRestoreResult,
    ModelRestoreService,
)
from kinedym.study_models import ModelRevision


class RestoreChoice(StrEnum):
    CANCEL = "cancel"
    REPLACE = "replace"
    SAVE = "save"


class ModelRestoreDialog(QDialog):
    """Review the exact change before choosing how to protect current edits."""

    def __init__(
        self,
        preview: ModelRestorePreview,
        source_name: str,
        target_name: str,
        dirty: bool,
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self.choice = RestoreChoice.CANCEL
        self.setWindowTitle("Restore model source as draft")
        self.setAccessibleName("Preview historical model restoration")
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        label = QLabel(f"Copy source from {source_name} into {target_name}'s draft.")
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        layout.addWidget(label)
        if dirty:
            protection = QLabel(
                "Save Current Version keeps your present work as a saved revision "
                "before restoring the historical source."
            )
            protection.setWordWrap(True)
            layout.addWidget(protection)
        self.diff = QTextBrowser()
        self.diff.setAccessibleName("Model restore source diff")
        self.diff.setPlainText(preview.source_diff or "The model source is unchanged.")
        layout.addWidget(self.diff)
        diagnostics = "\n".join(
            f"{item.severity.upper()} {item.code}: {item.message}"
            for item in preview.validation.diagnostics
        )
        self.diagnostics = QTextBrowser()
        self.diagnostics.setAccessibleName("Historical model validation diagnostics")
        self.diagnostics.setPlainText(
            diagnostics or "The historical source passes model validation."
        )
        layout.addWidget(self.diagnostics)
        if not preview.validation.valid:
            warning = QLabel("This source needs corrections before it can run.")
            layout.addWidget(warning)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.replace_button = buttons.addButton(
            "Replace Draft" if dirty else "Use as Draft",
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.replace_button.clicked.connect(lambda: self._choose(RestoreChoice.REPLACE))
        self.save_button = buttons.addButton(
            "Save Current Version", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.save_button.setVisible(dirty)
        self.save_button.clicked.connect(lambda: self._choose(RestoreChoice.SAVE))
        cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel is not None:
            cancel.setDefault(True)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _choose(self, choice: RestoreChoice) -> None:
        self.choice = choice
        self.accept()


class ModelRestoreJob(QObject):
    """Run verification, milestone saves and atomic apply outside the Qt thread."""

    finished = Signal()

    def __init__(
        self,
        root: str,
        source_id: str,
        source_is_run: bool,
        source_name: str,
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self.root = root
        self.source_id = source_id
        self.source_is_run = source_is_run
        self.source_name = source_name
        self.approved_preview: ModelRestorePreview | None = None
        self.saved_current = False
        self.value: ModelRestorePreview | ModelRestoreResult | ModelRevision | None = (
            None
        )
        self.error: str | None = None
        self._future: (
            Future[ModelRestorePreview]
            | Future[ModelRestoreResult]
            | Future[ModelRevision]
            | None
        ) = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="model-restore"
        )
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)
        self._service = ModelRestoreService()

    def preview(self, target_revision_id: str) -> None:
        self._require_idle()
        method = (
            self._service.preview_run
            if self.source_is_run
            else self._service.preview_revision
        )
        self._future = self._executor.submit(
            method, self.root, self.source_id, target_revision_id
        )
        self._poll.start()

    def apply(self, preview: ModelRestorePreview) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            self._service.apply, self.root, preview, replace_current=True
        )
        self._poll.start()

    def save_current(self, preview: ModelRestorePreview, filename: str) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            ModelEditorService().save_revision,
            self.root,
            filename,
            preview.current_text,
            preview.target_revision_id,
            expected_draft_generation=preview.expected_generation,
        )
        self._poll.start()

    def _require_idle(self) -> None:
        if self._future is not None:
            raise RuntimeError("A model restore request is already pending.")
        self.value = None
        self.error = None

    def _observe(self) -> None:
        future = self._future
        if future is None or not future.done():
            return
        self._future = None
        self._poll.stop()
        try:
            self.value = future.result()
        except Exception as error:
            self.error = str(error)
        self.finished.emit()

    def close(self) -> None:
        self._poll.stop()
        self._executor.shutdown(wait=False)
