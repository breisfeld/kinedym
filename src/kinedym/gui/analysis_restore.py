"""Settings restore review and background requests for the existing Workbench."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from kinedym.analysis_editor import AnalysisEditorService
from kinedym.analysis_restore import (
    AnalysisRestorePreview,
    AnalysisRestoreResult,
    AnalysisRestoreService,
)
from kinedym.gui.model_restore import RestoreChoice
from kinedym.model_restore import ModelRestorePreview
from kinedym.study_models import AnalysisVersion


class AnalysisRestoreDialog(QDialog):
    """Use the model restore's Save / Replace / Cancel review flow for settings."""

    def __init__(
        self,
        preview: AnalysisRestorePreview,
        source_name: str,
        dirty: bool,
        parent: QWidget,
        *,
        model: ModelRestorePreview | None = None,
    ) -> None:
        super().__init__(parent)
        self.choice = RestoreChoice.CANCEL
        self.setWindowTitle("Restore scenario settings as draft")
        self.setAccessibleName("Preview historical settings restoration")
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        label = QLabel(
            f"Copy settings from {source_name} into {preview.configuration.name}'s "
            "draft. The target keeps its current model binding. Validation uses "
            "the open model buffer, or the saved model when its editor is closed."
        )
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        layout.addWidget(label)
        self.model_diff: QTextBrowser | None = None
        if model is not None:
            self.setWindowTitle("Restore model and scenario settings as drafts")
            label.setText(
                f"Copy model source and settings from {source_name} into "
                f"{preview.configuration.name}'s drafts. Both drafts are applied "
                "together. The target keeps its saved model binding. Validation "
                "uses the historical source and settings."
            )
            self.model_diff = QTextBrowser()
            self.model_diff.setAccessibleName("Combined restore model source diff")
            self.model_diff.setPlainText(
                model.source_diff or "The source is unchanged."
            )
            layout.addWidget(self.model_diff)
        self.diff = QTextBrowser()
        self.diff.setAccessibleName("Settings restore diff")
        self.diff.setPlainText(preview.settings_diff or "The settings are unchanged.")
        layout.addWidget(self.diff)
        self.diagnostics = QTextBrowser()
        self.diagnostics.setAccessibleName("Mixed settings validation diagnostics")
        self.diagnostics.setPlainText(
            preview.validation_error
            or "These settings pass validation with the target model."
        )
        if model is not None and model.validation.diagnostics:
            source_diagnostics = "\n".join(
                f"{item.severity.upper()} {item.code}: {item.message}"
                for item in model.validation.diagnostics
            )
            self.diagnostics.setPlainText(
                source_diagnostics + "\n\n" + self.diagnostics.toPlainText()
            )
        layout.addWidget(self.diagnostics)
        if preview.validation_error:
            warning = QLabel("This draft needs corrections before it can run.")
            layout.addWidget(warning)
        if dirty:
            protection = QLabel(
                "Save Current Version preserves the current settings as a named "
                "version referencing the saved model revision before replacement."
            )
            protection.setWordWrap(True)
            if model is not None:
                protection.setText(
                    "Save Current Version preserves your current model source and "
                    "settings as an immutable pair before replacing both drafts."
                )
            layout.addWidget(protection)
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


class AnalysisRestoreJob(QObject):
    """Keep file verification and compiler work off the Qt thread."""

    finished = Signal()

    def __init__(
        self,
        root: str,
        configuration_id: str,
        source_id: str,
        source_is_run: bool,
        source_name: str,
        source_text: str | None,
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self.root = root
        self.configuration_id = configuration_id
        self.source_id = source_id
        self.source_is_run = source_is_run
        self.source_name = source_name
        self.source_text = source_text
        self.approved_preview: AnalysisRestorePreview | None = None
        self.saved_current = False
        self.value: (
            AnalysisRestorePreview | AnalysisRestoreResult | AnalysisVersion | None
        ) = None
        self.error: str | None = None
        self._future: (
            Future[AnalysisRestorePreview]
            | Future[AnalysisRestoreResult]
            | Future[AnalysisVersion]
            | None
        ) = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="settings-restore"
        )
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)
        self._service = AnalysisRestoreService()

    def preview(self) -> None:
        self._require_idle()
        method = (
            self._service.preview_run
            if self.source_is_run
            else self._service.preview_version
        )
        self._future = self._executor.submit(
            method,
            self.root,
            self.source_id,
            self.configuration_id,
            source_text=self.source_text,
        )
        self._poll.start()

    def apply(self, preview: AnalysisRestorePreview) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            self._service.apply, self.root, preview, replace_current=True
        )
        self._poll.start()

    def save_current(self, preview: AnalysisRestorePreview) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            AnalysisEditorService().create_version,
            self.root,
            self.configuration_id,
            f"Before restoring {self.source_name}",
            expected_generation=preview.configuration_generation,
            run_overrides=preview.current_values,
        )
        self._poll.start()

    def _require_idle(self) -> None:
        if self._future is not None:
            raise RuntimeError("A settings restore request is already pending.")
        self.error = None
        self.value = None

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
