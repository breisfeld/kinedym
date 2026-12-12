"""Edit estimation settings and review the validated source diff."""

from collections.abc import Callable
from difflib import unified_diff

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from kinedym.estimation_analysis import EstimationAnalysisPreview
from kinedym.estimation_preflight import EstimationPreflight
from kinedym.estimation_settings_edit import EstimationSettingsEdit
from kinedym.gui.background_task import BackgroundTask
from kinedym.gui.effective_settings import setting_label
from kinedym.presentation import quantity_label
from kinedym.task_settings_edit import SettingsSourceEdit

type Inspection = tuple[EstimationAnalysisPreview, EstimationPreflight]
type SettingsField = QLineEdit | QPlainTextEdit


class EstimationSettingsDialog(QDialog):
    def __init__(
        self,
        draft: EstimationSettingsEdit,
        solver: str,
        time_unit: str | None,
        inspect: Callable[[str], Inspection],
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit scientific settings")
        self.resize(710, 600)
        self._draft = draft
        self._inspect = inspect
        self._job: BackgroundTask[Inspection] | None = None
        self.edits: tuple[SettingsSourceEdit, ...] = ()
        self.inspection: Inspection | None = None
        self.integration_fields: dict[str, SettingsField] = {}
        self.sampler_fields: dict[str, SettingsField] = {}

        self.pages = QStackedWidget()
        form_panel = QWidget()
        form = QFormLayout(form_panel)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        guidance = QLabel(
            "Blank fields use the task default. Edit a tolerance as a number "
            "or a DSL tolerance expression where supported."
        )
        guidance.setWordWrap(True)
        form.addRow(guidance)
        form.addRow(QLabel(f"Integration · {draft.integration.callee}"))
        for name in draft.integration_fields(solver):
            field = self._field(name, draft.integration.options.get(name, ""))
            unit = time_unit if name in {"fixed_step", "max_step"} else None
            label = quantity_label(setting_label(name), unit)
            field.setAccessibleName(label)
            form.addRow(label, field)
            self.integration_fields[name] = field
        form.addRow(QLabel(f"Sampler · {draft.sampler.callee}"))
        for name in draft.sampler_fields:
            field = self._field(name, draft.sampler.options.get(name, ""))
            form.addRow(setting_label(name), field)
            self.sampler_fields[name] = field
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(form_panel)
        self.pages.addWidget(scroll)

        self.diff = QPlainTextEdit()
        self.diff.setReadOnly(True)
        self.diff.setAccessibleName("Proposed model source diff")
        self.pages.addWidget(self.diff)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setAccessibleName("Settings review status")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.review_button = QPushButton("Review DSL changes")
        self.review_button.setDefault(True)
        self.review_button.clicked.connect(self._review)
        buttons.addButton(self.review_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.back_button = QPushButton("Back to settings")
        self.back_button.clicked.connect(self._back)
        self.back_button.hide()
        buttons.addButton(self.back_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.apply_button = buttons.addButton(
            "Apply to Model Draft", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.apply_button.hide()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.status)
        layout.addWidget(buttons)

    @staticmethod
    def _field(name: str, value: str) -> SettingsField:
        label = setting_label(name)
        if name in {"atol", "sensitivity_atol"}:
            field = QPlainTextEdit(value)
            field.setTabChangesFocus(True)
            field.setMaximumHeight(88)
            field.setAccessibleName(label)
            return field
        edit = QLineEdit(value)
        edit.setAccessibleName(label)
        return edit

    @staticmethod
    def _values(fields: dict[str, SettingsField]) -> dict[str, str]:
        return {
            name: (
                field.text() if isinstance(field, QLineEdit) else field.toPlainText()
            ).strip()
            for name, field in fields.items()
        }

    def _review(self) -> None:
        try:
            edits = self._draft.propose(
                self._values(self.integration_fields), self._values(self.sampler_fields)
            )
        except ValueError as error:
            self.status.setText(str(error))
            return
        if not edits:
            self.status.setText("Change a setting to review its source edit.")
            return
        text = self._draft.edited_text(edits)
        self.status.setText("Checking the proposed settings and bound data…")
        self.review_button.setEnabled(False)
        self.pages.setEnabled(False)
        job = BackgroundTask(lambda: self._inspect(text), self)
        self._job = job
        job.finished.connect(lambda: self._finish_review(job, edits, text))

    def _finish_review(
        self,
        job: BackgroundTask[Inspection],
        edits: tuple[SettingsSourceEdit, ...],
        text: str,
    ) -> None:
        self._job = None
        self.pages.setEnabled(True)
        self.review_button.setEnabled(True)
        inspection = job.value
        job.deleteLater()
        if inspection is None:
            self.status.setText(job.error or "The proposed settings are invalid.")
            return
        self.edits = edits
        self.inspection = inspection
        self.diff.setPlainText(
            "".join(
                unified_diff(
                    self._draft.source.text.splitlines(keepends=True),
                    text.splitlines(keepends=True),
                    fromfile="Current model draft",
                    tofile="Proposed model draft",
                )
            )
        )
        self.pages.setCurrentWidget(self.diff)
        self.status.setText(
            "Preflight passed. Apply the reviewed edit to the model draft."
        )
        self.review_button.hide()
        self.back_button.show()
        self.apply_button.show()
        self.apply_button.setFocus()

    def _back(self) -> None:
        self.edits = ()
        self.inspection = None
        self.pages.setCurrentIndex(0)
        self.status.clear()
        self.review_button.show()
        self.back_button.hide()
        self.apply_button.hide()

    def done(self, result: int) -> None:
        if self._job is not None:
            self._job.close()
            self._job = None
        super().done(result)
