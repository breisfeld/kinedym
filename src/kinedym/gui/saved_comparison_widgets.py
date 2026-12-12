"""Small Qt controls for saving verified comparisons as immutable revisions."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from kinedym.gui.saved_comparisons import (
    ComparisonInputs,
    ComparisonPresentation,
    SavedComparisonReference,
)
from kinedym.study_models import SavedComparison


class ComparisonInputHeader(QWidget):
    """Show both verified input identities next to the comparison warnings."""

    def __init__(self, presentation: ComparisonPresentation) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for role, name, run_id, inputs in (
            (
                "Baseline",
                presentation.baseline_name,
                presentation.comparison.baseline_run_id,
                presentation.baseline_inputs,
            ),
            (
                "Variant",
                presentation.variant_name,
                presentation.comparison.variant_run_id,
                presentation.variant_inputs,
            ),
        ):
            group = QGroupBox(f"{role} · {name}")
            details = QPlainTextEdit(_input_text(run_id, inputs))
            details.setAccessibleName(f"{role} verified inputs")
            details.setReadOnly(True)
            details.setMaximumHeight(112)
            QVBoxLayout(group).addWidget(details)
            layout.addWidget(group, 1)


def _input_text(run_id: str, inputs: ComparisonInputs | None) -> str:
    if inputs is None:
        return f"Run {run_id}\nVerified inputs unavailable."
    model = inputs.source
    model_revision = model.revision_id or model.sha256
    source = (
        f"Saved model revision {model_revision}"
        if inputs.saved_base_revision_id is None
        else f"Captured draft revision {model_revision}\n"
        f"Saved base {inputs.saved_base_revision_id}"
    )
    datasets = tuple(
        f"Dataset {item.logical_path} · {item.revision_id or item.sha256}"
        for item in inputs.datasets
    ) or ("No datasets",)
    return "\n".join(
        (f"Run {run_id}", source, *datasets, f"Input digest {inputs.input_digest}")
    )


class ComparisonSaveBar(QWidget):
    """Saved state and the save action shown above every comparison view."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.status = QLabel("Unsaved comparison of the selected Runs.")
        self.status.setAccessibleName("Comparison save status")
        self.status.setWordWrap(True)
        self.save_button = QPushButton("Save Comparison…")
        self.save_button.setAccessibleName("Save comparison as a revision")
        self.save_button.setToolTip(
            "Keep this exact baseline and variant as an immutable Study record"
        )
        self.reference: SavedComparisonReference | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.status, 1)
        layout.addWidget(self.save_button)

    def show_saved(self, reference: SavedComparisonReference) -> None:
        self.reference = reference
        revision = reference.revision
        self.status.setText(
            f"Saved comparison “{reference.comparison.name}” · revision "
            f"{revision.revision_id} · saved {revision.created_at}"
        )
        self.status.setToolTip(
            f"Comparison ID: {reference.comparison.comparison_id}\n"
            f"Method: {revision.transformation} v{revision.transformation_version}\n"
            f"Baseline artifact SHA-256: {revision.baseline_artifact_sha256}\n"
            f"Variant artifact SHA-256: {revision.variant_artifact_sha256}"
        )

    def set_saving(self, saving: bool) -> None:
        self.save_button.setEnabled(not saving)
        if saving:
            self.status.setText("Verifying Runs and saving comparison…")
        elif self.reference is not None:
            self.show_saved(self.reference)
        else:
            self.status.setText("Unsaved comparison of the selected Runs.")


class SaveComparisonDialog(QDialog):
    """Choose a new comparison name or the existing comparison to extend."""

    def __init__(
        self,
        choices: tuple[SavedComparison, ...],
        parent: QWidget,
        *,
        current_comparison_id: str | None = None,
        suggested_name: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save Comparison")
        self.target = QComboBox()
        self.target.setAccessibleName("Save as a new comparison or a new revision")
        self.target.addItem("New comparison", None)
        for choice in choices:
            self.target.addItem(
                f"New revision of “{choice.name}”", choice.comparison_id
            )
        if current_comparison_id is not None:
            self.target.setCurrentIndex(
                max(0, self.target.findData(current_comparison_id))
            )
        self.name = QLineEdit(suggested_name)
        self.name.setAccessibleName("Comparison name")
        self.notes = QPlainTextEdit()
        self.notes.setAccessibleName("Comparison notes")
        self.notes.setPlaceholderText("Optional notes about why these Runs differ")
        self.notes.setTabChangesFocus(True)
        explanation = QLabel(
            "Saving records the exact Runs, result artifacts, comparison method, "
            "and current compatibility warnings. Saved revisions cannot be changed."
        )
        explanation.setWordWrap(True)
        form = QFormLayout()
        form.addRow("Save as", self.target)
        form.addRow("Name", self.name)
        form.addRow("Notes", self.notes)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(explanation)
        layout.addLayout(form)
        layout.addWidget(self.buttons)
        self.target.currentIndexChanged.connect(self._update)
        self.name.textChanged.connect(self._update)
        self._update()

    @property
    def comparison_id(self) -> str | None:
        value: object = self.target.currentData()
        return value if isinstance(value, str) else None

    @property
    def comparison_name(self) -> str:
        return self.name.text().strip()

    @property
    def comparison_notes(self) -> str | None:
        return self.notes.toPlainText().strip() or None

    def _update(self) -> None:
        new = self.comparison_id is None
        self.name.setEnabled(new)
        self.notes.setEnabled(new)
        save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        if save is not None:
            save.setEnabled(not new or bool(self.comparison_name))


class ComparisonMetadataDialog(QDialog):
    """Edit only the human-authored name and notes of a saved comparison."""

    def __init__(self, name: str, notes: str | None, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Comparison Details")
        explanation = QLabel(
            "Names and notes help you find this comparison. Changing them does not "
            "change any saved revision, Run, or result."
        )
        explanation.setWordWrap(True)
        self.name = QLineEdit(name)
        self.name.setAccessibleName("Comparison name")
        self.notes = QPlainTextEdit(notes or "")
        self.notes.setAccessibleName("Comparison notes")
        self.notes.setTabChangesFocus(True)
        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("Notes", self.notes)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(explanation)
        layout.addLayout(form)
        layout.addWidget(self.buttons)
        self.name.textChanged.connect(self._update)
        self._update()

    @property
    def comparison_name(self) -> str:
        return self.name.text().strip()

    @property
    def comparison_notes(self) -> str | None:
        return self.notes.toPlainText().strip() or None

    def _update(self) -> None:
        save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        if save is not None:
            save.setEnabled(bool(self.comparison_name))
