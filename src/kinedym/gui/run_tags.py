"""Edit a Run's tags and bookmark without changing its scientific records."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from kinedym.study_repository import (
    BOOKMARK_TAG,
    StudyRepositoryError,
    normalize_tags,
)


def toggled_bookmark(tags: tuple[str, ...]) -> tuple[str, ...]:
    """Return the tags with the bookmark added or removed."""
    if BOOKMARK_TAG in tags:
        return tuple(tag for tag in tags if tag != BOOKMARK_TAG)
    return (*tags, BOOKMARK_TAG)


class RunTagsDialog(QDialog):
    """Collect comma-separated tags and a bookmark choice for one Run."""

    def __init__(self, run_name: str, tags: tuple[str, ...], parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tags and Bookmark")
        explanation = QLabel(
            f"Organize “{run_name}”. Tags and bookmarks help you find Runs; they "
            "do not change the Run, its inputs, or its results."
        )
        explanation.setWordWrap(True)
        self.bookmark = QCheckBox("Bookmark this Run")
        self.bookmark.setAccessibleName("Bookmark this Run")
        self.bookmark.setChecked(BOOKMARK_TAG in tags)
        self.tags = QLineEdit(", ".join(tag for tag in tags if tag != BOOKMARK_TAG))
        self.tags.setAccessibleName("Run tags")
        self.tags.setPlaceholderText("For example: calibration, review")
        self.validation = QLabel()
        self.validation.setAccessibleName("Run tag validation")
        self.validation.setWordWrap(True)
        form = QFormLayout()
        form.addRow(self.bookmark)
        form.addRow("Tags (comma-separated)", self.tags)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(explanation)
        layout.addLayout(form)
        layout.addWidget(self.validation)
        layout.addWidget(self.buttons)
        self.tags.textChanged.connect(self._update)
        self._update()

    @property
    def selected_tags(self) -> tuple[str, ...]:
        """Validated tags including the bookmark; raises for invalid input."""
        typed = tuple(self.tags.text().split(","))
        return normalize_tags(
            (*typed, BOOKMARK_TAG) if self.bookmark.isChecked() else typed
        )

    def validation_error(self) -> str:
        try:
            normalize_tags(tuple(self.tags.text().split(",")))
        except StudyRepositoryError as error:
            return str(error)
        return ""

    def _update(self) -> None:
        message = self.validation_error()
        self.validation.setText(message)
        save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        if save is not None:
            save.setEnabled(not message)
