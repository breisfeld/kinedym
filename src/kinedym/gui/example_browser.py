"""Accessible picker for the precomputed example Study library."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QVBoxLayout,
    QWidget,
)

from kinedym.gui.example_library import EXAMPLE_CASES, ExampleCase


class ExampleLibraryDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Example library")
        self.resize(620, 560)
        layout = QVBoxLayout(self)
        introduction = QLabel(
            "Choose a worked example. Each includes source, completed Runs, "
            "numerical results, and provenance. Results with enough data include "
            "plots. Open creates your own editable copy."
        )
        introduction.setWordWrap(True)
        layout.addWidget(introduction)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search models, inputs and descriptions")
        self.search.setAccessibleName("Search example cases")
        layout.addWidget(self.search)
        self.cases = QListWidget()
        self.cases.setAccessibleName("Example cases")
        self.cases.addItems([case.title for case in EXAMPLE_CASES])
        layout.addWidget(self.cases)
        self.description = QLabel()
        self.description.setAccessibleName("Example description")
        self.description.setWordWrap(True)
        self.description.setMinimumHeight(120)
        layout.addWidget(self.description)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open
            | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.cases.currentRowChanged.connect(self._describe)
        self.cases.itemDoubleClicked.connect(self.accept)
        self.cases.setCurrentRow(0)
        self.search.textChanged.connect(self._filter)

    @property
    def selected_case(self) -> ExampleCase:
        row = self.cases.currentRow()
        if row < 0:
            raise ValueError("choose an example first")
        return EXAMPLE_CASES[row]

    def _describe(self, _row: int) -> None:
        if _row < 0:
            self.description.setText("No matching examples.")
            return
        case = self.selected_case
        self.description.setText(
            f"{case.description}\n\n"
            + (
                f"MCSim model: {case.mcsim_source}"
                if case.mcsim_source
                else f"Kinedym source: {case.source_name}"
            )
            + (f"\nMCSim input: {case.mcsim_input}" if case.mcsim_input else "")
        )

    def _filter(self, query: str) -> None:
        visible: list[int] = []
        for row, case in enumerate(EXAMPLE_CASES):
            text = " ".join(
                (
                    case.title,
                    case.description,
                    case.source_name,
                    case.mcsim_source,
                    case.mcsim_input or "",
                )
            ).casefold()
            hidden = query.casefold() not in text
            self.cases.item(row).setHidden(hidden)
            if not hidden:
                visible.append(row)
        if self.cases.currentRow() not in visible:
            self.cases.setCurrentRow(visible[0] if visible else -1)
        self.buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(
            bool(visible)
        )
