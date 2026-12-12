"""PySide6 adapter for the framework-neutral report composer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import override

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from kinedym.gui.presentation_job import PresentationJob
from kinedym.gui.report_composer import ReportComposerModel, ReportComposerSnapshot
from kinedym.gui.report_export import HtmlReportExport, ReportHtmlExporter
from kinedym.gui.report_pdf_export import PdfReportExport, ReportPdfExporter
from kinedym.gui.report_specs import ReportSpec
from kinedym.study_models import StudyModelError


class ReportComposerWidget(QWidget):
    """Edit ordered report blocks and publish one immutable report spec."""

    def __init__(self, study_root: str | Path) -> None:
        super().__init__()
        self.study_root = Path(study_root).resolve()
        self.model = ReportComposerModel(self.study_root)
        self.created_report: ReportSpec | None = None
        self._export_job: PresentationJob | None = None
        self.title_edit = QLineEdit()
        self.title_edit.setAccessibleName("Report title")
        self.notes_edit = QTextEdit()
        self.notes_edit.setAccessibleName("Report notes")
        self.notes_edit.setMaximumHeight(100)
        self.available_views = QListWidget()
        self.available_views.setAccessibleName("Available saved views")
        self.blocks = QListWidget()
        self.blocks.setAccessibleName("Ordered report blocks")
        self.text_title_edit = QLineEdit()
        self.text_title_edit.setAccessibleName("Narrative section title")
        self.text_body_edit = QTextEdit()
        self.text_body_edit.setAccessibleName("Narrative section body")
        self.text_body_edit.setMaximumHeight(100)

        add_view = QPushButton("Add selected view")
        add_view.clicked.connect(self.add_selected_view)
        add_text = QPushButton("Add narrative")
        add_text.clicked.connect(self.add_text_block)
        remove = QPushButton("Remove")
        remove.clicked.connect(self.remove_selected_block)
        move_up = QPushButton("Move up")
        move_up.clicked.connect(lambda: self.move_selected_block(-1))
        move_down = QPushButton("Move down")
        move_down.clicked.connect(lambda: self.move_selected_block(1))
        self.create_button = QPushButton("Create immutable report")
        self.create_button.clicked.connect(self._create_clicked)
        self.html_button = QPushButton("Export HTML")
        self.html_button.setEnabled(False)
        self.html_button.clicked.connect(self._export_html_clicked)
        self.pdf_button = QPushButton("Export PDF")
        self.pdf_button.setEnabled(False)
        self.pdf_button.clicked.connect(self._export_pdf_clicked)
        self.cancel_export_button = QPushButton("Cancel export")
        self.cancel_export_button.setEnabled(False)
        self.cancel_export_button.clicked.connect(self.cancel_export)
        self.status = QLabel("Report has not been created.")
        self.status.setAccessibleName("Report composer status")
        self.status.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        form = QFormLayout()
        form.addRow("Title", self.title_edit)
        form.addRow("Notes", self.notes_edit)
        form.addRow("Section title", self.text_title_edit)
        form.addRow("Section body", self.text_body_edit)
        controls = QHBoxLayout()
        for button in (add_view, add_text, remove, move_up, move_down):
            controls.addWidget(button)
        publication = QHBoxLayout()
        publication.addWidget(self.create_button)
        publication.addWidget(self.html_button)
        publication.addWidget(self.pdf_button)
        publication.addWidget(self.cancel_export_button)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(QLabel("Saved views"))
        layout.addWidget(self.available_views)
        layout.addLayout(controls)
        layout.addWidget(QLabel("Report order"))
        layout.addWidget(self.blocks)
        layout.addLayout(publication)
        layout.addWidget(self.status)
        self._refresh(self.model.snapshot)

    def add_selected_view(self) -> None:
        item = self.available_views.currentItem()
        if item is None:
            raise StudyModelError("select a saved view before adding it")
        view_id = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(view_id, str):
            raise StudyModelError("selected saved view has no valid ID")
        self._refresh(self.model.add_view(view_id))

    def add_text_block(self) -> None:
        snapshot = self.model.add_text(
            self.text_title_edit.text(), self.text_body_edit.toPlainText()
        )
        self.text_title_edit.clear()
        self.text_body_edit.clear()
        self._refresh(snapshot)

    def remove_selected_block(self) -> None:
        index = self.blocks.currentRow()
        if index < 0:
            raise StudyModelError("select a report block before removing it")
        self._refresh(self.model.remove(index))

    def move_selected_block(self, offset: int) -> None:
        index = self.blocks.currentRow()
        if index < 0:
            raise StudyModelError("select a report block before moving it")
        destination = index + offset
        if not 0 <= destination < self.blocks.count():
            return
        self._refresh(self.model.move(index, destination), selected=destination)

    def create_report(self) -> ReportSpec:
        report = self.model.create_report(
            title=self.title_edit.text(), notes=self.notes_edit.toPlainText()
        )
        self.created_report = report
        self.html_button.setEnabled(True)
        self.pdf_button.setEnabled(True)
        self.status.setText(f"Created report {report.report_id}")
        return report

    def export_html(self) -> HtmlReportExport:
        report = self._require_created_report()
        exported = ReportHtmlExporter().export(self.study_root, report.report_id)
        self.status.setText(f"Exported HTML to {exported.path}")
        return exported

    def export_pdf(self) -> PdfReportExport:
        report = self._require_created_report()
        exported = ReportPdfExporter().export(self.study_root, report.report_id)
        self.status.setText(f"Exported PDF to {exported.path}")
        return exported

    def _require_created_report(self) -> ReportSpec:
        if self.created_report is None:
            raise StudyModelError("create the immutable report before exporting it")
        return self.created_report

    def _create_clicked(self) -> None:
        try:
            self.create_report()
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not create report", str(error))

    def _export_html_clicked(self) -> None:
        self._start_export("html")

    def _export_pdf_clicked(self) -> None:
        self._start_export("pdf")

    def _start_export(self, kind: str) -> None:
        if self._export_job is not None:
            return
        try:
            report_id = self._require_created_report().report_id
        except StudyModelError as error:
            QMessageBox.critical(self, "Could not export report", str(error))
            return
        root = str(self.study_root)
        job = PresentationJob(
            lambda: json.dumps(
                {"operation": kind, "study_root": root, "report_id": report_id}
            ).encode("utf-8"),
            self,
        )
        self._export_job = job
        self._set_export_busy(True)
        self.status.setText(f"Exporting {kind.upper()}…")
        job.finished.connect(lambda: self._export_finished(job, report_id, kind))

    def _set_export_busy(self, busy: bool) -> None:
        self.create_button.setEnabled(not busy)
        self.html_button.setEnabled(not busy and self.created_report is not None)
        self.pdf_button.setEnabled(not busy and self.created_report is not None)
        self.cancel_export_button.setEnabled(busy)

    def _export_finished(self, job: PresentationJob, report_id: str, kind: str) -> None:
        if self._export_job is not job:
            return
        self._export_job = None
        job.close()
        job.deleteLater()
        self._set_export_busy(False)
        if self.created_report is None or self.created_report.report_id != report_id:
            return
        if job.error is not None:
            self.status.setText(f"Could not export {kind.upper()}: {job.error}")
            return
        try:
            response: object = json.loads(job.value or b"")
            expected = self.study_root / "reports" / report_id / f"report.{kind}"
            if (
                not isinstance(response, dict)
                or response.get("report_id") != report_id
                or response.get("path") != str(expected)
            ):
                raise ValueError("export worker returned a different report identity")
            self.status.setText(f"Exported {kind.upper()} to {expected}")
        except (ValueError, OSError) as error:
            self.status.setText(f"Could not export {kind.upper()}: {error}")

    def cancel_export(self) -> None:
        if self._export_job is not None:
            self._export_job.close()
            self._export_job.deleteLater()
            self._export_job = None
            self._set_export_busy(False)
            self.status.setText("Export cancelled.")

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        self.cancel_export()
        super().closeEvent(event)

    def _refresh(
        self, snapshot: ReportComposerSnapshot, *, selected: int | None = None
    ) -> None:
        self.available_views.clear()
        for view in snapshot.available_views:
            item = QListWidgetItem(f"{view.title} [{view.kind.value}]")
            item.setData(Qt.ItemDataRole.UserRole, view.view_id)
            self.available_views.addItem(item)
        self.blocks.clear()
        for block in snapshot.blocks:
            self.blocks.addItem(f"{block.title} [{block.kind.value}]")
        if selected is not None:
            self.blocks.setCurrentRow(selected)
