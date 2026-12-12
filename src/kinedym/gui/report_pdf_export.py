"""PDF report export using Qt's PDF writer."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt, QUrl
from PySide6.QtGui import QImage, QPainter, QPdfWriter, QTextDocument
from PySide6.QtSvg import QSvgRenderer

from kinedym._filesystem import sync_directory
from kinedym.gui.report_export import ReportHtmlExporter


@dataclass(frozen=True, slots=True)
class PdfReportExport:
    report_id: str
    path: Path
    size_bytes: int


class ReportPdfExporter:
    """Print the validated HTML representation to a portable PDF file."""

    def export(self, study_root: str | Path, report_id: str) -> PdfReportExport:
        html = ReportHtmlExporter().render(study_root, report_id).decode("utf-8")
        path = Path(study_root).resolve() / "reports" / report_id / "report.pdf"
        temporary = path.with_suffix(".pdf.tmp")
        try:
            document = _printable_document(html)
            writer = QPdfWriter(str(temporary))
            writer.setResolution(1200)
            writer.setTitle(report_id)
            try:
                document.print_(writer)
            finally:
                # Release the output file before reopening or replacing it on Windows.
                del writer
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise OSError("PySide6 did not produce a PDF report")
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            sync_directory(path.parent)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        return PdfReportExport(report_id, path, path.stat().st_size)


_SVG = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL)


def _printable_document(html: str) -> QTextDocument:
    """QTextDocument does not print inline SVG; register rendered chart images.

    The input is the production report renderer's generated HTML. Table values
    and captions stay as text; only SVG drawing regions become image resources.
    """
    document = QTextDocument()
    counter = 0

    def render(match: re.Match[str]) -> str:
        nonlocal counter
        renderer = QSvgRenderer(QByteArray(match.group().encode("utf-8")))
        size = renderer.defaultSize()
        if not renderer.isValid() or size.width() <= 0 or size.height() <= 0:
            raise ValueError("report contains an invalid SVG chart")
        width = 600
        height = max(1, round(width * size.height() / size.width()))
        # Three image pixels per layout pixel keep charts legible in the PDF.
        picture = QImage(width * 3, height * 3, QImage.Format.Format_ARGB32)
        picture.fill(Qt.GlobalColor.transparent)
        painter = QPainter(picture)
        try:
            renderer.render(painter)
        finally:
            painter.end()
        url = QUrl(f"kinedym-report-chart:{counter}")
        counter += 1
        document.addResource(QTextDocument.ResourceType.ImageResource, url, picture)
        return (
            f'<img src="{url.toString()}" width="{width}" height="{height}" '
            'alt="Report chart"/>'
        )

    document.setHtml(_SVG.sub(render, html))
    return document
