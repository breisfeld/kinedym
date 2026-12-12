"""Workspace layouts that keep controls and numerical results reachable."""

from typing import override

from PySide6.QtCharts import QChart, QChartView
from PySide6.QtCore import QEvent, QRect, QSize
from PySide6.QtGui import QFontMetrics, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QFrame,
    QScrollArea,
    QTableView,
    QVBoxLayout,
    QWidget,
)


def scrollable_page(page: QWidget, name: str) -> QVBoxLayout:
    """Place a page's content in a scroll area inside its workspace tab."""
    body = QWidget()
    layout = QVBoxLayout(body)
    scroll = QScrollArea(page)
    scroll.setAccessibleName(name)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setWidgetResizable(True)
    scroll.setWidget(body)
    outside = QVBoxLayout(page)
    outside.setContentsMargins(0, 0, 0, 0)
    outside.addWidget(scroll)
    return layout


class WorkspaceActions(QBoxLayout):
    """Lay out actions in a row when they fit and stack them in a narrow tab."""

    def __init__(self) -> None:
        super().__init__(QBoxLayout.Direction.LeftToRight)
        self.setContentsMargins(0, 0, 0, 0)

    def _button_sizes(self) -> list[QSize]:
        return [
            item.minimumSize()
            for index in range(self.count())
            if (item := self.itemAt(index)) is not None and not item.isEmpty()
        ]

    def _fits_in_row(self, sizes: list[QSize], width: int) -> bool:
        return (
            sum(item.width() for item in sizes)
            + max(0, len(sizes) - 1) * self.spacing()
            <= width
        )

    @override
    def minimumSize(self) -> QSize:
        sizes = self._button_sizes()
        return QSize(
            max((item.width() for item in sizes), default=0),
            max((item.height() for item in sizes), default=0),
        )

    @override
    def hasHeightForWidth(self) -> bool:
        return True

    @override
    def heightForWidth(self, width: int) -> int:
        sizes = self._button_sizes()
        if self._fits_in_row(sizes, width):
            return self.minimumSize().height()
        return (
            sum(item.height() for item in sizes)
            + max(0, len(sizes) - 1) * self.spacing()
        )

    @override
    def setGeometry(self, rect: QRect) -> None:
        direction = (
            QBoxLayout.Direction.LeftToRight
            if self._fits_in_row(self._button_sizes(), rect.width())
            else QBoxLayout.Direction.TopToBottom
        )
        if direction != self.direction():
            self.setDirection(direction)
        super().setGeometry(rect)


class ResultTableView(QTableView):
    """Resize columns for text scale while keeping virtual tables bounded."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._needs_column_sizes = True
        self.horizontalHeader().setResizeContentsPrecision(32)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setWordWrap(False)

    @override
    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        size.setHeight(max(size.height(), 5 * self.fontMetrics().height()))
        return size

    @override
    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._needs_column_sizes:
            self.resizeColumnsToContents()
            self._needs_column_sizes = False

    @override
    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            if self.isVisible():
                self.resizeColumnsToContents()
            else:
                self._needs_column_sizes = True


def plot_canvas_size(metrics: QFontMetrics) -> QSize:
    return QSize(
        max(400, 24 * metrics.horizontalAdvance("0")),
        max(250, 12 * metrics.height()),
    )


class ResultChartView(QChartView):
    """Leave room for axes and data when a small window uses large text."""

    def __init__(self, chart: QChart) -> None:
        super().__init__(chart)
        self.setMinimumSize(plot_canvas_size(self.fontMetrics()))

    @override
    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self.setMinimumSize(plot_canvas_size(self.fontMetrics()))
