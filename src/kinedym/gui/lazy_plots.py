"""Create Qt charts only for visible plot tabs."""

from collections.abc import Callable
from typing import override

from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QTabWidget, QWidget


class LazyPlotTabs(QTabWidget):
    def __init__(self, *, deferred: bool = False) -> None:
        super().__init__()
        self._deferred = deferred
        self._factories: list[Callable[[], QWidget] | None] = []
        self.currentChanged.connect(self._ensure_plot)

    def add_plot(self, title: str, factory: Callable[[], QWidget]) -> None:
        if not self._deferred:
            self._factories.append(None)
            self.addTab(factory(), title)
            return
        self._factories.append(factory)
        self.addTab(QWidget(), title)

    def _ensure_plot(self, index: int) -> None:
        if not self.isVisible() or not 0 <= index < len(self._factories):
            return
        factory = self._factories[index]
        if factory is None:
            return
        self._factories[index] = None
        view = factory()
        old = self.widget(index)
        title = self.tabText(index)
        with QSignalBlocker(self):
            self.removeTab(index)
            self.insertTab(index, view, title)
            self.setCurrentIndex(index)
        if old is not None:
            old.deleteLater()

    @override
    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._ensure_plot(self.currentIndex())
