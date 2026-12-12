"""Background routing to the Workbench's existing verified comparison services."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from PySide6.QtCore import QObject, QTimer, Signal

from kinedym.gui.saved_comparisons import (
    ComparisonPresentation,
    SavedComparisonReference,
    load_comparison,
)

__all__ = [
    "ComparisonJob",
    "ComparisonPresentation",
    "SavedComparisonReference",
    "load_comparison",
]


class ComparisonJob(QObject):
    """Run one verify, save, or reopen task and deliver it on the GUI thread."""

    finished = Signal()

    def __init__(
        self,
        task: Callable[[], ComparisonPresentation],
        tab_key: str,
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self.tab_key = tab_key
        self.value: ComparisonPresentation | None = None
        self.error: str | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="run-comparison"
        )
        self._future: Future[ComparisonPresentation] = self._executor.submit(task)
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)
        self._poll.start()

    def _observe(self) -> None:
        if not self._future.done():
            return
        self._poll.stop()
        try:
            self.value = self._future.result()
        except Exception as error:
            self.error = str(error)
        self.finished.emit()

    def close(self) -> None:
        self._poll.stop()
        self._future.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
