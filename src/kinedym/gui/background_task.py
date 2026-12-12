"""Bounded background work whose completion is observed on the Qt thread."""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait

from PySide6.QtCore import QObject, QTimer, Signal

from kinedym.diagnostics import FailureCategory, failure_category

_IO_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="workbench-io")


class BackgroundTask[T](QObject):
    finished = Signal()

    def __init__(self, task: Callable[[], T], parent: QObject) -> None:
        super().__init__(parent)
        self.value: T | None = None
        self.error: str | None = None
        self.error_category: FailureCategory | None = None
        self._future: Future[T] = _IO_EXECUTOR.submit(task)
        self._poll = QTimer(self)
        self._poll.setInterval(25)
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
            self.error_category = failure_category(error)
        self.finished.emit()

    def close(self, *, drain: bool = False) -> None:
        self._poll.stop()
        cancelled = self._future.cancel()
        if drain and not cancelled:
            wait((self._future,))
