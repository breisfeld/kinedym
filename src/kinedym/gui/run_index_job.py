"""Background indexing of searchable Run facts for history filters."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor

from PySide6.QtCore import QObject, QTimer, Signal

from kinedym.run_facts import RunFactsService, RunIndexReport


class RunIndexJob(QObject):
    """Index finished Runs off the GUI thread; stopping leaves the rest unknown."""

    finished = Signal()

    def __init__(self, root: str, service: RunFactsService, parent: QObject) -> None:
        super().__init__(parent)
        self.root = root
        self.value: RunIndexReport | None = None
        self.error: str | None = None
        self._stop = threading.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="run-index"
        )
        self._future: Future[RunIndexReport] = self._executor.submit(
            service.index_missing, root, should_stop=self._stop.is_set
        )
        self._poll = QTimer(self)
        self._poll.setInterval(100)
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

    def close(self, *, drain: bool = False) -> None:
        self._stop.set()
        self._poll.stop()
        self._future.cancel()
        self._executor.shutdown(wait=drain, cancel_futures=True)
