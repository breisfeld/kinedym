"""Background coordination requests for the Workbench's combined restore."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

from PySide6.QtCore import QObject, QTimer, Signal

from kinedym.scenario_restore import (
    ScenarioCheckpoint,
    ScenarioRestorePreview,
    ScenarioRestoreResult,
    ScenarioRestoreService,
)


class ScenarioRestoreJob(QObject):
    finished = Signal()

    def __init__(
        self,
        root: str,
        configuration_id: str,
        source_id: str,
        source_is_run: bool,
        source_name: str,
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self.root = root
        self.configuration_id = configuration_id
        self.source_id = source_id
        self.source_is_run = source_is_run
        self.source_name = source_name
        self.model_ready = False
        self.settings_ready = False
        self.preview_started = False
        self.approved_preview: ScenarioRestorePreview | None = None
        self.saved_current = False
        self.value: (
            ScenarioRestorePreview | ScenarioRestoreResult | ScenarioCheckpoint | None
        ) = None
        self.error: str | None = None
        self._future: (
            Future[ScenarioRestorePreview]
            | Future[ScenarioRestoreResult]
            | Future[ScenarioCheckpoint]
            | None
        ) = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="scenario-restore"
        )
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)
        self._service = ScenarioRestoreService()

    def preview(self) -> None:
        self._require_idle()
        self.preview_started = True
        method = (
            self._service.preview_run
            if self.source_is_run
            else self._service.preview_version
        )
        self._future = self._executor.submit(
            method, self.root, self.source_id, self.configuration_id
        )
        self._poll.start()

    def apply(self, preview: ScenarioRestorePreview) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            self._service.apply, self.root, preview, replace_current=True
        )
        self._poll.start()

    def save_current(self, preview: ScenarioRestorePreview) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            self._service.save_current,
            self.root,
            preview,
            f"Before restoring {self.source_name}",
        )
        self._poll.start()

    def _require_idle(self) -> None:
        if self._future is not None:
            raise RuntimeError("A combined restore request is already pending.")
        self.value = None
        self.error = None

    def _observe(self) -> None:
        future = self._future
        if future is None or not future.done():
            return
        self._future = None
        self._poll.stop()
        try:
            self.value = future.result()
        except Exception as error:
            self.error = str(error)
        self.finished.emit()

    def close(self) -> None:
        self._poll.stop()
        self._executor.shutdown(wait=False)
