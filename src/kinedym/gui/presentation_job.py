"""Cancellable isolated plotting/export with GUI-owned Qt process objects."""

from __future__ import annotations

import sys
from collections.abc import Callable

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from kinedym.gui.background_task import BackgroundTask


class PresentationJob(QObject):
    finished = Signal()

    def __init__(self, request: Callable[[], bytes], parent: QObject) -> None:
        super().__init__(parent)
        self.value: bytes | None = None
        self.error: str | None = None
        self._closed = False
        self._output = bytearray()
        self._stderr = bytearray()
        self._process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("QT_QPA_PLATFORM", "offscreen")
        environment.insert("MPLBACKEND", "Agg")
        self._process.setProcessEnvironment(environment)
        self._process.readyReadStandardOutput.connect(self._read_output)
        self._process.readyReadStandardError.connect(self._read_error)
        self._process.finished.connect(self._complete)
        self._process.errorOccurred.connect(self._process_error)
        self._preparation = BackgroundTask(request, self)
        self._preparation.finished.connect(self._start)

    def _start(self) -> None:
        if self._closed:
            return
        if self._preparation.error is not None:
            self.error = self._preparation.error
            self.finished.emit()
            return
        request = self._preparation.value
        if request is None:
            return
        module = "kinedym.gui.presentation_worker"
        arguments = (
            ["--internal-worker", module, "--request-stdin"]
            if hasattr(sys, "_MEIPASS")
            else ["-m", module, "--request-stdin"]
        )
        self._process.setProgram(sys.executable)
        self._process.setArguments(arguments)
        self._process.started.connect(lambda: self._send(request))
        self._process.start()

    def _send(self, request: bytes) -> None:
        if not self._closed:
            self._process.write(request)
            self._process.closeWriteChannel()

    def _read_output(self) -> None:
        chunk = self._process.readAllStandardOutput().data()
        if len(self._output) + len(chunk) > 16 * 1024 * 1024:
            self.error = "rendered presentation exceeds the display size limit"
            self._process.kill()
        elif not self._closed:
            self._output.extend(chunk)

    def _read_error(self) -> None:
        self._stderr.extend(self._process.readAllStandardError().data())
        del self._stderr[:-65536]

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error is QProcess.ProcessError.FailedToStart and not self._closed:
            self.error = self._process.errorString()
            self.finished.emit()

    def _complete(self, code: int, status: QProcess.ExitStatus) -> None:
        self._read_output()
        self._read_error()
        if self._closed:
            return
        if code != 0 or status is not QProcess.ExitStatus.NormalExit:
            self.error = (
                self.error
                or self._stderr.decode("utf-8", errors="replace").strip()
                or "presentation worker exited unexpectedly"
            )
        elif self.error is None:
            self.value = bytes(self._output)
        self.finished.emit()

    def close(self) -> None:
        self._closed = True
        self._preparation.close()
        if self._process.state() is not QProcess.ProcessState.NotRunning:
            self._process.kill()
            self._process.waitForFinished(1000)
