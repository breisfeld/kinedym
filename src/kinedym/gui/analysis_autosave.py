"""Ordered background recovery and milestone requests for the scenario form."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal

from kinedym.analysis_editor import AnalysisEditorService, ScenarioSaveResult
from kinedym.scenario_configuration import ScenarioPreview
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisRecovery,
    AnalysisVersion,
    ConfigurationValue,
)
from kinedym.study_repository import DraftConflictError


@dataclass(frozen=True, slots=True)
class ScenarioEditRequest:
    values: tuple[ConfigurationValue, ...]
    version_label: str | None = None


class AnalysisDraftAutosave(QObject):
    """Keep the saved-configuration and recovery tokens independent."""

    failed = Signal(str)
    busy_changed = Signal(bool)
    saved = Signal()
    version_created = Signal()
    settled = Signal()

    def __init__(
        self,
        root: str | Path,
        configuration: AnalysisConfiguration,
        preview: ScenarioPreview,
        recovery: AnalysisRecovery | None,
        service: AnalysisEditorService,
        parent: QObject,
    ) -> None:
        super().__init__(parent)
        self.root = Path(root)
        self.configuration = configuration
        self.configuration_generation = preview.configuration_generation
        self.generation = 0 if recovery is None else recovery.generation
        self.saved_result: ScenarioSaveResult | None = None
        self.created_version: AnalysisVersion | None = None
        self.created_version_label: str | None = None
        self._saved_values = preview.configuration.values
        self._desired = None if recovery is None else recovery.configuration
        self._requested: AnalysisConfiguration | None = None
        self._dirty = False
        self._blocked = False
        self._closed = False
        self._paused = False
        self._synchronizing = False
        self._baseline_changed = False
        self._pending: ScenarioEditRequest | None = None
        self._active: ScenarioEditRequest | None = None
        self._future: (
            Future[AnalysisRecovery]
            | Future[ScenarioSaveResult]
            | Future[AnalysisVersion]
            | None
        ) = None
        self._service = service
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="analysis-draft"
        )
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(750)
        self._debounce.timeout.connect(self.flush)
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)

    @property
    def busy(self) -> bool:
        return (
            self._pending is not None
            or self._active is not None
            or self._paused
            or self._synchronizing
        )

    def synchronize(self) -> None:
        """Finish our writes and pause before a settings restore preview."""
        if self._closed or self._blocked or self.busy:
            raise RuntimeError("Settings recovery is unavailable or busy.")
        self._synchronizing = True
        self.busy_changed.emit(True)
        self.flush()
        QTimer.singleShot(0, self._settle)

    def _settle(self) -> None:
        if (
            self._synchronizing
            and not self._blocked
            and not self._closed
            and self._future is None
            and not self._dirty
        ):
            self._synchronizing = False
            self._paused = True
            self.settled.emit()

    def resume(self) -> None:
        self._synchronizing = False
        self._paused = False
        self.busy_changed.emit(False)
        self.flush()

    def accept_restored_recovery(self, recovery: AnalysisRecovery) -> None:
        """Adopt exactly the token committed by this editor's restore."""
        if (
            not self._paused
            or self._future is not None
            or self._closed
            or self._blocked
            or recovery.configuration_id != self.configuration.configuration_id
            or recovery.base_generation != self.configuration_generation
            or recovery.generation != self.generation + 1
            or recovery.configuration is None
        ):
            raise RuntimeError("Restored recovery does not match this editor's token.")
        self.generation = recovery.generation
        self._desired = recovery.configuration
        self._dirty = False

    def values_changed(self, values: tuple[ConfigurationValue, ...]) -> None:
        if self._closed:
            return
        desired = (
            None
            if _values(values) == _values(self._saved_values)
            else replace(self.configuration, values=values)
        )
        if desired == self._desired:
            return
        self._desired = desired
        self._dirty = True
        if not self._blocked and not self._paused:
            self._debounce.start()

    def save_settings(self, values: tuple[ConfigurationValue, ...]) -> None:
        self._queue(ScenarioEditRequest(values))

    def save_version(self, values: tuple[ConfigurationValue, ...], label: str) -> None:
        self._queue(ScenarioEditRequest(values, label))

    def _queue(self, request: ScenarioEditRequest) -> None:
        if self._closed or self._blocked or self.busy:
            raise RuntimeError(
                "Scenario recovery is unavailable or an operation is pending."
            )
        self.values_changed(request.values)
        self._pending = request
        self.busy_changed.emit(True)
        self.flush()

    def reset_baseline(
        self, configuration: AnalysisConfiguration, preview: ScenarioPreview
    ) -> None:
        """Clear recovery after an explicitly saved/reloaded setup using our token."""
        self.configuration = configuration
        self.configuration_generation = preview.configuration_generation
        self._saved_values = preview.configuration.values
        self._desired = None
        self._dirty = True
        self._baseline_changed = True
        self._blocked = False
        self.flush()

    def flush(self) -> None:
        self._debounce.stop()
        if self._closed or self._blocked or self._paused or self._future is not None:
            return
        if self._dirty:
            self._requested = self._desired
            self._future = self._executor.submit(
                self._service.save_recovery,
                self.root,
                self.configuration.configuration_id,
                self._desired,
                expected_generation=self.generation,
                expected_configuration_generation=self.configuration_generation,
            )
        elif self._pending is not None:
            request = self._pending
            self._pending = None
            self._active = request
            if request.version_label is None:
                self._future = self._executor.submit(
                    self._service.save_scenario,
                    self.root,
                    self.configuration.configuration_id,
                    request.values,
                    expected_generation=self.configuration_generation,
                    expected_recovery_generation=self.generation,
                )
            else:
                self._future = self._executor.submit(
                    self._service.create_version,
                    self.root,
                    self.configuration.configuration_id,
                    request.version_label,
                    expected_generation=self.configuration_generation,
                    run_overrides=request.values,
                )
        else:
            return
        self._poll.start()

    def _observe(self) -> None:
        future = self._future
        if future is None or not future.done():
            return
        self._future = None
        self._poll.stop()
        request = self._active
        self._active = None
        try:
            value = future.result()
        except (OSError, RuntimeError, ValueError) as error:
            if request is None and self._baseline_changed:
                # An explicitly adopted setup can invalidate an in-flight write.
                # Retry its clear using only our known recovery token; a peer's
                # newer token still causes a conflict and is never adopted here.
                self._baseline_changed = False
                self.flush()
                return
            self._blocked = request is None or isinstance(error, DraftConflictError)
            self._pending = None
            self.busy_changed.emit(False)
            self.failed.emit(
                f"Analysis settings operation stopped: {error}. "
                "Local controls are preserved."
            )
            return
        self._baseline_changed = False
        if isinstance(value, AnalysisRecovery):
            self.generation = value.generation
            self._dirty = self._requested != self._desired
        elif isinstance(value, ScenarioSaveResult):
            self.saved_result = value
            self.generation = value.recovery.generation
            self.configuration_generation = value.preview.configuration_generation
            self.configuration = replace(
                self.configuration, values=value.preview.configuration.values
            )
            self._saved_values = value.preview.configuration.values
            current_values = (
                self._saved_values if self._desired is None else self._desired.values
            )
            self._desired = None
            self._dirty = False
            self.values_changed(current_values)
            self.saved.emit()
        else:
            self.created_version = value
            self.created_version_label = (
                None if request is None else request.version_label
            )
            self.version_created.emit()
        if request is not None:
            self.busy_changed.emit(False)
        self.flush()
        self._settle()

    def close(self, *, discard: bool) -> Future[AnalysisRecovery] | None:
        if self._closed:
            return None
        self._closed = True
        self._debounce.stop()
        self._poll.stop()
        result: Future[AnalysisRecovery] | None = None
        if not self._blocked and (
            self._dirty
            or self._future is not None
            or (discard and self._desired is not None)
        ):
            result = self._executor.submit(
                _finish,
                self._service,
                self.root,
                self.configuration.configuration_id,
                None if discard else self._desired,
                self.generation,
                self.configuration_generation,
                self._future,
            )
        self._executor.shutdown(wait=False)
        return result


def _values(values: tuple[ConfigurationValue, ...]) -> dict[str, ConfigurationValue]:
    return {value.name: value for value in values}


def _finish(
    service: AnalysisEditorService,
    root: Path,
    configuration_id: str,
    configuration: AnalysisConfiguration | None,
    generation: int,
    configuration_generation: int,
    previous: Future[AnalysisRecovery]
    | Future[ScenarioSaveResult]
    | Future[AnalysisVersion]
    | None,
) -> AnalysisRecovery:
    if previous is not None:
        try:
            value = previous.result()
        except DraftConflictError:
            # A deliberate saved-setup reload may invalidate an earlier request.
            # The final CAS still uses our own token and cannot replace a peer.
            value = None
        if isinstance(value, AnalysisRecovery):
            generation = value.generation
        elif isinstance(value, ScenarioSaveResult):
            generation = value.recovery.generation
            configuration_generation = value.preview.configuration_generation
    return service.save_recovery(
        root,
        configuration_id,
        configuration,
        expected_generation=generation,
        expected_configuration_generation=configuration_generation,
    )
