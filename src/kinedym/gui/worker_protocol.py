"""Versioned local worker events and an isolated scenario process manager."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from queue import Empty, Queue
from uuid import UUID, uuid4

from kinedym.numerical_configuration import NUMERICAL_SETTINGS
from kinedym.process_supervisor import (
    direct_python_command,
    supervisor_command,
    terminate_windows_tree,
)
from kinedym.study_models import ConfigurationValue, RunState, ScenarioReplayApproval
from kinedym.study_repository import StudyRepository

WORKER_EVENT_SCHEMA = "kinedym.workbench-event/v1"


class WorkerEventType(StrEnum):
    ACCEPTED = "accepted"
    STATE = "state"
    PROGRESS = "progress"
    LOG = "log"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class WorkerEvent:
    run_id: str
    sequence: int
    timestamp: str
    type: WorkerEventType
    state: RunState | None = None
    message: str | None = None
    completed: int | None = None
    total: int | None = None
    schema: str = WORKER_EVENT_SCHEMA

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "type": self.type.value,
            "state": None if self.state is None else self.state.value,
            "message": self.message,
            "completed": self.completed,
            "total": self.total,
        }

    @classmethod
    def from_json(cls, payload: dict[str, object]) -> WorkerEvent:
        expected = {
            "schema",
            "run_id",
            "sequence",
            "timestamp",
            "type",
            "state",
            "message",
            "completed",
            "total",
        }
        if set(payload) != expected or payload.get("schema") != WORKER_EVENT_SCHEMA:
            raise ValueError("invalid worker event fields or schema")
        run_id = payload["run_id"]
        sequence = payload["sequence"]
        timestamp = payload["timestamp"]
        event_type = payload["type"]
        if not isinstance(run_id, str):
            raise ValueError("worker event run_id must be text")
        UUID(run_id)
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("worker event sequence must be non-negative")
        if not isinstance(timestamp, str) or not isinstance(event_type, str):
            raise ValueError("worker event timestamp and type must be text")
        state_value = payload["state"]
        state = None if state_value is None else RunState(_require_text(state_value))
        message_value = payload["message"]
        message = None if message_value is None else _require_text(message_value)
        completed = _optional_integer(payload["completed"], "completed")
        total = _optional_integer(payload["total"], "total")
        return cls(
            run_id,
            sequence,
            timestamp,
            WorkerEventType(event_type),
            state,
            message,
            completed,
            total,
        )


@dataclass(frozen=True, slots=True)
class ScenarioWorkerRequest:
    run_id: str
    study_root: str
    configuration_id: str
    variant_id: str | None = None
    simulation_name: str | None = None
    notes: str | None = None
    expected_generation: int | None = None
    source_text: str | None = None
    run_overrides: tuple[ConfigurationValue, ...] = ()
    replay: ScenarioReplayApproval | None = None

    def to_json(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "run_id": self.run_id,
            "study_root": self.study_root,
            "configuration_id": self.configuration_id,
            "variant_id": self.variant_id,
            "simulation_name": self.simulation_name,
            "notes": self.notes,
        }
        if self.expected_generation is not None:
            payload["expected_generation"] = self.expected_generation
        if self.source_text is not None:
            payload["source_text"] = self.source_text
        if self.run_overrides:
            payload["run_overrides"] = [item.to_json() for item in self.run_overrides]
        if self.replay is not None:
            payload["replay"] = self.replay.to_json()
        return payload


class ScenarioWorkerManager:
    """Run one scenario worker in its own process group and queue typed events."""

    def __init__(self, worker_module: str = "kinedym.gui.scenario_worker") -> None:
        self._worker_module = worker_module
        self._process: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._events: Queue[WorkerEvent] = Queue()
        self._run_id: str | None = None
        self._study_root: Path | None = None
        self._last_sequence = -1

    @property
    def active(self) -> bool:
        return (self._process is not None and self._process.poll() is None) or (
            self._reader is not None and self._reader.is_alive()
        )

    @property
    def study_root(self) -> Path | None:
        return self._study_root

    @property
    def worker_module(self) -> str:
        return self._worker_module

    def start(
        self,
        study_root: str | Path,
        configuration_id: str,
        variant_id: str | None = None,
        *,
        simulation_name: str | None = None,
        notes: str | None = None,
        expected_generation: int | None = None,
        source_text: str | None = None,
        run_overrides: tuple[ConfigurationValue, ...] = (),
        replay: ScenarioReplayApproval | None = None,
    ) -> str:
        if self.active:
            raise RuntimeError("a scenario worker is already active")
        if replay is not None:
            if self._worker_module != "kinedym.gui.scenario_worker":
                raise ValueError("only the scenario worker supports frozen replay")
            if (
                variant_id is not None
                or expected_generation is not None
                or source_text is not None
                or run_overrides
                or configuration_id != replay.configuration_id
            ):
                raise ValueError("frozen replay cannot include mutable input overrides")
        if (
            expected_generation is not None or source_text is not None or run_overrides
        ) and self._worker_module not in {
            "kinedym.gui.scenario_worker",
            "kinedym.gui.forward_worker",
            "kinedym.gui.estimation_worker",
            "kinedym.gui.posterior_predictive_worker",
        }:
            raise RuntimeError("worker does not support captured input submission")
        if self._worker_module == "kinedym.gui.posterior_predictive_worker" and (
            source_text is not None
            or any(item.name not in NUMERICAL_SETTINGS for item in run_overrides)
        ):
            raise RuntimeError(
                "posterior predictions require pinned saved inputs "
                "and numerical overrides only"
            )
        run_id = str(uuid4())
        request = ScenarioWorkerRequest(
            run_id,
            str(Path(study_root).resolve()),
            configuration_id,
            variant_id,
            simulation_name,
            notes,
            expected_generation,
            source_text,
            run_overrides,
            replay,
        )
        command, env = direct_python_command(
            supervisor_command(_worker_command(self._worker_module, request))
        )
        stdin_payload = (
            json.dumps(request.to_json())
            if source_text is not None or run_overrides or replay is not None
            else None
        )
        self._last_sequence = -1
        self._run_id = run_id
        self._study_root = Path(study_root).resolve()
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.PIPE if stdin_payload is not None else None,
            text=True,
            errors="replace",
            start_new_session=os.name != "nt",
            env=env,
        )
        self._reader = threading.Thread(
            target=self._read_events, args=(stdin_payload,), daemon=True
        )
        self._reader.start()
        return run_id

    def poll_events(self) -> tuple[WorkerEvent, ...]:
        events: list[WorkerEvent] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except Empty:
                return tuple(events)

    def cancel(self) -> None:
        process = self._process
        if process is None:
            return
        if sys.platform == "linux":
            # Signal only the responsive owner. It adopts/reaps descendants,
            # including helpers outside the original process group.
            with suppress(ProcessLookupError):
                process.terminate()
            threading.Thread(
                target=_terminate_after_grace, args=(process,), daemon=True
            ).start()
        elif sys.platform == "win32":
            terminate_windows_tree(process)
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            threading.Thread(
                target=_terminate_after_grace, args=(process,), daemon=True
            ).start()

    def shutdown(self) -> None:
        if self.active:
            self.cancel()
            if self.active:
                self.wait(timeout=5)

    def wait(self, timeout: float | None = None) -> int:
        if self._process is None:
            raise RuntimeError("no worker has been started")
        exit_code = self._process.wait(timeout=timeout)
        if self._reader is not None:
            self._reader.join(timeout=timeout)
            if self._reader.is_alive() and timeout is not None:
                raise subprocess.TimeoutExpired("worker event readers", timeout)
        return exit_code

    def _read_events(self, stdin_payload: str | None = None) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        stderr_tail: deque[str] = deque(maxlen=16)
        stderr_pipe = process.stderr

        def drain_stderr() -> None:
            if stderr_pipe is not None:
                for chunk in iter(lambda: stderr_pipe.read(4096), ""):
                    stderr_tail.append(chunk)

        stderr_reader = threading.Thread(target=drain_stderr, daemon=True)
        stderr_reader.start()
        terminal = False
        protocol_failure: str | None = None
        try:
            if stdin_payload is not None:
                if process.stdin is None:
                    raise ValueError("scenario request input pipe is unavailable")
                process.stdin.write(stdin_payload)
                process.stdin.close()
            for line in process.stdout:
                if terminal:
                    raise ValueError("worker emitted an event after its terminal event")
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("worker event must be a JSON object")
                event = WorkerEvent.from_json(value)
                if event.run_id != self._run_id:
                    raise ValueError("worker event belongs to another Run")
                if event.sequence != self._last_sequence + 1:
                    raise ValueError("worker event sequence gap")
                self._last_sequence = event.sequence
                terminal = event.type is WorkerEventType.TERMINAL
                self._events.put(event)
        except (OSError, json.JSONDecodeError, ValueError) as error:
            self.cancel()
            protocol_failure = f"worker protocol failure: {error}"
            terminal = True
        process.wait()
        stderr_reader.join(timeout=2)
        if stderr_reader.is_alive():
            self.cancel()
            stderr_reader.join(timeout=3)
        if protocol_failure is not None:
            self._queue_interrupted(protocol_failure)
        elif not terminal:
            detail = "worker exited without a terminal event"
            stderr = "".join(stderr_tail).strip()
            if stderr:
                detail = f"{detail}: {stderr}"
            self._queue_interrupted(detail)

    def _queue_interrupted(self, message: str) -> None:
        if self._run_id is None:
            return
        self._last_sequence += 1
        self._events.put(
            WorkerEvent(
                self._run_id,
                self._last_sequence,
                _utc_now(),
                WorkerEventType.TERMINAL,
                RunState.INTERRUPTED,
                message,
            )
        )
        if self._study_root is not None:
            with StudyRepository.open(self._study_root) as repository:
                run = repository.get_run(self._run_id)
                if run is not None and run.state not in {
                    RunState.COMPLETED,
                    RunState.FAILED,
                    RunState.CANCELLED,
                    RunState.INTERRUPTED,
                }:
                    repository.update_run(
                        replace(
                            run,
                            state=RunState.INTERRUPTED,
                            finished_at=_utc_now(),
                        )
                    )


class ForwardAnalysisWorkerManager(ScenarioWorkerManager):
    """Run one ensemble or Monte Carlo execution in an isolated process."""

    def __init__(self) -> None:
        super().__init__("kinedym.gui.forward_worker")


class EstimationAnalysisWorkerManager(ScenarioWorkerManager):
    """Run one estimation execution in an isolated process."""

    def __init__(self) -> None:
        super().__init__("kinedym.gui.estimation_worker")


class PosteriorPredictiveWorkerManager(ScenarioWorkerManager):
    """Run one pinned posterior prediction in an isolated process."""

    def __init__(self) -> None:
        super().__init__("kinedym.gui.posterior_predictive_worker")


def _worker_command(worker_module: str, request: ScenarioWorkerRequest) -> list[str]:
    serialized = (
        "--request-stdin"
        if request.source_text is not None
        or request.run_overrides
        or request.replay is not None
        else json.dumps(request.to_json(), separators=(",", ":"))
    )
    if hasattr(sys, "_MEIPASS"):
        return [sys.executable, "--internal-worker", worker_module, serialized]
    return [sys.executable, "-m", worker_module, serialized]


def _require_text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("worker event field must be text")
    return value


def _optional_integer(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"worker event {name} must be non-negative")
    return value


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _terminate_after_grace(process: subprocess.Popen[str]) -> None:
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=2)
    if sys.platform == "linux":
        if process.poll() is None:
            process.kill()
    elif sys.platform != "win32":
        # Descendants can retain pipes after the group leader exits.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
