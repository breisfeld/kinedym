"""Isolated scenario worker that translates CLI JSON into typed events."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from kinedym.backends.native_ode import NativeOdeError
from kinedym.gui.worker_protocol import (
    ScenarioWorkerRequest,
    WorkerEvent,
    WorkerEventType,
)
from kinedym.scenario_configuration import ResolvedField, ScenarioConfigurationService
from kinedym.scenario_execution import ScenarioExecutionService
from kinedym.scenario_replay import ScenarioReplayService
from kinedym.scenario_runtime import EXECUTION_ERRORS
from kinedym.study_models import ConfigurationValue, RunState, ScenarioReplayApproval


class EventWriter:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.sequence = 0

    def emit(
        self,
        event_type: WorkerEventType,
        *,
        state: RunState | None = None,
        message: str | None = None,
        completed: int | None = None,
        total: int | None = None,
    ) -> None:
        event = WorkerEvent(
            self.run_id,
            self.sequence,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            event_type,
            state,
            message,
            completed,
            total,
        )
        self.sequence += 1
        print(json.dumps(event.to_json(), separators=(",", ":")), flush=True)


def main(arguments: list[str] | None = None) -> int:
    supplied = sys.argv[1:] if arguments is None else arguments
    if len(supplied) != 1:
        print("scenario worker requires one JSON request", file=sys.stderr)
        return 2
    try:
        submission = _submission_request(supplied[0], allow_replay=True)
    except (json.JSONDecodeError, ValueError) as error:
        print(f"invalid scenario worker request: {error}", file=sys.stderr)
        return 2
    run_id = submission.run_id
    root = Path(submission.study_root)
    configuration_id = submission.configuration_id
    variant_id = submission.variant_id
    simulation_name = submission.simulation_name
    notes = submission.notes
    source_text = submission.source_text
    run_overrides = submission.run_overrides
    expected_generation = submission.expected_generation
    writer = EventWriter(run_id)
    writer.emit(WorkerEventType.ACCEPTED, state=RunState.QUEUED)
    writer.emit(
        WorkerEventType.STATE,
        state=RunState.VALIDATING,
        message="Resolving configuration and checking pinned model source.",
    )
    if source_text is not None or run_overrides or submission.replay is not None:
        writer.emit(
            WorkerEventType.STATE,
            state=RunState.RUNNING,
            message="Capturing and executing the submitted model and settings.",
        )
        writer.emit(WorkerEventType.PROGRESS, completed=0, total=1)
        try:
            if submission.replay is not None:
                ScenarioReplayService().rerun_frozen(
                    root,
                    submission.replay,
                    run_id=run_id,
                    simulation_name=simulation_name,
                    notes=notes,
                )
            else:
                ScenarioExecutionService().execute(
                    root,
                    configuration_id,
                    variant_id=variant_id,
                    source_text=source_text,
                    run_overrides=run_overrides,
                    expected_generation=expected_generation,
                    run_id=run_id,
                    simulation_name=simulation_name,
                    notes=notes,
                )
        except (*EXECUTION_ERRORS, NativeOdeError) as error:
            writer.emit(
                WorkerEventType.TERMINAL,
                state=RunState.FAILED,
                message=f"scenario execution failed: {error}",
            )
            return 1
        writer.emit(WorkerEventType.PROGRESS, completed=1, total=1)
        writer.emit(
            WorkerEventType.TERMINAL, state=RunState.COMPLETED, message="Run completed."
        )
        return 0
    try:
        preview = ScenarioConfigurationService().resolve(
            root, configuration_id, variant_id, expected_generation=expected_generation
        )
        preview.preflight.require_ready()
        resolved = {field.name: field.value for field in preview.fields}
        # Record the saved grid settings; a DSL scenario task owns its own grid.
        task_bound = "task" in resolved
        points = resolved.get("points")
        until = resolved.get("until")
        command = _command(
            root,
            configuration_id,
            run_id,
            preview.fields,
            simulation_name,
            notes,
            points=None if task_bound or not isinstance(points, int) else points,
            until=(
                None
                if task_bound or isinstance(until, bool | str) or until is None
                else float(until)
            ),
            expected_generation=preview.configuration_generation,
        )
    except (OSError, ValueError, RuntimeError) as error:
        writer.emit(
            WorkerEventType.TERMINAL,
            state=RunState.FAILED,
            message=f"validation failed: {error}",
        )
        return 1
    writer.emit(
        WorkerEventType.STATE,
        state=RunState.RUNNING,
        message="Starting isolated SciPy scenario execution.",
    )
    writer.emit(WorkerEventType.PROGRESS, completed=0, total=1)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        message = _failure_message(result.stdout, result.stderr)
        writer.emit(WorkerEventType.TERMINAL, state=RunState.FAILED, message=message)
        return 1
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        writer.emit(
            WorkerEventType.TERMINAL,
            state=RunState.INTERRUPTED,
            message=f"CLI returned invalid JSON: {error}",
        )
        return 1
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        writer.emit(
            WorkerEventType.TERMINAL,
            state=RunState.FAILED,
            message="scenario CLI did not report success",
        )
        return 1
    writer.emit(WorkerEventType.PROGRESS, completed=1, total=1)
    writer.emit(
        WorkerEventType.LOG,
        message="Scenario result and provenance artifacts were committed.",
    )
    writer.emit(
        WorkerEventType.TERMINAL,
        state=RunState.COMPLETED,
        message="Run completed.",
    )
    return 0


def _submission_request(
    supplied: str, *, allow_replay: bool = False
) -> ScenarioWorkerRequest:
    payload: object = json.loads(
        sys.stdin.read() if supplied == "--request-stdin" else supplied
    )
    source_text: str | None = None
    run_overrides: tuple[ConfigurationValue, ...] = ()
    replay: ScenarioReplayApproval | None = None
    if isinstance(payload, dict):
        payload = payload.copy()
        if "replay" in payload:
            if not allow_replay:
                raise ValueError("this worker does not support frozen replay")
            raw_replay: object = payload.pop("replay")
            if not isinstance(raw_replay, Mapping) or not all(
                isinstance(key, str) for key in raw_replay
            ):
                raise ValueError("replay must be a frozen replay approval")
            replay = ScenarioReplayApproval.from_json(raw_replay)
        raw_source: object = payload.pop("source_text", None)
        if raw_source is not None and not isinstance(raw_source, str):
            raise ValueError("source_text must be text or null")
        source_text = raw_source
        raw_overrides: object = payload.pop("run_overrides", [])
        if not isinstance(raw_overrides, list):
            raise ValueError("run_overrides must be an array")
        overrides: list[ConfigurationValue] = []
        for item in raw_overrides:
            if not isinstance(item, Mapping) or not all(
                isinstance(key, str) for key in item
            ):
                raise ValueError("run overrides must be configuration objects")
            overrides.append(ConfigurationValue.from_json(item))
        run_overrides = tuple(overrides)
    expected_generation: int | None = None
    if isinstance(payload, dict) and "expected_generation" in payload:
        payload = payload.copy()
        generation: object = payload.pop("expected_generation")
        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 1
        ):
            raise ValueError("expected_generation must be a positive integer")
        expected_generation = generation
    run_id, root, configuration_id, variant_id, simulation_name, notes = _request(
        payload
    )
    if replay is not None and (
        configuration_id != replay.configuration_id
        or variant_id is not None
        or expected_generation is not None
        or source_text is not None
        or run_overrides
    ):
        raise ValueError("frozen replay cannot include mutable input overrides")
    return ScenarioWorkerRequest(
        run_id,
        str(root),
        configuration_id,
        variant_id,
        simulation_name,
        notes,
        expected_generation,
        source_text,
        run_overrides,
        replay,
    )


def _request(
    value: object,
) -> tuple[str, Path, str, str | None, str | None, str | None]:
    if not isinstance(value, dict) or set(value) != {
        "run_id",
        "study_root",
        "configuration_id",
        "variant_id",
        "simulation_name",
        "notes",
    }:
        raise ValueError("request fields do not match the worker schema")
    run_id = value["run_id"]
    root = value["study_root"]
    configuration_id = value["configuration_id"]
    variant_id = value["variant_id"]
    simulation_name = value["simulation_name"]
    notes = value["notes"]
    if not isinstance(run_id, str) or not isinstance(root, str):
        raise ValueError("run_id and study_root must be text")
    if not isinstance(configuration_id, str):
        raise ValueError("configuration_id must be text")
    if variant_id is not None and not isinstance(variant_id, str):
        raise ValueError("variant_id must be text or null")
    if simulation_name is not None and not isinstance(simulation_name, str):
        raise ValueError("simulation_name must be text or null")
    if notes is not None and not isinstance(notes, str):
        raise ValueError("notes must be text or null")
    UUID(run_id)
    UUID(configuration_id)
    if variant_id is not None:
        UUID(variant_id)
    return run_id, Path(root), configuration_id, variant_id, simulation_name, notes


def _command(
    root: Path,
    configuration_id: str,
    run_id: str,
    fields: tuple[ResolvedField, ...],
    simulation_name: str | None,
    notes: str | None,
    *,
    points: int | None,
    until: float | None = None,
    expected_generation: int | None = None,
) -> list[str]:
    values = {field.name: field.value for field in fields}
    command = _cli_command(
        [
            "study",
            "run",
            "--json",
            str(root),
            configuration_id,
            "--run-id",
            run_id,
            "--method",
            str(values["method"]),
            "--rtol",
            str(values["rtol"]),
            "--atol",
            str(values["atol"]),
        ]
    )
    if points is not None:
        command.extend(("--points", str(points)))
    if until is not None:
        command.extend(("--until", repr(until)))
    if "times" in values:
        command.extend(("--times", str(values["times"])))
    max_step = values["max_step"]
    if max_step != "infinity":
        command.extend(("--max-step", str(max_step)))
    command.extend(("--min-step", str(values.get("min_step", 0.0))))
    command.append("--vectorized" if values.get("vectorized") else "--no-vectorized")
    fixed_step = values["fixed_step"]
    if fixed_step != "adaptive":
        command.extend(("--fixed-step", str(fixed_step)))
    command.extend(("--dense-max-steps", str(values.get("dense_max_steps", 0))))
    if "dense_max_steps" in values:
        command.extend(("--dense-backend", str(values.get("dense_backend", "scipy"))))
        command.append(
            "--dense-metrics" if values.get("dense_metrics") else "--no-dense-metrics"
        )
    if simulation_name is not None:
        command.extend(("--simulation-name", simulation_name))
    if notes is not None:
        command.extend(("--notes", notes))
    if expected_generation is not None:
        command.extend(
            ("--expected-configuration-generation", str(expected_generation))
        )
    return command


def _cli_command(arguments: list[str]) -> list[str]:
    if hasattr(sys, "_MEIPASS"):
        return [sys.executable, "--internal-cli", *arguments]
    return [sys.executable, "-m", "kinedym.cli", *arguments]


def _failure_message(stdout: str, stderr: str) -> str:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        errors = payload.get("errors")
        if isinstance(errors, list) and all(isinstance(item, str) for item in errors):
            return "; ".join(errors)
    return stderr.strip() or "scenario CLI failed"


if __name__ == "__main__":
    raise SystemExit(main())
