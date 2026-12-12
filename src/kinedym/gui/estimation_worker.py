"""Isolated worker entry point for estimation Runs."""

from __future__ import annotations

import json
import sys

from kinedym.backends.native_ode import NativeOdeError
from kinedym.estimation_execution import EstimationAnalysisExecutionService
from kinedym.gui.scenario_worker import EventWriter, _submission_request
from kinedym.gui.worker_protocol import WorkerEventType
from kinedym.study_models import RunState


def main(arguments: list[str] | None = None) -> int:
    supplied = sys.argv[1:] if arguments is None else arguments
    if len(supplied) != 1:
        print("estimation worker requires one JSON request", file=sys.stderr)
        return 2
    try:
        submission = _submission_request(supplied[0])
        run_id = submission.run_id
        root = submission.study_root
        configuration_id = submission.configuration_id
        variant_id = submission.variant_id
        simulation_name = submission.simulation_name
        notes = submission.notes
        if variant_id is not None:
            raise ValueError("estimation worker does not yet accept variants")
    except (json.JSONDecodeError, ValueError) as error:
        print(f"invalid estimation worker request: {error}", file=sys.stderr)
        return 2
    writer = EventWriter(run_id)
    writer.emit(WorkerEventType.ACCEPTED, state=RunState.QUEUED)
    writer.emit(
        WorkerEventType.STATE,
        state=RunState.VALIDATING,
        message="Resolving estimation task and immutable data mappings.",
    )
    writer.emit(
        WorkerEventType.STATE,
        state=RunState.RUNNING,
        message="Starting isolated checkpointed estimation.",
    )
    writer.emit(WorkerEventType.PROGRESS, completed=0, total=1)
    try:
        execution = EstimationAnalysisExecutionService().execute(
            root,
            configuration_id,
            run_id=run_id,
            simulation_name=simulation_name,
            notes=notes,
            expected_generation=submission.expected_generation,
            source_text=submission.source_text,
            run_overrides=submission.run_overrides,
        )
    except (NativeOdeError, OSError, RuntimeError, ValueError) as error:
        writer.emit(
            WorkerEventType.TERMINAL,
            state=RunState.FAILED,
            message=f"estimation failed: {error}",
        )
        return 1
    writer.emit(WorkerEventType.PROGRESS, completed=1, total=1)
    qualification = execution.inference_qualification.value
    writer.emit(
        WorkerEventType.LOG,
        message=f"Estimation artifacts committed; inference {qualification}.",
    )
    writer.emit(
        WorkerEventType.TERMINAL,
        state=RunState.COMPLETED,
        message=f"Completed · inference {qualification}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
