"""Isolated worker entry point for posterior-predictive Runs."""

from __future__ import annotations

import json
import sys

from kinedym.gui.scenario_worker import EventWriter, _submission_request
from kinedym.gui.worker_protocol import WorkerEventType
from kinedym.numerical_configuration import NUMERICAL_SETTINGS
from kinedym.posterior_predictive_execution import (
    PosteriorPredictiveExecutionService,
)
from kinedym.study_models import RunState


def main(arguments: list[str] | None = None) -> int:
    supplied = sys.argv[1:] if arguments is None else arguments
    if len(supplied) != 1:
        print("posterior-predictive worker requires one JSON request", file=sys.stderr)
        return 2
    try:
        submission = _submission_request(supplied[0])
        run_id = submission.run_id
        root = submission.study_root
        configuration_id = submission.configuration_id
        variant_id = submission.variant_id
        simulation_name = submission.simulation_name
        notes = submission.notes
        if submission.source_text is not None or any(
            item.name not in NUMERICAL_SETTINGS for item in submission.run_overrides
        ):
            raise ValueError("posterior predictions require their pinned saved inputs")
        if variant_id is not None:
            raise ValueError("posterior-predictive worker does not accept variants")
    except (json.JSONDecodeError, ValueError) as error:
        print(f"invalid posterior-predictive worker request: {error}", file=sys.stderr)
        return 2
    writer = EventWriter(run_id)
    writer.emit(WorkerEventType.ACCEPTED, state=RunState.QUEUED)
    writer.emit(
        WorkerEventType.STATE,
        state=RunState.VALIDATING,
        message="Verifying the pinned estimation Run and posterior artifact.",
    )
    writer.emit(
        WorkerEventType.STATE,
        state=RunState.RUNNING,
        message="Starting isolated posterior-predictive execution.",
    )
    writer.emit(WorkerEventType.PROGRESS, completed=0, total=1)
    try:
        PosteriorPredictiveExecutionService().execute(
            root,
            configuration_id,
            run_id=run_id,
            simulation_name=simulation_name,
            notes=notes,
            expected_generation=submission.expected_generation,
            run_overrides=submission.run_overrides,
        )
    except (OSError, RuntimeError, ValueError) as error:
        writer.emit(
            WorkerEventType.TERMINAL,
            state=RunState.FAILED,
            message=f"posterior prediction failed: {error}",
        )
        return 1
    writer.emit(WorkerEventType.PROGRESS, completed=1, total=1)
    writer.emit(
        WorkerEventType.LOG,
        message="Predictive result and exact posterior dependency were committed.",
    )
    writer.emit(
        WorkerEventType.TERMINAL,
        state=RunState.COMPLETED,
        message="Run completed.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
