"""Move reviewed forward analysis overrides into their task declaration."""

from __future__ import annotations

import json

from kinedym.forward_analysis import (
    CONFIRMATION_BATCHES,
    CONFIRMATION_INPUTS,
    CONFIRMATION_TRAJECTORIES,
    REPLICATION_BASE_SAMPLES,
    REPLICATION_BUDGETS,
    REPLICATION_REPLICATES,
)
from kinedym.numerical_configuration import FORWARD_NUMERICAL_SETTINGS
from kinedym.parser.nodes import BlockNode
from kinedym.source import SourceFile
from kinedym.study_models import ConfigurationValue
from kinedym.task_settings_edit import (
    CallSettings,
    SettingsSourceEdit,
    edited_text,
    task_block,
    task_statements,
)

FORWARD_SOURCE_SETTINGS = (
    FORWARD_NUMERICAL_SETTINGS | CONFIRMATION_INPUTS | REPLICATION_BUDGETS
)


def forward_settings_source(
    source: SourceFile,
    kind: str,
    name: str,
    time_unit: str,
    values: tuple[ConfigurationValue, ...],
    *,
    backend: str,
) -> str:
    task = task_block(source, kind, name)
    statements = task_statements(task)
    anchor = task.body[0].span
    updates = {item.name: item.value for item in values}
    solver = _updates(updates, "solver", time_unit)
    metric = _updates(updates, "metric", time_unit)
    edits: list[SettingsSourceEdit] = []
    if solver or "solver.backend" in updates:
        integration = CallSettings.read(
            "integration", statements, source, default=backend
        )
        if backend == "lsoda":
            names = {"rtol", "atol", "max_step"}
            solver = {name: value for name, value in solver.items() if name in names}
            solver.update((name, "") for name in integration.options.keys() - names)
        if integration.tokens and integration.callee != backend:
            edits.append(SettingsSourceEdit(integration.tokens[0].span, backend))
        if not integration.tokens and not solver:
            # An explicit route also matters when all its options are defaults.
            start = anchor.start
            edits.append(
                SettingsSourceEdit(
                    source.span(start.offset, start.offset),
                    f"integration = {backend}()\n  ",
                )
            )
        else:
            edits.extend(integration.edits(source, solver, before=anchor))
    if metric:
        grid = CallSettings.read("metric_grid", statements, source, default="adaptive")
        edits.extend(grid.edits(source, metric, before=anchor))
    if CONFIRMATION_INPUTS & updates.keys():
        edits.extend(
            _assignments(
                source,
                task,
                {
                    "confirmation_trajectories": str(
                        updates[CONFIRMATION_TRAJECTORIES]
                    ),
                    "confirmation_batches": str(updates[CONFIRMATION_BATCHES]),
                },
            )
        )
    if REPLICATION_BUDGETS & updates.keys():
        design = next(
            item
            for item in task.body
            if isinstance(item, BlockNode) and item.kind == "design"
        )
        edits.extend(
            _assignments(
                source,
                design,
                {
                    "base_samples": str(updates[REPLICATION_BASE_SAMPLES]),
                    "scrambles": str(updates[REPLICATION_REPLICATES]),
                },
            )
        )
    return edited_text(source, tuple(edits))


def _updates(
    values: dict[str, str | int | float | bool], prefix: str, time_unit: str
) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in values.items():
        group, _, name = key.partition(".")
        if group != prefix or name == "backend":
            continue
        if value in ("none", "adaptive") and key in {
            "solver.first_step",
            "solver.fixed_step",
            "metric.max_step",
        }:
            result[name] = "adaptive" if name == "fixed_step" else "none"
            continue
        if key == "solver.atol" and isinstance(value, str):
            decoded: object = json.loads(value)
            if isinstance(decoded, dict):
                result[name] = (
                    "tolerances("
                    + ", ".join(
                        f"{state} -> {tolerance}"
                        for state, tolerance in decoded.items()
                    )
                    + ")"
                )
            elif isinstance(decoded, list):
                result[name] = "vector(" + ", ".join(map(str, decoded)) + ")"
            continue
        if name in {"max_step", "min_step", "fixed_step", "first_step"} and isinstance(
            value, (int, float)
        ):
            result[name] = f"{value} [{time_unit}]"
        else:
            result[name] = str(value).lower() if isinstance(value, bool) else str(value)
    return result


def _assignments(
    source: SourceFile, block: BlockNode, values: dict[str, str]
) -> tuple[SettingsSourceEdit, ...]:
    statements = {item.tokens[0].text: item for item in task_statements(block)}
    edits: list[SettingsSourceEdit] = []
    new: list[str] = []
    for name, value in values.items():
        statement = statements.get(name)
        if statement is None:
            new.append(f"{name} = {value}")
        else:
            edits.append(SettingsSourceEdit(statement.span, f"{name} = {value}"))
    if new:
        start = block.body[0].span.start
        indent = " " * (start.column - 1)
        edits.append(
            SettingsSourceEdit(
                source.span(start.offset, start.offset),
                ("\n" + indent).join(new) + "\n" + indent,
            )
        )
    return tuple(edits)
