"""Write scenario schedules and solver settings into DSL declarations."""

from collections.abc import Mapping

from kinedym.analysis_metrics import scenario_metric_times
from kinedym.numerical_configuration import numerical_options
from kinedym.parser.execution import (
    SCENARIO_INTEGRATION_OPTIONS,
    SCENARIO_STEP_OPTIONS,
)
from kinedym.parser.forward_numerics import is_metric_grid_declaration
from kinedym.parser.nodes import BlockNode
from kinedym.parser.scenario_reports import metric_times_statement
from kinedym.scenario_configuration import DenseMetricPreview, ScenarioPreview
from kinedym.scenario_runtime import ScenarioTimeGrid, checked_scenario_program
from kinedym.source import SourceFile
from kinedym.study_models import ConfigurationValue
from kinedym.task_settings_edit import (
    CallSettings,
    edited_text,
    task_block,
    task_blocks,
    task_statements,
)


def scenario_solver_source(
    source: SourceFile,
    task_name: str,
    time_unit: str,
    values: tuple[ConfigurationValue, ...],
) -> str:
    task = task_block(source, "scenario", task_name)
    statements = task_statements(task)
    integration = CallSettings.read("integration", statements, source, default="scipy")
    updates = _solver_literals(values, time_unit)
    closing = task.span.end.offset - 1
    before = task.body[0].span if task.body else source.span(closing, closing)
    return edited_text(source, integration.edits(source, updates, before=before))


def named_scenario_source(
    source: SourceFile,
    grid: ScenarioTimeGrid,
    solver_values: tuple[ConfigurationValue, ...],
    *,
    dense_metrics: DenseMetricPreview | None = None,
) -> tuple[str, str]:
    """Append a scenario that samples the same direct grid."""
    model, program, _ = checked_scenario_program(source)
    task_name = _scenario_name(
        "Simulation", {task.name for task in program.scenario_tasks}
    )
    unit = grid.time_unit
    if grid.fallback_points is not None:
        schedule = f"points {grid.fallback_points} until {grid.last_time!r} [{unit}]"
    else:
        times = ", ".join(repr(time) for time in grid.explicit_times)
        schedule = f"[{unit}]({times})"
    options = ", ".join(
        f"{name} = {value}"
        for name, value in _solver_literals(solver_values, unit).items()
        if value
    )
    integration = f"  integration = scipy({options})\n" if options else ""
    times = f"  times = {schedule}\n"
    metric_declarations = ""
    if dense_metrics is not None:
        metric_declarations = _dense_metric_declarations(source, dense_metrics, unit)
    task = (
        f"scenario {task_name} for {model.name} {{\n"
        f"{times}{integration}{metric_declarations}}}\n"
    )
    return task_name, _append_scenario(source.text, task)


def _dense_metric_declarations(
    source: SourceFile, preview: DenseMetricPreview, time_unit: str
) -> str:
    original = task_block(source, "scenario", preview.task.name)
    bounds = metric_times_statement(original)
    declarations: list[str] = []
    if bounds is not None:
        declarations.append(
            source.text[bounds.span.start.offset : bounds.span.end.offset]
        )
    elif scenario_metric_times(preview.task):
        anchors = ", ".join(repr(time) for time in preview.anchors)
        declarations.append(f"metric_times = [{time_unit}]({anchors})")
    declarations.extend(
        source.text[item.span.start.offset : item.span.end.offset]
        for item in original.body
        if is_metric_grid_declaration(item)
        or (isinstance(item, BlockNode) and item.kind in {"metrics", "overrides"})
    )
    return "".join(f"  {item}\n" for item in declarations)


def variant_scenario_source(
    source: SourceFile, preview: ScenarioPreview
) -> tuple[str, str]:
    """Copy the selected task and write effective solver overrides into the copy."""
    base_name = preview.configuration.task.name
    tasks = task_blocks(source, "scenario")
    original = next((task for task in tasks if task.name == base_name), None)
    if original is None:
        raise ValueError(f"The open model source does not declare {base_name}.")
    name = _scenario_name(f"{base_name}Variant", {task.name for task in tasks})
    token = original.header[1].span
    body = (
        source.text[original.span.start.offset : token.start.offset]
        + name
        + source.text[token.end.offset : original.span.end.offset]
    )
    overrides = tuple(
        ConfigurationValue(item.name, item.value, item.unit)
        for item in preview.fields
        if item.name in SCENARIO_INTEGRATION_OPTIONS
        and item.origin not in {"model", "engine_default"}
    )
    if not any(item.name == "min_step" for item in preview.fields):
        overrides += (ConfigurationValue("min_step", 0.0),)
    task = scenario_solver_source(
        SourceFile(source.filename, body), name, preview.preflight.time_unit, overrides
    )
    return name, _append_scenario(source.text, task + "\n")


def _scenario_name(stem: str, used: set[str | None]) -> str:
    name = stem
    suffix = 2
    while name in used:
        name = f"{stem}{suffix}"
        suffix += 1
    return name


def _append_scenario(source: str, task: str) -> str:
    separator = "\n" if source.endswith("\n") else "\n\n"
    return source + separator + task


def _solver_literals(
    values: tuple[ConfigurationValue, ...], time_unit: str
) -> dict[str, str]:
    updates: dict[str, str] = {}
    for item in values:
        name, value = item.name, item.value
        if name not in SCENARIO_INTEGRATION_OPTIONS:
            raise ValueError(f"{name} is not authored in scenario integration.")
        if value in ("adaptive", "infinity") or (name == "min_step" and value == 0):
            updates[name] = ""
        elif name in SCENARIO_STEP_OPTIONS:
            updates[name] = f"{value} [{time_unit}]"
        elif name == "atol" and isinstance(value, str):
            solver, _ = numerical_options((ConfigurationValue("solver.atol", value),))
            atol = solver.atol
            if isinstance(atol, Mapping):
                rows = ", ".join(
                    f"{state} -> {amount}" for state, amount in atol.items()
                )
                updates[name] = f"tolerances({rows})"
            elif isinstance(atol, float):
                updates[name] = str(atol)
            else:
                updates[name] = f"vector({', '.join(map(str, atol))})"
        elif isinstance(value, bool):
            updates[name] = str(value).lower()
        else:
            updates[name] = str(value)
    return updates
