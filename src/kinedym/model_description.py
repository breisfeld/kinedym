"""Read-only views of the checked model and its named scenario settings."""

from kinedym.expression_format import expression_label, human_expression_label
from kinedym.ir import ModelIR, OutputIR, ProgramIR, ScenarioTaskIR
from kinedym.presentation import quantity_label
from kinedym.units import display_unit_text


def model_description_lines(model: ModelIR) -> tuple[str, ...]:
    """Describe the expressions and balances used by the numerical backends."""
    lines = [
        f"model {model.name}",
        f"  time unit: {display_unit_text(model.time_unit)}",
    ]
    if model.compartments:
        lines.append("  compartments:")
        for compartment in model.compartments:
            volume = (
                ""
                if compartment.volume is None
                else f", volume = {human_expression_label(compartment.volume)}"
            )
            lines.append(f"    {compartment.name}{volume}")
    if model.parameters:
        lines.append("  parameters:")
        for parameter in model.parameters:
            name = quantity_label(parameter.name, parameter.unit)
            expression = human_expression_label(parameter.expression)
            lines.append(f"    {name} = {expression}")
    if model.derived_values:
        lines.append("  derived:")
        for derived in model.derived_values:
            name = quantity_label(derived.name, derived.inferred_unit)
            lines.append(f"    {name} = {human_expression_label(derived.expression)}")
    if model.states:
        lines.append("  states:")
        for state in model.states:
            name = quantity_label(state.name, state.unit)
            initial = human_expression_label(state.initial)
            lines.append(f"    {name}, initial = {initial}")
    if model.equations:
        lines.append("  balances:")
        for equation in model.equations:
            expression = " + ".join(
                human_expression_label(term) for term in equation.terms
            )
            lines.append(f"    d({equation.target})/dt = {expression}")
    if model.events:
        lines.append("  scheduled actions:")
        for event in model.events:
            action = (
                "spikes" if event.input_schedule is not None else event.operation.value
            )
            if event.input_schedule is not None:
                timing = quantity_label(
                    f"{len(event.input_schedule.rows)} input rows",
                    event.input_schedule.time_unit or model.time_unit,
                )
            elif event.time is not None:
                timing = f"at {human_expression_label(event.time)}"
            elif event.start is not None:
                timing = f"from {human_expression_label(event.start)}"
                if event.interval is not None:
                    timing += f" every {human_expression_label(event.interval)}"
                if event.until is not None:
                    timing += f" until {human_expression_label(event.until)}"
            else:
                timing = "scheduled"
            value = (
                f", value = {human_expression_label(event.value)}"
                if event.value is not None
                else ""
            )
            lines.append(
                f"    {event.name}: {event.operation.value} {event.target} "
                f"({action}, {timing}{value})"
            )
    if model.root_events:
        lines.append("  root actions:")
        for root_event in model.root_events:
            suffix = ", terminal" if root_event.terminal else ""
            condition = human_expression_label(root_event.condition)
            lines.append(
                f"    {root_event.name}: when {condition} "
                f"({root_event.direction.value}{suffix})"
            )
            for reset in root_event.resets:
                lines.append(
                    f"      reset: {reset.operation.value} {reset.target} "
                    f"by {human_expression_label(reset.value)}"
                )
    if model.outputs:
        lines.append("  reports:")
        lines.extend(
            f"    {report_description(output, model.time_unit)}"
            for output in model.outputs
        )
    return tuple(lines)


def report_description(output: OutputIR, time_unit: str) -> str:
    expression = ", ".join(
        human_expression_label(value) for value in output.expressions
    )
    name = output.name
    canonical = ", ".join(expression_label(value) for value in output.expressions)
    label = (
        expression if name is None or name == canonical else f"{name} = {expression}"
    )
    label = quantity_label(label, output.unit)
    if output.at_times:
        grid = ", ".join(human_expression_label(value) for value in output.at_times)
    elif output.points is not None and output.until is not None:
        grid = f"{output.points} points until {human_expression_label(output.until)}"
    elif output.every is not None and output.until is not None:
        every = human_expression_label(output.every)
        until = human_expression_label(output.until)
        grid = f"every {every} until {until}"
    else:
        grid = "default grid"
    return f"{label} at {grid} ({display_unit_text(output.schedule_unit or time_unit)})"


def scenario_description_lines(task: ScenarioTaskIR, time_unit: str) -> tuple[str, ...]:
    lines: list[str] = []
    if task.parameter_overrides:
        lines.append("    parameter overrides:")
        lines.extend(
            f"      {name} = {human_expression_label(expression)}"
            for name, expression in task.parameter_overrides.items()
        )
    if task.reports:
        lines.append("    reports:")
        lines.extend(
            f"      {report_description(output, time_unit)}" for output in task.reports
        )
    if (schedule := task.output_schedule) is not None:
        if schedule.times:
            grid = ", ".join(human_expression_label(time) for time in schedule.times)
        elif schedule.until is not None:
            end = human_expression_label(schedule.until)
            if schedule.every is not None:
                grid = f"every {human_expression_label(schedule.every)} until {end}"
            else:
                grid = f"{schedule.points} points until {end}"
        else:
            grid = "default grid"
        lines.append(f"    Model output schedule · {grid}")
    return tuple(lines)


def describe_models(program: ProgramIR) -> str:
    """Render models and model-specific scenario settings for Workbench."""
    lines: list[str] = []
    for model in program.models:
        if lines:
            lines.append("")
        lines.extend(model_description_lines(model))
        for task in program.scenario_tasks:
            if task.model != model.name:
                continue
            scenario_lines = scenario_description_lines(task, model.time_unit)
            if scenario_lines:
                lines.extend(("", f"  scenario {task.name}", *scenario_lines))
    return "\n".join(lines)
