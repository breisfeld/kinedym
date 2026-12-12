"""Located numerical literals for forward tasks."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Set

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.ir import ExpressionIR, ForwardNumericalSettingIR, NameIR, NumberIR
from kinedym.native_tolerance_authoring import state_tolerance
from kinedym.parser.execution import FORWARD_INTEGRATION_OPTIONS, read_setting_call
from kinedym.parser.nodes import BlockNode, StatementNode
from kinedym.solver_tolerances import ToleranceQuantity
from kinedym.units import UnitSystem

_STEPS = {"first_step", "fixed_step", "max_step", "min_step"}
_INTEGERS = {"lband", "uband", "initial_intervals", "max_refinements", "max_points"}
_OPTIONAL_LITERALS = {
    "solver.fixed_step": "adaptive",
    "solver.first_step": "none",
    "solver.max_step": "infinity",
    "solver.lband": "none",
    "solver.uband": "none",
    "metric.max_step": "none",
}
_METRIC_OPTIONS = {
    "adaptive": {
        "rtol",
        "atol",
        "initial_intervals",
        "max_refinements",
        "max_points",
        "max_step",
    }
}


def read_forward_numerics(
    task: BlockNode, time_unit: str, units: UnitSystem, diagnostics: list[Diagnostic]
) -> tuple[ForwardNumericalSettingIR, ...]:
    return (
        *_read_numerics(
            task,
            time_unit,
            units,
            diagnostics,
            name="integration",
            prefix="solver",
            choices=FORWARD_INTEGRATION_OPTIONS,
        ),
        *read_metric_grid(task, time_unit, units, diagnostics),
    )


def is_metric_grid_declaration(item: BlockNode | StatementNode) -> bool:
    return _is_declaration(item, "metric_grid")


def read_metric_grid(
    task: BlockNode, time_unit: str, units: UnitSystem, diagnostics: list[Diagnostic]
) -> tuple[ForwardNumericalSettingIR, ...]:
    return _read_numerics(
        task,
        time_unit,
        units,
        diagnostics,
        name="metric_grid",
        prefix="metric",
        choices=_METRIC_OPTIONS,
    )


def _is_declaration(item: BlockNode | StatementNode, name: str) -> bool:
    if isinstance(item, BlockNode):
        return item.kind == name
    return bool(item.tokens and item.tokens[0].text == name)


def _read_numerics(
    task: BlockNode,
    time_unit: str,
    units: UnitSystem,
    diagnostics: list[Diagnostic],
    *,
    name: str,
    prefix: str,
    choices: Mapping[str, Set[str]],
) -> tuple[ForwardNumericalSettingIR, ...]:
    call = read_setting_call(task, name, tuple(choices), diagnostics)
    if call is None:
        return ()
    settings: list[ForwardNumericalSettingIR] = []
    if prefix == "solver":
        settings.append(
            ForwardNumericalSettingIR("solver.backend", call.name, call.span)
        )
    for option, expression in call.named_arguments.items():
        try:
            if option not in choices[call.name]:
                raise ValueError(f"unknown {name} option {option!r} for {call.name}")
            key = f"{prefix}.{option}"
            value = read_numerical_value(key, option, expression, time_unit, units)
        except ValueError as error:
            diagnostics.append(
                Diagnostic(
                    "CHECK118",
                    DiagnosticSeverity.ERROR,
                    str(error),
                    expression.span,
                )
            )
        else:
            settings.append(ForwardNumericalSettingIR(key, value, expression.span))
    return tuple(settings)


def read_numerical_value(
    key: str, option: str, expression: ExpressionIR, time_unit: str, units: UnitSystem
) -> str | int | float | bool:
    if isinstance(expression, NameIR) and len(expression.parts) == 1:
        literal = expression.parts[0]
        if option == "method" or _OPTIONAL_LITERALS.get(key) == literal:
            return literal
        if option == "vectorized" and literal in {"true", "false"}:
            return literal == "true"
    if key == "solver.atol":
        tolerance = state_tolerance(expression)

        def magnitude(value: float | ToleranceQuantity) -> float:
            if isinstance(value, ToleranceQuantity):
                raise ValueError("forward atol uses magnitudes in each state's unit")
            return value

        if isinstance(tolerance, Mapping):
            return json.dumps(
                {name: magnitude(value) for name, value in tolerance.items()},
                sort_keys=True,
            )
        if isinstance(tolerance, float | ToleranceQuantity):
            return magnitude(tolerance)
        return json.dumps([magnitude(value) for value in tolerance])
    if (
        option in {"method", "vectorized"}
        or not isinstance(expression, NumberIR)
        or not math.isfinite(expression.value)
    ):
        raise ValueError(f"invalid value for {key}")
    value = expression.value
    if expression.unit is not None:
        if option not in _STEPS:
            raise ValueError(f"{key} uses a unitless number")
        value *= units.conversion_factor(expression.unit, time_unit)
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite in [{time_unit}]")
    if option in _INTEGERS:
        if not value.is_integer():
            raise ValueError(f"{key} requires a whole number")
        return int(value)
    return value
