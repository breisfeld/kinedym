"""Serializable numerical settings shared by tracked forward workflows."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Literal

from kinedym.backends._schedule import SOLVER_ATOL
from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.backends.scipy import ScipySolverOptions
from kinedym.ir import ForwardNumericalSettingIR
from kinedym.metric_resolution import MetricGridOptions, MetricSolverOptions
from kinedym.study_models import ConfigurationValue

NUMERICAL_SETTINGS = frozenset(
    f"{prefix}.{name}"
    for prefix, names in (
        (
            "solver",
            (
                "method",
                "rtol",
                "atol",
                "max_step",
                "min_step",
                "vectorized",
                "fixed_step",
                "first_step",
                "lband",
                "uband",
            ),
        ),
        (
            "metric",
            (
                "rtol",
                "atol",
                "initial_intervals",
                "max_refinements",
                "max_points",
                "max_step",
            ),
        ),
    )
    for name in names
)
FORWARD_NUMERICAL_SETTINGS = NUMERICAL_SETTINGS | {"solver.backend"}


def declared_numerical_values(
    settings: tuple[ForwardNumericalSettingIR, ...],
) -> tuple[ConfigurationValue, ...]:
    return tuple(ConfigurationValue(item.name, item.value) for item in settings)


def numerical_options(
    values: tuple[ConfigurationValue, ...],
) -> tuple[ScipySolverOptions, MetricGridOptions]:
    settings = {item.name: item.value for item in values}

    def number(name: str, default: float) -> float:
        value = settings.get(name, default)
        if value == "infinity":
            return math.inf
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric")
        return float(value)

    def optional_number(name: str) -> float | None:
        return (
            None
            if settings.get(name) in (None, "none", "adaptive")
            else number(name, 0)
        )

    def integer(name: str, default: int) -> int:
        value = settings.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        return value

    def optional_integer(name: str) -> int | None:
        return None if settings.get(name) in (None, "none") else integer(name, 0)

    method = settings.get("solver.method", "LSODA")
    if not isinstance(method, str):
        raise ValueError("solver.method must be text")
    atol: float | tuple[float, ...] | dict[str, float]
    raw_atol = settings.get("solver.atol", ScipySolverOptions().atol)
    if isinstance(raw_atol, str):
        decoded: object = json.loads(raw_atol)
        if isinstance(decoded, list) and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in decoded
        ):
            atol = tuple(float(item) for item in decoded)
        elif isinstance(decoded, dict) and all(
            isinstance(key, str)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            for key, value in decoded.items()
        ):
            atol = {key: float(value) for key, value in decoded.items()}
        else:
            raise ValueError(
                "solver.atol must be a scalar or JSON state tolerance array/map"
            )
    else:
        atol = number("solver.atol", SOLVER_ATOL)
    default_solver = ScipySolverOptions()
    default_metric = MetricGridOptions()
    vectorized = settings.get("solver.vectorized", False)
    if not isinstance(vectorized, bool):
        raise ValueError("solver.vectorized must be boolean")
    return (
        ScipySolverOptions(
            method=method,
            rtol=number("solver.rtol", default_solver.rtol),
            atol=atol,
            max_step=number("solver.max_step", math.inf),
            min_step=number("solver.min_step", 0.0),
            vectorized=vectorized,
            fixed_step=optional_number("solver.fixed_step"),
            first_step=optional_number("solver.first_step"),
            lband=optional_integer("solver.lband"),
            uband=optional_integer("solver.uband"),
        ),
        MetricGridOptions(
            rtol=number("metric.rtol", default_metric.rtol),
            atol=number("metric.atol", default_metric.atol),
            initial_intervals=integer(
                "metric.initial_intervals", default_metric.initial_intervals
            ),
            max_refinements=integer(
                "metric.max_refinements", default_metric.max_refinements
            ),
            max_points=integer("metric.max_points", default_metric.max_points),
            max_step=optional_number("metric.max_step"),
        ),
    )


def numerical_values(
    solver: ScipySolverOptions,
    metric: MetricGridOptions,
    *,
    include_step_control_defaults: bool = False,
) -> tuple[ConfigurationValue, ...]:
    if solver.jac is not None or solver.jac_sparsity is not None:
        raise ValueError(
            "tracked Runs require serializable numerical settings; "
            "Jacobian callbacks/matrices are unsupported"
        )
    atol = solver.atol
    encoded_atol: float | str
    if isinstance(atol, (int, float)):
        encoded_atol = float(atol)
    elif isinstance(atol, Mapping):
        encoded_atol = json.dumps(dict(atol), sort_keys=True)
    else:
        encoded_atol = json.dumps(list(atol))
    return (
        ConfigurationValue("solver.method", solver.method),
        ConfigurationValue("solver.rtol", solver.rtol),
        ConfigurationValue("solver.atol", encoded_atol),
        ConfigurationValue(
            "solver.max_step",
            "infinity" if math.isinf(solver.max_step) else solver.max_step,
        ),
        ConfigurationValue(
            "solver.fixed_step",
            "adaptive" if solver.fixed_step is None else solver.fixed_step,
        ),
        ConfigurationValue(
            "solver.first_step",
            "none" if solver.first_step is None else solver.first_step,
        ),
        ConfigurationValue(
            "solver.lband", "none" if solver.lband is None else solver.lband
        ),
        ConfigurationValue(
            "solver.uband", "none" if solver.uband is None else solver.uband
        ),
        *(
            (ConfigurationValue("solver.min_step", solver.min_step),)
            if solver.min_step or include_step_control_defaults
            else ()
        ),
        *(
            (ConfigurationValue("solver.vectorized", solver.vectorized),)
            if solver.vectorized or include_step_control_defaults
            else ()
        ),
        ConfigurationValue("metric.rtol", metric.rtol),
        ConfigurationValue("metric.atol", metric.atol),
        ConfigurationValue("metric.initial_intervals", metric.initial_intervals),
        ConfigurationValue("metric.max_refinements", metric.max_refinements),
        ConfigurationValue("metric.max_points", metric.max_points),
        ConfigurationValue(
            "metric.max_step", "none" if metric.max_step is None else metric.max_step
        ),
    )


def resolved_numerical_values(
    values: tuple[ConfigurationValue, ...],
) -> tuple[ConfigurationValue, ...]:
    return numerical_values(*numerical_options(values))


def _forward_backend(
    values: tuple[ConfigurationValue, ...],
    solver: ScipySolverOptions,
    default: Literal["lsoda", "scipy"],
) -> Literal["lsoda", "scipy"]:
    selected = next(
        (value.value for value in values if value.name == "solver.backend"), None
    )
    scipy_controls = (
        solver.method != "LSODA"
        or solver.fixed_step is not None
        or solver.first_step is not None
        or solver.lband is not None
        or solver.min_step > 0
        or solver.vectorized
    )
    if selected is None:
        return "scipy" if scipy_controls else default
    if selected == "scipy":
        return "scipy"
    if selected != "lsoda":
        raise ValueError("solver.backend must be lsoda or scipy")
    if scipy_controls:
        raise ValueError("select solver.backend = scipy to use SciPy solver controls")
    return "lsoda"


def resolved_forward_numerical_values(
    values: tuple[ConfigurationValue, ...],
    *,
    default: Literal["lsoda", "scipy"],
) -> tuple[ConfigurationValue, ...]:
    solver, metric = numerical_options(values)
    return (
        *numerical_values(solver, metric),
        ConfigurationValue("solver.backend", _forward_backend(values, solver, default)),
    )


def forward_numerical_options(
    values: tuple[ConfigurationValue, ...],
    *,
    default: Literal["lsoda", "scipy"] = "scipy",
) -> tuple[MetricSolverOptions, MetricGridOptions]:
    solver, metric = numerical_options(values)
    # Captured forward Runs without a backend field predate native execution.
    if _forward_backend(values, solver, default) == "scipy":
        return solver, metric
    return (
        NativeValueSolverOptions(
            rtol=solver.rtol,
            atol=solver.atol,
            max_step=None if math.isinf(solver.max_step) else solver.max_step,
        ),
        metric,
    )
