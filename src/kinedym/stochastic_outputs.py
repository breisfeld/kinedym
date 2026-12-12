"""Run-local random output draws, independent of ODE stepping and fit targets."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from kinedym.ir import (
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    UnaryOpIR,
    UnitAnnotatedIR,
)

if TYPE_CHECKING:
    from kinedym.backends.scipy import ScipySolverOptions
    from kinedym.ir import MetricIR

RANDOM_FUNCTIONS = frozenset({"normal_random", "uniform_random"})
OUTPUT_FUNCTIONS = RANDOM_FUNCTIONS | {"previous_output"}


@dataclass
class OutputContext:
    rng: np.random.Generator
    previous: dict[str, float] = field(default_factory=dict)


_CONTEXT: ContextVar[OutputContext | None] = ContextVar(
    "kinedym_output_rng", default=None
)


@contextmanager
def output_context(seed: int = 0) -> Iterator[OutputContext]:
    context = OutputContext(np.random.default_rng(seed))
    token = _CONTEXT.set(context)
    try:
        yield context
    finally:
        _CONTEXT.reset(token)


def commit_outputs(values: Mapping[str, float]) -> None:
    context = _CONTEXT.get()
    if context is not None:
        context.previous.update(values)


def previous_output(name: str) -> float:
    context = _CONTEXT.get()
    return 0.0 if context is None else context.previous.get(name, 0.0)


def normal_random(mean: float, sd: float) -> float:
    if not math.isfinite(mean) or not math.isfinite(sd) or sd < 0:
        raise ValueError("normal_random requires a finite mean and nonnegative SD")
    context = _CONTEXT.get()
    # Structural RHS and initial-value bookkeeping use conditional means.
    # validate_output_dependencies rejects stochastic feedback into dynamics.
    return mean if context is None or sd == 0 else float(context.rng.normal(mean, sd))


def uniform_random(lower: float, upper: float) -> float:
    if not math.isfinite(lower) or not math.isfinite(upper) or upper < lower:
        raise ValueError("uniform_random requires finite ordered bounds")
    context = _CONTEXT.get()
    return (
        lower / 2 + upper / 2
        if context is None
        else lower
        if lower == upper
        else float(context.rng.uniform(lower, upper))
    )


def output_calls(expression: ExpressionIR) -> Iterator[FunctionCallIR]:
    if isinstance(expression, FunctionCallIR):
        if expression.name in OUTPUT_FUNCTIONS:
            yield expression
        for argument in (*expression.arguments, *expression.named_arguments.values()):
            yield from output_calls(argument)
    elif isinstance(expression, BinaryOpIR):
        yield from output_calls(expression.left)
        yield from output_calls(expression.right)
    elif isinstance(expression, UnaryOpIR):
        yield from output_calls(expression.operand)
    elif isinstance(expression, UnitAnnotatedIR):
        yield from output_calls(expression.expression)


def structural_expressions(model: ModelIR) -> Iterator[ExpressionIR]:
    yield from (parameter.expression for parameter in model.parameters)
    yield from (state.initial for state in model.states)
    yield from (term for equation in model.equations for term in equation.terms)
    for output in model.outputs:
        yield from output.at_times
        for expression in (output.every, output.until):
            if expression is not None:
                yield expression
    for event in model.events:
        for expression in (
            event.value,
            event.time,
            event.start,
            event.interval,
            event.until,
        ):
            if expression is not None:
                yield expression
        if event.input_schedule is not None:
            yield from (value for row in event.input_schedule.rows for value in row)
    for root in model.root_events:
        yield root.condition
        yield from (reset.value for reset in root.resets)
    if model.discrete_system is not None:
        yield model.discrete_system.every
        yield from (update.expression for update in model.discrete_system.updates)


ENSEMBLE_OUTPUT_STREAM_POLICY = "PCG64 seeded by zero-based ensemble row index"
MONTE_CARLO_OUTPUT_STREAM_POLICY = (
    "PCG64 output seeds derived from root seed and draw index"
)


def has_random_outputs(model: ModelIR, metrics: Sequence[MetricIR] = ()) -> bool:
    return any(
        any(output_calls(expression))
        for expression in (
            *structural_expressions(model),
            *(metric.expression for metric in metrics),
            *(derived.expression for derived in model.derived_values),
            *(
                expression
                for output in model.outputs
                for expression in output.expressions
            ),
        )
    )


def validate_output_dependencies(model: ModelIR) -> None:
    from kinedym.checker.dependencies import expression_dependencies
    from kinedym.ir import NameIR

    if not has_random_outputs(model):
        return
    expressions = (
        *(derived.expression for derived in model.derived_values),
        *(expression for output in model.outputs for expression in output.expressions),
    )
    derived_names = {derived.name for derived in model.derived_values}
    for expression in expressions:
        for call in output_calls(expression):
            if call.name == "previous_output":
                if len(call.arguments) != 1 or not isinstance(
                    call.arguments[0], NameIR
                ):
                    raise ValueError("previous_output requires a derived output name")
                name = ".".join(call.arguments[0].parts)
                if name not in derived_names:
                    raise ValueError(f"unknown previous output {name!r}")
    random_names: set[str] = set()
    for derived in model.derived_values:
        if (
            any(output_calls(derived.expression))
            or expression_dependencies(derived.expression) & random_names
        ):
            random_names.add(derived.name)
    for expression in structural_expressions(model):
        if (
            any(output_calls(expression))
            or expression_dependencies(expression) & random_names
        ):
            raise ValueError(
                "random output functions cannot drive model parameters, "
                "initial states, or dynamics"
            )
    if model.events or model.root_events or model.discrete_system:
        raise ValueError(
            "random outputs with events or discrete updates are not yet supported"
        )


def point_metric_values(
    model: ModelIR,
    metrics: tuple[MetricIR, ...],
    parameters: Mapping[str, float],
    solver_options: ScipySolverOptions | None,
    seed: int,
) -> dict[str, float]:
    """Draw one shared output row per requested report time."""
    from kinedym.backends.scipy import (
        eval_expression,
        evaluate_derived,
        parameter_environment,
        solve_model,
    )

    if any(metric.time is None for metric in metrics):
        raise ValueError(
            "random outputs support point metrics; "
            "curve summaries require a deterministic model"
        )
    environment = parameter_environment(model, parameters)
    times = {
        metric.name: eval_expression(metric.time, environment)
        for metric in metrics
        if metric.time is not None
    }
    solution = solve_model(
        model, sorted(set(times.values())), parameters, solver_options=solver_options
    )
    results: dict[str, float] = {}
    with output_context(seed):
        for time, states in zip(solution.times, solution.values, strict=True):
            env = dict(environment)
            env["time"] = float(time)
            env.update(zip(solution.state_names, states, strict=True))
            evaluate_derived(model, env)
            for metric in metrics:
                if times[metric.name] == time:
                    result = (
                        eval_expression(metric.expression, env) * metric.result_scale
                    )
                    if not math.isfinite(result):
                        raise ValueError(
                            f"non-finite random output metric {metric.name!r}"
                        )
                    results[metric.name] = result
            commit_outputs(env)
    return results
