from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, cast

from kinedym.backends._schedule import (
    WINDOW_COINCIDENCE_FRACTION,
    infusion_active,
    time_eq,
)
from kinedym.ir import (
    BinaryOpIR,
    DerivedIR,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    UnaryOpIR,
    UnitAnnotatedIR,
    UnitLiteralIR,
)

SHAPE_NAMES = frozenset(
    {"pulse", "step", "marker", "impulse", "exponential", "transit"}
)
SCHEDULE_NAMES = frozenset({"sequence", "repeat"})
PIECEWISE_GATE = "_piecewise_gate"
FORCING_NAMES = SHAPE_NAMES | SCHEDULE_NAMES | {PIECEWISE_GATE}
FORCING_TIMING_FIELDS = frozenset(
    {"start", "duration", "time", "every", "count", "previous"}
)
type ForcingSide = Literal["pre", "post"]
_BOUNDARY_SIDE: ContextVar[ForcingSide | None] = ContextVar(
    "forcing_boundary_side", default=None
)


@contextmanager
def forcing_boundary_side(side: ForcingSide | None) -> Iterator[None]:
    """Select the side of an exact boundary for curve readouts."""
    token = _BOUNDARY_SIDE.set(side)
    try:
        yield
    finally:
        _BOUNDARY_SIDE.reset(token)


def _window_active(
    time: float, start: float, end: float, side: ForcingSide | None
) -> bool:
    if side is None:
        return infusion_active(time, start, end)
    return start < time <= end if side == "pre" else start <= time < end


def _boundary_reached(time: float, boundary: float, pre: bool) -> bool:
    return time > boundary if pre else time >= boundary


def piecewise_boundary(
    call: FunctionCallIR,
    env: Mapping[str, float],
    evaluate: Callable[[ExpressionIR, Mapping[str, float]], float],
) -> float:
    """Resolve a row time and validate its order in the current parameter set."""
    start = evaluate(call.named_arguments["start"], env)
    previous = call.named_arguments.get("previous")
    if not math.isfinite(start):
        raise ValueError("piecewise row times must be finite")
    if previous is not None and not evaluate(previous, env) < start:
        raise ValueError("piecewise row times must be strictly increasing")
    return start


def evaluate_forcing(
    expression: FunctionCallIR,
    env: Mapping[str, Any],
    evaluate: Callable[[ExpressionIR, Mapping[str, Any]], Any],
) -> Any:
    """Evaluate a forcing expression using the current implicit model time."""
    return _evaluate_at(
        expression, env["time"], env, evaluate, side=_BOUNDARY_SIDE.get()
    )


def _evaluate_at(
    expression: FunctionCallIR,
    time: float,
    env: Mapping[str, Any],
    evaluate: Callable[[ExpressionIR, Mapping[str, Any]], Any],
    shift: float = 0.0,
    *,
    side: ForcingSide | None,
) -> Any:
    def value(argument: ExpressionIR) -> Any:
        return evaluate(argument, env)

    zero = 0.0
    name = expression.name
    pre = side == "pre"
    if name == "pulse":
        magnitude = value(expression.arguments[0])
        start = shift + value(expression.named_arguments.get("start", _number(0.0)))
        duration = value(expression.named_arguments["duration"])
        return (
            magnitude if _window_active(time, start, start + duration, side) else zero
        )
    clock = time - shift if side is None else time
    if name == PIECEWISE_GATE:
        start = shift + float(value(expression.named_arguments["start"]))
        if side is not None:
            return 1.0 if _boundary_reached(time, start, pre) else zero
        previous = expression.named_arguments.get("previous")
        limit = (
            math.inf
            if previous is None
            else (start - (shift + float(value(previous))))
            * WINDOW_COINCIDENCE_FRACTION
        )
        return (
            1.0
            if time >= start or (start - time <= limit and time_eq(time, start))
            else zero
        )
    if name == "step":
        magnitude = value(expression.arguments[0])
        start = value(expression.named_arguments.get("start", _number(0.0)))
        if side is not None:
            start = shift + start
        return magnitude if _boundary_reached(clock, start, pre) else zero
    if name in {"marker", "impulse"}:
        magnitude = value(expression.arguments[0])
        at = value(expression.named_arguments["time"])
        if side is not None:
            return magnitude if side == "post" and time == shift + at else zero
        return (
            magnitude
            if math.isclose(clock, float(at), rel_tol=1e-15, abs_tol=1e-15)
            else zero
        )
    if name == "exponential":
        magnitude = value(expression.arguments[0])
        start = value(expression.named_arguments.get("start", _number(0.0)))
        if side is not None:
            start = shift + start
        rate = value(expression.named_arguments["rate"])
        duration = expression.named_arguments.get("duration")
        if not _boundary_reached(clock, start, pre) or (
            duration is not None
            and _boundary_reached(clock, start + value(duration), pre)
        ):
            return zero
        return magnitude * math.exp(-rate * (clock - start))
    if name == "transit":
        magnitude = value(expression.arguments[0])
        start = value(expression.named_arguments.get("start", _number(0.0)))
        if side is not None:
            start = shift + start
        rate = value(expression.named_arguments["rate"])
        compartments = value(expression.named_arguments["compartments"])
        scaled = rate * (clock - start)
        duration = expression.named_arguments.get("duration")
        if (
            clock < start
            or scaled <= 0
            or (
                duration is not None
                and _boundary_reached(clock, start + value(duration), pre)
            )
        ):
            return zero
        denominator = (
            math.sqrt(2.0 * math.pi)
            * compartments ** (compartments + 0.5)
            * math.exp(-compartments)
        )
        return magnitude * scaled**compartments * math.exp(-scaled) / denominator
    if name == "sequence":
        return cast(
            Any,
            sum(
                _evaluate_at(
                    _forcing_call(child), time, env, evaluate, shift, side=side
                )
                for child in expression.arguments
            ),
        )
    if name == "repeat":
        event = _forcing_call(expression.arguments[0])
        every = value(expression.named_arguments["every"])
        start = shift + float(
            value(expression.named_arguments.get("start", _number(0.0)))
        )
        if not math.isfinite(float(every)) or every <= 0:
            raise ValueError("repeat interval must be finite and positive")
        pulse = event.name == "pulse"
        if time < start and not (pulse and infusion_active(time, start, start + every)):
            return zero
        available = max(0, math.floor((time - start) / every) + 1)
        next_start = start + available * every
        if (side is not None and next_start <= time) or (
            side is None
            and pulse
            and infusion_active(time, next_start, next_start + every)
        ):
            available += 1
        count_expression = expression.named_arguments.get("count")
        repetitions = (
            available
            if count_expression is None
            else min(available, _repeat_count(value(count_expression)))
        )
        return cast(
            Any,
            sum(
                _evaluate_at(
                    event, time, env, evaluate, start + index * every, side=side
                )
                for index in range(max(0, repetitions))
            ),
        )
    raise TypeError(f"unknown forcing construct {name!r}")


def forcing_discontinuities(
    model: ModelIR,
    env: Mapping[str, Any],
    horizon: float,
    evaluate: Callable[[ExpressionIR, Mapping[str, Any]], Any],
    *,
    readouts: Sequence[ExpressionIR] = (),
) -> tuple[float, ...]:
    """Return the discontinuities of the model and supplied readouts."""
    calls = forcing_calls(model, readouts=readouts)
    if not calls:
        return ()
    checkpoints: set[float] = set()
    try:
        schedule_env = dict(env)
        declarations = static_schedule_declarations(model, calls)
        for derived in declarations:
            if derived.name not in schedule_env:
                schedule_env[derived.name] = evaluate(derived.expression, schedule_env)
        parameters = frozenset(parameter.name for parameter in model.parameters) | {
            derived.name for derived in declarations
        }
        for expression in [
            *(derived.expression for derived in model.derived_values),
            *(term for equation in model.equations for term in equation.terms),
            *readouts,
        ]:
            for call in _active_expression_calls(
                expression, parameters, schedule_env, evaluate
            ):
                checkpoints.update(_boundaries(call, schedule_env, horizon, evaluate))
    except (IndexError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"forcing transition times must be finite static parameter values: {error}"
        ) from error
    return tuple(sorted(time for time in checkpoints if 0 <= time <= horizon))


def is_parameter_expression(expression: ExpressionIR, names: frozenset[str]) -> bool:
    """Return whether an expression can be evaluated using only parameters."""
    if isinstance(expression, NameIR):
        return ".".join(expression.parts) in names
    if isinstance(expression, NumberIR | UnitLiteralIR):
        return True
    if isinstance(expression, UnitAnnotatedIR):
        return is_parameter_expression(expression.expression, names)
    if isinstance(expression, UnaryOpIR):
        return is_parameter_expression(expression.operand, names)
    if isinstance(expression, BinaryOpIR):
        return is_parameter_expression(
            expression.left, names
        ) and is_parameter_expression(expression.right, names)
    if isinstance(expression, FunctionCallIR):
        return expression.name not in FORCING_NAMES and all(
            is_parameter_expression(child, names)
            for child in (*expression.arguments, *expression.named_arguments.values())
        )
    return False


def static_schedule_declarations(
    model: ModelIR, calls: tuple[FunctionCallIR, ...]
) -> tuple[DerivedIR, ...]:
    """Find parameter-derived values used in timing expressions."""
    from kinedym.checker.dependencies import expression_dependencies

    needed = {
        dependency
        for call in calls
        for field, expression in call.named_arguments.items()
        if field in FORCING_TIMING_FIELDS
        for dependency in expression_dependencies(expression)
    }
    for derived in reversed(model.derived_values):
        if derived.name in needed:
            needed.update(expression_dependencies(derived.expression))
    names = frozenset(parameter.name for parameter in model.parameters)
    declarations = []
    for derived in model.derived_values:
        if derived.name in needed and is_parameter_expression(
            derived.expression, names
        ):
            declarations.append(derived)
            names |= {derived.name}
    return tuple(declarations)


def _active_expression_calls(
    expression: ExpressionIR,
    parameters: frozenset[str],
    env: Mapping[str, float],
    evaluate: Callable[[ExpressionIR, Mapping[str, float]], float],
) -> Iterator[FunctionCallIR]:
    """Prune parameter-selected schedules, retaining all dynamic branches."""
    if isinstance(expression, FunctionCallIR):
        if expression.name in FORCING_NAMES:
            yield expression
            return
        if expression.name == "select" and all(
            is_parameter_expression(condition, parameters)
            for condition in expression.arguments[:-1:2]
        ):
            chosen = expression.arguments[-1]
            for condition, value in zip(
                expression.arguments[:-1:2], expression.arguments[1:-1:2], strict=True
            ):
                if evaluate(condition, env):
                    chosen = value
                    break
            yield from _active_expression_calls(chosen, parameters, env, evaluate)
            return
        for child in (*expression.arguments, *expression.named_arguments.values()):
            yield from _active_expression_calls(child, parameters, env, evaluate)
    elif isinstance(expression, BinaryOpIR):
        yield from _active_expression_calls(expression.left, parameters, env, evaluate)
        yield from _active_expression_calls(expression.right, parameters, env, evaluate)
    elif isinstance(expression, UnaryOpIR):
        yield from _active_expression_calls(
            expression.operand, parameters, env, evaluate
        )
    elif isinstance(expression, UnitAnnotatedIR):
        yield from _active_expression_calls(
            expression.expression, parameters, env, evaluate
        )


def _boundaries(
    expression: FunctionCallIR,
    env: Mapping[str, Any],
    horizon: float,
    evaluate: Callable[[ExpressionIR, Mapping[str, Any]], Any],
    shift: float = 0.0,
) -> set[float]:
    name = expression.name
    if name == PIECEWISE_GATE:
        return {shift + piecewise_boundary(expression, env, evaluate)}
    if name in SHAPE_NAMES:
        key = "time" if name in {"marker", "impulse"} else "start"
        start_expression = expression.named_arguments.get(key, _number(0.0))
        start = shift + float(evaluate(start_expression, env))
        result = {start}
        if name == "pulse" or "duration" in expression.named_arguments:
            result.add(
                start + float(evaluate(expression.named_arguments["duration"], env))
            )
        return result
    if name == "sequence":
        return set().union(
            *(
                _boundaries(_forcing_call(child), env, horizon, evaluate, shift)
                for child in expression.arguments
            )
        )
    if name == "repeat":
        event = _forcing_call(expression.arguments[0])
        every = float(evaluate(expression.named_arguments["every"], env))
        start = shift + float(
            evaluate(expression.named_arguments.get("start", _number(0.0)), env)
        )
        if not math.isfinite(every) or every <= 0:
            raise ValueError("repeat interval must be finite and positive")
        count_expression = expression.named_arguments.get("count")
        count = (
            math.floor((horizon - start) / every) + 1
            if count_expression is None
            else _repeat_count(evaluate(count_expression, env))
        )
        return set().union(
            *(
                _boundaries(event, env, horizon, evaluate, start + index * every)
                for index in range(max(0, count))
                if start + index * every <= horizon
            )
        )
    return set()


def _repeat_count(value: Any) -> int:
    """Validate and normalize a runtime repeat count."""
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        raise ValueError("repeat count must be a finite nonnegative integer")
    return int(numeric)


def forcing_calls(
    model: ModelIR,
    *,
    outermost_only: bool = False,
    readouts: Sequence[ExpressionIR] = (),
) -> tuple[FunctionCallIR, ...]:
    expressions = [
        *(derived.expression for derived in model.derived_values),
        *(term for equation in model.equations for term in equation.terms),
        *readouts,
    ]
    calls: list[FunctionCallIR] = []
    for expression in expressions:
        calls.extend(
            _expression_calls(
                expression, inside_forcing=False, outermost_only=outermost_only
            )
        )
    return tuple(calls)


def _expression_calls(
    expression: ExpressionIR, *, inside_forcing: bool, outermost_only: bool
) -> Iterator[FunctionCallIR]:
    if isinstance(expression, FunctionCallIR):
        is_forcing = expression.name in FORCING_NAMES
        if is_forcing and (not outermost_only or not inside_forcing):
            yield expression
        for argument in expression.arguments:
            yield from _expression_calls(
                argument,
                inside_forcing=inside_forcing or is_forcing,
                outermost_only=outermost_only,
            )
        for argument in expression.named_arguments.values():
            yield from _expression_calls(
                argument,
                inside_forcing=inside_forcing or is_forcing,
                outermost_only=outermost_only,
            )
    elif isinstance(expression, BinaryOpIR):
        yield from _expression_calls(
            expression.left,
            inside_forcing=inside_forcing,
            outermost_only=outermost_only,
        )
        yield from _expression_calls(
            expression.right,
            inside_forcing=inside_forcing,
            outermost_only=outermost_only,
        )
    elif isinstance(expression, UnaryOpIR):
        yield from _expression_calls(
            expression.operand,
            inside_forcing=inside_forcing,
            outermost_only=outermost_only,
        )
    elif isinstance(expression, UnitAnnotatedIR):
        yield from _expression_calls(
            expression.expression,
            inside_forcing=inside_forcing,
            outermost_only=outermost_only,
        )


def _forcing_call(expression: ExpressionIR) -> FunctionCallIR:
    if (
        not isinstance(expression, FunctionCallIR)
        or expression.name not in FORCING_NAMES
    ):
        raise TypeError("schedule arguments must be forcing shapes or schedules")
    return expression


def _number(value: float) -> ExpressionIR:
    from kinedym.ir import NumberIR

    return NumberIR(value=value)
