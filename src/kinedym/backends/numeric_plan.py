"""A prepared numeric model layout (plan task A05).

Consumes checked IR to produce deterministic state/parameter/derived-value
indices, a topological evaluation order, and a classification of every
parameter and derived value as constant, parameter-dependent, or
time/state-dependent ("dynamic") -- using the checker's own dependency
machinery, not a fresh reimplementation of it. A later static RHS emitter
(A06) can use this to hoist constant/parameter-only work out of the
per-RHS-call hot path, recomputing only when a parameter override changes,
and evaluate dynamic expressions on every call.

Does not change DSL semantics, select a solver, or touch any live solve
path: nothing in `kinedym.backends.scipy` imports this module. Initially
accepts only smooth, continuous, event-free models with calls restricted to
an explicit builtin whitelist; anything else raises `NumericPlanError`
rather than silently mishandling it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import Enum, auto

from kinedym.backends.scipy import eval_expression, state_vector_order
from kinedym.checker.dependencies import expression_dependencies, topological_sort
from kinedym.forcing import PIECEWISE_GATE, forcing_calls
from kinedym.ir import (
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    UnaryOpIR,
    UnitAnnotatedIR,
)
from kinedym.math_builtins import MATH_BUILTINS

#: The simulation-time symbol; a dependency on this name (or on any state)
#: makes an expression "dynamic" -- it must be re-evaluated every RHS call.
TIME_NAME = "t"

#: `floor`/`ceil` are flagged `non_smooth` in `math_builtins.MathBuiltin`
#: (their own docstring: "a future checker pass can surface it") -- this is
#: that pass. Everything else in the shared builtin table is smooth.
SUPPORTED_BUILTIN_NAMES: frozenset[str] = frozenset(
    name for name, builtin in MATH_BUILTINS.items() if not builtin.non_smooth
)


class NumericPlanError(ValueError):
    """A model isn't supported by the prepared numeric layout (yet)."""


def select_branches(
    expression: FunctionCallIR,
) -> Iterator[tuple[ExpressionIR, ExpressionIR]]:
    """Yield the `(condition, value)` pairs of a `select(...)` call.

    `select` arguments are `[c1, v1, c2, v2, ..., default]`; the first value
    whose condition is non-zero wins, else the default. The default has no
    condition, so it is not yielded.
    """
    if len(expression.arguments) % 2 == 0:
        raise NumericPlanError(
            "select requires an odd number of arguments "
            "(condition/value pairs plus a default)"
        )
    for index in range(0, len(expression.arguments) - 1, 2):
        yield expression.arguments[index], expression.arguments[index + 1]


class ExpressionKind(Enum):
    #: No dependency on any name (a bare literal, or built only from other
    #: constants).
    CONSTANT = auto()
    #: Depends on at least one parameter, transitively, but never on time
    #: or a state -- fixed for a whole solve, changes only when a
    #: parameter override changes.
    PARAMETER = auto()
    #: Depends on time and/or a state, directly or transitively -- must be
    #: re-evaluated on every RHS call.
    DYNAMIC = auto()


@dataclass(frozen=True, slots=True)
class NumericPlan:
    """A model's deterministic layout: indices, order, and classification."""

    state_names: tuple[str, ...]
    parameter_names: tuple[str, ...]
    parameter_kind: Mapping[str, ExpressionKind]
    derived_names: tuple[str, ...]
    derived_kind: Mapping[str, ExpressionKind]

    def evaluate_prepared_tier(
        self, model: ModelIR, overrides: Mapping[str, float] | None = None
    ) -> dict[str, float]:
        """All parameters, plus every CONSTANT/PARAMETER derived value.

        Recomputed whenever an override changes -- pass the new overrides
        again and call this again; nothing here depends on state or time,
        so none of it needs recomputing per RHS call.
        """
        overrides = overrides or {}
        env: dict[str, float] = {}
        parameters_by_name = {p.name: p for p in model.parameters}
        for name in self.parameter_names:
            env[name] = (
                overrides[name]
                if name in overrides
                else eval_expression(parameters_by_name[name].expression, env)
            )
        derived_by_name = {d.name: d for d in model.derived_values}
        for name in self.derived_names:
            if self.derived_kind[name] is ExpressionKind.DYNAMIC:
                continue
            env[name] = eval_expression(derived_by_name[name].expression, env)
        return env

    def evaluate_dynamic_tier(
        self,
        model: ModelIR,
        prepared_env: Mapping[str, float],
        state_values: Mapping[str, float],
        time: float,
    ) -> dict[str, float]:
        """Every DYNAMIC derived value, in topological order, for one RHS call."""
        env: dict[str, float] = {**prepared_env, **state_values, "time": time}
        derived_by_name = {d.name: d for d in model.derived_values}
        dynamic_values: dict[str, float] = {}
        for name in self.derived_names:
            if self.derived_kind[name] is not ExpressionKind.DYNAMIC:
                continue
            value = eval_expression(derived_by_name[name].expression, env)
            env[name] = value
            dynamic_values[name] = value
        return dynamic_values


def validate_scheduled_actions(model: ModelIR) -> None:
    """Reject malformed scheduled actions constructed directly in the IR."""
    state_names = {state.name for state in model.states}
    for event in model.events:
        if (
            event.target not in state_names
            and f"{event.target}.amount" not in state_names
        ):
            raise NumericPlanError(
                f"event {event.name!r} has unresolved target {event.target!r}"
            )
        if (
            sum(
                payload is not None
                for payload in (event.value, event.input_schedule, event.dose_import)
            )
            != 1
        ):
            raise NumericPlanError(
                f"event {event.name!r} requires one action value, "
                "row schedule, or import"
            )


def _assert_supported(
    model: ModelIR,
    *,
    allow_scheduled_jumps: bool = False,
    allow_root_events: bool = False,
) -> None:
    if model.events:
        if allow_scheduled_jumps:
            # Validate the dosing slice's event forms first so unsupported
            # dosing is rejected by name, not by a generic forcing error.
            # Scheduled state-jump events are orthogonal to this layout's
            # classification (they never appear in RHS expressions); the
            # native dosing slice executes them through its own
            # stop/apply/reinit protocol.
            validate_scheduled_actions(model)
        else:
            raise NumericPlanError("scheduled events are not supported yet")
    if model.root_events and not allow_root_events:
        raise NumericPlanError("root events are not supported yet")
    if model.discrete_system is not None:
        raise NumericPlanError("discrete systems are not supported yet")
    forcing = forcing_calls(model)
    if forcing:
        if allow_scheduled_jumps:
            # The native dosing slice lowers the constant-rate forcing shapes
            # (pulse/step/repeat) as time-windowed expressions, and their
            # sums (sequence); everything else is rejected by name.
            unsupported = sorted(
                {call.name for call in forcing}
                - {"pulse", "step", "repeat", "sequence", PIECEWISE_GATE}
            )
            if unsupported:
                raise NumericPlanError(
                    f"forcing constructs outside the native dosing slice: {unsupported}"
                )
        else:
            raise NumericPlanError("forcing calls are not supported yet")
    allowed_builtins = SUPPORTED_BUILTIN_NAMES | {"convert", "select"}
    if allow_scheduled_jumps:
        # The native dosing slice lowers the constant-rate forcing shapes
        # directly. ``floor`` appears inside the
        # semantic lowering's repeat-count expression (a schedule constant,
        # not an RHS non-smoothness -- the solver never straddles a window
        # boundary because the solve loop stops at every forcing boundary).
        allowed_builtins = allowed_builtins | {
            "pulse",
            "step",
            PIECEWISE_GATE,
            "sequence",
            "repeat",
            "floor",
        }
    for name in _called_function_names(model):
        if name not in allowed_builtins:
            raise NumericPlanError(f"unsupported builtin for this layout: {name!r}")


def _called_function_names(model: ModelIR) -> Iterator[str]:
    expressions = [
        *(parameter.expression for parameter in model.parameters),
        *(derived.expression for derived in model.derived_values),
        *(term for equation in model.equations for term in equation.terms),
    ]
    for expression in expressions:
        yield from _function_names(expression)


def _function_names(expression: ExpressionIR) -> Iterator[str]:
    if isinstance(expression, FunctionCallIR):
        yield expression.name
        for argument in expression.arguments:
            yield from _function_names(argument)
        for argument in expression.named_arguments.values():
            yield from _function_names(argument)
        return
    for field_name in ("operand", "left", "right", "expression"):
        child = getattr(expression, field_name, None)
        if child is not None:
            yield from _function_names(child)


def _classify(
    name: str,
    dependencies: frozenset[str] | tuple[str, ...],
    state_names: frozenset[str],
    parameter_names: frozenset[str],
    resolved_kind: Mapping[str, ExpressionKind],
    *,
    forcing: bool = False,
) -> ExpressionKind:
    """Classify one name from what its dependencies *are*, not their kinds.

    Referencing a parameter always contributes PARAMETER, regardless of
    that parameter's own kind: every parameter is itself a direct override
    point (``k2 = k1 * 2`` changes if `k1` is overridden, even though `k1`'s
    own expression is a bare literal, i.e. CONSTANT). Only a reference to an
    already-classified name in this same tier (derived-on-derived chaining)
    propagates that name's actual kind, so a derived value built only from
    another dynamic derived value is still correctly DYNAMIC.

    ``forcing`` marks a name whose expression contains a forcing construct
    (`pulse`/`step`/`repeat`): the windowed value depends on the solve time
    even when every schedule argument is a fixed constant, so the name is
    DYNAMIC regardless of its argument dependencies.
    """
    kinds: set[ExpressionKind] = set()
    for dependency in dependencies:
        if dependency == TIME_NAME or dependency in state_names:
            kinds.add(ExpressionKind.DYNAMIC)
        elif dependency in parameter_names:
            kinds.add(ExpressionKind.PARAMETER)
        elif dependency in resolved_kind:
            kinds.add(resolved_kind[dependency])
        else:
            raise NumericPlanError(
                f"{name!r} depends on unresolved name {dependency!r}"
            )
    if forcing:
        return ExpressionKind.DYNAMIC
    if ExpressionKind.DYNAMIC in kinds:
        return ExpressionKind.DYNAMIC
    if ExpressionKind.PARAMETER in kinds:
        return ExpressionKind.PARAMETER
    return ExpressionKind.CONSTANT


def contains_forcing_call(expression: ExpressionIR) -> bool:
    """Whether a forcing construct appears anywhere in the expression."""
    from kinedym.forcing import FORCING_NAMES

    pending = [expression]
    while pending:
        current = pending.pop()
        if isinstance(current, FunctionCallIR):
            if current.name in FORCING_NAMES:
                return True
            pending.extend(current.arguments)
            pending.extend(current.named_arguments.values())
        elif isinstance(current, BinaryOpIR):
            pending.extend((current.left, current.right))
        elif isinstance(current, UnaryOpIR):
            pending.append(current.operand)
        elif isinstance(current, UnitAnnotatedIR):
            pending.append(current.expression)
    return False


def build_numeric_plan(
    model: ModelIR,
    *,
    allow_scheduled_jumps: bool = False,
    allow_root_events: bool = False,
) -> NumericPlan:
    """Build the deterministic layout and classification for a checked model.

    By default, rejects events, discrete systems, unsupported forcing calls,
    and builtins outside the supported whitelist. ``allow_scheduled_jumps``
    opts into the native dosing layout. ``allow_root_events`` admits roots
    into the layout; native code generation checks event forms and gradient
    capability. Discrete systems remain unsupported.
    """
    _assert_supported(
        model,
        allow_scheduled_jumps=allow_scheduled_jumps,
        allow_root_events=allow_root_events,
    )
    state_names = state_vector_order(model)
    state_name_set = frozenset(state_names)

    parameter_dependencies = {
        parameter.name: expression_dependencies(parameter.expression)
        for parameter in model.parameters
    }
    parameter_order, parameter_cycles = topological_sort(parameter_dependencies)
    if parameter_cycles:
        raise NumericPlanError(f"parameter dependency cycle: {parameter_cycles!r}")
    parameter_names = tuple(
        name for name in parameter_order if name in parameter_dependencies
    )
    parameter_name_set = frozenset(parameter_dependencies)
    parameter_kind: dict[str, ExpressionKind] = {}
    for name in parameter_names:
        parameter_kind[name] = _classify(
            name,
            parameter_dependencies[name],
            state_name_set,
            parameter_name_set,
            {},
        )

    derived_dependencies = {
        derived.name: frozenset(derived.dependencies)
        for derived in model.derived_values
    }
    derived_order, derived_cycles = topological_sort(derived_dependencies)
    if derived_cycles:
        raise NumericPlanError(f"derived-value dependency cycle: {derived_cycles!r}")
    derived_names = tuple(
        name for name in derived_order if name in derived_dependencies
    )
    derived_by_name = {derived.name: derived for derived in model.derived_values}
    derived_kind: dict[str, ExpressionKind] = {}
    for name in derived_names:
        derived_kind[name] = _classify(
            name,
            derived_dependencies[name],
            state_name_set,
            parameter_name_set,
            derived_kind,
            forcing=contains_forcing_call(derived_by_name[name].expression),
        )

    return NumericPlan(
        state_names=state_names,
        parameter_names=parameter_names,
        parameter_kind=parameter_kind,
        derived_names=derived_names,
        derived_kind=derived_kind,
    )


def build_prepared_rhs_plan(
    model: ModelIR, *, allow_scheduled_jumps: bool = False
) -> NumericPlan:
    """Build the plan for the experimental ``use_prepared_rhs`` option.

    A rejection keeps the unsupported-feature message and says how to run the
    model on the SciPy LSODA path.
    """
    try:
        return build_numeric_plan(model, allow_scheduled_jumps=allow_scheduled_jumps)
    except NumericPlanError as error:
        raise NumericPlanError(
            f"use_prepared_rhs does not support this model: {error}; set "
            "use_prepared_rhs=False and pass ScipySolverOptions for the "
            "SciPy LSODA path"
        ) from error
