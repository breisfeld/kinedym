"""A static, per-parameter-set specialized Python RHS emitter (plan task A06).

Uses the A05 prepared numeric layout (`backends.numeric_plan`) to hoist
CONSTANT/PARAMETER-tier work -- every parameter and every parameter-only
derived value -- out of the RHS entirely: those values are evaluated once
via `NumericPlan.evaluate_prepared_tier` and baked into the generated
source as literal float constants, specialized to one parameter override
set. The emitted RHS function only recomputes what genuinely needs
recomputing on every solver step: DYNAMIC (time/state-dependent) derived
values, in their topological order, and the equation terms themselves --
using local Python variables, not a per-callback environment dict. This
contrasts with `backends.scipy.generate_module`'s `rhs()`, which
re-evaluates every parameter and every derived value, from scratch, on
every call.

Generates Python source text only from checked IR and an already-validated
`NumericPlan`: every name, operator and function call reaching this module
has already been confirmed safe by `build_numeric_plan`, so nothing here
interpolates unvalidated text -- local identifiers are additionally
`str.isidentifier()`-checked and reserved-name-checked before being placed
in generated source, as a second, independent guard.

`compile_numeric_rhs` compiles once per parameter set; `solve_compiled_rhs`
solves an already-compiled RHS against any time grid, so a caller that
needs several grids at the same parameters (e.g. metric-refinement
iterations) compiles once and resolves many times. Task A07 is the first
live caller, wiring this in as an explicit, off-by-default option behind
`use_prepared_rhs=True` in `analysis.py::run_monte_carlo` and
`hierarchical.py::_native_predictions` -- the default path is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ndtr

from kinedym.backends.dense_trajectory import DenseOutputOptions, validate_dense_model
from kinedym.backends.errors import IntegrationError, last_finite_state
from kinedym.backends.numeric_plan import (
    TIME_NAME,
    ExpressionKind,
    NumericPlan,
    select_branches,
)
from kinedym.backends.scipy import (
    _COMPARISON_OPERATORS,
    _MATH_NUMPY_NAME,
    DEFAULT_SCIPY_SOLVER_OPTIONS,
    ScipySolution,
    ScipySolverOptions,
    _segment_ivp_options,
    _solve_dense_model,
    checked_solver_rhs,
    initial_conditions,
    scipy_solve_ivp_options,
)
from kinedym.instrumentation import record_solve_ivp_result, record_solve_model_call
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    UnaryOperator,
    UnaryOpIR,
    UnitAnnotatedIR,
)
from kinedym.parameter_binding import bind_parameter_overrides
from kinedym.provenance import build_run_metadata, model_sha256

#: `clamp` is handled by `_expression_python` in scipy.py as a special case
#: (same argument order as `np.clip`) rather than through its own name
#: table; folded in here once so this module's lowering has one lookup.
_FUNCTION_SOURCE: dict[str, str] = {**_MATH_NUMPY_NAME, "clamp": "np.clip"}

#: Identifiers this module's own generated code uses; a state or derived
#: name colliding with one of these would silently shadow it.
_RESERVED_LOCAL_NAMES = frozenset({"time", "values", "derivatives", "np", "ndtr"})


class NumericRHSError(ValueError):
    """The RHS emitter can't safely generate code for this plan/model."""


@dataclass(frozen=True, slots=True)
class CompiledNumericRHS:
    source: str
    rhs: Callable[[float, np.ndarray], np.ndarray]
    state_names: tuple[str, ...]
    prepared: Mapping[str, float]
    model_sha256: str


def _local_name(name: str) -> str:
    local = name.replace(".", "__")
    if not local.isidentifier():
        raise NumericRHSError(f"not a valid local identifier: {name!r}")
    if local in _RESERVED_LOCAL_NAMES:
        raise NumericRHSError(f"name collides with a reserved local: {name!r}")
    return local


def _assign_local_names(names: Sequence[str]) -> dict[str, str]:
    """Map each name to a collision-checked local identifier.

    `_local_name` sanitizes one name in isolation and cannot see that a
    *different* name sanitizes to the same identifier (e.g. the dotted
    state ``central.amount`` and a separately declared ``central__amount``
    both become the local ``central__amount``) -- that must be checked
    across every name sharing this generated function's local namespace
    (every state, plus every DYNAMIC derived value), not per name.
    """
    original_by_local: dict[str, str] = {}
    for name in names:
        local = _local_name(name)
        existing = original_by_local.get(local)
        if existing is not None and existing != name:
            raise NumericRHSError(
                f"generated local name {local!r} is ambiguous between "
                f"{existing!r} and {name!r}"
            )
        original_by_local[local] = name
    return {name: local for local, name in original_by_local.items()}


def _expression_source(
    expression: ExpressionIR, resolve_name: Callable[[str], str]
) -> str:
    if isinstance(expression, NumberIR):
        return repr(expression.value)
    if isinstance(expression, NameIR):
        return resolve_name(".".join(expression.parts))
    if isinstance(expression, UnitAnnotatedIR):
        return _expression_source(expression.expression, resolve_name)
    if isinstance(expression, UnaryOpIR):
        operand = _expression_source(expression.operand, resolve_name)
        if expression.operator is UnaryOperator.NOT:
            return f"(1.0 if ({operand}) == 0.0 else 0.0)"
        return f"({expression.operator.value}{operand})"
    if isinstance(expression, BinaryOpIR):
        left = _expression_source(expression.left, resolve_name)
        right = _expression_source(expression.right, resolve_name)
        if expression.operator is BinaryOperator.AND:
            return f"(1.0 if (({left}) != 0.0) and (({right}) != 0.0) else 0.0)"
        if expression.operator is BinaryOperator.OR:
            return f"(1.0 if (({left}) != 0.0) or (({right}) != 0.0) else 0.0)"
        if expression.operator in _COMPARISON_OPERATORS:
            return f"(1.0 if ({left}) {expression.operator.value} ({right}) else 0.0)"
        operator = (
            "**"
            if expression.operator is BinaryOperator.POWER
            else expression.operator.value
        )
        return f"({left} {operator} {right})"
    if isinstance(expression, FunctionCallIR):
        from kinedym.forcing import FORCING_NAMES

        if expression.name in FORCING_NAMES:
            raise NumericRHSError(
                f"forcing construct {expression.name!r} is outside the compiled "
                "Python RHS slice; use the native LSODA route or the interpreted "
                "SciPy backend"
            )
        if expression.name == "convert":
            return _expression_source(expression.arguments[0], resolve_name)
        if expression.name == "select":
            # `args` are [c1, v1, c2, v2, ..., default]: the first value whose
            # condition is non-zero wins, else the default. Nested Python
            # conditional expressions, built from the back, so they
            # short-circuit exactly like the SciPy interpreter.
            branches = tuple(select_branches(expression))
            rendered = _expression_source(expression.arguments[-1], resolve_name)
            for condition_ir, value_ir in reversed(branches):
                condition = _expression_source(condition_ir, resolve_name)
                value = _expression_source(value_ir, resolve_name)
                rendered = f"({value} if ({condition}) != 0.0 else {rendered})"
            return rendered
        if expression.name not in _FUNCTION_SOURCE:
            raise NumericRHSError(f"unsupported builtin: {expression.name!r}")
        arguments = ", ".join(
            _expression_source(argument, resolve_name)
            for argument in expression.arguments
        )
        return f"{_FUNCTION_SOURCE[expression.name]}({arguments})"
    raise NumericRHSError(f"unsupported expression node: {type(expression).__name__}")


def _prepared_locals(
    plan: NumericPlan,
    dynamic_names: Sequence[str],
    derived_by_name: Mapping[str, object],
    prepared: Mapping[str, float],
) -> tuple[dict[str, str], list[str], Callable[[str], str]]:
    """Shared setup for `compile_numeric_rhs` and `compile_output_expression`:
    collision-checked local names for every state plus `dynamic_names`, the
    source lines assigning them (state locals from `values`, each dynamic
    derived local from its own expression, in the order given -- callers
    pass this already topologically sorted), and a `resolve_name` callback
    for lowering further expressions (equations, an output expression)
    against those same locals or baked prepared-tier literals.
    """
    state_index = {name: index for index, name in enumerate(plan.state_names)}
    local_names = _assign_local_names([*plan.state_names, *dynamic_names])
    declared_dynamic: set[str] = set()

    def resolve_name(name: str) -> str:
        if name == TIME_NAME:
            return "time"
        if name in state_index or name in declared_dynamic:
            return local_names[name]
        if name in prepared:
            return repr(float(prepared[name]))
        raise NumericRHSError(f"unresolved name in generated code: {name!r}")

    lines = []
    for name in plan.state_names:
        lines.append(f"    {local_names[name]} = values[{state_index[name]}]")
    for name in dynamic_names:
        expression_source = _expression_source(
            derived_by_name[name].expression,  # type: ignore[attr-defined]
            resolve_name,
        )
        lines.append(f"    {local_names[name]} = {expression_source}")
        declared_dynamic.add(name)
    return local_names, lines, resolve_name


def compile_numeric_rhs(
    model: ModelIR,
    plan: NumericPlan,
    overrides: Mapping[str, float] | None = None,
) -> CompiledNumericRHS:
    """Specialize an RHS to one parameter override set and compile it.

    A fresh call (with different `overrides`) is needed for a different
    parameter draw -- there is no runtime parameter argument in the
    generated function; every parameter/constant-tier value is baked in as
    a literal. That specialization cost, versus reusing one RHS across many
    solves at fixed parameters, is exactly what this task's benchmark
    (task A06) needs to report honestly alongside any per-solve speedup.
    """
    prepared = plan.evaluate_prepared_tier(model, overrides)
    derived_by_name = {derived.name: derived for derived in model.derived_values}
    state_index = {name: index for index, name in enumerate(plan.state_names)}
    dynamic_names = [
        name
        for name in plan.derived_names
        if plan.derived_kind[name] is ExpressionKind.DYNAMIC
    ]
    # Collision-checked across states and dynamic derived values together --
    # they share this generated function's local namespace; prepared
    # (parameter/constant-tier) values never do, since they're baked in as
    # literals, not locals.
    _local_names, lines, resolve_name = _prepared_locals(
        plan, dynamic_names, derived_by_name, prepared
    )
    lines = ["def rhs(time, values):", *lines]
    lines.append("    derivatives = np.empty(values.shape, dtype=float)")
    for equation in model.equations:
        target_index = state_index[equation.target]
        term_source = " + ".join(
            _expression_source(term, resolve_name) for term in equation.terms
        )
        lines.append(f"    derivatives[{target_index}] = {term_source}")
    lines.append("    return derivatives")
    source = "\n".join(lines)

    namespace: dict[str, Any] = {"np": np, "ndtr": ndtr}
    exec(compile(source, "<numeric-rhs>", "exec"), namespace)
    return CompiledNumericRHS(
        source=source,
        rhs=namespace["rhs"],
        state_names=plan.state_names,
        prepared=MappingProxyType(prepared),
        model_sha256=model_sha256(model),
    )


@dataclass(frozen=True, slots=True)
class CompiledOutputExpression:
    source: str
    value: Callable[[float, np.ndarray], float]


def compile_output_expression(
    model: ModelIR,
    plan: NumericPlan,
    expression: ExpressionIR,
    overrides: Mapping[str, float] | None = None,
) -> CompiledOutputExpression:
    """Compile one output expression into a function of `(time, values)`.

    Reuses `compile_numeric_rhs`'s prepared-tier baking and local-variable
    lowering, but restricted to only the DYNAMIC derived values `expression`
    actually (transitively) depends on -- not the model's whole
    derived-value set, which the interpreted path
    (`analysis_metrics.expression_time_series`) recomputes in full at every
    point regardless of what the expression needs. Independent of any
    particular solve/grid: build once per (model, parameters, expression)
    and reuse across every time point and every metric-refinement
    iteration that needs this expression (task A07 follow-up: metric-series
    evaluation was, after A07, the dominant remaining cost on a Monte Carlo
    task with point/AUC/peak metrics -- ~78-96% of profiled time on the
    PBPK fixture -- because it still went through the interpreter and
    always evaluated every derived value, not just the one requested).
    """
    from kinedym.checker.dependencies import expression_dependencies

    prepared = plan.evaluate_prepared_tier(model, overrides)
    derived_by_name = {derived.name: derived for derived in model.derived_values}

    needed: set[str] = set()

    def visit(name: str) -> None:
        if name in needed or name not in derived_by_name:
            return
        if plan.derived_kind.get(name) is not ExpressionKind.DYNAMIC:
            return
        needed.add(name)
        for dependency in expression_dependencies(derived_by_name[name].expression):
            visit(dependency)

    for dependency in expression_dependencies(expression):
        visit(dependency)
    dynamic_names = [name for name in plan.derived_names if name in needed]

    _local_names, lines, resolve_name = _prepared_locals(
        plan, dynamic_names, derived_by_name, prepared
    )
    lines = ["def value(time, values):", *lines]
    # Mirrors the interpreted path's error-scope split
    # (`analysis_metrics.expression_time_series`): dynamic derived-value
    # assignments above run under the ambient errstate, same as
    # `evaluate_derived`, so e.g. an underflowing `exp(-1000*t)` derived
    # value quietly becomes 0.0 rather than raising. Only the final
    # expression itself -- matching `eval_expression(expression, env)`,
    # the one call the interpreted path wraps in `errstate(all="raise")`
    # -- is strict here. A metric that is a bare reference to a derived
    # name is therefore just a no-op local read under the strict block,
    # same as the interpreted path; a metric that calls a builtin directly
    # (e.g. `log(x)`) is evaluated strictly, same as the interpreted path.
    lines.append('    with np.errstate(all="raise"):')
    lines.append(f"        return {_expression_source(expression, resolve_name)}")
    source = "\n".join(lines)

    namespace: dict[str, Any] = {"np": np, "ndtr": ndtr}
    exec(compile(source, "<numeric-output-expression>", "exec"), namespace)
    return CompiledOutputExpression(
        source=source,
        value=namespace["value"],
    )


def solve_compiled_rhs(
    model: ModelIR,
    compiled: CompiledNumericRHS,
    times: Sequence[float],
    parameters: Mapping[str, float] | None = None,
    solver_options: ScipySolverOptions | None = None,
    *,
    dense_output: DenseOutputOptions | None = None,
) -> ScipySolution:
    """Solve `compiled` (already specialized to `parameters`) at `times`.

    `parameters` here is only for `initial_conditions` (an initial value
    can itself reference a parameter); it must be the *same* override set
    `compiled` was built from -- this does not re-specialize the RHS, so a
    different parameter set needs a fresh `compile_numeric_rhs` call.

    Mirrors `solve_model`'s observation-time validation, its `times[0] > 0`
    recursion (a real case: a dataset's first *observation* need not be at
    t=0), `fixed_step` (explicit-Euler) support, and its final finite-value
    check -- this is a solve path, not a shortcut around any of that; only
    the integration mechanism (a compiled RHS, not the interpreter)
    differs. Also records the same A03 solve/solver-work counters
    `solve_model` does, so `use_prepared_rhs=True` doesn't make solver work
    disappear from `kinedym.instrumentation.count_execution()`.
    """
    from kinedym.backends._schedule import validate_observation_times
    from kinedym.backends.scipy import _solve_euler

    record_solve_model_call()
    options = solver_options or DEFAULT_SCIPY_SOLVER_OPTIONS
    if dense_output is not None:
        if not isinstance(dense_output, DenseOutputOptions):
            raise TypeError("dense_output must be DenseOutputOptions or None")
        validate_dense_model(model, fixed_step=options.fixed_step, prepared=True)
    integrator = "euler" if options.fixed_step is not None else options.method
    run_metadata = build_run_metadata(
        model, solver="scipy-prepared", integrator=integrator, solver_options=options
    )
    if compiled.model_sha256 != run_metadata.model_sha256:
        raise ValueError("compiled right-hand side was built for a different model")
    bound_parameters = {
        parameter.name: compiled.prepared[parameter.name]
        for parameter in model.parameters
    }
    checked = bind_parameter_overrides(model, parameters or {})
    if any(bound_parameters[name] != value for name, value in checked.items()):
        raise ValueError("parameters differ from the compiled right-hand side bindings")
    if dense_output is not None:
        run_metadata = replace(
            run_metadata,
            solver_options=(
                *run_metadata.solver_options,
                ("dense_output", True),
                ("dense_max_steps", dense_output.max_steps),
            ),
        )
    t_eval = np.asarray(times, dtype=float)
    if len(t_eval) == 0:
        raise NumericRHSError("at least one observation time is required")
    if len(t_eval) == 1:
        if not np.isfinite(t_eval[0]) or t_eval[0] < 0:
            raise NumericRHSError("observation time must be finite and nonnegative")
    else:
        validate_observation_times(t_eval.tolist())
    ivp_kwargs = scipy_solve_ivp_options(options, compiled.state_names, model=model)
    if t_eval[0] > 0:
        full = solve_compiled_rhs(
            model,
            compiled,
            [0.0, *t_eval.tolist()],
            parameters,
            solver_options=options,
            dense_output=dense_output,
        )
        return ScipySolution(
            times=t_eval,
            values=full.values[1:],
            state_names=compiled.state_names,
            run_metadata=full.run_metadata,
            trajectory=full.trajectory,
            parameter_values=full.parameter_values,
        )
    initial = initial_conditions(model, bound_parameters)
    rhs = checked_solver_rhs(model, compiled.rhs, "scipy-prepared", integrator)
    trajectory = None
    if dense_output is not None:
        trajectory = _solve_dense_model(
            rhs,
            initial,
            t_eval,
            compiled.state_names,
            options,
            dense_output,
            model=model,
            backend="scipy-prepared",
        )
        values = trajectory.sample(t_eval)
    elif len(t_eval) == 1:
        values = initial[None, :].copy()
    elif options.fixed_step is not None:
        values = _solve_euler(rhs, initial, t_eval, options.fixed_step)
    else:
        result = solve_ivp(
            rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            initial,
            t_eval=t_eval,
            **_segment_ivp_options(
                ivp_kwargs,
                float(t_eval[0]),
                float(t_eval[-1]),
                initial,
                backend="scipy-prepared",
            ),
        )
        record_solve_ivp_result(result)
        if not result.success:
            raise IntegrationError(
                result.message,
                backend="scipy-prepared",
                method=options.method,
                interval=(float(t_eval[0]), float(t_eval[-1])),
                last_finite_state=last_finite_state(np.asarray(result.y).T),
                status=result.status,
            )
        values = result.y.T
    if not np.all(np.isfinite(values)):
        raise IntegrationError(
            "ODE integration produced non-finite values (NaN/Inf); the model "
            "likely has an invalid parameter or expression",
            backend="scipy-prepared",
            method=integrator,
            interval=(float(t_eval[0]), float(t_eval[-1])),
            last_finite_state=last_finite_state(values),
            status="non_finite_state",
        )
    return ScipySolution(
        times=t_eval,
        values=values,
        state_names=compiled.state_names,
        run_metadata=run_metadata,
        trajectory=trajectory,
        parameter_values=tuple(bound_parameters.items()),
    )
