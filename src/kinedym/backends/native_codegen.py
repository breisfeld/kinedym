"""Lower checked model IR to native C RHS and vendored LSODA libraries."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import numpy as np

from kinedym.backends._schedule import TIME_TOLERANCE, WINDOW_COINCIDENCE_FRACTION
from kinedym.backends.native_compiler import (
    NativeCompilerChoice,
    compile_native_library,
    native_library_name,
    release_windows_native_library,
    resolve_native_compiler,
    selected_native_compiler,
)
from kinedym.backends.numeric_plan import (
    NumericPlan,
    NumericPlanError,
    select_branches,
    validate_scheduled_actions,
)
from kinedym.forcing import PIECEWISE_GATE, forcing_calls
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    DerivedIR,
    EventOperation,
    ExpressionIR,
    FunctionCallIR,
    ModelIR,
    NameIR,
    NumberIR,
    OutputIR,
    RootEventIR,
    UnaryOperator,
    UnaryOpIR,
    UnitAnnotatedIR,
)


class NativeCodegenError(ValueError):
    """The checked model is outside this first native-lowering slice."""


@dataclass(frozen=True, slots=True)
class _RepeatTangentIR(ExpressionIR):
    """Internal derivative of a fixed-schedule repeated pulse magnitude."""

    repeat_index: int
    parameter_index: int
    span: None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "native_repeat_tangent",
            "repeat_index": self.repeat_index,
            "parameter_index": self.parameter_index,
        }


@dataclass(frozen=True, slots=True)
class _SwitchIR(ExpressionIR):
    """Internal comparison held piecewise constant by native sensitivities.

    A non-``None`` ``index`` names a switch surface whose truth value is
    frozen between located crossings; ``None`` marks a comparison that cannot
    move along a trajectory, or only selects an output, and is evaluated
    directly.
    """

    comparison: BinaryOpIR
    index: int | None = None
    span: None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "native_switch",
            "index": self.index,
            "comparison": self.comparison.to_json(),
        }


_COMPARISON_OPERATORS = frozenset(
    {
        BinaryOperator.LESS,
        BinaryOperator.LESS_EQUAL,
        BinaryOperator.GREATER,
        BinaryOperator.GREATER_EQUAL,
        BinaryOperator.EQUAL,
        BinaryOperator.NOT_EQUAL,
    }
)
_ORDERING_OPERATORS = frozenset(
    {
        BinaryOperator.LESS,
        BinaryOperator.LESS_EQUAL,
        BinaryOperator.GREATER,
        BinaryOperator.GREATER_EQUAL,
    }
)
_FORCING_FUNCTIONS = frozenset({"pulse", "step", "repeat", "sequence", PIECEWISE_GATE})
_NATIVE_SWITCH_FAILURE = -100
_NATIVE_DENSE_STEP_LIMIT = -8


_C_MATH: Mapping[str, str] = {
    "exp": "exp",
    "log": "log",
    "log10": "log10",
    "log2": "log2",
    "expm1": "expm1",
    "log1p": "log1p",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "sqrt": "sqrt",
    "abs": "fabs",
    "floor": "floor",
    "ceil": "ceil",
    "atan2": "atan2",
    "hypot": "hypot",
    "mod": "fmod",
}


@dataclass(frozen=True, slots=True)
class NativeRHS:
    source_path: Path
    library_path: Path
    state_names: tuple[str, ...]
    parameter_names: tuple[str, ...]


def _assert_common_supported(
    model: ModelIR,
    *,
    allow_scheduled_jumps: bool = False,
    allow_root_events: bool = False,
) -> None:
    """Shared slice checks: events, discrete systems, numeric parameters.

    Scheduled state-jump events pass when ``allow_scheduled_jumps`` (the ODE
    artifact's dosing slice); the RHS-only and derivative artifacts keep the
    blanket rejection. The ODE value artifact also admits opt-in root events.
    """
    if model.events and not allow_scheduled_jumps:
        raise NativeCodegenError("events are outside the native RHS slice")
    if model.root_events and not allow_root_events:
        raise NativeCodegenError("root events are outside the native RHS slice")
    if model.discrete_system is not None:
        raise NativeCodegenError("discrete systems are outside the native RHS slice")
    from kinedym.checker.dependencies import expression_dependencies
    from kinedym.ir import NameIR

    parameter_names = {item.name for item in model.parameters}
    for parameter in model.parameters:
        if isinstance(parameter.expression, NumberIR):
            continue
        # Compartment-implicit structural parameters (e.g. ``central.volume``)
        # alias an explicit numeric parameter, and derived parameter
        # expressions (e.g. ``Flow_alv = Flow_pul * 0.7``) are parameter-only
        # schedules; both resolve through the runtime parameter environment
        # like the SciPy backend does instead of rejecting the model.
        if (
            isinstance(parameter.expression, NameIR)
            and len(parameter.expression.parts) == 1
            and parameter.expression.parts[0] in parameter_names
        ):
            continue
        # A constant expression with no unresolved dependencies (e.g.
        # ``PPM_per_mg_per_l = 72.0 / 0.488``) folds like the SciPy parameter
        # environment does.
        dependencies = expression_dependencies(parameter.expression)
        if dependencies <= parameter_names:
            continue
        raise NativeCodegenError(
            f"parameter {parameter.name!r} is not resolvable from the model's "
            "own parameters; only direct numeric, alias, or parameter-only "
            "derived parameter expressions are supported in this slice"
        )


def _assert_supported(model: ModelIR) -> None:
    """Strict slice check: RHS-only and derivative artifacts take no events."""
    _assert_common_supported(model, allow_scheduled_jumps=False)


def _assert_ode_supported(model: ModelIR) -> None:
    """ODE-artifact slice check: scheduled state jumps pass the event gate.

    The event *forms* themselves are validated by ``_assert_events_supported``;
    this check only lifts the blanket event rejection for the ODE artifact.
    """
    _assert_common_supported(model, allow_scheduled_jumps=True, allow_root_events=True)


def _expression_c(
    expression: ExpressionIR,
    resolve: Callable[[str], str],
    repeat_names: Mapping[int, str] | None = None,
) -> str:
    if isinstance(expression, _RepeatTangentIR):
        return (
            f"kinedym_repeat_tangent_{expression.repeat_index}_"
            f"{expression.parameter_index}(time, parameters)"
        )
    if isinstance(expression, _SwitchIR):
        live = _expression_c(expression.comparison, resolve, repeat_names)
        if expression.index is None:
            return live
        mode = f"parameters->switch_mode[{expression.index}]"
        return f"({mode} < 0.0 ? {live} : {mode})"
    if isinstance(expression, NumberIR):
        return repr(float(expression.value))
    if isinstance(expression, NameIR):
        return resolve(".".join(expression.parts))
    if isinstance(expression, UnitAnnotatedIR):
        return _expression_c(expression.expression, resolve, repeat_names)
    if isinstance(expression, UnaryOpIR):
        operand = _expression_c(expression.operand, resolve, repeat_names)
        if expression.operator is UnaryOperator.NOT:
            return f"(({operand}) == 0.0 ? 1.0 : 0.0)"
        return f"({expression.operator.value}{operand})"
    if isinstance(expression, BinaryOpIR):
        left = _expression_c(expression.left, resolve, repeat_names)
        right = _expression_c(expression.right, resolve, repeat_names)
        if expression.operator is BinaryOperator.AND:
            return f"((({left}) != 0.0) && (({right}) != 0.0) ? 1.0 : 0.0)"
        if expression.operator is BinaryOperator.OR:
            return f"((({left}) != 0.0) || (({right}) != 0.0) ? 1.0 : 0.0)"
        if expression.operator in {
            BinaryOperator.LESS,
            BinaryOperator.LESS_EQUAL,
            BinaryOperator.GREATER,
            BinaryOperator.GREATER_EQUAL,
            BinaryOperator.EQUAL,
            BinaryOperator.NOT_EQUAL,
        }:
            return f"(({left}) {expression.operator.value} ({right}) ? 1.0 : 0.0)"
        operator = (
            "**"
            if expression.operator is BinaryOperator.POWER
            else expression.operator.value
        )
        if expression.operator is BinaryOperator.POWER:
            return f"pow({left}, {right})"
        return f"({left} {operator} {right})"
    if isinstance(expression, FunctionCallIR):
        # Unit conversion has already been applied by the compiler.
        if expression.name == "convert":
            return f"({_expression_c(expression.arguments[0], resolve)})"
        if expression.name == "select":
            # `args` are [c1, v1, c2, v2, ..., default]: the first value whose
            # condition is non-zero wins, else the default. Nested ternaries,
            # built from the back, so they short-circuit like the interpreter.
            branches = tuple(select_branches(expression))
            rendered = _expression_c(expression.arguments[-1], resolve, repeat_names)
            for condition_ir, value_ir in reversed(branches):
                condition = _expression_c(condition_ir, resolve, repeat_names)
                value = _expression_c(value_ir, resolve, repeat_names)
                rendered = f"(({condition}) != 0.0 ? {value} : {rendered})"
            return rendered
        if expression.name == "sequence":
            # Overlapping shapes add, exactly as forcing.py sums them.
            if repeat_names is None:
                raise NativeCodegenError(
                    "forcing construct 'sequence' is outside the native RHS slice"
                )
            parts = [
                _expression_c(part, resolve, repeat_names)
                for part in expression.arguments
            ]
            return "(" + " + ".join(parts or ["0.0"]) + ")"
        if expression.name in {"pulse", "step", "repeat", PIECEWISE_GATE}:
            if repeat_names is None:
                raise NativeCodegenError(
                    f"forcing construct {expression.name!r} is outside the "
                    "native RHS slice"
                )
            if expression.name == "repeat":
                helper = repeat_names.get(id(expression))
                if helper is None:
                    raise NativeCodegenError("unregistered repeat forcing expression")
                return f"{helper}(time, parameters)"
            start = expression.named_arguments.get("start", NumberIR(0.0))
            start_source = _expression_c(start, resolve, repeat_names)
            if expression.name == PIECEWISE_GATE:
                previous = expression.named_arguments.get("previous")
                previous_source = (
                    "-INFINITY"
                    if previous is None
                    else _expression_c(previous, resolve, repeat_names)
                )
                return (
                    f"kinedym_piecewise_due(time, ({start_source}),"
                    f" ({previous_source}), parameters->exact_forcing_time)"
                )
            magnitude = _expression_c(expression.arguments[0], resolve, repeat_names)
            if expression.name == "step":
                return f"((time >= ({start_source})) ? ({magnitude}) : 0.0)"
            duration = expression.named_arguments.get("duration")
            if duration is None:
                raise NativeCodegenError("pulse requires a duration")
            duration_source = _expression_c(duration, resolve, repeat_names)
            return (
                f"(kinedym_pulse_active(time, ({start_source}), ({start_source})"
                f" + ({duration_source}), parameters->exact_forcing_time)"
                f" ? ({magnitude}) : 0.0)"
            )
        arguments_rendered = [
            _expression_c(argument, resolve, repeat_names)
            for argument in expression.arguments
        ]
        if expression.name == "normal_cdf" and len(arguments_rendered) == 1:
            return f"(0.5 * erfc(-({arguments_rendered[0]}) * 0.7071067811865476))"
        if expression.name == "clamp" and len(arguments_rendered) == 3:
            value, lower, upper = arguments_rendered
            return f"fmin(fmax({value}, {lower}), {upper})"
        if expression.name not in _C_MATH:
            raise NativeCodegenError(f"unsupported builtin: {expression.name!r}")
        return f"{_C_MATH[expression.name]}({', '.join(arguments_rendered)})"
    raise NativeCodegenError(
        f"unsupported expression node: {type(expression).__name__}"
    )


def build_native_rhs_source(model: ModelIR, plan: NumericPlan) -> str:
    _assert_supported(model)
    state_names = plan.state_names
    parameter_names = plan.parameter_names
    derived_by_name = {derived.name: derived for derived in model.derived_values}
    state_index = {name: index for index, name in enumerate(state_names)}

    def resolve(name: str) -> str:
        if name == "t":
            return "t"
        if name in state_index:
            return f"y_{state_index[name]}"
        if name in parameter_names:
            return f"p_{parameter_names.index(name)}"
        if name in derived_by_name:
            return f"d_{plan.derived_names.index(name)}"
        raise NativeCodegenError(f"unresolved name in native RHS: {name!r}")

    lines = [
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <stdio.h>",
        "",
        "typedef struct {",
    ]
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index};")
    lines.extend(["} KinedymNativeParameters;", "", "int kinedym_rhs("])
    lines.extend(
        [
            "    double t,",
            "    const double *y,",
            "    double *dydt,",
            "    void *user_data",
            ") {",
            "    (void)t;",
            "    if (y == NULL || dydt == NULL || user_data == NULL) {",
            "        return -1;",
            "    }",
            "    const KinedymNativeParameters *parameters = "
            "(const KinedymNativeParameters *)user_data;",
            "    (void)parameters;",
        ]
    )
    for index in range(len(parameter_names)):
        lines.append(f"    double p_{index} = parameters->p_{index};")
    for index in range(len(state_names)):
        lines.append(f"    double y_{index} = y[{index}];")
    for index, name in enumerate(plan.derived_names):
        expression = derived_by_name[name].expression
        lines.append(f"    double d_{index} = {_expression_c(expression, resolve)};")
    for equation in model.equations:
        target_index = state_index[equation.target]
        rhs_source = " + ".join(_expression_c(term, resolve) for term in equation.terms)
        lines.append(f"    dydt[{target_index}] = {rhs_source};")
    lines.extend(["    return 0;", "}", ""])
    return "\n".join(lines)


def _compile(
    source_path: Path,
    library_path: Path,
    compiler: NativeCompilerChoice | None = None,
) -> None:
    compile_native_library(
        resolve_native_compiler(selected_native_compiler(compiler)),
        library_path,
        (source_path,),
    )


def build_native_rhs(
    model: ModelIR,
    plan: NumericPlan,
    workdir: Path | None = None,
    *,
    compiler: NativeCompilerChoice | None = None,
) -> NativeRHS:
    """Generate, compile, and return a native RHS shared library."""
    workdir = workdir or Path(tempfile.mkdtemp(prefix="kinedym-native-rhs-"))
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "native_rhs.c"
    library_path = workdir / native_library_name("libnative_rhs")
    source_path.write_text(build_native_rhs_source(model, plan))
    _compile(source_path, library_path, compiler)
    return NativeRHS(
        source_path=source_path,
        library_path=library_path,
        state_names=plan.state_names,
        parameter_names=plan.parameter_names,
    )


def native_rhs_values(
    native: NativeRHS,
    time: float,
    state: Sequence[float],
    parameters: Mapping[str, float],
) -> np.ndarray:
    """Call the generated RHS once for tests and callers, not for solving."""
    import ctypes

    if len(state) != len(native.state_names):
        raise ValueError("state length mismatch")
    if set(parameters) != set(native.parameter_names):
        raise ValueError("parameter set mismatch")

    class ParameterStruct(ctypes.Structure):
        _fields_ = [(name, ctypes.c_double) for name in native.parameter_names]

    parameter_struct = ParameterStruct()
    for name, value in parameters.items():
        setattr(parameter_struct, name, float(value))
    state_array = np.ascontiguousarray(state, dtype=np.float64)
    derivative_array = np.empty(len(state), dtype=np.float64)
    library = ctypes.CDLL(str(native.library_path))
    try:
        library.kinedym_rhs.restype = ctypes.c_int
        library.kinedym_rhs.argtypes = [
            ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_void_p,
        ]
        status = library.kinedym_rhs(
            float(time), state_array, derivative_array, ctypes.byref(parameter_struct)
        )
    finally:
        release_windows_native_library(library)
    if status != 0:
        raise RuntimeError(f"native RHS returned status {status}")
    return derivative_array


KINEDYM_NATIVE_ABI_VERSION = 2

KINEDYM_CAPABILITY_SOLVE = 1 << 0
KINEDYM_CAPABILITY_OUTPUT = 1 << 1
KINEDYM_CAPABILITY_STATE_JACOBIAN = 1 << 2
KINEDYM_CAPABILITY_OUTPUT_DERIVATIVES = 1 << 3
KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES = 1 << 4
KINEDYM_CAPABILITY_TARGET_GRADIENT = 1 << 5
KINEDYM_CAPABILITY_VECTOR_ATOL = 1 << 6
KINEDYM_CAPABILITY_SENSITIVITY_ATOL = 1 << 7
KINEDYM_CAPABILITY_DENSE_OUTPUT = 1 << 8

KINEDYM_NATIVE_CAPABILITIES = KINEDYM_CAPABILITY_SOLVE | KINEDYM_CAPABILITY_OUTPUT


def _vector_atol_create_lines(
    state_count: int, *, sensitivities: bool = False
) -> list[str]:
    """Copy physical weights without changing the existing ABI signatures."""
    lines = [
        "int kinedym_context_create_vector_atol(",
        "    const double *initial_state, const double *parameters, double rtol,",
        "    const double *atol, int atol_count, long max_num_steps,",
        "    double max_step, void **context_out, char *error_buffer,",
        "    int error_buffer_length) {",
        "    if (context_out == NULL) return -1;",
        "    *context_out = NULL;",
        f"    if (atol_count != {state_count} || (atol_count > 0 && atol == NULL)",
        "        || !isfinite(rtol) || rtol <= 0.0 || max_num_steps <= 0",
        "        || !isfinite(max_step) || max_step < 0.0) {",
        "        write_error(error_buffer, error_buffer_length,",
        '            "invalid native state tolerance arguments");',
        "        return -1;",
        "    }",
        "    for (int index = 0; index < atol_count; index++) {",
        "        if (!isfinite(atol[index]) || atol[index] <= 0.0) {",
        "            write_error(error_buffer, error_buffer_length,",
        '                "native state tolerances must be finite and positive");',
        "            return -1;",
        "        }",
        "    }",
        # prepare allocates workspaces, but LSODA reads error weights only on
        # its first solve. Copy all validated components before that solve.
        "    double initial_atol = atol_count > 0 ? atol[0] : 1e-12;",
        "    int status = kinedym_context_create(initial_state, parameters, rtol,",
        "        initial_atol, max_num_steps, max_step, context_out, error_buffer,",
        "        error_buffer_length);",
        "    if (status != 0) return status;",
    ]
    if state_count:
        lines.extend(
            [
                "    KinedymNativeContext *context =",
                "        (KinedymNativeContext *)*context_out;",
                "    for (int index = 0; index < atol_count; index++) {",
                "        context->atol[index] = atol[index];",
                *(
                    ["        context->sens_atol[index] = atol[index];"]
                    if sensitivities
                    else []
                ),
                "    }",
            ]
        )
    return [*lines, "    return 0;", "}", ""]


def _component_atol_create_lines(state_count: int, parameter_count: int) -> list[str]:
    """Validate both arrays before allocation and own the augmented weights."""
    count = state_count * parameter_count
    lines = [
        "int kinedym_context_create_component_atol(",
        "    const double *initial_state, const double *parameters, double rtol,",
        "    const double *state_atol, int state_count, double sensitivity_rtol,",
        "    const double *sensitivity_atol, int sensitivity_count,",
        "    long max_num_steps, double max_step, void **context_out,",
        "    char *error_buffer, int error_buffer_length) {",
        "    if (context_out == NULL) return -1;",
        "    *context_out = NULL;",
        f"    if (sensitivity_count != {count}",
        "        || (sensitivity_count > 0 && sensitivity_atol == NULL)",
        "        || !isfinite(sensitivity_rtol) || sensitivity_rtol <= 0.0) {",
        "        write_error(error_buffer, error_buffer_length,",
        '            "invalid native sensitivity tolerance arguments");',
        "        return -1;",
        "    }",
        "    for (int index = 0; index < sensitivity_count; index++) {",
        "        if (!isfinite(sensitivity_atol[index])",
        "            || sensitivity_atol[index] <= 0.0) {",
        "            write_error(error_buffer, error_buffer_length,",
        '                "native sensitivity tolerances must be finite and positive");',
        "            return -1;",
        "        }",
        "    }",
        "    int status = kinedym_context_create_vector_atol(initial_state,",
        "        parameters, rtol, state_atol, state_count, max_num_steps,",
        "        max_step, context_out, error_buffer, error_buffer_length);",
        "    if (status != 0) return status;",
    ]
    if count:
        lines.extend(
            [
                "    KinedymNativeContext *context =",
                "        (KinedymNativeContext *)*context_out;",
                "    for (int index = 0; index < sensitivity_count; index++) {",
                "        context->sens_rtol[KINEDYM_NATIVE_STATE_COUNT + index] =",
                "            sensitivity_rtol;",
                "        context->sens_atol[KINEDYM_NATIVE_STATE_COUNT + index] =",
                "            sensitivity_atol[index];",
                "    }",
            ]
        )
    return [*lines, "    return 0;", "}", ""]


def _native_outputs(model: ModelIR) -> tuple[tuple[str, ExpressionIR], ...]:
    from kinedym.expression_format import expression_label

    outputs: list[tuple[str, ExpressionIR]] = []
    for output in model.outputs:
        if not output.expressions:
            continue
        for expression in output.expressions:
            name = output.name or expression_label(expression)
            if any(existing == name for existing, _ in outputs):
                raise NativeCodegenError(f"duplicate output name: {name!r}")
            outputs.append((name, expression))
    if not outputs:
        raise NativeCodegenError("at least one output is required")
    return tuple(outputs)


def _native_output_names(model: ModelIR) -> tuple[str, ...]:
    return tuple(name for name, _ in _native_outputs(model))


def _sens_index_array_lines(
    sensitivity_ids: tuple[str, ...],
    plan: NumericPlan,
) -> list[str]:
    """Static map from each sensitivity column to its differentiated parameter."""
    parameter_index = {name: index for index, name in enumerate(plan.parameter_names)}
    indices = ", ".join(str(parameter_index[name]) for name in sensitivity_ids)
    return [
        "static const int KINEDYM_SENSITIVITY_PARAMETER_INDEX[",
        "    KINEDYM_NATIVE_SENSITIVITY_COUNT] = {" + indices + "};",
        "",
    ]


def _selected_sensitivity_ids(
    plan: NumericPlan, requested: Sequence[str] | None
) -> tuple[str, ...]:
    """Validate the physical parameter columns shared by both native solvers."""
    if not plan.parameter_names:
        raise NativeCodegenError("forward sensitivities require at least one parameter")
    selected = tuple(plan.parameter_names if requested is None else requested)
    unknown = [name for name in selected if name not in plan.parameter_names]
    if unknown:
        raise NativeCodegenError(f"unknown sensitivity parameters: {unknown}")
    if not selected:
        raise NativeCodegenError("sensitivity selection must not be empty")
    if len(set(selected)) != len(selected):
        raise NativeCodegenError("duplicate sensitivity parameters")
    return selected


def _sensitivity_derivative_lines(
    model: ModelIR,
    plan: NumericPlan,
    *,
    include_rhs_jacobian: bool,
    repeat_names: Mapping[int, str],
    repeat_call_indices: Mapping[int, int],
    sensitivity_ids: tuple[str, ...],
) -> list[str]:
    """Emit the analytic derivatives shared by sensitivity solver backends."""
    from kinedym.backends.native_derivative_codegen import (
        _initial_jacobian_lines,
        _output_jacobian_lines,
        _output_parameter_jacobian_lines,
        _rhs_jacobian_lines,
        _rhs_parameter_jacobian_lines,
    )

    lines: list[str] = []
    if include_rhs_jacobian:
        lines.extend(
            _rhs_jacobian_lines(
                model,
                plan,
                plan.state_names,
                plan.parameter_names,
                repeat_names=repeat_names,
                repeat_call_indices=repeat_call_indices,
            )
        )
    lines.extend(
        _rhs_parameter_jacobian_lines(
            model,
            plan,
            plan.state_names,
            plan.parameter_names,
            repeat_names=repeat_names,
            repeat_call_indices=repeat_call_indices,
            selected_parameter_names=frozenset(sensitivity_ids),
        )
    )
    lines.extend(
        _output_jacobian_lines(
            model,
            plan,
            plan.state_names,
            plan.parameter_names,
            repeat_names=repeat_names,
            repeat_call_indices=repeat_call_indices,
        )
    )
    lines.extend(
        _output_parameter_jacobian_lines(
            model,
            plan,
            plan.state_names,
            plan.parameter_names,
            repeat_names=repeat_names,
            repeat_call_indices=repeat_call_indices,
            selected_parameter_names=frozenset(sensitivity_ids),
        )
    )
    lines.extend(
        _initial_jacobian_lines(model, plan, plan.state_names, plan.parameter_names)
    )
    return lines


def _collect_repeat_calls(
    model: ModelIR,
) -> list[FunctionCallIR]:
    """Deterministically collect ``repeat(...)`` forcing calls for lowering."""
    found: list[FunctionCallIR] = []
    seen: set[int] = set()

    def visit(expression: ExpressionIR) -> None:
        if isinstance(expression, FunctionCallIR):
            if expression.name == "repeat" and id(expression) not in seen:
                seen.add(id(expression))
                found.append(expression)
            for argument in expression.arguments:
                visit(argument)
            for argument in expression.named_arguments.values():
                visit(argument)
        elif isinstance(expression, UnaryOpIR):
            visit(expression.operand)
        elif isinstance(expression, BinaryOpIR):
            visit(expression.left)
            visit(expression.right)
        elif isinstance(expression, UnitAnnotatedIR):
            visit(expression.expression)
        elif isinstance(expression, _SwitchIR):
            visit(expression.comparison)

    for parameter in model.parameters:
        visit(parameter.expression)
    for state in model.states:
        visit(state.initial)
    for derived in model.derived_values:
        visit(derived.expression)
    for equation in model.equations:
        for term in equation.terms:
            visit(term)
    return found


def _referenced_names(expression: ExpressionIR) -> set[str]:
    """Every dotted name a single expression reads, direct or nested.

    Mirrors ``_collect_repeat_calls``'s traversal exactly (same node types,
    same descent into every ``FunctionCallIR`` argument and named argument)
    so a name used only inside a ``pulse``/``step``/``repeat`` call's
    arguments is not missed.
    """
    found: set[str] = set()

    def visit(node: ExpressionIR) -> None:
        if isinstance(node, NameIR):
            found.add(".".join(node.parts))
        elif isinstance(node, FunctionCallIR):
            for argument in node.arguments:
                visit(argument)
            for argument in node.named_arguments.values():
                visit(argument)
        elif isinstance(node, UnaryOpIR):
            visit(node.operand)
        elif isinstance(node, BinaryOpIR):
            visit(node.left)
            visit(node.right)
        elif isinstance(node, UnitAnnotatedIR):
            visit(node.expression)
        elif isinstance(node, _SwitchIR):
            visit(node.comparison)

    visit(expression)
    return found


def _live_derived_indices(
    plan: NumericPlan,
    derived_by_name: Mapping[str, DerivedIR],
    roots: Sequence[ExpressionIR],
) -> set[int]:
    """Which ``plan.derived_names`` indices a function's own roots need.

    ``plan.derived_names`` is topologically ordered (a derived expression may
    reference only earlier names), so a single reverse pass correctly
    computes the full transitive closure: mark a name live from the roots or
    from an already-live later expression, then fold its own referenced
    names in before moving further back.
    """
    live_names: set[str] = set()
    for root in roots:
        live_names |= _referenced_names(root)
    live_indices: set[int] = set()
    for index in reversed(range(len(plan.derived_names))):
        name = plan.derived_names[index]
        if name in live_names:
            live_indices.add(index)
            live_names |= _referenced_names(derived_by_name[name].expression)
    return live_indices


def native_switch_surfaces(
    model: ModelIR, sensitivity_ids: Sequence[str]
) -> tuple[BinaryOpIR, ...]:
    """Return right-hand-side comparisons whose crossing time can move.

    A comparison moves when it reads a state, or reads time together with a
    selected sensitivity parameter, directly or through derived values.
    Moving comparisons inside forcing arguments are rejected because forcing
    helpers are evaluated at shifted times.
    """
    from kinedym.backends.native_derivative_codegen import _references
    from kinedym.expression_format import expression_label

    derived = {item.name: item.expression for item in model.derived_values}
    state_names = tuple(state.name for state in model.states)

    def reads(expression: ExpressionIR, names: Sequence[str]) -> bool:
        return any(_references(expression, name, derived) for name in names)

    def moves(expression: ExpressionIR) -> bool:
        return reads(expression, state_names) or (
            reads(expression, ("t", "time")) and reads(expression, sensitivity_ids)
        )

    found: dict[int, BinaryOpIR] = {}
    visited: set[tuple[str, str | None]] = set()

    def visit(expression: ExpressionIR, forcing: str | None) -> None:
        if isinstance(expression, NameIR):
            name = ".".join(expression.parts)
            if name in derived and (name, forcing) not in visited:
                visited.add((name, forcing))
                visit(derived[name], forcing)
        elif isinstance(expression, UnitAnnotatedIR):
            visit(expression.expression, forcing)
        elif isinstance(expression, UnaryOpIR):
            visit(expression.operand, forcing)
        elif isinstance(expression, BinaryOpIR):
            if expression.operator in _ORDERING_OPERATORS and moves(expression):
                if forcing is not None:
                    raise NativeCodegenError(
                        f"comparison {expression_label(expression)!r} inside "
                        f"forcing {forcing!r} moves with a state or sampled "
                        "parameter; native sensitivities locate switches only "
                        "outside forcing arguments"
                    )
                found.setdefault(id(expression), expression)
            visit(expression.left, forcing)
            visit(expression.right, forcing)
        elif isinstance(expression, FunctionCallIR):
            inner = (
                expression.name if expression.name in _FORCING_FUNCTIONS else forcing
            )
            for argument in (
                *expression.arguments,
                *expression.named_arguments.values(),
            ):
                visit(argument, inner)

    for equation in model.equations:
        for term in equation.terms:
            visit(term, None)
    return tuple(found.values())


def _freeze_switches(
    model: ModelIR, surfaces: Sequence[BinaryOpIR]
) -> tuple[ModelIR, tuple[BinaryOpIR, ...]]:
    """Wrap every comparison for sensitivity code generation.

    Surfaces become mode-controlled switches; other comparisons are wrapped
    without an index so derivative lowering treats them as piecewise constant.
    Returns the rewritten model and the rewritten surfaces in index order.
    """
    from kinedym.expression_format import expression_label

    indices = {id(comparison): index for index, comparison in enumerate(surfaces)}
    rewritten: dict[int, BinaryOpIR] = {}

    def rewrite(expression: ExpressionIR) -> ExpressionIR:
        if isinstance(expression, UnitAnnotatedIR):
            inner = rewrite(expression.expression)
            if inner is expression.expression:
                return expression
            return replace(expression, expression=inner)
        if isinstance(expression, UnaryOpIR):
            operand = rewrite(expression.operand)
            if operand is expression.operand:
                return expression
            return replace(expression, operand=operand)
        if isinstance(expression, BinaryOpIR):
            left = rewrite(expression.left)
            right = rewrite(expression.right)
            node = (
                expression
                if left is expression.left and right is expression.right
                else replace(expression, left=left, right=right)
            )
            if expression.operator not in _COMPARISON_OPERATORS:
                return node
            index = indices.get(id(expression))
            if index is not None:
                rewritten[index] = node
            return _SwitchIR(node, index)
        if isinstance(expression, FunctionCallIR):
            arguments = tuple(rewrite(argument) for argument in expression.arguments)
            named = {
                key: rewrite(value) for key, value in expression.named_arguments.items()
            }
            if all(
                new is old
                for new, old in zip(arguments, expression.arguments, strict=True)
            ) and all(
                named[key] is value for key, value in expression.named_arguments.items()
            ):
                return expression
            return replace(
                expression,
                arguments=arguments,
                named_arguments=MappingProxyType(named),
            )
        return expression

    outputs: list[OutputIR] = []
    for output in model.outputs:
        expressions = tuple(rewrite(expression) for expression in output.expressions)
        if all(
            new is old for new, old in zip(expressions, output.expressions, strict=True)
        ):
            outputs.append(output)
        elif output.name is not None:
            outputs.append(replace(output, expressions=expressions))
        else:
            # Unnamed outputs keep the labels of their source expressions.
            outputs.extend(
                replace(output, expressions=(new,), name=expression_label(old))
                for new, old in zip(expressions, output.expressions, strict=True)
            )
    frozen = replace(
        model,
        derived_values=tuple(
            replace(item, expression=rewrite(item.expression))
            for item in model.derived_values
        ),
        states=tuple(
            replace(state, initial=rewrite(state.initial)) for state in model.states
        ),
        equations=tuple(
            replace(equation, terms=tuple(rewrite(term) for term in equation.terms))
            for equation in model.equations
        ),
        outputs=tuple(outputs),
    )
    if len(rewritten) != len(surfaces):
        raise NativeCodegenError("switch surface is outside the rewritten model")
    return frozen, tuple(rewritten[index] for index in range(len(surfaces)))


def _c_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


_SWITCH_SOLVER_SOURCE = """
static int kinedym_switch_truth(int index, double gap) {
    double oriented = KINEDYM_SWITCH_SIGN[index] * gap;
    return KINEDYM_SWITCH_STRICT[index] ? oriented > 0.0 : oriented >= 0.0;
}

static int kinedym_switch_consistent(const KinedymNativeContext *context,
    int index, double gap) {
    return kinedym_switch_truth(index, gap)
        == (context->parameters.switch_mode[index] > 0.5);
}

/* Positive while the frozen mode agrees with the live comparison. */
static double kinedym_switch_margin(const KinedymNativeContext *context,
    int index, double gap) {
    double oriented = KINEDYM_SWITCH_SIGN[index] * gap;
    return context->parameters.switch_mode[index] > 0.5 ? oriented : -oriented;
}

static double kinedym_switch_tolerance(const KinedymNativeContext *context,
    double scale) {
    return 10.0 * context->rtol[0] * scale;
}

static int kinedym_switch_fail(KinedymNativeContext *context, int index,
    const char *reason) {
    if (index >= 0)
        snprintf(context->switch_error, sizeof(context->switch_error),
            "switch '%s': %s", KINEDYM_SWITCH_LABELS[index], reason);
    else
        snprintf(context->switch_error, sizeof(context->switch_error),
            "switch handling failed: %s", reason);
    return KINEDYM_SWITCH_FAILURE;
}

static int kinedym_switch_refine_guard(double time, const double *state,
    void *user_data, double *value) {
    KinedymNativeContext *context = (KinedymNativeContext *)user_data;
    double gaps[KINEDYM_NATIVE_SWITCH_COUNT];
    double scales[KINEDYM_NATIVE_SWITCH_COUNT];
    if (kinedym_switch_gaps(time, state, &context->parameters, gaps,
            scales) != 0) return -1;
    int index = context->switch_refine_index;
    *value = kinedym_switch_margin(context, index, gaps[index]);
    return 0;
}

/* Crossing-time derivative dtau/dp = -(g_x s + g_p) / (g_x f + g_t). */
static int kinedym_switch_crossing_derivative(KinedymNativeContext *context,
    int index, double time, const double *rhs, double *crossing) {
    double gap_state[KINEDYM_NATIVE_STATE_COUNT];
    double gap_parameter[KINEDYM_NATIVE_SENSITIVITY_COUNT];
    double gap_time;
    if (kinedym_switch_jacobian(index, time, context->sens_state,
            &context->parameters, gap_state, gap_parameter, &gap_time) != 0)
        return -1;
    double denominator = gap_time;
    double scale = fabs(gap_time);
    for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++) {
        double term = gap_state[row] * rhs[row];
        denominator += term;
        scale += fabs(term);
    }
    if (!isfinite(denominator) || fabs(denominator) <= 1e-10 * scale)
        return -1;
    for (int parameter = 0; parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT;
        parameter++) {
        const double *sens = context->sens_state + KINEDYM_NATIVE_STATE_COUNT
            * (parameter + 1);
        double numerator = gap_parameter[parameter];
        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++)
            numerator += gap_state[row] * sens[row];
        crossing[parameter] = -numerator / denominator;
        if (!isfinite(crossing[parameter])) return -1;
    }
    return 0;
}

/* Flip the switches marked in flip at one located crossing and jump the
 * tangents by (f_before - f_after) * dtau/dp. Switches flipped together must
 * share dtau/dp, as complementary comparisons of one condition do; returns
 * -1 for a tangential crossing and -2 for differing crossing derivatives. */
static int kinedym_switch_saltation(KinedymNativeContext *context, int first,
    const int *flip, double time) {
    double rhs_before[KINEDYM_NATIVE_STATE_COUNT];
    double rhs_after[KINEDYM_NATIVE_STATE_COUNT];
    double crossing[KINEDYM_NATIVE_SENSITIVITY_COUNT];
    double other[KINEDYM_NATIVE_SENSITIVITY_COUNT];
    if (kinedym_rhs(time, context->sens_state, rhs_before,
            &context->parameters) != 0
        || kinedym_switch_crossing_derivative(context, first, time,
            rhs_before, crossing) != 0) return -1;
    for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++) {
        if (index == first || !flip[index]) continue;
        if (kinedym_switch_crossing_derivative(context, index, time,
                rhs_before, other) != 0) return -1;
        for (int parameter = 0; parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT;
            parameter++)
            if (fabs(other[parameter] - crossing[parameter])
                > 1e-6 * (1.0 + fabs(crossing[parameter]))) return -2;
    }
    for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++)
        if (flip[index])
            context->parameters.switch_mode[index] =
                context->parameters.switch_mode[index] > 0.5 ? 0.0 : 1.0;
    if (kinedym_rhs(time, context->sens_state, rhs_after,
            &context->parameters) != 0) return -1;
    for (int parameter = 0; parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT;
        parameter++) {
        double *sens = context->sens_state + KINEDYM_NATIVE_STATE_COUNT
            * (parameter + 1);
        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++)
            sens[row] += (rhs_before[row] - rhs_after[row])
                * crossing[parameter];
    }
    return 0;
}

static int kinedym_switch_start(KinedymNativeContext *context) {
    if (context->switch_started) return 0;
    double gaps[KINEDYM_NATIVE_SWITCH_COUNT];
    double scales[KINEDYM_NATIVE_SWITCH_COUNT];
    if (kinedym_switch_gaps(context->current_time, context->sens_state,
            &context->parameters, gaps, scales) != 0)
        return kinedym_switch_fail(context, -1,
            "a switch condition is not finite at the initial time");
    for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++)
        if (gaps[index] == 0.0) return kinedym_switch_fail(context, index,
            "the initial state lies exactly on the threshold");
    for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++) {
        context->parameters.switch_mode[index] =
            kinedym_switch_truth(index, gaps[index]) ? 1.0 : 0.0;
        context->switch_armed[index] = 1;
    }
    context->switch_started = 1;
    return 0;
}

/* A scheduled jump may move the state across a threshold at a fixed time,
 * which changes the mode without a tangent jump. */
static int kinedym_switch_resync(KinedymNativeContext *context, double time) {
    if (!context->switch_started) return 0;
    double gaps[KINEDYM_NATIVE_SWITCH_COUNT];
    double scales[KINEDYM_NATIVE_SWITCH_COUNT];
    if (kinedym_switch_gaps(time, context->sens_state, &context->parameters,
            gaps, scales) != 0)
        return kinedym_switch_fail(context, -1,
            "a switch condition is not finite after an event");
    for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++) {
        if (kinedym_switch_consistent(context, index, gaps[index])) continue;
        context->parameters.switch_mode[index] =
            context->parameters.switch_mode[index] > 0.5 ? 0.0 : 1.0;
        context->switch_armed[index] =
            kinedym_switch_margin(context, index, gaps[index])
            > kinedym_switch_tolerance(context, scales[index]);
    }
    return 0;
}

static int kinedym_sens_advance(KinedymNativeContext *context,
    double stop_time) {
    double gaps[KINEDYM_NATIVE_SWITCH_COUNT];
    double scales[KINEDYM_NATIVE_SWITCH_COUNT];
    double root_state[KINEDYM_NATIVE_AUGMENTED_COUNT];
    double first_state[KINEDYM_NATIVE_AUGMENTED_COUNT];
    while (context->current_time < stop_time) {
        double left_time = context->current_time;
        context->sens_opt.itask = 5;
        context->sens_opt.tcrit = stop_time;
        int status = lsoda(&context->sens_solver, context->sens_state,
            &context->current_time, stop_time);
        if (status <= 0) return status;
        if (context->current_time <= left_time)
            return kinedym_switch_fail(context, -1,
                "the solver made no progress");
        if (kinedym_switch_gaps(context->current_time, context->sens_state,
                &context->parameters, gaps, scales) != 0)
            return kinedym_switch_fail(context, -1,
                "a switch condition is not finite");
        int first = -1;
        double first_time = context->current_time;
        for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++) {
            double margin = kinedym_switch_margin(context, index, gaps[index]);
            double tolerance = kinedym_switch_tolerance(context, scales[index]);
            if (!context->switch_armed[index]) {
                if (margin > tolerance) context->switch_armed[index] = 1;
                else if (margin < -tolerance)
                    return kinedym_switch_fail(context, index,
                        "the solution returns across the threshold right "
                        "after switching (sliding switch)");
                continue;
            }
            if (kinedym_switch_consistent(context, index, gaps[index]))
                continue;
            double root_time = context->current_time;
            context->switch_refine_index = index;
            /* A step that ends on the threshold (often at tcrit) leaves only
             * a roundoff gap, which the interpolant may not bracket. */
            if (fabs(gaps[index]) <= 1e-13 * (1.0 + scales[index]))
                memcpy(root_state, context->sens_state, sizeof(root_state));
            else if (kinedym_refine_root_in_step(&context->sens_solver,
                    left_time, context->current_time,
                    KINEDYM_NATIVE_AUGMENTED_COUNT,
                    kinedym_switch_refine_guard, context,
                    1e-12 * (1.0 + fabs(context->current_time)), &root_time,
                    root_state) != 0)
                return kinedym_switch_fail(context, index,
                    "the crossing could not be located");
            if (first < 0 || root_time < first_time) {
                first = index;
                first_time = root_time;
                memcpy(first_state, root_state, sizeof(first_state));
            }
        }
        if (first < 0) continue;
        memcpy(context->sens_state, first_state, sizeof(first_state));
        context->current_time = first_time;
        if (kinedym_switch_gaps(first_time, context->sens_state,
                &context->parameters, gaps, scales) != 0)
            return kinedym_switch_fail(context, first,
                "the condition is not finite at the crossing");
        int flip[KINEDYM_NATIVE_SWITCH_COUNT];
        for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++)
            flip[index] = index == first || (context->switch_armed[index]
                && !kinedym_switch_consistent(context, index, gaps[index]));
        int saltation = kinedym_switch_saltation(context, first, flip,
            first_time);
        if (saltation == -2)
            return kinedym_switch_fail(context, first,
                "crosses its threshold at the same time as another switch "
                "with a different crossing-time derivative");
        if (saltation != 0)
            return kinedym_switch_fail(context, first,
                "the crossing is tangential or its derivatives are not finite");
        for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++)
            if (flip[index]) context->switch_armed[index] = 0;
        context->completed_steps += context->sens_solver.common->nst;
        context->completed_jacobian_evaluations +=
            context->sens_solver.common->nje;
        lsoda_reset(&context->sens_solver);
        context->sens_solver.state = 1;
        context->event_reinitializations += 1;
        context->switch_occurrences += 1;
        if (context->switch_occurrences > KINEDYM_NATIVE_SWITCH_LIMIT)
            return kinedym_switch_fail(context, first,
                "exceeded the switch occurrence limit");
    }
    return 1;
}

static int kinedym_sens_failure(KinedymNativeContext *context, int status,
    char *buffer, int length) {
    if (status == KINEDYM_SWITCH_FAILURE) {
        write_error(buffer, length, context->switch_error);
        return -4;
    }
    return kinedym_lsoda_failure(&context->sens_solver, status, buffer, length);
}
"""

_SWITCH_FREE_SOLVER_SOURCE = """
static int kinedym_switch_start(KinedymNativeContext *context) {
    (void)context;
    return 0;
}

static int kinedym_switch_resync(KinedymNativeContext *context, double time) {
    (void)context;
    (void)time;
    return 0;
}

static int kinedym_sens_advance(KinedymNativeContext *context,
    double stop_time) {
    context->sens_opt.tcrit = stop_time;
    return lsoda(&context->sens_solver, context->sens_state,
        &context->current_time, stop_time);
}

static int kinedym_sens_failure(KinedymNativeContext *context, int status,
    char *buffer, int length) {
    return kinedym_lsoda_failure(&context->sens_solver, status, buffer, length);
}
"""


def _native_switch_lines(
    plan: NumericPlan,
    surfaces: Sequence[BinaryOpIR],
    labels: Sequence[str],
    resolve: Callable[[str], str],
    repeat_names: Mapping[int, str],
    repeat_call_indices: Mapping[int, int],
    derived_by_name: Mapping[str, DerivedIR],
    sensitivity_ids: tuple[str, ...],
) -> list[str]:
    """Emit located, piecewise-frozen switches for the sensitivity solver.

    Between crossings each surface keeps its truth value in
    ``parameters->switch_mode``, so the integrated right-hand side and its
    analytic Jacobians are smooth; without surfaces the solver steps directly.
    """
    if not surfaces:
        return [*_SWITCH_FREE_SOLVER_SOURCE.strip().splitlines(), ""]
    from kinedym.backends.native_derivative_codegen import (
        NativeDerivativeCodegenError,
        _differentiate_expression,
    )

    definitions = {name: item.expression for name, item in derived_by_name.items()}
    sides = [
        side for comparison in surfaces for side in (comparison.left, comparison.right)
    ]

    def environment() -> list[str]:
        result = ["    (void)time;", "    (void)parameters;"]
        for index in range(len(plan.parameter_names)):
            result += [
                f"    double p_{index} = parameters->p_{index};",
                f"    (void)p_{index};",
            ]
        for index in range(len(plan.state_names)):
            result += [
                f"    double y_{index} = state[{index}];",
                f"    (void)y_{index};",
            ]
        for index in sorted(_live_derived_indices(plan, derived_by_name, sides)):
            expression = derived_by_name[plan.derived_names[index]].expression
            result += [
                f"    double d_{index} = "
                f"{_expression_c(expression, resolve, repeat_names)};",
                f"    (void)d_{index};",
            ]
        return result

    def derivative(index: int, name: str) -> str:
        comparison = surfaces[index]
        gap = BinaryOpIR(BinaryOperator.SUBTRACT, comparison.left, comparison.right)
        parameter_index = (
            plan.parameter_names.index(name) if name in plan.parameter_names else None
        )
        try:
            value = _differentiate_expression(
                gap,
                name,
                definitions,
                repeat_call_indices=repeat_call_indices,
                repeat_parameter_index=parameter_index,
            )
        except NativeDerivativeCodegenError as error:
            raise NativeCodegenError(
                f"switch {labels[index]!r} has no supported derivative with "
                f"respect to {name!r}: {error}"
            ) from error
        return _expression_c(value, resolve, repeat_names)

    greater = {BinaryOperator.GREATER, BinaryOperator.GREATER_EQUAL}
    strict = {BinaryOperator.GREATER, BinaryOperator.LESS}
    signs = ", ".join(
        "1.0" if comparison.operator in greater else "-1.0" for comparison in surfaces
    )
    strictness = ", ".join(
        "1" if comparison.operator in strict else "0" for comparison in surfaces
    )
    lines = [
        "static const double KINEDYM_SWITCH_SIGN[KINEDYM_NATIVE_SWITCH_COUNT] =",
        f"    {{{signs}}};",
        "static const int KINEDYM_SWITCH_STRICT[KINEDYM_NATIVE_SWITCH_COUNT] =",
        f"    {{{strictness}}};",
        "static const char *const",
        "    KINEDYM_SWITCH_LABELS[KINEDYM_NATIVE_SWITCH_COUNT] = {",
        *(f"    {_c_string(label)}," for label in labels),
        "};",
        "",
        "static int kinedym_switch_gaps(double time, const double *state,",
        "    const KinedymNativeParameters *parameters, double *gaps,",
        "    double *scales) {",
        *environment(),
    ]
    for index, comparison in enumerate(surfaces):
        lines += [
            f"    double left_{index} = "
            f"{_expression_c(comparison.left, resolve, repeat_names)};",
            f"    double right_{index} = "
            f"{_expression_c(comparison.right, resolve, repeat_names)};",
            f"    gaps[{index}] = left_{index} - right_{index};",
            f"    scales[{index}] = fabs(left_{index}) + fabs(right_{index});",
        ]
    lines += [
        "    for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++)",
        "        if (!isfinite(gaps[index])) return -1;",
        "    return 0;",
        "}",
        "",
        "static int kinedym_switch_jacobian(int index, double time,",
        "    const double *state, const KinedymNativeParameters *parameters,",
        "    double *gap_state, double *gap_parameter, double *gap_time) {",
        *environment(),
        "    switch (index) {",
    ]
    for index in range(len(surfaces)):
        lines.append(f"    case {index}:")
        for row, name in enumerate(plan.state_names):
            lines.append(f"        gap_state[{row}] = {derivative(index, name)};")
        for column, name in enumerate(sensitivity_ids):
            lines.append(
                f"        gap_parameter[{column}] = {derivative(index, name)};"
            )
        lines.append(
            f"        *gap_time = ({derivative(index, 't')}) + "
            f"({derivative(index, 'time')});"
        )
        lines.append("        break;")
    lines += [
        "    default:",
        "        return -1;",
        "    }",
        "    for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++)",
        "        if (!isfinite(gap_state[row])) return -1;",
        "    for (int column = 0; column < KINEDYM_NATIVE_SENSITIVITY_COUNT;",
        "        column++) if (!isfinite(gap_parameter[column])) return -1;",
        "    return isfinite(*gap_time) ? 0 : -1;",
        "}",
        "",
        *_SWITCH_SOLVER_SOURCE.strip().splitlines(),
        "",
    ]
    return lines


def _native_root_environment_lines(
    plan: NumericPlan,
    resolve: Callable[[str], str],
    repeat_names: Mapping[int, str],
    derived_by_name: Mapping[str, DerivedIR],
    expressions: Sequence[ExpressionIR],
) -> list[str]:
    """Bind parameters, states and live derived values in a root helper."""
    result = [
        "    const KinedymNativeParameters *parameters =",
        "        &context->parameters;",
        "    (void)parameters;",
        "    (void)time;",
    ]
    for index in range(len(plan.parameter_names)):
        result.extend(
            [
                f"    double p_{index} = parameters->p_{index};",
                f"    (void)p_{index};",
            ]
        )
    for index in range(len(plan.state_names)):
        result.extend(
            [
                f"    double y_{index} = state[{index}];",
                f"    (void)y_{index};",
            ]
        )
    for index in sorted(_live_derived_indices(plan, derived_by_name, expressions)):
        expression = derived_by_name[plan.derived_names[index]].expression
        result.extend(
            [
                f"    double d_{index} = "
                f"{_expression_c(expression, resolve, repeat_names)};",
                f"    (void)d_{index};",
            ]
        )
    return result


def _native_root_jacobian_lines(
    event: RootEventIR,
    event_index: int,
    plan: NumericPlan,
    resolve: Callable[[str], str],
    repeat_names: Mapping[int, str],
    derived_by_name: Mapping[str, DerivedIR],
    sensitivity_ids: tuple[str, ...],
) -> list[str]:
    """Emit guard and reset Jacobians for one root event."""
    from kinedym.backends.native_derivative_codegen import (
        NativeDerivativeCodegenError,
        _differentiate_expression,
    )

    definitions = {name: item.expression for name, item in derived_by_name.items()}

    def derivative_source(expression: ExpressionIR, name: str) -> str:
        try:
            derivative = _differentiate_expression(expression, name, definitions)
        except NativeDerivativeCodegenError as error:
            raise NativeCodegenError(
                f"root event {event.name!r} has an unsupported derivative "
                f"with respect to {name!r}"
            ) from error
        return _expression_c(derivative, resolve, repeat_names)

    def time_derivative_source(expression: ExpressionIR) -> str:
        return (
            f"({derivative_source(expression, 't')}) + "
            f"({derivative_source(expression, 'time')})"
        )

    lines = [
        f"static int kinedym_root_jacobians_{event_index}(double time,",
        "    const double *state, const KinedymNativeContext *context,",
        "    double *guard_state, double *guard_parameter,",
        "    double *guard_time, double *reset_state,",
        "    double *reset_parameter, double *reset_time) {",
        *_native_root_environment_lines(
            plan,
            resolve,
            repeat_names,
            derived_by_name,
            [event.condition, *(reset.value for reset in event.resets)],
        ),
    ]
    for row, state_name in enumerate(plan.state_names):
        lines.append(
            f"    guard_state[{row}] = "
            f"{derivative_source(event.condition, state_name)};"
        )
    for column, parameter_name in enumerate(sensitivity_ids):
        lines.append(
            f"    guard_parameter[{column}] = "
            f"{derivative_source(event.condition, parameter_name)};"
        )
    lines.append(f"    *guard_time = {time_derivative_source(event.condition)};")
    resets_by_target = {reset.target: reset for reset in event.resets}
    for row, state_name in enumerate(plan.state_names):
        selected_reset = resets_by_target.get(state_name)
        for column, derivative_name in enumerate(plan.state_names):
            identity = "1.0" if row == column else "0.0"
            if selected_reset is None:
                derivative = identity
            else:
                value = _expression_c(selected_reset.value, resolve, repeat_names)
                tangent = derivative_source(selected_reset.value, derivative_name)
                if selected_reset.operation is EventOperation.ADD:
                    derivative = f"({identity}) + ({tangent})"
                elif selected_reset.operation is EventOperation.MULTIPLY:
                    derivative = f"({identity}) * ({value}) + y_{row} * ({tangent})"
                else:
                    derivative = tangent
            lines.append(
                f"    reset_state[{row} * KINEDYM_NATIVE_STATE_COUNT + "
                f"{column}] = {derivative};"
            )
        for column, parameter_name in enumerate(sensitivity_ids):
            if selected_reset is None:
                derivative = "0.0"
            else:
                tangent = derivative_source(selected_reset.value, parameter_name)
                derivative = (
                    f"y_{row} * ({tangent})"
                    if selected_reset.operation is EventOperation.MULTIPLY
                    else tangent
                )
            lines.append(
                f"    reset_parameter[{row} * "
                f"KINEDYM_NATIVE_SENSITIVITY_COUNT + {column}] = {derivative};"
            )
        if selected_reset is None:
            time_derivative = "0.0"
        else:
            tangent = time_derivative_source(selected_reset.value)
            time_derivative = (
                f"y_{row} * ({tangent})"
                if selected_reset.operation is EventOperation.MULTIPLY
                else tangent
            )
        lines.append(f"    reset_time[{row}] = {time_derivative};")
    lines.extend(
        [
            "    for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++) {",
            "        if (!isfinite(guard_state[row]) || !isfinite(reset_time[row]))",
            "            return -1;",
            "        for (int column = 0; column < KINEDYM_NATIVE_STATE_COUNT;",
            "            column++) if (!isfinite(reset_state[",
            "                row * KINEDYM_NATIVE_STATE_COUNT + column])) return -1;",
            "        for (int column = 0; column < KINEDYM_NATIVE_SENSITIVITY_COUNT;",
            "            column++) if (!isfinite(reset_parameter[",
            "                row * KINEDYM_NATIVE_SENSITIVITY_COUNT + column]))",
            "                    return -1;",
            "    }",
            "    if (!isfinite(*guard_time)) return -1;",
            "    for (int column = 0; column < KINEDYM_NATIVE_SENSITIVITY_COUNT;",
            "        column++) if (!isfinite(guard_parameter[column])) return -1;",
            "    return 0;",
            "}",
            "",
        ]
    )
    return lines


def _native_root_event_lines(
    model: ModelIR,
    plan: NumericPlan,
    resolve: Callable[[str], str],
    repeat_names: Mapping[int, str],
    derived_by_name: Mapping[str, DerivedIR],
    state_index: Mapping[str, int],
    sensitivity_ids: tuple[str, ...],
) -> list[str]:
    """Emit per-event guards, resets and optional sensitivity Jacobians."""

    def environment_lines(expressions: Sequence[ExpressionIR]) -> list[str]:
        return _native_root_environment_lines(
            plan, resolve, repeat_names, derived_by_name, expressions
        )

    lines: list[str] = []
    for event_index, event in enumerate(model.root_events):
        condition_source = _expression_c(event.condition, resolve, repeat_names)
        lines.extend(
            [
                f"static int kinedym_root_guard_{event_index}(double time,",
                "    const double *state, const KinedymNativeContext *context,",
                "    double *value) {",
                *environment_lines([event.condition]),
                f"    *value = {condition_source};",
                "    return isfinite(*value) ? 0 : -1;",
                "}",
                "",
                f"static int kinedym_root_reset_{event_index}(double time,",
                "    double *state, const KinedymNativeContext *context) {",
                *environment_lines([reset.value for reset in event.resets]),
            ]
        )
        for reset_index, reset in enumerate(event.resets):
            lines.extend(
                [
                    f"    double reset_value_{reset_index} = "
                    f"{_expression_c(reset.value, resolve, repeat_names)};",
                    f"    if (!isfinite(reset_value_{reset_index})) return -1;",
                ]
            )
        for reset_index, reset in enumerate(event.resets):
            target = state_index[reset.target]
            if reset.operation is EventOperation.ADD:
                expression = f"y_{target} + reset_value_{reset_index}"
            elif reset.operation is EventOperation.MULTIPLY:
                expression = f"y_{target} * reset_value_{reset_index}"
            else:
                expression = f"reset_value_{reset_index}"
            lines.extend(
                [
                    f"    state[{target}] = {expression};",
                    f"    if (!isfinite(state[{target}])) return -1;",
                ]
            )
        lines.extend(["    return 0;", "}", ""])

    lines.extend(
        [
            "static int kinedym_root_guard(double time, const double *state,",
            "    void *user_data, double *value) {",
            "    KinedymNativeContext *context =",
            "        (KinedymNativeContext *)user_data;",
            "    context->root_guard_evaluations += 1;",
            "    switch (context->root_active_index) {",
        ]
    )
    for event_index in range(len(model.root_events)):
        lines.append(
            f"    case {event_index}: return kinedym_root_guard_{event_index}("
            "time, state, context, value);"
        )
    lines.extend(
        [
            "    default: return -1;",
            "    }",
            "}",
            "",
            "static int kinedym_root_refinement_guard(double time,",
            "    const double *state, void *user_data, double *value) {",
            "    KinedymNativeContext *context =",
            "        (KinedymNativeContext *)user_data;",
            "    context->root_refinement_evaluations += 1;",
            "    return kinedym_root_guard(time, state, user_data, value);",
            "}",
            "",
            "static int kinedym_root_reset(int index, double time,",
            "    double *state, const KinedymNativeContext *context) {",
            "    switch (index) {",
        ]
    )
    for event_index in range(len(model.root_events)):
        lines.append(
            f"    case {event_index}: return kinedym_root_reset_{event_index}("
            "time, state, context);"
        )
    lines.extend(["    default: return -1;", "    }", "}", ""])
    directions = {"falling": -1, "rising": 1, "any": 0}
    lines.extend(
        [
            "static const int kinedym_root_directions[KINEDYM_NATIVE_ROOT_COUNT] =",
            "    {"
            + ", ".join(
                str(directions[event.direction.value]) for event in model.root_events
            )
            + "};",
            "static const int kinedym_root_terminals[KINEDYM_NATIVE_ROOT_COUNT] =",
            "    {"
            + ", ".join(str(int(event.terminal)) for event in model.root_events)
            + "};",
            "",
        ]
    )
    if sensitivity_ids:
        for event_index, event in enumerate(model.root_events):
            lines.extend(
                _native_root_jacobian_lines(
                    event,
                    event_index,
                    plan,
                    resolve,
                    repeat_names,
                    derived_by_name,
                    sensitivity_ids,
                )
            )
        lines.extend(
            [
                "static int kinedym_root_jacobians(int index, double time,",
                "    const double *state, const KinedymNativeContext *context,",
                "    double *guard_state, double *guard_parameter,",
                "    double *guard_time, double *reset_state,",
                "    double *reset_parameter, double *reset_time) {",
                "    switch (index) {",
            ]
        )
        for event_index in range(len(model.root_events)):
            lines.extend(
                [
                    f"    case {event_index}: return "
                    f"kinedym_root_jacobians_{event_index}(time, state,",
                    "        context, guard_state, guard_parameter, guard_time,",
                    "        reset_state, reset_parameter, reset_time);",
                ]
            )
        lines.extend(["    default: return -1;", "    }", "}", ""])
    return lines


def _native_dense_capture_lines() -> list[str]:
    """Retain the same Nordsieck polynomials used by liblsoda's intdy."""
    source = """
#define KINEDYM_DENSE_INVALID (-9)

struct KinedymDenseCapture {
    double *history;
    size_t used, capacity;
    size_t steps, max_steps, last_step;
    double last_start, end;
    int failure;
    double *requested_states;
    double before[KINEDYM_NATIVE_STATE_COUNT];
};

static double *kinedym_dense_append(KinedymDenseCapture *capture, size_t count) {
    const size_t limit = SIZE_MAX / sizeof(double);
    if (count > limit - capture->used) {
        capture->failure = -2;
        return NULL;
    }
    size_t needed = capture->used + count;
    if (needed > capture->capacity) {
        size_t capacity = capture->capacity < limit / 2
            ? 2 * capture->capacity : limit;
        if (capacity < needed) capacity = needed;
        double *expanded = realloc(capture->history, capacity * sizeof(double));
        if (expanded == NULL) {
            capture->failure = -2;
            return NULL;
        }
        capture->history = expanded;
        capture->capacity = capacity;
    }
    double *record = capture->history + capture->used;
    capture->used = needed;
    return record;
}

static int kinedym_dense_accept(const struct lsoda_context_t *solver, void *data) {
    KinedymDenseCapture *capture = data;
    const struct lsoda_common_t *step = solver->common;
    if (!isfinite(step->tn) || !isfinite(step->h) || step->h <= 0 ||
            step->nq < 1 || step->nq > 12)
        return capture->failure = KINEDYM_DENSE_INVALID;
    if (step->tn <= capture->end) {
        /* A step can round to the old time or the nominal hard stop. */
        double slop = 128.0 * DBL_EPSILON * (fabs(step->tn) + fabs(step->h));
        if (capture->end - step->tn > slop)
            return capture->failure = KINEDYM_DENSE_INVALID;
        return 0;
    }
    if (capture->steps == capture->max_steps)
        return capture->failure = KINEDYM_DENSE_STEP_LIMIT;
    size_t offset = capture->used;
    size_t width = KINEDYM_NATIVE_STATE_COUNT;
    double *record = kinedym_dense_append(capture, 4 + (step->nq + 1) * width);
    if (record == NULL) return capture->failure;
    /* Order, coverage endpoint, polynomial center, polynomial scale. */
    record[0] = step->nq;
    record[1] = record[2] = step->tn;
    record[3] = step->h;
    for (int degree = 0; degree <= step->nq; degree++)
        memcpy(record + 4 + degree * width, step->yh[degree + 1] + 1,
            width * sizeof(double));
    capture->last_step = offset;
    capture->last_start = capture->end;
    capture->end = step->tn;
    capture->steps++;
    return 0;
}

static int kinedym_dense_close_interval(KinedymNativeContext *context, double stop) {
    KinedymDenseCapture *capture = context->dense_capture;
    if (capture == NULL || stop == capture->end) return 0;
    if (capture->last_step == SIZE_MAX || stop < capture->last_start)
        return capture->failure = KINEDYM_DENSE_INVALID;
    double *record = capture->history + capture->last_step;
    /* Native hard stops can report tcrit a few ULPs after the internal tn. */
    double slop = 128.0 * DBL_EPSILON * (fabs(record[2]) + fabs(record[3]));
    if (stop - record[2] > slop)
        return capture->failure = KINEDYM_DENSE_INVALID;
    if (stop == capture->last_start) {
        capture->used = capture->last_step;
        capture->last_step = SIZE_MAX;
    } else {
        record[1] = stop;
    }
    capture->end = stop;
    return 0;
}

static void kinedym_dense_cover_final_sample(
        KinedymNativeContext *context, double stop) {
    KinedymDenseCapture *capture = context->dense_capture;
    double width = stop - capture->end;
    if (width <= 0.0) return;
    if (capture->steps == capture->max_steps) {
        capture->failure = KINEDYM_DENSE_STEP_LIMIT;
        return;
    }
    /* Match the sampled state over the final unresolvable restart interval. */
    size_t states = KINEDYM_NATIVE_STATE_COUNT;
    double *record = kinedym_dense_append(capture, 4 + 2 * states);
    if (record == NULL) return;
    record[0] = 1;
    record[1] = record[2] = stop;
    record[3] = width;
    memcpy(record + 4, context->state, states * sizeof(double));
    memset(record + 4 + states, 0, states * sizeof(double));
    capture->end = stop;
}

static void kinedym_dense_before_jump(KinedymNativeContext *context) {
    if (context->dense_capture != NULL)
        memcpy(context->dense_capture->before, context->state, sizeof(context->state));
}

static int kinedym_dense_after_jump(KinedymNativeContext *context, double time) {
    KinedymDenseCapture *capture = context->dense_capture;
    if (capture == NULL || memcmp(capture->before, context->state,
            sizeof(context->state)) == 0) return 0;
    size_t width = KINEDYM_NATIVE_STATE_COUNT;
    /* Negative order marks a reset, with time, pre-state and post-state. */
    double *record = kinedym_dense_append(capture, 2 + 2 * width);
    if (record == NULL) return capture->failure;
    record[0] = -1;
    record[1] = time;
    memcpy(record + 2, capture->before, sizeof(context->state));
    memcpy(record + 2 + width, context->state, sizeof(context->state));
    return 0;
}

static int kinedym_value_output(KinedymNativeContext *context, int index,
    double time, double *output) {
    KinedymDenseCapture *capture = context->dense_capture;
    if (capture != NULL)
        memcpy(capture->requested_states + (size_t)index * KINEDYM_NATIVE_STATE_COUNT,
            context->state, sizeof(context->state));
    return kinedym_output(time, context->state, &context->parameters, output);
}

int kinedym_context_solve(void *, const double *, int, double *, char *, int);

int kinedym_context_solve_dense(void *pointer, const double *times, int time_count,
    double *outputs, double *states, size_t max_steps, double *initial,
    double *interval, double **history, size_t *size, char *error, int error_length) {
    KinedymNativeContext *context = pointer;
    if (KINEDYM_NATIVE_SENSITIVITY_COUNT != 0 || context == NULL || times == NULL ||
            time_count <= 0 || outputs == NULL ||
            states == NULL || max_steps == 0 || initial == NULL || interval == NULL ||
            history == NULL || size == NULL || times[0] < context->current_time) {
        write_error(error, error_length,
            "invalid native dense solve arguments or times");
        return -1;
    }
    KinedymDenseCapture capture = {
        .max_steps = max_steps, .last_step = SIZE_MAX, .end = context->current_time,
        .requested_states = states,
    };
    memcpy(initial, context->state, sizeof(context->state));
    interval[0] = context->current_time;
    context->dense_capture = &capture;
    context->solver.step_observer = kinedym_dense_accept;
    context->solver.step_observer_data = &capture;
    int status = kinedym_context_solve(context, times, time_count, outputs,
        error, error_length);
    if (status >= 0) kinedym_dense_close_interval(context, context->current_time);
    if (status == 0 && capture.failure == 0)
        kinedym_dense_cover_final_sample(context, times[time_count - 1]);
    context->solver.step_observer = NULL;
    context->solver.step_observer_data = NULL;
    context->dense_capture = NULL;
    if (capture.failure != 0) {
        status = capture.failure;
        const char *message = status == KINEDYM_DENSE_STEP_LIMIT
            ? "dense capture step limit exceeded; no complete trajectory returned"
            : status == KINEDYM_DENSE_INVALID
            ? "native dense history is invalid or incomplete"
            : "could not allocate native dense history";
        write_error(error, error_length, message);
    }
    if (status < 0) {
        free(capture.history);
        return status;
    }
    interval[1] = capture.end;
    *history = capture.history;
    *size = capture.used;
    return status;
}

void kinedym_dense_history_free(double *history) {
    free(history);
}
"""
    return [
        f"#define KINEDYM_DENSE_STEP_LIMIT ({_NATIVE_DENSE_STEP_LIMIT})",
        *source.strip().splitlines(),
        "",
    ]


def _native_root_solve_lines() -> list[str]:
    """Locate the earliest crossing and apply ties in declaration order.

    A terminal root returns the valid output count plus one.
    """
    source = """
static int kinedym_root_crossed(int direction, double left, double right) {
    return (direction <= 0 && left > 0.0 && right <= 0.0)
        || (direction >= 0 && left < 0.0 && right >= 0.0);
}

static int kinedym_root_apply_schedule(KinedymNativeContext *context,
    char *error_buffer, int error_buffer_length) {
    while (context->event_cursor < context->event_count
        && context->event_times[context->event_cursor]
            <= context->current_time) {
        double event_time = context->event_times[context->event_cursor];
        kinedym_dense_before_jump(context);
        while (context->event_cursor < context->event_count
            && context->event_times[context->event_cursor] == event_time) {
            int target = context->event_state_indices[context->event_cursor];
            double value = context->event_values[context->event_cursor];
            unsigned char operation =
                context->event_operations[context->event_cursor];
            switch (operation) {
                case 0: context->state[target] += value; break;
                case 1: context->state[target] *= value; break;
                case 3: break;
                default: context->state[target] = value; break;
            }
            if (!isfinite(context->state[target])) {
                write_error(error_buffer, error_buffer_length,
                    "scheduled event produced a non-finite state");
                return -4;
            }
            context->event_cursor += 1;
        }
        int capture_status = kinedym_dense_after_jump(context, event_time);
        if (capture_status != 0) return capture_status;
        context->completed_steps += context->solver.common->nst;
        context->completed_jacobian_evaluations +=
            context->solver.common->nje;
        lsoda_reset(&context->solver);
        context->solver.state = 1;
        context->event_reinitializations += 1;
        for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
            double guard;
            context->root_active_index = index;
            if (kinedym_root_guard(event_time, context->state,
                    context, &guard) != 0) {
                write_error(error_buffer, error_buffer_length,
                    "root guard failed after scheduled event");
                return -4;
            }
            /* A scheduled jump across or onto zero is not a continuous root. */
            context->root_armed[index] = guard != 0.0;
        }
    }
    return 0;
}

int kinedym_context_solve(void *context_pointer, const double *times,
    int time_count, double *outputs, char *error_buffer,
    int error_buffer_length) {
    if (context_pointer == NULL || times == NULL || outputs == NULL
            || time_count <= 0) {
        write_error(error_buffer, error_buffer_length,
            "invalid root solve arguments");
        return -1;
    }
    KinedymNativeContext *context = (KinedymNativeContext *)context_pointer;
    if (!context->root_started) {
        context->root_started = 1;
        int initial_candidates[KINEDYM_NATIVE_ROOT_COUNT] = {0};
        double derivative[KINEDYM_NATIVE_STATE_COUNT];
        double probe[KINEDYM_NATIVE_STATE_COUNT];
        int have_derivative = 0;
        double probe_step = 0.0;
        for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
            double value;
            context->root_active_index = index;
            if (kinedym_root_guard(context->current_time, context->state,
                    context, &value) != 0) goto root_failure;
            context->root_armed[index] = value != 0.0;
            if (value != 0.0) continue;
            if (!have_derivative) {
                if (kinedym_rhs(context->current_time, context->state,
                        derivative, &context->parameters) != 0)
                    goto root_failure;
                double scale = 1.0;
                for (int state = 0; state < KINEDYM_NATIVE_STATE_COUNT;
                        state++)
                    if (fabs(derivative[state]) > scale)
                        scale = fabs(derivative[state]);
                probe_step = 1e-7 * (1.0 + fabs(context->current_time)) / scale;
                for (int state = 0; state < KINEDYM_NATIVE_STATE_COUNT;
                        state++)
                    probe[state] = context->state[state]
                        + probe_step * derivative[state];
                have_derivative = 1;
            }
            double probe_value;
            if (kinedym_root_guard(context->current_time + probe_step,
                    probe, context, &probe_value) != 0) goto root_failure;
            int direction = kinedym_root_directions[index];
            initial_candidates[index] = direction == 0
                || (direction < 0 && probe_value < 0.0)
                || (direction > 0 && probe_value > 0.0);
        }
        int initial_terminal = 0;
        int initial_count = 0;
        kinedym_dense_before_jump(context);
        for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
            if (!initial_candidates[index]) continue;
            if (context->root_occurrences >= KINEDYM_NATIVE_ROOT_LIMIT)
                goto root_failure;
            if (kinedym_root_reset(index, context->current_time,
                    context->state, context) != 0) goto root_failure;
            context->root_trace_times[context->root_occurrences] =
                context->current_time;
            context->root_trace_indices[context->root_occurrences] = index;
            context->root_occurrences += 1;
            initial_terminal |= kinedym_root_terminals[index];
            initial_count += 1;
        }
        if (initial_count) {
            int capture_status = kinedym_dense_after_jump(context,
                context->current_time);
            if (capture_status != 0) return capture_status;
            context->event_reinitializations += 1;
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                double value;
                context->root_active_index = index;
                if (kinedym_root_guard(context->current_time,
                        context->state, context, &value) != 0)
                    goto root_failure;
                context->root_armed[index] =
                    !initial_candidates[index] && value != 0.0;
            }
            if (initial_terminal) {
                if (times[0] == context->current_time) {
                    if (kinedym_value_output(context, 0, times[0], outputs) != 0)
                        goto root_failure;
                    return 2;
                }
                return 1;
            }
        }
    }
    int schedule_status = kinedym_root_apply_schedule(context,
        error_buffer, error_buffer_length);
    if (schedule_status != 0) return schedule_status;
    for (int time_index = 0; time_index < time_count; time_index++) {
        double target_time = times[time_index];
        while (context->current_time < target_time) {
            schedule_status = kinedym_root_apply_schedule(context,
                error_buffer, error_buffer_length);
            if (schedule_status != 0) return schedule_status;
            double step_target = target_time;
            if (context->event_cursor < context->event_count
                && context->event_times[context->event_cursor] <= target_time)
                step_target = context->event_times[context->event_cursor];
            else if (!kinedym_observation_requires_step(
                    &context->solver, context->current_time, target_time))
                break;
            double left_time = context->current_time;
            double left_values[KINEDYM_NATIVE_ROOT_COUNT];
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                context->root_active_index = index;
                if (kinedym_root_guard(left_time, context->state,
                        context, &left_values[index]) != 0)
                    goto root_failure;
            }
            context->opt.itask = 5;
            context->opt.tcrit = step_target;
            int status = lsoda(&context->solver, context->state,
                &context->current_time, step_target);
            if (status <= 0) return kinedym_lsoda_failure(
                &context->solver, status, error_buffer, error_buffer_length);
            if (context->current_time <= left_time) goto root_failure;

            int candidates[KINEDYM_NATIVE_ROOT_COUNT] = {0};
            int exact_endpoints[KINEDYM_NATIVE_ROOT_COUNT] = {0};
            double candidate_times[KINEDYM_NATIVE_ROOT_COUNT];
            double earliest_time = INFINITY;
            double earliest_state[KINEDYM_NATIVE_STATE_COUNT] = {0};
            double candidate_state[KINEDYM_NATIVE_STATE_COUNT];
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                double right_value;
                context->root_active_index = index;
                if (kinedym_root_guard(context->current_time, context->state,
                        context, &right_value) != 0) goto root_failure;
                if (!context->root_armed[index]) {
                    context->root_armed[index] = right_value != 0.0;
                    continue;
                }
                if (!kinedym_root_crossed(kinedym_root_directions[index],
                        left_values[index], right_value)) continue;
                double tolerance = 1e-12 *
                    (1.0 + fabs(context->current_time));
                context->root_refinements += 1;
                if (right_value == 0.0) {
                    exact_endpoints[index] = 1;
                    candidate_times[index] = context->current_time;
                    memcpy(candidate_state, context->state, sizeof(candidate_state));
                } else if (kinedym_refine_root_in_step(&context->solver,
                        left_time, context->current_time,
                        KINEDYM_NATIVE_STATE_COUNT,
                        kinedym_root_refinement_guard, context, tolerance,
                        &candidate_times[index], candidate_state) != 0)
                    goto root_failure;
                candidates[index] = 1;
                if (candidate_times[index] < earliest_time) {
                    earliest_time = candidate_times[index];
                    for (int state = 0; state < KINEDYM_NATIVE_STATE_COUNT;
                            state++)
                        earliest_state[state] = candidate_state[state];
                }
            }
            int capture_status = kinedym_dense_close_interval(context,
                isfinite(earliest_time) ? earliest_time : context->current_time);
            if (capture_status != 0) return capture_status;
            if (!isfinite(earliest_time)) continue;
            for (int state = 0; state < KINEDYM_NATIVE_STATE_COUNT; state++)
                context->state[state] = earliest_state[state];
            context->current_time = earliest_time;
            kinedym_dense_before_jump(context);
            int terminal = 0;
            int applied = 0;
            int applied_flags[KINEDYM_NATIVE_ROOT_COUNT] = {0};
            double tie_tolerance = fmax(1e-15,
                10.0 * context->rtol[0] * (1.0 + fabs(earliest_time)));
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                if (!candidates[index] ||
                        fabs(candidate_times[index] - earliest_time)
                            > tie_tolerance) continue;
                if (exact_endpoints[index] && candidate_times[index] != earliest_time) {
                    double value;
                    context->root_active_index = index;
                    if (kinedym_root_guard(earliest_time, earliest_state,
                            context, &value) != 0) goto root_failure;
                    if (value != 0.0) continue;
                }
                if (context->root_occurrences >= KINEDYM_NATIVE_ROOT_LIMIT)
                    goto root_failure;
                if (kinedym_root_reset(index, earliest_time,
                        context->state, context) != 0) goto root_failure;
                context->root_trace_times[context->root_occurrences] =
                    earliest_time;
                context->root_trace_indices[context->root_occurrences] = index;
                context->root_occurrences += 1;
                terminal |= kinedym_root_terminals[index];
                applied += 1;
                applied_flags[index] = 1;
            }
            if (!applied) goto root_failure;
            capture_status = kinedym_dense_after_jump(context, earliest_time);
            if (capture_status != 0) return capture_status;
            context->completed_steps += context->solver.common->nst;
            context->completed_jacobian_evaluations +=
                context->solver.common->nje;
            lsoda_reset(&context->solver);
            context->solver.state = 1;
            context->event_reinitializations += 1;
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                double value;
                context->root_active_index = index;
                if (kinedym_root_guard(earliest_time, context->state,
                        context, &value) != 0) goto root_failure;
                context->root_armed[index] =
                    !applied_flags[index] && value != 0.0;
            }
            if (terminal) {
                if (earliest_time == target_time) {
                    double *terminal_row = outputs + time_index *
                        KINEDYM_NATIVE_OUTPUT_COUNT;
                    if (kinedym_value_output(context, time_index,
                            target_time, terminal_row) != 0)
                        goto root_failure;
                    return time_index + 2;
                }
                return time_index + 1;
            }
        }
        schedule_status = kinedym_root_apply_schedule(context,
            error_buffer, error_buffer_length);
        if (schedule_status != 0) return schedule_status;
        double *output_row = outputs + time_index *
            KINEDYM_NATIVE_OUTPUT_COUNT;
        if (kinedym_value_output(context, time_index, target_time, output_row) != 0)
            goto root_failure;
    }
    return 0;
root_failure:
    write_error(error_buffer, error_buffer_length,
        "native root-event evaluation or integration failed");
    return -4;
}
"""
    return [*source.strip().splitlines(), ""]


def _forcing_window_helpers(*, pulse: bool, piecewise: bool) -> list[str]:
    lines = [
        "static inline int kinedym_window_time_eq(",
        "    double time, double boundary, double limit",
        ") {",
        "    double gap = fabs(time - boundary);",
        "    double scale = fmax(1.0, fmax(fabs(time), fabs(boundary)));",
        "    return isfinite(gap) && gap <= limit",
        f"        && gap <= {TIME_TOLERANCE!r} * scale;",
        "}",
        "",
    ]
    if pulse:
        lines.extend(
            [
                "static inline int kinedym_pulse_active(",
                "    double time, double start, double end, int exact_time",
                ") {",
                "    if (exact_time) return start <= time && time < end;",
                f"    double limit = (end - start) * {WINDOW_COINCIDENCE_FRACTION!r};",
                "    return (time >= start",
                "        || kinedym_window_time_eq(time, start, limit))",
                "        && time < end && !kinedym_window_time_eq(time, end, limit);",
                "}",
                "",
            ]
        )
    if piecewise:
        lines.extend(
            [
                "static inline int kinedym_piecewise_due(",
                "    double time, double start, double previous, int exact_time",
                ") {",
                "    double spacing = start - previous;",
                f"    double limit = spacing * {WINDOW_COINCIDENCE_FRACTION!r};",
                "    return time >= start || (!exact_time",
                "        && kinedym_window_time_eq(time, start, limit));",
                "}",
                "",
            ]
        )
    return lines


def _repeat_helper_lines(
    index: int | str,
    call: FunctionCallIR,
    parameter_index_by_name: Mapping[str, int],
    derived_expressions: Mapping[str, ExpressionIR],
) -> list[str]:
    """Evaluate each started occurrence at its absolute scheduled boundaries."""
    inner = call.arguments[0]
    if not (isinstance(inner, FunctionCallIR) and inner.name == "pulse"):
        raise NativeCodegenError(
            "repeat forcing is only lowered over a pulse inner expression"
        )

    def parameter_resolve(name: str) -> str:
        if name in parameter_index_by_name:
            return f"parameters->p_{parameter_index_by_name[name]}"
        if name in derived_expressions:
            return _expression_c(derived_expressions[name], parameter_resolve)
        raise NativeCodegenError(
            f"dosing schedule argument references {name!r}; "
            "schedules may reference native parameters only"
        )

    def time_resolve(name: str) -> str:
        if name in {"t", "time"}:
            return "time"
        return parameter_resolve(name)

    repetitions = call.named_arguments.get("count")
    begin_source = _expression_c(
        call.named_arguments.get("start", NumberIR(0.0)), parameter_resolve
    )
    every_source = _expression_c(call.named_arguments["every"], parameter_resolve)
    # Without `count` a repeat continues for every period up to the current
    # time, as in forcing.py; a declared count must still be finite.
    count_source = (
        "INFINITY"
        if repetitions is None
        else _expression_c(repetitions, parameter_resolve)
    )
    count_invalid = (
        "isnan(max_count)" if repetitions is None else "!isfinite(max_count)"
    )
    inner_start_source = _expression_c(
        inner.named_arguments.get("start", NumberIR(0.0)), time_resolve
    )
    duration_source = _expression_c(inner.named_arguments["duration"], time_resolve)
    magnitude_source = _expression_c(inner.arguments[0], time_resolve)
    return [
        f"static double kinedym_repeat_{index}(",
        "    double time,",
        "    const KinedymNativeParameters *parameters",
        ") {",
        "    (void)parameters;",
        "    double total = 0.0;",
        f"    double begin = {begin_source};",
        f"    double step_every = {every_source};",
        f"    double max_count = {count_source};",
        "    if (!isfinite(begin) || !isfinite(step_every)",
        f"        || !(step_every > 0.0) || {count_invalid}",
        "        || max_count < 0.0) {",
        "        return 0.0;",
        "    }",
        "    if (time < begin",
        "        && !kinedym_pulse_active(time, begin, begin + step_every,",
        "            parameters->exact_forcing_time)) {",
        "        return 0.0;",
        "    }",
        "    double available = fmax(0.0, floor((time - begin) / step_every) + 1.0);",
        "    double next_start = begin + available * step_every;",
        "    if (kinedym_pulse_active(time, next_start, next_start + step_every,",
        "            parameters->exact_forcing_time)) {",
        "        available += 1.0;",
        "    }",
        "    double repetitions = fmin(available, max_count);",
        "    for (double index = 0.0; index < repetitions; index += 1.0) {",
        "        double occurrence = begin + index * step_every;",
        f"        double start = occurrence + ({inner_start_source});",
        f"        double end = start + ({duration_source});",
        "        total += kinedym_pulse_active(",
        "            time, start, end, parameters->exact_forcing_time)",
        f"            ? ({magnitude_source}) : 0.0;",
        "    }",
        "    return total;",
        "}",
        "",
    ]


def _repeat_tangent_helper_lines(
    index: int,
    parameter_index: int,
    parameter_name: str,
    call: FunctionCallIR,
    parameter_index_by_name: Mapping[str, int],
    derived_expressions: Mapping[str, ExpressionIR],
) -> list[str]:
    from kinedym.backends.native_derivative_codegen import _differentiate_expression

    inner = call.arguments[0]
    if not isinstance(inner, FunctionCallIR) or inner.name != "pulse":
        raise NativeCodegenError("repeat forcing requires a pulse inner expression")
    derivative = _differentiate_expression(
        inner.arguments[0], parameter_name, dict(derived_expressions)
    )
    differentiated_inner = replace(inner, arguments=(derivative,))
    differentiated_call = replace(call, arguments=(differentiated_inner,))
    return _repeat_helper_lines(
        f"tangent_{index}_{parameter_index}",
        differentiated_call,
        parameter_index_by_name,
        derived_expressions,
    )


def _assert_sensitivity_forcing_supported(
    model: ModelIR, sensitivity_ids: tuple[str, ...]
) -> None:
    """Allow differentiable forcing times but reject dynamic or discrete schedules."""
    from kinedym.backends.native_derivative_codegen import (
        NativeDerivativeCodegenError,
        _differentiate_expression,
    )
    from kinedym.checker.dependencies import expression_dependencies

    definitions = {
        parameter.name: parameter.expression for parameter in model.parameters
    }
    definitions.update(
        {derived.name: derived.expression for derived in model.derived_values}
    )
    derived_expressions = {
        derived.name: derived.expression for derived in model.derived_values
    }
    parameter_expressions = {
        parameter.name: parameter.expression for parameter in model.parameters
    }
    selected = set(sensitivity_ids)
    state_names = {state.name for state in model.states}

    def dependencies(expression: ExpressionIR) -> set[str]:
        pending = list(expression_dependencies(expression))
        visited: set[str] = set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            if name in definitions:
                pending.extend(expression_dependencies(definitions[name]))
        return visited

    def referenced_parameters(expression: ExpressionIR) -> set[str]:
        pending = list(expression_dependencies(expression))
        visited: set[str] = set()
        parameters: set[str] = set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            if name in derived_expressions:
                pending.extend(expression_dependencies(derived_expressions[name]))
            elif name in parameter_expressions:
                parameters.add(name)
        return parameters

    for call in forcing_calls(model):
        if call.name not in _FORCING_FUNCTIONS:
            raise NativeCodegenError(
                f"forward sensitivities do not support forcing {call.name!r}"
            )
        for field, expression in call.named_arguments.items():
            for parameter_name in referenced_parameters(expression) - selected:
                if dependencies(parameter_expressions[parameter_name]) & selected:
                    raise NativeCodegenError(
                        f"forcing {call.name!r} {field} uses parameter "
                        f"{parameter_name!r} whose default depends on a selected "
                        "parameter; native sensitivity inputs are independent"
                    )
            dependent = dependencies(expression) & (selected | state_names)
            if dependent & state_names or (field == "count" and dependent):
                raise NativeCodegenError(
                    f"forcing {call.name!r} {field} depends on sensitivity "
                    f"parameters or states {sorted(dependent)}; event-time "
                    "derivatives require continuous parameter-only boundaries"
                )
            if dependent & selected:
                for parameter_name in dependent & selected:
                    try:
                        _differentiate_expression(
                            expression, parameter_name, derived_expressions
                        )
                    except NativeDerivativeCodegenError as error:
                        raise NativeCodegenError(
                            f"forcing {call.name!r} {field} has no supported "
                            "event-time derivative"
                        ) from error


def _assert_events_supported(model: ModelIR) -> None:
    """Validate the event inputs consumed by generated native code."""
    if len(model.root_events) > 1000:
        raise NativeCodegenError("native root event count exceeds 1000")
    try:
        validate_scheduled_actions(model)
    except NumericPlanError as error:
        raise NativeCodegenError(str(error)) from error


def _assert_sensitivity_events_supported(
    model: ModelIR, sensitivity_ids: tuple[str, ...]
) -> None:
    """Accept differentiable jump values and locally smooth jump times."""
    from kinedym.backends.native_derivative_codegen import (
        NativeDerivativeCodegenError,
        _differentiate_expression,
    )
    from kinedym.checker.dependencies import expression_dependencies

    parameter_expressions = {
        parameter.name: parameter.expression for parameter in model.parameters
    }
    derived_expressions = {
        derived.name: derived.expression for derived in model.derived_values
    }
    definitions = {**parameter_expressions, **derived_expressions}
    selected = set(sensitivity_ids)
    state_names = {state.name for state in model.states}

    def selected_dependencies(expression: ExpressionIR) -> set[str]:
        pending = list(expression_dependencies(expression))
        visited: set[str] = set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            if name in definitions:
                pending.extend(expression_dependencies(definitions[name]))
        return visited & (selected | state_names)

    def referenced_parameters(expression: ExpressionIR) -> set[str]:
        pending = list(expression_dependencies(expression))
        visited: set[str] = set()
        parameters: set[str] = set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            if name in derived_expressions:
                pending.extend(expression_dependencies(derived_expressions[name]))
            elif name in parameter_expressions:
                parameters.add(name)
        return parameters

    for event in model.events:
        if event.dose_import is not None:
            continue
        expressions = (
            ("value", event.value),
            ("time", event.time),
            ("start", event.start),
            ("interval", event.interval),
            ("until", event.until),
        )
        for field, expression in expressions:
            if expression is None:
                continue
            dependent = selected_dependencies(expression)
            if dependent:
                if (
                    field in {"value", "time", "start", "interval"}
                    and not dependent & state_names
                ):
                    aliases = referenced_parameters(expression) - selected
                    if any(
                        selected_dependencies(parameter_expressions[name]) & selected
                        for name in aliases
                    ):
                        raise NativeCodegenError(
                            f"event {event.name!r} {field} depends on sensitivity "
                            "through another parameter default; native inputs "
                            "are independent"
                        )
                    for parameter_name in dependent & selected:
                        try:
                            _differentiate_expression(
                                expression, parameter_name, derived_expressions
                            )
                        except NativeDerivativeCodegenError as error:
                            raise NativeCodegenError(
                                f"event {event.name!r} {field} has no "
                                "supported event derivative"
                            ) from error
                    continue
                raise NativeCodegenError(
                    f"event {event.name!r} {field} depends on sensitivity "
                    f"parameters {sorted(dependent)}; fitted-dependent jumps "
                    "and times require event derivatives"
                )
        if event.input_schedule is not None:
            for time, value in event.input_schedule.rows:
                for field, expression in (("time", time), ("value", value)):
                    dependent = selected_dependencies(expression)
                    if dependent:
                        if dependent & state_names:
                            raise NativeCodegenError(
                                f"event {event.name!r} spike {field} depends on a state"
                            )
                        aliases = referenced_parameters(expression) - selected
                        if any(
                            selected_dependencies(parameter_expressions[name])
                            & selected
                            for name in aliases
                        ):
                            raise NativeCodegenError(
                                f"event {event.name!r} spike {field} depends "
                                "on sensitivity through another parameter default"
                            )
                        for parameter_name in dependent & selected:
                            try:
                                _differentiate_expression(
                                    expression, parameter_name, derived_expressions
                                )
                            except NativeDerivativeCodegenError as error:
                                raise NativeCodegenError(
                                    f"event {event.name!r} spike {field} has "
                                    "no supported event derivative"
                                ) from error


_SHARED_CONTEXT_EVENT_LINES: list[str] = [
    "int kinedym_context_set_events(",
    "    void *context_pointer,",
    "    const double *times,",
    "    const int *state_indices,",
    "    const unsigned char *operations,",
    "    const double *values,",
    "    int event_count,",
    "    char *error_buffer,",
    "    int error_buffer_length",
    ") {",
    "    if (context_pointer == NULL || event_count < 0) {",
    "        write_error(error_buffer, error_buffer_length,",
    '            "invalid set-events arguments");',
    "        return -1;",
    "    }",
    "    if (event_count > 0 && (times == NULL || state_indices == NULL",
    "        || operations == NULL || values == NULL)) {",
    "        write_error(error_buffer, error_buffer_length,",
    '            "event arrays must not be NULL when event_count > 0");',
    "        return -1;",
    "    }",
    "    KinedymNativeContext *context =",
    "        (KinedymNativeContext *)context_pointer;",
    "    context->event_installations += 1;",
    "    if (event_count > context->event_capacity) {",
    "        double *grown_times = (double *)malloc(",
    "            (size_t)event_count * sizeof(double));",
    "        int *grown_state_indices = (int *)malloc(",
    "            (size_t)event_count * sizeof(int));",
    "        unsigned char *grown_operations = (unsigned char *)malloc(",
    "            (size_t)event_count * sizeof(unsigned char));",
    "        double *grown_values = (double *)malloc(",
    "            (size_t)event_count * sizeof(double));",
    "        if (grown_times == NULL || grown_state_indices == NULL",
    "            || grown_operations == NULL || grown_values == NULL) {",
    "            free(grown_times);",
    "            free(grown_state_indices);",
    "            free(grown_operations);",
    "            free(grown_values);",
    "            write_error(error_buffer, error_buffer_length,",
    '                "event schedule allocation failed");',
    "            return -2;",
    "        }",
    "        free(context->event_times);",
    "        free(context->event_state_indices);",
    "        free(context->event_operations);",
    "        free(context->event_values);",
    "        context->event_times = grown_times;",
    "        context->event_state_indices = grown_state_indices;",
    "        context->event_operations = grown_operations;",
    "        context->event_values = grown_values;",
    "        context->event_capacity = event_count;",
    "        context->event_allocations += 1;",
    "        context->event_allocated_bytes += (long)(",
    "            (size_t)event_count * (sizeof(double) + sizeof(int)",
    "                + sizeof(unsigned char) + sizeof(double)));",
    "    }",
    "    context->event_count = 0;",
    "    context->event_cursor = 0;",
    "    context->event_time_sensitivity_active = 0;",
    "    context->event_value_sensitivity_active = 0;",
    "    for (int index = 0; index < event_count; index++) {",
    "        if (!isfinite(times[index]) || times[index] < 0.0) {",
    "            write_error(error_buffer, error_buffer_length,",
    '                "event times must be finite and nonnegative");',
    "            return -1;",
    "        }",
    "        if (state_indices[index] < 0",
    "            || state_indices[index] >= KINEDYM_NATIVE_STATE_COUNT) {",
    "            write_error(error_buffer, error_buffer_length,",
    '                "event state index out of range");',
    "            return -1;",
    "        }",
    "        context->event_times[index] = times[index];",
    "        context->event_state_indices[index] = state_indices[index];",
    "        context->event_operations[index] = operations[index];",
    "        context->event_values[index] = values[index];",
    "    }",
    "    context->event_count = event_count;",
    "    context->event_cursor = 0;",
    "    return 0;",
    "}",
    "",
    "int kinedym_context_set_event_time_sensitivities(",
    "    void *context_pointer, const double *derivatives, int event_count,",
    "    char *error_buffer, int error_buffer_length",
    ") {",
    "    if (context_pointer == NULL || event_count < 0) return -1;",
    "    KinedymNativeContext *context = (KinedymNativeContext *)context_pointer;",
    "    if (event_count != context->event_count",
    "        || (event_count > 0 && derivatives == NULL)) {",
    "        write_error(error_buffer, error_buffer_length,",
    '            "event-time derivative count does not match schedule");',
    "        return -1;",
    "    }",
    "    size_t count = (size_t)event_count * KINEDYM_NATIVE_SENSITIVITY_COUNT;",
    "    if (count > context->event_time_sensitivity_capacity) {",
    "        double *grown = (double *)malloc(count * sizeof(double));",
    "        if (grown == NULL) return -2;",
    "        free(context->event_time_sensitivities);",
    "        context->event_time_sensitivities = grown;",
    "        context->event_time_sensitivity_capacity = count;",
    "    }",
    "    int moving = 0;",
    "    for (size_t index = 0; index < count; index++) {",
    "        if (!isfinite(derivatives[index])) {",
    "            write_error(error_buffer, error_buffer_length,",
    '                "event-time derivatives must be finite");',
    "            return -1;",
    "        }",
    "        context->event_time_sensitivities[index] = derivatives[index];",
    "        moving |= derivatives[index] != 0.0;",
    "    }",
    "    context->event_time_sensitivity_active = moving;",
    "    return 0;",
    "}",
    "",
    "int kinedym_context_set_event_value_sensitivities(",
    "    void *context_pointer, const double *derivatives, int event_count,",
    "    char *error_buffer, int error_buffer_length",
    ") {",
    "    if (context_pointer == NULL || event_count < 0) return -1;",
    "    KinedymNativeContext *context = (KinedymNativeContext *)context_pointer;",
    "    if (event_count != context->event_count",
    "        || (event_count > 0 && derivatives == NULL)) {",
    "        write_error(error_buffer, error_buffer_length,",
    '            "event-value derivative count does not match schedule");',
    "        return -1;",
    "    }",
    "    size_t count = (size_t)event_count * KINEDYM_NATIVE_SENSITIVITY_COUNT;",
    "    if (count > context->event_value_sensitivity_capacity) {",
    "        double *grown = (double *)malloc(count * sizeof(double));",
    "        if (grown == NULL) return -2;",
    "        free(context->event_value_sensitivities);",
    "        context->event_value_sensitivities = grown;",
    "        context->event_value_sensitivity_capacity = count;",
    "    }",
    "    for (size_t index = 0; index < count; index++) {",
    "        if (!isfinite(derivatives[index])) {",
    "            write_error(error_buffer, error_buffer_length,",
    '                "event-value derivatives must be finite");',
    "            return -1;",
    "        }",
    "        context->event_value_sensitivities[index] = derivatives[index];",
    "    }",
    "    context->event_value_sensitivity_active = count > 0;",
    "    return 0;",
    "}",
    "",
    "int kinedym_context_event_allocation_counters(",
    "    void *context_pointer,",
    "    long *installations,",
    "    long *allocations,",
    "    long *allocated_bytes",
    ") {",
    "    if (context_pointer == NULL || installations == NULL",
    "        || allocations == NULL || allocated_bytes == NULL) {",
    "        return -1;",
    "    }",
    "    KinedymNativeContext *context =",
    "        (KinedymNativeContext *)context_pointer;",
    "    *installations = context->event_installations;",
    "    *allocations = context->event_allocations;",
    "    *allocated_bytes = context->event_allocated_bytes;",
    "    return 0;",
    "}",
    "",
]
"""Shared event installation and allocation-counter C source lines."""


def build_native_ode_source(
    model: ModelIR,
    plan: NumericPlan,
    *,
    forward_sensitivities: bool = False,
    analytic_jacobian: bool = False,
    interpolate_outputs: bool = False,
    sensitivity_parameter_ids: Sequence[str] | None = None,
    sensitivity_linear_solver: str = "dense_augmented",
) -> str:
    """Emit a native LSODA library for values and optional forward sensitivities."""
    if sensitivity_linear_solver not in {"dense_augmented", "shared_state"}:
        raise NativeCodegenError("unknown sensitivity linear solver")
    if sensitivity_linear_solver == "shared_state" and not forward_sensitivities:
        raise NativeCodegenError(
            "shared-state solver requires LSODA forward sensitivities"
        )
    if interpolate_outputs and forward_sensitivities:
        raise NativeCodegenError("output interpolation supports value-only solves")
    if model.root_events and interpolate_outputs:
        raise NativeCodegenError("root-event output interpolation is not supported yet")
    sensitivity_ids = (
        _selected_sensitivity_ids(plan, sensitivity_parameter_ids)
        if forward_sensitivities
        else ()
    )
    if not plan.state_names:
        if model.events or model.root_events:
            raise NativeCodegenError("a model without ODE states cannot declare events")
        return _build_native_ode_source_stateless(
            model, plan, sensitivity_ids, interpolate_outputs
        )
    if sensitivity_ids:
        _assert_sensitivity_forcing_supported(model, sensitivity_ids)
        _assert_sensitivity_events_supported(model, sensitivity_ids)
    return _build_native_ode_source_lsoda(
        model,
        plan,
        sensitivity_ids,
        sensitivity_linear_solver,
        interpolate_outputs,
        analytic_jacobian,
    )


def _may_grind_at_state_kink(model: ModelIR, plan: NumericPlan) -> bool:
    """Whether the model can grind LSODA at a state-dependent kink.

    A continuation row-stop can leave the Adams Lipschitz estimate polluted
    near a moving nonsmooth surface; only models whose right-hand side has
    such a surface need the MXSTEP retry. Detected here as any switching
    construct (comparison, logical operator, switching builtin, or `select`
    condition or value branch) reachable from an equation term or a derived
    value that depends on a state or time. Models without one generate code
    identical to the pre-retry emitter, keeping their compiled numerical
    behavior unchanged.
    """
    from kinedym.backends.native_derivative_codegen import (
        _SWITCHING_BINARY_OPERATORS,
        _SWITCHING_FUNCTIONS,
    )
    from kinedym.ir import (
        BinaryOpIR,
        FunctionCallIR,
        NameIR,
        UnaryOpIR,
        UnitAnnotatedIR,
    )

    state_names = set(plan.state_names)
    derived_by_name = {derived.name: derived for derived in model.derived_values}

    def depends_on_state(expression: ExpressionIR, seen: frozenset[str]) -> bool:
        if isinstance(expression, NameIR):
            name = ".".join(expression.parts)
            if name in state_names or name == "t":
                return True
            if name in derived_by_name and name not in seen:
                return depends_on_state(derived_by_name[name].expression, seen | {name})
            return False
        if isinstance(expression, UnitAnnotatedIR):
            return depends_on_state(expression.expression, seen)
        if isinstance(expression, UnaryOpIR):
            return depends_on_state(expression.operand, seen)
        if isinstance(expression, BinaryOpIR):
            return depends_on_state(expression.left, seen) or depends_on_state(
                expression.right, seen
            )
        if isinstance(expression, FunctionCallIR):
            arguments: tuple[ExpressionIR, ...] = (
                *expression.arguments,
                *expression.named_arguments.values(),
            )
            return any(depends_on_state(argument, seen) for argument in arguments)
        return False

    def visit(expression: ExpressionIR) -> bool:
        if isinstance(expression, BinaryOpIR):
            if expression.operator in _SWITCHING_BINARY_OPERATORS and depends_on_state(
                expression, frozenset()
            ):
                return True
            return visit(expression.left) or visit(expression.right)
        if isinstance(expression, UnaryOpIR):
            if expression.operator is UnaryOperator.NOT and depends_on_state(
                expression.operand, frozenset()
            ):
                return True
            return visit(expression.operand)
        if isinstance(expression, FunctionCallIR):
            if expression.name in _SWITCHING_FUNCTIONS and depends_on_state(
                expression, frozenset()
            ):
                return True
            if expression.name == "select":
                for condition, value in select_branches(expression):
                    # A state-dependent branch value or condition (the
                    # latter only selects among fixed rows, but the
                    # selected values may be state expressions).
                    if depends_on_state(value, frozenset()) or depends_on_state(
                        condition, frozenset()
                    ):
                        return True
            arguments = (
                *expression.arguments,
                *expression.named_arguments.values(),
            )
            return any(visit(argument) for argument in arguments)
        if isinstance(expression, UnitAnnotatedIR):
            return visit(expression.expression)
        return False

    for derived in model.derived_values:
        if visit(derived.expression):
            return True
    for equation in model.equations:
        for term in equation.terms:
            if visit(term):
                return True
    return False


def _build_native_ode_source_stateless(
    model: ModelIR,
    plan: NumericPlan,
    sensitivity_ids: tuple[str, ...],
    interpolate_outputs: bool,
) -> str:
    """Build the no-LSODA library for models without ODE states.

    A stateless model's outputs are algebraic expressions of time and
    parameters, so a "solve" evaluates `kinedym_output` at each requested
    time and a sensitivity solve composes
    `kinedym_output_parameter_jacobian` rows. The ABI surface matches the
    LSODA library's: the event functions exist as guarded no-ops (a
    stateless model cannot declare events), and the work counters report
    output evaluations. Output interpolation is a no-op distinction here --
    every time row is evaluated directly.
    """
    del interpolate_outputs
    parameter_count = len(plan.parameter_names)
    output_count = len(_native_outputs(model))
    stateless_capabilities = (
        KINEDYM_NATIVE_CAPABILITIES | KINEDYM_CAPABILITY_VECTOR_ATOL
    )
    if sensitivity_ids:
        stateless_capabilities |= (
            KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES
            | KINEDYM_CAPABILITY_SENSITIVITY_ATOL
        )
    lines: list[str] = [
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "",
        "#define KINEDYM_NATIVE_STATE_COUNT 0",
        f"#define KINEDYM_NATIVE_PARAMETER_COUNT {parameter_count}",
        f"#define KINEDYM_NATIVE_OUTPUT_COUNT {output_count}",
        f"#define KINEDYM_NATIVE_SENSITIVITY_COUNT {len(sensitivity_ids)}",
        "",
        "typedef struct {",
    ]
    lines.extend(f"    double p_{index};" for index in range(parameter_count))
    lines.extend(
        [
            "} KinedymNativeParameters;",
            "",
            "typedef struct {",
            "    KinedymNativeParameters parameters;",
            "    long callback_count;",
            "} KinedymNativeContext;",
            "",
        ]
    )
    from kinedym.backends.native_derivative_codegen import (
        _output_lines,
        _output_parameter_jacobian_lines,
    )

    lines.extend(
        _output_parameter_jacobian_lines(
            model,
            plan,
            plan.state_names,
            plan.parameter_names,
            selected_parameter_names=frozenset(sensitivity_ids) or None,
        )
    )
    parameter_copy = [
        f"    context->parameters.p_{index} = parameters[{index}];"
        for index in range(parameter_count)
    ]
    lines.extend(_output_lines(model, plan, plan.state_names, plan.parameter_names))
    lines.extend(
        [
            "int kinedym_native_abi_version(void) {",
            f"    return {KINEDYM_NATIVE_ABI_VERSION};",
            "}",
            "",
            "unsigned long kinedym_native_capabilities(void) {",
            f"    return {stateless_capabilities}UL;",
            "}",
            "",
            "static void write_error(char *buffer, int length,",
            "    const char *message) {",
            "    if (buffer == NULL || length <= 0) return;",
            "    strncpy(buffer, message, (size_t)(length - 1));",
            "    buffer[length - 1] = '\\0';",
            "}",
            "",
        ]
    )
    if sensitivity_ids:
        lines.extend(_sens_index_array_lines(sensitivity_ids, plan))
    lines.extend(
        [
            "int kinedym_context_create(const double *initial_state,",
            "    const double *parameters, double rtol, double atol,",
            "    long max_num_steps, double max_step, void **context_out,",
            "    char *error_buffer, int error_buffer_length) {",
            "    (void)rtol; (void)atol; (void)max_num_steps; (void)max_step;",
            "    (void)initial_state;",
            "    if (context_out == NULL) {",
            "        write_error(error_buffer, error_buffer_length,",
            '            "context_out must not be NULL");',
            "        return -1;",
            "    }",
            "    if (parameters == NULL && KINEDYM_NATIVE_PARAMETER_COUNT > 0) {",
            "        write_error(error_buffer, error_buffer_length,",
            '            "parameters must not be NULL");',
            "        return -1;",
            "    }",
            "    KinedymNativeContext *context = (KinedymNativeContext *)calloc(1,",
            "        sizeof(KinedymNativeContext));",
            "    if (context == NULL) {",
            "        write_error(error_buffer, error_buffer_length,",
            '            "allocation failed");',
            "        return -2;",
            "    }",
            *parameter_copy,
            "    *context_out = context;",
            "    return 0;",
            "}",
            "",
            *_vector_atol_create_lines(0),
            *(
                _component_atol_create_lines(0, len(sensitivity_ids))
                if sensitivity_ids
                else []
            ),
            "int kinedym_context_reinit(void *context_pointer,",
            "    const double *initial_state, const double *parameters,",
            "    char *error_buffer, int error_buffer_length) {",
            "    (void)initial_state; (void)error_buffer; (void)error_buffer_length;",
            "    if (context_pointer == NULL",
            "        || (parameters == NULL && KINEDYM_NATIVE_PARAMETER_COUNT > 0))",
            "        return -1;",
            "    KinedymNativeContext *context =",
            "        (KinedymNativeContext *)context_pointer;",
            *parameter_copy,
            "    context->callback_count = 0;",
            "    return 0;",
            "}",
            "",
            "int kinedym_context_solve(void *context_pointer,",
            "    const double *times, int time_count, double *outputs,",
            "    char *error_buffer, int error_buffer_length) {",
            "    if (context_pointer == NULL || times == NULL || outputs == NULL",
            "        || time_count <= 0) {",
            "        write_error(error_buffer, error_buffer_length,",
            '            "invalid stateless solve arguments");',
            "        return -1;",
            "    }",
            "    for (int index = 0; index < time_count; index++) {",
            "        if (!isfinite(times[index])",
            "            || (index > 0 && times[index] < times[index - 1])) {",
            "            write_error(error_buffer, error_buffer_length,",
            '                "times must be finite and monotone non-decreasing");',
            "            return -1;",
            "        }",
            "    }",
            "    KinedymNativeContext *context =",
            "        (KinedymNativeContext *)context_pointer;",
            "    for (int time_index = 0; time_index < time_count;",
            "        time_index++) {",
            "        if (kinedym_output(times[time_index], NULL,",
            "                &context->parameters,",
            "                outputs + (size_t)time_index",
            "                    * KINEDYM_NATIVE_OUTPUT_COUNT) != 0) {",
            "            write_error(error_buffer, error_buffer_length,",
            '                "native output evaluation failed");',
            "            return -4;",
            "        }",
            "        context->callback_count += 1;",
            "    }",
            "    return 0;",
            "}",
        ]
    )
    if sensitivity_ids:
        lines.extend(
            [
                "",
                "int kinedym_context_solve_with_sensitivities(",
                "    void *context_pointer, const double *times, int time_count,",
                "    double *outputs, double *state_sensitivities,",
                "    double *output_sensitivities, char *error_buffer,",
                "    int error_buffer_length) {",
                "    if (context_pointer == NULL || times == NULL || outputs == NULL",
                "        || state_sensitivities == NULL",
                "        || output_sensitivities == NULL || time_count <= 0) {",
                "        write_error(error_buffer, error_buffer_length,",
                '            "invalid stateless sensitivity arguments");',
                "        return -1;",
                "    }",
                "    KinedymNativeContext *context =",
                "        (KinedymNativeContext *)context_pointer;",
                "    double parameter_jacobian[KINEDYM_NATIVE_OUTPUT_COUNT",
                "        * KINEDYM_NATIVE_PARAMETER_COUNT + 1];",
                "    for (int time_index = 0; time_index < time_count;",
                "        time_index++) {",
                "        double target_time = times[time_index];",
                "        double *output_row = outputs + (size_t)time_index",
                "            * KINEDYM_NATIVE_OUTPUT_COUNT;",
                "        if (kinedym_output(target_time, NULL,",
                "                &context->parameters, output_row) != 0) {",
                "            write_error(error_buffer, error_buffer_length,",
                '                "native output evaluation failed");',
                "            return -4;",
                "        }",
                "        double *sensitivity_row = output_sensitivities",
                "            + (size_t)time_index * KINEDYM_NATIVE_OUTPUT_COUNT",
                "                * KINEDYM_NATIVE_SENSITIVITY_COUNT;",
                "        if (kinedym_output_parameter_jacobian(target_time, NULL,",
                "                &context->parameters, parameter_jacobian) != 0) {",
                "            write_error(error_buffer, error_buffer_length,",
                '                "native output sensitivity failed");',
                "            return -4;",
                "        }",
                "        for (int output = 0; output < KINEDYM_NATIVE_OUTPUT_COUNT;",
                "            output++)",
                "            for (int index = 0;",
                "                index < KINEDYM_NATIVE_SENSITIVITY_COUNT; index++)",
                "                sensitivity_row[output",
                "                    * KINEDYM_NATIVE_SENSITIVITY_COUNT + index] =",
                "                    parameter_jacobian[",
                "                        output * KINEDYM_NATIVE_PARAMETER_COUNT",
                "                        + KINEDYM_SENSITIVITY_PARAMETER_INDEX[",
                "                            index]];",
                "        context->callback_count += 2;",
                "    }",
                "    return 0;",
                "}",
                "",
                "int kinedym_context_sensitivity_counters(",
                "    void *context_pointer, long *count) {",
                "    if (context_pointer == NULL || count == NULL) return -1;",
                "    const KinedymNativeContext *context =",
                "        (const KinedymNativeContext *)context_pointer;",
                "    *count = context->callback_count;",
                "    return 0;",
                "}",
                "",
                "int kinedym_context_set_sensitivity_tolerances(",
                "    void *context_pointer, double rtol, double atol) {",
                "    if (context_pointer == NULL || !isfinite(rtol)",
                "        || !isfinite(atol) || rtol <= 0.0 || atol <= 0.0) return -1;",
                "    return 0;",
                "}",
            ]
        )
    lines.extend(
        [
            "",
            "int kinedym_context_counters(void *context_pointer,",
            "    long *steps, long *rhs_evaluations,",
            "    long *jacobian_evaluations, long *linear_solver_setups,",
            "    long *callback_count, long *event_reinitializations) {",
            "    if (context_pointer == NULL) return -1;",
            "    const KinedymNativeContext *context =",
            "        (const KinedymNativeContext *)context_pointer;",
            "    *steps = 0;",
            "    *rhs_evaluations = 0;",
            "    *jacobian_evaluations = 0;",
            "    *linear_solver_setups = 0;",
            "    *callback_count = context->callback_count;",
            "    *event_reinitializations = 0;",
            "    return 0;",
            "}",
            "",
            "void kinedym_context_destroy(void *context_pointer) {",
            "    free(context_pointer);",
            "}",
            "",
            "int kinedym_context_set_events(void *context_pointer,",
            "    const double *times, const int *state_indices,",
            "    const unsigned char *operations, const double *values,",
            "    int event_count, char *error_buffer, int error_buffer_length) {",
            "    (void)times; (void)state_indices; (void)operations; (void)values;",
            "    if (context_pointer == NULL || event_count != 0) {",
            "        write_error(error_buffer, error_buffer_length,",
            '            "a stateless model has no event schedule");',
            "        return -1;",
            "    }",
            "    return 0;",
            "}",
            "",
            "int kinedym_context_set_event_time_sensitivities(",
            "    void *context_pointer, const double *derivatives,",
            "    int event_count, char *error_buffer, int error_buffer_length) {",
            "    (void)derivatives; (void)error_buffer; (void)error_buffer_length;",
            "    if (context_pointer == NULL || event_count != 0) return -1;",
            "    return 0;",
            "}",
            "",
            "int kinedym_context_set_event_value_sensitivities(",
            "    void *context_pointer, const double *derivatives,",
            "    int event_count, char *error_buffer, int error_buffer_length) {",
            "    (void)derivatives; (void)error_buffer; (void)error_buffer_length;",
            "    if (context_pointer == NULL || event_count != 0) return -1;",
            "    return 0;",
            "}",
            "",
            "int kinedym_context_event_allocation_counters(",
            "    void *context_pointer, long *installations,",
            "    long *allocations, long *allocated_bytes) {",
            "    if (context_pointer == NULL || installations == NULL",
            "        || allocations == NULL || allocated_bytes == NULL) return -1;",
            "    *installations = 0;",
            "    *allocations = 0;",
            "    *allocated_bytes = 0;",
            "    return 0;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


_LIBLSODA_SRC_DIR = Path(__file__).resolve().parents[1] / "_vendor" / "liblsoda" / "src"
_LIBLSODA_SOURCE_NAMES = (
    # Matches src/kinedym/_vendor/liblsoda/src/Makefile's SRCS exactly, minus
    # cfode_static.c: that file's only function is a no-op unless CFODE_STATIC
    # is defined (it never is here, and stoda.c's cfode(...) calls resolve to
    # cfode.c's real implementation in that case) -- compiling it just to
    # discard two always-unused parameters isn't worth the -Wunused-parameter
    # noise, so it is excluded from the build rather than patched.
    "cfode.c",
    "common.c",
    "corfailure.c",
    "correction.c",
    "daxpy.c",
    "ddot.c",
    "dgefa.c",
    "dgesl.c",
    "dscal.c",
    "fnorm.c",
    "idamax.c",
    "intdy.c",
    "lsoda.c",
    "methodswitch.c",
    "orderswitch.c",
    "prja.c",
    "scaleh.c",
    "solsy.c",
    "stoda.c",
    "vmnorm.c",
    "strdup_printf.c",
)
LIBLSODA_SOURCE_PATHS = tuple(
    _LIBLSODA_SRC_DIR / name for name in _LIBLSODA_SOURCE_NAMES
)
"""Vendored C translation units compiled alongside the generated LSODA model."""

LIBLSODA_BUILD_PATHS = (
    *LIBLSODA_SOURCE_PATHS,
    *sorted(_LIBLSODA_SRC_DIR.glob("*.h")),
    *sorted(_LIBLSODA_SRC_DIR.glob("*.inc")),
)
"""Vendored implementation inputs included in the native artifact identity."""


def _lsoda_sensitivity_rhs_lines() -> list[str]:
    """Integrate the state and selected analytic tangent equations together."""
    return [
        "static int kinedym_lsoda_sensitivity_rhs(",
        "    double time, double *state, double *derivative, void *user_data",
        ") {",
        "    KinedymNativeContext *context = (KinedymNativeContext *)user_data;",
        "    context->callback_count += 1;",
        "    context->sens_callback_count += 1;",
        "    if (kinedym_rhs(time, state, derivative, &context->parameters) != 0)",
        "        return -1;",
        "    double state_jacobian[",
        "        KINEDYM_NATIVE_STATE_COUNT * KINEDYM_NATIVE_STATE_COUNT];",
        "    double parameter_jacobian[",
        "        KINEDYM_NATIVE_STATE_COUNT * KINEDYM_NATIVE_PARAMETER_COUNT];",
        "    if (kinedym_rhs_jacobian(time, state, &context->parameters,",
        "            state_jacobian) != 0",
        "        || kinedym_rhs_parameter_jacobian(time, state,",
        "            &context->parameters, parameter_jacobian) != 0) return -1;",
        "    for (int index = 0; index < KINEDYM_NATIVE_SENSITIVITY_COUNT;",
        "        index++) {",
        "        const double *sens = state + KINEDYM_NATIVE_STATE_COUNT",
        "            * (index + 1);",
        "        double *sens_dot = derivative + KINEDYM_NATIVE_STATE_COUNT",
        "            * (index + 1);",
        "        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++) {",
        "            double value = parameter_jacobian[",
        "                row * KINEDYM_NATIVE_PARAMETER_COUNT",
        "                + KINEDYM_SENSITIVITY_PARAMETER_INDEX[index]];",
        "            for (int column = 0; column < KINEDYM_NATIVE_STATE_COUNT;",
        "                column++) {",
        "                value += state_jacobian[",
        "                    row * KINEDYM_NATIVE_STATE_COUNT + column]",
        "                    * sens[column];",
        "            }",
        "            sens_dot[row] = value;",
        "        }",
        "    }",
        "    return 0;",
        "}",
        "",
        "static int kinedym_lsoda_sensitivity_initialise(",
        "    KinedymNativeContext *context, const double *initial_state",
        ") {",
        "    double initial_jacobian[",
        "        KINEDYM_NATIVE_STATE_COUNT * KINEDYM_NATIVE_PARAMETER_COUNT];",
        "    if (kinedym_initial_jacobian(&context->parameters,",
        "            initial_jacobian) != 0) return -1;",
        "    for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++)",
        "        context->sens_state[row] = initial_state[row];",
        "    for (int index = 0; index < KINEDYM_NATIVE_SENSITIVITY_COUNT;",
        "        index++) {",
        "        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++) {",
        "            context->sens_state[KINEDYM_NATIVE_STATE_COUNT",
        "                * (index + 1) + row] = initial_jacobian[",
        "                row * KINEDYM_NATIVE_PARAMETER_COUNT",
        "                + KINEDYM_SENSITIVITY_PARAMETER_INDEX[index]];",
        "        }",
        "    }",
        "    return 0;",
        "}",
        "",
    ]


def _native_root_saltation_lines() -> list[str]:
    """Update fixed-time forward sensitivities through a transverse reset."""
    source = """
static int kinedym_root_saltation(KinedymNativeContext *context,
    double event_time) {
    double guard_state[KINEDYM_NATIVE_STATE_COUNT];
    double guard_parameter[KINEDYM_NATIVE_SENSITIVITY_COUNT];
    double guard_time;
    double reset_state[KINEDYM_NATIVE_STATE_COUNT
        * KINEDYM_NATIVE_STATE_COUNT];
    double reset_parameter[KINEDYM_NATIVE_STATE_COUNT
        * KINEDYM_NATIVE_SENSITIVITY_COUNT];
    double reset_time[KINEDYM_NATIVE_STATE_COUNT];
    double rhs_before[KINEDYM_NATIVE_STATE_COUNT];
    double rhs_after[KINEDYM_NATIVE_STATE_COUNT];
    if (kinedym_root_jacobians(context->root_active_index, event_time,
            context->sens_state, context, guard_state, guard_parameter,
            &guard_time, reset_state, reset_parameter, reset_time) != 0
        || kinedym_rhs(event_time, context->sens_state, rhs_before,
            &context->parameters) != 0) return -1;
    double denominator = guard_time;
    double scale = fabs(guard_time);
    for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++) {
        double term = guard_state[row] * rhs_before[row];
        denominator += term;
        scale += fabs(term);
    }
    if (!isfinite(denominator) || fabs(denominator) <= 1e-10 * scale)
        return -1;
    if (kinedym_root_reset(context->root_active_index, event_time,
            context->sens_state, context) != 0
        || kinedym_rhs(event_time, context->sens_state, rhs_after,
            &context->parameters) != 0) return -1;
    for (int parameter = 0;
        parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++) {
        double *sens = context->sens_state + KINEDYM_NATIVE_STATE_COUNT
            * (parameter + 1);
        double numerator = guard_parameter[parameter];
        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++)
            numerator += guard_state[row] * sens[row];
        double event_time_derivative = -numerator / denominator;
        if (!isfinite(event_time_derivative)) return -1;
        double updated[KINEDYM_NATIVE_STATE_COUNT];
        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++) {
            double tangent = reset_parameter[
                row * KINEDYM_NATIVE_SENSITIVITY_COUNT + parameter];
            double flowing = reset_time[row] - rhs_after[row];
            for (int column = 0; column < KINEDYM_NATIVE_STATE_COUNT;
                column++) {
                double reset_derivative = reset_state[
                    row * KINEDYM_NATIVE_STATE_COUNT + column];
                tangent += reset_derivative * sens[column];
                flowing += reset_derivative * rhs_before[column];
            }
            updated[row] = tangent + flowing * event_time_derivative;
            if (!isfinite(updated[row])) return -1;
        }
        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++)
            sens[row] = updated[row];
    }
    return 0;
}
"""
    return [*source.strip().splitlines(), ""]


def _lsoda_shared_state_jacobian_lines() -> list[str]:
    """Expose the generated physical Jacobian to LSODA's stiff block solve."""
    return [
        "static int kinedym_lsoda_shared_state_jacobian(",
        "    double time, double *state, double *jacobian, void *user_data",
        ") {",
        "    KinedymNativeContext *context = (KinedymNativeContext *)user_data;",
        "    if (kinedym_rhs_jacobian(time, state, &context->parameters,",
        "            jacobian) != 0) return -1;",
        "    for (int index = 0; index < KINEDYM_NATIVE_STATE_COUNT",
        "        * KINEDYM_NATIVE_STATE_COUNT; index++) {",
        "        if (!isfinite(jacobian[index])) return -1;",
        "    }",
        "    return 0;",
        "}",
        "",
    ]


def _lsoda_sensitivity_solve_lines(
    may_grind: bool = False,
) -> list[str]:
    """Expose forward-sensitivity results through the native solver ABI."""
    source = """
int kinedym_context_solve_with_sensitivities(
    void *context_pointer, const double *times, int time_count,
    double *outputs, double *state_sensitivities,
    double *output_sensitivities, char *error_buffer,
    int error_buffer_length
) {
    if (context_pointer == NULL || times == NULL || outputs == NULL
        || state_sensitivities == NULL || output_sensitivities == NULL
        || time_count <= 0) {
        write_error(error_buffer, error_buffer_length,
            "invalid solve-with-sensitivities arguments");
        return -1;
    }
    for (int index = 0; index < time_count; index++) {
        if (!isfinite(times[index])
            || (index > 0 && times[index] < times[index - 1])) {
            write_error(error_buffer, error_buffer_length,
                "times must be finite and monotone non-decreasing");
            return -1;
        }
    }
    KinedymNativeContext *context = (KinedymNativeContext *)context_pointer;
    if (context->solve_mode == 1) {
        write_error(error_buffer, error_buffer_length,
            "reinitialize before switching from value-only solve");
        return -1;
    }
    context->solve_mode = 2;
    int switch_status = kinedym_switch_start(context);
    if (switch_status != 0)
        return kinedym_sens_failure(context, switch_status, error_buffer,
            error_buffer_length);
    double output_jacobian[
        KINEDYM_NATIVE_OUTPUT_COUNT * KINEDYM_NATIVE_STATE_COUNT];
    double output_parameter_jacobian[
        KINEDYM_NATIVE_OUTPUT_COUNT * KINEDYM_NATIVE_PARAMETER_COUNT];
    for (int time_index = 0; time_index < time_count; time_index++) {
        double target_time = times[time_index];
        while (context->event_cursor < context->event_count
            && context->event_times[context->event_cursor] <= target_time) {
            double event_time = context->event_times[context->event_cursor];
            if (event_time > context->current_time) {
                int status = kinedym_sens_advance(context, event_time);
                if (status <= 0)
                    return kinedym_sens_failure(context, status,
                    error_buffer, error_buffer_length);
            }
            if (context->event_time_sensitivity_active) {
                double rhs_before[KINEDYM_NATIVE_STATE_COUNT];
                double rhs_after[KINEDYM_NATIVE_STATE_COUNT];
                for (int boundary = context->event_cursor;
                    boundary < context->event_count
                    && context->event_times[boundary] == event_time;
                    boundary++) {
                    if (context->event_operations[boundary] != 3) continue;
                    const double *time_derivative =
                        context->event_time_sensitivities
                        + boundary * KINEDYM_NATIVE_SENSITIVITY_COUNT;
                    int moving = 0;
                    for (int parameter = 0;
                        parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++)
                        moving |= time_derivative[parameter] != 0.0;
                    if (!moving) continue;
                    if (kinedym_forcing_side_rhs(
                            context, event_time, rhs_before, rhs_after)) return -2;
                    for (int parameter = 0;
                        parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++) {
                        double *sens = context->sens_state
                            + KINEDYM_NATIVE_STATE_COUNT * (parameter + 1);
                        for (int state = 0; state < KINEDYM_NATIVE_STATE_COUNT;
                            state++) sens[state] += (rhs_before[state]
                                - rhs_after[state]) * time_derivative[parameter];
                    }
                }
            }
            while (context->event_cursor < context->event_count
                && context->event_times[context->event_cursor] == event_time) {
                int target = context->event_state_indices[context->event_cursor];
                double amount = context->event_values[context->event_cursor];
                unsigned char operation =
                    context->event_operations[context->event_cursor];
                double previous_value = context->sens_state[target];
                const double *time_derivative =
                    context->event_time_sensitivities
                    + context->event_cursor * KINEDYM_NATIVE_SENSITIVITY_COUNT;
                int moving = 0;
                if (operation != 3 && context->event_time_sensitivity_active)
                    for (int parameter = 0;
                        parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++)
                        moving |= time_derivative[parameter] != 0.0;
                double rhs_before[KINEDYM_NATIVE_STATE_COUNT];
                if (moving && kinedym_rhs(event_time, context->sens_state,
                        rhs_before, &context->parameters) != 0) return -2;
                switch (operation) {
                    case 0: context->sens_state[target] += amount; break;
                    case 1: context->sens_state[target] *= amount; break;
                    case 3: break;
                    default: context->sens_state[target] = amount; break;
                }
                if (operation != 3 && (operation == 1 || operation == 2
                    || context->event_value_sensitivity_active)) {
                    for (int index = 0;
                        index < KINEDYM_NATIVE_SENSITIVITY_COUNT; index++) {
                        double *sens = context->sens_state
                            + KINEDYM_NATIVE_STATE_COUNT * (index + 1);
                        double direct = context->event_value_sensitivity_active
                            ? context->event_value_sensitivities[
                                context->event_cursor
                                * KINEDYM_NATIVE_SENSITIVITY_COUNT + index]
                            : 0.0;
                        if (operation == 0) sens[target] += direct;
                        else if (operation == 1)
                            sens[target] = sens[target] * amount
                                + previous_value * direct;
                        else sens[target] = direct;
                    }
                }
                switch_status = kinedym_switch_resync(context, event_time);
                if (switch_status != 0)
                    return kinedym_sens_failure(context, switch_status,
                        error_buffer, error_buffer_length);
                if (moving) {
                    double rhs_after[KINEDYM_NATIVE_STATE_COUNT];
                    if (kinedym_rhs(event_time, context->sens_state, rhs_after,
                            &context->parameters) != 0) return -2;
                    if (operation == 1) rhs_before[target] *= amount;
                    else if (operation == 2) rhs_before[target] = 0.0;
                    for (int parameter = 0;
                        parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT;
                        parameter++) {
                        double *sens = context->sens_state
                            + KINEDYM_NATIVE_STATE_COUNT * (parameter + 1);
                        for (int state = 0;
                            state < KINEDYM_NATIVE_STATE_COUNT; state++)
                            sens[state] += (rhs_before[state]
                                - rhs_after[state]) * time_derivative[parameter];
                    }
                }
                context->event_cursor += 1;
            }
            context->completed_steps += context->sens_solver.common->nst;
            context->completed_jacobian_evaluations +=
                context->sens_solver.common->nje;
            lsoda_reset(&context->sens_solver);
            context->sens_solver.state = 1;
            context->current_time = event_time;
            context->event_reinitializations += 1;
        }
        if (kinedym_observation_requires_step(
                &context->sens_solver, context->current_time, target_time)) {
            int status = kinedym_sens_advance(context, target_time);
            if (status <= 0)
                return kinedym_sens_failure(context, status,
                    error_buffer, error_buffer_length);
        }
        double *output_row = outputs
            + time_index * KINEDYM_NATIVE_OUTPUT_COUNT;
        if (kinedym_output(target_time, context->sens_state,
                &context->parameters, output_row) != 0
            || kinedym_output_jacobian(target_time, context->sens_state,
                &context->parameters, output_jacobian) != 0
            || kinedym_output_parameter_jacobian(target_time,
                context->sens_state, &context->parameters,
                output_parameter_jacobian) != 0) {
            write_error(error_buffer, error_buffer_length,
                "native output derivative evaluation failed");
            return -4;
        }
        for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++) {
            for (int index = 0;
                index < KINEDYM_NATIVE_SENSITIVITY_COUNT; index++) {
                const double *sens = context->sens_state
                    + KINEDYM_NATIVE_STATE_COUNT * (index + 1);
                state_sensitivities[
                    (time_index * KINEDYM_NATIVE_STATE_COUNT + row)
                    * KINEDYM_NATIVE_SENSITIVITY_COUNT + index] = sens[row];
            }
        }
        for (int output = 0; output < KINEDYM_NATIVE_OUTPUT_COUNT;
            output++) {
            for (int index = 0;
                index < KINEDYM_NATIVE_SENSITIVITY_COUNT; index++) {
                const double *sens = context->sens_state
                    + KINEDYM_NATIVE_STATE_COUNT * (index + 1);
                double value = output_parameter_jacobian[
                    output * KINEDYM_NATIVE_PARAMETER_COUNT
                    + KINEDYM_SENSITIVITY_PARAMETER_INDEX[index]];
                for (int row = 0; row < KINEDYM_NATIVE_STATE_COUNT; row++)
                    value += output_jacobian[
                        output * KINEDYM_NATIVE_STATE_COUNT + row]
                        * sens[row];
                output_sensitivities[
                    (time_index * KINEDYM_NATIVE_OUTPUT_COUNT + output)
                    * KINEDYM_NATIVE_SENSITIVITY_COUNT + index] = value;
            }
        }
    }
    return 0;
}

int kinedym_context_sensitivity_counters(
    void *context_pointer, long *sens_rhs_evaluations
) {
    if (context_pointer == NULL || sens_rhs_evaluations == NULL) return -1;
    KinedymNativeContext *context = (KinedymNativeContext *)context_pointer;
    *sens_rhs_evaluations = context->sens_callback_count;
    return 0;
}
"""
    lines = [*source.strip().splitlines(), ""]
    if may_grind:
        marker = """        if (kinedym_observation_requires_step(
                &context->sens_solver, context->current_time, target_time)) {
            int status = kinedym_sens_advance(context, target_time);
            if (status <= 0)
                return kinedym_sens_failure(context, status,
                    error_buffer, error_buffer_length);
        }"""
        replacement = """        if (kinedym_observation_requires_step(
                &context->sens_solver, context->current_time, target_time)) {
            int status = kinedym_sens_advance(context, target_time);
            if (status == -1) {
                /* MXSTEP exhausted (see the plain-value retry above). */
                context->completed_steps += context->sens_solver.common->nst;
                context->completed_jacobian_evaluations +=
                    context->sens_solver.common->nje;
                lsoda_reset(&context->sens_solver);
                context->sens_solver.state = 1;
                status = kinedym_sens_advance(context, target_time);
            }
            if (status <= 0)
                return kinedym_sens_failure(context, status,
                    error_buffer, error_buffer_length);
        }"""
        if marker not in "\n".join(lines):
            raise NativeCodegenError("sensitivity solve template drifted")
        joined = "\n".join(lines).replace(marker, replacement)
        lines = [*joined.splitlines(), ""]
    return lines


def _native_root_sensitivity_solve_lines() -> list[str]:
    """Integrate tangents through the earliest of distinct root events.

    Initial, coincident and observation-time roots have no unique tangent and
    fail. A terminal root before an observation truncates the requested rows,
    which lies outside the fitted density's support, and fails likewise.
    """
    standard = _lsoda_sensitivity_solve_lines()
    output_start = standard.index("        double *output_row = outputs")
    counter_start = standard.index("int kinedym_context_sensitivity_counters(")
    output_tail = standard[output_start:counter_start]
    if output_tail[-2:] != ["}", ""]:
        raise NativeCodegenError("unexpected sensitivity output template")
    source = r"""
static int kinedym_root_sens_apply_schedule(KinedymNativeContext *context,
    char *error_buffer, int error_buffer_length) {
    while (context->event_cursor < context->event_count
        && context->event_times[context->event_cursor]
            <= context->current_time) {
        double event_time = context->event_times[context->event_cursor];
        if (context->root_occurrences > 0
            && fabs(context->root_trace_times[context->root_occurrences - 1]
                - event_time) <= 1e-10 * (1.0 + fabs(event_time))) {
            write_error(error_buffer, error_buffer_length,
                "coincident scheduled and root events have no native gradient");
            return -4;
        }
        if (context->event_time_sensitivity_active) {
            for (int boundary = context->event_cursor;
                boundary < context->event_count
                && context->event_times[boundary] == event_time;
                boundary++) {
                if (context->event_operations[boundary] != 3) continue;
                const double *time_derivative =
                    context->event_time_sensitivities
                    + boundary * KINEDYM_NATIVE_SENSITIVITY_COUNT;
                int moving = 0;
                for (int parameter = 0;
                    parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++)
                    moving |= time_derivative[parameter] != 0.0;
                if (!moving) continue;
                double rhs_before[KINEDYM_NATIVE_STATE_COUNT];
                double rhs_after[KINEDYM_NATIVE_STATE_COUNT];
                if (kinedym_forcing_side_rhs(
                        context, event_time, rhs_before, rhs_after)) return -4;
                for (int parameter = 0;
                    parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++) {
                    double *sensitivity = context->sens_state
                        + KINEDYM_NATIVE_STATE_COUNT * (parameter + 1);
                    for (int state = 0; state < KINEDYM_NATIVE_STATE_COUNT;
                        state++) sensitivity[state] += (rhs_before[state]
                            - rhs_after[state]) * time_derivative[parameter];
                }
            }
        }
        while (context->event_cursor < context->event_count
            && context->event_times[context->event_cursor] == event_time) {
            int cursor = context->event_cursor;
            int target = context->event_state_indices[cursor];
            double amount = context->event_values[cursor];
            unsigned char operation = context->event_operations[cursor];
            double previous = context->sens_state[target];
            const double *time_derivative =
                context->event_time_sensitivity_active
                    ? context->event_time_sensitivities
                        + cursor * KINEDYM_NATIVE_SENSITIVITY_COUNT
                    : NULL;
            int moving = 0;
            if (operation != 3 && context->event_time_sensitivity_active)
                for (int parameter = 0;
                    parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++)
                    moving |= time_derivative[parameter] != 0.0;
            double rhs_before[KINEDYM_NATIVE_STATE_COUNT];
            if (moving && kinedym_rhs(event_time, context->sens_state,
                    rhs_before, &context->parameters) != 0) return -4;
            switch (operation) {
                case 0: context->sens_state[target] += amount; break;
                case 1: context->sens_state[target] *= amount; break;
                case 3: break;
                default: context->sens_state[target] = amount; break;
            }
            if (!isfinite(context->sens_state[target])) {
                write_error(error_buffer, error_buffer_length,
                    "scheduled event produced a non-finite state");
                return -4;
            }
            if (operation != 3) {
                for (int parameter = 0;
                    parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT;
                    parameter++) {
                    double *sensitivity = context->sens_state
                        + KINEDYM_NATIVE_STATE_COUNT * (parameter + 1);
                    double direct = context->event_value_sensitivity_active
                        ? context->event_value_sensitivities[cursor
                            * KINEDYM_NATIVE_SENSITIVITY_COUNT + parameter]
                        : 0.0;
                    if (operation == 0) sensitivity[target] += direct;
                    else if (operation == 1)
                        sensitivity[target] = sensitivity[target] * amount
                            + previous * direct;
                    else sensitivity[target] = direct;
                    if (!isfinite(sensitivity[target])) {
                        write_error(error_buffer, error_buffer_length,
                            "scheduled event produced a non-finite tangent");
                        return -4;
                    }
                }
            }
            if (moving) {
                double rhs_after[KINEDYM_NATIVE_STATE_COUNT];
                if (kinedym_rhs(event_time, context->sens_state, rhs_after,
                        &context->parameters) != 0) return -4;
                if (operation == 1) rhs_before[target] *= amount;
                else if (operation == 2) rhs_before[target] = 0.0;
                for (int parameter = 0;
                    parameter < KINEDYM_NATIVE_SENSITIVITY_COUNT; parameter++) {
                    double *sensitivity = context->sens_state
                        + KINEDYM_NATIVE_STATE_COUNT * (parameter + 1);
                    for (int state = 0; state < KINEDYM_NATIVE_STATE_COUNT;
                        state++) sensitivity[state] += (rhs_before[state]
                            - rhs_after[state]) * time_derivative[parameter];
                }
            }
            context->event_cursor += 1;
        }
        context->completed_steps += context->sens_solver.common->nst;
        context->completed_jacobian_evaluations +=
            context->sens_solver.common->nje;
        lsoda_reset(&context->sens_solver);
        context->sens_solver.state = 1;
        context->event_reinitializations += 1;
        for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
            double guard;
            context->root_active_index = index;
            if (kinedym_root_guard(event_time, context->sens_state,
                    context, &guard) != 0) {
                write_error(error_buffer, error_buffer_length,
                    "root guard failed after scheduled event");
                return -4;
            }
            context->root_armed[index] = guard != 0.0;
        }
    }
    return 0;
}

int kinedym_context_solve_with_sensitivities(
    void *context_pointer, const double *times, int time_count,
    double *outputs, double *state_sensitivities,
    double *output_sensitivities, char *error_buffer,
    int error_buffer_length
) {
    if (context_pointer == NULL || times == NULL || outputs == NULL
        || state_sensitivities == NULL || output_sensitivities == NULL
        || time_count <= 0) {
        write_error(error_buffer, error_buffer_length,
            "invalid solve-with-sensitivities arguments");
        return -1;
    }
    for (int index = 0; index < time_count; index++) {
        if (!isfinite(times[index])
            || (index > 0 && times[index] < times[index - 1])) {
            write_error(error_buffer, error_buffer_length,
                "times must be finite and monotone non-decreasing");
            return -1;
        }
    }
    KinedymNativeContext *context = (KinedymNativeContext *)context_pointer;
    if (context->solve_mode == 1) {
        write_error(error_buffer, error_buffer_length,
            "reinitialize before switching from value-only solve");
        return -1;
    }
    context->solve_mode = 2;
    double output_jacobian[
        KINEDYM_NATIVE_OUTPUT_COUNT * KINEDYM_NATIVE_STATE_COUNT];
    double output_parameter_jacobian[
        KINEDYM_NATIVE_OUTPUT_COUNT * KINEDYM_NATIVE_PARAMETER_COUNT];
    if (!context->root_started) {
        context->root_started = 1;
        /* An initial event can change event topology under parameter
         * perturbations; no unique fixed-time tangent exists here. */
        for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
            double value;
            context->root_active_index = index;
            if (kinedym_root_guard(context->current_time, context->sens_state,
                    context, &value) != 0 || value == 0.0) goto root_failure;
            context->root_armed[index] = 1;
        }
    }
    int schedule_status = kinedym_root_sens_apply_schedule(context,
        error_buffer, error_buffer_length);
    if (schedule_status != 0) return schedule_status;
    for (int time_index = 0; time_index < time_count; time_index++) {
        double target_time = times[time_index];
        while (context->current_time < target_time) {
            schedule_status = kinedym_root_sens_apply_schedule(context,
                error_buffer, error_buffer_length);
            if (schedule_status != 0) return schedule_status;
            double step_target = target_time;
            if (context->event_cursor < context->event_count
                && context->event_times[context->event_cursor] <= target_time)
                step_target = context->event_times[context->event_cursor];
            else if (!kinedym_observation_requires_step(
                    &context->sens_solver, context->current_time, target_time))
                break;
            double left_time = context->current_time;
            double left_values[KINEDYM_NATIVE_ROOT_COUNT];
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                context->root_active_index = index;
                if (kinedym_root_guard(left_time, context->sens_state,
                        context, &left_values[index]) != 0) goto root_failure;
            }
            context->sens_opt.itask = 5;
            context->sens_opt.tcrit = step_target;
            int status = lsoda(&context->sens_solver, context->sens_state,
                &context->current_time, step_target);
            if (status <= 0) return kinedym_lsoda_failure(
                &context->sens_solver, status, error_buffer,
                error_buffer_length);
            if (context->current_time <= left_time) goto root_failure;
            int candidates[KINEDYM_NATIVE_ROOT_COUNT] = {0};
            double candidate_times[KINEDYM_NATIVE_ROOT_COUNT] = {0};
            double earliest_time = INFINITY;
            double earliest_state[KINEDYM_NATIVE_AUGMENTED_COUNT] = {0};
            double candidate_state[KINEDYM_NATIVE_AUGMENTED_COUNT];
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                double right_value;
                context->root_active_index = index;
                if (kinedym_root_guard(context->current_time,
                        context->sens_state, context, &right_value) != 0)
                    goto root_failure;
                if (fabs(context->current_time - target_time) <=
                        10.0 * context->rtol[0] * (1.0 + fabs(target_time))) {
                    double local_slope = (right_value - left_values[index]) /
                        (context->current_time - left_time);
                    double margin = 10.0 * context->rtol[0] *
                        (1.0 + fabs(target_time));
                    if (fabs(right_value) <= fabs(local_slope) * margin)
                        goto root_failure;
                }
                if (!context->root_armed[index]) {
                    context->root_armed[index] = right_value != 0.0;
                    continue;
                }
                if (!kinedym_root_crossed(kinedym_root_directions[index],
                        left_values[index], right_value)) continue;
                double tolerance = 1e-12 *
                    (1.0 + fabs(context->current_time));
                context->root_refinements += 1;
                if (kinedym_refine_root_in_step(&context->sens_solver,
                        left_time, context->current_time,
                        KINEDYM_NATIVE_AUGMENTED_COUNT,
                        kinedym_root_refinement_guard, context, tolerance,
                        &candidate_times[index], candidate_state) != 0)
                    goto root_failure;
                candidates[index] = 1;
                if (candidate_times[index] < earliest_time) {
                    earliest_time = candidate_times[index];
                    for (int state = 0;
                        state < KINEDYM_NATIVE_AUGMENTED_COUNT; state++)
                        earliest_state[state] = candidate_state[state];
                }
            }
            if (!isfinite(earliest_time)) continue;
            double margin = fmax(1e-12 * (1.0 + fabs(earliest_time)),
                10.0 * context->rtol[0] * (1.0 + fabs(target_time)));
            if (fabs(earliest_time - target_time) <= margin) goto root_failure;
            int selected = -1;
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                if (!candidates[index] ||
                    fabs(candidate_times[index] - earliest_time) > margin)
                    continue;
                if (selected >= 0) goto root_failure;
                selected = index;
            }
            if (selected < 0) goto root_failure;
            if (kinedym_root_terminals[selected]) {
                if (context->root_occurrences >= KINEDYM_NATIVE_ROOT_LIMIT)
                    goto root_failure;
                context->root_trace_times[context->root_occurrences] =
                    earliest_time;
                context->root_trace_indices[context->root_occurrences] =
                    selected;
                context->root_occurrences += 1;
                write_error(error_buffer, error_buffer_length,
                    "terminal root event truncated requested observations");
                return -4;
            }
            for (int state = 0; state < KINEDYM_NATIVE_AUGMENTED_COUNT;
                state++) context->sens_state[state] = earliest_state[state];
            context->current_time = earliest_time;
            context->root_active_index = selected;
            if (kinedym_root_saltation(context, earliest_time) != 0)
                goto root_failure;
            context->completed_steps += context->sens_solver.common->nst;
            context->completed_jacobian_evaluations +=
                context->sens_solver.common->nje;
            lsoda_reset(&context->sens_solver);
            context->sens_solver.state = 1;
            context->event_reinitializations += 1;
            for (int index = 0; index < KINEDYM_NATIVE_ROOT_COUNT; index++) {
                double value;
                context->root_active_index = index;
                if (kinedym_root_guard(earliest_time, context->sens_state,
                        context, &value) != 0) goto root_failure;
                context->root_armed[index] = index != selected && value != 0.0;
            }
            if (context->root_occurrences >= KINEDYM_NATIVE_ROOT_LIMIT)
                goto root_failure;
            context->root_trace_times[context->root_occurrences] = earliest_time;
            context->root_trace_indices[context->root_occurrences] = selected;
            context->root_occurrences += 1;
        }
        schedule_status = kinedym_root_sens_apply_schedule(context,
            error_buffer, error_buffer_length);
        if (schedule_status != 0) return schedule_status;
"""
    prefix = source.strip().splitlines()
    return [
        *prefix,
        *output_tail[:-2],
        "root_failure:",
        "    write_error(error_buffer, error_buffer_length,",
        '        "invalid root-event gradient: initial-root, guard, "',
        '        "observation-time, transversality, or coincident-event "',
        '        "failure");',
        "    return -4;",
        *output_tail[-2:],
        *standard[counter_start:],
    ]


def _build_native_ode_source_lsoda(
    model: ModelIR,
    plan: NumericPlan,
    sensitivity_ids: tuple[str, ...],
    sensitivity_linear_solver: str,
    interpolate_outputs: bool,
    analytic_jacobian: bool,
) -> str:
    """Build one generated ODE library around vendored liblsoda.

    The library exposes the KinedymNativeContext ABI used by NativeOdeModel
    and compiled statistical targets. It uses the vendored MIT-licensed
    liblsoda sources under ``src/kinedym/_vendor/liblsoda``.
    The physical-state solver can use a generated analytic Jacobian; the dense
    augmented sensitivity solver retains finite differences. Value-only solves
    may interpolate observations. A
    sensitivity solve may continue in value-only mode after transferring the
    physical state; the reverse transition requires reinitialization.
    Sensitivity solves without root events hold comparisons piecewise
    constant and locate moving switches; value-only solves evaluate them
    directly.
    """
    may_grind = _may_grind_at_state_kink(model, plan)
    _assert_ode_supported(model)
    _assert_events_supported(model)
    switch_solver = bool(sensitivity_ids) and not model.root_events
    switch_surfaces: tuple[BinaryOpIR, ...] = ()
    switch_labels: tuple[str, ...] = ()
    if switch_solver:
        from kinedym.expression_format import expression_label

        source_surfaces = native_switch_surfaces(model, sensitivity_ids)
        switch_labels = tuple(expression_label(item) for item in source_surfaces)
        model, switch_surfaces = _freeze_switches(model, source_surfaces)
    switch_count = len(switch_surfaces)
    state_count = len(plan.state_names)
    parameter_count = len(plan.parameter_names)
    sensitivity_enabled = bool(sensitivity_ids)
    augmented_count = state_count * (len(sensitivity_ids) + 1)
    capabilities_value = KINEDYM_NATIVE_CAPABILITIES | KINEDYM_CAPABILITY_VECTOR_ATOL
    if not sensitivity_enabled:
        capabilities_value |= KINEDYM_CAPABILITY_DENSE_OUTPUT
    if analytic_jacobian:
        capabilities_value |= KINEDYM_CAPABILITY_STATE_JACOBIAN
    if sensitivity_enabled:
        capabilities_value |= KINEDYM_CAPABILITY_SENSITIVITY_ATOL
        capabilities_value |= KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES
    native_outputs = _native_outputs(model)
    output_count = len(native_outputs)
    derived_by_name = {derived.name: derived for derived in model.derived_values}
    derived_expressions = {
        name: derived.expression for name, derived in derived_by_name.items()
    }
    state_index = {name: index for index, name in enumerate(plan.state_names)}

    repeat_calls = _collect_repeat_calls(model)
    repeat_names = {
        id(call): f"kinedym_repeat_{index}" for index, call in enumerate(repeat_calls)
    }
    repeat_call_indices = {id(call): index for index, call in enumerate(repeat_calls)}
    parameter_index_by_name = {
        name: index for index, name in enumerate(plan.parameter_names)
    }

    def resolve(name: str) -> str:
        if name in {"t", "time"}:
            return "time"
        if name in state_index:
            return f"y_{state_index[name]}"
        if name in plan.parameter_names:
            return f"p_{plan.parameter_names.index(name)}"
        if name in derived_by_name:
            return f"d_{plan.derived_names.index(name)}"
        raise NativeCodegenError(f"unresolved name in native code: {name!r}")

    lines: list[str] = [
        "#include <float.h>",
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "",
        '#include "lsoda.h"',
        '#include "common.h"',
        *(
            ['#include "native_rootfind.h"']
            if model.root_events or switch_count
            else []
        ),
        "",
        f"#define KINEDYM_NATIVE_STATE_COUNT {state_count}",
        f"#define KINEDYM_NATIVE_PARAMETER_COUNT {parameter_count}",
        f"#define KINEDYM_NATIVE_OUTPUT_COUNT {output_count}",
        f"#define KINEDYM_NATIVE_SENSITIVITY_COUNT {len(sensitivity_ids)}",
        f"#define KINEDYM_NATIVE_AUGMENTED_COUNT {augmented_count}",
        *(["#define KINEDYM_NATIVE_ROOT_LIMIT 1000"] if model.root_events else []),
        *(
            [f"#define KINEDYM_NATIVE_ROOT_COUNT {len(model.root_events)}"]
            if model.root_events
            else []
        ),
        *(
            [f"#define KINEDYM_SWITCH_FAILURE ({_NATIVE_SWITCH_FAILURE})"]
            if switch_solver
            else []
        ),
        *(
            [
                f"#define KINEDYM_NATIVE_SWITCH_COUNT {switch_count}",
                "#define KINEDYM_NATIVE_SWITCH_LIMIT 10000",
            ]
            if switch_count
            else []
        ),
        "",
        "typedef struct {",
    ]
    lines.extend(f"    double p_{index};" for index in range(parameter_count))
    if switch_count:
        lines.append("    double switch_mode[KINEDYM_NATIVE_SWITCH_COUNT];")
    lines.append("    int exact_forcing_time;")
    lines.extend(
        [
            "} KinedymNativeParameters;",
            "",
            "typedef struct KinedymDenseCapture KinedymDenseCapture;",
            "",
            "typedef struct {",
            "    struct lsoda_context_t solver;",
            "    struct lsoda_opt_t opt;",
            "    KinedymDenseCapture *dense_capture;",
            f"    double rtol[{state_count}];",
            f"    double atol[{state_count}];",
            f"    double state[{state_count}];",
            "    KinedymNativeParameters parameters;",
            "    double current_time;",
            "    long callback_count;",
            "    long completed_steps;",
            "    long completed_rhs_evaluations;",
            "    long completed_jacobian_evaluations;",
            "    long event_reinitializations;",
            "    double *event_times;",
            "    int *event_state_indices;",
            "    unsigned char *event_operations;",
            "    double *event_values;",
            "    double *event_time_sensitivities;",
            "    size_t event_time_sensitivity_capacity;",
            "    int event_time_sensitivity_active;",
            "    double *event_value_sensitivities;",
            "    size_t event_value_sensitivity_capacity;",
            "    int event_value_sensitivity_active;",
            "    int event_count;",
            "    int event_cursor;",
            "    int event_capacity;",
            "    long event_installations;",
            "    long event_allocations;",
            "    long event_allocated_bytes;",
            *(
                [
                    "    int root_started;",
                    "    int root_armed[KINEDYM_NATIVE_ROOT_COUNT];",
                    "    int root_active_index;",
                    "    long root_occurrences;",
                    "    long root_guard_evaluations;",
                    "    long root_refinements;",
                    "    long root_refinement_evaluations;",
                    "    double root_trace_times[KINEDYM_NATIVE_ROOT_LIMIT];",
                    "    int root_trace_indices[KINEDYM_NATIVE_ROOT_LIMIT];",
                ]
                if model.root_events
                else []
            ),
        ]
    )
    if sensitivity_enabled:
        lines.extend(
            [
                "    struct lsoda_context_t sens_solver;",
                "    struct lsoda_opt_t sens_opt;",
                "    double sens_rtol[KINEDYM_NATIVE_AUGMENTED_COUNT];",
                "    double sens_atol[KINEDYM_NATIVE_AUGMENTED_COUNT];",
                "    double sens_state[KINEDYM_NATIVE_AUGMENTED_COUNT];",
                "    long sens_callback_count;",
                "    int solve_mode;",
            ]
        )
    if switch_count:
        lines.extend(
            [
                "    int switch_started;",
                "    int switch_armed[KINEDYM_NATIVE_SWITCH_COUNT];",
                "    int switch_refine_index;",
                "    long switch_occurrences;",
                "    char switch_error[256];",
            ]
        )
    lines.extend(["} KinedymNativeContext;", ""])
    if sensitivity_enabled:
        lines.extend(_sens_index_array_lines(sensitivity_ids, plan))
    for index, call in enumerate(repeat_calls):
        lines.extend(
            _repeat_helper_lines(
                index,
                call,
                parameter_index_by_name,
                derived_expressions,
            )
        )
        if sensitivity_enabled:
            for parameter_name in sensitivity_ids:
                parameter_index = parameter_index_by_name[parameter_name]
                lines.extend(
                    _repeat_tangent_helper_lines(
                        index,
                        parameter_index,
                        parameter_name,
                        call,
                        parameter_index_by_name,
                        derived_expressions,
                    )
                )
    lines.extend(
        [
            "int kinedym_rhs(",
            "    double time,",
            "    const double *state,",
            "    double *derivative,",
            "    void *user_data",
            ");",
            "",
            "static int kinedym_observation_requires_step(",
            "    const struct lsoda_context_t *solver, double current, double target",
            ") {",
            "    /* Mirror the precision limit for a freshly started LSODA step. */",
            "    double scale = fmax(fabs(current), fabs(target));",
            "    return target > current && (solver->state != 1 ||",
            "        target - current >= 2.0 * ETA * scale);",
            "}",
            "",
            "static int kinedym_rhs_callback(",
            "    double time, double *state, double *derivative, void *user_data",
            ") {",
            "    KinedymNativeContext *context = (KinedymNativeContext *)user_data;",
            "    context->callback_count += 1;",
            "    return kinedym_rhs(time, state, derivative, &context->parameters);",
            "}",
            "",
            "int kinedym_rhs(",
            "    double time,",
            "    const double *state,",
            "    double *derivative,",
            "    void *user_data",
            ") {",
            "    (void)time;",
            "    if (state == NULL || derivative == NULL || user_data == NULL) {",
            "        return -1;",
            "    }",
            "    const KinedymNativeParameters *parameters = "
            "(const KinedymNativeParameters *)user_data;",
            "    (void)parameters;",
        ]
    )
    for index in range(parameter_count):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(state_count):
        lines.append(f"    double y_{index} = state[{index}];")
        lines.append(f"    (void)y_{index};")
    rhs_roots = [term for equation in model.equations for term in equation.terms]
    for index in sorted(_live_derived_indices(plan, derived_by_name, rhs_roots)):
        name = plan.derived_names[index]
        expression = derived_by_name[name].expression
        lines.append(
            f"    double d_{index} = "
            f"{_expression_c(expression, resolve, repeat_names)};"
        )
        lines.append(f"    (void)d_{index};")
    for equation in model.equations:
        target_index = state_index[equation.target]
        rhs_source = " + ".join(
            _expression_c(term, resolve, repeat_names) for term in equation.terms
        )
        lines.append(f"    derivative[{target_index}] = {rhs_source};")
    lines.extend(["    return 0;", "}", ""])

    if model.root_events:
        lines.extend(
            _native_root_event_lines(
                model,
                plan,
                resolve,
                repeat_names,
                derived_by_name,
                state_index,
                sensitivity_ids,
            )
        )

    lines.extend(
        [
            "int kinedym_output(",
            "    double time,",
            "    const double *state,",
            "    const KinedymNativeParameters *parameters,",
            "    double *outputs",
            ") {",
            "    (void)time;",
            "    if (state == NULL || parameters == NULL || outputs == NULL) {",
            "        return -1;",
            "    }",
        ]
    )
    for index in range(parameter_count):
        lines.append(f"    double p_{index} = parameters->p_{index};")
        lines.append(f"    (void)p_{index};")
    for index in range(state_count):
        lines.append(f"    double y_{index} = state[{index}];")
        lines.append(f"    (void)y_{index};")
    output_roots = [expression for _, expression in native_outputs]
    for index in sorted(_live_derived_indices(plan, derived_by_name, output_roots)):
        name = plan.derived_names[index]
        expression = derived_by_name[name].expression
        lines.append(
            f"    double d_{index} = "
            f"{_expression_c(expression, resolve, repeat_names)};"
        )
        lines.append(f"    (void)d_{index};")
    for output_index, (_, expression) in enumerate(native_outputs):
        lines.append(
            f"    outputs[{output_index}] = "
            f"{_expression_c(expression, resolve, repeat_names)};"
        )
    lines.extend(["    return 0;", "}", ""])

    if analytic_jacobian:
        from kinedym.backends.native_state_jacobian import state_jacobian_lines

        lines.extend(state_jacobian_lines(model, plan, repeat_names))
        lines.extend(
            [
                "static int kinedym_lsoda_state_jacobian(",
                "    double time, double *state, double *jacobian, void *user_data",
                ") {",
                "    KinedymNativeContext *context =",
                "        (KinedymNativeContext *)user_data;",
                "    return kinedym_rhs_jacobian(time, state,",
                "        &context->parameters, jacobian);",
                "}",
                "",
            ]
        )
    if sensitivity_enabled:
        lines.extend(
            [
                "static int kinedym_forcing_side_rhs(KinedymNativeContext *context,",
                "        double time, double *before, double *after) {",
                "    /* A moving boundary needs the two one-sided RHS values. */",
                "    KinedymNativeParameters exact = context->parameters;",
                "    exact.exact_forcing_time = 1;",
                "    return kinedym_rhs(nextafter(time, -INFINITY),",
                "            context->sens_state, before, &exact) != 0",
                "        || kinedym_rhs(time, context->sens_state, after, &exact)",
                "            != 0;",
                "}",
                "",
            ]
        )
        lines.extend(
            _sensitivity_derivative_lines(
                model,
                plan,
                include_rhs_jacobian=not analytic_jacobian,
                repeat_names=repeat_names,
                repeat_call_indices=repeat_call_indices,
                sensitivity_ids=sensitivity_ids,
            )
        )
        lines.extend(_lsoda_sensitivity_rhs_lines())
        if model.root_events:
            lines.extend(_native_root_saltation_lines())
        if sensitivity_linear_solver == "shared_state":
            lines.extend(_lsoda_shared_state_jacobian_lines())

    lines.extend(
        [
            "int kinedym_native_abi_version(void) {",
            f"    return {KINEDYM_NATIVE_ABI_VERSION};",
            "}",
            "",
            "unsigned long kinedym_native_capabilities(void) {",
            f"    return {capabilities_value}UL;",
            "}",
            "",
            "static void write_error(char *buffer, int length, const char *message) {",
            "    if (buffer == NULL || length <= 0) {",
            "        return;",
            "    }",
            "    strncpy(buffer, message, (size_t)(length - 1));",
            "    buffer[length - 1] = '\\0';",
            "}",
            "",
            *_native_dense_capture_lines(),
            "static int kinedym_lsoda_failure(struct lsoda_context_t *solver,",
            "    int status,",
            "    char *buffer, int length) {",
            "    if (buffer && length > 0) snprintf(buffer, (size_t)length,",
            '        "LSODA status=%d: %s", status,',
            '        solver->error ? solver->error : "integration failed");',
            "    free(solver->error);",
            "    solver->error = NULL;",
            "    switch (status) {",
            "        case LSODA_RHS_FAILURE: return -4;",
            "        case -1: case -2: case -4: case -5: case -6: return -4;",
            "        case -3: return -3;",
            "        default: return -2;",
            "    }",
            "}",
            "",
            "static void destroy_partial(KinedymNativeContext *context) {",
            "    if (context == NULL) {",
            "        return;",
            "    }",
            "    lsoda_free(&context->solver);",
            "    free(context->event_times);",
            "    free(context->event_state_indices);",
            "    free(context->event_operations);",
            "    free(context->event_values);",
            "    free(context->event_time_sensitivities);",
            "    free(context->event_value_sensitivities);",
            "    free(context);",
            "}",
            "",
        ]
    )
    if sensitivity_enabled:
        lines.insert(
            lines.index("    free(context->event_times);"),
            "    lsoda_free(&context->sens_solver);",
        )
    lines.extend(_SHARED_CONTEXT_EVENT_LINES)
    lines.extend(
        [
            "int kinedym_context_create(",
            "    const double *initial_state,",
            "    const double *parameters,",
            "    double rtol,",
            "    double atol,",
            "    long max_num_steps,",
            "    double max_step,",
            "    void **context_out,",
            "    char *error_buffer,",
            "    int error_buffer_length",
            ") {",
            "    if (context_out == NULL) {",
            "    write_error(error_buffer, error_buffer_length, "
            '"context_out must not be NULL");',
            "        return -1;",
            "    }",
            "    *context_out = NULL;",
            "    if (initial_state == NULL || parameters == NULL) {",
            "        write_error(error_buffer, error_buffer_length, "
            '"initial state and parameters must not be NULL");',
            "        return -1;",
            "    }",
            "    KinedymNativeContext *context = (KinedymNativeContext *)calloc("
            "1, sizeof(KinedymNativeContext));",
            "    if (context == NULL) {",
            "        write_error(error_buffer, error_buffer_length, "
            '"allocation failed");',
            "        return -2;",
            "    }",
        ]
    )
    switch_release = (
        [
            "    for (int index = 0; index < KINEDYM_NATIVE_SWITCH_COUNT; index++)",
            "        context->parameters.switch_mode[index] = -1.0;",
            "    context->switch_started = 0;",
        ]
        if switch_count
        else []
    )
    for index in range(parameter_count):
        lines.append(f"    context->parameters.p_{index} = parameters[{index}];")
    lines.extend(switch_release)
    if sensitivity_enabled:
        lines.extend(
            [
                "    if (kinedym_lsoda_sensitivity_initialise(context,",
                "            initial_state) != 0) {",
                "        write_error(error_buffer, error_buffer_length,",
                '            "initial jacobian failed");',
                "        destroy_partial(context);",
                "        return -3;",
                "    }",
            ]
        )
    lines.extend(
        [
            f"    for (int index = 0; index < {state_count}; index++) {{",
            "        context->rtol[index] = rtol;",
            "        context->atol[index] = atol;",
            "        context->state[index] = initial_state[index];",
            "    }",
            "    context->opt.rtol = context->rtol;",
            "    context->opt.atol = context->atol;",
            "    context->opt.itask = 4;",
            "    context->opt.mxstep = (int)max_num_steps;",
            "    context->opt.hmax = max_step;",
            "    context->solver.function = kinedym_rhs_callback;",
            *(
                ["    context->solver.jacobian = kinedym_lsoda_state_jacobian;"]
                if analytic_jacobian
                else []
            ),
            "    context->solver.data = context;",
            f"    context->solver.neq = {state_count};",
            "    context->solver.state = 1;",
            "    if (!lsoda_prepare(&context->solver, &context->opt)) {",
            "        write_error(error_buffer, error_buffer_length, "
            '"lsoda_prepare failed");',
            "        destroy_partial(context);",
            "        return -2;",
            "    }",
        ]
    )
    if sensitivity_enabled:
        lines.extend(
            [
                "    for (int index = 0; index < KINEDYM_NATIVE_AUGMENTED_COUNT;",
                "        index++) {",
                "        context->sens_rtol[index] = rtol;",
                "        context->sens_atol[index] = atol;",
                "    }",
                "    context->sens_opt.rtol = context->sens_rtol;",
                "    context->sens_opt.atol = context->sens_atol;",
                "    context->sens_opt.itask = 4;",
                "    context->sens_opt.mxstep = (int)max_num_steps;",
                "    context->sens_opt.hmax = max_step;",
                "    context->sens_solver.function = kinedym_lsoda_sensitivity_rhs;",
                "    context->sens_solver.data = context;",
                "    context->sens_solver.neq = KINEDYM_NATIVE_AUGMENTED_COUNT;",
                *(
                    [
                        "    context->sens_solver.jacobian =",
                        "        kinedym_lsoda_shared_state_jacobian;",
                        "    context->sens_solver.sensitivity_block_size =",
                        "        KINEDYM_NATIVE_STATE_COUNT;",
                    ]
                    if sensitivity_linear_solver == "shared_state"
                    else []
                ),
                "    context->sens_solver.state = 1;",
                "    if (!lsoda_prepare(&context->sens_solver, &context->sens_opt)) {",
                "        write_error(error_buffer, error_buffer_length,",
                '            "lsoda sensitivity prepare failed");',
                "        destroy_partial(context);",
                "        return -2;",
                "    }",
            ]
        )
    lines.extend(
        [
            "    context->current_time = 0.0;",
            "    *context_out = context;",
            "    return 0;",
            "}",
            "",
        ]
    )
    lines.extend(
        _vector_atol_create_lines(state_count, sensitivities=sensitivity_enabled)
    )
    if sensitivity_enabled:
        lines.extend(_component_atol_create_lines(state_count, len(sensitivity_ids)))
    if sensitivity_enabled:
        lines.extend(
            [
                "int kinedym_context_set_sensitivity_tolerances(",
                "    void *context_pointer, double sensitivity_rtol,",
                "    double sensitivity_atol) {",
                "    if (context_pointer == NULL || !isfinite(sensitivity_rtol)",
                "        || sensitivity_rtol <= 0.0 || !isfinite(sensitivity_atol)",
                "        || sensitivity_atol <= 0.0) {",
                "        return -1;",
                "    }",
                "    KinedymNativeContext *context =",
                "        (KinedymNativeContext *)context_pointer;",
                "    for (int index = KINEDYM_NATIVE_STATE_COUNT;",
                "        index < KINEDYM_NATIVE_AUGMENTED_COUNT; index++) {",
                "        context->sens_rtol[index] = sensitivity_rtol;",
                "        context->sens_atol[index] = sensitivity_atol;",
                "    }",
                "    return 0;",
                "}",
                "",
            ]
        )
    lines.extend(
        [
            "int kinedym_context_reinit(",
            "    void *context_pointer,",
            "    const double *initial_state,",
            "    const double *parameters,",
            "    char *error_buffer,",
            "    int error_buffer_length",
            ") {",
            "    if (context_pointer == NULL || initial_state == NULL "
            "|| parameters == NULL) {",
            "        write_error(error_buffer, error_buffer_length, "
            '"context, initial state and parameters must not be NULL");',
            "        return -1;",
            "    }",
            "    KinedymNativeContext *context = "
            "(KinedymNativeContext *)context_pointer;",
        ]
    )
    for index in range(parameter_count):
        lines.append(f"    context->parameters.p_{index} = parameters[{index}];")
    lines.extend(switch_release)
    if switch_count:
        lines.append("    context->switch_occurrences = 0;")
    if sensitivity_enabled:
        lines.extend(
            [
                "    if (kinedym_lsoda_sensitivity_initialise(context,",
                "            initial_state) != 0) {",
                "        write_error(error_buffer, error_buffer_length,",
                '            "initial jacobian failed");',
                "        return -3;",
                "    }",
                "    lsoda_reset(&context->sens_solver);",
                "    context->sens_solver.state = 1;",
                "    context->sens_callback_count = 0;",
                "    context->solve_mode = 0;",
            ]
        )
    lines.extend(
        [
            f"    for (int index = 0; index < {state_count}; index++) {{",
            "        context->state[index] = initial_state[index];",
            "    }",
            "    lsoda_reset(&context->solver);",
            "    context->solver.state = 1;",
            "    context->current_time = 0.0;",
            "    context->callback_count = 0;",
            "    context->completed_steps = 0;",
            "    context->completed_rhs_evaluations = 0;",
            "    context->completed_jacobian_evaluations = 0;",
            "    context->event_reinitializations = 0;",
            *(
                [
                    "    context->root_started = 0;",
                    "    memset(context->root_armed, 0, sizeof(context->root_armed));",
                    "    context->root_occurrences = 0;",
                    "    context->root_guard_evaluations = 0;",
                    "    context->root_refinements = 0;",
                    "    context->root_refinement_evaluations = 0;",
                ]
                if model.root_events
                else []
            ),
            "    return 0;",
            "}",
            "",
            "int kinedym_context_solve(",
            "    void *context_pointer,",
            "    const double *times,",
            "    int time_count,",
            "    double *outputs,",
            "    char *error_buffer,",
            "    int error_buffer_length",
            ") {",
            "    if (context_pointer == NULL || times == NULL || outputs == NULL) {",
            "        write_error(error_buffer, error_buffer_length,",
            '            "context, times and outputs must not be NULL");',
            "        return -1;",
            "    }",
            "    KinedymNativeContext *context = "
            "(KinedymNativeContext *)context_pointer;",
            "    for (int time_index = 0; time_index < time_count; time_index++) {",
            "        double target_time = times[time_index];",
            "        while (context->event_cursor < context->event_count",
            "            && (context->event_times[context->event_cursor] < target_time",
            "                || context->event_times[context->event_cursor]"
            "                == target_time)) {",
            "            double event_time = "
            "context->event_times[context->event_cursor];",
            "            if (target_time > context->current_time",
            "                && event_time > context->current_time) {",
            "                context->opt.tcrit = event_time;",
            "                int status = lsoda(&context->solver, context->state,",
            "                    &context->current_time, event_time);",
            "                if (status <= 0) {",
            "                    return kinedym_lsoda_failure(",
            "                        &context->solver, status,",
            "                        error_buffer, error_buffer_length);",
            "                }",
            "            }",
            "            int capture_status = kinedym_dense_close_interval(",
            "                context, event_time);",
            "            if (capture_status != 0) return capture_status;",
            "            kinedym_dense_before_jump(context);",
            "            while (context->event_cursor < context->event_count",
            "                && context->event_times[context->event_cursor]"
            "                == event_time) {",
            "                int target_index = "
            "context->event_state_indices[context->event_cursor];",
            "                double value = "
            "context->event_values[context->event_cursor];",
            "                unsigned char operation = "
            "context->event_operations[context->event_cursor];",
            "                switch (operation) {",
            "                    case 0: context->state[target_index] += value; break;",
            "                    case 1: context->state[target_index] *= value; break;",
            "                    case 3: break;",
            "                    default: context->state[target_index] = value; break;",
            "                }",
            "                context->event_cursor += 1;",
            "            }",
            "            capture_status = kinedym_dense_after_jump(",
            "                context, event_time);",
            "            if (capture_status != 0) return capture_status;",
            "            context->completed_steps += context->solver.common->nst;",
            "            context->completed_jacobian_evaluations += "
            "context->solver.common->nje;",
            "            lsoda_reset(&context->solver);",
            "            context->solver.state = 1;",
            "            context->current_time = event_time;",
            "            context->event_reinitializations += 1;",
            "        }",
            "        if (kinedym_observation_requires_step(",
            "                &context->solver, context->current_time, target_time)) {",
            *(
                [
                    "            /* Keep LSODA's Nordsieck polynomial across",
                    "             * observations, but stop before any event or",
                    "             * the end of this solve call. */",
                    "            double stop_time = times[time_count - 1];",
                    "            if (context->event_cursor < context->event_count",
                    "                && context->event_times[context->event_cursor]",
                    "                    < stop_time) {",
                    "                stop_time =",
                    "                    context->event_times[context->event_cursor];",
                    "            }",
                ]
                if interpolate_outputs
                else ["            double stop_time = target_time;"]
            ),
            "            context->opt.tcrit = stop_time;",
            "            int status = lsoda(&context->solver, context->state,",
            "                &context->current_time, target_time);",
            *(
                [
                    "            if (status == -1) {",
                    "                /* MXSTEP exhausted. A continuation whose",
                    "                 * previous row-stop polluted the Adams",
                    "                 * Lipschitz estimate can grind at hmin near a",
                    "                 * state-dependent kink; vendored liblsoda never",
                    "                 * switches to BDF there. Reinitialize the",
                    "                 * solver history at the current state and",
                    "                 * retry once, mirroring the fresh-start",
                    "                 * behavior of a segmented solve. */",
                    "                context->completed_steps +=",
                    "                    context->solver.common->nst;",
                    "                context->completed_jacobian_evaluations +=",
                    "                    context->solver.common->nje;",
                    "                lsoda_reset(&context->solver);",
                    "                context->solver.state = 1;",
                    "                status = lsoda(&context->solver,",
                    "                    context->state, &context->current_time,",
                    "                    target_time);",
                    "            }",
                ]
                if may_grind
                else []
            ),
            "            if (status <= 0) {",
            "                return kinedym_lsoda_failure(&context->solver, status,",
            "                    error_buffer, error_buffer_length);",
            "            }",
            "        }",
            "        double *output_row = outputs + time_index * "
            "KINEDYM_NATIVE_OUTPUT_COUNT;",
            "        int output_status = kinedym_value_output(",
            "            context, time_index, target_time, output_row);",
            "        if (output_status != 0) {",
            "            write_error(error_buffer, error_buffer_length,",
            '                "native output evaluation failed");',
            "            return -4;",
            "        }",
            "    }",
            "    return 0;",
            "}",
            "",
            "int kinedym_context_counters(",
            "    void *context_pointer,",
            "    long *steps,",
            "    long *rhs_evaluations,",
            "    long *jacobian_evaluations,",
            "    long *linear_solver_setups,",
            "    long *callback_count,",
            "    long *event_reinitializations",
            ") {",
            "    if (context_pointer == NULL) {",
            "        return -1;",
            "    }",
            "    KinedymNativeContext *context = "
            "(KinedymNativeContext *)context_pointer;",
            "    *steps = context->completed_steps + context->solver.common->nst;",
            "    *rhs_evaluations = context->callback_count;",
            "    *jacobian_evaluations = context->completed_jacobian_evaluations"
            " + context->solver.common->nje;",
            "    *linear_solver_setups = *jacobian_evaluations;",
            "    *callback_count = context->callback_count;",
            "    *event_reinitializations = context->event_reinitializations;",
            "    return 0;",
            "}",
            "",
            "void kinedym_context_destroy(void *context_pointer) {",
            "    destroy_partial((KinedymNativeContext *)context_pointer);",
            "}",
            "",
        ]
    )
    if model.root_events:
        solve_start = lines.index("int kinedym_context_solve(")
        solve_end = lines.index("int kinedym_context_counters(")
        lines[solve_start:solve_end] = _native_root_solve_lines()
        counters_end = lines.index(
            "void kinedym_context_destroy(void *context_pointer) {"
        )
        lines[counters_end:counters_end] = [
            "int kinedym_context_root_counters(void *context_pointer,",
            "    long *occurrences, long *guard_evaluations,",
            "    long *refinements, long *refinement_evaluations) {",
            "    if (context_pointer == NULL || occurrences == NULL ||",
            "            guard_evaluations == NULL || refinements == NULL ||",
            "            refinement_evaluations == NULL) return -1;",
            "    const KinedymNativeContext *context =",
            "        (const KinedymNativeContext *)context_pointer;",
            "    *occurrences = context->root_occurrences;",
            "    *guard_evaluations = context->root_guard_evaluations;",
            "    *refinements = context->root_refinements;",
            "    *refinement_evaluations = context->root_refinement_evaluations;",
            "    return 0;",
            "}",
            "",
            "int kinedym_context_root_trace(void *context_pointer,",
            "    double *times, int *indices, int capacity) {",
            "    if (context_pointer == NULL || capacity < 0) return -1;",
            "    const KinedymNativeContext *context =",
            "        (const KinedymNativeContext *)context_pointer;",
            "    if (context->root_occurrences > capacity) return -1;",
            "    if (context->root_occurrences > 0 &&",
            "            (times == NULL || indices == NULL)) return -1;",
            "    for (int index = 0; index < context->root_occurrences; index++) {",
            "        times[index] = context->root_trace_times[index];",
            "        indices[index] = context->root_trace_indices[index];",
            "    }",
            "    return (int)context->root_occurrences;",
            "}",
            "",
        ]
    if sensitivity_enabled:
        mode_start = lines.index(
            "    for (int time_index = 0; time_index < time_count; time_index++) {"
        )
        lines[mode_start:mode_start] = [
            "    if (context->solve_mode == 2) {",
            "        for (int index = 0; index < KINEDYM_NATIVE_STATE_COUNT;",
            "            index++) context->state[index] = context->sens_state[index];",
            "        context->completed_steps += context->sens_solver.common->nst;",
            "        context->completed_jacobian_evaluations +=",
            "            context->sens_solver.common->nje;",
            "        lsoda_reset(&context->sens_solver);",
            "        context->sens_solver.state = 1;",
            "        lsoda_reset(&context->solver);",
            "        context->solver.state = 1;",
            *switch_release,
            "    }",
            "    context->solve_mode = 1;",
        ]
        counters_start = lines.index("int kinedym_context_counters(")
        lines[counters_start:counters_start] = (
            _native_root_sensitivity_solve_lines()
            if model.root_events
            else [
                *_native_switch_lines(
                    plan,
                    switch_surfaces,
                    switch_labels,
                    resolve,
                    repeat_names,
                    repeat_call_indices,
                    derived_by_name,
                    sensitivity_ids,
                ),
                *_lsoda_sensitivity_solve_lines(may_grind),
            ]
        )
        steps_line = lines.index(
            "    *steps = context->completed_steps + context->solver.common->nst;"
        )
        lines[steps_line : steps_line + 1] = [
            "    const struct lsoda_context_t *active = context->solve_mode == 2",
            "        ? &context->sens_solver : &context->solver;",
            "    *steps = context->completed_steps + active->common->nst;",
        ]
        jacobian_line = lines.index(
            "    *jacobian_evaluations = context->completed_jacobian_evaluations"
            " + context->solver.common->nje;"
        )
        lines[jacobian_line] = (
            "    *jacobian_evaluations = context->completed_jacobian_evaluations"
            " + active->common->nje;"
        )
    pulse = any("kinedym_pulse_active(" in line for line in lines)
    piecewise = any("kinedym_piecewise_due(" in line for line in lines)
    if pulse or piecewise:
        first_definition = lines.index(
            f"#define KINEDYM_NATIVE_STATE_COUNT {state_count}"
        )
        lines[first_definition:first_definition] = _forcing_window_helpers(
            pulse=pulse, piecewise=piecewise
        )
    return "\n".join(lines)
