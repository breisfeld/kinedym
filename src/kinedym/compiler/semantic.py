from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from types import MappingProxyType
from typing import Protocol

from kinedym.checker.dependencies import expression_dependencies, topological_sort
from kinedym.checker.model import check_document, infer_model_dimension_environment
from kinedym.checker.units import DimensionChecker
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.distributions import SCALE_ARGUMENTS, distribution_argument_unit
from kinedym.expression_substitution import resolve_readout_names, substitute_names
from kinedym.forcing import (
    FORCING_NAMES,
    PIECEWISE_GATE,
    SHAPE_NAMES,
    forcing_calls,
    is_parameter_expression,
    piecewise_boundary,
    static_schedule_declarations,
)
from kinedym.forward_dependencies import (
    distribution_dependencies,
    monte_carlo_cycles,
    parameter_formula_dependencies,
)
from kinedym.ir import (
    BinaryOperator,
    BinaryOpIR,
    CompartmentIR,
    CovariateIR,
    DerivedIR,
    DiscreteSystemIR,
    DiscreteUpdateIR,
    EnsembleTaskIR,
    EquationIR,
    ErrorModelIR,
    ErrorModelKind,
    EstimationDataIR,
    EstimationIntegrationIR,
    EstimationSourceIR,
    EstimationTaskIR,
    EventDoseImportIR,
    EventIR,
    EventOperation,
    EventScheduleType,
    ExportFormat,
    ExpressionIR,
    FunctionCallIR,
    FunctionIR,
    HierarchicalLevelIR,
    HierarchicalParameterIR,
    HierarchicalSpecIR,
    HierarchyCoordinateIR,
    InputScheduleIR,
    LatentParameterIR,
    LevelMappingIR,
    MetricIR,
    MetricTimesIR,
    ModelIR,
    MonteCarloTaskIR,
    MonteCarloVariableIR,
    NameIR,
    NoiseModelIR,
    NumberIR,
    ObservationMappingIR,
    OutputIR,
    OutputScheduleIR,
    ParameterColumnIR,
    ParameterIR,
    PlotIR,
    PlotKind,
    PriorIR,
    ProgramIR,
    RegularMetricTimesIR,
    RootDirection,
    RootEventIR,
    SamplerIR,
    ScenarioTaskIR,
    SensitivityMethod,
    SensitivityParameterIR,
    SensitivityTaskIR,
    StateIR,
    StateResetIR,
    StringIR,
    UnaryOpIR,
    UnitAnnotatedIR,
    UnitLiteralIR,
)
from kinedym.lexer import Token, TokenKind
from kinedym.math_builtins import (
    MATH_BUILTIN_NAMES,
    MATH_BUILTINS,
    MathUnitRule,
    conversion_target,
)
from kinedym.morris_confirmation_syntax import read_morris_confirmation
from kinedym.parser import BlockNode, DocumentNode, StatementNode, parse_expression
from kinedym.parser.analysis_declarations import read_sensitivity_design
from kinedym.parser.data_mapping import parse_data_source, parse_parameter_source
from kinedym.parser.event import parse_event_operation
from kinedym.parser.event_dose_import import parse_event_dose_import
from kinedym.parser.execution import (
    SCENARIO_STEP_OPTIONS,
    parse_call_statement,
    read_scenario_integration,
)
from kinedym.parser.expressions import parse_forward_seed
from kinedym.parser.forward_numerics import read_forward_numerics, read_metric_grid
from kinedym.parser.hierarchy import read_hierarchy
from kinedym.parser.input_schedule import input_schedule_call, parse_input_schedule
from kinedym.parser.likelihood import likelihood_statements, parse_likelihood_override
from kinedym.parser.noise import parse_noise_declaration
from kinedym.parser.output_schedule import parse_metric_times
from kinedym.parser.scenario_reports import (
    metric_times_statement,
    parse_model_output_schedule,
    parse_scenario_reports,
)
from kinedym.parser.statement_patterns import (
    assignment_declared_unit,
    assignment_equals_index,
    assignment_rhs_tokens,
    compartment_volume_statement,
    first_unit_text,
    header_model_name,
    metric_declared_unit,
    metric_expression_tokens,
    metric_function_tokens,
    parse_compartment_volume,
    parse_derivative_statement,
    parse_init_statement,
    parse_named_assignment,
    qualified_name,
    root_reset_target,
    sensitivity_interval_tokens,
)
from kinedym.pk_metrics import (
    METRIC_FUNCTION_NAMES,
    METRIC_FUNCTIONS,
    metric_result_unit,
)
from kinedym.results import BuildResult
from kinedym.sensitivity_group_syntax import read_sensitivity_groups
from kinedym.sensitivity_options import (
    MorrisDesignSettings,
    SensitivityUncertaintySettings,
    SobolDesignSettings,
)
from kinedym.sobol_replication_syntax import read_sobol_replication
from kinedym.source import SourceSpan
from kinedym.units import Unit, UnitError, UnitSystem, default_unit_system


def build_program_ir(document: DocumentNode) -> BuildResult[ProgramIR]:
    diagnostics: list[Diagnostic] = []
    checked = check_document(document)
    if not checked.ok or checked.value is None:
        return BuildResult(value=None, diagnostics=checked.diagnostics)
    document = checked.value
    unit_system = default_unit_system()
    functions = _build_functions(document, diagnostics)
    model_blocks = tuple(
        item
        for item in document.body
        if isinstance(item, BlockNode) and item.kind == "model"
    )
    models = tuple(
        _build_model_ir(item, diagnostics, unit_system) for item in model_blocks
    )
    model_times = {model.name: model.time_unit for model in models}
    sensitivity_tasks = tuple(
        sensitivity_task
        for item in document.body
        if isinstance(item, BlockNode) and item.kind == "sensitivity"
        if (
            sensitivity_task := _build_sensitivity_task_ir(
                item, diagnostics, model_times
            )
        )
        is not None
    )
    scenario_tasks = tuple(
        scenario_task
        for item in document.body
        if isinstance(item, BlockNode) and item.kind == "scenario"
        if (
            scenario_task := _build_scenario_task_ir(
                item, diagnostics, model_times, unit_system
            )
        )
        is not None
    )
    montecarlo_tasks = tuple(
        montecarlo_task
        for item in document.body
        if isinstance(item, BlockNode) and item.kind == "montecarlo"
        if (
            montecarlo_task := _build_montecarlo_task_ir(item, diagnostics, model_times)
        )
        is not None
    )
    ensemble_tasks = tuple(
        ensemble_task
        for item in document.body
        if isinstance(item, BlockNode) and item.kind == "ensemble"
        if (ensemble_task := _build_ensemble_task_ir(item, diagnostics, model_times))
        is not None
    )
    estimation_tasks = tuple(
        estimation_task
        for item in document.body
        if isinstance(item, BlockNode) and item.kind == "estimation"
        if (estimation_task := _build_estimation_task_ir(item, diagnostics)) is not None
    )
    program = ProgramIR(
        models=models,
        scenario_tasks=scenario_tasks,
        sensitivity_tasks=sensitivity_tasks,
        montecarlo_tasks=montecarlo_tasks,
        ensemble_tasks=ensemble_tasks,
        estimation_tasks=estimation_tasks,
        functions=tuple(functions.values()),
    )
    program = _inline_program_functions(program, functions, diagnostics)
    # convert(...) resolution runs last, after inlining: see the comment on
    # _build_model_ir above for why. Each model's dimension environment is
    # kept so the same resolution can be applied to the task expressions that
    # reference it (see _resolve_task_conversions).
    model_environments: dict[str, dict[str, Unit]] = {}
    resolved_models: list[ModelIR] = []
    for model_block, model_ir in zip(model_blocks, program.models, strict=True):
        environment = infer_model_dimension_environment(model_block, unit_system)
        if model_block.name is not None:
            model_environments[model_block.name] = environment
        resolved = _resolve_conversions(model_ir, environment, unit_system)
        _validate_forcing_boundaries(resolved, diagnostics)
        resolved_models.append(resolved)
    program = _resolve_forward_readout_names(program, model_environments, diagnostics)
    program = dataclasses.replace(program, models=tuple(resolved_models))
    program = _resolve_task_conversions(program, model_environments, unit_system)
    _validate_monte_carlo_cycles(program, diagnostics)

    def unresolved(value: object) -> None:
        if isinstance(value, FunctionCallIR) and value.name == "convert":
            diagnostics.append(
                Diagnostic(
                    "CHECK083",
                    DiagnosticSeverity.ERROR,
                    "convert requires a known source unit and a compatible target",
                    value.span,
                )
            )
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                if field.name not in {"functions", "span"}:
                    unresolved(getattr(value, field.name))
        elif isinstance(value, (tuple, list)):
            for item in value:
                unresolved(item)
        elif isinstance(value, MappingProxyType):
            for item in value.values():
                unresolved(item)

    unresolved(program)
    return BuildResult(value=program, diagnostics=tuple(diagnostics))


def _validate_monte_carlo_cycles(
    program: ProgramIR, diagnostics: list[Diagnostic]
) -> None:
    models = {model.name: model for model in program.models}
    for task in program.montecarlo_tasks:
        model = models.get(task.model)
        if model is None:
            continue
        variables = {variable.parameter: variable for variable in task.variables}
        cycles = monte_carlo_cycles(
            parameter_formula_dependencies(model),
            {
                name: distribution_dependencies(variable)
                for name, variable in variables.items()
            },
        )
        for cycle in cycles:
            first = next(
                (variables[name] for name in cycle.nodes if name in variables), None
            )
            if first is not None:
                diagnostics.append(
                    Diagnostic(
                        code="CHECK006",
                        severity=DiagnosticSeverity.ERROR,
                        message=(
                            "montecarlo vary dependency cycle detected: "
                            + " -> ".join(cycle.nodes)
                        ),
                        span=first.span,
                    )
                )


# -- Function declarations and call inlining --------------------------------
#
# `function name(params) { return expr }` blocks are top-level, program-wide
# declarations (siblings of `model`). A call to a declared function is
# resolved by substituting its parameters with the (already-inlined) call
# arguments and splicing the result in place of the call, recursively, so
# every other pass (dimension checking, dependency ordering, the SciPy
# evaluators) only ever sees plain arithmetic -- there is no separate
# function-call runtime path to support.


def _build_functions(
    document: DocumentNode,
    diagnostics: list[Diagnostic],
) -> dict[str, FunctionIR]:
    functions: dict[str, FunctionIR] = {}
    for item in document.body:
        if not isinstance(item, BlockNode) or item.kind != "function":
            continue
        function = _build_function(item, diagnostics)
        if function is None:
            continue
        if function.name in functions:
            diagnostics.append(
                Diagnostic(
                    code="CHECK004",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"duplicate function declaration '{function.name}'",
                    span=function.span,
                )
            )
            continue
        functions[function.name] = function
    return functions


def _build_function(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> FunctionIR | None:
    name = block.name
    if name is None:
        return None
    parameters = _function_parameter_names(block.header)
    body_tokens = _function_body_tokens(block)
    if body_tokens is None:
        return None
    expression_result = parse_expression(body_tokens)
    diagnostics.extend(expression_result.diagnostics)
    if expression_result.value is None:
        return None
    return FunctionIR(
        name=name,
        parameters=parameters,
        expression=expression_result.value,
        span=block.span,
    )


def _function_parameter_names(header: tuple[Token, ...]) -> tuple[str, ...]:
    texts = [token.text for token in header if token.text.strip()]
    if len(texts) < 4 or texts[2] != "(" or texts[-1] != ")":
        return ()
    return tuple(text for text in texts[3:-1] if text != ",")


def _function_body_tokens(block: BlockNode) -> tuple[Token, ...] | None:
    for statement in block.body:
        if not isinstance(statement, StatementNode):
            continue
        tokens = tuple(token for token in statement.tokens if token.text.strip())
        if not tokens or tokens[0].text != "return":
            continue
        return statement.tokens[1:]
    return None


def _inline_program_functions(
    program: ProgramIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> ProgramIR:
    # No early return for an empty `functions` dict: this pass also
    # validates every function *call* against the builtin/declared-function
    # registry (CHECK021), which must run even when zero functions are
    # declared -- that's exactly the case where a call is most likely to be
    # a plain typo rather than a real user-defined function.
    return dataclasses.replace(
        program,
        models=tuple(
            _inline_model(model, functions, diagnostics) for model in program.models
        ),
        sensitivity_tasks=tuple(
            _inline_sensitivity_task(task, functions, diagnostics)
            for task in program.sensitivity_tasks
        ),
        scenario_tasks=tuple(
            _inline_scenario_task(task, functions, diagnostics)
            for task in program.scenario_tasks
        ),
        montecarlo_tasks=tuple(
            _inline_montecarlo_task(task, functions, diagnostics)
            for task in program.montecarlo_tasks
        ),
        ensemble_tasks=tuple(
            dataclasses.replace(
                task,
                variables=_inline_forward_variables(
                    task.variables, functions, diagnostics
                ),
                metric_times=_map_metric_times(
                    task.metric_times,
                    lambda time: _inline(time, functions, diagnostics),
                ),
                metrics=_inline_metrics(task.metrics, functions, diagnostics),
                plots=_inline_plots(task.plots, functions, diagnostics),
            )
            for task in program.ensemble_tasks
        ),
        estimation_tasks=tuple(
            _inline_estimation_task(task, functions, diagnostics)
            for task in program.estimation_tasks
        ),
    )


def _inline(
    expression: ExpressionIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> ExpressionIR:
    return _inline_functions(expression, functions, (), diagnostics)


def _inline_opt(
    expression: ExpressionIR | None,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> ExpressionIR | None:
    return None if expression is None else _inline(expression, functions, diagnostics)


def _inline_model(
    model: ModelIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> ModelIR:
    return dataclasses.replace(
        model,
        parameters=tuple(
            dataclasses.replace(
                parameter,
                expression=_inline(parameter.expression, functions, diagnostics),
            )
            for parameter in model.parameters
        ),
        derived_values=tuple(
            dataclasses.replace(
                derived, expression=_inline(derived.expression, functions, diagnostics)
            )
            for derived in model.derived_values
        ),
        states=tuple(
            dataclasses.replace(
                state, initial=_inline(state.initial, functions, diagnostics)
            )
            for state in model.states
        ),
        compartments=tuple(
            dataclasses.replace(
                compartment,
                volume=_inline_opt(compartment.volume, functions, diagnostics),
            )
            for compartment in model.compartments
        ),
        equations=tuple(
            dataclasses.replace(
                equation,
                terms=tuple(
                    _inline(term, functions, diagnostics) for term in equation.terms
                ),
            )
            for equation in model.equations
        ),
        events=tuple(
            _inline_event(event, functions, diagnostics) for event in model.events
        ),
        outputs=tuple(
            _inline_output(output, functions, diagnostics) for output in model.outputs
        ),
        discrete_system=(
            None
            if model.discrete_system is None
            else dataclasses.replace(
                model.discrete_system,
                every=_inline(model.discrete_system.every, functions, diagnostics),
                updates=tuple(
                    dataclasses.replace(
                        update,
                        expression=_inline(update.expression, functions, diagnostics),
                    )
                    for update in model.discrete_system.updates
                ),
            )
        ),
        root_events=tuple(
            dataclasses.replace(
                event,
                condition=_inline(event.condition, functions, diagnostics),
                resets=tuple(
                    dataclasses.replace(
                        reset,
                        value=_inline(reset.value, functions, diagnostics),
                    )
                    for reset in event.resets
                ),
            )
            for event in model.root_events
        ),
    )


def _inline_event(
    event: EventIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> EventIR:
    return dataclasses.replace(
        event,
        value=_inline_opt(event.value, functions, diagnostics),
        time=_inline_opt(event.time, functions, diagnostics),
        start=_inline_opt(event.start, functions, diagnostics),
        interval=_inline_opt(event.interval, functions, diagnostics),
        until=_inline_opt(event.until, functions, diagnostics),
        input_schedule=_map_input_schedule(
            event.input_schedule,
            lambda expression: _inline(expression, functions, diagnostics),
        ),
    )


def _map_input_schedule(
    schedule: InputScheduleIR | None,
    transform: Callable[[ExpressionIR], ExpressionIR],
) -> InputScheduleIR | None:
    if schedule is None:
        return None
    return dataclasses.replace(
        schedule,
        rows=tuple(
            (transform(time), transform(value)) for time, value in schedule.rows
        ),
    )


def _inline_output(
    output: OutputIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> OutputIR:
    return dataclasses.replace(
        output,
        expressions=tuple(
            _inline(expression, functions, diagnostics)
            for expression in output.expressions
        ),
        every=_inline_opt(output.every, functions, diagnostics),
        until=_inline_opt(output.until, functions, diagnostics),
        at_times=tuple(
            _inline(time, functions, diagnostics) for time in output.at_times
        ),
    )


def _inline_metrics(
    metrics: tuple[MetricIR, ...],
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> tuple[MetricIR, ...]:
    return tuple(
        dataclasses.replace(
            metric,
            expression=_inline(metric.expression, functions, diagnostics),
            time=_inline_opt(metric.time, functions, diagnostics),
        )
        for metric in metrics
    )


def _inline_plots(
    plots: tuple[PlotIR, ...],
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> tuple[PlotIR, ...]:
    return tuple(
        dataclasses.replace(
            plot,
            expressions=tuple(
                _inline(expression, functions, diagnostics)
                for expression in plot.expressions
            ),
        )
        for plot in plots
    )


def _map_metric_times(
    schedule: MetricTimesIR, rewrite: Callable[[ExpressionIR], ExpressionIR]
) -> MetricTimesIR:
    if isinstance(schedule, RegularMetricTimesIR):
        return RegularMetricTimesIR(rewrite(schedule.every), rewrite(schedule.until))
    return tuple(rewrite(time) for time in schedule)


def _map_output_schedule(
    schedule: OutputScheduleIR | None, rewrite: Callable[[ExpressionIR], ExpressionIR]
) -> OutputScheduleIR | None:
    if schedule is None:
        return None
    return dataclasses.replace(
        schedule,
        every=None if schedule.every is None else rewrite(schedule.every),
        until=None if schedule.until is None else rewrite(schedule.until),
        times=tuple(rewrite(time) for time in schedule.times),
    )


def _inline_sensitivity_task(
    task: SensitivityTaskIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> SensitivityTaskIR:
    return dataclasses.replace(
        task,
        parameters=tuple(
            dataclasses.replace(
                parameter,
                lower=_inline(parameter.lower, functions, diagnostics),
                upper=_inline(parameter.upper, functions, diagnostics),
            )
            for parameter in task.parameters
        ),
        metric_times=_map_metric_times(
            task.metric_times, lambda time: _inline(time, functions, diagnostics)
        ),
        metrics=_inline_metrics(task.metrics, functions, diagnostics),
        plots=_inline_plots(task.plots, functions, diagnostics),
    )


def _inline_forward_variables(
    variables: tuple[MonteCarloVariableIR, ...],
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> tuple[MonteCarloVariableIR, ...]:
    return tuple(
        dataclasses.replace(
            variable,
            arguments=tuple(
                _inline(argument, functions, diagnostics)
                for argument in variable.arguments
            ),
            named_arguments=MappingProxyType(
                {
                    name: _inline(argument, functions, diagnostics)
                    for name, argument in variable.named_arguments.items()
                }
            ),
        )
        for variable in variables
    )


def _inline_montecarlo_task(
    task: MonteCarloTaskIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> MonteCarloTaskIR:
    return dataclasses.replace(
        task,
        variables=_inline_forward_variables(task.variables, functions, diagnostics),
        metric_times=_map_metric_times(
            task.metric_times, lambda time: _inline(time, functions, diagnostics)
        ),
        metrics=_inline_metrics(task.metrics, functions, diagnostics),
        plots=_inline_plots(task.plots, functions, diagnostics),
    )


def _inline_scenario_task(
    task: ScenarioTaskIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> ScenarioTaskIR:
    return dataclasses.replace(
        task,
        reports=tuple(
            _inline_output(output, functions, diagnostics) for output in task.reports
        ),
        output_schedule=_map_output_schedule(
            task.output_schedule, lambda time: _inline(time, functions, diagnostics)
        ),
        metric_times=_map_metric_times(
            task.metric_times, lambda time: _inline(time, functions, diagnostics)
        ),
        metrics=_inline_metrics(task.metrics, functions, diagnostics),
        plots=_inline_plots(task.plots, functions, diagnostics),
        parameter_overrides=MappingProxyType(
            {
                name: _inline(value, functions, diagnostics)
                for name, value in task.parameter_overrides.items()
            }
        ),
    )


def _inline_estimation_task(
    task: EstimationTaskIR,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> EstimationTaskIR:
    # Integration options use a literal domain schema, not executable model
    # expressions. Validate their context before retaining coordinate names and
    # tolerance constructors unchanged, including for direct IR-builder callers.
    from kinedym.estimation_validation import integration_solver_options

    try:
        integration_solver_options(
            task.integration,
            sampler=task.sampler.name,
        )
    except ValueError as error:
        diagnostics.append(
            Diagnostic(
                code="CHECK086",
                severity=DiagnosticSeverity.ERROR,
                message=str(error),
                span=task.integration.span
                if task.integration is not None
                else task.span,
            )
        )
    return dataclasses.replace(
        task,
        priors=tuple(
            dataclasses.replace(
                prior,
                arguments=tuple(
                    _inline(value, functions, diagnostics) for value in prior.arguments
                ),
                named_arguments=MappingProxyType(
                    {
                        name: _inline(value, functions, diagnostics)
                        for name, value in prior.named_arguments.items()
                    }
                ),
            )
            for prior in task.priors
        ),
        sampler=dataclasses.replace(
            task.sampler,
            arguments=tuple(
                _inline(value, functions, diagnostics)
                for value in task.sampler.arguments
            ),
            options=MappingProxyType(
                {
                    name: _inline(value, functions, diagnostics)
                    for name, value in task.sampler.options.items()
                }
            ),
        ),
        integration=task.integration,
        noise=_inline_noise_model(task.noise, functions, diagnostics),
        noise_proportional=_inline_noise_model(
            task.noise_proportional, functions, diagnostics
        ),
    )


def _inline_noise_model(
    noise: NoiseModelIR | None,
    functions: dict[str, FunctionIR],
    diagnostics: list[Diagnostic],
) -> NoiseModelIR | None:
    if noise is None:
        return None
    return dataclasses.replace(
        noise,
        arguments=tuple(
            _inline(value, functions, diagnostics) for value in noise.arguments
        ),
        named_arguments=MappingProxyType(
            {
                name: _inline(value, functions, diagnostics)
                for name, value in noise.named_arguments.items()
            }
        ),
        value=(
            None
            if noise.value is None
            else _inline(noise.value, functions, diagnostics)
        ),
    )


# Matches exactly what backends/scipy.py's `_eval_expression*` recognize --
# any other name reaching it raises a bare `TypeError` with no source
# location, so a call to anything outside this set (and not a declared
# function) is flagged here instead, at build time, with a span. The math
# builtins (`exp`, `log`, `sqrt`, ...) come from the shared table in
# kinedym.math_builtins so the checker and the backends agree on the set.
_BUILTIN_FUNCTIONS = (
    frozenset({"convert", "max", "min", "select", "piecewise"})
    | MATH_BUILTIN_NAMES
    | FORCING_NAMES
)


def _check_math_builtin_arity(
    expression: FunctionCallIR, diagnostics: list[Diagnostic]
) -> None:
    # Check builtin calls at build time so an invalid argument list has a
    # source span before the runtime sees it.
    if expression.name in {"max", "min", "convert"}:
        if expression.name == "convert":
            valid = conversion_target(expression) is not None
        else:
            valid = bool(expression.arguments) and not expression.named_arguments
        if not valid:
            diagnostics.append(
                Diagnostic(
                    "CHECK052",
                    DiagnosticSeverity.ERROR,
                    f"invalid arguments for builtin '{expression.name}'",
                    expression.span,
                )
            )
        return
    if expression.name in FORCING_NAMES:
        _check_forcing_arguments(expression, diagnostics)
        return
    builtin = MATH_BUILTINS.get(expression.name)
    if builtin is None:
        return
    argument_count = len(expression.arguments)
    if expression.named_arguments:
        diagnostics.append(
            Diagnostic(
                code="CHECK052",
                severity=DiagnosticSeverity.ERROR,
                message=(
                    f"builtin function '{expression.name}' does not take named "
                    "arguments"
                ),
                span=expression.span,
            )
        )
        return
    if argument_count not in builtin.arities:
        expected = " or ".join(str(count) for count in builtin.arities)
        diagnostics.append(
            Diagnostic(
                code="CHECK052",
                severity=DiagnosticSeverity.ERROR,
                message=(
                    f"builtin function '{expression.name}' expects {expected} "
                    f"argument(s), got {argument_count}"
                ),
                span=expression.span,
            )
        )


def _check_forcing_arguments(
    expression: FunctionCallIR, diagnostics: list[Diagnostic]
) -> None:
    name = expression.name
    positional = len(expression.arguments)
    named = set(expression.named_arguments)
    valid = False
    if name == "pulse":
        valid = (
            positional == 1 and "duration" in named and named <= {"start", "duration"}
        )
    elif name == "step":
        valid = positional == 1 and named <= {"start"}
    elif name == PIECEWISE_GATE:
        valid = positional == 1 and "start" in named and named <= {"start", "previous"}
    elif name in {"marker", "impulse"}:
        valid = positional == 1 and named == {"time"}
    elif name == "exponential":
        valid = (
            positional == 1
            and "rate" in named
            and named <= {"start", "rate", "duration"}
        )
    elif name == "transit":
        valid = (
            positional == 1
            and {"rate", "compartments"} <= named
            and named <= {"start", "rate", "compartments", "duration"}
        )
    elif name == "sequence":
        valid = (
            positional > 0
            and not named
            and all(
                isinstance(child, FunctionCallIR) and child.name in FORCING_NAMES
                for child in expression.arguments
            )
        )
    elif name == "repeat":
        valid = (
            positional == 1
            and isinstance(expression.arguments[0], FunctionCallIR)
            and expression.arguments[0].name in FORCING_NAMES
            and "every" in named
            and named <= {"every", "start", "count"}
        )
    if not valid:
        diagnostics.append(
            Diagnostic(
                code="CHECK052",
                severity=DiagnosticSeverity.ERROR,
                message=f"invalid arguments for forcing construct '{name}'",
                span=expression.span,
            )
        )


def _inline_functions(
    expression: ExpressionIR,
    functions: dict[str, FunctionIR],
    call_stack: tuple[str, ...],
    diagnostics: list[Diagnostic],
) -> ExpressionIR:
    if isinstance(expression, UnitAnnotatedIR):
        return dataclasses.replace(
            expression,
            expression=_inline_functions(
                expression.expression, functions, call_stack, diagnostics
            ),
        )
    if isinstance(expression, UnaryOpIR):
        return UnaryOpIR(
            operator=expression.operator,
            operand=_inline_functions(
                expression.operand, functions, call_stack, diagnostics
            ),
            span=expression.span,
        )
    if isinstance(expression, BinaryOpIR):
        return BinaryOpIR(
            operator=expression.operator,
            left=_inline_functions(expression.left, functions, call_stack, diagnostics),
            right=_inline_functions(
                expression.right, functions, call_stack, diagnostics
            ),
            span=expression.span,
        )
    if isinstance(expression, FunctionCallIR):
        arguments = tuple(
            _inline_functions(argument, functions, call_stack, diagnostics)
            for argument in expression.arguments
        )
        named_arguments = {
            key: _inline_functions(argument, functions, call_stack, diagnostics)
            for key, argument in expression.named_arguments.items()
        }
        rewritten = FunctionCallIR(
            name=expression.name,
            arguments=arguments,
            named_arguments=MappingProxyType(named_arguments),
            span=expression.span,
        )
        function = functions.get(expression.name)
        if function is None:
            if expression.name not in _BUILTIN_FUNCTIONS:
                diagnostics.append(
                    Diagnostic(
                        code="CHECK021",
                        severity=DiagnosticSeverity.ERROR,
                        message=f"call to unknown function '{expression.name}'",
                        span=expression.span,
                    )
                )
            else:
                _check_math_builtin_arity(expression, diagnostics)
            return rewritten
        if expression.name in call_stack:
            cycle_path = " -> ".join((*call_stack, expression.name))
            diagnostics.append(
                Diagnostic(
                    code="CHECK019",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"function call cycle detected: {cycle_path}",
                    span=expression.span,
                )
            )
            return rewritten
        binding = _bind_function_arguments(function, arguments, named_arguments)
        if isinstance(binding, str):
            diagnostics.append(
                Diagnostic(
                    code="CHECK020",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"call to function '{expression.name}' {binding}",
                    span=expression.span,
                )
            )
            return rewritten
        substituted = substitute_names(function.expression, binding)
        return _inline_functions(
            substituted, functions, (*call_stack, expression.name), diagnostics
        )
    return expression


def _bind_function_arguments(
    function: FunctionIR,
    arguments: tuple[ExpressionIR, ...],
    named_arguments: dict[str, ExpressionIR],
) -> dict[str, ExpressionIR] | str:
    if len(arguments) > len(function.parameters):
        return (
            f"expects at most {len(function.parameters)} positional argument(s), "
            f"got {len(arguments)}"
        )
    binding: dict[str, ExpressionIR] = dict(
        zip(function.parameters, arguments, strict=False)
    )
    positional_names = set(function.parameters[: len(arguments)])
    for parameter_name, value in named_arguments.items():
        if parameter_name not in function.parameters:
            return f"has no parameter '{parameter_name}'"
        if parameter_name in positional_names:
            return f"parameter '{parameter_name}' given both positionally and by name"
        binding[parameter_name] = value
    missing = [
        parameter for parameter in function.parameters if parameter not in binding
    ]
    if missing:
        return f"is missing argument(s): {', '.join(missing)}"
    return binding


def _build_model_ir(
    model: BlockNode, diagnostics: list[Diagnostic], unit_system: UnitSystem
) -> ModelIR:
    parameter_blocks: list[BlockNode] = []
    derived_blocks: list[BlockNode] = []
    dynamics_blocks: list[BlockNode] = []
    events_blocks: list[BlockNode] = []
    discrete_blocks: list[BlockNode] = []
    outputs_blocks: list[BlockNode] = []
    root_event_blocks: list[BlockNode] = []
    compartment_blocks: list[BlockNode] = []

    for block in model.body:
        if not isinstance(block, BlockNode):
            continue
        match block.kind:
            case "parameters":
                parameter_blocks.append(block)
            case "derived":
                derived_blocks.append(block)
            case "dynamics":
                dynamics_blocks.append(block)
            case "events":
                events_blocks.append(block)
            case "discrete":
                discrete_blocks.append(block)
            case "outputs":
                outputs_blocks.append(block)
            case "root_events":
                root_event_blocks.append(block)
            case "compartments":
                compartment_blocks.append(block)

    compartments = [
        compartment
        for block in compartment_blocks
        for compartment in _build_compartments(block, diagnostics)
    ]
    raw_parameters = [
        *(
            parameter
            for block in parameter_blocks
            for parameter in _build_parameters(block, diagnostics)
        ),
        *_synthesized_volume_parameters(compartments),
    ]
    parameters = _order_by_dependency(
        raw_parameters, diagnostics, label="parameter", code="CHECK006"
    )

    explicit_states: list[StateIR] = []
    dynamics_statements: list[StatementNode] = []
    for block in dynamics_blocks:
        for item in block.body:
            if isinstance(item, BlockNode):
                continue
            statement = item
            state = _build_state(statement, diagnostics)
            if state is not None:
                explicit_states.append(state)
                continue
            dynamics_statements.append(statement)

    events = [
        event for block in events_blocks for event in _build_events(block, diagnostics)
    ]
    balances = _BalanceBuilder()
    compartment_states = [
        state
        for block in compartment_blocks
        for state in _build_compartment_states(block, diagnostics)
    ]
    states = [*compartment_states, *explicit_states]
    _build_equations(balances, dynamics_statements, diagnostics)
    equations = balances.build()

    raw_derived = [
        *(
            derived
            for block in derived_blocks
            for derived in _build_derived_values(block, diagnostics)
        ),
        *_synthesized_concentration_values(compartments, states),
    ]
    derived_values = _order_by_dependency(
        raw_derived, diagnostics, label="derived value", code="CHECK006"
    )

    outputs = [
        output
        for block in outputs_blocks
        for output in _build_outputs(block, diagnostics)
    ]
    discrete_system = (
        _build_discrete_system(discrete_blocks[0], diagnostics)
        if discrete_blocks
        else None
    )
    root_events = tuple(
        event
        for block in root_event_blocks
        for item in block.body
        if isinstance(item, BlockNode)
        and (event := _build_root_event(item, diagnostics))
    )

    # Note: convert(...) scale-factor resolution is deliberately NOT done
    # here. It must run after function-call inlining (see build_program_ir),
    # since DimensionChecker can't infer the dimension of an un-inlined call
    # to a user-declared function -- resolving it this early would silently
    # leave convert(...) as an unscaled identity whenever its argument
    # contained a function call.
    return ModelIR(
        name=model.name or "",
        time_unit=_model_time_unit_text(model),
        parameters=tuple(parameters),
        derived_values=tuple(derived_values),
        states=tuple(states),
        compartments=tuple(compartments),
        equations=tuple(equations),
        events=tuple(events),
        outputs=tuple(outputs),
        discrete_system=discrete_system,
        root_events=root_events,
        span=model.span,
    )


def _model_time_unit_text(model: BlockNode) -> str:
    for item in model.body:
        if (
            isinstance(item, StatementNode)
            and len(item.tokens) >= 3
            and item.tokens[0].text == "time_unit"
            and item.tokens[1].text == "="
        ):
            return first_unit_text(item) or "h"
    return "h"


def _build_discrete_system(
    block: BlockNode, diagnostics: list[Diagnostic]
) -> DiscreteSystemIR | None:
    every = _parse_property_expression(
        _property_statements(block).get("every"), diagnostics
    )
    if every is None:
        return None
    updates: list[DiscreteUpdateIR] = []
    for item in block.body:
        if not isinstance(item, StatementNode):
            continue
        tokens = tuple(token for token in item.tokens if token.text.strip())
        if len(tokens) < 4 or tokens[0].text != "next" or tokens[2].text != "=":
            continue
        result = parse_expression(tokens[3:])
        diagnostics.extend(result.diagnostics)
        if result.value is not None:
            updates.append(
                DiscreteUpdateIR(tokens[1].text, result.value, span=item.span)
            )
    return DiscreteSystemIR(every=every, updates=tuple(updates), span=block.span)


def _build_root_event(
    block: BlockNode, diagnostics: list[Diagnostic]
) -> RootEventIR | None:
    properties = _property_statements(block)
    condition = _parse_property_expression(properties.get("condition"), diagnostics)
    if condition is None:
        return None
    direction_text = _parse_property_target(properties.get("direction")) or "any"
    try:
        direction = RootDirection(direction_text)
    except ValueError:
        direction = RootDirection.ANY
    terminal = _parse_property_target(properties.get("terminal")) == "true"
    resets: list[StateResetIR] = []
    for item in block.body:
        if not isinstance(item, BlockNode):
            continue
        target = root_reset_target(item)
        if target is None:
            continue
        reset_properties = _property_statements(item)
        value = _parse_property_expression(reset_properties.get("value"), diagnostics)
        if value is None:
            continue
        resets.append(
            StateResetIR(
                target=target,
                operation=(
                    EventOperation.REPLACE
                    if reset_properties.get("operation") is None
                    else _parse_event_operation(reset_properties.get("operation"))
                ),
                value=value,
                span=item.span,
            )
        )
    return RootEventIR(
        name=block.name or "",
        condition=condition,
        direction=direction,
        terminal=terminal,
        resets=tuple(resets),
        span=block.span,
    )


# -- Unit normalization ------------------------------------------------------
# Backends execute plain numeric arithmetic. Normalize compatible operands,
# declared results, schedules, and generated dynamics while unit metadata is
# still available. Explicit convert(...) follows the same lowering path;
# unresolved explicit conversions are reported by build_program_ir.


def _resolve_conversions(
    model: ModelIR, environment: dict[str, Unit], unit_system: UnitSystem
) -> ModelIR:
    time_unit = unit_system.parse(model.time_unit)
    # Populate units for synthesized compartment volumes and amount states
    # before lowering equations and occurrences.
    for parameter in model.parameters:
        if parameter.name not in environment:
            inferred = _expression_unit(parameter.expression, environment, unit_system)
            if inferred is not None:
                environment[parameter.name] = inferred
    for state in model.states:
        if state.name not in environment and state.unit is not None:
            environment[state.name] = unit_system.parse(state.unit)
    for state in model.states:
        if state.name not in environment and state.compartment is not None:
            target = environment.get(state.compartment) or environment.get(
                f"{state.compartment}.amount"
            )
            if target is not None:
                environment[state.name] = target
    for derived in model.derived_values:
        if derived.name not in environment:
            inferred = _expression_unit(derived.expression, environment, unit_system)
            if inferred is not None:
                environment[derived.name] = inferred

    def rw(expression: ExpressionIR, target_unit: Unit | None = None) -> ExpressionIR:
        return _rewrite_convert_calls(
            expression, environment, unit_system, target_unit=target_unit
        )

    def rw_opt(expression: ExpressionIR | None) -> ExpressionIR | None:
        return None if expression is None else rw(expression)

    parameters = tuple(
        dataclasses.replace(
            parameter,
            expression=rw(parameter.expression, environment.get(parameter.name)),
            unit=(
                environment[parameter.name].canonical
                if parameter.name in environment
                else parameter.unit
            ),
        )
        for parameter in model.parameters
    )
    derived_values = tuple(
        dataclasses.replace(
            derived,
            expression=rw(derived.expression, environment.get(derived.name)),
            inferred_unit=(
                environment[derived.name].canonical
                if derived.name in environment
                else derived.inferred_unit
            ),
        )
        for derived in model.derived_values
    )
    states = tuple(
        dataclasses.replace(
            state,
            initial=rw(state.initial, environment.get(state.name)),
            unit=(
                environment[state.name].canonical
                if state.name in environment
                else state.unit
            ),
        )
        for state in model.states
    )
    compartments = tuple(
        dataclasses.replace(
            compartment,
            volume=(
                None
                if compartment.volume is None
                else rw(
                    compartment.volume,
                    environment.get(f"{compartment.name}.volume"),
                )
            ),
        )
        for compartment in model.compartments
    )
    events = tuple(
        dataclasses.replace(
            event,
            value=(
                rw_opt(event.value)
                if _event_target_unit(event, environment, unit_system) is None
                else (
                    None
                    if event.value is None
                    else rw(
                        event.value,
                        (
                            unit_system.parse("unitless")
                            if event.operation is EventOperation.MULTIPLY
                            else _event_target_unit(event, environment, unit_system)
                        ),
                    )
                )
            ),
            time=None if event.time is None else rw(event.time, time_unit),
            start=None if event.start is None else rw(event.start, time_unit),
            interval=(
                None if event.interval is None else rw(event.interval, time_unit)
            ),
            until=None if event.until is None else rw(event.until, time_unit),
            input_schedule=_resolve_input_schedule_conversions(
                event.input_schedule,
                time_unit,
                _event_target_unit(event, environment, unit_system),
                rw,
            ),
        )
        for event in model.events
    )
    equations = tuple(
        dataclasses.replace(
            equation,
            terms=tuple(
                rw(
                    term,
                    (
                        unit_system.divide(environment[equation.target], time_unit)
                        if equation.target in environment
                        else None
                    ),
                )
                for term in equation.terms
            ),
        )
        for equation in model.equations
    )

    def lower_output(output: OutputIR) -> OutputIR:
        # Infer from the authored expression before conversion lowering
        # replaces unit conversions with numeric scale and offset operations.
        unit = (
            _expression_unit(output.expressions[0], environment, unit_system)
            if output.unit is None and len(output.expressions) == 1
            else None
        )
        return dataclasses.replace(
            output,
            expressions=tuple(rw(expression) for expression in output.expressions),
            unit=output.unit if unit is None else unit.canonical,
        )

    outputs = tuple(lower_output(output) for output in model.outputs)
    return dataclasses.replace(
        model,
        parameters=parameters,
        derived_values=derived_values,
        states=states,
        compartments=compartments,
        events=events,
        equations=equations,
        outputs=outputs,
        discrete_system=(
            None
            if model.discrete_system is None
            else dataclasses.replace(
                model.discrete_system,
                every=rw(model.discrete_system.every, time_unit),
                updates=tuple(
                    dataclasses.replace(
                        update,
                        expression=rw(
                            update.expression, environment.get(update.target)
                        ),
                    )
                    for update in model.discrete_system.updates
                ),
            )
        ),
        root_events=tuple(
            dataclasses.replace(
                event,
                condition=rw(event.condition),
                resets=tuple(
                    dataclasses.replace(
                        reset,
                        value=rw(
                            reset.value,
                            (
                                unit_system.parse("unitless")
                                if reset.operation is EventOperation.MULTIPLY
                                else environment.get(reset.target)
                            ),
                        ),
                    )
                    for reset in event.resets
                ),
            )
            for event in model.root_events
        ),
        units=MappingProxyType(
            {name: unit.canonical for name, unit in environment.items()}
        ),
    )


def _event_target_unit(
    event: EventIR,
    environment: dict[str, Unit],
    unit_system: UnitSystem,
) -> Unit | None:
    del unit_system
    return environment.get(event.target) or environment.get(f"{event.target}.amount")


def _resolve_input_schedule_conversions(
    schedule: InputScheduleIR | None,
    time_unit: Unit,
    amount_unit: Unit | None,
    rewrite: Callable[[ExpressionIR, Unit | None], ExpressionIR],
) -> InputScheduleIR | None:
    if schedule is None:
        return None
    return dataclasses.replace(
        schedule,
        rows=tuple(
            (rewrite(time, time_unit), rewrite(value, amount_unit))
            for time, value in schedule.rows
        ),
    )


def _resolve_forward_readout_names(
    program: ProgramIR,
    model_environments: dict[str, dict[str, Unit]],
    diagnostics: list[Diagnostic],
) -> ProgramIR:
    models = {model.name: model for model in program.models}

    def resolve[
        T: ScenarioTaskIR | SensitivityTaskIR | MonteCarloTaskIR | EnsembleTaskIR
    ](
        task: T,
    ) -> T:
        model = models[task.model]
        aliases = {
            output.name: output.expressions[0]
            for output in model.outputs
            if output.name is not None
        }
        model_names = set(model_environments[model.name])
        model_names.update(state.name for state in model.states)
        model_names.update(parameter.name for parameter in model.parameters)
        model_names.update(derived.name for derived in model.derived_values)

        def expand(expression: ExpressionIR) -> ExpressionIR:
            return resolve_readout_names(expression, aliases, model_names, diagnostics)

        task = dataclasses.replace(
            task,
            metrics=tuple(
                dataclasses.replace(metric, expression=expand(metric.expression))
                for metric in task.metrics
            ),
            plots=_rw_plots(task.plots, expand),
        )
        if isinstance(task, ScenarioTaskIR):
            task = dataclasses.replace(
                task,
                reports=tuple(
                    dataclasses.replace(
                        report,
                        expressions=tuple(
                            expression
                            if isinstance(expression, NameIR)
                            and ".".join(expression.parts) in aliases
                            else expand(expression)
                            for expression in report.expressions
                        ),
                    )
                    for report in task.reports
                ),
            )
        return task

    return dataclasses.replace(
        program,
        scenario_tasks=tuple(map(resolve, program.scenario_tasks)),
        sensitivity_tasks=tuple(map(resolve, program.sensitivity_tasks)),
        montecarlo_tasks=tuple(map(resolve, program.montecarlo_tasks)),
        ensemble_tasks=tuple(map(resolve, program.ensemble_tasks)),
    )


def _resolve_task_conversions(
    program: ProgramIR,
    model_environments: dict[str, dict[str, Unit]],
    unit_system: UnitSystem,
) -> ProgramIR:
    # Estimation arguments keep their authored units. Prior preparation evaluates
    # their static expressions with units; rewriting them here would convert twice.
    # Task expressions are evaluated on unit-stripped floats as well. Resolve
    # them in their model's environment, including its canonical time basis.
    return dataclasses.replace(
        program,
        sensitivity_tasks=tuple(
            _resolve_sensitivity_task_conversions(task, model_environments, unit_system)
            for task in program.sensitivity_tasks
        ),
        montecarlo_tasks=tuple(
            _resolve_montecarlo_task_conversions(task, model_environments, unit_system)
            for task in program.montecarlo_tasks
        ),
        scenario_tasks=tuple(
            _resolve_scenario_task_conversions(
                task,
                model_environments,
                unit_system,
                next(model for model in program.models if model.name == task.model),
            )
            for task in program.scenario_tasks
        ),
        ensemble_tasks=tuple(
            _resolve_ensemble_task_conversions(task, model_environments, unit_system)
            for task in program.ensemble_tasks
        ),
    )


def _rw_metrics(
    metrics: tuple[MetricIR, ...],
    rw: Callable[[ExpressionIR, Unit | None], ExpressionIR],
    environment: dict[str, Unit],
    unit_system: UnitSystem,
) -> tuple[MetricIR, ...]:
    time_unit = environment.get("t")
    resolved: list[MetricIR] = []
    for metric in metrics:
        result_unit, result_scale = _resolve_metric_result_unit(
            metric, environment, unit_system, time_unit
        )
        argument_unit = None
        if metric.time is None and METRIC_FUNCTIONS[metric.function].needs_dose:
            unit = (
                DimensionChecker(environment, unit_system).infer(metric.expression).unit
            )
            argument_unit = None if unit is None else unit.canonical
        resolved.append(
            dataclasses.replace(
                metric,
                expression=rw(metric.expression, None),
                time=None if metric.time is None else rw(metric.time, time_unit),
                resolved_unit=result_unit,
                result_scale=result_scale,
                argument_unit=argument_unit,
            )
        )
    return tuple(resolved)


def _resolve_metric_result_unit(
    metric: MetricIR,
    environment: dict[str, Unit],
    unit_system: UnitSystem,
    time_unit: Unit | None,
) -> tuple[str | None, float]:
    """The unit a metric value is reported in and the factor to reach it.

    Uses the metric's *unresolved* expression so an inserted convert-scale
    constant cannot perturb the inference. Falls back to ``(None, 1.0)`` when
    the natural unit is unknown or the requested target is invalid -- the
    checker has already reported those.
    """
    spec = (
        METRIC_FUNCTIONS[metric.function].result_dimension
        if metric.function in METRIC_FUNCTIONS
        else ""
    )
    if spec == "unknown":
        return None, 1.0
    expression_unit = (
        DimensionChecker(environment, unit_system).infer(metric.expression).unit
    )
    natural = metric_result_unit(
        spec,
        expression_unit,
        time_unit or unit_system.parse("h"),
        unit_system,
    )
    if natural is None:
        return None, 1.0
    if metric.unit is None:
        return natural.canonical, 1.0
    try:
        requested = unit_system.parse(metric.unit)
    except UnitError:
        return natural.canonical, 1.0
    if not unit_system.compatible(natural, requested):
        return natural.canonical, 1.0
    return requested.canonical, unit_system.conversion_factor(natural, requested)


def _rw_plots(
    plots: tuple[PlotIR, ...],
    rw: Callable[[ExpressionIR], ExpressionIR],
) -> tuple[PlotIR, ...]:
    return tuple(
        dataclasses.replace(
            plot,
            expressions=tuple(rw(expression) for expression in plot.expressions),
        )
        for plot in plots
    )


def _resolve_sensitivity_task_conversions(
    task: SensitivityTaskIR,
    model_environments: dict[str, dict[str, Unit]],
    unit_system: UnitSystem,
) -> SensitivityTaskIR:
    environment = model_environments.get(task.model)
    if environment is None:
        return task

    def rw(expression: ExpressionIR, target: Unit | None = None) -> ExpressionIR:
        return _rewrite_convert_calls(
            expression, environment, unit_system, target_unit=target
        )

    return dataclasses.replace(
        task,
        parameters=tuple(
            dataclasses.replace(
                parameter,
                lower=rw(parameter.lower, environment.get(parameter.name)),
                upper=rw(parameter.upper, environment.get(parameter.name)),
            )
            for parameter in task.parameters
        ),
        metric_times=_map_metric_times(
            task.metric_times,
            lambda time: rw(time, environment.get("t")),
        ),
        metrics=_rw_metrics(task.metrics, rw, environment, unit_system),
        plots=_rw_plots(task.plots, lambda expression: rw(expression, None)),
    )


def _resolve_forward_variables(
    variables: tuple[MonteCarloVariableIR, ...],
    environment: dict[str, Unit],
    unit_system: UnitSystem,
) -> tuple[MonteCarloVariableIR, ...]:
    def rw(expression: ExpressionIR, target: Unit | None = None) -> ExpressionIR:
        return _rewrite_convert_calls(
            expression, environment, unit_system, target_unit=target
        )

    return tuple(
        dataclasses.replace(
            variable,
            arguments=tuple(
                rw(
                    argument,
                    distribution_argument_unit(
                        variable.distribution,
                        index,
                        environment.get(variable.parameter),
                        unit_system,
                    ),
                )
                for index, argument in enumerate(variable.arguments)
            ),
            named_arguments=MappingProxyType(
                {
                    name: _rewrite_convert_calls(
                        argument,
                        environment,
                        unit_system,
                        scale_only=name in SCALE_ARGUMENTS,
                        target_unit=distribution_argument_unit(
                            variable.distribution,
                            name,
                            environment.get(variable.parameter),
                            unit_system,
                        ),
                    )
                    for name, argument in variable.named_arguments.items()
                }
            ),
        )
        for variable in variables
    )


def _resolve_montecarlo_task_conversions(
    task: MonteCarloTaskIR,
    model_environments: dict[str, dict[str, Unit]],
    unit_system: UnitSystem,
) -> MonteCarloTaskIR:
    environment = model_environments.get(task.model)
    if environment is None:
        return task

    def rw(expression: ExpressionIR, target: Unit | None = None) -> ExpressionIR:
        return _rewrite_convert_calls(
            expression, environment, unit_system, target_unit=target
        )

    return dataclasses.replace(
        task,
        variables=_resolve_forward_variables(task.variables, environment, unit_system),
        metric_times=_map_metric_times(
            task.metric_times,
            lambda time: rw(time, environment.get("t")),
        ),
        metrics=_rw_metrics(task.metrics, rw, environment, unit_system),
        plots=_rw_plots(task.plots, lambda expression: rw(expression, None)),
    )


def _resolve_scenario_task_conversions(
    task: ScenarioTaskIR,
    model_environments: dict[str, dict[str, Unit]],
    unit_system: UnitSystem,
    model: ModelIR,
) -> ScenarioTaskIR:
    environment = model_environments.get(task.model)
    if environment is None:
        return task

    def rw(expression: ExpressionIR, target: Unit | None = None) -> ExpressionIR:
        return _rewrite_convert_calls(
            expression, environment, unit_system, target_unit=target
        )

    time_unit = unit_system.parse(model.time_unit)
    aliases = {item.name: item for item in model.outputs if item.name is not None}
    checker = DimensionChecker(environment, unit_system)
    reports: list[OutputIR] = []
    for report in task.reports:
        expression = report.expressions[0]
        alias = (
            aliases.get(".".join(expression.parts))
            if isinstance(expression, NameIR)
            else None
        )
        effective = expression if alias is None else alias.expressions[0]
        dimension = checker.infer(effective).unit
        report_unit = dimension.canonical if dimension is not None else None
        reports.append(
            dataclasses.replace(
                report,
                expressions=(rw(effective) if alias is None else effective,),
                unit=report_unit if alias is None else alias.unit,
                every=None if report.every is None else rw(report.every, time_unit),
                until=None if report.until is None else rw(report.until, time_unit),
                at_times=tuple(rw(time, time_unit) for time in report.at_times),
                schedule_unit=model.time_unit,
            )
        )
    return dataclasses.replace(
        task,
        reports=tuple(reports),
        integration_options=MappingProxyType(
            {
                name: rw(expression, time_unit)
                if name in SCENARIO_STEP_OPTIONS
                else expression
                for name, expression in task.integration_options.items()
            }
        ),
        metric_times=_map_metric_times(
            task.metric_times,
            lambda time: rw(time, environment.get("t")),
        ),
        output_schedule=_map_output_schedule(
            task.output_schedule, lambda time: rw(time, time_unit)
        ),
        metrics=_rw_metrics(task.metrics, rw, environment, unit_system),
        plots=_rw_plots(task.plots, lambda expression: rw(expression, None)),
        parameter_overrides=MappingProxyType(
            {
                name: rw(value, environment.get(name))
                for name, value in task.parameter_overrides.items()
            }
        ),
    )


def _resolve_ensemble_task_conversions(
    task: EnsembleTaskIR,
    model_environments: dict[str, dict[str, Unit]],
    unit_system: UnitSystem,
) -> EnsembleTaskIR:
    environment = model_environments.get(task.model)
    if environment is None:
        return task

    def rw(expression: ExpressionIR, target: Unit | None = None) -> ExpressionIR:
        return _rewrite_convert_calls(
            expression, environment, unit_system, target_unit=target
        )

    return dataclasses.replace(
        task,
        variables=_resolve_forward_variables(task.variables, environment, unit_system),
        metric_times=_map_metric_times(
            task.metric_times,
            lambda time: rw(time, environment.get("t")),
        ),
        metrics=_rw_metrics(task.metrics, rw, environment, unit_system),
        plots=_rw_plots(task.plots, lambda expression: rw(expression, None)),
    )


def _rewrite_convert_calls(
    expression: ExpressionIR,
    environment: dict[str, Unit],
    unit_system: UnitSystem,
    *,
    target_unit: Unit | None = None,
    scale_only: bool = False,
) -> ExpressionIR:
    """Lower units, treating distribution spread expressions as differences.

    Scale-only conversion propagates through the expression so inner annotations
    or explicit conversions cannot reintroduce an affine location offset.
    """
    if isinstance(expression, UnitLiteralIR):
        return _convert_expression_to_unit(
            NumberIR(value=1.0, unit=expression.unit, span=expression.span),
            expression,
            target_unit,
            environment,
            unit_system,
            scale_only=scale_only,
        )
    if isinstance(expression, UnitAnnotatedIR):
        try:
            target = unit_system.parse(expression.unit)
        except UnitError:
            return _rewrite_convert_calls(
                expression.expression,
                environment,
                unit_system,
                target_unit=target_unit,
                scale_only=scale_only,
            )
        rewritten = _rewrite_convert_calls(
            expression.expression,
            environment,
            unit_system,
            target_unit=target,
            scale_only=scale_only,
        )
        return _convert_expression_to_unit(
            rewritten,
            expression,
            target_unit,
            environment,
            unit_system,
            scale_only=scale_only,
        )
    if isinstance(expression, NumberIR | StringIR | NameIR):
        return _convert_expression_to_unit(
            expression,
            expression,
            target_unit,
            environment,
            unit_system,
            scale_only=scale_only,
        )
    if isinstance(expression, UnaryOpIR):
        operand = _rewrite_convert_calls(
            expression.operand, environment, unit_system, scale_only=scale_only
        )
        rewritten_unary = dataclasses.replace(expression, operand=operand)
        return _convert_expression_to_unit(
            rewritten_unary,
            expression,
            target_unit,
            environment,
            unit_system,
            scale_only=scale_only,
        )
    if isinstance(expression, BinaryOpIR):
        additive = expression.operator in {
            BinaryOperator.ADD,
            BinaryOperator.SUBTRACT,
        }
        comparable = additive or expression.operator in {
            BinaryOperator.LESS,
            BinaryOperator.LESS_EQUAL,
            BinaryOperator.GREATER,
            BinaryOperator.GREATER_EQUAL,
            BinaryOperator.EQUAL,
            BinaryOperator.NOT_EQUAL,
        }
        common_unit = None
        if comparable:
            common_unit = _expression_unit(expression.left, environment, unit_system)
        normalized_power = (
            expression.operator is BinaryOperator.POWER
            and (unit := _expression_unit(expression.left, environment, unit_system))
            is not None
            and unit_system.compatible(unit, unit_system.parse("unitless"))
        )
        rewritten_binary = dataclasses.replace(
            expression,
            left=_rewrite_convert_calls(
                expression.left,
                environment,
                unit_system,
                target_unit=unit_system.parse("unitless") if normalized_power else None,
                scale_only=scale_only,
            ),
            right=_rewrite_convert_calls(
                expression.right,
                environment,
                unit_system,
                target_unit=(
                    unit_system.parse("unitless") if normalized_power else common_unit
                ),
                scale_only=scale_only,
            ),
        )
        return _convert_expression_to_unit(
            rewritten_binary,
            expression,
            target_unit,
            environment,
            unit_system,
            scale_only=scale_only,
        )
    if isinstance(expression, FunctionCallIR):
        if expression.name == "piecewise":
            schedule = input_schedule_call(expression, expression.span)
            if schedule.ok and schedule.value is not None:
                time_unit = environment.get("t", unit_system.parse("h"))
                output_unit = target_unit or _expression_unit(
                    expression, environment, unit_system
                )
                return _piecewise_rate(
                    tuple(
                        (
                            _rewrite_convert_calls(
                                time, environment, unit_system, target_unit=time_unit
                            ),
                            _rewrite_convert_calls(
                                value,
                                environment,
                                unit_system,
                                target_unit=output_unit,
                                scale_only=scale_only,
                            ),
                        )
                        for time, value in schedule.value.rows
                    ),
                    expression.span,
                )
        if expression.name in FORCING_NAMES:
            return _rewrite_forcing_call(
                expression,
                environment,
                unit_system,
                target_unit=target_unit,
                scale_only=scale_only,
            )
        common_indices: tuple[int, ...] = ()
        output_uses_common_unit = False
        output_lowered_to_target = False
        argument_targets: dict[int, Unit] = {}
        builtin = MATH_BUILTINS.get(expression.name)
        if builtin is not None and builtin.unit_rule is MathUnitRule.DIMENSIONLESS:
            argument_targets.update(
                dict.fromkeys(
                    range(len(expression.arguments)), unit_system.parse("unitless")
                )
            )
        if expression.name in {"max", "min", "atan2", "hypot", "clamp", "mod"}:
            common_indices = tuple(range(len(expression.arguments)))
            output_uses_common_unit = expression.name != "atan2"
        elif expression.name == "select":
            common_indices = (
                *range(1, len(expression.arguments) - 1, 2),
                len(expression.arguments) - 1,
            )
            output_uses_common_unit = True
        common_unit = target_unit if output_uses_common_unit else None
        output_lowered_to_target = common_unit is not None and target_unit is not None
        if common_indices and common_unit is None:
            common_unit = _expression_unit(
                expression.arguments[common_indices[0]], environment, unit_system
            )
        arguments = tuple(
            _rewrite_convert_calls(
                argument,
                environment,
                unit_system,
                target_unit=(
                    argument_targets.get(index)
                    or (common_unit if index in common_indices else None)
                ),
                scale_only=scale_only,
            )
            for index, argument in enumerate(expression.arguments)
        )
        named_arguments = MappingProxyType(
            {
                name: _rewrite_convert_calls(
                    argument, environment, unit_system, scale_only=scale_only
                )
                for name, argument in expression.named_arguments.items()
            }
        )
        rewritten_call = dataclasses.replace(
            expression, arguments=arguments, named_arguments=named_arguments
        )
        if expression.name == "convert" and arguments:
            conversion = _convert_parameters(expression, environment, unit_system)
            if conversion is not None:
                lowered_convert = _apply_conversion(
                    arguments[0],
                    conversion[0],
                    0.0 if scale_only else conversion[1],
                    span=expression.span,
                )
                return _convert_expression_to_unit(
                    lowered_convert,
                    expression,
                    target_unit,
                    environment,
                    unit_system,
                    scale_only=scale_only,
                )
        if output_lowered_to_target:
            return rewritten_call
        return _convert_expression_to_unit(
            rewritten_call,
            expression,
            target_unit,
            environment,
            unit_system,
            scale_only=scale_only,
        )
    return expression


def _rewrite_forcing_call(
    expression: FunctionCallIR,
    environment: dict[str, Unit],
    unit_system: UnitSystem,
    *,
    target_unit: Unit | None,
    scale_only: bool = False,
) -> FunctionCallIR:
    output_unit = target_unit or _expression_unit(expression, environment, unit_system)
    time_unit = environment.get("t", unit_system.parse("h"))
    reciprocal_time = unit_system.divide(unit_system.parse("unitless"), time_unit)
    dimensionless = unit_system.parse("unitless")

    arguments: list[ExpressionIR] = []
    for argument in expression.arguments:
        argument_target = output_unit
        if expression.name in SHAPE_NAMES:
            argument_target = output_unit
        arguments.append(
            _rewrite_convert_calls(
                argument,
                environment,
                unit_system,
                target_unit=argument_target,
                scale_only=scale_only,
            )
        )

    named_targets: dict[str, Unit] = {}
    if expression.name in {
        "pulse",
        "step",
        PIECEWISE_GATE,
        "impulse",
        "marker",
        "exponential",
        "transit",
        "repeat",
    }:
        named_targets.update(
            dict.fromkeys(
                {
                    "pulse": {"start", "duration"},
                    "step": {"start"},
                    PIECEWISE_GATE: {"start", "previous"},
                    "impulse": {"time"},
                    "marker": {"time"},
                    "exponential": {"start", "duration"},
                    "transit": {"start", "duration"},
                    "repeat": {"every", "start"},
                }[expression.name],
                time_unit,
            )
        )
    if expression.name in {"exponential", "transit"}:
        named_targets["rate"] = reciprocal_time
    if expression.name == "transit":
        named_targets["compartments"] = dimensionless
    if expression.name == "repeat":
        named_targets["count"] = dimensionless

    named_arguments = MappingProxyType(
        {
            name: _rewrite_convert_calls(
                argument,
                environment,
                unit_system,
                target_unit=named_targets.get(name),
                scale_only=scale_only,
            )
            for name, argument in expression.named_arguments.items()
        }
    )
    return dataclasses.replace(
        expression, arguments=tuple(arguments), named_arguments=named_arguments
    )


def _expression_unit(
    expression: ExpressionIR,
    environment: dict[str, Unit],
    unit_system: UnitSystem,
) -> Unit | None:
    return DimensionChecker(environment, unit_system).infer(expression).unit


def _convert_expression_to_unit(
    rewritten: ExpressionIR,
    original: ExpressionIR,
    target_unit: Unit | None,
    environment: dict[str, Unit],
    unit_system: UnitSystem,
    *,
    scale_only: bool = False,
) -> ExpressionIR:
    if target_unit is None:
        return rewritten
    source_unit = _expression_unit(original, environment, unit_system)
    if source_unit is None or not unit_system.compatible(source_unit, target_unit):
        return rewritten
    scale, offset = unit_system.conversion_parameters(source_unit, target_unit)
    return _apply_conversion(
        rewritten, scale, 0.0 if scale_only else offset, span=original.span
    )


def _apply_conversion(
    expression: ExpressionIR, scale: float, offset: float, *, span: SourceSpan | None
) -> ExpressionIR:
    converted = expression
    if scale != 1.0:
        converted = BinaryOpIR(
            operator=BinaryOperator.MULTIPLY,
            left=converted,
            right=NumberIR(value=scale, span=span),
            span=span,
        )
    if offset != 0.0:
        converted = BinaryOpIR(
            operator=BinaryOperator.ADD,
            left=converted,
            right=NumberIR(value=offset, span=span),
            span=span,
        )
    return converted


def _convert_parameters(
    call: FunctionCallIR,
    environment: dict[str, Unit],
    unit_system: UnitSystem,
) -> tuple[float, float] | None:
    target = conversion_target(call)
    if target is None:
        return None
    try:
        target_unit = unit_system.parse(target.unit)
    except UnitError:
        return None

    source = DimensionChecker(environment, unit_system).infer(call.arguments[0])
    if source.unit is None:
        return None
    try:
        return unit_system.conversion_parameters(source.unit, target_unit)
    except UnitError:
        return None


class _NamedExpressionIR(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def expression(self) -> ExpressionIR: ...
    @property
    def span(self) -> SourceSpan | None: ...


def _order_by_dependency[NamedExpressionT: _NamedExpressionIR](
    items: list[NamedExpressionT],
    diagnostics: list[Diagnostic],
    *,
    label: str,
    code: str,
) -> list[NamedExpressionT]:
    by_name = {item.name: item for item in items}
    dependency_graph = {
        item.name: {
            dependency
            for dependency in expression_dependencies(item.expression)
            if dependency in by_name
        }
        for item in items
    }
    ordered_names, cycles = topological_sort(dependency_graph)
    for cycle in cycles:
        cycle_path = " -> ".join(cycle.nodes)
        first = by_name.get(cycle.nodes[0])
        diagnostics.append(
            Diagnostic(
                code=code,
                severity=DiagnosticSeverity.ERROR,
                message=f"{label} expression cycle detected: {cycle_path}",
                span=first.span if first is not None else None,
            )
        )
    return [by_name[name] for name in ordered_names if name in by_name]


def _build_parameters(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[ParameterIR, ...]:
    parameters: list[ParameterIR] = []
    for statement in _assignment_statements(block):
        rhs_tokens = assignment_rhs_tokens(statement)
        expression_result = parse_expression(rhs_tokens)
        diagnostics.extend(expression_result.diagnostics)
        if expression_result.value is None:
            continue
        parameters.append(
            ParameterIR(
                name=statement.tokens[0].text,
                expression=expression_result.value,
                unit=assignment_declared_unit(statement),
                span=statement.span,
            )
        )
    return tuple(parameters)


def _build_derived_values(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[DerivedIR, ...]:
    derived_values: list[DerivedIR] = []
    for statement in _assignment_statements(block):
        rhs_tokens = assignment_rhs_tokens(statement)
        expression_result = parse_expression(rhs_tokens)
        diagnostics.extend(expression_result.diagnostics)
        if expression_result.value is None:
            continue
        dependencies = tuple(sorted(expression_dependencies(expression_result.value)))
        derived_values.append(
            DerivedIR(
                name=statement.tokens[0].text,
                expression=expression_result.value,
                dependencies=dependencies,
                span=statement.span,
            )
        )
    return tuple(derived_values)


def _build_outputs(
    block: BlockNode, diagnostics: list[Diagnostic]
) -> tuple[OutputIR, ...]:
    outputs: list[OutputIR] = []
    for item in block.body:
        if not isinstance(item, StatementNode):
            continue
        tokens = tuple(token for token in item.tokens if token.text.strip())
        result = parse_expression(tokens[2:])
        diagnostics.extend(result.diagnostics)
        if result.value is not None:
            outputs.append(
                OutputIR(
                    expressions=(result.value,), name=tokens[0].text, span=item.span
                )
            )
    return tuple(outputs)


def _build_events(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[EventIR, ...]:
    events: list[EventIR] = []
    for item in block.body:
        if not isinstance(item, BlockNode) or item.kind != "event":
            continue
        event = _build_event(item, diagnostics)
        if event is not None:
            events.append(event)
    return tuple(events)


def _build_metric_times(
    block: BlockNode, model_time_unit: str, diagnostics: list[Diagnostic]
) -> MetricTimesIR:
    statement = metric_times_statement(block)
    if statement is None:
        return ()
    result = parse_metric_times(statement, model_time_unit=model_time_unit)
    diagnostics.extend(result.diagnostics)
    schedule = result.value
    if schedule is None:
        return ()
    if schedule.every is not None and schedule.until is not None:
        return RegularMetricTimesIR(schedule.every, schedule.until)
    return schedule.expressions


def _build_sensitivity_task_ir(
    block: BlockNode,
    diagnostics: list[Diagnostic],
    model_times: dict[str, str],
) -> SensitivityTaskIR | None:
    model_name = header_model_name(block)
    if block.name is None or model_name is None:
        return None
    design = read_sensitivity_design(block, diagnostics)
    if design is None:
        return None
    method = design.method
    settings = design.settings
    properties = _property_statements(block)
    samples = _parse_int_property(settings.get(design.sample_count_key))
    seed = _parse_seed_property(settings.get("seed"))
    if seed is None and settings.get("seed") is None:
        seed = 0
    bootstrap = _parse_property_expression(
        properties.get("bootstrap_resamples"), diagnostics
    )
    confidence = _parse_property_expression(
        properties.get("confidence_level"), diagnostics
    )
    defaults = SensitivityUncertaintySettings()
    uncertainty = SensitivityUncertaintySettings(
        bootstrap_resamples=int(bootstrap.value)
        if isinstance(bootstrap, NumberIR)
        else defaults.bootstrap_resamples,
        confidence_level=confidence.value
        if isinstance(confidence, NumberIR)
        else defaults.confidence_level,
    )
    morris = None
    if method is SensitivityMethod.MORRIS and any(
        name in settings
        for name in ("levels", "optimal_trajectories", "local_optimization")
    ):
        morris_defaults = MorrisDesignSettings()
        levels = _parse_int_property(settings.get("levels"))
        local = _parse_property_target(settings.get("local_optimization"))
        morris = MorrisDesignSettings(
            num_levels=levels if levels is not None else morris_defaults.num_levels,
            optimal_trajectories=_parse_int_property(
                settings.get("optimal_trajectories")
            ),
            local_optimization=local == "true"
            if local is not None
            else morris_defaults.local_optimization,
        )
    sobol = None
    if method is SensitivityMethod.SOBOL and "second_order" in settings:
        sobol = SobolDesignSettings(
            _parse_property_target(settings["second_order"]) == "true"
        )
    parameters: list[SensitivityParameterIR] = []
    for item in block.body:
        if isinstance(item, BlockNode) and item.kind == "parameters":
            parameters.extend(_build_sensitivity_parameters(item, diagnostics))
    metrics, plots, export_formats = _build_readout(block, diagnostics)
    if samples is None:
        return None
    groups = read_sensitivity_groups(
        block, tuple(parameter.name for parameter in parameters), diagnostics
    )
    if groups is None:
        return None
    confirmation = read_morris_confirmation(block, diagnostics, method=method)
    replication = (
        read_sobol_replication(block, design, diagnostics)
        if method is SensitivityMethod.SOBOL
        else None
    )
    return SensitivityTaskIR(
        numerical_settings=read_forward_numerics(
            block, model_times[model_name], default_unit_system(), diagnostics
        ),
        metric_times=_build_metric_times(block, model_times[model_name], diagnostics),
        morris_confirmation=confirmation,
        sobol_replicates=replication,
        groups=groups,
        name=block.name,
        model=model_name,
        method=method,
        samples=samples,
        seed=seed,
        seed_authored="seed" in settings,
        parameters=tuple(parameters),
        metrics=metrics,
        plots=plots,
        export_formats=export_formats,
        sobol=sobol,
        morris=morris,
        bootstrap_resamples=uncertainty.bootstrap_resamples,
        confidence_level=uncertainty.confidence_level,
        span=block.span,
    )


def _build_montecarlo_task_ir(
    block: BlockNode,
    diagnostics: list[Diagnostic],
    model_times: dict[str, str],
) -> MonteCarloTaskIR | None:
    model_name = header_model_name(block)
    if block.name is None or model_name is None:
        return None
    properties = _property_statements(block)
    samples = _parse_int_property(properties.get("samples"))
    seed = _parse_seed_property(properties.get("seed"))
    variables: list[MonteCarloVariableIR] = []
    for item in block.body:
        if isinstance(item, BlockNode) and item.kind == "vary":
            variables.extend(_build_montecarlo_variables(item, diagnostics))
    metrics, plots, export_formats = _build_readout(block, diagnostics)
    if samples is None:
        return None
    return MonteCarloTaskIR(
        numerical_settings=read_forward_numerics(
            block, model_times[model_name], default_unit_system(), diagnostics
        ),
        metric_times=_build_metric_times(block, model_times[model_name], diagnostics),
        name=block.name,
        model=model_name,
        samples=samples,
        seed=seed,
        variables=tuple(variables),
        metrics=metrics,
        plots=plots,
        export_formats=export_formats,
        span=block.span,
    )


def _build_ensemble_task_ir(
    block: BlockNode,
    diagnostics: list[Diagnostic],
    model_times: dict[str, str],
) -> EnsembleTaskIR | None:
    model_name = header_model_name(block)
    if block.name is None or model_name is None:
        return None
    properties = _property_statements(block)
    variables = tuple(
        variable
        for item in block.body
        if isinstance(item, BlockNode) and item.kind == "vary"
        for variable in _build_montecarlo_variables(item, diagnostics)
    )
    source = parse_parameter_source(block, diagnostics)
    if source is None:
        return None
    metrics, plots, export_formats = _build_readout(block, diagnostics)
    return EnsembleTaskIR(
        numerical_settings=read_forward_numerics(
            block, model_times[model_name], default_unit_system(), diagnostics
        ),
        metric_times=_build_metric_times(block, model_times[model_name], diagnostics),
        name=block.name,
        model=model_name,
        parameters_path=source.path,
        parameter_columns=tuple(
            ParameterColumnIR(binding.name, binding.column, binding.unit)
            for binding in source.parameters
        ),
        variables=variables,
        seed=_parse_seed_property(properties.get("seed")),
        metrics=metrics,
        plots=plots,
        export_formats=export_formats,
        span=block.span,
    )


def _build_montecarlo_variables(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[MonteCarloVariableIR, ...]:
    variables: list[MonteCarloVariableIR] = []
    for statement in block.body:
        if not isinstance(statement, StatementNode):
            continue
        tokens = tuple(token for token in statement.tokens if token.text.strip())
        tilde = next(
            (i for i, token in enumerate(tokens) if token.kind is TokenKind.TILDE),
            None,
        )
        if tilde is None or tilde == 0:
            continue
        result = parse_expression(tokens[tilde + 1 :])
        diagnostics.extend(result.diagnostics)
        if isinstance(result.value, FunctionCallIR):
            variables.append(
                MonteCarloVariableIR(
                    parameter=tokens[0].text,
                    distribution=result.value.name,
                    arguments=result.value.arguments,
                    named_arguments=result.value.named_arguments,
                    span=statement.span,
                )
            )
    return tuple(variables)


def _build_scenario_task_ir(
    block: BlockNode,
    diagnostics: list[Diagnostic],
    model_times: dict[str, str],
    unit_system: UnitSystem,
) -> ScenarioTaskIR | None:
    model_name = header_model_name(block)
    if block.name is None or model_name is None:
        return None
    metrics, plots, export_formats = _build_readout(block, diagnostics)
    reports = parse_scenario_reports(block, model_times[model_name])
    diagnostics.extend(reports.diagnostics)
    output_schedule = parse_model_output_schedule(block, model_times[model_name])
    diagnostics.extend(output_schedule.diagnostics)
    overrides: dict[str, ExpressionIR] = {}
    override_block = next(
        (
            child
            for child in block.body
            if isinstance(child, BlockNode) and child.kind == "overrides"
        ),
        None,
    )
    if override_block is not None:
        for statement in override_block.body:
            if not isinstance(statement, StatementNode):
                continue
            assignment = parse_named_assignment(statement)
            if assignment is None:
                continue
            name, tokens = assignment
            result = parse_expression(tokens)
            diagnostics.extend(result.diagnostics)
            if result.value is not None:
                overrides[name] = result.value
    integration = read_scenario_integration(block, diagnostics)
    return ScenarioTaskIR(
        numerical_settings=read_metric_grid(
            block, model_times[model_name], unit_system, diagnostics
        ),
        metric_times=_build_metric_times(block, model_times[model_name], diagnostics),
        name=block.name,
        model=model_name,
        metrics=metrics,
        plots=plots,
        export_formats=export_formats,
        parameter_overrides=MappingProxyType(overrides),
        integration_options=(
            MappingProxyType({}) if integration is None else integration.named_arguments
        ),
        integration_backend=(
            "lsoda" if integration is not None and integration.name == "lsoda" else None
        ),
        span=block.span,
        reports=reports.value or (),
        output_schedule=output_schedule.value,
    )


def _build_estimation_task_ir(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> EstimationTaskIR | None:
    model_name = header_model_name(block)
    if block.name is None or model_name is None:
        return None
    properties = _property_statements(block)
    sampler_call = parse_call_statement(
        properties.get("sampler"),
        diagnostics,
    )
    if not isinstance(sampler_call, FunctionCallIR):
        return None
    data_block = _first_child_block(block, "data")
    if data_block is None:
        return None
    sources = _build_estimation_sources(data_block)
    priors: list[PriorIR] = []
    prior_block = _first_child_block(block, "priors")
    if prior_block is not None:
        for prior_statement in prior_block.body:
            if not isinstance(prior_statement, StatementNode):
                continue
            tokens = tuple(
                token for token in prior_statement.tokens if token.text.strip()
            )
            tilde = next(
                (i for i, token in enumerate(tokens) if token.kind is TokenKind.TILDE),
                None,
            )
            if tilde is None or tilde == 0:
                continue
            result = parse_expression(tokens[tilde + 1 :])
            diagnostics.extend(result.diagnostics)
            if isinstance(result.value, FunctionCallIR):
                priors.append(
                    PriorIR(
                        tokens[0].text,
                        result.value.name,
                        result.value.arguments,
                        result.value.named_arguments,
                        prior_statement.span,
                    )
                )
    hierarchy = None
    hierarchy_statement: StatementNode | None = None
    for item in block.body:
        if (
            isinstance(item, StatementNode)
            and item.tokens
            and item.tokens[0].text == "hierarchical"
        ):
            hierarchy_statement = item
            break
    if hierarchy_statement is not None:
        words = [
            token.text for token in hierarchy_statement.tokens if token.text.strip()
        ]
        if len(words) >= 3 and words[1] == "over":
            hierarchy = words[2]
    hierarchical_block = _first_child_block(block, "hierarchical")
    hierarchical_spec = (
        _build_hierarchical_spec(hierarchical_block, diagnostics)
        if hierarchical_block is not None
        else None
    )
    hierarchy_coordinates = _build_hierarchy_coordinates(
        _first_child_block(block, "coordinates")
    )
    covariates = _build_covariates(_first_child_block(block, "covariates"), diagnostics)
    noise = _build_noise_model(block, diagnostics)
    noise_proportional = _build_noise_model(block, diagnostics, "noise_proportional")
    error_model = _build_error_model(block, diagnostics)
    integration_call = parse_call_statement(properties.get("integration"), diagnostics)
    return EstimationTaskIR(
        name=block.name,
        model=model_name,
        data=EstimationDataIR(
            sources=sources,
            span=block.span,
        ),
        priors=tuple(priors),
        latent_parameters=_build_latent_parameters(block),
        hierarchy_coordinates=hierarchy_coordinates,
        sampler=SamplerIR(
            sampler_call.name.lower(),
            sampler_call.arguments,
            sampler_call.named_arguments,
            sampler_call.span,
        ),
        hierarchy=hierarchy,
        hierarchical_spec=hierarchical_spec,
        covariates=covariates,
        noise=noise,
        noise_proportional=noise_proportional,
        error_model=error_model,
        span=block.span,
        integration=(
            EstimationIntegrationIR(
                backend=integration_call.name.lower(),
                arguments=integration_call.arguments,
                options=integration_call.named_arguments,
                span=integration_call.span,
            )
            if isinstance(integration_call, FunctionCallIR)
            else None
        ),
    )


def _build_hierarchy_coordinates(
    block: BlockNode | None,
) -> tuple[HierarchyCoordinateIR, ...]:
    """Lower ``coordinates { }``; the checker reports every invalid entry."""
    from kinedym.parser.hierarchy_coordinates import parse_coordinate_entry

    if block is None:
        return ()
    entries: list[HierarchyCoordinateIR] = []
    for item in block.body:
        if isinstance(item, StatementNode):
            try:
                entries.append(parse_coordinate_entry(item))
            except ValueError:
                continue
    return tuple(entries)


def _build_error_model(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> ErrorModelIR | None:
    """Lower an optional ``error = <kind>`` / ``error = binomial(trials =
    "col")`` statement into an ErrorModelIR. Absent ``error`` returns
    ``None`` (the default additive-Normal likelihood)."""
    from kinedym.parser.error_model import parse_error_declaration

    for item in likelihood_statements(block):
        declaration = parse_error_declaration(item)
        if declaration is None:
            continue
        name = declaration.name
        trials = declaration.trials_column
        if name is None:
            return None
        try:
            kind = ErrorModelKind(name.lower())
        except ValueError:
            return None
        return ErrorModelIR(kind=kind, trials_column=trials, span=item.span)
    return None


def _build_latent_parameters(block: BlockNode) -> tuple[LatentParameterIR, ...]:
    from kinedym.parser.latent import parse_latent_declaration

    latent = _first_child_block(block, "latent")
    if latent is None:
        return ()
    # The checker already validated the shared declaration grammar and units.
    return tuple(
        parse_latent_declaration(item)
        for item in latent.body
        if isinstance(item, StatementNode)
    )


def _build_noise_model(
    block: BlockNode,
    diagnostics: list[Diagnostic],
    keyword: str = "noise",
) -> NoiseModelIR | None:
    """Lower an optional ``<keyword>`` statement into a NoiseModelIR.

    ``noise ~ <dist>(...)`` overrides the default sigma prior; ``noise =
    <value>`` fixes sigma to a constant. Absent ``noise`` returns ``None``,
    meaning the engine estimates sigma with its default prior.
    """
    for item in likelihood_statements(block):
        declaration = parse_noise_declaration(item, keyword=keyword)
        if declaration is None:
            continue
        if declaration.distribution is not None:
            distribution = declaration.distribution
            return NoiseModelIR(
                distribution=distribution.name,
                arguments=distribution.arguments,
                named_arguments=distribution.named_arguments,
                span=item.span,
            )
        if declaration.value is not None:
            return NoiseModelIR(value=declaration.value, span=item.span)
    return None


def _build_estimation_sources(
    data_block: BlockNode,
) -> tuple[EstimationSourceIR, ...]:
    sources: list[EstimationSourceIR] = []
    for item in data_block.body:
        if not isinstance(item, BlockNode):
            continue
        declaration = parse_data_source(item)
        if declaration is None:
            continue
        sources.append(
            EstimationSourceIR(
                declaration.path,
                declaration.time_column,
                tuple(
                    ObservationMappingIR(
                        mapping.name,
                        mapping.column,
                        mapping.unit,
                        mapping.span,
                        (
                            parse_likelihood_override(mapping.likelihood)
                            if mapping.likelihood is not None
                            else None
                        ),
                    )
                    for mapping in declaration.observations
                ),
                tuple(
                    LevelMappingIR(mapping.name, mapping.column, mapping.span)
                    for mapping in declaration.groups
                ),
                declaration.time_unit,
                item.span,
            )
        )
    return tuple(sources)


def _build_covariates(
    covariates_block: BlockNode | None,
    diagnostics: list[Diagnostic],
) -> tuple[CovariateIR, ...]:
    """Lower a ``covariates { }`` block into per-parameter CovariateIRs.

    ``param = "column"`` statements become a column-backed covariate;
    ``param { "label" = <value> ... }`` sub-blocks become a literal
    label -> value table. Malformed entries are dropped here and flagged by
    the checker (``CHECK063``).
    """
    if covariates_block is None:
        return ()
    covariates: list[CovariateIR] = []
    for item in covariates_block.body:
        if isinstance(item, StatementNode):
            tokens = tuple(token for token in item.tokens if token.text.strip())
            if len(tokens) < 3 or tokens[1].kind is not TokenKind.EQUAL:
                continue
            rhs = parse_expression(tokens[2:])
            diagnostics.extend(rhs.diagnostics)
            if isinstance(rhs.value, StringIR):
                covariates.append(
                    CovariateIR(tokens[0].text, column=rhs.value.value, span=item.span)
                )
            continue
        header = tuple(token for token in item.header if token.text.strip())
        if not header:
            continue
        rows: list[tuple[str, ExpressionIR]] = []
        for statement in item.body:
            if not isinstance(statement, StatementNode):
                continue
            stmt_tokens = tuple(
                token for token in statement.tokens if token.text.strip()
            )
            equals = next(
                (
                    i
                    for i, token in enumerate(stmt_tokens)
                    if token.kind is TokenKind.EQUAL
                ),
                None,
            )
            if equals != 1:
                continue
            label_token = stmt_tokens[0]
            label = (
                label_token.text[1:-1]
                if label_token.kind is TokenKind.STRING
                else label_token.text
            )
            value = parse_expression(stmt_tokens[equals + 1 :])
            diagnostics.extend(value.diagnostics)
            if value.value is not None:
                rows.append((label, value.value))
        covariates.append(
            CovariateIR(header[0].text, table=tuple(rows), span=item.span)
        )
    return tuple(covariates)


def _build_hierarchical_spec(
    hierarchical_block: BlockNode,
    diagnostics: list[Diagnostic],
) -> HierarchicalSpecIR | None:
    hierarchy = read_hierarchy(hierarchical_block, diagnostics)
    parameters: list[HierarchicalParameterIR] = []
    for declaration in hierarchy.parameters:
        item = declaration.block
        spine = declaration.levels
        levels: list[HierarchicalLevelIR] = []
        for statement in item.body:
            if not isinstance(statement, StatementNode):
                continue
            tokens = tuple(token for token in statement.tokens if token.text.strip())
            if len(tokens) < 3 or tokens[1].kind is not TokenKind.TILDE:
                continue
            result = parse_expression(tokens[2:])
            diagnostics.extend(result.diagnostics)
            if isinstance(result.value, FunctionCallIR):
                levels.append(
                    HierarchicalLevelIR(
                        level=tokens[0].text,
                        distribution=result.value.name,
                        arguments=result.value.arguments,
                        named_arguments=result.value.named_arguments,
                        span=statement.span,
                        conditional=True,
                    )
                )
        if declaration.infer_spine_from_rows:
            used_levels = {level.level for level in levels}
            spine = tuple(name for name in spine if name in used_levels)
        parameters.append(
            HierarchicalParameterIR(
                parameter=item.header[0].text,
                spine=spine,
                levels=tuple(levels),
                span=item.span,
            )
        )
    if not parameters:
        return None
    return HierarchicalSpecIR(tuple(parameters), hierarchical_block.span)


def _build_metrics(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[MetricIR, ...]:
    """Lower one shared `metrics { }` grammar (any task): either a
    PK-library function call (`name = auc(expr)`) or a point evaluation
    (`name = expr at <time>`)."""
    metrics: list[MetricIR] = []
    for statement in _assignment_statements(block):
        unit = metric_declared_unit(statement)
        parsed = metric_expression_tokens(statement)
        if parsed is not None:
            expression_tokens, time_tokens = parsed
            expression_result = parse_expression(expression_tokens)
            time_result = parse_expression(time_tokens)
            diagnostics.extend(expression_result.diagnostics)
            diagnostics.extend(time_result.diagnostics)
            if expression_result.value is None or time_result.value is None:
                continue
            metrics.append(
                MetricIR(
                    name=statement.tokens[0].text,
                    expression=expression_result.value,
                    time=time_result.value,
                    unit=unit,
                    span=statement.span,
                )
            )
            continue

        expression_result = parse_expression(
            metric_function_tokens(statement) or statement.tokens[2:]
        )
        diagnostics.extend(expression_result.diagnostics)
        expression = expression_result.value
        if (
            not isinstance(expression, FunctionCallIR)
            or len(expression.arguments) != 1
            or expression.named_arguments
        ):
            # The checker (CHECK029) catches this in the normal
            # check-then-build pipeline; emit it here too so a caller that
            # builds without checking first does not get a silently
            # incomplete task.
            diagnostics.append(
                Diagnostic(
                    code="CHECK029",
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        "a metric must be `name = <function>(expression)` or "
                        "`name = expression at <time>`"
                    ),
                    span=statement.span,
                )
            )
            continue
        if expression.name not in METRIC_FUNCTION_NAMES:
            diagnostics.append(
                Diagnostic(
                    code="CHECK030",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"unknown metric function {expression.name!r}",
                    span=expression.span,
                )
            )
            continue
        metrics.append(
            MetricIR(
                name=statement.tokens[0].text,
                expression=expression.arguments[0],
                function=expression.name,
                unit=unit,
                span=statement.span,
            )
        )
    return tuple(metrics)


def _build_readout(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[tuple[MetricIR, ...], tuple[PlotIR, ...], tuple[ExportFormat, ...]]:
    """The shared `metrics { }` / `plots { }` / `export { }` readout of any
    task block."""
    metrics: list[MetricIR] = []
    plots: list[PlotIR] = []
    export_formats: list[ExportFormat] = []
    for item in block.body:
        if not isinstance(item, BlockNode):
            continue
        if item.kind == "metrics":
            metrics.extend(_build_metrics(item, diagnostics))
        elif item.kind == "plots":
            plots.extend(_build_plots(item, diagnostics))
        elif item.kind == "export":
            export_formats.extend(_build_export_formats(item))
    return tuple(metrics), tuple(plots), tuple(export_formats)


def _build_plots(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[PlotIR, ...]:
    plots: list[PlotIR] = []
    for statement in _assignment_statements(block):
        expression_result = parse_expression(statement.tokens[2:])
        diagnostics.extend(expression_result.diagnostics)
        expression = expression_result.value
        if not isinstance(expression, FunctionCallIR):
            continue
        try:
            kind = PlotKind(expression.name)
        except ValueError:
            continue
        plots.append(
            PlotIR(
                name=statement.tokens[0].text,
                kind=kind,
                expressions=expression.arguments,
                span=statement.span,
            )
        )
    return tuple(plots)


def _build_export_formats(block: BlockNode) -> list[ExportFormat]:
    formats: list[ExportFormat] = []
    statement = _property_statements(block).get("formats")
    if statement is None:
        return formats
    for token in statement.tokens[2:]:
        if token.kind is not TokenKind.IDENT:
            continue
        try:
            formats.append(ExportFormat(token.text))
        except ValueError:
            continue
    return formats


def _parse_seed_property(statement: StatementNode | None) -> int | None:
    return parse_forward_seed(statement.tokens[2:]) if statement is not None else None


def _parse_int_property(statement: StatementNode | None) -> int | None:
    if statement is None:
        return None
    tokens = tuple(token for token in statement.tokens[2:] if token.text.strip())
    if len(tokens) != 1 or tokens[0].kind is not TokenKind.NUMBER:
        return None
    value = float(tokens[0].text)
    # A non-finite (`1e999` -> inf) or fractional literal must not silently
    # become an integer here (an OverflowError, or a truncated `2.5` -> `2`);
    # the checker rejects these (CHECK054), so treat them as absent.
    if not math.isfinite(value) or not value.is_integer():
        return None
    return int(value)


def _build_sensitivity_parameters(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[SensitivityParameterIR, ...]:
    parameters: list[SensitivityParameterIR] = []
    for statement in block.body:
        if not isinstance(statement, StatementNode) or len(statement.tokens) < 3:
            continue
        if statement.tokens[1].kind is not TokenKind.EQUAL:
            continue
        bounds = _parse_sensitivity_interval(statement.tokens[2:], diagnostics)
        if bounds is None:
            continue
        parameters.append(
            SensitivityParameterIR(
                name=statement.tokens[0].text,
                distribution="uniform",
                lower=bounds[0],
                upper=bounds[1],
                span=statement.span,
            )
        )
    return tuple(parameters)


def _parse_sensitivity_interval(
    tokens: tuple[Token, ...], diagnostics: list[Diagnostic]
) -> tuple[ExpressionIR, ExpressionIR] | None:
    """Parse the interval form `[lower, upper]` used by sensitivity tasks."""
    bounds = sensitivity_interval_tokens(tokens)
    if bounds is None:
        return None
    lower_result = parse_expression(bounds[0])
    upper_result = parse_expression(bounds[1])
    diagnostics.extend(lower_result.diagnostics)
    diagnostics.extend(upper_result.diagnostics)
    if lower_result.value is None or upper_result.value is None:
        return None
    return lower_result.value, upper_result.value


def _build_input_schedule(
    statement: StatementNode | None,
    diagnostics: list[Diagnostic],
) -> InputScheduleIR | None:
    if statement is None:
        return None
    result = parse_input_schedule(statement)
    diagnostics.extend(result.diagnostics)
    return result.value


def _build_event(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> EventIR | None:
    properties = _property_statements(block)
    target = _parse_property_target(properties.get("target"))
    if target is None:
        return None
    input_schedule = _build_input_schedule(properties.get("input"), diagnostics)
    value = _parse_property_expression(properties.get("value"), diagnostics)
    dose_import_block = _first_child_block(block, "at")
    dose_import = _build_event_dose_import(dose_import_block)
    if value is None and input_schedule is None and dose_import is None:
        return None

    time = _parse_property_expression(properties.get("time"), diagnostics)
    start = _parse_property_expression(properties.get("start"), diagnostics)
    interval, count, until = _parse_repeat(properties.get("repeat"), diagnostics)
    if interval is not None and count is not None:
        schedule_type = EventScheduleType.REPEATED_COUNT
    elif interval is not None and until is not None:
        schedule_type = EventScheduleType.REPEATED_UNTIL
    else:
        schedule_type = EventScheduleType.ONCE

    return EventIR(
        name=block.name or "",
        target=target,
        value=value,
        operation=_parse_event_operation(properties.get("operation")),
        schedule_type=schedule_type,
        time=time,
        start=start,
        interval=interval,
        count=count,
        until=until,
        input_schedule=input_schedule,
        dose_import=dose_import,
        span=block.span,
    )


def _build_event_dose_import(block: BlockNode | None) -> EventDoseImportIR | None:
    """Lower an ``at = import(...) { col_mapping {...} }`` block.

    Only the checker (CHECK093/CHECK094) reports malformed or missing
    ``col_mapping``/column arguments; this stays permissive like the other
    event property builders so the checker can give a precise diagnostic.
    """
    if block is None:
        return None
    declaration = parse_event_dose_import(block)
    if declaration is None:
        return None
    individual = next(
        (
            mapping
            for mapping in declaration.level_mappings
            if mapping.name == "individual"
        ),
        None,
    )
    if individual is None:
        return None
    return EventDoseImportIR(
        path=declaration.path,
        time_column=declaration.time_column,
        value_column=declaration.value_column,
        level_mapping=LevelMappingIR(
            individual.name, individual.column, individual.span
        ),
        span=declaration.span,
    )


def _parse_event_operation(statement: StatementNode | None) -> EventOperation:
    value = _parse_property_target(statement)
    operation = parse_event_operation(value)
    if operation is None:
        # The checker reports the invalid spelling; keep unchecked IR executable.
        return EventOperation.ADD
    return operation


def _build_state(
    statement: StatementNode,
    diagnostics: list[Diagnostic],
) -> StateIR | None:
    parsed = parse_init_statement(statement)
    if parsed is None:
        return None
    name, rhs_tokens = parsed
    expression_result = parse_expression(rhs_tokens)
    diagnostics.extend(expression_result.diagnostics)
    if expression_result.value is None:
        return None
    return StateIR(
        name=name,
        initial=expression_result.value,
        unit=first_unit_text(statement),
        compartment=_state_compartment(name),
        span=statement.span,
    )


# -- Complete balances -------------------------------------------------------


class _BalanceBuilder:
    def __init__(self) -> None:
        self.equations: dict[str, EquationIR] = {}

    def define(
        self,
        target: str,
        term: ExpressionIR,
        span: SourceSpan | None,
        diagnostics: list[Diagnostic],
    ) -> None:
        if target in self.equations:
            diagnostics.append(
                Diagnostic(
                    code="CHECK013",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"duplicate balance for {target!r}; "
                    "write one complete equation using `=`,",
                    span=span,
                )
            )
            return
        self.equations[target] = EquationIR(target=target, terms=(term,), span=span)

    def build(self) -> list[EquationIR]:
        return list(self.equations.values())


def _build_equations(
    balances: _BalanceBuilder,
    dynamics_statements: list[StatementNode],
    diagnostics: list[Diagnostic],
) -> None:
    for statement in dynamics_statements:
        parsed = parse_derivative_statement(statement)
        if parsed is None:
            continue
        target, _, rhs_tokens = parsed
        expression = parse_expression(rhs_tokens)
        diagnostics.extend(expression.diagnostics)
        if expression.value is not None:
            balances.define(target, expression.value, statement.span, diagnostics)


def _piecewise_rate(
    rows: tuple[tuple[ExpressionIR, ExpressionIR], ...], span: SourceSpan | None
) -> FunctionCallIR:
    # Select the latest active row lazily. The gates retain the authored
    # boundaries, including the end of each preceding rate.
    branches: list[ExpressionIR] = []
    for index in range(len(rows) - 1, -1, -1):
        start, value = rows[index]
        named = {"start": start}
        if index:
            named["previous"] = rows[index - 1][0]
        gate = FunctionCallIR(
            PIECEWISE_GATE, (NumberIR(1.0),), MappingProxyType(named), span=start.span
        )
        branches.extend(
            (BinaryOpIR(BinaryOperator.GREATER, gate, NumberIR(0.0)), value)
        )
    return FunctionCallIR("select", (*branches, NumberIR(0.0)), span=span)


def _validate_forcing_boundaries(model: ModelIR, diagnostics: list[Diagnostic]) -> None:
    calls = forcing_calls(model)
    parameters = frozenset(parameter.name for parameter in model.parameters)
    pulse_names = parameters | {
        derived.name for derived in static_schedule_declarations(model, calls)
    }
    for call in calls:
        if call.name != "pulse":
            continue
        for field in ("start", "duration"):
            timing = call.named_arguments.get(field)
            if timing is not None and not is_parameter_expression(timing, pulse_names):
                diagnostics.append(
                    Diagnostic(
                        "CHECK100",
                        DiagnosticSeverity.ERROR,
                        f"pulse {field} must use only static parameters",
                        timing.span or call.span,
                    )
                )
    piecewise = tuple(call for call in calls if call.name == PIECEWISE_GATE)
    if not piecewise:
        return
    from kinedym.expression_eval import eval_expression, parameter_environment

    try:
        env = parameter_environment(model, {})
    except (ArithmeticError, KeyError, TypeError, ValueError):
        # Parameter validation reports an invalid default independently.
        env = {}
    for call in piecewise:
        start = call.named_arguments["start"]
        dynamic = set(expression_dependencies(start)) - parameters
        if dynamic:
            diagnostics.append(
                Diagnostic(
                    "CHECK100",
                    DiagnosticSeverity.ERROR,
                    "piecewise row time must use only static parameters "
                    f"({', '.join(sorted(dynamic))})",
                    start.span or call.span,
                )
            )
            continue
        try:
            piecewise_boundary(call, env, eval_expression)
        except KeyError:
            continue
        except (ArithmeticError, TypeError, ValueError) as error:
            diagnostics.append(
                Diagnostic(
                    "CHECK057",
                    DiagnosticSeverity.ERROR,
                    str(error),
                    start.span or call.span,
                )
            )


def _name(qualified_name: str) -> NameIR:
    return NameIR(parts=tuple(qualified_name.split(".")))


def _divide(left: ExpressionIR, right: ExpressionIR) -> ExpressionIR:
    return BinaryOpIR(operator=BinaryOperator.DIVIDE, left=left, right=right)


# -- Compartments -----------------------------------------------


def _build_compartments(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[CompartmentIR, ...]:
    compartments: list[CompartmentIR] = []
    for item in block.body:
        if not isinstance(item, BlockNode):
            continue
        name = item.kind
        if not name:
            continue
        volume = None
        statement = compartment_volume_statement(item)
        if statement is not None:
            parsed = parse_compartment_volume(statement)
            diagnostics.extend(parsed.diagnostics)
            volume = parsed.value
        compartments.append(CompartmentIR(name=name, volume=volume, span=item.span))
    return tuple(compartments)


def _build_compartment_states(
    block: BlockNode,
    diagnostics: list[Diagnostic],
) -> tuple[StateIR, ...]:
    states: list[StateIR] = []
    for item in block.body:
        if not isinstance(item, BlockNode) or not item.kind:
            continue
        for statement in item.body:
            if not isinstance(statement, StatementNode):
                continue
            parsed = parse_init_statement(statement)
            if parsed is None:
                continue
            name, rhs_tokens = parsed
            if name != "amount":
                diagnostics.append(
                    Diagnostic(
                        "CHECK015",
                        DiagnosticSeverity.ERROR,
                        "compartment-local initialization supports only `init amount`",
                        statement.span,
                    )
                )
                continue
            result = parse_expression(rhs_tokens)
            diagnostics.extend(result.diagnostics)
            if result.value is None:
                continue
            states.append(
                StateIR(
                    name=f"{item.kind}.amount",
                    initial=result.value,
                    unit=first_unit_text(statement),
                    compartment=item.kind,
                    span=statement.span,
                )
            )
    return tuple(states)


def _synthesized_volume_parameters(
    compartments: list[CompartmentIR],
) -> list[ParameterIR]:
    parameters: list[ParameterIR] = []
    for compartment in compartments:
        if compartment.volume is not None:
            parameters.append(
                ParameterIR(
                    name=f"{compartment.name}.volume",
                    expression=compartment.volume,
                    span=compartment.span,
                )
            )
    return parameters


def _synthesized_concentration_values(
    compartments: list[CompartmentIR],
    states: list[StateIR],
) -> list[DerivedIR]:
    state_names = {state.name for state in states}
    derived: list[DerivedIR] = []
    for compartment in compartments:
        amount_name = f"{compartment.name}.amount"
        if amount_name in state_names and compartment.volume is not None:
            derived.append(
                _concentration_derived(
                    f"{compartment.name}.conc",
                    amount_name,
                    f"{compartment.name}.volume",
                )
            )
    return derived


def _concentration_derived(name: str, amount_name: str, volume_name: str) -> DerivedIR:
    expression = _divide(_name(amount_name), _name(volume_name))
    return DerivedIR(
        name=name,
        expression=expression,
        dependencies=(amount_name, volume_name),
    )


def _assignment_statements(block: BlockNode) -> tuple[StatementNode, ...]:
    return tuple(
        item
        for item in block.body
        if isinstance(item, StatementNode)
        and len(item.tokens) >= 3
        and assignment_equals_index(item) is not None
    )


def _property_statements(block: BlockNode) -> dict[str, StatementNode]:
    properties: dict[str, StatementNode] = {}
    for item in block.body:
        if (
            isinstance(item, StatementNode)
            and len(item.tokens) >= 3
            and item.tokens[1].kind is TokenKind.EQUAL
        ):
            properties[item.tokens[0].text] = item
    return properties


def _first_child_block(block: BlockNode, kind: str) -> BlockNode | None:
    for item in block.body:
        if isinstance(item, BlockNode) and item.kind == kind:
            return item
    return None


def _parse_property_expression(
    statement: StatementNode | None,
    diagnostics: list[Diagnostic],
) -> ExpressionIR | None:
    if statement is None:
        return None
    expression_result = parse_expression(statement.tokens[2:])
    diagnostics.extend(expression_result.diagnostics)
    return expression_result.value


def _parse_property_target(statement: StatementNode | None) -> str | None:
    if statement is None:
        return None
    tokens = tuple(token for token in statement.tokens[2:] if token.text.strip())
    if not tokens:
        return None
    return qualified_name(tokens)


def _parse_repeat(
    statement: StatementNode | None,
    diagnostics: list[Diagnostic],
) -> tuple[ExpressionIR | None, int | None, ExpressionIR | None]:
    if statement is None:
        return None, None, None
    tokens = tuple(token for token in statement.tokens[2:] if token.text.strip())
    texts = [token.text for token in tokens]
    if not texts or texts[0] != "every":
        return None, None, None

    stop_words = {"for", "until"}
    interval_end = next(
        (index for index, text in enumerate(texts[1:], start=1) if text in stop_words),
        len(tokens),
    )
    interval_result = parse_expression(tokens[1:interval_end])
    diagnostics.extend(interval_result.diagnostics)
    interval = interval_result.value

    if interval_end >= len(tokens):
        return interval, None, None
    if (
        tokens[interval_end].text == "for"
        and interval_end + 2 < len(tokens)
        and tokens[interval_end + 2].text == "occurrences"
    ):
        count_token = tokens[interval_end + 1]
        if count_token.kind is TokenKind.NUMBER:
            return interval, int(float(count_token.text)), None
    if tokens[interval_end].text == "until":
        until_result = parse_expression(tokens[interval_end + 1 :])
        diagnostics.extend(until_result.diagnostics)
        return interval, None, until_result.value
    return interval, None, None


def _state_compartment(name: str) -> str | None:
    if "." not in name:
        return None
    return name.rsplit(".", maxsplit=1)[0]
