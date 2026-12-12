from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from kinedym.dataclass_identity import OMIT_WHEN_DEFAULT, identity_fields
from kinedym.sensitivity_options import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_CONFIDENCE_LEVEL,
    MorrisDesignSettings,
    MorrisPopulationConfirmationRequest,
    SobolDesignSettings,
)
from kinedym.source import SourceSpan

if TYPE_CHECKING:
    from kinedym.sensitivity_groups import SensitivityGroup


class UnaryOperator(StrEnum):
    PLUS = "+"
    MINUS = "-"
    NOT = "not"


class BinaryOperator(StrEnum):
    ADD = "+"
    SUBTRACT = "-"
    MULTIPLY = "*"
    DIVIDE = "/"
    POWER = "^"
    LESS = "<"
    LESS_EQUAL = "<="
    GREATER = ">"
    GREATER_EQUAL = ">="
    EQUAL = "=="
    NOT_EQUAL = "!="
    AND = "and"
    OR = "or"


class EventScheduleType(StrEnum):
    ONCE = "once"
    REPEATED_COUNT = "repeated_count"
    REPEATED_UNTIL = "repeated_until"


class EventOperation(StrEnum):
    ADD = "Add"
    MULTIPLY = "Multiply"
    REPLACE = "Replace"


class RootDirection(StrEnum):
    ANY = "any"
    RISING = "rising"
    FALLING = "falling"


class SensitivityMethod(StrEnum):
    SOBOL = "sobol"
    MORRIS = "morris"
    FAST = "fast"
    DELTA = "delta"


class PlotKind(StrEnum):
    TIME_SERIES = "time_series"
    FACET_TIME_SERIES = "facet_time_series"
    MONTE_CARLO_INTERVAL = "monte_carlo_interval"
    TRACE = "trace"
    POSTERIOR = "posterior"


class ExportFormat(StrEnum):
    JSON = "json"
    CSV = "csv"
    XLSX = "xlsx"


class ExpressionIR:
    span: SourceSpan | None

    def to_json(self) -> dict[str, object]:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class NumberIR(ExpressionIR):
    value: float
    unit: str | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "number",
            "value": self.value,
            "unit": self.unit,
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class UnitLiteralIR(ExpressionIR):
    unit: str
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "unit_literal",
            "unit": self.unit,
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class UnitAnnotatedIR(ExpressionIR):
    expression: ExpressionIR
    unit: str
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "unit_annotated",
            "expression": self.expression.to_json(),
            "unit": self.unit,
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class StringIR(ExpressionIR):
    value: str
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "string",
            "value": self.value,
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class NameIR(ExpressionIR):
    parts: tuple[str, ...]
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "name",
            "parts": list(self.parts),
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class UnaryOpIR(ExpressionIR):
    operator: UnaryOperator
    operand: ExpressionIR
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "unary_op",
            "operator": self.operator.value,
            "operand": self.operand.to_json(),
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class BinaryOpIR(ExpressionIR):
    operator: BinaryOperator
    left: ExpressionIR
    right: ExpressionIR
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "binary_op",
            "operator": self.operator.value,
            "left": self.left.to_json(),
            "right": self.right.to_json(),
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class FunctionCallIR(ExpressionIR):
    name: str
    arguments: tuple[ExpressionIR, ...] = ()
    # Mapping (a MappingProxyType in practice, at every construction site --
    # see parser/expressions.py and compiler/semantic.py), not a plain
    # dict: every other collection field on this otherwise fully
    # frozen/tuple-based IR hierarchy is immutable, and a caller could
    # mutate a "frozen" FunctionCallIR's arguments in place through a plain
    # dict despite frozen=True.
    named_arguments: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": "function_call",
            "name": self.name,
            "arguments": [argument.to_json() for argument in self.arguments],
            "named_arguments": {
                name: argument.to_json()
                for name, argument in self.named_arguments.items()
            },
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class FunctionIR:
    name: str
    parameters: tuple[str, ...]
    expression: ExpressionIR
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self, expression=self.expression.to_json())


@dataclass(frozen=True, slots=True)
class ParameterIR:
    name: str
    expression: ExpressionIR
    unit: str | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self, expression=self.expression.to_json())


@dataclass(frozen=True, slots=True)
class DerivedIR:
    name: str
    expression: ExpressionIR
    inferred_unit: str | None = None
    dependencies: tuple[str, ...] = ()
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            expression=self.expression.to_json(),
            dependencies=list(self.dependencies),
        )


@dataclass(frozen=True, slots=True)
class StateIR:
    name: str
    initial: ExpressionIR
    unit: str | None = None
    compartment: str | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self, initial=self.initial.to_json())


@dataclass(frozen=True, slots=True)
class CompartmentIR:
    name: str
    volume: ExpressionIR | None = None
    states: tuple[str, ...] = ()
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            volume=None if self.volume is None else self.volume.to_json(),
            states=list(self.states),
        )


@dataclass(frozen=True, slots=True)
class InputScheduleIR:
    #: `(time, value)` pairs, in source order.
    rows: tuple[tuple[ExpressionIR, ExpressionIR], ...]
    #: Authored column defaults retained as provenance. Lowered rows already use
    #: consumer units; these declarations must not trigger another conversion.
    time_unit: str | None = None
    value_unit: str | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "rows": [[time.to_json(), value.to_json()] for time, value in self.rows],
            "time_unit": self.time_unit,
            "value_unit": self.value_unit,
            "span": None if self.span is None else self.span.to_json(),
        }


@dataclass(frozen=True, slots=True)
class EventDoseImportIR:
    """A ``at = import(...)`` block: a ragged per-individual dose table.

    Unlike ``value``/``input_schedule``, this event's (time, value) pairs are
    not expressions evaluated once per group -- they are read directly from a
    CSV with a variable number of rows per individual (a different dose
    count per subject is exactly the point), keyed by ``level_mapping``.
    Mutually exclusive with `value`/`interval`/`until`/`input_schedule`.
    """

    path: str
    time_column: str
    value_column: str
    level_mapping: LevelMappingIR
    time_unit: str | None = None
    value_unit: str | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self, level_mapping=self.level_mapping.to_json())


@dataclass(frozen=True, slots=True)
class EventIR:
    name: str
    target: str
    value: ExpressionIR | None = None
    operation: EventOperation = EventOperation.ADD
    schedule_type: EventScheduleType = EventScheduleType.ONCE
    time: ExpressionIR | None = None
    start: ExpressionIR | None = None
    interval: ExpressionIR | None = None
    count: int | None = None
    until: ExpressionIR | None = None
    #: Inline times and jump values supplied with `at = (...)`.
    input_schedule: InputScheduleIR | None = None
    #: Set when the event uses `at = import(...)`: a ragged,
    #: per-individual, data-driven dose table instead of an expression-based
    #: schedule. Mutually exclusive with `value`/`input_schedule`.
    dose_import: EventDoseImportIR | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            value=None if self.value is None else self.value.to_json(),
            operation=self.operation.value,
            schedule_type=self.schedule_type.value,
            time=None if self.time is None else self.time.to_json(),
            start=None if self.start is None else self.start.to_json(),
            interval=None if self.interval is None else self.interval.to_json(),
            until=None if self.until is None else self.until.to_json(),
            input_schedule=(
                None if self.input_schedule is None else self.input_schedule.to_json()
            ),
            dose_import=(
                None if self.dose_import is None else self.dose_import.to_json()
            ),
        )


@dataclass(frozen=True, slots=True)
class EquationIR:
    target: str
    terms: tuple[ExpressionIR, ...]
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self, terms=[term.to_json() for term in self.terms])


@dataclass(frozen=True, slots=True)
class DiscreteUpdateIR:
    target: str
    expression: ExpressionIR
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self, expression=self.expression.to_json())


@dataclass(frozen=True, slots=True)
class DiscreteSystemIR:
    every: ExpressionIR
    updates: tuple[DiscreteUpdateIR, ...]
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            every=self.every.to_json(),
            updates=[update.to_json() for update in self.updates],
        )


@dataclass(frozen=True, slots=True)
class StateResetIR:
    target: str
    operation: EventOperation
    value: ExpressionIR
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self, operation=self.operation.value, value=self.value.to_json()
        )


@dataclass(frozen=True, slots=True)
class RootEventIR:
    name: str
    condition: ExpressionIR
    direction: RootDirection = RootDirection.ANY
    terminal: bool = False
    resets: tuple[StateResetIR, ...] = ()
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            condition=self.condition.to_json(),
            direction=self.direction.value,
            terminal=self.terminal,
            resets=[reset.to_json() for reset in self.resets],
        )


@dataclass(frozen=True, slots=True)
class OutputIR:
    """A named output with an optional interval, count, or explicit report grid."""

    expressions: tuple[ExpressionIR, ...]
    name: str | None = None
    unit: str | None = None
    every: ExpressionIR | None = None
    until: ExpressionIR | None = None
    at_times: tuple[ExpressionIR, ...] = ()
    span: SourceSpan | None = None
    # Source/default unit of a shared time collection. at_times itself is
    # normalized to ModelIR.time_unit by semantic lowering, not to this unit.
    schedule_unit: str | None = None
    points: int | None = field(default=None, metadata=OMIT_WHEN_DEFAULT)

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            expressions=[expression.to_json() for expression in self.expressions],
            name=self.name,
            unit=self.unit,
            every=None if self.every is None else self.every.to_json(),
            until=None if self.until is None else self.until.to_json(),
            at_times=[time.to_json() for time in self.at_times],
        )


@dataclass(frozen=True, slots=True)
class TaskIR:
    name: str
    kind: str
    model: str
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self)


@dataclass(frozen=True, slots=True)
class MetricIR:
    """One `name = <metric>` entry in a `metrics { }` block, in any task.

    A whole-curve summary names a function from the PK-metric library
    (`kinedym.pk_metrics.METRIC_FUNCTIONS` -- `auc`, `cmax`, `half_life`, ...)
    in `function` and carries only `expression`. A point evaluation
    (`name = <expression> at <time>`) leaves `function` empty and carries
    `time`.

    `unit` is the optional `name [unit] = <metric>` target: the checker
    verifies it is dimensionally compatible with the metric's natural result
    dimension, and the metric value is converted into it before it reaches
    a result object.
    """

    name: str
    expression: ExpressionIR
    function: str = ""
    time: ExpressionIR | None = None
    #: The `name [unit] = ...` target, as written, before build resolution.
    unit: str | None = None
    #: Build-resolved: the unit the reported value is in (the requested target,
    #: or the metric's natural unit when none was given), and the factor to
    #: multiply the raw value by to reach it. Filled by task-conversion
    #: resolution; ``None`` / ``1.0`` when the unit could not be resolved.
    resolved_unit: str | None = None
    result_scale: float = 1.0
    span: SourceSpan | None = None
    argument_unit: str | None = field(default=None, metadata=OMIT_WHEN_DEFAULT)

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            expression=self.expression.to_json(),
            time=None if self.time is None else self.time.to_json(),
        )


@dataclass(frozen=True, slots=True)
class PlotIR:
    name: str
    kind: PlotKind
    expressions: tuple[ExpressionIR, ...]
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            expressions=[expression.to_json() for expression in self.expressions],
        )


@dataclass(frozen=True, slots=True)
class RegularMetricTimesIR:
    """Evenly spaced refinement points with a declared analysis endpoint."""

    every: ExpressionIR
    until: ExpressionIR

    @property
    def expressions(self) -> tuple[ExpressionIR, ExpressionIR]:
        return self.every, self.until

    def to_json(self) -> dict[str, object]:
        return _node_json(self)


type MetricTimesIR = tuple[ExpressionIR, ...] | RegularMetricTimesIR


@dataclass(frozen=True, slots=True)
class OutputScheduleIR:
    """One schedule for the model's default outputs or a named report."""

    every: ExpressionIR | None = None
    until: ExpressionIR | None = None
    times: tuple[ExpressionIR, ...] = ()
    time_unit: str | None = None
    points: int | None = None
    span: SourceSpan | None = None

    @property
    def expressions(self) -> tuple[ExpressionIR, ...]:
        return tuple(
            expression
            for expression in (self.every, self.until, *self.times)
            if expression is not None
        )

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            every=None if self.every is None else self.every.to_json(),
            until=None if self.until is None else self.until.to_json(),
            times=[time.to_json() for time in self.times],
        )


@dataclass(frozen=True, slots=True)
class ScenarioTaskIR:
    name: str
    model: str
    metrics: tuple[MetricIR, ...] = ()
    plots: tuple[PlotIR, ...] = ()
    export_formats: tuple[ExportFormat, ...] = ()
    parameter_overrides: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    integration_options: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    span: SourceSpan | None = None
    reports: tuple[OutputIR, ...] = ()
    metric_times: MetricTimesIR = field(default=(), metadata=OMIT_WHEN_DEFAULT)
    output_schedule: OutputScheduleIR | None = field(
        default=None, metadata=OMIT_WHEN_DEFAULT
    )
    numerical_settings: tuple[ForwardNumericalSettingIR, ...] = field(
        default=(), metadata=OMIT_WHEN_DEFAULT
    )
    integration_backend: Literal["lsoda"] | None = field(
        default=None, metadata=OMIT_WHEN_DEFAULT
    )

    def to_json(self) -> dict[str, object]:
        payload = _node_json(
            self,
            reports=[output.to_json() for output in self.reports],
            metrics=[metric.to_json() for metric in self.metrics],
            plots=[plot.to_json() for plot in self.plots],
            parameter_overrides={
                name: expression.to_json()
                for name, expression in self.parameter_overrides.items()
            },
            integration_options={
                name: expression.to_json()
                for name, expression in self.integration_options.items()
            },
        )
        if not self.reports:
            del payload["reports"]
        if self.output_schedule is not None:
            payload["output_schedule"] = self.output_schedule.to_json()
        return payload


@dataclass(frozen=True, slots=True)
class SensitivityParameterIR:
    name: str
    distribution: str
    lower: ExpressionIR
    upper: ExpressionIR
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            lower=self.lower.to_json(),
            upper=self.upper.to_json(),
        )


@dataclass(frozen=True, slots=True)
class ForwardNumericalSettingIR:
    name: str
    value: str | int | float | bool
    span: SourceSpan | None

    def to_json(self) -> dict[str, object]:
        return _node_json(self)


@dataclass(frozen=True, slots=True)
class SensitivityTaskIR:
    name: str
    model: str
    method: SensitivityMethod = SensitivityMethod.SOBOL
    samples: int = 256
    seed: int | None = 0
    parameters: tuple[SensitivityParameterIR, ...] = ()
    metrics: tuple[MetricIR, ...] = ()
    plots: tuple[PlotIR, ...] = ()
    export_formats: tuple[ExportFormat, ...] = ()
    span: SourceSpan | None = None

    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL
    morris: MorrisDesignSettings | None = None
    sobol: SobolDesignSettings | None = None
    groups: tuple[SensitivityGroup, ...] = ()
    sobol_replicates: int | None = None
    sobol_workers: int = 1
    morris_confirmation: MorrisPopulationConfirmationRequest | None = None
    metric_times: MetricTimesIR = field(default=(), metadata=OMIT_WHEN_DEFAULT)
    numerical_settings: tuple[ForwardNumericalSettingIR, ...] = field(
        default=(), metadata=OMIT_WHEN_DEFAULT
    )

    seed_authored: bool | None = field(default=None, compare=False, repr=False)

    def to_json(self) -> dict[str, object]:
        result = _node_json(
            self,
            morris=None if self.morris is None else self.morris.to_json(),
            morris_confirmation=(
                None
                if self.morris_confirmation is None
                else self.morris_confirmation.to_json()
            ),
            sobol=None if self.sobol is None else self.sobol.to_json(),
            groups=[group.to_json() for group in self.groups],
            parameters=[parameter.to_json() for parameter in self.parameters],
            metrics=[metric.to_json() for metric in self.metrics],
            plots=[plot.to_json() for plot in self.plots],
        )
        # Source-only origin leaves frozen task definitions byte-compatible.
        result.pop("seed_authored", None)
        if not self.groups:
            result.pop("groups")
        if self.sobol_replicates is None:
            result.pop("sobol_replicates")
        if self.sobol_workers == 1:
            result.pop("sobol_workers")
        if self.morris_confirmation is None:
            result.pop("morris_confirmation")
        return result


@dataclass(frozen=True, slots=True)
class MonteCarloVariableIR:
    """One `parameter ~ distribution(...)` entry in a `montecarlo` task's
    `vary` block: a model parameter and the distribution its value is drawn
    from for each forward draw."""

    parameter: str
    distribution: str
    arguments: tuple[ExpressionIR, ...] = ()
    named_arguments: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            arguments=[argument.to_json() for argument in self.arguments],
            named_arguments={
                name: argument.to_json()
                for name, argument in self.named_arguments.items()
            },
        )


@dataclass(frozen=True, slots=True)
class MonteCarloTaskIR:
    """A forward Monte Carlo task: sample the `variables` distributions,
    solve the model once per draw, and evaluate each metric on the resulting
    trajectory."""

    name: str
    model: str
    samples: int
    seed: int | None = None
    variables: tuple[MonteCarloVariableIR, ...] = ()
    metrics: tuple[MetricIR, ...] = ()
    plots: tuple[PlotIR, ...] = ()
    export_formats: tuple[ExportFormat, ...] = ()
    span: SourceSpan | None = None
    metric_times: MetricTimesIR = field(default=(), metadata=OMIT_WHEN_DEFAULT)
    numerical_settings: tuple[ForwardNumericalSettingIR, ...] = field(
        default=(), metadata=OMIT_WHEN_DEFAULT
    )

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            variables=[variable.to_json() for variable in self.variables],
            metrics=[metric.to_json() for metric in self.metrics],
            plots=[plot.to_json() for plot in self.plots],
        )


@dataclass(frozen=True, slots=True)
class ParameterColumnIR:
    parameter: str
    column: str
    unit: str | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self)


@dataclass(frozen=True, slots=True)
class EnsembleTaskIR:
    """A forward ensemble task: solve the model once per row of an external
    parameter-vector file (`parameters = import("draws.csv")`, columns are
    model parameter names) and evaluate each metric on the trajectory. Optional
    ``variables`` update each row with ordered random draws before solving;
    their PCG64 stream is controlled by ``seed``."""

    name: str
    model: str
    parameters_path: str
    metrics: tuple[MetricIR, ...] = ()
    plots: tuple[PlotIR, ...] = ()
    export_formats: tuple[ExportFormat, ...] = ()
    span: SourceSpan | None = None
    variables: tuple[MonteCarloVariableIR, ...] = ()
    seed: int | None = None
    metric_times: MetricTimesIR = field(default=(), metadata=OMIT_WHEN_DEFAULT)
    numerical_settings: tuple[ForwardNumericalSettingIR, ...] = field(
        default=(), metadata=OMIT_WHEN_DEFAULT
    )
    parameter_columns: tuple[ParameterColumnIR, ...] = field(
        default=(), metadata=OMIT_WHEN_DEFAULT
    )

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            variables=[variable.to_json() for variable in self.variables],
            metrics=[metric.to_json() for metric in self.metrics],
            plots=[plot.to_json() for plot in self.plots],
        )


@dataclass(frozen=True, slots=True)
class ObservationMappingIR:
    output: str
    column: str
    unit: str | None = None
    span: SourceSpan | None = None
    likelihood: LikelihoodOverrideIR | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            likelihood=None if self.likelihood is None else self.likelihood.to_json(),
        )


@dataclass(frozen=True, slots=True)
class LatentParameterIR:
    """A typed inference-only scalar, with its distribution declared separately."""

    name: str
    unit: str
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self)


@dataclass(frozen=True, slots=True)
class PriorIR:
    parameter: str
    distribution: str
    arguments: tuple[ExpressionIR, ...] = ()
    named_arguments: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            arguments=[argument.to_json() for argument in self.arguments],
            named_arguments={
                name: argument.to_json()
                for name, argument in self.named_arguments.items()
            },
        )


@dataclass(frozen=True, slots=True)
class LevelMappingIR:
    """Binds a clean hierarchy level name to a CSV column in one source."""

    level: str
    column: str
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self)


@dataclass(frozen=True, slots=True)
class EstimationSourceIR:
    """One ``import(...)`` source inside a ``data {}`` block.

    Each source owns its own observation and level column bindings so that
    studies with different CSV naming conventions can be pooled onto shared
    clean identifiers. ``time_unit`` records the optional ``[unit]`` on the
    ``time`` argument (e.g. ``time = "t_min" [min]``); when present the
    execution bridge converts that source's times into the model's time unit
    before pooling, so studies recorded in different time units concatenate
    correctly. ``None`` means the times are already in the model's time unit.
    """

    path: str
    time_column: str
    observations: tuple[ObservationMappingIR, ...] = ()
    level_mappings: tuple[LevelMappingIR, ...] = ()
    time_unit: str | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            observations=[observation.to_json() for observation in self.observations],
            level_mappings=[mapping.to_json() for mapping in self.level_mappings],
        )


@dataclass(frozen=True, slots=True)
class EstimationDataIR:
    sources: tuple[EstimationSourceIR, ...] = ()
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            sources=[source.to_json() for source in self.sources],
        )


@dataclass(frozen=True, slots=True)
class NoiseModelIR:
    """The observation-noise (sigma) model for an estimation task.

    Sigma is estimated by default, so this whole field is optional on the
    task. When declared, it either fixes sigma to a constant (``value`` set,
    from ``noise = 0.5``) or overrides the default prior with a named
    distribution (``distribution``/arguments set, from
    ``noise ~ halfnormal(sd = 1.0)``). Exactly one of the two forms is
    populated. Per-output overrides may instead bind ``value`` to an existing
    fitted model parameter via ``sampled(name)``, optionally wrapped in sqrt
    or log; the data loader retains this binding for likelihood evaluation.
    """

    distribution: str | None = None
    arguments: tuple[ExpressionIR, ...] = ()
    named_arguments: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    value: ExpressionIR | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            arguments=[argument.to_json() for argument in self.arguments],
            named_arguments={
                name: argument.to_json()
                for name, argument in self.named_arguments.items()
            },
            value=None if self.value is None else self.value.to_json(),
        )


class ErrorModelKind(StrEnum):
    #: y ~ Normal(prediction, sigma)  (the default)
    NORMAL = "normal"
    #: y ~ LogNormal(log(prediction), sigma) -- multiplicative error
    LOGNORMAL = "lognormal"
    #: y ~ Normal(prediction, sigma * prediction) -- sigma is a fractional CV
    PROPORTIONAL = "proportional"
    #: y ~ Normal(prediction, sigma_add + sigma_prop * prediction)
    COMBINED = "combined"
    #: y ~ Binomial(trials, prediction) -- prediction is a probability
    BINOMIAL = "binomial"
    #: Binomial with one trial: y ~ Bernoulli(prediction)
    BERNOULLI = "bernoulli"
    #: y ~ Poisson(prediction) -- prediction is a rate/count
    POISSON = "poisson"


@dataclass(frozen=True, slots=True)
class ErrorModelIR:
    """The observation-error family for an estimation task's likelihood
    (`error = <kind>` in the DSL). `trials_column` is the CSV column of
    trial counts, required only for `binomial`."""

    kind: ErrorModelKind
    trials_column: str | None = None
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self, kind=self.kind.value)


@dataclass(frozen=True, slots=True)
class LikelihoodOverrideIR:
    """Partial per-output likelihood settings before default inheritance."""

    error_model: ErrorModelIR | None = None
    noise: NoiseModelIR | None = None
    noise_proportional: NoiseModelIR | None = None

    def resolve(self, default: LikelihoodIR) -> LikelihoodIR:
        return LikelihoodIR(
            error_model=self.error_model or default.error_model,
            noise=self.noise if self.noise is not None else default.noise,
            noise_proportional=(
                self.noise_proportional
                if self.noise_proportional is not None
                else default.noise_proportional
            ),
        )

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            error_model=(
                None if self.error_model is None else self.error_model.to_json()
            ),
            noise=None if self.noise is None else self.noise.to_json(),
            noise_proportional=(
                None
                if self.noise_proportional is None
                else self.noise_proportional.to_json()
            ),
        )


@dataclass(frozen=True, slots=True)
class LikelihoodIR:
    """Normalized task-wide observation likelihood configuration."""

    error_model: ErrorModelIR
    noise: NoiseModelIR | None = None
    noise_proportional: NoiseModelIR | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            error_model=self.error_model.to_json(),
            noise=None if self.noise is None else self.noise.to_json(),
            noise_proportional=(
                None
                if self.noise_proportional is None
                else self.noise_proportional.to_json()
            ),
        )


@dataclass(frozen=True, slots=True)
class SamplerIR:
    name: str
    arguments: tuple[ExpressionIR, ...] = ()
    options: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            arguments=[argument.to_json() for argument in self.arguments],
            options={name: value.to_json() for name, value in self.options.items()},
        )


@dataclass(frozen=True, slots=True)
class EstimationIntegrationIR:
    """Numerical integration backend and options for an estimation task."""

    backend: str
    arguments: tuple[ExpressionIR, ...] = ()
    options: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            arguments=[argument.to_json() for argument in self.arguments],
            options={name: value.to_json() for name, value in self.options.items()},
        )


@dataclass(frozen=True, slots=True)
class CovariateIR:
    """A per-group fixed value for a model parameter that is *not* fitted.

    Exactly one of the two forms is populated. ``column`` names a CSV column
    whose value must be constant within each finest-level group (the
    idiomatic, data-driven form). ``table`` is a literal ``label -> value``
    mapping keyed by finest-level group label (the MCSim ``Experiment {}``
    analog), each value already an expression that may carry a ``[unit]``.
    """

    parameter: str
    column: str | None = None
    table: tuple[tuple[str, ExpressionIR], ...] = ()
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            table=[[label, value.to_json()] for label, value in self.table],
        )


@dataclass(frozen=True, slots=True)
class HierarchicalLevelIR:
    """The omega (between-group variability) prior for one hierarchy level."""

    level: str
    distribution: str
    arguments: tuple[ExpressionIR, ...] = ()
    named_arguments: Mapping[str, ExpressionIR] = field(
        default_factory=lambda: MappingProxyType({})
    )
    span: SourceSpan | None = None
    parent_parameter: str | None = None
    variability_parameter: str | None = None
    conditional: bool = False

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            arguments=[argument.to_json() for argument in self.arguments],
            named_arguments={
                name: argument.to_json()
                for name, argument in self.named_arguments.items()
            },
            parent_parameter=self.parent_parameter,
            variability_parameter=self.variability_parameter,
            conditional=self.conditional,
        )


@dataclass(frozen=True, slots=True)
class HierarchicalParameterIR:
    """One parameter's nesting spine plus its per-level omega priors.

    ``spine`` is the explicit coarse->fine containment order declared with
    the arrow notation (e.g. ``("species", "study", "individual")``); the
    ``levels`` carry each level's omega prior and are order-independent.
    """

    parameter: str
    spine: tuple[str, ...]
    levels: tuple[HierarchicalLevelIR, ...] = ()
    link: str = "log"
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            levels=[level.to_json() for level in self.levels],
        )


@dataclass(frozen=True, slots=True)
class HierarchicalSpecIR:
    """All hierarchical parameter declarations for an estimation task."""

    parameters: tuple[HierarchicalParameterIR, ...] = ()
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            parameters=[parameter.to_json() for parameter in self.parameters],
        )


@dataclass(frozen=True, slots=True)
class HierarchyCoordinateIR:
    """One ``coordinates { }`` entry selecting hierarchy sampling coordinates.

    ``parameter`` or ``level`` is ``None`` for a ``*`` wildcard; a bare
    ``parameter`` entry has ``level is None`` and selects all of its levels.
    The choice changes sampler coordinates only, never the statistical model.
    """

    parameter: str | None
    level: str | None
    coordinate: str
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(self)


@dataclass(frozen=True, slots=True)
class EstimationTaskIR:
    name: str
    model: str
    data: EstimationDataIR
    priors: tuple[PriorIR, ...]
    sampler: SamplerIR
    hierarchy: str | None = None
    hierarchical_spec: HierarchicalSpecIR | None = None
    #: Per-group fixed parameter values (`covariates { }`); empty when absent.
    covariates: tuple[CovariateIR, ...] = ()
    noise: NoiseModelIR | None = None
    #: Prior for the proportional scale of a `combined` error model
    #: (`noise_proportional ~ ...`); unused for the other families.
    noise_proportional: NoiseModelIR | None = None
    #: `None` means the default additive-Normal likelihood.
    error_model: ErrorModelIR | None = None
    span: SourceSpan | None = None
    integration: EstimationIntegrationIR | None = None
    latent_parameters: tuple[LatentParameterIR, ...] = ()
    #: `coordinates { }` entries; omitted from identities while empty so
    #: centered tasks keep their original cache and checkpoint keys.
    hierarchy_coordinates: tuple[HierarchyCoordinateIR, ...] = field(
        default=(), metadata=OMIT_WHEN_DEFAULT
    )

    @property
    def likelihood(self) -> LikelihoodIR:
        """Return the resolved, task-wide likelihood configuration."""
        return LikelihoodIR(
            error_model=self.error_model
            or ErrorModelIR(kind=ErrorModelKind.NORMAL, span=self.span),
            noise=self.noise,
            noise_proportional=self.noise_proportional,
        )

    def likelihood_for(self, observation: ObservationMappingIR) -> LikelihoodIR:
        """Resolve an observation override, falling back to task defaults."""
        return (
            observation.likelihood.resolve(self.likelihood)
            if observation.likelihood is not None
            else self.likelihood
        )

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            data=self.data.to_json(),
            priors=[prior.to_json() for prior in self.priors],
            latent_parameters=[
                parameter.to_json() for parameter in self.latent_parameters
            ],
            sampler=self.sampler.to_json(),
            hierarchical_spec=(
                self.hierarchical_spec.to_json()
                if self.hierarchical_spec is not None
                else None
            ),
            covariates=[covariate.to_json() for covariate in self.covariates],
            noise=None if self.noise is None else self.noise.to_json(),
            noise_proportional=(
                None
                if self.noise_proportional is None
                else self.noise_proportional.to_json()
            ),
            error_model=(
                None if self.error_model is None else self.error_model.to_json()
            ),
            likelihood=self.likelihood.to_json(),
            integration=(
                None if self.integration is None else self.integration.to_json()
            ),
        )


@dataclass(frozen=True, slots=True)
class ModelIR:
    name: str
    parameters: tuple[ParameterIR, ...] = ()
    derived_values: tuple[DerivedIR, ...] = ()
    states: tuple[StateIR, ...] = ()
    compartments: tuple[CompartmentIR, ...] = ()
    events: tuple[EventIR, ...] = ()
    equations: tuple[EquationIR, ...] = ()
    outputs: tuple[OutputIR, ...] = ()
    discrete_system: DiscreteSystemIR | None = None
    root_events: tuple[RootEventIR, ...] = ()
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    time_unit: str = "h"
    span: SourceSpan | None = None

    def to_json(self) -> dict[str, object]:
        return _node_json(
            self,
            parameters=[parameter.to_json() for parameter in self.parameters],
            derived_values=[derived.to_json() for derived in self.derived_values],
            states=[state.to_json() for state in self.states],
            compartments=[compartment.to_json() for compartment in self.compartments],
            events=[event.to_json() for event in self.events],
            equations=[equation.to_json() for equation in self.equations],
            outputs=[output.to_json() for output in self.outputs],
            discrete_system=(
                None if self.discrete_system is None else self.discrete_system.to_json()
            ),
            root_events=[event.to_json() for event in self.root_events],
        )


@dataclass(frozen=True, slots=True)
class ProgramIR:
    models: tuple[ModelIR, ...] = ()
    tasks: tuple[TaskIR, ...] = ()
    scenario_tasks: tuple[ScenarioTaskIR, ...] = ()
    sensitivity_tasks: tuple[SensitivityTaskIR, ...] = ()
    montecarlo_tasks: tuple[MonteCarloTaskIR, ...] = ()
    ensemble_tasks: tuple[EnsembleTaskIR, ...] = ()
    estimation_tasks: tuple[EstimationTaskIR, ...] = ()
    functions: tuple[FunctionIR, ...] = ()

    def to_json(self) -> dict[str, object]:
        return {
            "models": [model.to_json() for model in self.models],
            "tasks": [task.to_json() for task in self.tasks],
            "scenario_tasks": [task.to_json() for task in self.scenario_tasks],
            "sensitivity_tasks": [task.to_json() for task in self.sensitivity_tasks],
            "montecarlo_tasks": [task.to_json() for task in self.montecarlo_tasks],
            "ensemble_tasks": [task.to_json() for task in self.ensemble_tasks],
            "estimation_tasks": [task.to_json() for task in self.estimation_tasks],
            "functions": [function.to_json() for function in self.functions],
        }


def _json_value(value: object) -> object:
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, SourceSpan):
        return value.to_json()
    if isinstance(
        value,
        ExpressionIR
        | HierarchyCoordinateIR
        | RegularMetricTimesIR
        | ForwardNumericalSettingIR
        | ParameterColumnIR,
    ):
        return value.to_json()
    if isinstance(value, tuple | list):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


def _node_json(node: Any, **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {}
    for item in identity_fields(node):
        if item.name in overrides:
            continue
        data[item.name] = _json_value(getattr(node, item.name))

    data.update({key: _json_value(value) for key, value in overrides.items()})
    return data
