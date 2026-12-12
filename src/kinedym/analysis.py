from __future__ import annotations

import math
import secrets
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from statistics import mean as accurate_mean
from statistics import pstdev
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from kinedym.backends.native_ode import NativeValueSolverOptions
from kinedym.backends.root_event_diagnostics import (
    RootEventOccurrence,
    terminal_root_occurrence,
)
from kinedym.distributions import (
    FORWARD_DISTRIBUTIONS,
    lognormal_keyword_error,
    normalize_lognormal_parameters,
    normalize_truncated_lognormal_parameters,
)
from kinedym.ensemble_input import EnsembleParameterInput, load_ensemble_parameters
from kinedym.expression_eval import eval_expression
from kinedym.forward_dependencies import (
    distribution_dependencies,
    monte_carlo_cycles,
    parameter_formula_dependencies,
)
from kinedym.instrumentation import record_requested_sample_solve
from kinedym.ir import (
    EnsembleTaskIR,
    ErrorModelKind,
    MetricIR,
    MetricTimesIR,
    ModelIR,
    MonteCarloTaskIR,
    MonteCarloVariableIR,
    ParameterIR,
    RegularMetricTimesIR,
    ScenarioTaskIR,
    SensitivityMethod,
    SensitivityTaskIR,
)
from kinedym.likelihood_families import noise_scale
from kinedym.metric_resolution import (
    DEFAULT_METRIC_MAX_POINTS,
    MetricConvergenceError,
    MetricGridOptions,
    prepare_native_metric_model,
)
from kinedym.morris_design import MorrisDesignProvenance, morris_design_provenance
from kinedym.provenance import (
    RunMetadata,
    RunSolver,
    build_formula_metadata,
    build_run_metadata,
    json_ready,
)
from kinedym.result_table import ResultTable, TableCell, result_table
from kinedym.sensitivity_groups import (
    GroupedMorrisDesign,
    GroupedMorrisResult,
    GroupedSobolDesign,
    GroupedSobolResult,
    GroupInteraction,
    SensitivityGrouping,
    SensitivityProblem,
    SobolGroupEffect,
    grouped_morris_design,
    grouped_morris_result,
    grouped_sobol_design,
    grouped_sobol_result,
    grouped_sobol_samples,
    resolve_sensitivity_groups,
)
from kinedym.sensitivity_options import (
    BOOTSTRAP_STREAM_POLICY,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    INTERVAL_SCOPE,
    MorrisDesignSettings,
    SensitivityBootstrapStream,
    SensitivityUncertaintySettings,
    SobolDesignSettings,
)
from kinedym.sobol_design import (
    SobolDesignProvenance,
    SobolInteraction,
    SobolInteractions,
    sobol_design_provenance,
    sobol_interactions,
)
from kinedym.stochastic_outputs import (
    ENSEMBLE_OUTPUT_STREAM_POLICY,
    MONTE_CARLO_OUTPUT_STREAM_POLICY,
    has_random_outputs,
)
from kinedym.units import display_unit_text

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from kinedym.backends.native_ode import NativeOdeModel
    from kinedym.backends.numeric_plan import NumericPlan
    from kinedym.backends.scipy import ScipySolverOptions
    from kinedym.metric_resolution import MetricSolverOptions


@dataclass(frozen=True, slots=True)
class SensitivityMetricResult:
    first_order: dict[str, float | None]
    total_order: dict[str, float | None]
    first_order_confidence: dict[str, float | None]
    total_order_confidence: dict[str, float | None]
    morris_mean: dict[str, float] = field(default_factory=dict)
    morris_mean_absolute: dict[str, float] = field(default_factory=dict)
    morris_sigma: dict[str, float] = field(default_factory=dict)
    morris_mean_absolute_confidence: dict[str, float] = field(default_factory=dict)
    second_order: SobolInteractions | None = None
    grouped: GroupedSobolResult | GroupedMorrisResult | None = None
    unavailable_reason: Literal["zero_variance"] | None = None

    def to_json(self) -> dict[str, object]:
        # Keep legacy/default metric JSON unchanged when pairs were not requested.
        result: dict[str, object] = {
            "first_order": json_ready(self.first_order),
            "total_order": json_ready(self.total_order),
            "first_order_confidence": json_ready(self.first_order_confidence),
            "total_order_confidence": json_ready(self.total_order_confidence),
            "morris_mean": json_ready(self.morris_mean),
            "morris_mean_absolute": json_ready(self.morris_mean_absolute),
            "morris_sigma": json_ready(self.morris_sigma),
            "morris_mean_absolute_confidence": json_ready(
                self.morris_mean_absolute_confidence
            ),
        }
        if self.grouped is not None:
            result["grouped"] = json_ready(self.grouped)
        if self.second_order is not None:
            result["second_order"] = json_ready(self.second_order)
        if self.unavailable_reason is not None:
            result["unavailable_reason"] = self.unavailable_reason
        return result


@dataclass(frozen=True, slots=True)
class SensitivityAnalysisResult:
    task_name: str
    method: SensitivityMethod
    parameter_names: tuple[str, ...]
    metrics: dict[str, SensitivityMetricResult]
    sample_count: int
    # Retain the design and deterministic outputs so callers can audit the
    # analysis, reproduce plots, or run a second SALib analysis without
    # solving the model again.
    samples: np.ndarray
    metric_values: dict[str, np.ndarray]
    estimator_settings: SensitivityEstimatorSettings | None = None
    run_metadata: RunMetadata | None = None
    morris_design: MorrisDesignProvenance | GroupedMorrisDesign | None = None
    sobol_design: SobolDesignProvenance | GroupedSobolDesign | None = None
    grouping: SensitivityGrouping | None = None

    def table(
        self, view: Literal["indices", "interactions"] = "indices"
    ) -> ResultTable:
        """View indices and confidence half-widths with their input labels."""
        rows: list[tuple[TableCell, ...]] = []
        for name, metric in self.metrics.items():
            grouped = metric.grouped
            if view == "interactions":
                pairs = (
                    grouped.second_order
                    if isinstance(grouped, GroupedSobolResult)
                    else None
                    if metric.second_order is None
                    else metric.second_order.pairs
                )
                rows.extend(
                    (
                        name,
                        pair.label_a,
                        pair.label_b,
                        pair.estimate,
                        pair.confidence_half_width,
                    )
                    for pair in pairs or ()
                )
            elif isinstance(grouped, GroupedSobolResult):
                for effect in grouped.effects:
                    rows.extend(
                        (
                            (
                                name,
                                effect.group,
                                "first_order",
                                effect.first_order,
                                effect.first_order_half_width,
                            ),
                            (
                                name,
                                effect.group,
                                "total_order",
                                effect.total_order,
                                effect.total_order_half_width,
                            ),
                        )
                    )
            elif isinstance(grouped, GroupedMorrisResult):
                for morris in grouped.effects:
                    rows.extend(
                        (
                            (name, morris.group, "mean", morris.mean, None),
                            (
                                name,
                                morris.group,
                                "mean_absolute",
                                morris.mean_absolute,
                                morris.mean_absolute_half_width,
                            ),
                            (name, morris.group, "sigma", morris.sigma, None),
                        )
                    )
            else:
                for statistic, values, intervals in (
                    ("first_order", metric.first_order, metric.first_order_confidence),
                    ("total_order", metric.total_order, metric.total_order_confidence),
                    ("mean", metric.morris_mean, {}),
                    (
                        "mean_absolute",
                        metric.morris_mean_absolute,
                        metric.morris_mean_absolute_confidence,
                    ),
                    ("sigma", metric.morris_sigma, {}),
                ):
                    rows.extend(
                        (name, label, statistic, value, intervals.get(label))
                        for label, value in values.items()
                    )
        labels = (
            ("input_a", "input_b") if view == "interactions" else ("input", "statistic")
        )
        return result_table(
            ("metric", *labels, "estimate", "confidence_half_width"), rows
        )

    def to_json(self) -> dict[str, object]:
        return {
            **(
                {"grouping": json_ready(self.grouping)}
                if self.grouping is not None
                else {}
            ),
            "task_name": self.task_name,
            "method": self.method.value,
            "parameter_names": list(self.parameter_names),
            "metrics": {
                name: metric.to_json() for name, metric in self.metrics.items()
            },
            "sample_count": self.sample_count,
            "samples": json_ready(self.samples),
            "metric_values": json_ready(self.metric_values),
            "estimator_settings": json_ready(self.estimator_settings),
            "morris_design": json_ready(self.morris_design),
            "sobol_design": json_ready(self.sobol_design),
            "run_metadata": (
                None if self.run_metadata is None else self.run_metadata.to_json()
            ),
        }


@dataclass(frozen=True, slots=True)
class SensitivityEstimatorSettings:
    base_sample_count: int
    evaluated_row_count: int
    bootstrap_resamples: int
    confidence_level: float
    salib_version: str
    seed: int | None
    warnings: tuple[str, ...] = ()
    interval_scope: str = INTERVAL_SCOPE
    bootstrap_stream_policy: str = BOOTSTRAP_STREAM_POLICY
    bootstrap_streams: tuple[SensitivityBootstrapStream, ...] = ()


@dataclass(frozen=True, slots=True)
class ExponentialDecayDataset:
    times: np.ndarray
    observations: np.ndarray
    initial_amount: float
    sigma: float
    true_k: float


@dataclass(frozen=True, slots=True)
class MonteCarloMetricSummary:
    mean: float
    std: float
    #: 5th / 50th / 95th percentiles of the metric over the draws.
    quantiles: dict[str, float]
    unit: str | None = None


@dataclass(frozen=True, slots=True)
class MonteCarloResult:
    parameter_samples: dict[str, np.ndarray]
    metric_values: dict[str, np.ndarray]
    seed: int
    metric_summary: dict[str, MonteCarloMetricSummary] = field(default_factory=dict)
    #: Per-metric unit string (`name [unit] = ...` target or the natural unit;
    #: `None` when unresolved). `metric_values` are already in these units.
    metric_units: dict[str, str | None] = field(default_factory=dict)
    run_metadata: RunMetadata | None = None
    parameter_units: dict[str, str | None] = field(default_factory=dict)

    def table(
        self, view: Literal["summary", "metrics", "parameters"] = "summary"
    ) -> ResultTable:
        """View one summary per metric or raw values by member."""
        if view == "parameters":
            return _member_table(self.parameter_samples, self.parameter_units)
        if view == "metrics":
            return _member_table(self.metric_values, self.metric_units)
        return _summary_result_table(
            self.metric_values, self.metric_units, self.metric_summary
        )

    def to_json(self) -> dict[str, object]:
        return {
            "parameter_samples": json_ready(self.parameter_samples),
            "metric_values": json_ready(self.metric_values),
            "seed": self.seed,
            "metric_summary": json_ready(self.metric_summary),
            "metric_units": dict(self.metric_units),
            "run_metadata": (
                None if self.run_metadata is None else self.run_metadata.to_json()
            ),
        }


#: Used when a `montecarlo` task omits `seed = ...`, so a run is reproducible
#: by default.
DEFAULT_MONTE_CARLO_SEED = 20260905


def optional_package_available(package: str) -> bool:
    return find_spec(package) is not None


def default_forward_integration(
    model: ModelIR, metrics: Sequence[MetricIR] = ()
) -> Literal["lsoda", "scipy"]:
    """Select a compatible solver for a forward model and its readout."""
    if (
        model.states
        and model.discrete_system is None
        and not has_random_outputs(model, metrics)
    ):
        return "lsoda"
    return "scipy"


def validate_forward_random_readout(
    model: ModelIR,
    task: MonteCarloTaskIR | EnsembleTaskIR | SensitivityTaskIR | ScenarioTaskIR,
    solver_options: MetricSolverOptions | None,
) -> str | None:
    if not has_random_outputs(model, task.metrics):
        return None
    if isinstance(task, SensitivityTaskIR):
        raise ValueError(
            "Sobol and Morris sensitivity require deterministic outputs. "
            "Random output functions require a stochastic sensitivity design."
        )
    if any(metric.time is None for metric in task.metrics):
        raise ValueError(
            "random outputs support point metrics. "
            "Curve summaries require a deterministic model."
        )
    if isinstance(solver_options, NativeValueSolverOptions):
        raise ValueError(
            "native LSODA does not support stochastic readouts in "
            f"model {model.name!r}. Select SciPy integration for point metrics."
        )
    return "stochastic readouts use the SciPy point-metric evaluator"


def _forward_task_numerics(
    model: ModelIR,
    task: MonteCarloTaskIR | EnsembleTaskIR | SensitivityTaskIR,
    solver_options: MetricSolverOptions | None,
    metric_options: MetricGridOptions | None,
    *,
    use_prepared_rhs: bool,
) -> tuple[MetricSolverOptions | None, MetricGridOptions | None]:
    route = (
        "scipy"
        if use_prepared_rhs
        else default_forward_integration(model, task.metrics)
    )
    if task.numerical_settings and (solver_options is None or metric_options is None):
        from kinedym.numerical_configuration import (
            declared_numerical_values,
            forward_numerical_options,
        )

        authored_solver, authored_metric = forward_numerical_options(
            declared_numerical_values(task.numerical_settings), default=route
        )
        solver_options = solver_options or authored_solver
        metric_options = metric_options or authored_metric
    if solver_options is None and route == "lsoda":
        solver_options = NativeValueSolverOptions()
    stochastic_reason = validate_forward_random_readout(model, task, solver_options)
    if stochastic_reason is not None and use_prepared_rhs:
        raise ValueError("stochastic readouts require ordinary SciPy point metrics")
    return solver_options, metric_options


def _analysis_run_metadata(
    model: ModelIR,
    *,
    solver_options: MetricSolverOptions | None = None,
    prepared_rhs: bool = False,
    seed: int | None = None,
    extra_packages: tuple[str, ...] = (),
    output_stream: str | None = None,
) -> RunMetadata:
    from kinedym.backends.scipy import DEFAULT_SCIPY_SOLVER_OPTIONS, scipy_integrator

    options = solver_options or DEFAULT_SCIPY_SOLVER_OPTIONS
    solver: RunSolver
    if isinstance(options, NativeValueSolverOptions):
        solver, integrator = "native-lsoda", "LSODA"
    else:
        solver = "scipy-prepared" if prepared_rhs else "scipy"
        integrator = scipy_integrator(model, options)
    metadata = build_run_metadata(
        model,
        solver=solver,
        integrator=integrator,
        solver_options=options,
        seed=seed,
        extra_packages=extra_packages,
    )
    if output_stream is not None:
        metadata = replace(
            metadata,
            solver_options=(
                *metadata.solver_options,
                ("output_seed_policy", output_stream),
            ),
        )
    return metadata


def generate_exponential_decay_dataset(
    *,
    true_k: float = 0.2,
    initial_amount: float = 100.0,
    sigma: float = 0.5,
    times: np.ndarray | None = None,
    seed: int = 20260831,
) -> ExponentialDecayDataset:
    sample_times = (
        np.asarray(times, dtype=float)
        if times is not None
        else np.linspace(0.0, 12.0, 13)
    )
    rng = np.random.default_rng(seed)
    exact = initial_amount * np.exp(-true_k * sample_times)
    observations = exact + rng.normal(0.0, sigma, size=len(sample_times))
    return ExponentialDecayDataset(
        times=sample_times,
        observations=observations,
        initial_amount=initial_amount,
        sigma=sigma,
        true_k=true_k,
    )


def run_exponential_decay_monte_carlo(
    *,
    samples: int = 1000,
    seed: int = 12345,
    initial_amount: float = 100.0,
    time: float = 12.0,
    k_mean: float = 0.2,
    k_sd: float = 0.02,
) -> MonteCarloResult:
    rng = np.random.default_rng(seed)
    k_samples = rng.normal(k_mean, k_sd, size=samples)
    final_amount = initial_amount * np.exp(-k_samples * time)
    return MonteCarloResult(
        parameter_samples={"k": k_samples},
        metric_values={"final_amount": final_amount},
        seed=seed,
        run_metadata=build_formula_metadata(
            "final_amount = initial_amount * exp(-k * time)",
            model_constants={
                "initial_amount": initial_amount,
                "time": time,
            },
            run_options={
                "k_mean": k_mean,
                "k_sd": k_sd,
                "samples": samples,
            },
            seed=seed,
        ),
    )


def run_monte_carlo(
    model: ModelIR,
    task: MonteCarloTaskIR,
    *,
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    use_prepared_rhs: bool = False,
    compile_metrics: bool = True,
) -> MonteCarloResult:
    """Forward Monte Carlo: draw ``task.samples`` values for each varied
    parameter, refine the metric grid per draw, and evaluate every metric --
    a PK-library function (``exposure = auc(conc)``) or a point evaluation
    (``conc_12h = conc at 12 [h]``) -- on the resulting trajectory.

    Sampling is reproducible: a task without ``seed = ...`` uses a fixed
    default. The result carries the per-draw parameter samples and metric
    values plus a mean/std/percentile summary of each metric.

    Continuous ODEs use native LSODA by default. The run compiles once and
    reuses that model across draws. Pass ``ScipySolverOptions`` to select SciPy.

    ``use_prepared_rhs`` is an explicit, off-by-default experimental option
    (plan task A07): build the A05 layout once for ``model`` and compile a
    fresh A06 RHS per draw instead of interpreting the model on every
    solve. Only smooth, continuous, event-free models support it --
    ``build_numeric_plan`` raises ``NumericPlanError`` otherwise, which
    propagates rather than silently falling back to the default path.

    ``compile_metrics`` (default ``True``, no effect unless
    ``use_prepared_rhs=True``) is a measurement-only knob (A07 metric-series
    follow-up): set ``False`` to compile the RHS but keep evaluating metric
    expressions through the interpreter, isolating that speedup from the
    combined default so the two can be benchmarked separately
    (`scripts/benchmark_metric_series.py`). No production default changes
    based on this flag; it exists to measure, not to select, a path.
    """
    solver_options, metric_options = _forward_task_numerics(
        model, task, solver_options, metric_options, use_prepared_rhs=use_prepared_rhs
    )
    numeric_plan = None
    if use_prepared_rhs:
        from kinedym.backends.numeric_plan import build_prepared_rhs_plan

        numeric_plan = build_prepared_rhs_plan(model)

    if not task.variables:
        msg = "monte carlo task requires at least one varied parameter"
        raise ValueError(msg)
    if not task.metrics:
        msg = "monte carlo task requires at least one metric"
        raise ValueError(msg)
    _preflight_task_metrics(task.metrics, dose)

    seed = task.seed if task.seed is not None else DEFAULT_MONTE_CARLO_SEED
    rng = np.random.default_rng(seed)
    plans = _montecarlo_draw_plans(model, task.variables)
    parameter_samples: dict[str, np.ndarray] = {}
    for variable, parameters, dependencies in plans:
        if not dependencies:
            parameter_samples[variable.parameter] = _sample_montecarlo_variable(
                rng, variable, _distribution_environment(parameters, {}), task.samples
            )
            continue
        values = np.empty(task.samples, dtype=float)
        for draw in range(task.samples):
            overrides = {
                name: float(parameter_samples[name][draw]) for name in dependencies
            }
            draw_env = _distribution_environment(parameters, overrides)
            values[draw] = _sample_montecarlo_variable(rng, variable, draw_env, 1)[0]
        parameter_samples[variable.parameter] = values
    varied_names = list(parameter_samples)
    metric_values = {
        metric.name: np.empty(task.samples, dtype=float) for metric in task.metrics
    }

    with _prepare_task_native_model(model, solver_options, numeric_plan) as native:
        for draw in range(task.samples):
            record_requested_sample_solve()
            overrides = {
                name: float(parameter_samples[name][draw]) for name in varied_names
            }
            for name, value in _evaluate_task_metrics(
                model,
                task.metrics,
                overrides,
                metric_times=task.metric_times,
                dose=dose,
                metric_options=metric_options,
                solver_options=solver_options,
                numeric_plan=numeric_plan,
                compile_metrics=compile_metrics,
                output_seed=int(
                    np.random.SeedSequence([seed, draw]).generate_state(1)[0]
                ),
                native_model=native,
            ).items():
                metric_values[name][draw] = value

    return MonteCarloResult(
        parameter_samples=parameter_samples,
        metric_values=metric_values,
        seed=seed,
        metric_summary=_metric_summary(
            metric_values,
            {metric.name: metric.resolved_unit for metric in task.metrics},
        ),
        metric_units={metric.name: metric.resolved_unit for metric in task.metrics},
        parameter_units=_parameter_units(model, parameter_samples),
        run_metadata=_analysis_run_metadata(
            model,
            solver_options=solver_options,
            prepared_rhs=use_prepared_rhs,
            seed=seed,
            output_stream=MONTE_CARLO_OUTPUT_STREAM_POLICY
            if has_random_outputs(model, task.metrics)
            else None,
        ),
    )


def _distribution_parameter_plan(
    model: ModelIR,
    formulas: Mapping[str, frozenset[str]],
    references: set[str],
    overrides: set[str],
) -> tuple[tuple[ParameterIR, ...], set[str]]:
    """Find the formulas and effective overrides needed by one distribution."""
    required = set(references)
    pending = list(references)
    while pending:
        name = pending.pop()
        if name in overrides:
            continue
        dependencies = formulas[name] - required
        required.update(dependencies)
        pending.extend(dependencies)
    parameters = tuple(
        parameter
        for parameter in model.parameters
        if parameter.name in required and parameter.name not in overrides
    )
    return parameters, required & overrides


def _distribution_environment(
    parameters: Sequence[ParameterIR], overrides: Mapping[str, float]
) -> dict[str, float]:
    environment = dict(overrides)
    for parameter in parameters:
        environment[parameter.name] = eval_expression(parameter.expression, environment)
    return environment


def _montecarlo_draw_plans(
    model: ModelIR,
    variables: Sequence[MonteCarloVariableIR],
) -> list[tuple[MonteCarloVariableIR, tuple[ParameterIR, ...], set[str]]]:
    formulas = parameter_formula_dependencies(model)
    by_name: dict[str, MonteCarloVariableIR] = {}
    for variable in variables:
        if variable.parameter in by_name:
            raise ValueError(
                f"duplicate monte carlo varied parameter {variable.parameter!r}"
            )
        if variable.parameter not in formulas:
            raise ValueError(f"unknown model parameter {variable.parameter!r}")
        by_name[variable.parameter] = variable

    varied_names = set(by_name)
    dependencies = {
        name: distribution_dependencies(variable) for name, variable in by_name.items()
    }
    unknown = sorted(
        set().union(*dependencies.values()) - formulas.keys() if dependencies else ()
    )
    if unknown:
        raise ValueError(
            f"monte carlo distributions reference unknown parameter(s): {unknown!r}"
        )
    cycles = monte_carlo_cycles(formulas, dependencies)
    if cycles:
        cycle = " -> ".join(cycles[0].nodes)
        raise ValueError(f"monte carlo vary dependency cycle detected: {cycle}")

    plans = {
        name: _distribution_parameter_plan(model, formulas, references, varied_names)
        for name, references in dependencies.items()
    }
    ordered: list[tuple[MonteCarloVariableIR, tuple[ParameterIR, ...], set[str]]] = []
    emitted: set[str] = set()
    pending = list(variables)
    while pending:
        ready = []
        for variable in pending:
            if plans[variable.parameter][1] <= emitted:
                ready.append(variable)
        if not ready:  # Defensive: topological_sort above should catch this.
            raise ValueError("monte carlo vary dependencies could not be ordered")
        for variable in ready:
            parameters, overrides = plans[variable.parameter]
            ordered.append((variable, parameters, overrides))
            emitted.add(variable.parameter)
            pending.remove(variable)
    return ordered


def _metric_summary(
    metric_values: Mapping[str, np.ndarray],
    units: Mapping[str, str | None] | None = None,
) -> dict[str, MonteCarloMetricSummary]:
    unavailable = [
        name
        for name, values in metric_values.items()
        if not np.all(np.isfinite(values))
    ]
    if unavailable:
        msg = "cannot summarize unavailable or non-finite metric(s): " + ", ".join(
            unavailable
        )
        raise ValueError(msg)
    result = {}
    quantiles = (("0.05", 0.05), ("0.5", 0.5), ("0.95", 0.95))
    for name, values in metric_values.items():
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mean, std = float(np.mean(values)), float(np.std(values))
            estimates = {
                label: float(np.quantile(values, probability))
                for label, probability in quantiles
            }
        minimum, maximum = float(np.min(values)), float(np.max(values))
        magnitude = max(abs(minimum), abs(maximum))
        if not math.isfinite(mean) or (
            minimum < 0 < maximum and abs(mean) <= np.finfo(float).eps * magnitude
        ):
            mean = accurate_mean(values.tolist())
        if not math.isfinite(std) or (
            minimum != maximum and std < math.sqrt(np.finfo(float).tiny)
        ):
            # The exact-ratio reduction avoids overflow and subnormal variance loss.
            std = pstdev(values.tolist())
        if not all(map(math.isfinite, estimates.values())):
            normalized = values / magnitude
            for label, probability in quantiles:
                if not math.isfinite(estimates[label]):
                    estimates[label] = magnitude * float(
                        np.quantile(normalized, probability)
                    )
        result[name] = MonteCarloMetricSummary(
            mean, std, estimates, None if units is None else units.get(name)
        )
    return result


def _member_table(
    values: Mapping[str, np.ndarray], units: Mapping[str, str | None]
) -> ResultTable:
    return result_table(
        ("member", "name", "value", "unit"),
        (
            (member, name, float(value), units.get(name))
            for name, column in values.items()
            for member, value in enumerate(column, 1)
        ),
    )


def _summary_result_table(
    values: Mapping[str, np.ndarray],
    units: Mapping[str, str | None],
    summary: Mapping[str, MonteCarloMetricSummary],
) -> ResultTable:
    summaries = summary or _metric_summary(values, units)
    return result_table(
        ("metric", "mean", "std", "p05", "p50", "p95", "unit"),
        (
            (
                name,
                row.mean,
                row.std,
                row.quantiles["0.05"],
                row.quantiles["0.5"],
                row.quantiles["0.95"],
                row.unit,
            )
            for name, row in summaries.items()
        ),
    )


def _parameter_units(
    model: ModelIR, parameters: Mapping[str, np.ndarray]
) -> dict[str, str | None]:
    return {
        name: (
            None if (unit := model.units.get(name)) is None else display_unit_text(unit)
        )
        for name in parameters
    }


@dataclass(frozen=True, slots=True)
class EnsembleResult:
    """The result of a `run_ensemble` replay: one row per parameter vector in
    the input file."""

    parameter_table: dict[str, np.ndarray]
    metric_values: dict[str, np.ndarray]
    metric_summary: dict[str, MonteCarloMetricSummary]
    row_count: int
    metric_units: dict[str, str | None] = field(default_factory=dict)
    run_metadata: RunMetadata | None = None
    parameter_units: dict[str, str | None] = field(default_factory=dict)

    def table(
        self, view: Literal["summary", "metrics", "parameters"] = "summary"
    ) -> ResultTable:
        """View one summary per metric or raw values by member."""
        if view == "parameters":
            return _member_table(self.parameter_table, self.parameter_units)
        if view == "metrics":
            return _member_table(self.metric_values, self.metric_units)
        return _summary_result_table(
            self.metric_values, self.metric_units, self.metric_summary
        )

    def to_json(self) -> dict[str, object]:
        return {
            "parameter_table": json_ready(self.parameter_table),
            "metric_values": json_ready(self.metric_values),
            "metric_summary": json_ready(self.metric_summary),
            "row_count": self.row_count,
            "metric_units": dict(self.metric_units),
            "run_metadata": (
                None if self.run_metadata is None else self.run_metadata.to_json()
            ),
        }


def run_ensemble(
    model: ModelIR,
    task: EnsembleTaskIR,
    *,
    data_root: str | Path = ".",
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    use_prepared_rhs: bool = False,
    compile_metrics: bool = True,
    parameter_input: EnsembleParameterInput | None = None,
) -> EnsembleResult:
    """Forward ensemble replay: resolve model metrics per row of
    ``task.parameters_path`` (a CSV whose columns are model parameter names)
    and evaluate every metric on the trajectory. Optional ``task.variables``
    sample ordered updates of each imported row before solving, using
    ``task.seed`` (or the forward Monte Carlo default). The result retains the
    final parameter values and records the seed when draws are requested.

    Continuous ODEs reuse one compiled LSODA model across rows by default.

    ``use_prepared_rhs`` and ``compile_metrics`` are the same explicit,
    off-by-default experimental knobs as ``run_monte_carlo`` (plan task A07):
    build the A05 layout once for ``model`` and compile a fresh A06 RHS per
    parameter row instead of interpreting the model on every solve. Only
    smooth, continuous, event-free models support it -- ``build_numeric_plan``
    raises ``NumericPlanError`` otherwise, which propagates rather than
    silently falling back to the default path. Opting in never changes which
    metrics are computed, only how each trajectory is solved.
    """
    solver_options, metric_options = _forward_task_numerics(
        model, task, solver_options, metric_options, use_prepared_rhs=use_prepared_rhs
    )
    if not task.metrics:
        msg = "ensemble task requires at least one metric"
        raise ValueError(msg)
    _preflight_task_metrics(task.metrics, dose)

    numeric_plan = None
    if use_prepared_rhs:
        from kinedym.backends.numeric_plan import build_prepared_rhs_plan

        numeric_plan = build_prepared_rhs_plan(model)
    model_parameters = {parameter.name for parameter in model.parameters}
    if parameter_input is None:
        parameter_input = load_ensemble_parameters(
            model,
            task.parameters_path,
            Path(data_root) / task.parameters_path,
            bindings=task.parameter_columns,
        )
    if (
        parameter_input.logical_path != task.parameters_path
        or parameter_input.bindings != task.parameter_columns
        or set(parameter_input.columns) - model_parameters
    ):
        raise ValueError("prepared ensemble parameters do not match the task and model")
    parameter_table = {
        name: values.copy() for name, values in parameter_input.parameters.items()
    }
    row_count = parameter_input.row_count
    if task.variables:
        names = [variable.parameter for variable in task.variables]
        if len(set(names)) != len(names) or set(names) - model_parameters:
            raise ValueError("ensemble vary parameters must be unique model parameters")
        formulas = parameter_formula_dependencies(model)
        overridden_names = set(parameter_table)
        plans: list[tuple[MonteCarloVariableIR, tuple[ParameterIR, ...]]] = []
        for variable in task.variables:
            references = distribution_dependencies(variable)
            unknown = sorted(references - model_parameters)
            if unknown:
                raise ValueError(
                    "ensemble distributions reference unknown parameter(s): "
                    f"{unknown!r}"
                )
            parameters, _ = _distribution_parameter_plan(
                model, formulas, references, overridden_names
            )
            plans.append((variable, parameters))
            overridden_names.add(variable.parameter)

        rng = np.random.default_rng(
            task.seed if task.seed is not None else DEFAULT_MONTE_CARLO_SEED
        )
        sampled = {name: np.empty(row_count, dtype=float) for name in names}
        for index in range(row_count):
            overrides = {
                name: float(values[index]) for name, values in parameter_table.items()
            }
            for variable, parameters in plans:
                environment = _distribution_environment(parameters, overrides)
                value = float(
                    _sample_montecarlo_variable(rng, variable, environment, 1)[0]
                )
                if not np.isfinite(value):
                    raise ValueError("ensemble distribution produced a nonfinite draw")
                overrides[variable.parameter] = value
                sampled[variable.parameter][index] = value
        parameter_table.update(sampled)
    with _prepare_task_native_model(model, solver_options, numeric_plan) as native:
        metric_values = _evaluate_parameter_table(
            model,
            task.metrics,
            parameter_table,
            metric_times=task.metric_times,
            dose=dose,
            metric_options=metric_options,
            solver_options=solver_options,
            numeric_plan=numeric_plan,
            compile_metrics=compile_metrics,
            native_model=native,
        )

    stochastic_readout = has_random_outputs(model, task.metrics)
    return EnsembleResult(
        parameter_table=parameter_table,
        metric_values=metric_values,
        metric_summary=_metric_summary(
            metric_values,
            {metric.name: metric.resolved_unit for metric in task.metrics},
        ),
        row_count=row_count,
        metric_units={metric.name: metric.resolved_unit for metric in task.metrics},
        parameter_units=_parameter_units(model, parameter_table),
        run_metadata=_analysis_run_metadata(
            model,
            prepared_rhs=use_prepared_rhs,
            solver_options=solver_options,
            seed=(task.seed if task.seed is not None else DEFAULT_MONTE_CARLO_SEED)
            if task.variables
            else 0
            if stochastic_readout
            else None,
            output_stream=ENSEMBLE_OUTPUT_STREAM_POLICY if stochastic_readout else None,
        ),
    )


def _prepare_task_native_model(
    model: ModelIR,
    solver_options: MetricSolverOptions | None,
    numeric_plan: NumericPlan | None,
    *,
    cache_root: Path | None = None,
) -> AbstractContextManager[NativeOdeModel | None]:
    if not isinstance(solver_options, NativeValueSolverOptions):
        return nullcontext(None)
    if numeric_plan is not None:
        raise ValueError(
            "native solver options cannot be combined with use_prepared_rhs"
        )
    return prepare_native_metric_model(model, solver_options, cache_root=cache_root)


def _evaluate_parameter_table(
    model: ModelIR,
    metrics: tuple[MetricIR, ...],
    parameter_table: Mapping[str, np.ndarray],
    *,
    metric_times: MetricTimesIR = (),
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    numeric_plan: NumericPlan | None = None,
    compile_metrics: bool = True,
    native_model: NativeOdeModel | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate metrics for an in-memory table of parameter vectors.

    Ensemble replay and sensitivity analysis both use this routine so that
    generated designs and imported parameter tables have identical model
    evaluation semantics. ``numeric_plan``/``compile_metrics`` opt into the
    A07 prepared-RHS path per row exactly as ``run_monte_carlo`` does; when
    ``numeric_plan`` is ``None`` the interpreted default path is used.
    """
    if not parameter_table:
        raise ValueError("parameter table must contain at least one parameter")
    names = tuple(parameter_table)
    arrays = {
        name: np.asarray(values, dtype=float)
        for name, values in parameter_table.items()
    }
    row_count = len(arrays[names[0]])
    if row_count == 0:
        raise ValueError("parameter table must contain at least one row")
    if any(values.ndim != 1 or len(values) != row_count for values in arrays.values()):
        raise ValueError(
            "parameter table columns must be one-dimensional and equal length"
        )
    metric_values = {
        metric.name: np.empty(row_count, dtype=float) for metric in metrics
    }
    for index in range(row_count):
        overrides = {name: float(arrays[name][index]) for name in names}
        values = _evaluate_task_metrics(
            model,
            metrics,
            overrides,
            metric_times=metric_times,
            dose=dose,
            metric_options=metric_options,
            solver_options=solver_options,
            numeric_plan=numeric_plan,
            compile_metrics=compile_metrics,
            output_seed=index,
            native_model=native_model,
        )
        for name, value in values.items():
            metric_values[name][index] = value
    return metric_values


class PredictiveTimeAxisError(ValueError):
    """A posterior draw does not cover the requested common time axis."""

    def __init__(
        self,
        draw_index: tuple[int, ...],
        missing_time: float | None,
        terminal: RootEventOccurrence | None,
    ) -> None:
        self.draw_index = draw_index
        self.missing_time = missing_time
        self.terminal_root = terminal
        message = (
            f"posterior draw at index {draw_index} "
            "does not cover the requested time axis"
        )
        if missing_time is not None:
            message += f". First missing time is {missing_time!r}"
        if terminal is not None:
            message += (
                f". Terminal root {terminal.name!r} occurred at {terminal.time!r}"
            )
        super().__init__(message)


def _binomial_trial_scalar(value: int | float) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("trials must contain nonnegative integers")
    if isinstance(value, (float, np.floating)) and (
        not np.isfinite(value) or value != np.floor(value)
    ):
        raise ValueError("trials must contain nonnegative integers")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("trials must contain nonnegative integers")
    count = int(value)
    if not 0 <= count <= np.iinfo(np.int64).max:
        raise ValueError(
            "trials must contain nonnegative integers in signed 64-bit range"
        )
    return count


def _binomial_trial_counts(
    trials: int | float | Sequence[int | float] | np.ndarray, time_count: int
) -> NDArray[np.int64]:
    if isinstance(trials, Sequence) and not isinstance(trials, (str, bytes)):
        if len(trials) != time_count:
            raise ValueError("trials must be scalar or match the time axis")
        # NumPy can promote mixed signed and unsigned scalars to float64.
        return np.fromiter(map(_binomial_trial_scalar, trials), dtype=np.int64)
    counts = np.asarray(trials)
    if counts.shape not in ((), (time_count,)):
        raise ValueError("trials must be scalar or match the time axis")
    if counts.dtype.kind == "f":
        values = np.asarray(counts, dtype=np.longdouble)
        valid = (
            np.isfinite(values)
            & (values == np.floor(values))
            & (values >= 0)
            & (values < np.longdouble(2**63))
        )
    elif counts.dtype.kind in {"i", "u"}:
        valid = (counts >= 0) & (counts <= np.iinfo(np.int64).max)
    else:
        raise ValueError("trials must contain nonnegative integers")
    if not np.all(valid):
        raise ValueError(
            "trials must contain nonnegative integers in signed 64-bit range"
        )
    return np.broadcast_to(counts.astype(np.int64), (time_count,))


def evaluate_posterior_predictions(
    model: ModelIR,
    parameter_draws: Mapping[str, Sequence[float] | np.ndarray],
    times: Sequence[float],
    *,
    outputs: Sequence[str] | None = None,
    include_observation_noise: bool = False,
    error_model: ErrorModelKind | str = ErrorModelKind.NORMAL,
    noise: (
        float
        | Sequence[float]
        | np.ndarray
        | Mapping[str, float | Sequence[float] | np.ndarray]
        | None
    ) = None,
    noise_proportional: (
        float
        | Sequence[float]
        | np.ndarray
        | Mapping[str, float | Sequence[float] | np.ndarray]
        | None
    ) = None,
    trials: int | float | Sequence[int | float] | np.ndarray | None = None,
    seed: int = 0,
    solver_options: ScipySolverOptions | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate latent or observation-scale outputs for posterior draws.

    Parameter arrays share an arbitrary leading sample shape, such as
    ``(draw,)`` or ``(chain, draw)``. Returned arrays preserve those axes and
    append the requested time axis. Observation-scale draws are opt-in and use
    the same residual-family definitions as estimation. ``noise`` and
    ``noise_proportional`` may be shared scales or mappings from output name
    to a scalar or posterior array.

    Every draw must yield all requested observation times. If a terminal root
    truncates a draw, raise `PredictiveTimeAxisError` before aggregating outputs.
    """
    from kinedym.backends.scipy import evaluate_outputs, solve_model

    sample_times = tuple(float(value) for value in times)
    arrays = {
        name: np.asarray(values, dtype=float)
        for name, values in parameter_draws.items()
    }
    shapes = {values.shape for values in arrays.values()}
    if (
        not arrays
        or len(shapes) != 1
        or any(values.ndim == 0 for values in arrays.values())
    ):
        raise ValueError("posterior parameter draws must be nonempty with equal shapes")
    sample_shape = shapes.pop()
    if not all(sample_shape):
        raise ValueError("posterior parameter draws must contain at least one draw")
    draw_count = int(np.prod(sample_shape))
    flattened = {name: values.reshape(-1) for name, values in arrays.items()}
    requested = tuple(outputs) if outputs is not None else None
    collected: dict[str, list[np.ndarray]] = {}
    for draw in range(draw_count):
        overrides = {name: float(values[draw]) for name, values in flattened.items()}
        solution = solve_model(
            model, sample_times, parameters=overrides, solver_options=solver_options
        )
        if not np.array_equal(solution.times, sample_times):
            missing_time = next(
                (
                    time
                    for index, time in enumerate(sample_times)
                    if index >= len(solution.times) or time != solution.times[index]
                ),
                None,
            )
            raise PredictiveTimeAxisError(
                tuple(int(index) for index in np.unravel_index(draw, sample_shape)),
                missing_time,
                terminal_root_occurrence(model, solution.root_events),
            )
        evaluated = evaluate_outputs(
            model,
            solution,
            parameters=overrides,
            seed=int(np.random.SeedSequence([seed, draw]).generate_state(1)[0]),
        )
        names = requested or tuple(evaluated)
        unknown = [name for name in names if name not in evaluated]
        if unknown:
            raise ValueError(f"unknown posterior prediction output(s): {unknown!r}")
        for name in names:
            collected.setdefault(name, []).append(evaluated[name])
    latent = {
        name: np.stack(values).reshape(*sample_shape, -1)
        for name, values in collected.items()
    }
    if not include_observation_noise:
        return latent

    kind = ErrorModelKind(error_model)
    rng = np.random.default_rng(seed)

    def sample_scale(
        value: (
            float
            | Sequence[float]
            | np.ndarray
            | Mapping[str, float | Sequence[float] | np.ndarray]
            | None
        ),
        name: str,
        output: str,
    ) -> np.ndarray:
        if value is None:
            raise ValueError(f"{name} is required for {kind.value} observation noise")
        if isinstance(value, Mapping):
            if output not in value:
                raise ValueError(f"{name} has no scale for output {output!r}")
            value = value[output]
        scale = np.asarray(value, dtype=float)
        if scale.ndim == 0:
            scale = np.full(sample_shape, float(scale))
        if scale.shape != sample_shape:
            raise ValueError(f"{name} must be scalar or match posterior sample shape")
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError(f"{name} must contain finite positive values")
        return scale[..., None]

    predictive: dict[str, np.ndarray] = {}
    for name, expected in latent.items():
        sigma = None
        sigma_proportional = None
        if kind in {
            ErrorModelKind.NORMAL,
            ErrorModelKind.LOGNORMAL,
            ErrorModelKind.PROPORTIONAL,
            ErrorModelKind.COMBINED,
        }:
            sigma = sample_scale(noise, "noise", name)
        if kind is ErrorModelKind.COMBINED:
            sigma_proportional = sample_scale(
                noise_proportional, "noise_proportional", name
            )
        match kind:
            case ErrorModelKind.NORMAL:
                assert sigma is not None
                predictive[name] = rng.normal(expected, sigma)
            case ErrorModelKind.LOGNORMAL:
                assert sigma is not None
                if np.any(expected <= 0.0):
                    raise ValueError(
                        "lognormal posterior prediction requires positive latent output"
                    )
                predictive[name] = rng.lognormal(np.log(expected), sigma)
            case ErrorModelKind.PROPORTIONAL:
                assert sigma is not None
                with np.errstate(over="ignore", under="ignore"):
                    scale = noise_scale(kind, expected, sigma, 0.0, np)
                if not np.all(np.isfinite(scale) & (scale > 0.0)):
                    raise ValueError(
                        "proportional posterior prediction requires nonzero latent "
                        "output and a finite positive scale. Use combined noise "
                        "when the latent output can be zero."
                    )
                predictive[name] = rng.normal(expected, scale)
            case ErrorModelKind.COMBINED:
                assert sigma is not None
                assert sigma_proportional is not None
                predictive[name] = rng.normal(
                    expected,
                    sigma + sigma_proportional * np.abs(expected),
                )
            case ErrorModelKind.POISSON:
                if np.any(expected < 0.0):
                    raise ValueError(
                        "poisson posterior prediction requires a nonnegative "
                        "latent output"
                    )
                predictive[name] = rng.poisson(expected)
            case ErrorModelKind.BERNOULLI:
                if np.any((expected < 0.0) | (expected > 1.0)):
                    raise ValueError(
                        "bernoulli posterior prediction requires latent probabilities"
                    )
                predictive[name] = rng.binomial(1, expected)
            case ErrorModelKind.BINOMIAL:
                if np.any((expected < 0.0) | (expected > 1.0)):
                    raise ValueError(
                        "binomial posterior prediction requires latent probabilities"
                    )
                if trials is None:
                    raise ValueError(
                        "trials is required for binomial observation noise"
                    )
                counts = _binomial_trial_counts(trials, len(sample_times))
                predictive[name] = rng.binomial(counts, expected)
    return predictive


def _task_metric_grid(
    model: ModelIR,
    metrics: Sequence[MetricIR],
    parameters: Mapping[str, float] | None = None,
    *,
    metric_times: MetricTimesIR = (),
    environment: Mapping[str, float] | None = None,
    max_points: int = DEFAULT_METRIC_MAX_POINTS,
) -> np.ndarray:
    """Required endpoints and point-metric times for one parameter draw.

    Curve metrics use the declared bounds and any point-metric times.
    Point-only metrics evaluate exactly at their requested times.
    """
    from kinedym.backends.scipy import eval_expression, parameter_environment

    env = (
        parameter_environment(model, parameters or {})
        if environment is None
        else environment
    )
    curve = any(metric.time is None for metric in metrics)
    if isinstance(metric_times, RegularMetricTimesIR):
        bounds = _regular_metric_bounds(
            metric_times, env, curve=curve, max_points=max_points
        )
    else:
        bounds = [float(eval_expression(time, env)) for time in metric_times]
    if any(not np.isfinite(value) or value < 0 for value in bounds):
        raise ValueError("metric schedule times must be finite and nonnegative")
    points = [
        float(eval_expression(metric.time, env))
        for metric in metrics
        if metric.time is not None
    ]
    if any(not np.isfinite(value) or value < 0 for value in points):
        raise ValueError("metric time must be finite and nonnegative")
    grid = np.unique([0.0, *points, *(bounds if curve else ())])
    if curve and grid[-1] == 0.0:
        raise ValueError(
            f"this task needs a positive solve horizon in [{model.time_unit}]. "
            f"Add `metric_times = until 1 [{model.time_unit}]` "
            "or a positive `at` metric."
        )
    return grid


def _regular_metric_bounds(
    schedule: RegularMetricTimesIR,
    environment: Mapping[str, float],
    *,
    curve: bool,
    max_points: int,
) -> list[float]:
    from kinedym.backends.scipy import eval_expression

    interval = float(eval_expression(schedule.every, environment))
    end = float(eval_expression(schedule.until, environment))
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("metric schedule interval must be finite and positive")
    if not math.isfinite(end) or end < 0:
        raise ValueError("metric schedule end time must be finite and nonnegative")
    if not curve or end == 0:
        return [end]
    ratio = end / interval
    if not math.isfinite(ratio):
        raise MetricConvergenceError("metric initial grid exceeds max_points")
    # Keep the exact end time even when the interval doesn't divide it.
    intervals = max(1, math.ceil(ratio - 1e-12 * max(1.0, ratio)))
    if intervals >= max_points:
        raise MetricConvergenceError("metric initial grid exceeds max_points")
    return [*(index * interval for index in range(1, intervals)), end]


def _evaluate_task_metrics(
    model: ModelIR,
    metrics: Sequence[MetricIR],
    overrides: Mapping[str, float],
    *,
    metric_times: MetricTimesIR = (),
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    numeric_plan: NumericPlan | None = None,
    compile_metrics: bool = True,
    output_seed: int = 0,
    native_model: NativeOdeModel | None = None,
) -> dict[str, float]:
    from kinedym.backends.dense_trajectory import DenseOutputOptions
    from kinedym.metric_resolution import resolve_metric_values

    values = resolve_metric_values(
        model,
        metrics,
        overrides,
        metric_times=metric_times,
        dose=dose,
        options=metric_options,
        solver_options=solver_options,
        numeric_plan=numeric_plan,
        compile_metrics=compile_metrics,
        output_seed=output_seed,
        native_model=native_model,
        dense_output=(
            DenseOutputOptions()
            if isinstance(solver_options, NativeValueSolverOptions)
            else None
        ),
    )
    # `resolve_metric_values` routes through `evaluate_metric`, which has
    # already applied `metric.result_scale`.
    return {name: float(value) for name, value in values.items() if value is not None}


def _preflight_task_metrics(metrics: Sequence[MetricIR], dose: float | None) -> None:
    from kinedym.pk_metrics import METRIC_FUNCTIONS

    dose_metrics = [
        metric.name
        for metric in metrics
        if metric.time is None and METRIC_FUNCTIONS[metric.function].needs_dose
    ]
    if dose_metrics and dose is None:
        msg = f"metric(s) {', '.join(dose_metrics)} require an explicit dose"
        raise ValueError(msg)
    if dose is not None and not np.isfinite(dose):
        raise ValueError("dose must be finite")


def _sample_montecarlo_variable(
    rng: np.random.Generator,
    variable: MonteCarloVariableIR,
    env: Mapping[str, float],
    samples: int,
) -> np.ndarray:
    family = variable.distribution
    schema = FORWARD_DISTRIBUTIONS.get(family)
    if schema is None:
        raise ValueError(f"unsupported monte carlo distribution {family!r}")
    if variable.arguments:
        raise ValueError(f"{family} arguments must be named")
    provided = set(variable.named_arguments)
    if family in {"lognormal", "trunclognormal"}:
        error = lognormal_keyword_error(provided, truncated=family == "trunclognormal")
        if error is not None:
            raise ValueError(error)
    elif (
        not schema.required <= provided or provided - schema.required - schema.optional
    ):
        raise ValueError(
            f"{family} requires named arguments: {', '.join(sorted(schema.required))}"
        )
    parameters = {
        name: float(eval_expression(expression, env))
        for name, expression in variable.named_arguments.items()
    }
    if not all(np.isfinite(value) for value in parameters.values()):
        raise ValueError(f"{family} parameters must be finite")
    for name in schema.positive:
        if family in {"lognormal", "trunclognormal"}:
            continue  # Alternate keywords are normalized below.
        value = parameters[name]
        if family == "normal" and value == 0:
            continue  # Forward normal permits a deterministic draw.
        if value <= 0:
            raise ValueError(f"{family} argument {name!r} must be positive")
    if "lower" in parameters and "upper" in parameters:
        lower, upper = parameters["lower"], parameters["upper"]
        if lower > upper or (
            lower == upper and family not in {"uniform", "loguniform"}
        ):
            raise ValueError(f"{family} requires ordered lower and upper bounds")
    if family == "loguniform" and parameters["lower"] <= 0:
        raise ValueError("loguniform bounds must be positive")

    def named(name: str) -> float:
        return parameters[name]

    match variable.distribution:
        case "uniform":
            return rng.uniform(named("lower"), named("upper"), size=samples)
        case "loguniform":
            return np.exp(
                rng.uniform(
                    np.log(named("lower")), np.log(named("upper")), size=samples
                )
            )
        case "normal":
            return rng.normal(named("mean"), named("sd"), size=samples)
        case "cauchy":
            return named("scale") * rng.standard_cauchy(size=samples)
        case "student_t":
            return named("loc") + named("scale") * rng.standard_t(
                named("df"), size=samples
            )
        case "folded_student_t":
            df, loc, scale = named("df"), named("loc"), named("scale")
            return np.abs(loc + scale * rng.standard_t(df, size=samples))
        case "lognormal":
            params = normalize_lognormal_parameters(
                {name: named(name) for name in variable.named_arguments}
            )
            return rng.lognormal(params["meanlog"], params["sdlog"], size=samples)
        case "genlognormal":
            mean, sd_normal, sd_log = (
                named("mean"),
                named("sd_normal"),
                named("sd_log"),
            )
            if mean < 0 or sd_normal < 0:
                raise ValueError("genlognormal mean and normal SD must be nonnegative")
            spread = np.sqrt(np.exp(sd_log**2) * np.expm1(sd_log**2))
            shift = (sd_normal / spread) ** 2
            mu = np.log(mean + np.sqrt(mean**2 + shift))
            z = rng.normal(mu, spread, size=samples)
            return np.asarray((np.exp(z) - shift * np.exp(-z)) / 2, dtype=float)
        case "piecewise_density":
            minimum, left, right, maximum = (
                named("minimum"),
                named("left"),
                named("right"),
                named("maximum"),
            )
            if not minimum <= left <= right <= maximum or minimum == maximum:
                raise ValueError(
                    "piecewise_density requires minimum <= left <= right <= maximum "
                    "with minimum < maximum"
                )
            height = 2 / (maximum - minimum + right - left)
            left_area = (left - minimum) * height / 2
            right_start = left_area + (right - left) * height
            probabilities = rng.random(samples)
            values = np.empty(samples)
            rising = probabilities < left_area
            plateau = (probabilities >= left_area) & (probabilities < right_start)
            falling = ~(rising | plateau)
            values[rising] = minimum + np.sqrt(
                2 * probabilities[rising] * (left - minimum) / height
            )
            values[plateau] = left + (probabilities[plateau] - left_area) / height
            values[falling] = maximum - np.sqrt(
                2 * (1 - probabilities[falling]) * (maximum - right) / height
            )
            return values
        case "trunclognormal":
            from kinedym._truncated_lognormal import ScipyTruncatedLogNormal

            return np.asarray(
                ScipyTruncatedLogNormal(
                    normalize_truncated_lognormal_parameters(parameters)
                ).rvs(size=samples, random_state=rng),
                dtype=float,
            )
        case "truncnormal":
            from scipy.stats import truncnorm

            mean, sd = named("mean"), named("sd")
            lower = named("lower")
            upper = named("upper") if "upper" in variable.named_arguments else np.inf
            a, b = (lower - mean) / sd, (upper - mean) / sd
            return np.asarray(
                truncnorm.rvs(a, b, loc=mean, scale=sd, size=samples, random_state=rng),
                dtype=float,
            )
        case "beta" | "scaled_beta":
            alpha, beta = named("alpha"), named("beta")
            if variable.distribution == "beta":
                return rng.beta(alpha, beta, size=samples)
            lower, upper = named("lower"), named("upper")
            return lower + (upper - lower) * rng.beta(alpha, beta, size=samples)
        case "gamma":
            shape, rate = named("shape"), named("rate")
            return rng.gamma(shape, 1.0 / rate, size=samples)
        case "invgamma":
            shape, scale = named("shape"), named("scale")
            return scale / rng.standard_gamma(shape, size=samples)
        case "truncinvgamma":
            from scipy.stats import invgamma

            shape, scale = named("shape"), named("scale")
            lower, upper = named("lower"), named("upper")
            if lower < 0 or lower >= upper:
                raise ValueError("truncinvgamma requires 0 <= lower < upper")
            low_cdf = float(invgamma.cdf(lower, a=shape, scale=scale))
            high_cdf = float(invgamma.cdf(upper, a=shape, scale=scale))
            if high_cdf <= low_cdf:
                raise ValueError("truncinvgamma bounds contain no representable mass")
            probabilities = rng.uniform(low_cdf, high_cdf, size=samples)
            return np.asarray(
                invgamma.ppf(probabilities, a=shape, scale=scale), dtype=float
            )
        case "exponential":
            rate = named("rate")
            return rng.exponential(1.0 / rate, size=samples)
        case "halfnormal":
            sd = named("sd")
            return np.abs(rng.normal(0.0, sd, size=samples))
        case "halfcauchy":
            scale = named("scale")
            return np.abs(scale * rng.standard_cauchy(size=samples))
        case "poisson":
            rate = named("rate")
            if rate < 0:
                raise ValueError("poisson rate must be nonnegative")
            return rng.poisson(rate, size=samples).astype(float)
        case "binomial":
            probability, trials = named("probability"), named("trials")
            if not 0 <= probability <= 1 or trials < 0 or not trials.is_integer():
                raise ValueError(
                    "binomial requires probability in [0, 1] and integer trials >= 0"
                )
            return rng.binomial(int(trials), probability, size=samples).astype(float)
        case "negative_binomial":
            failures, probability = named("failures"), named("probability")
            if failures < 0 or not 0 <= probability < 1:
                raise ValueError(
                    "negative_binomial requires failures >= 0 and probability in [0, 1)"
                )
            if failures == 0 or probability == 0:
                return np.zeros(samples)
            return rng.negative_binomial(
                failures, 1 - probability, size=samples
            ).astype(float)
        case "binomial_beta":
            expectation, alpha, beta = (
                named("expectation"),
                named("alpha"),
                named("beta"),
            )
            if expectation < 0:
                raise ValueError("binomial_beta expectation must be nonnegative")
            trials = int(expectation * (1 + beta / alpha))
            probabilities = rng.beta(alpha, beta, size=samples)
            return rng.binomial(trials, probabilities).astype(float)
    msg = f"unsupported monte carlo distribution {variable.distribution!r}"
    raise ValueError(msg)


def _chain_convergence_diagnostics(chains: np.ndarray) -> tuple[float, float]:
    from kinedym.hierarchical import _arviz_diagnostics

    diagnostics = _arviz_diagnostics({"value": chains})
    r_hat = diagnostics.r_hat.get("value")
    ess = diagnostics.bulk_ess.get("value")
    if r_hat is None or ess is None:
        raise ValueError("at least two chains with four draws are required")
    return r_hat, ess


def run_sensitivity_analysis(
    model: ModelIR,
    task: SensitivityTaskIR,
    *,
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    use_prepared_rhs: bool = False,
    compile_metrics: bool = True,
) -> SensitivityAnalysisResult:
    """Sobol or Morris sensitivity analysis: sample the varied parameters with
    SALib and evaluate every metric on each design row.

    Continuous ODEs reuse one compiled LSODA model across rows by default.

    ``use_prepared_rhs`` and ``compile_metrics`` are the same explicit,
    off-by-default experimental knobs as ``run_monte_carlo`` (plan task A07):
    build the A05 layout once for ``model`` and compile a fresh A06 RHS per
    design row instead of interpreting the model on every solve. Only smooth,
    continuous, event-free models support it -- ``build_numeric_plan`` raises
    ``NumericPlanError`` otherwise, which propagates rather than silently
    falling back to the default path. Opting in never changes which metrics or
    sensitivity indices are computed, only how each trajectory is solved.
    """
    if task.morris_confirmation is not None:
        raise ValueError(
            "Morris confirmation tasks require run_morris_population_confirmation"
        )
    if task.sobol_replicates is not None or task.sobol_workers != 1:
        raise ValueError("replicated Sobol tasks require run_replicated_sobol_analysis")
    uncertainty = SensitivityUncertaintySettings(
        task.bootstrap_resamples, task.confidence_level
    )
    if task.method not in (SensitivityMethod.SOBOL, SensitivityMethod.MORRIS):
        msg = "only Sobol and Morris sensitivity analysis are implemented"
        raise NotImplementedError(msg)
    if not task.parameters:
        msg = "sensitivity analysis requires at least one varied parameter"
        raise ValueError(msg)
    if not task.metrics:
        msg = "sensitivity analysis requires at least one metric"
        raise ValueError(msg)
    if len({parameter.name for parameter in task.parameters}) != len(task.parameters):
        raise ValueError("sensitivity parameter names must be unique")
    if len({metric.name for metric in task.metrics}) != len(task.metrics):
        raise ValueError("sensitivity metric names must be unique")
    if task.morris is not None and task.method is not SensitivityMethod.MORRIS:
        raise ValueError("Morris design controls require method = morris")
    if task.sobol is not None and task.method is not SensitivityMethod.SOBOL:
        raise ValueError("Sobol design controls require method = sobol")
    parameters = tuple(parameter.name for parameter in task.parameters)
    grouping = resolve_sensitivity_groups(parameters, task.groups)
    group_count = len(grouping.names) if grouping is not None else None
    sobol_settings = task.sobol or SobolDesignSettings()
    sobol_plan = (
        sobol_settings.resolve(
            task.samples,
            len(task.parameters),
            len(task.metrics),
            group_count=group_count,
        )
        if task.method is SensitivityMethod.SOBOL
        else None
    )
    morris_settings = task.morris or MorrisDesignSettings()
    morris_plan = (
        morris_settings.resolve(
            task.samples,
            len(task.parameters),
            len(task.metrics),
            group_count=group_count,
        )
        if task.method is SensitivityMethod.MORRIS
        else None
    )
    _preflight_task_metrics(task.metrics, dose)

    solver_options, metric_options = _forward_task_numerics(
        model, task, solver_options, metric_options, use_prepared_rhs=use_prepared_rhs
    )
    numeric_plan = None
    if use_prepared_rhs:
        from kinedym.backends.numeric_plan import build_prepared_rhs_plan

        numeric_plan = build_prepared_rhs_plan(model)

    if task.seed is None:
        # Stay within the exact-integer range of both DSL literals and JSON.
        task = replace(task, seed=secrets.randbits(53))
    problem = _salib_problem(model, task)
    if grouping is not None:
        problem["groups"] = list(grouping.parameter_groups)
    if task.method is SensitivityMethod.SOBOL:
        from SALib.sample import sobol as sobol_sample

        samples = (
            grouped_sobol_samples(problem, grouping, sobol_plan, task.seed)
            if grouping is not None and sobol_plan is not None
            else sobol_sample.sample(
                problem,
                task.samples,
                calc_second_order=sobol_settings.calc_second_order,
                seed=task.seed,
            )
        )
    else:
        from SALib.sample import morris as morris_sample

        samples = morris_sample.sample(
            problem,
            task.samples,
            num_levels=morris_settings.num_levels,
            optimal_trajectories=(
                morris_settings.optimal_trajectories
                if morris_plan is not None and morris_plan.optimization != "none"
                else None
            ),
            local_optimization=morris_settings.local_optimization,
            seed=task.seed,
        )
    bounds = tuple((row[0], row[1]) for row in problem["bounds"])
    morris_design = (
        (
            grouped_morris_design(samples, parameters, morris_plan, bounds, grouping)
            if grouping is not None
            else morris_design_provenance(samples, parameters, morris_plan, bounds)
        )
        if morris_plan is not None
        else None
    )
    sobol_design = (
        (
            grouped_sobol_design(samples, parameters, sobol_plan, bounds, grouping)
            if grouping is not None
            else sobol_design_provenance(samples, parameters, sobol_plan, bounds)
        )
        if sobol_plan is not None
        else None
    )
    parameter_table = {
        parameter.name: np.asarray(samples[:, index], dtype=float)
        for index, parameter in enumerate(task.parameters)
    }
    with _prepare_task_native_model(model, solver_options, numeric_plan) as native:
        metric_values = _evaluate_parameter_table(
            model,
            task.metrics,
            parameter_table,
            metric_times=task.metric_times,
            dose=dose,
            metric_options=metric_options,
            solver_options=solver_options,
            numeric_plan=numeric_plan,
            compile_metrics=compile_metrics,
            native_model=native,
        )
    results, estimator_settings = _sensitivity_metric_statistics(
        task, samples, metric_values, problem, grouping, uncertainty
    )
    return SensitivityAnalysisResult(
        task_name=task.name,
        method=task.method,
        parameter_names=tuple(parameter.name for parameter in task.parameters),
        metrics=results,
        sample_count=len(samples),
        samples=np.asarray(samples, dtype=float),
        metric_values=metric_values,
        grouping=grouping,
        morris_design=morris_design,
        sobol_design=sobol_design,
        estimator_settings=estimator_settings,
        run_metadata=_analysis_run_metadata(
            model,
            solver_options=solver_options,
            prepared_rhs=use_prepared_rhs,
            seed=task.seed,
            extra_packages=("SALib",),
        ),
    )


def _sensitivity_metric_statistics(
    task: SensitivityTaskIR,
    samples: NDArray[np.float64],
    metric_values: Mapping[str, NDArray[np.float64]],
    problem: SensitivityProblem,
    grouping: SensitivityGrouping | None,
    uncertainty: SensitivityUncertaintySettings,
) -> tuple[dict[str, SensitivityMetricResult], SensitivityEstimatorSettings]:
    """Analyze complete deterministic outputs with production bootstrap streams.

    Keeping this boundary independent of trajectory evaluation permits direct
    statistical qualification on exact analytic outputs. Public-engine bridge
    trials separately verify sampled rows, outputs, indices and intervals.
    """
    if (
        set(metric_values) != {metric.name for metric in task.metrics}
        or any(values.shape != (len(samples),) for values in metric_values.values())
        or len(samples) == 0
    ):
        raise ValueError("sensitivity metrics must match every retained design row")
    bootstrap_resamples = uncertainty.bootstrap_resamples
    confidence_level = uncertainty.confidence_level
    output_warnings: list[str] = []
    if bootstrap_resamples < DEFAULT_BOOTSTRAP_RESAMPLES:
        output_warnings.append(
            "small bootstrap budget; pointwise interval precision may be limited"
        )
    for name, values in metric_values.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"sensitivity metric {name!r} contains non-finite outputs; "
                "indices and confidence intervals cannot be estimated"
            )
        if np.all(values == values[0]):
            output_warnings.append(
                f"sensitivity metric {name!r} is constant; variance-based "
                "indices may be undefined"
            )
    bootstrap_streams = (
        dict(
            zip(
                sorted(metric_values),
                np.random.SeedSequence(task.seed).spawn(len(metric_values)),
                strict=True,
            )
        )
        if task.seed is not None
        else None
    )
    if task.method is SensitivityMethod.SOBOL:
        from SALib.analyze import sobol

        analysis_problem: SensitivityProblem = (
            problem
            if grouping is None
            else {
                "num_vars": len(grouping.names),
                "names": list(grouping.names),
                "bounds": [[0.0, 1.0] for _ in grouping.names],
            }
        )
        second_order = (task.sobol or SobolDesignSettings()).calc_second_order
        groups = analysis_problem["num_vars"]
        rows_per_point = (2 * groups if second_order else groups) + 2
        results = {}
        for name, values in metric_values.items():
            blocks = values.reshape(-1, rows_per_point)
            bases = np.concatenate((blocks[:, 0], blocks[:, -1]))
            if np.all(bases == bases[0]):
                results[name] = _undefined_sobol_metric(task, grouping, second_order)
                if not np.all(values == values[0]):
                    output_warnings.append(
                        f"sensitivity metric {name!r} has zero Sobol base variance"
                    )
                continue
            magnitude = float(np.max(np.abs(values)))
            safe_min = math.sqrt(np.finfo(float).tiny)
            safe_max = math.sqrt(np.finfo(float).max) / len(values)
            if (
                not safe_min <= magnitude <= safe_max
                or float(bases.max()) - float(bases.min()) < safe_min
            ):
                values = values / magnitude
            results[name] = _sobol_metric_result(
                sobol.analyze(
                    analysis_problem,
                    values,
                    calc_second_order=second_order,
                    num_resamples=bootstrap_resamples,
                    conf_level=confidence_level,
                    print_to_console=False,
                    # Separate bootstrap streams by metric. SALib 1.5.x checks
                    # `if seed`, so a Generator also preserves seed=0.
                    seed=(
                        np.random.Generator(np.random.PCG64(bootstrap_streams[name]))
                        if bootstrap_streams is not None
                        else None
                    ),
                ),
                task,
                grouping,
            )
    else:
        from SALib.analyze import morris

        results = {
            name: _morris_metric_result(
                morris.analyze(
                    problem,
                    samples,
                    values,
                    num_levels=(task.morris or MorrisDesignSettings()).num_levels,
                    num_resamples=bootstrap_resamples,
                    conf_level=confidence_level,
                    print_to_console=False,
                    seed=(
                        np.random.Generator(np.random.PCG64(bootstrap_streams[name]))
                        if bootstrap_streams is not None
                        else None
                    ),
                ),
                task,
                grouping,
            )
            for name, values in metric_values.items()
        }
    settings = SensitivityEstimatorSettings(
        base_sample_count=task.samples,
        evaluated_row_count=len(samples),
        bootstrap_resamples=bootstrap_resamples,
        confidence_level=confidence_level,
        salib_version=version("SALib"),
        seed=task.seed,
        warnings=tuple(output_warnings),
        bootstrap_streams=(
            tuple(
                SensitivityBootstrapStream(name, task.seed, stream.spawn_key)
                for name, stream in bootstrap_streams.items()
            )
            if bootstrap_streams is not None and task.seed is not None
            else ()
        ),
    )
    return results, settings


def _salib_problem(model: ModelIR, task: SensitivityTaskIR) -> SensitivityProblem:
    from kinedym.backends.scipy import eval_expression, parameter_environment

    env = parameter_environment(model, {})
    return {
        "num_vars": len(task.parameters),
        "names": [parameter.name for parameter in task.parameters],
        "bounds": [
            [
                eval_expression(parameter.lower, env),
                eval_expression(parameter.upper, env),
            ]
            for parameter in task.parameters
        ],
    }


def _undefined_sobol_metric(
    task: SensitivityTaskIR,
    grouping: SensitivityGrouping | None,
    second_order: bool,
) -> SensitivityMetricResult:
    if grouping is not None:
        effects = tuple(
            SobolGroupEffect(name, None, None, None, None) for name in grouping.names
        )
        pairs = (
            tuple(
                GroupInteraction(left, right, None, None)
                for left, right in combinations(grouping.names, 2)
            )
            if second_order
            else None
        )
        return SensitivityMetricResult(
            {},
            {},
            {},
            {},
            grouped=GroupedSobolResult(effects, pairs),
            unavailable_reason="zero_variance",
        )
    names = tuple(parameter.name for parameter in task.parameters)
    interactions = (
        SobolInteractions(
            tuple(
                SobolInteraction(left, right, None, None)
                for left, right in combinations(names, 2)
            )
        )
        if second_order
        else None
    )
    return SensitivityMetricResult(
        dict.fromkeys(names),
        dict.fromkeys(names),
        dict.fromkeys(names),
        dict.fromkeys(names),
        second_order=interactions,
        unavailable_reason="zero_variance",
    )


def _sobol_metric_result(
    analysis: dict[str, Any],
    task: SensitivityTaskIR,
    grouping: SensitivityGrouping | None = None,
) -> SensitivityMetricResult:
    if grouping is not None:
        enabled = (task.sobol or SobolDesignSettings()).calc_second_order
        return SensitivityMetricResult(
            {},
            {},
            {},
            {},
            grouped=grouped_sobol_result(
                np.asarray(
                    [analysis[key] for key in ("S1", "ST", "S1_conf", "ST_conf")],
                    dtype=float,
                ),
                np.asarray(analysis["S2"], dtype=float) if enabled else None,
                np.asarray(analysis["S2_conf"], dtype=float) if enabled else None,
                grouping,
            ),
        )
    names = [parameter.name for parameter in task.parameters]
    interactions = (
        sobol_interactions(
            np.asarray(analysis["S2"], dtype=float),
            np.asarray(analysis["S2_conf"], dtype=float),
            tuple(names),
        )
        if (task.sobol or SobolDesignSettings()).calc_second_order
        else None
    )
    return SensitivityMetricResult(
        second_order=interactions,
        first_order=dict(zip(names, map(float, analysis["S1"]), strict=True)),
        total_order=dict(zip(names, map(float, analysis["ST"]), strict=True)),
        first_order_confidence=dict(
            zip(names, map(float, analysis["S1_conf"]), strict=True)
        ),
        total_order_confidence=dict(
            zip(names, map(float, analysis["ST_conf"]), strict=True)
        ),
    )


def _morris_metric_result(
    analysis: dict[str, Any],
    task: SensitivityTaskIR,
    grouping: SensitivityGrouping | None = None,
) -> SensitivityMetricResult:
    if grouping is not None:
        return SensitivityMetricResult(
            {},
            {},
            {},
            {},
            grouped=grouped_morris_result(
                np.asarray(
                    [
                        analysis[key]
                        for key in ("mu", "mu_star", "sigma", "mu_star_conf")
                    ],
                    dtype=float,
                ),
                grouping,
            ),
        )
    names = [parameter.name for parameter in task.parameters]
    values = {
        key: dict(zip(names, map(float, analysis[key]), strict=True))
        for key in ("mu", "mu_star", "sigma", "mu_star_conf")
    }
    return SensitivityMetricResult(
        first_order={},
        total_order={},
        first_order_confidence={},
        total_order_confidence={},
        morris_mean=values["mu"],
        morris_mean_absolute=values["mu_star"],
        morris_sigma=values["sigma"],
        morris_mean_absolute_confidence=values["mu_star_conf"],
    )
