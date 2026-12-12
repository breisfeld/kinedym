"""Opt-in, experimental Sobol uncertainty across independent scrambled designs.

The estimator averages complete per-scramble Saltelli index estimates. Its
Student-t intervals describe between-scramble variation, not a bootstrap of
dependent rows. Finite-base-size ratio bias is not covered by those intervals.
D1e3 supports a bounded analytic setting; general coverage and the full D1
release gate remain open.
"""

from __future__ import annotations

import math
import secrets
from collections.abc import Iterable, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t as student_t

from kinedym.analysis import (
    _analysis_run_metadata,
    _evaluate_parameter_table,
    _forward_task_numerics,
    _preflight_task_metrics,
    _prepare_task_native_model,
    _salib_problem,
)
from kinedym.chain_workers import map_chain_processes
from kinedym.dataclass_identity import OMIT_WHEN_DEFAULT
from kinedym.instrumentation import (
    Counters,
    count_execution,
    execution_counting_active,
    record_parallel_dispatch_collected,
    record_parallel_dispatch_started,
    record_worker_counters,
)
from kinedym.ir import ModelIR, SensitivityMethod, SensitivityTaskIR
from kinedym.metric_resolution import MetricGridOptions
from kinedym.provenance import RunMetadata, json_ready
from kinedym.result_table import ResultTable, result_table
from kinedym.sensitivity_groups import (
    GroupedSobolDesign,
    SensitivityGrouping,
    SensitivityProblem,
    grouped_sobol_design,
    grouped_sobol_samples,
    resolve_sensitivity_groups,
)
from kinedym.sensitivity_options import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    SensitivityUncertaintySettings,
    SobolDesignPlan,
    SobolDesignSettings,
    validate_sobol_replication_budgets,
    validate_sobol_workers,
)
from kinedym.sobol_design import SobolDesignProvenance, sobol_design_provenance
from kinedym.stochastic_outputs import has_random_outputs

if TYPE_CHECKING:
    from pathlib import Path

    from kinedym.backends.native_ode import NativeOdeModel
    from kinedym.backends.numeric_plan import NumericPlan
    from kinedym.metric_resolution import MetricSolverOptions

REPLICATED_SOBOL_SCHEMA = "kinedym.replicated-sobol/v1"
REPLICATE_STREAM_POLICY = "sobol-scramble-seedsequence-64/v1"
REPLICATED_SOBOL_POINT_ESTIMATOR = "mean-of-per-scramble-saltelli-indices/v1"
REPLICATED_SOBOL_INTERVAL_METHOD = "between-scramble-student-t/v1"
# A separate SeedSequence namespace leaves all historical sampling streams alone.
_STREAM_DOMAIN = 41032
_WARNINGS = (
    "Experimental replicated Sobol intervals; D1 coverage qualification remains open.",
    "Pointwise Student-t intervals are approximate, not simultaneous intervals.",
    "The mean of finite-design index ratios can be biased; intervals do not "
    "bound finite-base-size bias. Increase base size separately from replicate count.",
    "Zero observed replicate spread alone does not establish exactness or coverage.",
)


@dataclass(frozen=True, slots=True)
class ReplicatedSobolRequest:
    """Explicit opt-in budgets for tracked Sobol execution; no automatic selection.

    Confidence, seed, groups and metrics still come from the declared Sobol task.
    Base samples are PER scramble. Neither budget has an implicit default.
    """

    base_samples: int
    replicates: int
    workers: int = 1

    def __post_init__(self) -> None:
        validate_sobol_replication_budgets(self.base_samples, self.replicates)
        validate_sobol_workers(self.workers)

    def configure(self, task: SensitivityTaskIR) -> SensitivityTaskIR:
        configured = replace(
            task, samples=self.base_samples, sobol_workers=self.workers
        )
        sobol_replication_plan(configured, replicates=self.replicates)
        return configured


@dataclass(frozen=True, slots=True)
class SobolReplicationPlan:
    per_replicate: SobolDesignPlan
    replicates: int

    @property
    def evaluated_rows(self) -> int:
        return self.replicates * self.per_replicate.evaluated_rows

    @property
    def retained_array_bytes(self) -> int:
        return self.replicates * self.per_replicate.retained_array_bytes

    @property
    def summary(self) -> tuple[str, ...]:
        return (
            f"Experimental Sobol: {self.replicates} independent scrambles; "
            f"{self.per_replicate.base_sample_count} base samples per scramble.",
            f"Expected model evaluation rows: {self.evaluated_rows}.",
            f"Retained numeric design/metric arrays: {self.retained_array_bytes:,} "
            "bytes (excludes provenance and JSON storage).",
            "Intervals use between-scramble variation; no bootstrap resamples.",
        )


@dataclass(frozen=True, slots=True)
class SobolReplicateStream:
    replicate: int
    spawn_key: tuple[int, ...]
    seed: int


@dataclass(frozen=True, slots=True)
class SobolReplicateEstimate:
    estimate: float | None
    standard_error: float | None
    confidence_half_width: float | None
    replicate_estimates: tuple[float | None, ...]


@dataclass(frozen=True, slots=True)
class ReplicatedSobolInteraction:
    label_a: str
    label_b: str
    result: SobolReplicateEstimate


@dataclass(frozen=True, slots=True)
class ReplicatedSobolMetric:
    first_order: dict[str, SobolReplicateEstimate]
    total_order: dict[str, SobolReplicateEstimate]
    second_order: tuple[ReplicatedSobolInteraction, ...] | None
    unavailable_reason: Literal["zero_variance"] | None = field(
        default=None, metadata=OMIT_WHEN_DEFAULT
    )


@dataclass(frozen=True, slots=True)
class ReplicatedSobolResult:
    task_name: str
    parameter_names: tuple[str, ...]
    grouping: SensitivityGrouping | None
    plan: SobolReplicationPlan
    root_seed: int
    streams: tuple[SobolReplicateStream, ...]
    confidence_level: float
    metrics: dict[str, ReplicatedSobolMetric]
    samples: NDArray[np.float64]
    metric_values: dict[str, NDArray[np.float64]]
    designs: tuple[SobolDesignProvenance | GroupedSobolDesign, ...]
    run_metadata: RunMetadata
    packages: dict[str, str]
    warnings: tuple[str, ...]
    schema: str = REPLICATED_SOBOL_SCHEMA
    stream_policy: str = REPLICATE_STREAM_POLICY
    point_estimator: str = REPLICATED_SOBOL_POINT_ESTIMATOR
    interval_method: str = REPLICATED_SOBOL_INTERVAL_METHOD
    interval_scope: str = "pointwise"
    coverage_qualified: bool = False

    @property
    def sample_count(self) -> int:
        return self.plan.evaluated_rows

    def table(self, view: Literal["indices", "scrambles"] = "indices") -> ResultTable:
        """View effects and interactions, aggregated or by independent scramble."""

        def estimates() -> Iterator[
            tuple[str, str, str | None, str, SobolReplicateEstimate]
        ]:
            for name, metric in self.metrics.items():
                for statistic, effects in (
                    ("first_order", metric.first_order),
                    ("total_order", metric.total_order),
                ):
                    for label, effect in effects.items():
                        yield name, label, None, statistic, effect
                for pair in metric.second_order or ():
                    yield name, pair.label_a, pair.label_b, "second_order", pair.result

        columns = ("metric", "input", "input_b", "statistic")
        if view == "scrambles":
            return result_table(
                (*columns, "scramble", "estimate"),
                (
                    (name, left, right, statistic, scramble, estimate)
                    for name, left, right, statistic, effect in estimates()
                    for scramble, estimate in enumerate(effect.replicate_estimates, 1)
                ),
            )
        return result_table(
            (*columns, "estimate", "standard_error", "confidence_half_width"),
            (
                (
                    name,
                    left,
                    right,
                    statistic,
                    effect.estimate,
                    effect.standard_error,
                    effect.confidence_half_width,
                )
                for name, left, right, statistic, effect in estimates()
            ),
        )

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "task_name": self.task_name,
            "parameter_names": list(self.parameter_names),
            "grouping": json_ready(self.grouping),
            "plan": json_ready(self.plan),
            "sample_count": self.sample_count,
            "retained_array_bytes": self.plan.retained_array_bytes,
            "root_seed": self.root_seed,
            "stream_policy": self.stream_policy,
            "streams": json_ready(self.streams),
            "confidence_level": self.confidence_level,
            "point_estimator": self.point_estimator,
            "interval_method": self.interval_method,
            "interval_scope": self.interval_scope,
            "coverage_qualified": self.coverage_qualified,
            "degrees_of_freedom": self.plan.replicates - 1,
            "metrics": json_ready(self.metrics),
            "samples": json_ready(self.samples),
            "metric_values": json_ready(self.metric_values),
            "designs": json_ready(self.designs),
            "run_metadata": self.run_metadata.to_json(),
            "packages": self.packages,
            "warnings": list(self.warnings),
        }


def sobol_replication_plan(
    task: SensitivityTaskIR, *, replicates: int
) -> SobolReplicationPlan:
    """Validate the candidate's task and report cost before sampling or solving.

    ``task.samples`` is the base count *per scramble*, not a total budget.
    Bootstrap controls apply only to the legacy analysis and must be left at
    their default here; ``task.confidence_level`` controls the Student-t interval.
    """
    if (
        task.method is not SensitivityMethod.SOBOL
        or task.morris is not None
        or task.morris_confirmation is not None
    ):
        raise ValueError(
            "independent scrambles require a Sobol task without Morris controls"
        )
    validate_sobol_replication_budgets(task.samples, replicates)
    if task.sobol_replicates is not None and task.sobol_replicates != replicates:
        raise ValueError("replicated Sobol count conflicts with the declared task")
    if task.seed is not None and (
        isinstance(task.seed, bool) or not isinstance(task.seed, int) or task.seed < 0
    ):
        raise ValueError("replicated Sobol seed must be a nonnegative integer or None")
    SensitivityUncertaintySettings(task.bootstrap_resamples, task.confidence_level)
    if task.bootstrap_resamples != DEFAULT_BOOTSTRAP_RESAMPLES:
        raise ValueError(
            "bootstrap_resamples applies only to legacy bootstrap; leave it at "
            "its default for replicated Sobol"
        )
    parameters = tuple(p.name for p in task.parameters)
    metrics = tuple(m.name for m in task.metrics)
    if not parameters or not metrics:
        raise ValueError("replicated Sobol requires varied parameters and metrics")
    if len(set(parameters)) != len(parameters) or len(set(metrics)) != len(metrics):
        raise ValueError("sensitivity parameter names and metric names must be unique")
    if any(p.distribution != "uniform" for p in task.parameters):
        raise ValueError("replicated Sobol requires independent uniform parameters")
    grouping = resolve_sensitivity_groups(parameters, task.groups)
    plan = (task.sobol or SobolDesignSettings()).resolve(
        task.samples,
        len(parameters),
        len(metrics),
        group_count=len(grouping.names) if grouping is not None else None,
    )
    return SobolReplicationPlan(plan, replicates)


def _replicate_streams(root_seed: int, count: int) -> tuple[SobolReplicateStream, ...]:
    children = np.random.SeedSequence(root_seed, spawn_key=(_STREAM_DOMAIN,)).spawn(
        count
    )
    streams = tuple(
        SobolReplicateStream(
            i, child.spawn_key, int(child.generate_state(1, dtype=np.uint64)[0])
        )
        for i, child in enumerate(children)
    )
    if len({stream.seed for stream in streams}) != count:
        raise ValueError(
            "replicated Sobol scramble seeds collided; no designs executed"
        )
    return streams


def _index_vector(
    values: NDArray[np.float64], plan: SobolDesignPlan
) -> NDArray[np.float64] | None:
    """Saltelli first/pair and Jansen total formulas, with no row bootstrap."""
    # Scale before centering to avoid overflow for large finite output offsets.
    scale = float(np.max(np.abs(values)))
    if scale == 0 or np.all(values == values[0]):
        return None
    scaled = values / scale
    spread = float(np.std(scaled))
    if spread == 0 or not math.isfinite(spread):
        return None
    y = (scaled - np.mean(scaled)) / spread
    block = y.reshape(plan.base_sample_count, plan.rows_per_sample)
    a, b = block[:, 0], block[:, -1]
    denominator = float(np.var(np.concatenate((a, b))))
    if denominator <= 0 or not math.isfinite(denominator):
        return None
    count = plan.effective_group_count
    ab = block[:, 1 : 1 + count]
    first = np.mean(b[:, None] * (ab - a[:, None]), axis=0) / denominator
    total = 0.5 * np.mean((a[:, None] - ab) ** 2, axis=0) / denominator
    pairs: list[float] = []
    if plan.calc_second_order:
        ba = block[:, 1 + count : 1 + 2 * count]
        for left in range(count):
            for right in range(left + 1, count):
                joint = np.mean(ba[:, left] * ab[:, right] - a * b) / denominator
                pairs.append(float(joint - first[left] - first[right]))
    result = np.concatenate((first, total, np.asarray(pairs, dtype=float)))
    if not np.all(np.isfinite(result)):
        raise ValueError(
            "replicated Sobol index formula produced a non-finite estimate"
        )
    return result


def _replicated_sobol_statistics(
    task: SensitivityTaskIR,
    metric_values: Mapping[str, NDArray[np.float64]],
    plan: SobolReplicationPlan,
) -> tuple[dict[str, ReplicatedSobolMetric], tuple[str, ...]]:
    expected = (plan.replicates, plan.per_replicate.evaluated_rows)
    if set(metric_values) != {m.name for m in task.metrics} or any(
        values.shape != expected for values in metric_values.values()
    ):
        raise ValueError(
            "replicated Sobol metrics must retain every scramble and design row"
        )
    grouping = resolve_sensitivity_groups(
        tuple(p.name for p in task.parameters), task.groups
    )
    labels = (
        grouping.names
        if grouping is not None
        else tuple(p.name for p in task.parameters)
    )
    # isf avoids rounding (1 + confidence) / 2 to one near the upper boundary.
    critical = float(
        student_t.isf((1 - task.confidence_level) / 2, plan.replicates - 1)
    )
    if not math.isfinite(critical):
        raise ValueError(
            "confidence_level produces a non-finite Student-t critical value"
        )
    results: dict[str, ReplicatedSobolMetric] = {}
    warnings = list(_WARNINGS)
    width = 2 * len(labels) + (
        len(labels) * (len(labels) - 1) // 2
        if plan.per_replicate.calc_second_order
        else 0
    )
    for name in sorted(metric_values):
        values = metric_values[name]
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"sensitivity metric {name!r} contains non-finite outputs; "
                "no scrambles can be dropped"
            )
        vectors = [_index_vector(row, plan.per_replicate) for row in values]
        undefined = [i for i, vector in enumerate(vectors) if vector is None]
        if undefined:
            warnings.append(
                f"Metric {name!r} has undefined variance-based indices in "
                f"scrambles {undefined}; aggregate indices and intervals are "
                "undefined; no scrambles were dropped."
            )
        estimates: list[SobolReplicateEstimate] = []
        for column in range(width):
            retained = tuple(
                None if vector is None else float(vector[column]) for vector in vectors
            )
            if undefined:
                estimates.append(SobolReplicateEstimate(None, None, None, retained))
            else:
                points = np.asarray(retained, dtype=float)
                mean = float(np.mean(points))
                se = float(np.std(points, ddof=1) / math.sqrt(plan.replicates))
                half_width = critical * se
                if not all(math.isfinite(v) for v in (mean, se, half_width)):
                    raise ValueError(
                        "replicated Sobol aggregation produced a non-finite "
                        "estimate or interval"
                    )
                estimates.append(SobolReplicateEstimate(mean, se, half_width, retained))
        n = len(labels)
        pairs = None
        if plan.per_replicate.calc_second_order:
            pairs = tuple(
                ReplicatedSobolInteraction(a, b, estimate)
                for (a, b), estimate in zip(
                    ((labels[i], labels[j]) for i in range(n) for j in range(i + 1, n)),
                    estimates[2 * n :],
                    strict=True,
                )
            )
        results[name] = ReplicatedSobolMetric(
            dict(zip(labels, estimates[:n], strict=True)),
            dict(zip(labels, estimates[n : 2 * n], strict=True)),
            pairs,
            unavailable_reason="zero_variance" if undefined else None,
        )
    return results, tuple(warnings)


@dataclass(frozen=True, slots=True)
class _ScrambleRequest:
    model: ModelIR
    task: SensitivityTaskIR
    plan: SobolDesignPlan
    stream: SobolReplicateStream
    problem: SensitivityProblem
    bounds: tuple[tuple[float, float], ...]
    grouping: SensitivityGrouping | None
    dose: float | None
    metric_options: MetricGridOptions | None
    solver_options: MetricSolverOptions | None
    use_prepared_rhs: bool
    compile_metrics: bool
    collect_counters: bool
    cache_root: Path | None = None


@dataclass(frozen=True, slots=True)
class _ScrambleResult:
    replicate: int
    samples: NDArray[np.float64]
    metric_values: dict[str, NDArray[np.float64]]
    design: SobolDesignProvenance | GroupedSobolDesign
    counters: Counters | None = None


def _evaluate_scramble(
    request: _ScrambleRequest,
    numeric_plan: NumericPlan | None,
    native_model: NativeOdeModel | None,
) -> _ScrambleResult:
    from SALib.sample import sobol

    names = tuple(p.name for p in request.task.parameters)
    samples = np.empty((request.plan.evaluated_rows, len(names)), dtype=float)
    samples[:] = (
        grouped_sobol_samples(
            request.problem, request.grouping, request.plan, request.stream.seed
        )
        if request.grouping is not None
        else sobol.sample(
            request.problem,
            request.task.samples,
            calc_second_order=request.plan.calc_second_order,
            seed=request.stream.seed,
        )
    )
    design = (
        grouped_sobol_design(
            samples, names, request.plan, request.bounds, request.grouping
        )
        if request.grouping is not None
        else sobol_design_provenance(samples, names, request.plan, request.bounds)
    )
    values = _evaluate_parameter_table(
        request.model,
        request.task.metrics,
        {name: samples[:, column] for column, name in enumerate(names)},
        metric_times=request.task.metric_times,
        dose=request.dose,
        metric_options=request.metric_options,
        solver_options=request.solver_options,
        numeric_plan=numeric_plan,
        compile_metrics=request.compile_metrics,
        native_model=native_model,
    )
    for name, array in values.items():
        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"sensitivity metric {name!r} contains non-finite outputs "
                f"in scramble {request.stream.replicate}; no scrambles can be dropped"
            )
    return _ScrambleResult(request.stream.replicate, samples, values, design)


def _run_scramble_worker(request: _ScrambleRequest) -> _ScrambleResult:
    # Spawned children receive only detached model/options/stream data. Prepared
    # layouts and all solver contexts are constructed inside the owning child.
    with (
        count_execution() if request.collect_counters else nullcontext(None) as counters
    ):
        numeric_plan = None
        if request.use_prepared_rhs:
            from kinedym.backends.numeric_plan import build_prepared_rhs_plan

            numeric_plan = build_prepared_rhs_plan(request.model)
        with _prepare_task_native_model(
            request.model,
            request.solver_options,
            numeric_plan,
            cache_root=request.cache_root,
        ) as native:
            result = _evaluate_scramble(request, numeric_plan, native)
    return replace(result, counters=counters)


def run_replicated_sobol_analysis(
    model: ModelIR,
    task: SensitivityTaskIR,
    *,
    replicates: int,
    workers: int | None = None,
    dose: float | None = None,
    metric_options: MetricGridOptions | None = None,
    solver_options: MetricSolverOptions | None = None,
    use_prepared_rhs: bool = False,
    compile_metrics: bool = True,
) -> ReplicatedSobolResult:
    """Run the experimental direct Python API, preserving the legacy API.

    Every scramble is evaluated once. One worker retains serial execution; larger
    counts use spawned, supervised processes and preserve logical scramble order.
    Seeds are allocated before dispatch and never depend on worker count.
    Native LSODA shares one compiled artifact and each process owns its solver.
    Arrays retain axes (scramble, row, physical parameter) and
    (scramble, row). A failed solve propagates; nothing is dropped or retried.
    Seed=None generates and records a replayable root seed. This separate schema
    remains distinct from legacy sensitivity results. Tracked Runs opt in with
    ReplicatedSobolRequest or explicit DSL budgets; CLI, Workbench views and
    reports preserve that distinction. Scientific evidence remains limited to
    the frozen D1e3 analytic scope.
    """
    plan = sobol_replication_plan(task, replicates=replicates)
    selected_workers = task.sobol_workers if workers is None else workers
    validate_sobol_workers(selected_workers)
    if has_random_outputs(model, task.metrics):
        raise ValueError("replicated Sobol requires deterministic model outputs")
    _preflight_task_metrics(task.metrics, dose)
    root_seed = task.seed if task.seed is not None else secrets.randbits(128)
    streams = _replicate_streams(root_seed, replicates)
    names = tuple(p.name for p in task.parameters)
    grouping = resolve_sensitivity_groups(names, task.groups)
    problem = _salib_problem(model, task)
    if grouping is not None:
        problem["groups"] = list(grouping.parameter_groups)
    bounds = tuple((row[0], row[1]) for row in problem["bounds"])
    limits = np.asarray(bounds, dtype=float)
    if not np.all(np.isfinite(limits)) or np.any(limits[:, 1] <= limits[:, 0]):
        raise ValueError("replicated Sobol requires finite ordered parameter bounds")
    solver_options, metric_options = _forward_task_numerics(
        model, task, solver_options, metric_options, use_prepared_rhs=use_prepared_rhs
    )
    numeric_plan = None
    if use_prepared_rhs:
        from kinedym.backends.numeric_plan import build_prepared_rhs_plan

        numeric_plan = build_prepared_rhs_plan(model)

    designs: list[SobolDesignProvenance | GroupedSobolDesign] = []
    samples = np.empty(
        (replicates, plan.per_replicate.evaluated_rows, len(names)), dtype=float
    )
    values = {m.name: np.empty(samples.shape[:2], dtype=float) for m in task.metrics}
    requests = tuple(
        _ScrambleRequest(
            model,
            task,
            plan.per_replicate,
            stream,
            problem,
            bounds,
            grouping,
            dose,
            metric_options,
            solver_options,
            use_prepared_rhs,
            compile_metrics,
            selected_workers != 1 and execution_counting_active(),
        )
        for stream in streams
    )
    with _prepare_task_native_model(model, solver_options, numeric_plan) as native:
        results: Iterable[_ScrambleResult]
        if selected_workers == 1:
            results = (
                _evaluate_scramble(request, numeric_plan, native)
                for request in requests
            )
        else:
            if native is not None:
                root = native.share_compilation_cache()
                requests = tuple(
                    replace(request, cache_root=root) for request in requests
                )
            record_parallel_dispatch_started()
            results = map_chain_processes(
                _run_scramble_worker,
                requests,
                workers=min(selected_workers, replicates),
                fresh_process_per_chain=False,
            )
        for stream, result in zip(streams, results, strict=True):
            index = stream.replicate
            if result.replicate != index:
                raise RuntimeError("Sobol worker returned the wrong scramble identity")
            if result.counters is not None:
                record_worker_counters(result.counters)
            samples[index] = result.samples
            designs.append(result.design)
            for name, array in result.metric_values.items():
                values[name][index] = array
    if selected_workers != 1:
        record_parallel_dispatch_collected()
    metrics, output_warnings = _replicated_sobol_statistics(task, values, plan)
    return ReplicatedSobolResult(
        task.name,
        names,
        grouping,
        plan,
        root_seed,
        streams,
        task.confidence_level,
        metrics,
        samples,
        values,
        tuple(designs),
        _analysis_run_metadata(
            model,
            solver_options=solver_options,
            prepared_rhs=use_prepared_rhs,
            seed=root_seed,
            extra_packages=("SALib",),
        ),
        {name: version(name) for name in ("numpy", "scipy", "SALib")},
        output_warnings,
    )
