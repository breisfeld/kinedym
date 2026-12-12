"""Optional, zero-cost-when-disabled execution counters (plan tasks A03/E03).

Counts actual work -- `solve_model` calls and the underlying solver's own
`nfev`/`njev`/`nlu`, `_native_predictions` calls, output-extraction work,
prior-distribution *requests* versus actual *constructions* (the `lru_cache`
distinction: a request always happens, a construction only on a cache miss),
target-seam (`evaluate_target`) calls, group-cache hits at that seam, target-
level solver failures, and Monte Carlo metric-refinement solves versus
requested per-draw solves -- without changing any instrumented function's
output or behavior. Counting is off by default: each call site is a single
`is None` check against a `contextvars.ContextVar`, and nothing is logged
per RHS evaluation (the RHS callback itself is not instrumented here, only
whole-solve and whole-call boundaries).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field

__all__ = [
    "Counters",
    "count_execution",
    "execution_counting_active",
    "record_metric_compilation_fallback",
    "record_metric_refinement_solve",
    "record_native_metric_solve",
    "record_native_predictions_call",
    "record_output_extraction",
    "record_parallel_dispatch_collected",
    "record_parallel_dispatch_started",
    "record_prior_construction_call",
    "record_prior_distribution_construction",
    "record_requested_sample_solve",
    "record_solve_ivp_result",
    "record_solve_model_call",
    "record_target_evaluation",
    "record_target_group_cache_hit",
    "record_target_solver_failure",
    "record_worker_counters",
]


@dataclass
class Counters:
    """Recorded once per `count_execution()` block; never shared across blocks."""

    solve_model_calls: int = 0
    native_metric_solves: int = 0
    #: Number of internal `solve_ivp` invocations across all `solve_model`
    #: branches (unsegmented, segmented, root-event, discrete-anchor); a
    #: single `solve_model` call can make more than one of these.
    solve_ivp_segments: int = 0
    nfev: int = 0
    njev: int = 0
    nlu: int = 0
    native_predictions_calls: int = 0
    #: One per (time, output) entry `_native_predictions` extracts -- state
    #: outputs and derived-expression outputs alike. Not per-RHS-evaluation
    #: work; the observation-output extraction loop only, at its own
    #: whole-call boundary.
    output_extraction_evaluations: int = 0
    #: Every call to `_prior_scipy_distribution` ("how often is a prior
    #: requested"), hit or miss against `_prepared_prior_distribution`'s
    #: `lru_cache`. Named `prior_construction_calls` for backward
    #: compatibility with existing A04 evidence; despite the name this is a
    #: *request* count, not a construction count -- see
    #: `prior_distribution_constructions` for the latter.
    prior_construction_calls: int = 0
    #: Only incremented inside `_prepared_prior_distribution`'s own body,
    #: which `lru_cache` only calls on an actual miss -- the "actual
    #: distribution constructions" E03 asks be distinguished from the
    #: request count above.
    prior_distribution_constructions: int = 0
    #: Calls to the E02 seam (`evaluate_target`), independent of the
    #: production sampler's own per-chain `logdensity_evaluations`/
    #: `model_evaluations`/`model_cache_hits` result fields (which already
    #: cover a full `estimate_hierarchical_parameters` run); this covers
    #: isolated/benchmark use of the seam outside the sampler.
    target_evaluations: int = 0
    #: Groups served from `evaluate_target`'s own cache argument
    #: (`committed_position`/`committed_predictions`) instead of a fresh
    #: `_native_predictions` call, when using its cache-aware incremental
    #: path.
    target_group_cache_hits: int = 0
    #: `evaluate_target` calls that ended with `status == "solver_failed"`.
    target_solver_failures: int = 0
    #: One per Monte Carlo draw that reached `resolve_metric_values`.
    requested_sample_solves: int = 0
    #: Extra `solve_model` calls beyond the first per draw, made by
    #: `resolve_metric_values`'s cmax/tmax grid-refinement loop.
    metric_refinement_solves: int = 0
    #: Times `resolve_metric_values` fell back to the interpreter for a
    #: metric expression `compile_output_expression` couldn't compile (e.g.
    #: an unsupported builtin like `min`/`max`), keyed by metric name to its
    #: most recent `NumericRHSError` message. This is metric-level, not
    #: per-RHS-evaluation, so recording the reason string (not just a count)
    #: stays consistent with this module's "no per-RHS logging" rule.
    metric_compilation_fallbacks: dict[str, str] = field(default_factory=dict)
    #: In-flight or aborted parallel dispatches whose complete work counters
    #: have not been returned. Numeric counts alone are incomplete when nonzero.
    uncollected_parallel_dispatches: int = 0

    def add(self, other: Counters) -> None:
        self.solve_model_calls += other.solve_model_calls
        self.native_metric_solves += other.native_metric_solves
        self.solve_ivp_segments += other.solve_ivp_segments
        self.nfev += other.nfev
        self.njev += other.njev
        self.nlu += other.nlu
        self.native_predictions_calls += other.native_predictions_calls
        self.output_extraction_evaluations += other.output_extraction_evaluations
        self.prior_construction_calls += other.prior_construction_calls
        self.prior_distribution_constructions += other.prior_distribution_constructions
        self.target_evaluations += other.target_evaluations
        self.target_group_cache_hits += other.target_group_cache_hits
        self.target_solver_failures += other.target_solver_failures
        self.requested_sample_solves += other.requested_sample_solves
        self.metric_refinement_solves += other.metric_refinement_solves
        self.metric_compilation_fallbacks.update(other.metric_compilation_fallbacks)
        self.uncollected_parallel_dispatches += other.uncollected_parallel_dispatches


_active: ContextVar[Counters | None] = ContextVar(
    "kinedym_active_counters", default=None
)


@contextlib.contextmanager
def count_execution() -> Iterator[Counters]:
    """Yield a fresh `Counters`, active for instrumented calls in this block.

    Backed by a `ContextVar`, so nested or concurrent (e.g. per-thread or
    per-async-task) `count_execution()` blocks each see their own counters;
    it never changes any instrumented function's return value.
    """
    counters = Counters()
    token = _active.set(counters)
    try:
        yield counters
    finally:
        _active.reset(token)


def execution_counting_active() -> bool:
    return _active.get() is not None


def record_parallel_dispatch_started() -> None:
    counters = _active.get()
    if counters is not None:
        counters.uncollected_parallel_dispatches += 1


def record_parallel_dispatch_collected() -> None:
    counters = _active.get()
    if counters is not None:
        if counters.uncollected_parallel_dispatches < 1:
            raise RuntimeError("no parallel counter dispatch is awaiting collection")
        counters.uncollected_parallel_dispatches -= 1


def record_worker_counters(collected: Counters) -> None:
    counters = _active.get()
    if counters is not None:
        counters.add(collected)


def record_solve_model_call() -> None:
    counters = _active.get()
    if counters is not None:
        counters.solve_model_calls += 1


def record_native_metric_solve() -> None:
    counters = _active.get()
    if counters is not None:
        counters.native_metric_solves += 1


def record_solve_ivp_result(result: object) -> None:
    counters = _active.get()
    if counters is not None:
        counters.solve_ivp_segments += 1
        # scipy's OdeResult carries nfev/njev/nlu as numpy scalar types;
        # cast so Counters fields stay plain Python ints (JSON-serializable,
        # consistent equality/repr regardless of solver method).
        counters.nfev += int(getattr(result, "nfev", 0))
        counters.njev += int(getattr(result, "njev", 0))
        counters.nlu += int(getattr(result, "nlu", 0))


def record_native_predictions_call() -> None:
    counters = _active.get()
    if counters is not None:
        counters.native_predictions_calls += 1


def record_output_extraction(count: int = 1) -> None:
    counters = _active.get()
    if counters is not None:
        counters.output_extraction_evaluations += count


def record_prior_distribution_construction() -> None:
    counters = _active.get()
    if counters is not None:
        counters.prior_distribution_constructions += 1


def record_target_evaluation() -> None:
    counters = _active.get()
    if counters is not None:
        counters.target_evaluations += 1


def record_target_group_cache_hit(count: int = 1) -> None:
    counters = _active.get()
    if counters is not None:
        counters.target_group_cache_hits += count


def record_target_solver_failure() -> None:
    counters = _active.get()
    if counters is not None:
        counters.target_solver_failures += 1


def record_prior_construction_call() -> None:
    counters = _active.get()
    if counters is not None:
        counters.prior_construction_calls += 1


def record_requested_sample_solve() -> None:
    counters = _active.get()
    if counters is not None:
        counters.requested_sample_solves += 1


def record_metric_refinement_solve() -> None:
    counters = _active.get()
    if counters is not None:
        counters.metric_refinement_solves += 1


def record_metric_compilation_fallback(metric_name: str, reason: str) -> None:
    counters = _active.get()
    if counters is not None:
        counters.metric_compilation_fallbacks[metric_name] = reason
