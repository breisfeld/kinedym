"""Stage-synchronized joint Mici warmup with isolated native chain targets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cloudpickle
import mici
import numpy as np
from mici.errors import IntegratorError
from mici.matrices import PositiveDefiniteMatrix
from mici.states import ChainState

from kinedym.backends.native_gradient_target import NativeLognormalGradientTarget
from kinedym.backends.native_ode import NativeOdeNumericalError
from kinedym.chain_workers import map_chain_processes
from kinedym.hierarchical import PreparedEstimationTask
from kinedym.native_nuts import (
    NativeJointWarmup,
    NativeNutsContinuation,
    NativeNutsSolverOptions,
)


@dataclass(frozen=True, slots=True)
class _WarmupRequest:
    task_bytes: bytes
    options: NativeNutsSolverOptions
    initial: np.ndarray
    state: ChainState
    rng: np.random.Generator
    metric: PositiveDefiniteMatrix
    step_size: float | None
    index: int
    iterations: int
    max_tree_depth: int
    target_accept_prob: float
    dense_mass: bool
    adapt_metric: bool
    record_stats: bool
    artifact_cache_root: Path | None = None
    workdir: Path | None = None


@dataclass(frozen=True, slots=True)
class _WarmupResult:
    index: int
    state: ChainState
    rng: np.random.Generator
    adapter_states: tuple[dict[str, int | float | np.ndarray], ...]
    statistics: dict[str, np.ndarray]
    value_evaluations: int
    gradient_evaluations: int
    solver_failures: int
    solve_attempts: int
    artifact_identity: str


def _adapters(
    target_accept_prob: float, dense_mass: bool, adapt_metric: bool
) -> list[mici.adapters.Adapter]:
    adapters: list[mici.adapters.Adapter] = [
        mici.adapters.DualAveragingStepSizeAdapter(adapt_stat_target=target_accept_prob)
    ]
    if adapt_metric:
        adapters.append(
            mici.adapters.OnlineCovarianceMetricAdapter()
            if dense_mass
            else mici.adapters.OnlineVarianceMetricAdapter()
        )
    return adapters


def _sample_warmup_stage(request: _WarmupRequest) -> _WarmupResult:
    task = cloudpickle.loads(request.task_bytes)
    if not isinstance(task, PreparedEstimationTask):
        raise TypeError("joint warmup worker received an invalid task")
    options = request.options
    counts = {"value": 0, "gradient": 0, "solver_failures": 0}
    with NativeLognormalGradientTarget(
        task,
        cache_root=request.artifact_cache_root,
        workdir=request.workdir,
        rtol=options.rtol,
        atol=options.atol,
        sensitivity_rtol=options.sensitivity_rtol,
        sensitivity_atol=options.sensitivity_atol,
        sensitivity_linear_solver=options.sensitivity_linear_solver,
        max_step=options.max_step,
    ) as target:
        if not np.array_equal(target.layout.initial, request.initial):
            raise ValueError("worker initial position differs from parent")

        def value(q: np.ndarray) -> float:
            counts["value"] += 1
            try:
                return -target.log_density(q)
            except NativeOdeNumericalError as error:
                counts["solver_failures"] += 1
                raise IntegratorError(str(error)) from error

        def gradient(q: np.ndarray) -> tuple[np.ndarray, float]:
            counts["gradient"] += 1
            try:
                logp, grad = target.log_density_and_grad(q)
            except NativeOdeNumericalError as error:
                counts["solver_failures"] += 1
                raise IntegratorError(str(error)) from error
            return -grad, -logp

        system = mici.systems.EuclideanMetricSystem(
            value, metric=request.metric, grad_neg_log_dens=gradient
        )
        integrator = mici.integrators.LeapfrogIntegrator(system)
        if request.step_size is not None:
            integrator.step_size = request.step_size
        sampler = mici.samplers.DynamicMultinomialHMC(
            system, integrator, request.rng, max_tree_depth=request.max_tree_depth
        )
        integration = sampler.transitions["integration_transition"]
        momentum = sampler.transitions["momentum_transition"]
        adapters = _adapters(
            request.target_accept_prob, request.dense_mass, request.adapt_metric
        )
        state = request.state
        adapter_states = tuple(
            adapter.initialize(state, integration) for adapter in adapters
        )
        statistics = (
            {
                name: np.full(request.iterations, default, dtype=dtype)
                for name, (dtype, default) in integration.statistic_types.items()
            }
            if request.record_stats and integration.statistic_types is not None
            else {}
        )
        for iteration in range(request.iterations):
            state, _ = momentum.sample(state, request.rng)
            state, transition_stats = integration.sample(state, request.rng)
            for adapter, adapter_state in zip(adapters, adapter_states, strict=True):
                adapter.update(adapter_state, state, transition_stats, integration)
            for name, value_at_iteration in transition_stats.items():
                if name in statistics:
                    statistics[name][iteration] = value_at_iteration
        return _WarmupResult(
            index=request.index,
            state=state,
            rng=request.rng,
            adapter_states=adapter_states,
            statistics=statistics,
            value_evaluations=counts["value"],
            gradient_evaluations=counts["gradient"],
            solver_failures=counts["solver_failures"],
            solve_attempts=target.native.total_counters()["solve_attempts"],
            artifact_identity=target.native.artifact_identity,
        )


def warm_up_native_nuts_joint_processes(
    task: PreparedEstimationTask,
    initial: np.ndarray,
    *,
    initial_positions: np.ndarray | None = None,
    solver_options: NativeNutsSolverOptions,
    tune: int,
    chains: int,
    seed: int,
    workers: int,
    max_tree_depth: int,
    target_accept_prob: float,
    dense_mass: bool,
    artifact_identity: str,
    record_warmup_stats: bool = False,
    artifact_cache_root: Path | None = None,
) -> NativeJointWarmup:
    """Run Mici's warmup windows on workers and combine adapters centrally."""
    if tune < 1 or chains < 2 or workers < 2 or workers > chains:
        raise ValueError(
            "parallel joint warmup requires tune>=1 and 2<=workers<=chains"
        )
    if max_tree_depth < 1 or not 0 < target_accept_prob < 1:
        raise ValueError("invalid joint warmup sampler settings")
    if initial.ndim != 1 or not np.all(np.isfinite(initial)):
        raise ValueError("initial position must be a finite vector")
    if initial_positions is not None and (
        initial_positions.shape != (chains, initial.size)
        or not np.all(np.isfinite(initial_positions))
    ):
        raise ValueError(
            "initial_positions must be finite with shape (chains, dimensions)"
        )
    started = perf_counter()
    streams = np.random.SeedSequence(seed).spawn(2 * chains + 1)
    positions = (
        [position.copy() for position in initial_positions]
        if initial_positions is not None
        else [
            initial + np.random.default_rng(stream).normal(0.0, 0.015, initial.size)
            for stream in streams[:chains]
        ]
    )

    # The parent owns shared adaptation, while each worker owns an independent
    # native target. Momentum sampling depends on the metric only.
    def unused_value(q: np.ndarray) -> float:
        return float(np.dot(q, q) / 2)

    def unused_gradient(q: np.ndarray) -> tuple[np.ndarray, float]:
        return q, unused_value(q)

    system = mici.systems.EuclideanMetricSystem(
        unused_value, grad_neg_log_dens=unused_gradient
    )
    integrator = mici.integrators.LeapfrogIntegrator(system)
    base_rng = np.random.default_rng(streams[chains])
    sampler = mici.samplers.DynamicMultinomialHMC(
        system, integrator, base_rng, max_tree_depth=max_tree_depth
    )
    states = [ChainState(pos=position, mom=None, dir=1) for position in positions]
    for state in states:
        state.mom = system.sample_momentum(state, base_rng)
    bit_generator = base_rng.bit_generator
    if not isinstance(bit_generator, np.random.PCG64):
        raise TypeError("parallel joint warmup requires NumPy's default PCG64")
    rngs = [np.random.default_rng(bit_generator.jumped(i)) for i in range(chains)]
    all_adapters = _adapters(target_accept_prob, dense_mass, True)
    stages = mici.stagers.WindowedWarmUpStager().stages(
        tune,
        0,
        {"integration_transition": all_adapters},
        (),
        trace_warm_up=record_warmup_stats,
    )
    task_bytes = cloudpickle.dumps(task)
    value_count = 0
    gradient_count = 0
    failure_count = 0
    solve_attempts = 0
    stat_chunks: dict[str, list[list[np.ndarray]]] = {}
    for stage in stages.values():
        stage_adapters = tuple(stage.adapters["integration_transition"])
        adapt_metric = len(stage_adapters) == 2
        requests = [
            _WarmupRequest(
                task_bytes=task_bytes,
                options=solver_options,
                initial=initial,
                state=state,
                rng=rng,
                metric=system.metric,
                step_size=integrator.step_size,
                index=index,
                iterations=stage.n_iter,
                max_tree_depth=max_tree_depth,
                target_accept_prob=target_accept_prob,
                dense_mass=dense_mass,
                adapt_metric=adapt_metric,
                record_stats=record_warmup_stats,
                artifact_cache_root=artifact_cache_root,
            )
            for index, (state, rng) in enumerate(zip(states, rngs, strict=True))
        ]
        # Warmup targets are process-private; their sources remain parent-owned
        # so cancellation removes them after the complete worker tree is reaped.
        with TemporaryDirectory(prefix="kinedym-joint-warmup-") as temporary:
            results = map_chain_processes(
                _sample_warmup_stage,
                [
                    replace(request, workdir=Path(temporary) / str(request.index))
                    for request in requests
                ],
                workers=workers,
            )
        if [result.index for result in results] != list(range(chains)):
            raise ValueError("joint warmup worker result order differs")
        if any(result.artifact_identity != artifact_identity for result in results):
            raise ValueError("joint warmup worker artifact differs from parent")
        states = [result.state for result in results]
        rngs = [result.rng for result in results]
        integration = sampler.transitions["integration_transition"]
        for adapter_index, adapter in enumerate(stage_adapters):
            adapter.finalize(
                [result.adapter_states[adapter_index] for result in results],
                states,
                integration,
                rngs,
            )
        for chain, result in enumerate(results):
            value_count += result.value_evaluations
            gradient_count += result.gradient_evaluations
            failure_count += result.solver_failures
            solve_attempts += result.solve_attempts
            for name, values in result.statistics.items():
                if name not in stat_chunks:
                    stat_chunks[name] = [[] for _ in range(chains)]
                stat_chunks[name][chain].append(values)
    return NativeJointWarmup(
        continuations=tuple(
            NativeNutsContinuation(
                state=state,
                metric=system.metric,
                step_size=float(integrator.step_size),
                rng=np.random.default_rng(stream),
            )
            for state, stream in zip(states, streams[chains + 1 :], strict=True)
        ),
        warmup_stats=(
            {
                name: np.stack(
                    [np.concatenate(chain_chunks) for chain_chunks in by_chain]
                )
                for name, by_chain in stat_chunks.items()
            }
            if record_warmup_stats
            else None
        ),
        elapsed_seconds=perf_counter() - started,
        value_evaluations=value_count,
        gradient_evaluations=gradient_count,
        solver_failures=failure_count,
        solve_attempts=solve_attempts,
    )
