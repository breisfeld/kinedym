"""Isolated process execution for independently adapted native Mici chains."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
from typing import Literal, Self

import cloudpickle
import numpy as np

from kinedym.backends.native_gradient_target import NativeLognormalGradientTarget
from kinedym.chain_workers import ChainProcessSession, map_chain_processes
from kinedym.hierarchical import PreparedEstimationTask
from kinedym.native_chain_kernels import (
    NativeChainKernel,
    NativeHmcKernel,
    NativeNutsKernel,
    NativeRandomHmcKernel,
)
from kinedym.native_nuts import (
    NativeJointWarmup,
    NativeNutsContinuation,
    NativeNutsRun,
    NativeNutsSolverOptions,
    consecutive_precision_met,
    qualify_precision,
    run_native_nuts,
)


@dataclass(frozen=True, slots=True)
class _ChainRequest:
    task_bytes: bytes
    initial: np.ndarray
    start: np.ndarray | None
    stream: np.random.SeedSequence
    index: int
    solver_options: NativeNutsSolverOptions
    draws: int
    tune: int
    kernel: NativeChainKernel
    target_accept_prob: float
    dense_mass: bool
    convergence_rhat_max: float
    convergence_ess_min: float
    convergence_tail_ess_min: float
    convergence_mcse_sd_max: float
    record_warmup_stats: bool
    fixed_metric: np.ndarray | None
    continuation: NativeNutsContinuation | None
    capture_continuation: bool
    artifact_cache_root: Path | None = None
    workdir: Path | None = None


@dataclass(frozen=True, slots=True)
class _ChainResult:
    index: int
    process_id: int
    run: NativeNutsRun
    solve_attempts: int
    artifact_identity: str
    cpu_seconds: float
    peak_rss_mib: float | None
    cpu_affinity: tuple[int, ...]
    target_reused: bool = False


@dataclass(frozen=True, slots=True)
class NativeNutsProcessRun:
    """Combined chain output plus counters owned by child targets."""

    run: NativeNutsRun
    solve_attempts: int
    worker_process_ids: tuple[int, ...]
    artifact_identity: str
    chain_cpu_seconds: tuple[float, ...]
    worker_peak_rss_mib: tuple[float | None, ...]
    worker_cpu_affinity: tuple[tuple[int, ...], ...]
    worker_process_ids_by_round: tuple[tuple[int, ...], ...] = ()
    worker_target_reused_by_round: tuple[tuple[bool, ...], ...] = ()


class _NativeChainWorker:
    def __init__(self) -> None:
        self._targets: dict[
            int, tuple[_ChainRequest, NativeLognormalGradientTarget]
        ] = {}

    def __call__(self, payload: bytes) -> bytes:
        cpu_before = process_time()
        request: object = cloudpickle.loads(payload)
        if not isinstance(request, _ChainRequest):
            raise TypeError("native chain session received an invalid request")
        entry = self._targets.get(request.index)
        reused = entry is not None
        if entry is None:
            target = _create_native_target(request)
            self._targets[request.index] = request, target
        else:
            original, target = entry
            if (
                request.task_bytes != original.task_bytes
                or request.solver_options != original.solver_options
                or request.kernel != original.kernel
                or request.artifact_cache_root != original.artifact_cache_root
                or not np.array_equal(request.initial, original.initial)
            ):
                raise ValueError("native chain session target changed between rounds")
        return cloudpickle.dumps(
            _sample_native_target(
                request, target, cpu_before=cpu_before, target_reused=reused
            )
        )

    def close(self) -> None:
        for _request, target in self._targets.values():
            target.close()
        self._targets.clear()


class NativeChainProcessSession:
    """Fit-owned workers with a separate native target for each logical chain."""

    def __init__(
        self,
        task: PreparedEstimationTask,
        solver_options: NativeNutsSolverOptions,
        *,
        workers: int,
    ) -> None:
        self.task = task
        self.solver_options = solver_options
        self.workers = workers
        self.task_bytes = cloudpickle.dumps(task)
        self._processes = ChainProcessSession(_NativeChainWorker, workers=workers)
        # Parent ownership also removes sources left by forcibly killed workers.
        self._temporary = TemporaryDirectory[str](prefix="kinedym-chain-session-")

    def map(self, requests: list[_ChainRequest]) -> list[_ChainResult]:
        try:
            replies = self._processes.map(
                [
                    (
                        request.index,
                        cloudpickle.dumps(
                            replace(
                                request,
                                workdir=Path(self._temporary.name) / str(request.index),
                            )
                        ),
                    )
                    for request in requests
                ]
            )
            results: list[_ChainResult] = []
            for reply in replies:
                result: object = cloudpickle.loads(reply)
                if not isinstance(result, _ChainResult):
                    raise TypeError("native chain session received an invalid result")
                results.append(result)
            return results
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._processes.close()
        self._temporary.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:
        return None
    units_per_mib = 1024 * 1024 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units_per_mib


def _create_native_target(request: _ChainRequest) -> NativeLognormalGradientTarget:
    task = cloudpickle.loads(request.task_bytes)
    if not isinstance(task, PreparedEstimationTask):
        raise TypeError("chain worker received an invalid prepared task")
    options = request.solver_options
    return NativeLognormalGradientTarget(
        task,
        cache_root=request.artifact_cache_root,
        workdir=request.workdir,
        rtol=options.rtol,
        atol=options.atol,
        sensitivity_rtol=options.sensitivity_rtol,
        sensitivity_atol=options.sensitivity_atol,
        sensitivity_linear_solver=options.sensitivity_linear_solver,
        max_step=options.max_step,
        _consistent_hamiltonian_density=True,
    )


def _sample_native_chain(request: _ChainRequest) -> _ChainResult:
    cpu_before = process_time()
    with _create_native_target(request) as target:
        return _sample_native_target(request, target, cpu_before=cpu_before)


def _sample_native_target(
    request: _ChainRequest,
    target: NativeLognormalGradientTarget,
    *,
    cpu_before: float,
    target_reused: bool = False,
) -> _ChainResult:
    before = target.native.total_counters()["solve_attempts"]
    if not np.array_equal(target.layout.initial, request.initial):
        raise ValueError("worker initial position differs from parent")
    kernel = request.kernel
    sampler_kind: Literal["nuts", "hmc", "random_hmc"] = (
        "nuts"
        if isinstance(kernel, NativeNutsKernel)
        else "hmc"
        if isinstance(kernel, NativeHmcKernel)
        else "random_hmc"
    )
    run = run_native_nuts(
        target,
        request.initial,
        initial_positions=request.start[None, :] if request.start is not None else None,
        draws=request.draws,
        tune=request.tune,
        chains=1,
        seed=0,
        max_tree_depth=kernel.max_tree_depth
        if isinstance(kernel, NativeNutsKernel)
        else 1,
        target_accept_prob=request.target_accept_prob,
        dense_mass=request.dense_mass,
        max_draws=None,
        convergence_rhat_max=request.convergence_rhat_max,
        convergence_ess_min=request.convergence_ess_min,
        convergence_tail_ess_min=request.convergence_tail_ess_min,
        convergence_mcse_sd_max=request.convergence_mcse_sd_max,
        record_warmup_stats=request.record_warmup_stats,
        fixed_metric=request.fixed_metric,
        _sampler_kind=sampler_kind,
        _hmc_num_steps=kernel.num_steps
        if isinstance(kernel, NativeHmcKernel)
        else None,
        _hmc_trajectory_length=kernel.effective_trajectory_length
        if isinstance(kernel, NativeHmcKernel)
        else None,
        _hmc_step_size=kernel.step_size
        if isinstance(kernel, (NativeHmcKernel, NativeRandomHmcKernel))
        else None,
        _random_hmc_steps=kernel.step_bounds
        if isinstance(kernel, NativeRandomHmcKernel)
        else None,
        _chain_streams=(request.stream,),
        _chain_continuation=request.continuation,
        _capture_continuation=request.capture_continuation,
    )
    counters = target.native.total_counters()
    return _ChainResult(
        index=request.index,
        target_reused=target_reused,
        process_id=os.getpid(),
        run=run,
        solve_attempts=counters["solve_attempts"] - before,
        artifact_identity=target.native.artifact_identity,
        cpu_seconds=process_time() - cpu_before,
        peak_rss_mib=_peak_rss_mib(),
        cpu_affinity=(
            tuple(sorted(os.sched_getaffinity(0)))
            if hasattr(os, "sched_getaffinity")
            else ()
        ),
    )


def run_native_nuts_processes(
    task: PreparedEstimationTask,
    initial: np.ndarray,
    *,
    initial_positions: np.ndarray | None = None,
    solver_options: NativeNutsSolverOptions,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    workers: int,
    max_tree_depth: int,
    target_accept_prob: float,
    dense_mass: bool,
    convergence_rhat_max: float,
    convergence_ess_min: float,
    convergence_tail_ess_min: float,
    convergence_mcse_sd_max: float,
    positive_coordinate_indices: tuple[int, ...] = (),
    record_warmup_stats: bool = False,
    fixed_metric: np.ndarray | None = None,
    fresh_process_per_chain: bool = True,
    max_draws: int | None = None,
    joint_warmup: NativeJointWarmup | None = None,
    initial_continuations: tuple[NativeNutsContinuation, ...] | None = None,
    capture_continuation: bool = False,
    aggregate_counts: bool = False,
    artifact_cache_root: Path | None = None,
    process_session: NativeChainProcessSession | None = None,
) -> NativeNutsProcessRun:
    """Run isolated NUTS chains with the existing parallel-only contract."""
    if chains < 2 or workers < 2 or workers > chains:
        raise ValueError("parallel NUTS requires 2 <= workers <= chains")
    return run_native_chain_processes(
        task,
        initial,
        initial_positions=initial_positions,
        solver_options=solver_options,
        draws=draws,
        tune=tune,
        chains=chains,
        seed=seed,
        workers=workers,
        kernel=NativeNutsKernel(max_tree_depth),
        target_accept_prob=target_accept_prob,
        dense_mass=dense_mass,
        convergence_rhat_max=convergence_rhat_max,
        convergence_ess_min=convergence_ess_min,
        convergence_tail_ess_min=convergence_tail_ess_min,
        convergence_mcse_sd_max=convergence_mcse_sd_max,
        positive_coordinate_indices=positive_coordinate_indices,
        record_warmup_stats=record_warmup_stats,
        fixed_metric=fixed_metric,
        fresh_process_per_chain=fresh_process_per_chain,
        max_draws=max_draws,
        joint_warmup=joint_warmup,
        initial_continuations=initial_continuations,
        capture_continuation=capture_continuation,
        aggregate_counts=aggregate_counts,
        artifact_cache_root=artifact_cache_root,
        process_session=process_session,
    )


def run_native_chain_processes(
    task: PreparedEstimationTask,
    initial: np.ndarray,
    *,
    initial_positions: np.ndarray | None = None,
    solver_options: NativeNutsSolverOptions,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    workers: int,
    kernel: NativeChainKernel,
    target_accept_prob: float,
    dense_mass: bool,
    convergence_rhat_max: float,
    convergence_ess_min: float,
    convergence_tail_ess_min: float,
    convergence_mcse_sd_max: float,
    positive_coordinate_indices: tuple[int, ...] = (),
    record_warmup_stats: bool = False,
    fixed_metric: np.ndarray | None = None,
    fresh_process_per_chain: bool = True,
    max_draws: int | None = None,
    joint_warmup: NativeJointWarmup | None = None,
    initial_continuations: tuple[NativeNutsContinuation, ...] | None = None,
    capture_continuation: bool = False,
    aggregate_counts: bool = False,
    artifact_cache_root: Path | None = None,
    process_session: NativeChainProcessSession | None = None,
) -> NativeNutsProcessRun:
    """Run per-chain Mici adaptation with fresh native state in each process.

    Stream partitioning matches the corresponding serial kernel. The
    prepared task crosses the process boundary as data; live native contexts
    are constructed and closed within each worker. ``fresh_process_per_chain``
    controls whether a child process can handle another chain afterward.
    An explicit ``process_session`` retains per-chain targets on stable worker
    lanes instead; its owner must close it after all retained rounds complete.
    """
    if chains < 1 or workers < 1 or workers > chains:
        raise ValueError("native chain processes require 1 <= workers <= chains")
    if not isinstance(kernel, NativeNutsKernel) and (
        joint_warmup is not None or fixed_metric is not None
    ):
        raise ValueError("HMC processes do not support joint warmup or fixed metrics")
    if not isinstance(kernel, NativeNutsKernel) and record_warmup_stats:
        raise ValueError("HMC process warmup statistics are not yet supported")
    if initial.ndim != 1 or not np.all(np.isfinite(initial)):
        raise ValueError("initial position must be a finite vector")
    if (
        draws
        < (1 if initial_continuations is not None or joint_warmup is not None else 2)
        or tune < 1
    ):
        raise ValueError("draws>=2 (>=1 when continuing) and tune>=1 required")
    if initial_positions is not None and (
        initial_positions.shape != (chains, initial.size)
        or not np.all(np.isfinite(initial_positions))
    ):
        raise ValueError(
            "initial_positions must be finite with shape (chains, dimensions)"
        )
    if max_draws is not None and max_draws < draws:
        raise ValueError("max_draws must be at least draws")
    if joint_warmup is not None and len(joint_warmup.continuations) != chains:
        raise ValueError("joint warmup must supply one continuation per chain")
    if initial_continuations is not None and (
        len(initial_continuations) != chains or joint_warmup is not None
    ):
        raise ValueError("parallel continuations must match chains without warmup")
    if process_session is not None and (
        process_session.task is not task
        or process_session.solver_options != solver_options
        or process_session.workers != workers
    ):
        raise ValueError("native chain process session does not match this fit")
    task_bytes = (
        process_session.task_bytes
        if process_session is not None
        else cloudpickle.dumps(task)
    )
    streams = np.random.SeedSequence(seed).spawn(chains)
    started = perf_counter()
    continuations: list[NativeNutsContinuation | None] = (
        list(initial_continuations)
        if initial_continuations is not None
        else list(joint_warmup.continuations)
        if joint_warmup is not None
        else [None] * chains
    )
    sample_chunks: list[list[np.ndarray]] = [[] for _ in range(chains)]
    stat_chunks: dict[str, list[list[np.ndarray]]] = {}
    checkpoints = []
    process_ids_by_round: list[tuple[int, ...]] = []
    target_reused_by_round: list[tuple[bool, ...]] = []
    solve_attempts = 0
    value_counts = [0] * chains
    gradient_counts = [0] * chains
    failure_counts = [0] * chains
    cpu_seconds = [0.0] * chains
    peak_rss: list[float | None] = [None] * chains
    first_results: list[_ChainResult] | None = None
    artifact_identity: str | None = None
    total_draws = 0
    while True:
        count = min(draws, max_draws - total_draws) if max_draws is not None else draws
        requests = [
            _ChainRequest(
                task_bytes=task_bytes,
                initial=initial,
                start=(
                    initial_positions[index].copy()
                    if initial_positions is not None
                    else None
                ),
                stream=stream,
                index=index,
                solver_options=solver_options,
                draws=count,
                tune=1 if joint_warmup is not None else tune,
                kernel=kernel,
                target_accept_prob=target_accept_prob,
                dense_mass=dense_mass,
                convergence_rhat_max=convergence_rhat_max,
                convergence_ess_min=convergence_ess_min,
                convergence_tail_ess_min=convergence_tail_ess_min,
                convergence_mcse_sd_max=convergence_mcse_sd_max,
                record_warmup_stats=(
                    record_warmup_stats and joint_warmup is None and total_draws == 0
                ),
                fixed_metric=fixed_metric,
                continuation=continuations[index],
                capture_continuation=capture_continuation or max_draws is not None,
                artifact_cache_root=artifact_cache_root,
            )
            for index, stream in enumerate(streams)
        ]
        if process_session is not None:
            results = process_session.map(requests)
        else:
            # The parent releases generated sources after all supervised trees
            # have stopped, including workers killed before their finally block.
            with TemporaryDirectory(prefix="kinedym-fresh-chains-") as temporary:
                results = map_chain_processes(
                    _sample_native_chain,
                    [
                        replace(request, workdir=Path(temporary) / str(request.index))
                        for request in requests
                    ],
                    workers=workers,
                    fresh_process_per_chain=fresh_process_per_chain,
                )
        if [result.index for result in results] != list(range(chains)):
            raise ValueError("native chain process result order differs")
        if first_results is None:
            first_results = results
            artifact_identity = results[0].artifact_identity
        if any(result.artifact_identity != artifact_identity for result in results):
            raise ValueError("native chain artifacts differ across workers")
        if any(
            result.run.sample_stats.keys() != results[0].run.sample_stats.keys()
            for result in results
        ):
            raise ValueError("native chain statistics differ across workers")
        if stat_chunks and results[0].run.sample_stats.keys() != stat_chunks.keys():
            raise ValueError("native chain statistics differ between rounds")
        process_ids_by_round.append(tuple(result.process_id for result in results))
        target_reused_by_round.append(tuple(result.target_reused for result in results))
        for index, result in enumerate(results):
            sample_chunks[index].append(result.run.samples[0])
            for name, values in result.run.sample_stats.items():
                if name not in stat_chunks:
                    stat_chunks[name] = [[] for _ in range(chains)]
                stat_chunks[name][index].append(values[0])
            continuations[index] = result.run.continuation
            solve_attempts += result.solve_attempts
            value_counts[index] += result.run.value_evaluations[0]
            gradient_counts[index] += result.run.gradient_evaluations[0]
            failure_counts[index] += result.run.solver_failures[0]
            cpu_seconds[index] += result.cpu_seconds
            if result.peak_rss_mib is not None:
                previous_peak = peak_rss[index]
                peak_rss[index] = max(previous_peak or 0.0, result.peak_rss_mib)
        total_draws += count
        samples = np.stack([np.concatenate(chunks, axis=0) for chunks in sample_chunks])
        if max_draws is None:
            break
        if any(continuation is None for continuation in continuations):
            raise ValueError("native chain continuation state is incomplete")
        checkpoint = qualify_precision(
            samples,
            positive_coordinate_indices=positive_coordinate_indices,
            rhat_max=convergence_rhat_max,
            ess_min=convergence_ess_min,
            tail_ess_min=convergence_tail_ess_min,
            mcse_sd_max=convergence_mcse_sd_max,
        )
        checkpoints.append(
            replace(checkpoint, elapsed_seconds=perf_counter() - started)
        )
        if consecutive_precision_met(checkpoints) or total_draws >= max_draws:
            break
    if first_results is None or artifact_identity is None:
        raise ValueError("native chain workers produced no result")
    elapsed_seconds = perf_counter() - started
    stats = {
        name: np.stack([np.concatenate(chunks, axis=0) for chunks in chain_chunks])
        for name, chain_chunks in stat_chunks.items()
    }
    warmup = (
        joint_warmup.warmup_stats
        if joint_warmup is not None
        else {
            name: np.stack(
                [
                    result.run.warmup_stats[name][0]
                    for result in first_results
                    if result.run.warmup_stats is not None
                ]
            )
            for name in first_results[0].run.warmup_stats
        }
        if first_results[0].run.warmup_stats is not None
        else None
    )
    if record_warmup_stats and (
        warmup is None
        or (
            joint_warmup is None
            and any(result.run.warmup_stats is None for result in first_results)
        )
    ):
        raise ValueError("native chain warmup statistics are incomplete")
    joint_value = joint_warmup.value_evaluations if joint_warmup is not None else 0
    joint_gradient = (
        joint_warmup.gradient_evaluations if joint_warmup is not None else 0
    )
    joint_failures = joint_warmup.solver_failures if joint_warmup is not None else 0
    shared_counts = joint_warmup is not None or aggregate_counts
    captured = tuple(item for item in continuations if item is not None)
    if (capture_continuation or max_draws is not None) and len(captured) != chains:
        raise ValueError("parallel native continuation state is incomplete")
    run = NativeNutsRun(
        samples=samples,
        sample_stats=stats,
        warmup_stats=warmup,
        checkpoints=tuple(checkpoints),
        adapted_step_size=tuple(result.run.adapted_step_size[0] for result in results),
        elapsed_seconds=elapsed_seconds
        + (joint_warmup.elapsed_seconds if joint_warmup is not None else 0.0),
        value_evaluations=(joint_value + sum(value_counts),)
        if shared_counts
        else tuple(value_counts),
        gradient_evaluations=(joint_gradient + sum(gradient_counts),)
        if shared_counts
        else tuple(gradient_counts),
        solver_failures=(joint_failures + sum(failure_counts),)
        if shared_counts
        else tuple(failure_counts),
        evaluation_count_scope="all_chains" if shared_counts else "chain",
        continuations=(
            captured if capture_continuation or max_draws is not None else None
        ),
    )
    return NativeNutsProcessRun(
        run=run,
        solve_attempts=solve_attempts,
        worker_process_ids=process_ids_by_round[0],
        artifact_identity=artifact_identity,
        chain_cpu_seconds=tuple(cpu_seconds),
        worker_peak_rss_mib=tuple(peak_rss),
        worker_cpu_affinity=tuple(result.cpu_affinity for result in first_results),
        worker_process_ids_by_round=tuple(process_ids_by_round),
        worker_target_reused_by_round=tuple(target_reused_by_round),
    )
