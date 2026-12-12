"""Process-isolated random-walk chains for self-contained density functions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import perf_counter

import cloudpickle
import numpy as np

from kinedym.chain_workers import map_chain_processes
from kinedym.hierarchy_moves import HierarchyShift
from kinedym.sampling import RandomWalkRun, run_random_walk_metropolis


@dataclass(frozen=True, slots=True)
class _ChainRequest:
    density_bytes: bytes
    initial: np.ndarray
    stream: np.random.SeedSequence | None
    index: int
    seed: int
    draws: int
    tune: int
    proposal_scale: float | np.ndarray
    target_accept_prob: float
    adaptation_rate: float
    adapt_covariance: bool
    initial_warmup_fraction: float
    block_warmup_fraction: float
    initial_position: np.ndarray | None
    proposal_blocks: tuple[tuple[int, ...], ...] | None
    initial_covariance: np.ndarray | None
    location_shifts: tuple[HierarchyShift, ...]
    continue_from: RandomWalkRun | None


@dataclass(frozen=True, slots=True)
class _ChainResult:
    index: int
    run: RandomWalkRun


def _sample_random_walk_chain(request: _ChainRequest) -> _ChainResult:
    loaded = cloudpickle.loads(request.density_bytes)
    if not callable(loaded):
        raise TypeError("chain worker received a non-callable density")

    def density(position: np.ndarray) -> float:
        return float(loaded(position))

    run = run_random_walk_metropolis(
        density,
        request.initial,
        draws=request.draws,
        tune=request.tune,
        chains=1,
        seed=request.seed,
        proposal_scale=request.proposal_scale,
        target_accept_prob=request.target_accept_prob,
        adaptation_rate=request.adaptation_rate,
        adapt_covariance=request.adapt_covariance,
        initial_warmup_fraction=request.initial_warmup_fraction,
        block_warmup_fraction=request.block_warmup_fraction,
        initial_positions=(
            request.initial_position[None, :]
            if request.initial_position is not None
            else None
        ),
        proposal_blocks=request.proposal_blocks,
        initial_covariance=request.initial_covariance,
        location_shifts=request.location_shifts,
        continue_from=request.continue_from,
        _chain_streams=(request.stream,) if request.stream is not None else None,
    )
    return _ChainResult(index=request.index, run=run)


def _stack_optional(
    runs: list[RandomWalkRun],
    getter: Callable[[RandomWalkRun], np.ndarray | None],
) -> np.ndarray | None:
    values = [getter(run) for run in runs]
    arrays = [value for value in values if isinstance(value, np.ndarray)]
    if len(arrays) == len(values):
        return np.concatenate(arrays, axis=0)
    if all(value is None for value in values):
        return None
    raise ValueError("random-walk optional chain field is inconsistent")


def _combine_runs(runs: list[RandomWalkRun], elapsed: float) -> RandomWalkRun:
    first = runs[0]

    def stack(getter: Callable[[RandomWalkRun], np.ndarray]) -> np.ndarray:
        return np.concatenate([getter(run) for run in runs], axis=0)

    if any(
        run.proposal_blocks != first.proposal_blocks
        or not np.array_equal(
            run.block_target_acceptance, first.block_target_acceptance
        )
        or run.warmup_schedule != first.warmup_schedule
        or run.kernel_frozen_before_retained != first.kernel_frozen_before_retained
        for run in runs
    ):
        raise ValueError("random-walk chain kernels differ")
    location_stats: dict[str, dict[str, np.ndarray]] | None = None
    if first.location_shift_stats is not None:
        all_stats = [run.location_shift_stats for run in runs]
        if any(stats is None for stats in all_stats):
            raise ValueError("random-walk location shift statistics are incomplete")
        location_stats = {}
        for move, fields in first.location_shift_stats.items():
            location_stats[move] = {}
            for name in fields:
                arrays = [stats[move][name] for stats in all_stats if stats is not None]
                location_stats[move][name] = np.concatenate(arrays, axis=0)
    return replace(
        first,
        samples=stack(lambda run: run.samples),
        acceptance_rate_by_chain=stack(lambda run: run.acceptance_rate_by_chain),
        acceptance_rate_by_coordinate=stack(
            lambda run: run.acceptance_rate_by_coordinate
        ),
        acceptance_rate_by_block=stack(lambda run: run.acceptance_rate_by_block),
        final_proposal_scale=stack(lambda run: run.final_proposal_scale),
        final_block_multiplier=stack(lambda run: run.final_block_multiplier),
        final_block_covariance=stack(lambda run: run.final_block_covariance),
        final_marginal_proposal_sd=stack(lambda run: run.final_marginal_proposal_sd),
        warmup_acceptance_rate_by_block=stack(
            lambda run: run.warmup_acceptance_rate_by_block
        ),
        retained_attempted_by_block=stack(lambda run: run.retained_attempted_by_block),
        retained_accepted_by_block=stack(lambda run: run.retained_accepted_by_block),
        retained_support_rejected_by_block=stack(
            lambda run: run.retained_support_rejected_by_block
        ),
        retained_solver_failed_by_block=stack(
            lambda run: run.retained_solver_failed_by_block
        ),
        covariance_samples_by_block=stack(lambda run: run.covariance_samples_by_block),
        nonfinite_proposals=stack(lambda run: run.nonfinite_proposals),
        logdensity_evaluations_by_chain=stack(
            lambda run: run.logdensity_evaluations_by_chain
        ),
        covariance_fallback_by_block=tuple(
            chain for run in runs for chain in run.covariance_fallback_by_block
        ),
        model_evaluations_by_chain=_stack_optional(
            runs, lambda run: run.model_evaluations_by_chain
        ),
        model_cache_hits_by_chain=_stack_optional(
            runs, lambda run: run.model_cache_hits_by_chain
        ),
        solver_failures_by_chain=_stack_optional(
            runs, lambda run: run.solver_failures_by_chain
        ),
        location_shift_stats=location_stats,
        chain_method="spawn_processes",
        elapsed_seconds=elapsed,
        rng_by_chain=tuple(rng for run in runs for rng in run.rng_by_chain),
        block_proposals_by_chain=tuple(
            proposal for run in runs for proposal in run.block_proposals_by_chain
        ),
    )


def _single_chain_run(run: RandomWalkRun, index: int) -> RandomWalkRun:
    """Preserve one chain's frozen proposal and RNG for process continuation."""
    if index < 0 or index >= run.samples.shape[0]:
        raise ValueError("random-walk chain index is out of range")

    def row(values: np.ndarray) -> np.ndarray:
        return values[index : index + 1].copy()

    def optional_row(values: np.ndarray | None) -> np.ndarray | None:
        return row(values) if values is not None else None

    location_stats = (
        {
            move: {name: row(values) for name, values in fields.items()}
            for move, fields in run.location_shift_stats.items()
        }
        if run.location_shift_stats is not None
        else None
    )
    return replace(
        run,
        samples=row(run.samples),
        acceptance_rate_by_chain=row(run.acceptance_rate_by_chain),
        acceptance_rate_by_coordinate=row(run.acceptance_rate_by_coordinate),
        acceptance_rate_by_block=row(run.acceptance_rate_by_block),
        final_proposal_scale=row(run.final_proposal_scale),
        final_block_multiplier=row(run.final_block_multiplier),
        final_block_covariance=row(run.final_block_covariance),
        final_marginal_proposal_sd=row(run.final_marginal_proposal_sd),
        warmup_acceptance_rate_by_block=row(run.warmup_acceptance_rate_by_block),
        retained_attempted_by_block=row(run.retained_attempted_by_block),
        retained_accepted_by_block=row(run.retained_accepted_by_block),
        retained_support_rejected_by_block=row(run.retained_support_rejected_by_block),
        retained_solver_failed_by_block=row(run.retained_solver_failed_by_block),
        covariance_samples_by_block=row(run.covariance_samples_by_block),
        covariance_fallback_by_block=(run.covariance_fallback_by_block[index],),
        nonfinite_proposals=row(run.nonfinite_proposals),
        logdensity_evaluations_by_chain=row(run.logdensity_evaluations_by_chain),
        model_evaluations_by_chain=optional_row(run.model_evaluations_by_chain),
        model_cache_hits_by_chain=optional_row(run.model_cache_hits_by_chain),
        solver_failures_by_chain=optional_row(run.solver_failures_by_chain),
        location_shift_stats=location_stats,
        rng_by_chain=(run.rng_by_chain[index],),
        block_proposals_by_chain=(run.block_proposals_by_chain[index],),
    )


def run_random_walk_processes(
    logdensity: Callable[[np.ndarray], float],
    initial_position: np.ndarray,
    *,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    workers: int,
    proposal_scale: float | np.ndarray = 1.0,
    target_accept_prob: float = 0.44,
    adaptation_rate: float = 1.0,
    adapt_covariance: bool = False,
    initial_warmup_fraction: float = 0.25,
    block_warmup_fraction: float = 0.25,
    initial_positions: np.ndarray | None = None,
    proposal_blocks: tuple[tuple[int, ...], ...] | None = None,
    initial_covariance: np.ndarray | None = None,
    location_shifts: tuple[HierarchyShift, ...] = (),
    continue_from: RandomWalkRun | None = None,
) -> RandomWalkRun:
    """Run independent chains with a serializable, self-contained density.

    Density state is copied into workers. Callers that require mutable
    evaluation counters, callbacks, or native targets must provide a sampler
    adapter that constructs those resources inside each process.
    """
    if chains < 2 or workers < 2 or workers > chains:
        raise ValueError("parallel random walk requires 2 <= workers <= chains")
    if initial_positions is not None and initial_positions.shape != (
        chains,
        len(initial_position),
    ):
        raise ValueError("initial_positions must have one vector per chain")
    if continue_from is not None and (
        tune != 0 or initial_positions is not None or initial_covariance is not None
    ):
        raise ValueError(
            "random-walk continuation requires tune=0 and saved starts/kernel"
        )
    if continue_from is not None and (
        continue_from.samples.shape[0] != chains
        or continue_from.samples.shape[2] != len(initial_position)
        or continue_from.seed != seed
    ):
        raise ValueError("random-walk continuation shape or seed differs")
    density_bytes = cloudpickle.dumps(logdensity)
    requests = [
        _ChainRequest(
            density_bytes=density_bytes,
            initial=initial_position,
            stream=stream if continue_from is None else None,
            index=index,
            seed=seed,
            draws=draws,
            tune=tune,
            proposal_scale=proposal_scale,
            target_accept_prob=target_accept_prob,
            adaptation_rate=adaptation_rate,
            adapt_covariance=adapt_covariance,
            initial_warmup_fraction=initial_warmup_fraction,
            block_warmup_fraction=block_warmup_fraction,
            initial_position=(
                initial_positions[index] if initial_positions is not None else None
            ),
            proposal_blocks=proposal_blocks,
            initial_covariance=initial_covariance,
            location_shifts=location_shifts,
            continue_from=(
                _single_chain_run(continue_from, index)
                if continue_from is not None
                else None
            ),
        )
        for index, stream in enumerate(np.random.SeedSequence(seed).spawn(chains))
    ]
    started = perf_counter()
    results = map_chain_processes(_sample_random_walk_chain, requests, workers=workers)
    if [result.index for result in results] != list(range(chains)):
        raise ValueError("random-walk chain process result order differs")
    return _combine_runs([result.run for result in results], perf_counter() - started)
