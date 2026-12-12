"""History based differential evolution Metropolis for continuous targets.

The proposal, scale and tuning bands are adapted from PyMC 6.3.2's
DEMetropolisZ (Copyright 2020 The PyMC Developers,
``pymc/step_methods/metropolis.py``, Apache 2.0). The license and notices are
included in ``kinedym/licenses/PyMC-LICENSE``. The sampler here has a
plain NumPy log-density interface and independent, resumable chain streams.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from kinedym.estimation_qualification import PrecisionDecision


@dataclass(frozen=True, slots=True)
class DEMetropolisZRun:
    """Samples, diagnostics and complete state for deterministic continuation."""

    samples: np.ndarray
    accepted_by_draw: np.ndarray
    acceptance_rate_by_chain: np.ndarray
    warmup_acceptance_rate_by_chain: np.ndarray
    nonfinite_proposals: np.ndarray
    logdensity_evaluations_by_chain: np.ndarray
    model_evaluations_by_chain: np.ndarray | None
    model_cache_hits_by_chain: np.ndarray | None
    solver_failures_by_chain: np.ndarray | None
    noise_scale_by_chain: np.ndarray
    history_by_chain: tuple[np.ndarray, ...]
    current_logdensity_by_chain: np.ndarray
    rng_by_chain: tuple[np.random.Generator, ...]
    seed: int
    warmup: int
    elapsed_seconds: float
    chain_method: str = "serial"
    precision_history: tuple[PrecisionDecision, ...] = ()
    precision_draw_cap: int | None = None
    precision_stop_reason: str | None = None


def _tune_noise_scale(scale: float, acceptance: float) -> float:
    if acceptance < 0.001:
        return scale * 0.1
    if acceptance < 0.05:
        return scale * 0.5
    if acceptance < 0.2:
        return scale * 0.9
    if acceptance > 0.95:
        return scale * 10.0
    if acceptance > 0.75:
        return scale * 2.0
    if acceptance > 0.5:
        return scale * 1.1
    return scale


def run_demetropolisz(
    logdensity: Callable[[np.ndarray], float],
    initial_position: np.ndarray,
    *,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    initial_positions: np.ndarray | None = None,
    continue_from: DEMetropolisZRun | None = None,
    model_evaluation_count: Callable[[], int] | None = None,
    model_cache_hit_count: Callable[[], int] | None = None,
    solver_failure_count: Callable[[], int] | None = None,
    chain_start: Callable[[np.ndarray], None] | None = None,
    proposal_observer: Callable[[np.ndarray, bool], None] | None = None,
    retained_observer: Callable[[int, int, np.ndarray], None] | None = None,
    _chain_streams: tuple[np.random.SeedSequence, ...] | None = None,
) -> DEMetropolisZRun:
    """Run independent DEMetropolisZ chains, or extend a completed run.

    Warmup stores accepted states, including repeats. Its first 90% is
    discarded before retained sampling. Every retained state then joins the
    proposal history. A continuation preserves that history, the frozen noise
    scale and each chain's random stream; it rechecks the current target value
    once per chain before drawing new proposals.
    """
    if draws < 2 or chains < 1 or tune < 0:
        raise ValueError("DEMetropolisZ requires draws >= 2 and chains >= 1")
    if (continue_from is None and tune < 1) or (
        continue_from is not None and tune != 0
    ):
        raise ValueError("fresh runs require tune >= 1; continuations require tune=0")
    initial = np.asarray(initial_position, dtype=float)
    if initial.ndim != 1 or not initial.size or not np.all(np.isfinite(initial)):
        raise ValueError("initial_position must be a finite one-dimensional array")
    dimensions = initial.size
    if continue_from is None:
        if initial_positions is None:
            starts = np.broadcast_to(initial, (chains, dimensions)).copy()
        else:
            starts = np.asarray(initial_positions, dtype=float)
            if starts.shape != (chains, dimensions) or not np.all(np.isfinite(starts)):
                raise ValueError(
                    "initial_positions must be finite with shape (chains, dimensions)"
                )
        if _chain_streams is not None and len(_chain_streams) != chains:
            raise ValueError("one random stream is required for each chain")
        streams = (
            _chain_streams
            if _chain_streams is not None
            else tuple(np.random.SeedSequence(seed).spawn(chains))
        )
        rngs = tuple(np.random.default_rng(stream) for stream in streams)
        completed = 0
        previous_samples = None
        previous_accepted = None
        previous_nonfinite = np.zeros(chains, dtype=int)
        previous_evaluations = np.zeros(chains, dtype=int)
        previous_model_evaluations = np.zeros(chains, dtype=int)
        previous_cache_hits = np.zeros(chains, dtype=int)
        previous_failures = np.zeros(chains, dtype=int)
        previous_seconds = 0.0
    else:
        if initial_positions is not None or _chain_streams is not None:
            raise ValueError("continuation supplies positions and random streams")
        if continue_from.seed != seed or continue_from.samples.shape[0] != chains:
            raise ValueError("continuation seed or chain count differs")
        if continue_from.samples.shape[2] != dimensions:
            raise ValueError("continuation coordinate count differs")
        if (
            len(continue_from.history_by_chain) != chains
            or len(continue_from.rng_by_chain) != chains
        ):
            raise ValueError("continuation lacks chain histories or random streams")
        starts = continue_from.samples[:, -1, :].copy()
        rngs = tuple(deepcopy(rng) for rng in continue_from.rng_by_chain)
        completed = continue_from.samples.shape[1]
        previous_samples = continue_from.samples
        previous_accepted = continue_from.accepted_by_draw
        previous_nonfinite = continue_from.nonfinite_proposals
        previous_evaluations = continue_from.logdensity_evaluations_by_chain
        previous_model_evaluations = (
            continue_from.model_evaluations_by_chain
            if continue_from.model_evaluations_by_chain is not None
            else np.zeros(chains, dtype=int)
        )
        previous_cache_hits = (
            continue_from.model_cache_hits_by_chain
            if continue_from.model_cache_hits_by_chain is not None
            else np.zeros(chains, dtype=int)
        )
        previous_failures = (
            continue_from.solver_failures_by_chain
            if continue_from.solver_failures_by_chain is not None
            else np.zeros(chains, dtype=int)
        )
        previous_seconds = continue_from.elapsed_seconds
    samples = np.empty((chains, draws, dimensions), dtype=float)
    accepted_by_draw = np.zeros((chains, draws), dtype=bool)
    warmup_acceptance = np.zeros(chains, dtype=float)
    nonfinite = np.asarray(previous_nonfinite, dtype=int).copy()
    evaluations = np.asarray(previous_evaluations, dtype=int).copy()
    model_evaluations = np.asarray(previous_model_evaluations, dtype=int).copy()
    cache_hits = np.asarray(previous_cache_hits, dtype=int).copy()
    solver_failures = np.asarray(previous_failures, dtype=int).copy()
    noise_scales = np.empty(chains, dtype=float)
    current_densities = np.empty(chains, dtype=float)
    histories: list[np.ndarray] = []
    jump_scale = 2.38 / np.sqrt(2.0 * dimensions)
    started = perf_counter()
    for chain, rng in enumerate(rngs):
        position = starts[chain].copy()
        if chain_start is not None:
            chain_start(position.copy())
        model_before = model_evaluation_count() if model_evaluation_count else 0
        cache_before = model_cache_hit_count() if model_cache_hit_count else 0
        failures_before = solver_failure_count() if solver_failure_count else 0
        current = float(logdensity(position))
        evaluations[chain] += 1
        if not np.isfinite(current):
            raise ValueError(
                f"DEMetropolisZ chain {chain} has nonfinite initial density"
            )
        history = (
            [row.copy() for row in continue_from.history_by_chain[chain]]
            if continue_from is not None
            else []
        )
        noise_scale = (
            float(continue_from.noise_scale_by_chain[chain])
            if continue_from is not None
            else 0.001
        )
        accepted_in_interval = 0
        accepted_in_warmup = 0
        for step in range(tune + draws):
            if step > 0 and step < tune and step % 100 == 0:
                noise_scale = _tune_noise_scale(noise_scale, accepted_in_interval / 100)
                accepted_in_interval = 0
            proposal = position + noise_scale * rng.standard_normal(dimensions)
            if len(history) > 1:
                selected = rng.choice(len(history), size=2, replace=False)
                proposal += jump_scale * (history[selected[0]] - history[selected[1]])
            proposed = float(logdensity(proposal))
            evaluations[chain] += 1
            finite = bool(np.isfinite(proposed))
            if not finite:
                nonfinite[chain] += 1
            # Draw the uniform for every proposal so rejecting a nonfinite
            # density leaves the random stream, and existing replays, unchanged.
            threshold = np.log(rng.random())
            accepted = finite and bool(threshold < proposed - current)
            if accepted:
                position = proposal
                current = proposed
                if step < tune:
                    accepted_in_interval += 1
                    accepted_in_warmup += 1
                else:
                    accepted_by_draw[chain, step - tune] = True
            if proposal_observer is not None:
                proposal_observer(proposal, accepted)
            history.append(position.copy())
            if step + 1 == tune:
                history = history[int(0.9 * len(history)) :]
            if step >= tune:
                draw = step - tune
                samples[chain, draw] = position
                if retained_observer is not None:
                    retained_observer(chain, completed + draw, position)
        histories.append(np.stack(history))
        noise_scales[chain] = noise_scale
        current_densities[chain] = current
        warmup_acceptance[chain] = (
            accepted_in_warmup / tune
            if continue_from is None
            else float(continue_from.warmup_acceptance_rate_by_chain[chain])
        )
        if model_evaluation_count is not None:
            model_evaluations[chain] += model_evaluation_count() - model_before
        if model_cache_hit_count is not None:
            cache_hits[chain] += model_cache_hit_count() - cache_before
        if solver_failure_count is not None:
            solver_failures[chain] += solver_failure_count() - failures_before
    elapsed = previous_seconds + perf_counter() - started
    if previous_samples is not None and previous_accepted is not None:
        samples = np.concatenate((previous_samples, samples), axis=1)
        accepted_by_draw = np.concatenate((previous_accepted, accepted_by_draw), axis=1)
    return DEMetropolisZRun(
        samples=samples,
        accepted_by_draw=accepted_by_draw,
        acceptance_rate_by_chain=np.mean(accepted_by_draw, axis=1),
        warmup_acceptance_rate_by_chain=warmup_acceptance,
        nonfinite_proposals=nonfinite,
        logdensity_evaluations_by_chain=evaluations,
        model_evaluations_by_chain=(
            model_evaluations if model_evaluation_count is not None else None
        ),
        model_cache_hits_by_chain=(
            cache_hits if model_cache_hit_count is not None else None
        ),
        solver_failures_by_chain=(
            solver_failures if solver_failure_count is not None else None
        ),
        noise_scale_by_chain=noise_scales,
        history_by_chain=tuple(histories),
        current_logdensity_by_chain=current_densities,
        rng_by_chain=rngs,
        seed=seed,
        warmup=tune if continue_from is None else continue_from.warmup,
        elapsed_seconds=elapsed,
    )
