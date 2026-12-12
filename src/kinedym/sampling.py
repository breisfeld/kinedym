from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from warnings import warn

import numpy as np

from kinedym.estimation_qualification import PrecisionDecision
from kinedym.hierarchy_moves import HierarchyShift


@dataclass(frozen=True, slots=True)
class RandomWalkRun:
    samples: np.ndarray
    acceptance_rate_by_chain: np.ndarray
    acceptance_rate_by_coordinate: np.ndarray
    acceptance_rate_by_block: np.ndarray
    final_proposal_scale: np.ndarray
    proposal_blocks: tuple[tuple[int, ...], ...]
    block_target_acceptance: np.ndarray
    final_block_multiplier: np.ndarray
    final_block_covariance: np.ndarray
    final_marginal_proposal_sd: np.ndarray
    warmup_acceptance_rate_by_block: np.ndarray
    retained_attempted_by_block: np.ndarray
    retained_accepted_by_block: np.ndarray
    retained_support_rejected_by_block: np.ndarray
    retained_solver_failed_by_block: np.ndarray
    covariance_samples_by_block: np.ndarray
    covariance_fallback_by_block: tuple[tuple[str | None, ...], ...]
    warmup_schedule: tuple[int, int, int]
    kernel_frozen_before_retained: bool
    nonfinite_proposals: np.ndarray
    logdensity_evaluations_by_chain: np.ndarray
    location_shift_stats: Mapping[str, Mapping[str, np.ndarray]] | None = None
    model_evaluations_by_chain: np.ndarray | None = None
    model_cache_hits_by_chain: np.ndarray | None = None
    #: Count of logdensity evaluations (across all sweeps, not only retained
    #: draws) whose ODE solve raised, per chain. Unlike the NUTS/HMC backend's
    #: per-draw solver_failure_count (individuals that failed at the
    #: *retained* sample), a random-walk proposal that hits a solver failure
    #: is rejected outright, so this counts failed *evaluations* instead.
    solver_failures_by_chain: np.ndarray | None = None
    chain_method: str = "serial"
    elapsed_seconds: float | None = None
    #: Private copies of each chain's generator at the end of this run.
    #: Continuation resumes the exact stream, independent of round size.
    rng_by_chain: tuple[np.random.Generator, ...] = ()
    seed: int | None = None
    precision_history: tuple[PrecisionDecision, ...] = ()
    precision_draw_cap: int | None = None
    precision_stop_reason: str | None = None
    #: Keep the factored frozen proposals to avoid numerical changes when
    #: a resumed run would otherwise rebuild them from rounded scales.
    block_proposals_by_chain: tuple[tuple[_GaussianBlockProposal | None, ...], ...] = ()


def marginal_proposal_sd(
    block_covariances: np.ndarray,
    block_multipliers: np.ndarray,
    proposal_blocks: Sequence[Sequence[int]],
) -> np.ndarray:
    """Marginal proposal standard deviations from block-local covariances.

    ``block_covariances`` has shape ``(chains, blocks, width, width)`` and
    ``block_multipliers`` has shape ``(chains, blocks)``. Each block's own
    leading ``k x k`` corner holds that block's covariance; scaling it by the
    squared multiplier and reading its diagonal gives the marginal variances
    for that block's coordinates. No dense covariance is ever assembled, so
    the result costs storage proportional to the sum of squared block sizes
    rather than to the square of the parameter count.

    This assumes the block-local layout of the random-walk kernel. A future
    sampler family with a dense, sparse or low-rank layout would supply its
    own marginals rather than reuse this function.
    """
    chains = block_covariances.shape[0]
    dimensions = sum(len(block) for block in proposal_blocks)
    marginals = np.empty((chains, dimensions), dtype=float)
    for chain in range(chains):
        for block_index, coordinates in enumerate(proposal_blocks):
            width = len(coordinates)
            scaled = block_covariances[chain, block_index, :width, :width] * (
                block_multipliers[chain, block_index] ** 2
            )
            marginals[chain, list(coordinates)] = np.sqrt(np.diagonal(scaled))
    return marginals


class _GaussianBlockProposal:
    """Factor one scaled covariance, retaining NumPy's SVD draw convention.

    Recreate when a warmup multiplier changes. Factoring the scaled matrix
    (rather than scaling an unscaled factor) preserves SVD orientation and the
    existing seeded proposal sequence on the same NumPy/BLAS implementation.
    """

    def __init__(self, covariance: np.ndarray) -> None:
        u, singular_values, vh = np.linalg.svd(covariance)
        if not np.allclose(
            (vh.T * singular_values) @ vh, covariance, rtol=1e-8, atol=1e-8
        ):
            warn(
                "covariance is not symmetric positive-semidefinite.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.factor_transpose = (u * np.sqrt(singular_values)).T
        self.dimensions = len(covariance)

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        # Keep the one-row matmul used by Generator.multivariate_normal;
        # matrix-vector multiplication can change floating-point rounding.
        normal = rng.standard_normal(self.dimensions).reshape(1, self.dimensions)
        proposal: np.ndarray = (0.0 + normal @ self.factor_transpose).reshape(
            self.dimensions
        )
        return proposal


def run_random_walk_metropolis(
    logdensity: Callable[[np.ndarray], float],
    initial_position: np.ndarray,
    *,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    proposal_scale: float | np.ndarray = 1.0,
    target_accept_prob: float = 0.44,
    adaptation_rate: float = 1.0,
    adapt_covariance: bool = False,
    initial_warmup_fraction: float = 0.25,
    block_warmup_fraction: float = 0.25,
    initial_positions: np.ndarray | None = None,
    proposal_blocks: tuple[tuple[int, ...], ...] | None = None,
    initial_covariance: np.ndarray | None = None,
    continue_from: RandomWalkRun | None = None,
    model_evaluation_count: Callable[[], int] | None = None,
    model_cache_hit_count: Callable[[], int] | None = None,
    solver_failure_count: Callable[[], int] | None = None,
    chain_start: Callable[[np.ndarray], None] | None = None,
    proposal_observer: Callable[[np.ndarray, bool], None] | None = None,
    retained_observer: Callable[[int, int, np.ndarray], None] | None = None,
    kernel_observer: Callable[[str, int, np.ndarray, np.ndarray], None] | None = None,
    location_shifts: tuple[HierarchyShift, ...] = (),
    _chain_streams: tuple[np.random.SeedSequence, ...] | None = None,
) -> RandomWalkRun:
    """Adaptive random-walk Metropolis in unconstrained space.

    The default kernel updates one coordinate at a time. With covariance
    adaptation, warmup has three phases: initial component
    scaling, streaming covariance learning, and a final window using the same
    block kernel as retained sampling while adapting one multiplier per block.
    Covariances and multipliers freeze before the first retained draw.
    A fresh run derives independent chain streams from ``seed``. A resumed
    run requires the same seed and copies the saved RNG states from
    ``continue_from``, so its draws do not depend on round boundaries.
    """
    if (
        draws < 2
        or tune < 0
        or chains < 1
        or (tune == 0) != (continue_from is not None)
    ):
        raise ValueError(
            "random walk requires draws >= 2 and chains >= 1; tune=0 "
            "requires continue_from, while a fresh run requires tune >= 1"
        )
    if continue_from is not None and (
        initial_positions is not None or initial_covariance is not None
    ):
        raise ValueError("continue_from supplies the positions and frozen kernel")
    if not 0 < target_accept_prob < 1:
        raise ValueError("target_accept_prob must be strictly between 0 and 1")
    if not np.isfinite(adaptation_rate) or adaptation_rate <= 0:
        raise ValueError("adaptation_rate must be finite and positive")
    if not 0.0 < initial_warmup_fraction < 1.0:
        raise ValueError("initial_warmup_fraction must be in (0, 1)")
    if not 0.0 < block_warmup_fraction < 1.0:
        raise ValueError("block_warmup_fraction must be in (0, 1)")
    if initial_warmup_fraction + block_warmup_fraction >= 1.0:
        raise ValueError("warmup phase fractions must sum to less than 1")
    initial = np.asarray(initial_position, dtype=float)
    if initial.ndim != 1 or not len(initial) or not np.all(np.isfinite(initial)):
        raise ValueError("initial_position must be a finite one-dimensional array")
    if continue_from is not None:
        if continue_from.samples.shape[0] != chains or continue_from.samples.shape[
            2
        ] != len(initial):
            raise ValueError("continue_from chain or coordinate shape differs")
        starts = continue_from.samples[:, -1, :].copy()
    elif initial_positions is None:
        starts = np.broadcast_to(initial, (chains, len(initial))).copy()
    else:
        starts = np.asarray(initial_positions, dtype=float)
        if starts.shape != (chains, len(initial)) or not np.all(np.isfinite(starts)):
            raise ValueError(
                "initial_positions must be finite with shape (chains, dimensions)"
            )
    scale = np.broadcast_to(
        np.asarray(proposal_scale, dtype=float), initial.shape
    ).copy()
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("proposal_scale must be finite and positive")
    if initial_covariance is not None:
        covariance = np.asarray(initial_covariance, dtype=float)
        if covariance.shape != (len(initial), len(initial)):
            raise ValueError(
                "initial_covariance must be square with position dimension"
            )
        if not np.all(np.isfinite(covariance)) or not np.allclose(
            covariance, covariance.T
        ):
            raise ValueError("initial_covariance must be finite and symmetric")
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError("initial_covariance must be positive definite") from error
    else:
        covariance = np.diag(scale**2)

    dimensions = len(initial)
    for move in location_shifts:
        move.validate(dimensions)
    if len({move.name for move in location_shifts}) != len(location_shifts):
        raise ValueError("hierarchy shift names must be unique")
    shift_stats = {
        move.name: {
            **{
                name: np.zeros(chains, dtype=int)
                for name in (
                    "warmup_attempted",
                    "warmup_accepted",
                    "retained_attempted",
                    "retained_accepted",
                    "retained_support_rejected",
                    "retained_solver_failed",
                    "retained_nonfinite",
                )
            },
            move.squared_jump_stat: np.zeros(chains),
            "proposal_sd": np.full(chains, move.proposal_sd),
            "activation_sweep": np.zeros(chains, dtype=int),
        }
        for move in location_shifts
    }
    if proposal_blocks is not None and not adapt_covariance:
        raise ValueError("proposal_blocks requires adapt_covariance=True")
    blocks = proposal_blocks or (
        (tuple(range(dimensions)),)
        if adapt_covariance
        else tuple((coordinate,) for coordinate in range(dimensions))
    )
    block_coordinates = [np.asarray(block, dtype=int) for block in blocks]
    block_indices = [
        np.ix_(coordinates, coordinates) for coordinates in block_coordinates
    ]
    # Retained per-block covariances are block-local: a block owning k
    # coordinates keeps its own k x k matrix instead of a full dimensions x
    # dimensions one. Blocks are padded to the widest block so the array stays
    # rectangular; proposal_blocks records which coordinates each matrix covers,
    # and padding beyond that count stays zero. A 325-coordinate model with
    # singleton blocks retains 325 values rather than 34,328,125.
    block_width = max(len(block) for block in block_coordinates)
    flattened = np.concatenate(block_coordinates)
    if sorted(flattened.tolist()) != list(range(dimensions)):
        raise ValueError(
            "proposal_blocks must partition all position coordinates exactly once"
        )
    if continue_from is not None and (
        continue_from.proposal_blocks != blocks
        or continue_from.final_proposal_scale.shape != (chains, dimensions)
        or continue_from.final_block_covariance.shape
        != (chains, len(blocks), block_width, block_width)
        or continue_from.final_block_multiplier.shape != (chains, len(blocks))
    ):
        raise ValueError("continue_from proposal blocks or kernel shape differs")
    samples = np.empty((chains, draws, dimensions), dtype=float)
    accepted = np.zeros((chains, dimensions), dtype=int)
    attempted = np.zeros((chains, dimensions), dtype=int)
    nonfinite = np.zeros(chains, dtype=int)
    final_scales = np.empty((chains, dimensions), dtype=float)
    block_accepted_by_chain = np.zeros((chains, len(blocks)), dtype=int)
    block_attempted_by_chain = np.zeros((chains, len(blocks)), dtype=int)
    warmup_block_accepted = np.zeros((chains, len(blocks)), dtype=int)
    warmup_block_attempted = np.zeros((chains, len(blocks)), dtype=int)
    retained_support_rejected = np.zeros((chains, len(blocks)), dtype=int)
    retained_solver_failed = np.zeros((chains, len(blocks)), dtype=int)
    final_block_multipliers = np.ones((chains, len(blocks)), dtype=float)
    final_block_covariances = np.zeros(
        (chains, len(blocks), block_width, block_width), dtype=float
    )
    covariance_sample_counts = np.zeros((chains, len(blocks)), dtype=int)
    covariance_fallbacks: list[tuple[str | None, ...]] = []
    block_targets = np.asarray(
        [
            target_accept_prob
            if len(coordinates) == 1
            # Smoothly approach the 0.234 high-dimensional random-walk
            # heuristic without claiming it is universal in finite dimensions.
            # See Roberts & Rosenthal (2001), doi:10.1214/ss/1015346320.
            else 0.234 + (target_accept_prob - 0.234) / len(coordinates)
            for coordinates in block_coordinates
        ],
        dtype=float,
    )
    density_evaluations = np.zeros(chains, dtype=int)
    model_evaluations = np.zeros(chains, dtype=int)
    model_cache_hits = np.zeros(chains, dtype=int)
    solver_failures = np.zeros(chains, dtype=int)
    if continue_from is not None and len(continue_from.rng_by_chain) != chains:
        raise ValueError("continue_from must contain an RNG state for each chain")
    if continue_from is not None and continue_from.seed != seed:
        raise ValueError("continuation seed must match the original run")
    if _chain_streams is not None and len(_chain_streams) != chains:
        raise ValueError("one RNG stream is required for each chain")
    if continue_from is not None and _chain_streams is not None:
        raise ValueError("continuation supplies its own RNG streams")
    if continue_from is not None and (
        len(continue_from.block_proposals_by_chain) != chains
        or any(
            len(proposals) != len(blocks)
            for proposals in continue_from.block_proposals_by_chain
        )
    ):
        raise ValueError("continue_from must contain each chain's frozen proposals")
    chain_rngs = (
        tuple(deepcopy(rng) for rng in continue_from.rng_by_chain)
        if continue_from is not None
        else tuple(
            np.random.default_rng(child_seed)
            for child_seed in (
                _chain_streams
                if _chain_streams is not None
                else np.random.SeedSequence(seed).spawn(chains)
            )
        )
    )
    chain_block_proposals: list[tuple[_GaussianBlockProposal | None, ...]] = []
    started = perf_counter()
    for chain, rng in enumerate(chain_rngs):
        if chain_start is not None:
            chain_start(starts[chain].copy())
        model_evaluations_before = (
            model_evaluation_count() if model_evaluation_count is not None else 0
        )
        model_cache_hits_before = (
            model_cache_hit_count() if model_cache_hit_count is not None else 0
        )
        solver_failures_before = (
            solver_failure_count() if solver_failure_count is not None else 0
        )
        position = starts[chain].copy()
        current = float(logdensity(position))
        density_evaluations[chain] += 1
        if not np.isfinite(current):
            raise ValueError(
                f"random walk chain {chain} has non-finite initial density"
            )
        log_scale = np.log(
            continue_from.final_proposal_scale[chain]
            if continue_from is not None
            else scale
        )
        # The live adaptation state stays dimensions x dimensions per block, but
        # only each block's own coordinates are ever read or written, so a
        # restored block-local matrix is scattered back into that layout.
        block_covariances = np.zeros((len(blocks), dimensions, dimensions))
        if continue_from is not None and adapt_covariance:
            retained_blocks = continue_from.final_block_covariance
            for block_index, (index, coordinates) in enumerate(
                zip(block_indices, block_coordinates, strict=True)
            ):
                width = len(coordinates)
                block_covariances[block_index][index] = retained_blocks[
                    chain, block_index
                ][:width, :width]
        block_proposals: list[_GaussianBlockProposal | None] = (
            list(deepcopy(continue_from.block_proposals_by_chain[chain]))
            if continue_from is not None
            else [None] * len(blocks)
        )
        block_log_multipliers = (
            np.log(continue_from.final_block_multiplier[chain])
            if continue_from is not None and adapt_covariance
            else np.asarray(
                [
                    0.0
                    if len(coordinates) == 1
                    else np.log(2.38 / np.sqrt(len(coordinates)))
                    for coordinates in block_coordinates
                ]
            )
        )
        warmup_acceptance = np.zeros(dimensions, dtype=float)
        warmup_attempts = 0
        covariance_count = 0
        covariance_means = [np.zeros(len(block)) for block in block_coordinates]
        covariance_m2 = [
            np.zeros((len(block), len(block))) for block in block_coordinates
        ]
        if continue_from is None:
            initial_end = max(1, int(tune * initial_warmup_fraction))
            block_start = max(
                initial_end + 1, tune - max(1, int(tune * block_warmup_fraction))
            )
            block_start = min(block_start, tune - 1) if tune > 1 else 0
        else:
            initial_end = block_start = 0
        for move in location_shifts:
            shift_stats[move.name]["activation_sweep"][chain] = (
                block_start if adapt_covariance else 0
            )
        block_probability = np.zeros(len(blocks), dtype=float)
        block_attempts = np.zeros(len(blocks), dtype=int)
        chain_fallbacks: list[str | None] = [None] * len(blocks)
        draw_index = 0
        for sweep in range(tune + draws):
            if adapt_covariance and continue_from is None and sweep == block_start:
                for block_index, coordinates in enumerate(block_coordinates):
                    covariance_sample_counts[chain, block_index] = covariance_count
                    if initial_covariance is not None:
                        candidate_covariance = covariance[
                            np.ix_(coordinates, coordinates)
                        ]
                    elif covariance_count >= max(5, len(coordinates) + 2):
                        candidate_covariance = covariance_m2[block_index] / (
                            covariance_count - 1
                        )
                    else:
                        candidate_covariance = np.diag(
                            np.exp(2.0 * log_scale[coordinates])
                        )
                        chain_fallbacks[block_index] = "insufficient_samples"
                    candidate_covariance = np.atleast_2d(candidate_covariance)
                    if not np.all(np.isfinite(candidate_covariance)):
                        candidate_covariance = np.diag(
                            np.exp(2.0 * log_scale[coordinates])
                        )
                        chain_fallbacks[block_index] = "nonfinite_covariance"
                    eigenvalues, eigenvectors = np.linalg.eigh(candidate_covariance)
                    largest = max(float(np.max(eigenvalues)), 1e-8)
                    floor = max(largest * 1e-8, 1e-10)
                    if (
                        np.min(eigenvalues) < floor
                        and chain_fallbacks[block_index] is None
                    ):
                        chain_fallbacks[block_index] = "eigenvalue_floor"
                    clipped = np.clip(eigenvalues, floor, largest)
                    regularized = (eigenvectors * clipped) @ eigenvectors.T
                    try:
                        np.linalg.cholesky(regularized)
                    except np.linalg.LinAlgError:
                        regularized = np.diag(np.exp(2.0 * log_scale[coordinates]))
                        chain_fallbacks[block_index] = "cholesky_failure"
                    block_covariances[block_index][np.ix_(coordinates, coordinates)] = (
                        regularized
                    )
                if kernel_observer is not None:
                    kernel_observer(
                        "block_warmup",
                        chain,
                        block_covariances.copy(),
                        np.exp(block_log_multipliers),
                    )
            if adapt_covariance and sweep >= tune and kernel_observer is not None:
                kernel_observer(
                    "retained",
                    chain,
                    block_covariances.copy(),
                    np.exp(block_log_multipliers),
                )
            if sweep < block_start or not adapt_covariance:
                for coordinate in range(dimensions):
                    proposal = position.copy()
                    proposal[coordinate] += np.exp(log_scale[coordinate]) * rng.normal()
                    solver_before = (
                        solver_failure_count()
                        if solver_failure_count is not None
                        else 0
                    )
                    candidate = float(logdensity(proposal))
                    density_evaluations[chain] += 1
                    attempted[chain, coordinate] += sweep >= tune
                    accept_probability = 0.0
                    if np.isfinite(candidate):
                        accept_probability = min(
                            1.0, np.exp(min(0.0, candidate - current))
                        )
                    else:
                        nonfinite[chain] += 1
                    solver_failed = (
                        solver_failure_count() > solver_before
                        if solver_failure_count is not None
                        else False
                    )
                    is_accepted = rng.random() < accept_probability
                    if is_accepted:
                        position = proposal
                        current = candidate
                        accepted[chain, coordinate] += sweep >= tune
                    if proposal_observer is not None:
                        proposal_observer(proposal, is_accepted)
                    if sweep >= tune:
                        block_attempted_by_chain[chain, coordinate] += 1
                        block_accepted_by_chain[chain, coordinate] += is_accepted
                        if solver_failed:
                            retained_solver_failed[chain, coordinate] += 1
                        elif np.isneginf(candidate):
                            retained_support_rejected[chain, coordinate] += 1
                    if sweep < tune:
                        warmup_acceptance[coordinate] += accept_probability
            else:
                for block_index, coordinates in enumerate(block_coordinates):
                    proposal = position.copy()
                    block_proposal = block_proposals[block_index]
                    if block_proposal is None:
                        proposal_covariance = block_covariances[block_index][
                            block_indices[block_index]
                        ] * np.exp(2.0 * block_log_multipliers[block_index])
                        block_proposal = _GaussianBlockProposal(proposal_covariance)
                        block_proposals[block_index] = block_proposal
                    proposal[coordinates] += block_proposal.draw(rng)
                    solver_before = (
                        solver_failure_count()
                        if solver_failure_count is not None
                        else 0
                    )
                    candidate = float(logdensity(proposal))
                    density_evaluations[chain] += 1
                    attempted[chain, coordinates] += sweep >= tune
                    accept_probability = 0.0
                    if np.isfinite(candidate):
                        accept_probability = min(
                            1.0, np.exp(min(0.0, candidate - current))
                        )
                    else:
                        nonfinite[chain] += 1
                    solver_failed = (
                        solver_failure_count() > solver_before
                        if solver_failure_count is not None
                        else False
                    )
                    is_accepted = rng.random() < accept_probability
                    retained = sweep >= tune
                    block_attempted_by_chain[chain, block_index] += retained
                    if is_accepted:
                        position = proposal
                        current = candidate
                        accepted[chain, coordinates] += retained
                        block_accepted_by_chain[chain, block_index] += retained
                    if retained:
                        if solver_failed:
                            retained_solver_failed[chain, block_index] += 1
                        elif np.isneginf(candidate):
                            retained_support_rejected[chain, block_index] += 1
                    if not retained:
                        warmup_block_attempted[chain, block_index] += 1
                        warmup_block_accepted[chain, block_index] += is_accepted
                        block_probability[block_index] += accept_probability
                        block_attempts[block_index] += 1
                    if proposal_observer is not None:
                        proposal_observer(proposal, is_accepted)
            # Compensated shifts explore marginal location spread, while the
            # ordinary structural block holds eta fixed. Do not feed that
            # spread into its conditional proposal covariance. Activate the
            # extra invariant kernels only after covariance learning finishes.
            active_shifts = (
                location_shifts if not adapt_covariance or sweep >= block_start else ()
            )
            for move in active_shifts:
                delta = float(rng.normal(0.0, move.proposal_sd))
                proposal = move.propose(position, delta)
                solver_before = solver_failure_count() if solver_failure_count else 0
                candidate = float("-inf")
                if np.all(np.isfinite(proposal)):
                    candidate = float(logdensity(proposal))
                    density_evaluations[chain] += 1
                finite = np.isfinite(candidate)
                nonfinite[chain] += not finite
                log_ratio = candidate - current + move.log_jacobian(delta)
                is_accepted = bool(
                    finite and np.log(rng.random()) < min(0.0, log_ratio)
                )
                stats = shift_stats[move.name]
                phase = "retained" if sweep >= tune else "warmup"
                stats[f"{phase}_attempted"][chain] += 1
                stats[f"{phase}_accepted"][chain] += is_accepted
                if sweep >= tune:
                    solver_failed = bool(
                        solver_failure_count and solver_failure_count() > solver_before
                    )
                    stats["retained_solver_failed"][chain] += solver_failed
                    stats["retained_support_rejected"][chain] += (
                        not solver_failed and np.isneginf(candidate)
                    )
                    stats["retained_nonfinite"][chain] += not finite
                    stats[move.squared_jump_stat][chain] += (
                        delta**2 if is_accepted else 0.0
                    )
                if is_accepted:
                    position, current = proposal, candidate
                if proposal_observer is not None:
                    proposal_observer(proposal, is_accepted)
            if sweep < tune:
                if adapt_covariance and initial_end <= sweep < block_start:
                    covariance_count += 1
                    for block_index, coordinates in enumerate(block_coordinates):
                        block_position = position[coordinates]
                        delta = block_position - covariance_means[block_index]
                        covariance_means[block_index] += delta / covariance_count
                        covariance_m2[block_index] += np.outer(
                            delta,
                            block_position - covariance_means[block_index],
                        )
                warmup_attempts += 1
                if (sweep + 1) % 25 == 0 or sweep + 1 == tune:
                    batch = sweep // 25 + 1
                    rate = adaptation_rate / np.sqrt(batch)
                    if not adapt_covariance or sweep < block_start:
                        log_scale = np.clip(
                            log_scale
                            + rate
                            * (
                                warmup_acceptance / warmup_attempts - target_accept_prob
                            ),
                            -20.0,
                            20.0,
                        )
                    warmup_acceptance.fill(0.0)
                    warmup_attempts = 0
                    if adapt_covariance and sweep >= block_start:
                        for block_index, _coordinates in enumerate(block_coordinates):
                            if block_attempts[block_index] == 0:
                                continue
                            block_log_multipliers[block_index] = np.clip(
                                block_log_multipliers[block_index]
                                + rate
                                * (
                                    block_probability[block_index]
                                    / block_attempts[block_index]
                                    - block_targets[block_index]
                                ),
                                -20.0,
                                20.0,
                            )
                            block_proposals[block_index] = None
                        block_probability.fill(0.0)
                        block_attempts.fill(0)
            if sweep >= tune:
                samples[chain, draw_index] = position
                if retained_observer is not None:
                    retained_observer(chain, draw_index, position.copy())
                draw_index += 1
        if adapt_covariance:
            # Marginal proposal standard deviations are read straight off each
            # block's diagonal. The random-walk kernel is block-diagonal by
            # construction, so no dense covariance is assembled; a future
            # sampler family with a different layout would supply its own
            # marginals here rather than relying on that assumption.
            for block_index, (index, coordinates) in enumerate(
                zip(block_indices, block_coordinates, strict=True)
            ):
                # Place into the leading corner; assigning a k x k array into the
                # whole slot would broadcast it across the padding.
                width = len(coordinates)
                final_block_covariances[chain, block_index, :width, :width] = (
                    block_covariances[block_index][index]
                )
            final_block_multipliers[chain] = np.exp(block_log_multipliers)
            final_scales[chain] = marginal_proposal_sd(
                final_block_covariances[chain : chain + 1],
                final_block_multipliers[chain : chain + 1],
                blocks,
            )[0]
            covariance_fallbacks.append(tuple(chain_fallbacks))
        else:
            for block_index, (_index, coordinates) in enumerate(
                zip(block_indices, block_coordinates, strict=True)
            ):
                width = len(coordinates)
                final_block_covariances[chain, block_index, :width, :width] = np.diag(
                    np.exp(2.0 * log_scale)[coordinates]
                )
            final_scales[chain] = marginal_proposal_sd(
                final_block_covariances[chain : chain + 1],
                final_block_multipliers[chain : chain + 1],
                blocks,
            )[0]
            covariance_fallbacks.append(tuple(chain_fallbacks))
        if model_evaluation_count is not None:
            model_evaluations[chain] = (
                model_evaluation_count() - model_evaluations_before
            )
        if model_cache_hit_count is not None:
            model_cache_hits[chain] = model_cache_hit_count() - model_cache_hits_before
        if solver_failure_count is not None:
            solver_failures[chain] = solver_failure_count() - solver_failures_before
        chain_block_proposals.append(tuple(deepcopy(block_proposals)))

    coordinate_rate = np.divide(
        accepted,
        attempted,
        out=np.zeros_like(accepted, dtype=float),
        where=attempted > 0,
    )
    block_rate = np.divide(
        block_accepted_by_chain,
        block_attempted_by_chain,
        out=np.zeros_like(block_accepted_by_chain, dtype=float),
        where=block_attempted_by_chain > 0,
    )
    chain_rate = np.divide(
        np.sum(block_accepted_by_chain, axis=1),
        np.sum(block_attempted_by_chain, axis=1),
        out=np.zeros(chains, dtype=float),
        where=np.sum(block_attempted_by_chain, axis=1) > 0,
    )
    warmup_block_rate = np.divide(
        warmup_block_accepted,
        warmup_block_attempted,
        out=np.zeros_like(warmup_block_accepted, dtype=float),
        where=warmup_block_attempted > 0,
    )
    return RandomWalkRun(
        samples=samples,
        acceptance_rate_by_chain=chain_rate,
        acceptance_rate_by_coordinate=coordinate_rate,
        acceptance_rate_by_block=block_rate,
        final_proposal_scale=final_scales,
        proposal_blocks=blocks,
        block_target_acceptance=block_targets,
        final_block_multiplier=final_block_multipliers,
        final_block_covariance=final_block_covariances,
        final_marginal_proposal_sd=final_scales,
        warmup_acceptance_rate_by_block=warmup_block_rate,
        retained_attempted_by_block=block_attempted_by_chain,
        retained_accepted_by_block=block_accepted_by_chain,
        retained_support_rejected_by_block=retained_support_rejected,
        retained_solver_failed_by_block=retained_solver_failed,
        covariance_samples_by_block=covariance_sample_counts,
        covariance_fallback_by_block=tuple(covariance_fallbacks),
        warmup_schedule=(initial_end, block_start - initial_end, tune - block_start),
        kernel_frozen_before_retained=True,
        nonfinite_proposals=nonfinite,
        logdensity_evaluations_by_chain=density_evaluations,
        location_shift_stats=shift_stats or None,
        model_evaluations_by_chain=(
            model_evaluations if model_evaluation_count is not None else None
        ),
        model_cache_hits_by_chain=(
            model_cache_hits if model_cache_hit_count is not None else None
        ),
        solver_failures_by_chain=(
            solver_failures if solver_failure_count is not None else None
        ),
        elapsed_seconds=perf_counter() - started,
        rng_by_chain=tuple(deepcopy(rng) for rng in chain_rngs),
        seed=seed,
        block_proposals_by_chain=tuple(chain_block_proposals),
    )
