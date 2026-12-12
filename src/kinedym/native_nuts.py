"""Optional Mici NUTS runner for the bounded native gradient target."""

from __future__ import annotations

import math
import signal
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import current_thread, main_thread
from time import perf_counter
from types import FrameType
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from kinedym.backends.solver_options import (
    NativeNutsSolverOptions as NativeNutsSolverOptions,
)
from kinedym.estimation_qualification import (
    consecutive_precision_met as consecutive_precision_met,
)
from kinedym.joint_diagnostics import JointDiagnosticSummary, joint_diagnostic_samples
from kinedym.mici_system import MiciSystemOwner, owned_mici_system
from kinedym.native_chain_kernels import NativeHmcKernel, NativeRandomHmcKernel

if TYPE_CHECKING:
    from mici.matrices import PositiveDefiniteMatrix
    from mici.samplers import HMCSampleChainsOutputs
    from mici.states import ChainState


class GradientTarget(Protocol):
    def log_density(self, q: np.ndarray) -> float: ...

    def log_density_and_grad(self, q: np.ndarray) -> tuple[float, np.ndarray]: ...


class _MiciInterrupted(BaseException):
    """Carry cancellation past Mici's partial-result KeyboardInterrupt handler."""

    def __init__(self, interruption: KeyboardInterrupt) -> None:
        super().__init__(str(interruption))
        self.interruption = interruption


@contextmanager
def _mici_interrupt_boundary() -> Iterator[None]:
    """Preserve SIGINT semantics while forbidding Mici's partial-result return.

    Only the main thread can install a temporary handler. Delegate to an
    existing callable handler, preserving custom/ignored signal policies, and
    restore it on every exit. Target callbacks use the same private exception
    bridge when called from a thread where signal handlers cannot be installed.
    """
    previous = (
        signal.getsignal(signal.SIGINT) if current_thread() is main_thread() else None
    )

    def interrupt(signum: int, frame: FrameType | None) -> None:
        if callable(previous):
            try:
                previous(signum, frame)
            except KeyboardInterrupt as error:
                raise _MiciInterrupted(error) from error

    try:
        try:
            if callable(previous):
                signal.signal(signal.SIGINT, interrupt)
            yield
        finally:
            if callable(previous):
                signal.signal(signal.SIGINT, previous)
    except _MiciInterrupted as error:
        raise error.interruption from None


@dataclass(frozen=True, slots=True)
class PrecisionCheckpoint:
    """Qualification decision after an accumulated retained-draw round."""

    draws_per_chain: int
    qualified: bool
    failures: tuple[str, ...]
    max_r_hat: float | None
    min_bulk_ess: float | None
    min_tail_ess: float | None
    max_mcse_sd_ratio: float | None
    elapsed_seconds: float | None = None
    joint_diagnostics: JointDiagnosticSummary | None = None

    def to_json(self) -> dict[str, object]:
        def finite_or_none(value: float | None) -> float | None:
            return value if value is not None and math.isfinite(value) else None

        return {
            "draws_per_chain": self.draws_per_chain,
            "qualified": self.qualified,
            "failures": list(self.failures),
            "max_r_hat": finite_or_none(self.max_r_hat),
            "min_bulk_ess": finite_or_none(self.min_bulk_ess),
            "min_tail_ess": finite_or_none(self.min_tail_ess),
            "max_mcse_sd_ratio": finite_or_none(self.max_mcse_sd_ratio),
            "elapsed_seconds": finite_or_none(self.elapsed_seconds),
            "joint_diagnostics": (
                None
                if self.joint_diagnostics is None
                else self.joint_diagnostics.to_json()
            ),
        }


@dataclass(frozen=True, slots=True)
class NativeExecutionSegment:
    """Observed execution of a half-open retained-draw interval for all chains."""

    start_draw: int
    stop_draw: int
    workers: int
    elapsed_seconds: float
    solve_attempts: int
    process_ids_by_round: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.start_draw < 0 or self.stop_draw <= self.start_draw or self.workers < 1:
            raise ValueError("execution segment requires ordered draws and workers>=1")
        if (
            not math.isfinite(self.elapsed_seconds)
            or self.elapsed_seconds < 0
            or self.solve_attempts < 0
        ):
            raise ValueError(
                "execution segment counters must be finite and nonnegative"
            )

    def to_json(self) -> dict[str, object]:
        return {
            "start_draw": self.start_draw,
            "stop_draw": self.stop_draw,
            "workers": self.workers,
            "chain_method": "sequential" if self.workers == 1 else "spawn_processes",
            "elapsed_seconds": self.elapsed_seconds,
            "solve_attempts": self.solve_attempts,
            "process_ids_by_round": [list(row) for row in self.process_ids_by_round],
        }


@dataclass(frozen=True, slots=True)
class NativeNutsRun:
    samples: np.ndarray
    sample_stats: Mapping[str, np.ndarray]
    warmup_stats: Mapping[str, np.ndarray] | None
    checkpoints: tuple[PrecisionCheckpoint, ...]
    adapted_step_size: tuple[float, ...]
    elapsed_seconds: float
    value_evaluations: tuple[int, ...]
    gradient_evaluations: tuple[int, ...]
    solver_failures: tuple[int, ...]
    evaluation_count_scope: Literal["chain", "all_chains"]
    continuation: NativeNutsContinuation | None = None
    continuations: tuple[NativeNutsContinuation, ...] | None = None
    warmup_samples: np.ndarray | None = None
    solver_failure_reasons: tuple[tuple[str, int], ...] = ()
    solver_failure_positions: tuple[tuple[str, np.ndarray], ...] = ()
    mass_selection: NativeMassSelection | None = None
    joint_continuation: NativeJointContinuation | None = None
    execution_segments: tuple[NativeExecutionSegment, ...] = ()

    @property
    def execution_segments_complete(self) -> bool:
        completed = 0
        for segment in self.execution_segments:
            if segment.start_draw != completed:
                return False
            completed = segment.stop_draw
        return bool(self.execution_segments) and completed == self.samples.shape[1]


@dataclass(frozen=True, slots=True)
class NativeNutsContinuation:
    """State required to resume one independently adapted Mici chain."""

    state: ChainState
    metric: PositiveDefiniteMatrix
    step_size: float
    rng: np.random.Generator


@dataclass(frozen=True, slots=True)
class NativeJointContinuation:
    """Shared adapted kernel and chain states for a joint NUTS draw round."""

    states: tuple[ChainState, ...]
    metric: PositiveDefiniteMatrix
    step_size: float
    rng: np.random.Generator


def _detached_chain_state(state: ChainState) -> ChainState:
    """Own physical state without caches keyed to a previous Mici System id.

    Every resumed call constructs a new System. Python may recycle its id,
    including after transfer to another process, so retained cache keys cannot
    establish that a computed density, gradient or kinetic term is valid.
    """
    from mici.states import ChainState

    return ChainState(
        pos=state.pos.copy(),
        mom=None if state.mom is None else state.mom.copy(),
        dir=state.dir,
    )


def _detached_mici_result(result: HMCSampleChainsOutputs) -> HMCSampleChainsOutputs:
    return result._replace(
        final_states=[_detached_chain_state(state) for state in result.final_states]
    )


@dataclass(frozen=True, slots=True)
class NativeJointWarmup:
    """Shared joint warmup state before independently seeded retained chains."""

    continuations: tuple[NativeNutsContinuation, ...]
    warmup_stats: Mapping[str, np.ndarray] | None
    elapsed_seconds: float
    value_evaluations: int
    gradient_evaluations: int
    solver_failures: int
    solve_attempts: int = 0


@_mici_interrupt_boundary()
def warm_up_native_nuts_joint(
    target: GradientTarget,
    initial: np.ndarray,
    *,
    tune: int,
    chains: int,
    seed: int,
    max_tree_depth: int,
    target_accept_prob: float,
    dense_mass: bool,
    record_warmup_stats: bool = False,
) -> NativeJointWarmup:
    """Adapt one Mici kernel jointly, then split its final states across chains.

    Initial positions and the shared warmup stream match serial joint NUTS.
    Separate child streams drive retained transitions after the warmup boundary.
    """
    import mici
    from mici.errors import IntegratorError
    from mici.states import ChainState

    from kinedym.backends.native_ode import NativeOdeNumericalError

    if tune < 1 or chains < 2 or max_tree_depth < 1:
        raise ValueError("joint warmup requires tune>=1, chains>=2, depth>=1")
    if not 0 < target_accept_prob < 1:
        raise ValueError("target_accept_prob must be between zero and one")
    if initial.ndim != 1 or not np.all(np.isfinite(initial)):
        raise ValueError("initial position must be a finite vector")
    counts = {"value": 0, "gradient": 0, "solver_failures": 0}

    def value(q: np.ndarray) -> float:
        counts["value"] += 1
        try:
            return -target.log_density(q)
        except KeyboardInterrupt as error:
            raise _MiciInterrupted(error) from error
        except NativeOdeNumericalError as error:
            counts["solver_failures"] += 1
            raise IntegratorError(str(error)) from error

    def gradient(q: np.ndarray) -> tuple[np.ndarray, float]:
        counts["gradient"] += 1
        try:
            logp, grad = target.log_density_and_grad(q)
        except KeyboardInterrupt as error:
            raise _MiciInterrupted(error) from error
        except NativeOdeNumericalError as error:
            counts["solver_failures"] += 1
            raise IntegratorError(str(error)) from error
        return -grad, -logp

    streams = np.random.SeedSequence(seed).spawn(2 * chains + 1)
    states = [
        initial + np.random.default_rng(stream).normal(0.0, 0.015, initial.size)
        for stream in streams[:chains]
    ]
    owner = owned_mici_system(value, gradient)
    system = owner.system
    integrator = mici.integrators.LeapfrogIntegrator(system)
    sampler = mici.samplers.DynamicMultinomialHMC(
        system,
        integrator,
        np.random.default_rng(streams[chains]),
        max_tree_depth=max_tree_depth,
    )
    adapters: list[mici.adapters.Adapter] = [
        mici.adapters.DualAveragingStepSizeAdapter(
            adapt_stat_target=target_accept_prob
        ),
        mici.adapters.OnlineCovarianceMetricAdapter()
        if dense_mass
        else mici.adapters.OnlineVarianceMetricAdapter(),
    ]
    started = perf_counter()
    with owner.sampling():
        result = sampler.sample_chains(
            tune,
            0,
            states,
            adapters=adapters,
            n_worker=1,
            trace_warm_up=record_warmup_stats,
            display_progress=False,
        )
        result = _detached_mici_result(result)
    if any(not isinstance(state, ChainState) for state in result.final_states):
        raise TypeError("Mici did not return resumable joint warmup states")
    continuations = tuple(
        NativeNutsContinuation(
            state=_detached_chain_state(state),
            metric=system.metric,
            step_size=float(integrator.step_size),
            rng=np.random.default_rng(stream),
        )
        for state, stream in zip(
            result.final_states, streams[chains + 1 :], strict=True
        )
    )
    return NativeJointWarmup(
        continuations=continuations,
        warmup_stats=(
            {
                name: np.stack(values, axis=0)
                for name, values in result.statistics.items()
            }
            if record_warmup_stats
            else None
        ),
        elapsed_seconds=perf_counter() - started,
        value_evaluations=counts["value"],
        gradient_evaluations=counts["gradient"],
        solver_failures=counts["solver_failures"],
    )


@dataclass(frozen=True, slots=True)
class NativeMassSelection:
    """Decision from a discarded diagonal-mass pilot."""

    dense_mass: bool
    reason: str
    pilot_seed: int
    sampling_seed: int
    pilot_tune: int
    pilot_draws: int
    max_abs_correlation: float
    full_tree_fraction: float
    mean_n_step: float
    pilot_seconds: float
    value_evaluations: tuple[int, ...]
    gradient_evaluations: tuple[int, ...]
    solver_failures: tuple[int, ...]

    def to_json(self) -> dict[str, object]:
        return {
            "selected_mass": "dense" if self.dense_mass else "diagonal",
            "reason": self.reason,
            "pilot_seed": self.pilot_seed,
            "sampling_seed": self.sampling_seed,
            "pilot_tune": self.pilot_tune,
            "pilot_draws_per_chain": self.pilot_draws,
            "max_abs_within_chain_correlation": self.max_abs_correlation,
            "full_tree_fraction": self.full_tree_fraction,
            "mean_n_step": self.mean_n_step,
            "pilot_seconds": self.pilot_seconds,
            "pilot_logdensity_evaluations": sum(self.value_evaluations)
            + sum(self.gradient_evaluations),
            "pilot_solver_failures": sum(self.solver_failures),
        }


def _max_within_chain_correlation(samples: np.ndarray) -> float:
    """Estimate coordinate correlation without between-chain mean offsets."""
    if samples.shape[2] < 2:
        return 0.0
    centered = samples - samples.mean(axis=1, keepdims=True)
    flattened = centered.reshape(-1, samples.shape[2])
    scale = np.linalg.norm(flattened, axis=0)
    usable = scale > 0
    if np.count_nonzero(usable) < 2:
        return 0.0
    normalized = flattened[:, usable] / scale[usable]
    correlations = normalized.T @ normalized
    np.fill_diagonal(correlations, 0.0)
    return float(np.max(np.abs(correlations)))


def select_native_nuts_mass(
    target: GradientTarget,
    initial: np.ndarray,
    *,
    initial_positions: np.ndarray | None = None,
    tune: int,
    draws: int,
    chains: int,
    seed: int,
    max_tree_depth: int,
    target_accept_prob: float,
    joint_adaptation: bool,
) -> NativeMassSelection:
    """Run a discarded pilot and select a mass matrix before final warmup.

    The pilot is deliberately separate from production. Its small sample
    cannot establish convergence, so this conservative selector treats strong
    within-chain correlation or repeated complete trees as a reason to try a
    dense metric. It makes no claim that the selected metric is optimal.
    """
    if chains < 2:
        raise ValueError("automatic mass selection requires at least two chains")
    if tune < 1 or draws < 2:
        raise ValueError("automatic mass selection requires tune>=1 and draws>=2")
    dimension = initial.size
    if dimension > 64:
        raise ValueError(
            "automatic mass selection supports at most 64 unconstrained coordinates"
        )
    # The production run keeps the caller's seed, so an explicit run with the
    # selected metric replays its chains. Only the discarded pilot uses a
    # separate stream. Its uint32 seed is lossless for JSON consumers.
    pilot_stream = np.random.SeedSequence(seed).spawn(1)[0]
    pilot_seed = int(pilot_stream.generate_state(1, dtype=np.uint32)[0])
    sampling_seed = seed
    if pilot_seed == sampling_seed:
        pilot_seed = (pilot_seed + 1) % 2**32
    pilot_tune = min(tune, max(75, 2 * dimension + 5))
    pilot_draws = min(32, max(16, draws // 16))
    pilot = run_native_nuts(
        target,
        initial,
        initial_positions=initial_positions,
        draws=pilot_draws,
        tune=pilot_tune,
        chains=chains,
        seed=pilot_seed,
        max_tree_depth=max_tree_depth,
        target_accept_prob=target_accept_prob,
        dense_mass=False,
        joint_adaptation=joint_adaptation,
        max_draws=None,
        convergence_rhat_max=1.01,
        convergence_ess_min=400.0,
        convergence_tail_ess_min=400.0,
        convergence_mcse_sd_max=0.05,
    )
    steps = pilot.sample_stats["n_step"]
    full_trees = count_max_tree_saturations(steps, max_tree_depth=max_tree_depth)
    full_tree_fraction = sum(full_trees) / steps.size
    correlation = _max_within_chain_correlation(pilot.samples)
    if pilot_tune < max(50, 2 * dimension):
        dense_mass = False
        reason = "insufficient_pilot_warmup"
    elif correlation >= 0.9:
        dense_mass = True
        reason = "strong_within_chain_correlation"
    elif sum(full_trees) >= 3 and full_tree_fraction >= 0.02:
        dense_mass = True
        reason = "frequent_complete_trees"
    else:
        dense_mass = False
        reason = "no_dense_metric_trigger"
    return NativeMassSelection(
        dense_mass=dense_mass,
        reason=reason,
        pilot_seed=pilot_seed,
        sampling_seed=sampling_seed,
        pilot_tune=pilot_tune,
        pilot_draws=pilot_draws,
        max_abs_correlation=correlation,
        full_tree_fraction=full_tree_fraction,
        mean_n_step=float(np.mean(steps)),
        pilot_seconds=pilot.elapsed_seconds,
        value_evaluations=pilot.value_evaluations,
        gradient_evaluations=pilot.gradient_evaluations,
        solver_failures=pilot.solver_failures,
    )


def qualify_precision(
    samples: np.ndarray,
    *,
    positive_coordinate_indices: tuple[int, ...] = (),
    rhat_max: float,
    ess_min: float,
    tail_ess_min: float,
    mcse_sd_max: float,
) -> PrecisionCheckpoint:
    """Apply all four gates to reported coordinates and joint projections."""
    from kinedym.estimation_qualification import _arviz_diagnostics

    draws = samples.shape[1]
    failures: list[str] = []
    if samples.shape[0] < 2 or draws < 4:
        failures.append("at least two chains and four draws are required")
        return PrecisionCheckpoint(
            draws, False, tuple(failures), None, None, None, None
        )
    positive = set(positive_coordinate_indices)
    if any(index < 0 or index >= samples.shape[2] for index in positive):
        raise ValueError("positive-coordinate index is out of range")
    coordinate_samples: dict[str, np.ndarray] = {}
    for index in range(samples.shape[2]):
        values = samples[:, :, index]
        if index in positive:
            with np.errstate(over="ignore"):
                values = np.exp(values)
        if not np.isfinite(values).all():
            failures.append(f"coordinate {index} contains nonfinite values")
            return PrecisionCheckpoint(
                draws, False, tuple(failures), None, None, None, None
            )
        coordinate_samples[f"q[{index}]"] = values
    joint = joint_diagnostic_samples(coordinate_samples)
    diagnostics = _arviz_diagnostics(joint.samples)
    sd = joint.posterior_sd
    ratios = {
        name: diagnostics.mcse_mean.get(name, float("inf")) / value
        if value > 0 and np.isfinite(value)
        else float("inf")
        for name, value in sd.items()
    }
    rhat = max(diagnostics.r_hat.values(), default=float("inf"))
    bulk = min(diagnostics.bulk_ess.values(), default=0.0)
    tail = min(diagnostics.tail_ess.values(), default=0.0)
    ratio = max(ratios.values(), default=float("inf"))
    if not np.isfinite(rhat) or rhat > rhat_max:
        failures.append(f"R-hat {rhat:.5g} exceeds {rhat_max:.5g}")
    if not np.isfinite(bulk) or bulk < ess_min:
        failures.append(f"bulk ESS {bulk:.5g} below {ess_min:.5g}")
    if not np.isfinite(tail) or tail < tail_ess_min:
        failures.append(f"tail ESS {tail:.5g} below {tail_ess_min:.5g}")
    if not np.isfinite(ratio) or ratio > mcse_sd_max:
        failures.append(f"MCSE/SD {ratio:.5g} exceeds {mcse_sd_max:.5g}")
    return PrecisionCheckpoint(
        draws,
        not failures,
        tuple(failures),
        rhat,
        bulk,
        tail,
        ratio,
        joint_diagnostics=joint.summary,
    )


def advance_mici_streams(rng: np.random.Generator, n_chains: int) -> None:
    """Move past the substreams Mici derived for the preceding sample call.

    Mici derives chain RNGs by jumping from this generator on every
    ``sample_chains`` call. It does not advance the base generator when the
    resumed states already have momentum, so a staged caller must do so.
    """
    if n_chains < 1:
        raise ValueError("n_chains must be positive")
    bit_generator = rng.bit_generator
    if not isinstance(bit_generator, np.random.PCG64):
        raise TypeError("staged Mici sampling requires a PCG64 generator")
    bit_generator.state = bit_generator.jumped(n_chains).state


def count_max_tree_saturations(
    n_step: np.ndarray, *, max_tree_depth: int
) -> tuple[int, ...]:
    """Count full Mici trees per chain from integration steps.

    Mici records the final loop index as ``tree_depth``, so that statistic
    never equals its configured maximum. A full depth-limited trajectory
    instead takes ``2**max_tree_depth - 1`` integration steps.
    """
    if max_tree_depth < 1:
        raise ValueError("max_tree_depth must be positive")
    if n_step.ndim != 2:
        raise ValueError("n_step must have chain and draw axes")
    max_steps = 2**max_tree_depth - 1
    return tuple(int(np.count_nonzero(chain >= max_steps)) for chain in n_step)


def _random_hmc_step_range(
    step_size: float, bounds: tuple[int, int] | None
) -> tuple[int, int]:
    """Inclusive leapfrog counts for randomized HMC.

    An omitted range uses one step through the static-HMC default trajectory
    ``2π / step_size``, and at least two so Mici's strict upper bound holds.
    """
    if bounds is not None:
        return bounds
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be finite and positive")
    return (1, max(2, round(math.tau / step_size)))


@_mici_interrupt_boundary()
def run_native_nuts(
    target: GradientTarget,
    initial: np.ndarray,
    *,
    initial_positions: np.ndarray | None = None,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    max_tree_depth: int,
    target_accept_prob: float,
    dense_mass: bool,
    max_draws: int | None,
    convergence_rhat_max: float,
    convergence_ess_min: float,
    convergence_tail_ess_min: float,
    convergence_mcse_sd_max: float,
    positive_coordinate_indices: tuple[int, ...] = (),
    joint_adaptation: bool = False,
    record_warmup_stats: bool = False,
    record_warmup_positions: bool = False,
    record_solver_failure_positions: bool = False,
    fixed_metric: np.ndarray | None = None,
    step_size_reg_coefficient: float = 0.05,
    _chain_streams: tuple[np.random.SeedSequence, ...] | None = None,
    _chain_continuation: NativeNutsContinuation | None = None,
    _chain_continuations: tuple[NativeNutsContinuation, ...] | None = None,
    _joint_continuation: NativeJointContinuation | None = None,
    _capture_continuation: bool = False,
    _sampler_kind: Literal["nuts", "hmc", "random_hmc"] = "nuts",
    _hmc_num_steps: int | None = None,
    _hmc_trajectory_length: float | None = None,
    _hmc_step_size: float | None = None,
    _random_hmc_steps: tuple[int, int] | None = None,
) -> NativeNutsRun:
    """Extend serial Mici chains, optionally using a fixed momentum metric.

    ``record_warmup_positions`` retains the position trace from the first
    warmup stage. It is separate from ``record_warmup_stats`` and cannot be
    used when continuing an already adapted chain.

    ``record_solver_failure_positions`` retains positions where native ODE
    numerical errors were rejected. It is intended for failure diagnostics.
    """
    try:
        import mici
        from mici.errors import IntegratorError
        from mici.states import ChainState
    except ImportError as error:
        raise ImportError(
            "native_nuts requires Kinedym's core mici dependency"
        ) from error
    from kinedym.backends.native_ode import NativeOdeNumericalError
    from kinedym.native_hmc_transitions import (
        record_trajectory_health,
        trajectory_divergences,
    )

    continuing = (
        _chain_continuation is not None
        or _chain_continuations is not None
        or _joint_continuation is not None
    )
    minimum_draws = 1 if continuing else 2
    if draws < minimum_draws or tune < 1 or chains < 1 or max_tree_depth < 1:
        raise ValueError("draws>=2, tune>=1, chains>=1 and max_tree_depth>=1 required")
    if _chain_continuation is not None and (chains != 1 or joint_adaptation):
        raise ValueError("NUTS continuation requires one independently adapted chain")
    if _chain_continuations is not None and (
        _chain_continuation is not None
        or len(_chain_continuations) != chains
        or joint_adaptation
    ):
        raise ValueError("NUTS continuations must match independent chains")
    if _joint_continuation is not None and (
        not joint_adaptation
        or _chain_continuation is not None
        or _chain_continuations is not None
        or len(_joint_continuation.states) != chains
    ):
        raise ValueError("joint NUTS continuation must match the joint chains")
    if record_warmup_positions and continuing:
        raise ValueError("warmup positions are unavailable for a continued chain")
    if not 0 < target_accept_prob < 1:
        raise ValueError("target_accept_prob must be between zero and one")
    if not math.isfinite(step_size_reg_coefficient) or step_size_reg_coefficient <= 0:
        raise ValueError("step_size_reg_coefficient must be finite and positive")
    if max_draws is not None and max_draws < draws:
        raise ValueError("max_draws must be at least draws")
    if joint_adaptation and chains < 2:
        raise ValueError("joint adaptation requires at least two chains")
    if _sampler_kind in {"hmc", "random_hmc"} and joint_adaptation:
        raise ValueError(f"{_sampler_kind} does not support joint adaptation")
    if _random_hmc_steps is not None:
        lower, upper = _random_hmc_steps
        if lower < 1 or upper <= lower:
            raise ValueError(
                "random HMC step bounds must satisfy 1 <= min_steps < max_steps"
            )
    if (
        not np.isfinite(convergence_rhat_max)
        or convergence_rhat_max < 1
        or any(
            not np.isfinite(value) or value <= 0
            for value in (
                convergence_ess_min,
                convergence_tail_ess_min,
                convergence_mcse_sd_max,
            )
        )
    ):
        raise ValueError("precision thresholds must be finite and positive")
    if initial.ndim != 1 or not np.all(np.isfinite(initial)):
        raise ValueError("initial position must be a finite vector")
    if initial_positions is not None:
        starts = np.asarray(initial_positions, dtype=float)
        if starts.shape != (chains, initial.size) or not np.all(np.isfinite(starts)):
            raise ValueError(
                "initial_positions must be finite with shape (chains, dimensions)"
            )
    else:
        starts = None
    if fixed_metric is not None:
        if dense_mass:
            raise ValueError("fixed metric cannot use dense mass adaptation")
        fixed_metric = np.asarray(fixed_metric, dtype=np.float64).copy()
        if not np.all(np.isfinite(fixed_metric)):
            raise ValueError("fixed metric must be finite")
        if fixed_metric.ndim == 1:
            if fixed_metric.shape != initial.shape or np.any(fixed_metric <= 0):
                raise ValueError("fixed diagonal metric must be positive and aligned")
        elif fixed_metric.ndim == 2:
            if fixed_metric.shape != (initial.size, initial.size) or not np.allclose(
                fixed_metric, fixed_metric.T, rtol=1e-12, atol=1e-12
            ):
                raise ValueError("fixed dense metric must be symmetric and aligned")
            try:
                np.linalg.cholesky(fixed_metric)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    "fixed dense metric must be positive definite"
                ) from error
        else:
            raise ValueError("fixed metric must be diagonal or dense")

    count_slots = 1 if joint_adaptation else chains
    value_counts = [0] * count_slots
    gradient_counts = [0] * count_slots
    failure_counts = [0] * count_slots
    failure_reasons: dict[str, int] = {}
    failure_positions: list[tuple[str, np.ndarray]] = []
    active_chain = 0

    def value(q: np.ndarray) -> float:
        value_counts[active_chain] += 1
        if not np.all(np.isfinite(q)):
            raise IntegratorError("nonfinite proposal coordinates")
        try:
            logp = target.log_density(q)
        except KeyboardInterrupt as error:
            raise _MiciInterrupted(error) from error
        except NativeOdeNumericalError as error:
            failure_counts[active_chain] += 1
            message = f"value: {error}"
            failure_reasons[message] = failure_reasons.get(message, 0) + 1
            if record_solver_failure_positions:
                failure_positions.append((message, q.copy()))
            raise IntegratorError(str(error)) from error
        if not math.isfinite(logp):
            raise IntegratorError("nonfinite proposal log density")
        return -logp

    def gradient(q: np.ndarray) -> tuple[np.ndarray, float]:
        gradient_counts[active_chain] += 1
        if not np.all(np.isfinite(q)):
            raise IntegratorError("nonfinite proposal coordinates")
        try:
            logp, grad = target.log_density_and_grad(q)
        except KeyboardInterrupt as error:
            raise _MiciInterrupted(error) from error
        except NativeOdeNumericalError as error:
            failure_counts[active_chain] += 1
            message = f"gradient: {error}"
            failure_reasons[message] = failure_reasons.get(message, 0) + 1
            if record_solver_failure_positions:
                failure_positions.append((message, q.copy()))
            raise IntegratorError(str(error)) from error
        if not math.isfinite(logp) or not np.all(np.isfinite(grad)):
            raise IntegratorError("nonfinite proposal target gradient")
        return -grad, -logp

    stream_count = chains + 1 if joint_adaptation else chains
    if _chain_streams is not None and len(_chain_streams) != stream_count:
        raise ValueError("chain seed stream count differs from sampler policy")
    streams = (
        _chain_streams
        if _chain_streams is not None
        else tuple(np.random.SeedSequence(seed).spawn(stream_count))
    )
    samplers: list[
        mici.samplers.DynamicMultinomialHMC
        | mici.samplers.StaticMetropolisHMC
        | mici.samplers.RandomMetropolisHMC
    ] = []
    integrators = []
    systems = []
    owners: list[MiciSystemOwner] = []
    rngs: list[np.random.Generator] = []
    states: list[ChainState | np.ndarray] = []
    for chain, stream in enumerate(streams[:chains]):
        continuation = (
            _chain_continuations[chain]
            if _chain_continuations is not None
            else _chain_continuation
            if chain == 0
            else None
        )
        rng = (
            continuation.rng
            if continuation is not None
            else np.random.default_rng(stream)
        )
        states.append(
            _detached_chain_state(_joint_continuation.states[chain])
            if _joint_continuation is not None
            else _detached_chain_state(continuation.state)
            if continuation is not None
            else starts[chain].copy()
            if starts is not None
            else initial + rng.normal(0.0, 0.015, initial.size)
        )
        if joint_adaptation:
            continue
        owner = owned_mici_system(
            value,
            gradient,
            metric=continuation.metric if continuation is not None else fixed_metric,
        )
        system = owner.system
        integrator = mici.integrators.LeapfrogIntegrator(
            system, step_size=_hmc_step_size
        )
        if continuation is not None:
            integrator.step_size = continuation.step_size
        sampler: (
            mici.samplers.DynamicMultinomialHMC
            | mici.samplers.StaticMetropolisHMC
            | mici.samplers.RandomMetropolisHMC
        )
        if _sampler_kind == "hmc":
            assert _hmc_step_size is not None
            if _hmc_num_steps is None:
                assert _hmc_trajectory_length is not None
                effective_step_size = (
                    continuation.step_size
                    if continuation is not None
                    else _hmc_step_size
                )
                initial_steps = max(
                    1, round(_hmc_trajectory_length / effective_step_size)
                )
            else:
                initial_steps = _hmc_num_steps
            sampler = mici.samplers.StaticMetropolisHMC(
                system, integrator, rng, n_step=initial_steps
            )
            record_trajectory_health(sampler)
        elif _sampler_kind == "random_hmc":
            assert _hmc_step_size is not None
            effective_step_size = (
                continuation.step_size if continuation is not None else _hmc_step_size
            )
            sampler = mici.samplers.RandomMetropolisHMC(
                system,
                integrator,
                rng,
                n_step_range=_random_hmc_step_range(
                    effective_step_size, _random_hmc_steps
                ),
            )
            record_trajectory_health(sampler)
        else:
            sampler = mici.samplers.DynamicMultinomialHMC(
                system, integrator, rng, max_tree_depth=max_tree_depth
            )
        samplers.append(sampler)
        integrators.append(integrator)
        systems.append(system)
        owners.append(owner)
        rngs.append(rng)
    if joint_adaptation:
        owner = owned_mici_system(
            value,
            gradient,
            metric=(
                _joint_continuation.metric
                if _joint_continuation is not None
                else fixed_metric
            ),
        )
        system = owner.system
        integrator = mici.integrators.LeapfrogIntegrator(system)
        if _joint_continuation is not None:
            integrator.step_size = _joint_continuation.step_size
        sampler_rng = (
            _joint_continuation.rng
            if _joint_continuation is not None
            else np.random.default_rng(streams[chains])
        )
        samplers.append(
            mici.samplers.DynamicMultinomialHMC(
                system, integrator, sampler_rng, max_tree_depth=max_tree_depth
            )
        )
        integrators.append(integrator)
        systems.append(system)
        rngs.append(sampler_rng)

    sample_chunks: list[list[np.ndarray]] = [[] for _ in range(chains)]
    stat_chunks: dict[str, list[list[np.ndarray]]] = {}
    warmup_by_chain: dict[str, list[np.ndarray]] = {}
    warmup_positions_by_chain: list[np.ndarray | None] = [None] * chains
    checkpoints: list[PrecisionCheckpoint] = []
    total = 0
    budget = draws if max_draws is None else max_draws
    started = perf_counter()
    while total < budget:
        count = min(draws, budget - total)
        first_stage = total == 0 and not continuing
        trace_warmup = (record_warmup_stats or record_warmup_positions) and first_stage
        warmup_offset = tune if trace_warmup else 0
        sampling_options = {"trace_warm_up": True} if trace_warmup else {}
        if joint_adaptation:
            if not first_stage:
                advance_mici_streams(rngs[0], chains)
            adapters = (
                [
                    mici.adapters.DualAveragingStepSizeAdapter(
                        adapt_stat_target=target_accept_prob,
                        log_step_size_reg_coefficient=step_size_reg_coefficient,
                    ),
                ]
                + (
                    []
                    if fixed_metric is not None
                    else [
                        mici.adapters.OnlineCovarianceMetricAdapter()
                        if dense_mass
                        else mici.adapters.OnlineVarianceMetricAdapter()
                    ]
                )
                if first_stage
                else []
            )
            with owner.sampling():
                result = samplers[0].sample_chains(
                    tune if first_stage else 0,
                    count,
                    states,
                    adapters=adapters,
                    n_worker=1,
                    display_progress=False,
                    **sampling_options,
                )
                result = _detached_mici_result(result)
            states = list(result.final_states)
            stats = {**result.statistics, "energy": result.traces["hamiltonian"]}
            if record_warmup_positions and trace_warmup:
                for chain in range(chains):
                    warmup_positions_by_chain[chain] = np.asarray(
                        result.traces["pos"][chain][:warmup_offset]
                    )
            if record_warmup_stats and trace_warmup:
                for name, values in result.statistics.items():
                    warmup_by_chain[name] = [
                        np.asarray(value[:warmup_offset]) for value in values
                    ]
            for chain in range(chains):
                sample_chunks[chain].append(
                    np.asarray(result.traces["pos"][chain][warmup_offset:])
                )
                for name, values in stats.items():
                    if name not in stat_chunks:
                        stat_chunks[name] = [[] for _ in range(chains)]
                    stat_chunks[name][chain].append(
                        np.asarray(values[chain][warmup_offset:])
                    )
        else:
            for chain, sampler in enumerate(samplers):
                active_chain = chain
                if not first_stage:
                    advance_mici_streams(rngs[chain], 1)
                adapters = (
                    [
                        mici.adapters.DualAveragingStepSizeAdapter(
                            adapt_stat_target=target_accept_prob,
                            log_step_size_reg_coefficient=step_size_reg_coefficient,
                        ),
                    ]
                    + (
                        []
                        if fixed_metric is not None
                        else [
                            mici.adapters.OnlineCovarianceMetricAdapter()
                            if dense_mass
                            else mici.adapters.OnlineVarianceMetricAdapter()
                        ]
                    )
                    if first_stage
                    else []
                )
                if _sampler_kind == "hmc" and _hmc_num_steps is None and first_stage:
                    assert isinstance(sampler, mici.samplers.StaticMetropolisHMC)
                    with owners[chain].sampling():
                        warmup = sampler.sample_chains(
                            tune,
                            0,
                            [states[chain]],
                            adapters=adapters,
                            n_worker=1,
                            display_progress=False,
                        )
                        warmup = _detached_mici_result(warmup)
                    states[chain] = warmup.final_states[0]
                    assert _hmc_trajectory_length is not None
                    sampler.n_step = max(
                        1,
                        round(_hmc_trajectory_length / integrators[chain].step_size),
                    )
                    advance_mici_streams(rngs[chain], 1)
                    adapters = []
                if (
                    _sampler_kind == "random_hmc"
                    and _random_hmc_steps is None
                    and first_stage
                ):
                    with owners[chain].sampling():
                        warmup = sampler.sample_chains(
                            tune,
                            0,
                            [states[chain]],
                            adapters=adapters,
                            n_worker=1,
                            display_progress=False,
                        )
                        warmup = _detached_mici_result(warmup)
                    states[chain] = warmup.final_states[0]
                    assert isinstance(sampler, mici.samplers.RandomMetropolisHMC)
                    sampler.n_step_range = _random_hmc_step_range(
                        integrators[chain].step_size, None
                    )
                    advance_mici_streams(rngs[chain], 1)
                    adapters = []
                warmup_count = tune if first_stage and adapters else 0
                with owners[chain].sampling():
                    result = sampler.sample_chains(
                        warmup_count,
                        count,
                        [states[chain]],
                        adapters=adapters,
                        n_worker=1,
                        display_progress=False,
                        **sampling_options,
                    )
                    result = _detached_mici_result(result)
                states[chain] = result.final_states[0]
                sample_chunks[chain].append(
                    np.asarray(result.traces["pos"][0][warmup_offset:])
                )
                if record_warmup_positions and trace_warmup:
                    warmup_positions_by_chain[chain] = np.asarray(
                        result.traces["pos"][0][:warmup_offset]
                    )
                if record_warmup_stats and trace_warmup:
                    for name, values in result.statistics.items():
                        warmup_by_chain.setdefault(name, []).append(
                            np.asarray(values[0][:warmup_offset])
                        )
                stats = {
                    **result.statistics,
                    "energy": result.traces["hamiltonian"],
                }
                for name, values in stats.items():
                    if name not in stat_chunks:
                        stat_chunks[name] = [[] for _ in range(chains)]
                    stat_chunks[name][chain].append(
                        np.asarray(values[0][warmup_offset:])
                    )
        total += count
        samples = np.stack(
            [np.concatenate(chunks, axis=0) for chunks in sample_chunks], axis=0
        )
        if max_draws is not None:
            checkpoint = qualify_precision(
                samples,
                positive_coordinate_indices=positive_coordinate_indices,
                rhat_max=convergence_rhat_max,
                ess_min=convergence_ess_min,
                tail_ess_min=convergence_tail_ess_min,
                mcse_sd_max=convergence_mcse_sd_max,
            )
            checkpoint = replace(checkpoint, elapsed_seconds=perf_counter() - started)
            checkpoints.append(checkpoint)
            if consecutive_precision_met(checkpoints):
                break
    statistics = {
        name: np.stack(
            [np.concatenate(chunks, axis=0) for chunks in chain_chunks], axis=0
        )
        for name, chain_chunks in stat_chunks.items()
    }
    if "accept_stat" in statistics:
        statistics["acceptance_rate"] = statistics["accept_stat"]
    if "n_step" in statistics:
        statistics["n_steps"] = statistics["n_step"]
    if _sampler_kind in {"hmc", "random_hmc"}:
        statistics["diverging"] = trajectory_divergences(statistics)
    continuation = None
    continuations = None
    joint_continuation = None
    if _capture_continuation:
        resumable_states = [
            _detached_chain_state(state)
            for state in states
            if isinstance(state, ChainState)
        ]
        if len(resumable_states) != chains:
            raise TypeError("Mici did not return a resumable chain state")
        if joint_adaptation:
            joint_continuation = NativeJointContinuation(
                states=tuple(resumable_states),
                metric=systems[0].metric,
                step_size=float(integrators[0].step_size),
                rng=rngs[0],
            )
        else:
            continuations = tuple(
                NativeNutsContinuation(
                    state=state,
                    metric=systems[index].metric,
                    step_size=float(integrators[index].step_size),
                    rng=rngs[index],
                )
                for index, state in enumerate(resumable_states)
            )
            if chains == 1:
                continuation = continuations[0]
    warmup_samples = None
    if record_warmup_positions:
        if any(samples is None for samples in warmup_positions_by_chain):
            raise RuntimeError("Mici did not return the requested warmup positions")
        warmup_samples = np.stack(
            [samples for samples in warmup_positions_by_chain if samples is not None]
        )
    return NativeNutsRun(
        samples=samples,
        sample_stats=statistics,
        warmup_stats=(
            {name: np.stack(values, axis=0) for name, values in warmup_by_chain.items()}
            if record_warmup_stats
            else None
        ),
        checkpoints=tuple(checkpoints),
        adapted_step_size=(
            (float(integrators[0].step_size),) * chains
            if joint_adaptation
            else tuple(float(item.step_size) for item in integrators)
        ),
        elapsed_seconds=perf_counter() - started,
        value_evaluations=tuple(value_counts),
        gradient_evaluations=tuple(gradient_counts),
        solver_failures=tuple(failure_counts),
        evaluation_count_scope="all_chains" if joint_adaptation else "chain",
        continuation=continuation,
        continuations=continuations,
        warmup_samples=warmup_samples,
        solver_failure_reasons=tuple(sorted(failure_reasons.items())),
        solver_failure_positions=tuple(failure_positions),
        joint_continuation=joint_continuation,
    )


def run_native_hmc(
    target: GradientTarget,
    initial: np.ndarray,
    *,
    initial_positions: np.ndarray | None = None,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    num_steps: int | None = None,
    trajectory_length: float | None = None,
    step_size: float = 1.0,
    target_accept_prob: float = 0.8,
    dense_mass: bool = False,
    max_draws: int | None = None,
    convergence_rhat_max: float = 1.01,
    convergence_ess_min: float = 400.0,
    convergence_tail_ess_min: float = 400.0,
    convergence_mcse_sd_max: float = 0.05,
    positive_coordinate_indices: tuple[int, ...] = (),
    _chain_continuations: tuple[NativeNutsContinuation, ...] | None = None,
    _capture_continuation: bool = False,
) -> NativeNutsRun:
    """Sample fixed-step Mici HMC with the native gradient target."""
    kernel = NativeHmcKernel(num_steps, trajectory_length, step_size)
    return run_native_nuts(
        target,
        initial,
        initial_positions=initial_positions,
        draws=draws,
        tune=tune,
        chains=chains,
        seed=seed,
        max_tree_depth=1,
        target_accept_prob=target_accept_prob,
        dense_mass=dense_mass,
        max_draws=max_draws,
        convergence_rhat_max=convergence_rhat_max,
        convergence_ess_min=convergence_ess_min,
        convergence_tail_ess_min=convergence_tail_ess_min,
        convergence_mcse_sd_max=convergence_mcse_sd_max,
        positive_coordinate_indices=positive_coordinate_indices,
        _sampler_kind="hmc",
        _hmc_num_steps=num_steps,
        _hmc_trajectory_length=kernel.effective_trajectory_length,
        _hmc_step_size=step_size,
        _chain_continuations=_chain_continuations,
        _capture_continuation=_capture_continuation,
    )


def run_native_random_hmc(
    target: GradientTarget,
    initial: np.ndarray,
    *,
    initial_positions: np.ndarray | None = None,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    min_steps: int | None = None,
    max_steps: int | None = None,
    step_size: float = 1.0,
    target_accept_prob: float = 0.8,
    dense_mass: bool = False,
    max_draws: int | None = None,
    convergence_rhat_max: float = 1.01,
    convergence_ess_min: float = 400.0,
    convergence_tail_ess_min: float = 400.0,
    convergence_mcse_sd_max: float = 0.05,
    positive_coordinate_indices: tuple[int, ...] = (),
    _chain_continuations: tuple[NativeNutsContinuation, ...] | None = None,
    _capture_continuation: bool = False,
) -> NativeNutsRun:
    """Sample randomized-trajectory Mici HMC with the native gradient target."""
    kernel = NativeRandomHmcKernel(min_steps, max_steps, step_size)
    return run_native_nuts(
        target,
        initial,
        initial_positions=initial_positions,
        draws=draws,
        tune=tune,
        chains=chains,
        seed=seed,
        max_tree_depth=1,
        target_accept_prob=target_accept_prob,
        dense_mass=dense_mass,
        max_draws=max_draws,
        convergence_rhat_max=convergence_rhat_max,
        convergence_ess_min=convergence_ess_min,
        convergence_tail_ess_min=convergence_tail_ess_min,
        convergence_mcse_sd_max=convergence_mcse_sd_max,
        positive_coordinate_indices=positive_coordinate_indices,
        _sampler_kind="random_hmc",
        _hmc_step_size=step_size,
        _random_hmc_steps=kernel.step_bounds,
        _chain_continuations=_chain_continuations,
        _capture_continuation=_capture_continuation,
    )
