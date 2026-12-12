"""Fixed-length Mici HMC transitions that record trajectory health.

Mici's NUTS flags a divergence when the energy error at any leapfrog step
exceeds ``max_delta_h``. Its static and randomized Metropolis transitions
instead stop silently on ``IntegratorError`` and check only the end point.
These subclasses keep Mici's transition exactly: the same integrator calls,
random draws, acceptance decision and statistics. They add two per-draw
statistics so health can apply the NUTS definition to every geometry:

``integration_error``
    The trajectory stopped early on an ``IntegratorError``.
``max_energy_error``
    The largest ``H(step) - H(start)`` over the completed steps; ``+inf``
    when a step's energy is not finite and NaN when no step completed.

Imported lazily by the native runners, as Mici is.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from mici.errors import ConvergenceError, IntegratorError, NonReversibleStepError
from mici.samplers import RandomMetropolisHMC, StaticMetropolisHMC
from mici.states import ChainState
from mici.transitions import (
    MetropolisIntegrationTransition,
    MetropolisRandomIntegrationTransition,
    MetropolisStaticIntegrationTransition,
)

#: Mici's ``DynamicMultinomialHMC`` default ``max_delta_h``.
DIVERGENCE_ENERGY_THRESHOLD = 1000.0

type TransitionStatistics = dict[str, float | int | bool | np.generic]

# Mici logs each terminated trajectory on its own transitions logger.
_MICI_LOGGER = logging.getLogger("mici.transitions")


def _register_statistics(transition: MetropolisIntegrationTransition) -> None:
    transition.statistic_types["integration_error"] = (bool, False)
    transition.statistic_types["max_energy_error"] = (np.float64, math.nan)


def _sample_recorded(
    transition: MetropolisIntegrationTransition,
    state: ChainState,
    n_step: int,
    rng: np.random.Generator,
) -> tuple[ChainState, TransitionStatistics]:
    """Mici's ``_sample_n_step`` with the two health statistics recorded."""
    system = transition.system
    h_init = system.h(state)
    state_p = state
    integration_error = False
    max_energy_error = math.nan
    stats: TransitionStatistics = {
        "convergence_error": False,
        "non_reversible_step": False,
        "step_size": transition.integrator.step_size,
    }
    completed = 0
    try:
        for _ in range(n_step):
            state_p = transition.integrator.step(state_p)
            completed += 1
            energy_error = system.h(state_p) - h_init
            if not math.isfinite(energy_error):
                energy_error = math.inf
            max_energy_error = (
                energy_error
                if math.isnan(max_energy_error)
                else max(max_energy_error, energy_error)
            )
    except IntegratorError as error:
        integration_error = True
        stats["n_step"] = completed
        _MICI_LOGGER.info(f"Terminating trajectory due to error:\n{error!s}")
        if isinstance(error, NonReversibleStepError):
            stats["non_reversible_step"] = True
        elif isinstance(error, ConvergenceError):
            stats["convergence_error"] = True
    else:
        stats["n_step"] = n_step
        # Reverse integration direction of proposal to form an involution.
        state_p.dir *= -1
    if state_p is not state:
        h_diff = h_init - system.h(state_p)
        # min(0, NaN) is 0, so NaN must be rejected explicitly.
        accept_prob = 0.0 if np.isnan(h_diff) else float(np.exp(min(0, h_diff)))
    else:
        accept_prob = 0.0
    stats["metrop_accept_prob"] = accept_prob
    stats["accept_stat"] = accept_prob if not integration_error else 0.0
    stats["integration_error"] = integration_error
    stats["max_energy_error"] = max_energy_error
    if not integration_error and rng.uniform() < accept_prob:
        state = state_p
    # The extended target is symmetric in direction, so this keeps it invariant.
    state.dir *= -1
    return state, stats


class RecordedStaticTransition(MetropolisStaticIntegrationTransition):
    """Mici's fixed-step Metropolis transition with health statistics."""

    def __init__(self, source: MetropolisStaticIntegrationTransition) -> None:
        super().__init__(source.system, source.integrator, source.n_step)
        _register_statistics(self)

    def _sample_n_step(
        self, state: ChainState, n_step: int, rng: np.random.Generator
    ) -> tuple[ChainState, TransitionStatistics]:
        return _sample_recorded(self, state, n_step, rng)


class RecordedRandomTransition(MetropolisRandomIntegrationTransition):
    """Mici's randomized-step Metropolis transition with health statistics."""

    def __init__(self, source: MetropolisRandomIntegrationTransition) -> None:
        super().__init__(source.system, source.integrator, source.n_step_range)
        _register_statistics(self)

    def _sample_n_step(
        self, state: ChainState, n_step: int, rng: np.random.Generator
    ) -> tuple[ChainState, TransitionStatistics]:
        return _sample_recorded(self, state, n_step, rng)


def record_trajectory_health(
    sampler: StaticMetropolisHMC | RandomMetropolisHMC,
) -> None:
    """Replace a Metropolis HMC sampler's integration transition in place."""
    source = sampler.transitions["integration_transition"]
    if isinstance(source, MetropolisStaticIntegrationTransition):
        sampler.transitions["integration_transition"] = RecordedStaticTransition(source)
    elif isinstance(source, MetropolisRandomIntegrationTransition):
        sampler.transitions["integration_transition"] = RecordedRandomTransition(source)
    else:
        raise TypeError("trajectory health requires a Metropolis HMC transition")


def trajectory_divergences(statistics: dict[str, np.ndarray]) -> np.ndarray:
    """Per-draw NUTS-equivalent divergence flags for fixed-length HMC."""
    energy = statistics["max_energy_error"]
    return np.asarray(
        statistics["convergence_error"]
        | statistics["non_reversible_step"]
        | statistics["integration_error"]
        # NaN only when no step completed, which is an integration error.
        | (np.nan_to_num(energy, nan=-math.inf) > DIVERGENCE_ENERGY_THRESHOLD),
        dtype=bool,
    )
