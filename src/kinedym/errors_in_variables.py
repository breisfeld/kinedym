"""JAX-free errors-in-variables inference for uncertain collection times."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, overload

import numpy as np
from scipy.stats import truncnorm

from kinedym.backends.errors import IntegrationError
from kinedym.backends.scipy import ScipySolverOptions, solve_model
from kinedym.demetropolisz import DEMetropolisZRun, run_demetropolisz
from kinedym.ir import ModelIR
from kinedym.sampling import RandomWalkRun, run_random_walk_metropolis


@dataclass(slots=True)
class ErrorsInVariablesTarget:
    """Truncated-normal collection times with lognormal state observations.

    Latent times stay in the input row order. The SciPy solver receives sorted
    unique times; its predictions are then gathered back to that row order.
    Scheduled and root events use the same semantics as regular SciPy solves.
    """

    model: ModelIR
    observed_outputs: Sequence[str]
    observations: np.ndarray
    time_means: np.ndarray
    time_sds: np.ndarray
    time_lowers: np.ndarray
    time_uppers: np.ndarray
    observation_geometric_sd: float
    solver_options: ScipySolverOptions | None = None
    _state_indices: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.model.discrete_system is not None:
            raise ValueError("errors-in-variables times require a continuous ODE model")
        if self.model.root_events and (
            self.solver_options is None or np.isinf(self.solver_options.max_step)
        ):
            raise ValueError(
                "uncertain-time root events require finite solver max_step"
            )
        state_index = {
            state.name: index for index, state in enumerate(self.model.states)
        }
        unknown = [name for name in self.observed_outputs if name not in state_index]
        if unknown:
            raise ValueError(f"latent-time outputs must be states: {unknown!r}")
        self._state_indices = np.asarray(
            [state_index[name] for name in self.observed_outputs], dtype=int
        )
        self.observations = np.asarray(self.observations, dtype=float)
        self.time_means = np.asarray(self.time_means, dtype=float)
        self.time_sds = np.asarray(self.time_sds, dtype=float)
        self.time_lowers = np.asarray(self.time_lowers, dtype=float)
        self.time_uppers = np.asarray(self.time_uppers, dtype=float)
        shape = self.time_means.shape
        if len(shape) != 1 or not shape[0]:
            raise ValueError("latent-time arrays must be nonempty vectors")
        if self.observations.shape != (shape[0], len(self.observed_outputs)):
            raise ValueError(
                "observations must have shape "
                f"{(shape[0], len(self.observed_outputs))!r}"
            )
        if any(
            values.shape != shape
            for values in (self.time_sds, self.time_lowers, self.time_uppers)
        ):
            raise ValueError("all latent-time arrays must have the same shape")
        if not all(
            np.all(np.isfinite(values))
            for values in (
                self.time_means,
                self.time_sds,
                self.time_lowers,
                self.time_uppers,
            )
        ):
            raise ValueError("all latent-time prior values must be finite")
        if np.any(self.time_sds <= 0):
            raise ValueError("latent-time standard deviations must be positive")
        if np.any(self.time_lowers < 0) or np.any(self.time_lowers >= self.time_uppers):
            raise ValueError(
                "latent-time bounds must be nonnegative with lower < upper"
            )
        if not np.all(np.isfinite(self.observations)) or np.any(self.observations <= 0):
            raise ValueError("lognormal observations must be finite and positive")
        if (
            not math.isfinite(self.observation_geometric_sd)
            or self.observation_geometric_sd <= 1
        ):
            raise ValueError("observation geometric SD must be greater than one")

    @property
    def initial(self) -> np.ndarray:
        """A valid initial point even if a prior mean lies outside its bounds."""
        midpoint = 0.5 * (self.time_lowers + self.time_uppers)
        return np.where(
            (self.time_means > self.time_lowers) & (self.time_means < self.time_uppers),
            self.time_means,
            midpoint,
        )

    def log_terms(self, latent_times: np.ndarray) -> tuple[float, float]:
        """Return prior and observed-data log densities for latent times."""
        times = np.asarray(latent_times, dtype=float)
        if times.shape != self.time_means.shape:
            raise ValueError("latent times must match the prior array shape")
        if not np.all(np.isfinite(times)) or np.any(
            (times < self.time_lowers) | (times > self.time_uppers)
        ):
            return -math.inf, -math.inf
        lower = (self.time_lowers - self.time_means) / self.time_sds
        upper = (self.time_uppers - self.time_means) / self.time_sds
        prior = float(
            np.sum(
                truncnorm.logpdf(
                    times,
                    lower,
                    upper,
                    loc=self.time_means,
                    scale=self.time_sds,
                )
            )
        )
        if not math.isfinite(prior):
            return -math.inf, -math.inf
        sorted_times, original_positions = np.unique(times, return_inverse=True)
        try:
            solution = solve_model(
                self.model,
                sorted_times.tolist(),
                solver_options=self.solver_options,
            )
        except IntegrationError:
            return prior, -math.inf
        if len(solution.times) != len(sorted_times):
            return prior, -math.inf
        predictions = solution.values[original_positions[:, None], self._state_indices]
        if not np.all(np.isfinite(predictions)) or np.any(predictions <= 0):
            return prior, -math.inf
        sdlog = math.log(self.observation_geometric_sd)
        residual = np.log(self.observations / predictions) / sdlog
        likelihood = float(
            np.sum(
                -0.5 * residual**2
                - np.log(self.observations)
                - math.log(sdlog)
                - 0.5 * math.log(2.0 * math.pi)
            )
        )
        return prior, likelihood

    def log_density(self, latent_times: np.ndarray) -> float:
        prior, likelihood = self.log_terms(latent_times)
        return prior + likelihood

    @overload
    def sample(
        self,
        *,
        draws: int,
        tune: int,
        chains: int,
        seed: int,
        sampler: Literal["random_walk"] = "random_walk",
    ) -> RandomWalkRun: ...

    @overload
    def sample(
        self,
        *,
        draws: int,
        tune: int,
        chains: int,
        seed: int,
        sampler: Literal["demetropolisz"],
    ) -> DEMetropolisZRun: ...

    def sample(
        self,
        *,
        draws: int,
        tune: int,
        chains: int,
        seed: int,
        sampler: Literal["random_walk", "demetropolisz"] = "random_walk",
    ) -> RandomWalkRun | DEMetropolisZRun:
        """Sample uncertain times with either native gradient-free kernel."""
        if sampler == "demetropolisz":
            return run_demetropolisz(
                self.log_density,
                self.initial,
                draws=draws,
                tune=tune,
                chains=chains,
                seed=seed,
            )
        return run_random_walk_metropolis(
            self.log_density,
            self.initial,
            draws=draws,
            tune=tune,
            chains=chains,
            seed=seed,
            proposal_scale=self.time_sds,
        )
