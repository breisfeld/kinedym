"""Owned, fit-local target inputs shared by replay and random-walk production.

Preparation changes data access, not the probability distributions. Workspaces
are serial and must not be shared by concurrent workers. Public evaluations own
returned arrays; unobserved cells of ragged group predictions are NaN.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from kinedym.backends.native_preparation import (
    NativeGroupWorkspace,
    NativeInputPlan,
    owned_snapshot,
)
from kinedym.ir import ErrorModelKind, ModelIR

if TYPE_CHECKING:
    from kinedym.hierarchical import HierarchicalDataset, RandomEffectSpec, TargetLayout


@dataclass(frozen=True, slots=True)
class OutputObservations:
    indices: np.ndarray
    observed: np.ndarray
    trials: np.ndarray | None
    error_model: ErrorModelKind
    sigma_site: str | None
    proportional_site: str | None


class PreparedTargetInputs:
    """Snapshot one fit's inputs and prepare observation/group access plans.

    To change observations, covariates, priors, or model structure, prepare a new
    object. Candidate parameter values remain dynamic and are never memoized.
    The existing accepted/pending prediction cache retains its own ownership.
    """

    def __init__(
        self,
        model: ModelIR,
        dataset: HierarchicalDataset,
        effects: Sequence[RandomEffectSpec],
        layout: TargetLayout,
        solver_options: Any,
        *,
        native_model: Any = None,
        numeric_plan: Any = None,
        group_local_times: bool = True,
        fast_densities: bool = True,
    ) -> None:

        self.model: ModelIR = owned_snapshot(model)
        self.dataset: HierarchicalDataset = owned_snapshot(dataset)
        self.effects: tuple[RandomEffectSpec, ...] = owned_snapshot(tuple(effects))
        self.layout: TargetLayout = owned_snapshot(layout)
        self.solver_options = owned_snapshot(solver_options)
        self.native_model = native_model
        self.numeric_plan = numeric_plan
        dataset, layout = self.dataset, self.layout
        self.fast_densities = fast_densities
        self.prior_kernels = {}
        if fast_densities:
            from kinedym.backends.density_kernels import prepare_prior

            self.prior_kernels = {
                name: prepare_prior(spec)
                for name, spec in (*layout.positive_sites, *layout.real_sites)
            }
        self.physical_parameters = tuple(
            e.parameter for e in self.effects if not e.inference_only
        )
        self.covariates = tuple(
            {name: float(values[group]) for name, values in dataset.covariates.items()}
            for group in range(layout.finest_groups)
        )
        self.dose_events = tuple(
            {
                name: (
                    schedule.times[
                        schedule.offsets[group] : schedule.offsets[group + 1]
                    ],
                    schedule.values[
                        schedule.offsets[group] : schedule.offsets[group + 1]
                    ],
                )
                for name, schedule in dataset.dose_events.items()
            }
            for group in range(layout.finest_groups)
        )
        self.prediction_shape = (
            layout.finest_groups,
            len(dataset.unique_times),
            len(dataset.prediction_outputs),
        )
        self.gather = np.ravel_multi_index(
            (
                dataset.individual_of_observation,
                dataset.time_index_of_observation,
                layout.observation_output_index,
            ),
            self.prediction_shape,
        )
        outputs = []
        for index, name in enumerate(layout.observed_outputs):
            indices = np.flatnonzero(layout.observation_output_index == index)
            likelihood = dataset.likelihood_by_output.get(name)
            outputs.append(
                OutputObservations(
                    owned_snapshot(indices),
                    owned_snapshot(np.asarray(dataset.observations)[indices]),
                    None
                    if dataset.trials is None
                    else owned_snapshot(dataset.trials[indices]),
                    layout.error_model
                    if likelihood is None
                    else likelihood.error_model.kind,
                    layout.noise_site_by_output.get(name),
                    layout.proportional_noise_site_by_output.get(name),
                )
            )
        self.outputs = tuple(outputs)
        self._expected = np.empty(len(dataset.observations))
        self._pointwise = np.empty(len(dataset.observations))
        self._sigma = np.empty(len(outputs))
        self._proportional = np.empty(len(outputs))
        self._fixed_sigma = np.flatnonzero(np.isfinite(layout.fixed_noise_by_output))
        self._fixed_proportional = np.flatnonzero(
            np.isfinite(layout.fixed_noise_proportional_by_output)
        )
        self.group_indices = tuple(
            owned_snapshot(
                np.unique(
                    dataset.time_index_of_observation[
                        dataset.individual_of_observation == group
                    ]
                )
            )
            if group_local_times and np.any(dataset.individual_of_observation == group)
            else owned_snapshot(np.arange(len(dataset.unique_times)))
            for group in range(layout.finest_groups)
        )
        self.group_datasets = tuple(
            replace(dataset, unique_times=owned_snapshot(dataset.unique_times[indices]))
            for indices in self.group_indices
        )
        self.native_workspaces: tuple[NativeGroupWorkspace, ...] = ()
        self.output_columns: tuple[int, ...] = ()
        if native_model is not None:
            self.output_columns = tuple(
                native_model.output_names.index(name)
                for name in dataset.prediction_outputs
            )
            plan = NativeInputPlan(self.model, native_model.parameter_names)
            self.native_workspaces = tuple(
                NativeGroupWorkspace(
                    plan,
                    native_model,
                    group.unique_times,
                    dose_events=self.dose_events[g],
                )
                for g, group in enumerate(self.group_datasets)
            )

    def predict_group_local(
        self,
        group: int,
        values: Mapping[str, np.ndarray],
        *,
        signature: Callable[[tuple[str, ...]], None] | None = None,
    ) -> np.ndarray:
        from kinedym.hierarchical import _native_predictions

        parameters = {
            name: float(values[name][group]) for name in self.physical_parameters
        }
        parameters.update(self.covariates[group])
        if self.native_workspaces:
            workspace = self.native_workspaces[group]
            predictions = workspace.solve(parameters)[:, self.output_columns]
            if signature is not None:
                signature(tuple(name for _, name in workspace.native.root_trace()))
        else:
            predictions = _native_predictions(
                self.model,
                self.group_datasets[group],
                parameters,
                self.solver_options,
                self.numeric_plan,
                signature=signature,
            )
        return predictions

    def predict_group(
        self,
        group: int,
        values: Mapping[str, np.ndarray],
        *,
        signature: Callable[[tuple[str, ...]], None] | None = None,
    ) -> np.ndarray:
        predictions = self.predict_group_local(group, values, signature=signature)
        result = np.full(self.prediction_shape[1:], np.nan)
        result[self.group_indices[group]] = predictions
        return result

    def noise_values(
        self, positive: Mapping[str, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        layout = self.layout
        sigma = (
            layout.fixed_sigma
            if layout.fixed_sigma is not None
            else positive.get("sigma", 1.0)
        )
        proportional = (
            layout.fixed_sigma_prop
            if layout.fixed_sigma_prop is not None
            else positive.get("sigma_proportional", 0.0)
        )
        np.multiply(layout.output_noise_scales, sigma, out=self._sigma)
        np.multiply(
            layout.output_proportional_noise_scales,
            proportional,
            out=self._proportional,
        )
        self._sigma[self._fixed_sigma] = layout.fixed_noise_by_output[self._fixed_sigma]
        self._proportional[self._fixed_proportional] = (
            layout.fixed_noise_proportional_by_output[self._fixed_proportional]
        )
        for index, output in enumerate(self.outputs):
            self._sigma[index] = (
                self._sigma[index]
                if output.sigma_site is None
                else positive[output.sigma_site]
            )
            self._proportional[index] = (
                self._proportional[index]
                if output.proportional_site is None
                else positive[output.proportional_site]
            )
        return self._sigma, self._proportional

    def pointwise(
        self,
        positive: Mapping[str, float],
        predictions: np.ndarray,
        parameters: Mapping[str, np.ndarray] | None = None,
    ) -> np.ndarray | None:
        from kinedym.hierarchical import _native_pointwise_log_likelihood

        if self.fast_densities:
            from kinedym.backends.density_kernels import pointwise_log_likelihood
        else:
            pointwise_log_likelihood = _native_pointwise_log_likelihood
        if predictions.shape != self.prediction_shape:
            raise ValueError("prepared prediction shape mismatch")
        np.take(predictions.reshape(-1), self.gather, out=self._expected)
        sigmas, proportional = self.noise_values(positive)
        for index, output in enumerate(self.outputs):
            if not len(output.indices):
                continue
            values = pointwise_log_likelihood(
                output.observed,
                self._expected[output.indices],
                output.error_model,
                float(sigmas[index]),
                float(proportional[index]),
                output.trials,
            )
            if values is None:
                return None
            self._pointwise[output.indices] = values
        result = self._pointwise.copy()
        if self.dataset.sampled_noise_by_output:
            from kinedym.sampled_noise import apply_sampled_noise

            if parameters is None:
                raise ValueError("sampled noise requires assembled parameter values")
            return apply_sampled_noise(
                self.dataset,
                parameters,
                self._expected,
                self.layout.observation_output_index,
                result,
                predictions,
            )
        return result
