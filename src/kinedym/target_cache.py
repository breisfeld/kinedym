"""Exact accepted/candidate caches of group predictions and observation factors.

Keys are the assembled physical ODE inputs, not hyperparameter names or rounded
coordinates. Thus explicit and centered children can reuse predictions while
non-centered or cross-parameter dependencies still invalidate changed groups.
Only changed blocks are allocated; rejection never mutates accepted storage.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from kinedym.backends.density_kernels import pointwise_log_likelihood
from kinedym.prepared_target import PreparedTargetInputs


@dataclass(frozen=True)
class ObservationBlock:
    group: int
    output: int
    indices: np.ndarray
    times: np.ndarray
    observed: np.ndarray
    trials: np.ndarray | None


@dataclass
class Candidate:
    position: np.ndarray
    parameters: np.ndarray
    noise: np.ndarray
    predictions: dict[int, np.ndarray]
    pointwise: dict[int, np.ndarray]
    totals: np.ndarray


class GroupTargetCache:
    def __init__(self, prepared: PreparedTargetInputs) -> None:
        self.prepared = prepared
        dataset, layout = prepared.dataset, prepared.layout
        # Covariates override sampled parameters in the solver input assembly.
        self.parameter_names = tuple(
            name
            for name in prepared.physical_parameters
            if name not in dataset.covariates
        )
        self.blocks = tuple(
            ObservationBlock(
                group,
                output,
                indices,
                np.searchsorted(
                    prepared.group_indices[group],
                    dataset.time_index_of_observation[indices],
                ),
                dataset.observations[indices],
                None if dataset.trials is None else dataset.trials[indices],
            )
            for group in range(layout.finest_groups)
            for output in range(len(prepared.outputs))
            if len(
                indices := np.flatnonzero(
                    (dataset.individual_of_observation == group)
                    & (layout.observation_output_index == output)
                )
            )
        )
        self.blocks_by_output = tuple(
            tuple(
                index
                for index, block in enumerate(self.blocks)
                if block.output == output
            )
            for output in range(len(prepared.outputs))
        )
        self.output_observed = tuple(
            np.concatenate([self.blocks[i].observed for i in indices])
            if indices
            else np.empty(0)
            for indices in self.blocks_by_output
        )
        self.output_trials = tuple(
            np.concatenate([self.blocks[i].trials for i in indices])
            if indices and dataset.trials is not None
            else None
            for indices in self.blocks_by_output
        )
        self.kernel_calls = 0
        self.model_evaluations = 0
        self.likelihood_observations = 0
        self.likelihood_blocks = 0
        self.last_model_evaluations = 0
        self.reset()

    def reset(self) -> None:
        self.position: np.ndarray | None = None
        self.parameters: np.ndarray | None = None
        self.noise: np.ndarray | None = None
        self.predictions: dict[int, np.ndarray] = {}
        self.pointwise: dict[int, np.ndarray] = {}
        self.totals = np.zeros(len(self.blocks))
        self.pending: Candidate | None = None

    def discard(self) -> None:
        self.pending = None

    def evaluate(
        self,
        position: np.ndarray,
        positive: Mapping[str, float],
        parameters: Mapping[str, np.ndarray],
        predict: Callable[[int, Mapping[str, np.ndarray]], np.ndarray] | None = None,
    ) -> float:
        self.discard()
        self.last_model_evaluations = 0
        prepared = self.prepared
        groups = prepared.layout.finest_groups
        keys = (
            np.column_stack([parameters[name] for name in self.parameter_names])
            if self.parameter_names
            else np.empty((groups, 0))
        )
        noise = np.array(prepared.noise_values(positive))
        changed = (
            np.ones(groups, dtype=bool)
            if self.parameters is None
            else np.any(keys != self.parameters, axis=1)
        )
        changed_noise = (
            np.ones(len(prepared.outputs), dtype=bool)
            if self.noise is None
            else np.any(noise != self.noise, axis=0)
        )
        predictions: dict[int, np.ndarray] = {}
        pointwise: dict[int, np.ndarray] = {}
        totals = self.totals.copy()
        predict = predict or prepared.predict_group_local
        for group in np.flatnonzero(changed):
            self.last_model_evaluations += 1
            self.model_evaluations += 1
            predictions[int(group)] = predict(int(group), parameters)
        for output, indices in enumerate(self.blocks_by_output):
            selected = [
                i
                for i in indices
                if changed[self.blocks[i].group]
                or changed_noise[output]
                or prepared.layout.observed_outputs[output]
                in prepared.dataset.sampled_noise_by_output
            ]
            if not selected:
                continue
            blocks = [self.blocks[i] for i in selected]
            expected_parts = [
                (
                    predictions[block.group]
                    if block.group in predictions
                    else self.predictions[block.group]
                )[block.times, output]
                for block in blocks
            ]
            expected = (
                expected_parts[0]
                if len(blocks) == 1
                else np.concatenate(expected_parts)
            )
            if len(selected) == len(indices):
                observed, trials = (
                    self.output_observed[output],
                    self.output_trials[output],
                )
            else:
                observed = np.concatenate([block.observed for block in blocks])
                trials = (
                    None
                    if self.output_trials[output] is None
                    else np.concatenate([block.trials for block in blocks])
                )
            self.likelihood_observations += len(observed)
            self.likelihood_blocks += len(blocks)
            self.kernel_calls += 1
            values = pointwise_log_likelihood(
                observed,
                expected,
                prepared.outputs[output].error_model,
                float(noise[0, output]),
                float(noise[1, output]),
                trials,
            )
            if values is None:
                return -math.inf
            linked = prepared.dataset.sampled_noise_by_output.get(
                prepared.layout.observed_outputs[output]
            )
            if linked is not None:
                offset = 0
                for block in blocks:
                    end = offset + len(block.indices)
                    predicted = None
                    if linked.source == "prediction":
                        group_predictions = (
                            predictions[block.group]
                            if block.group in predictions
                            else self.predictions[block.group]
                        )
                        predicted = group_predictions[
                            block.times,
                            prepared.dataset.prediction_outputs.index(linked.parameter),
                        ]
                    scale = linked.scale(parameters, block.group, predicted)
                    if not np.all(np.isfinite(scale)) or np.any(np.asarray(scale) <= 0):
                        return -math.inf
                    block_values = pointwise_log_likelihood(
                        block.observed,
                        expected[offset:end],
                        prepared.outputs[output].error_model,
                        scale,
                        0.0,
                        block.trials,
                    )
                    if block_values is None:
                        return -math.inf
                    values[offset:end] = block_values
                    offset = end
            offset = 0
            for index, block in zip(selected, blocks, strict=True):
                end = offset + len(block.indices)
                # Own each block: retaining a small block must not pin an old
                # full-output batch after subsequent local updates.
                pointwise[index] = values[offset:end].copy()
                totals[index] = np.sum(pointwise[index])
                offset = end
        result = math.fsum(totals)
        if math.isfinite(result):
            self.pending = Candidate(
                position.copy(), keys, noise, predictions, pointwise, totals
            )
        return result

    def commit(self, position: np.ndarray) -> None:
        candidate = self.pending
        if candidate is None or not np.array_equal(position, candidate.position):
            raise ValueError("no matching valid target candidate to commit")
        self.position = candidate.position
        self.parameters = candidate.parameters
        self.noise = candidate.noise
        self.predictions.update(candidate.predictions)
        self.pointwise.update(candidate.pointwise)
        self.totals = candidate.totals
        self.discard()

    def pointwise_values(self, *, pending: bool = False) -> np.ndarray:
        candidate = self.pending if pending else None
        values = np.empty(len(self.prepared.dataset.observations))
        for index, block in enumerate(self.blocks):
            values[block.indices] = (
                candidate.pointwise[index]
                if candidate is not None and index in candidate.pointwise
                else self.pointwise[index]
            )
        return values

    def prediction_values(self, *, pending: bool = False) -> np.ndarray:
        """Materialize a replay result; production never copies the full tensor."""
        candidate = self.pending if pending else None
        values = np.full(self.prepared.prediction_shape, np.nan)
        for group, indices in enumerate(self.prepared.group_indices):
            values[group, indices] = (
                candidate.predictions[group]
                if candidate is not None and group in candidate.predictions
                else self.predictions[group]
            )
        return values
