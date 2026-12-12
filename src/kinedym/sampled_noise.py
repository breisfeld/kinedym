"""Observation scales bound to an existing fitted parameter.

The explicit sampled(...) spelling distinguishes posterior values from the
fixed model-default expressions accepted by ordinary noise declarations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from kinedym.ir import ExpressionIR, FunctionCallIR, NameIR
from kinedym.units import Unit, UnitSystem

if TYPE_CHECKING:
    from kinedym.hierarchical import HierarchicalDataset


@dataclass(frozen=True, slots=True)
class SampledNoise:
    parameter: str
    transform: Literal["identity", "sqrt", "log"] = "identity"
    factor: float = 1.0
    source: Literal["parameter", "prediction"] = "parameter"

    def with_units(
        self, source: Unit | None, target: Unit | None, system: UnitSystem
    ) -> SampledNoise:
        if source is None:
            return self
        expected = system.parse("unitless") if self.transform == "log" else target
        if expected is None:
            return self
        if self.transform == "sqrt":
            expected = system.power(expected, 2)
        factor, offset = system.conversion_parameters(source, expected)
        if offset != 0:
            raise ValueError("sampled noise scales cannot use units with an offset")
        return SampledNoise(self.parameter, self.transform, factor, self.source)

    def scale(
        self,
        parameters: Mapping[str, np.ndarray],
        group: int,
        predictions: np.ndarray | None = None,
    ) -> float | np.ndarray:
        if self.source == "parameter":
            return self.value(parameters, group)
        if predictions is None:
            raise ValueError("prediction-bound noise requires model predictions")
        values = predictions * self.factor
        with np.errstate(invalid="ignore", divide="ignore"):
            if self.transform == "sqrt":
                values = np.sqrt(values)
            elif self.transform == "log":
                values = np.log(values)
        return values

    def value(self, parameters: Mapping[str, np.ndarray], group: int) -> float:
        if self.source != "parameter":
            raise ValueError("prediction-bound noise requires model predictions")
        value = float(parameters[self.parameter][group]) * self.factor
        if self.transform == "sqrt":
            value = math.sqrt(value) if value >= 0 else math.nan
        elif self.transform == "log":
            value = math.log(value) if value > 0 else math.nan
        return value


def sampled_noise(expression: ExpressionIR) -> SampledNoise | None:
    """Recognize parameter/prediction bindings, optionally with sqrt or log."""
    transform: Literal["identity", "sqrt", "log"] = "identity"
    if isinstance(expression, FunctionCallIR) and expression.name in {"sqrt", "log"}:
        if len(expression.arguments) != 1 or expression.named_arguments:
            return None
        transform = "sqrt" if expression.name == "sqrt" else "log"
        expression = expression.arguments[0]
    if not isinstance(expression, FunctionCallIR) or expression.name not in {
        "sampled",
        "prediction",
    }:
        return None
    source_label = (
        "fitted parameter" if expression.name == "sampled" else "model output"
    )
    if expression.named_arguments or len(expression.arguments) != 1:
        raise ValueError(
            f"{expression.name} noise requires exactly one {source_label} name"
        )
    parameter = expression.arguments[0]
    if not isinstance(parameter, NameIR) or len(parameter.parts) != 1:
        raise ValueError(
            f"{expression.name} noise requires an unqualified {source_label} name"
        )
    return SampledNoise(
        parameter.parts[0],
        transform,
        source="prediction" if expression.name == "prediction" else "parameter",
    )


def apply_sampled_noise(
    dataset: HierarchicalDataset,
    parameters: Mapping[str, np.ndarray],
    expected: np.ndarray,
    output_indices: np.ndarray,
    pointwise: np.ndarray | None,
    predictions: np.ndarray | None = None,
) -> np.ndarray | None:
    """Replace linked outputs' factors using each group's current scale."""
    if pointwise is None:
        return None
    from kinedym.backends.density_kernels import pointwise_log_likelihood

    outputs = dataset.observed_outputs or (dataset.observed_output,)
    for name, noise in dataset.sampled_noise_by_output.items():
        output = outputs.index(name)
        for group in np.unique(dataset.individual_of_observation):
            mask = (output_indices == output) & (
                dataset.individual_of_observation == group
            )
            if not np.any(mask):
                continue
            predicted = None
            if noise.source == "prediction":
                if predictions is None:
                    raise ValueError(
                        "prediction-bound noise requires model predictions"
                    )
                predicted = predictions[
                    int(group),
                    dataset.time_index_of_observation[mask],
                    dataset.prediction_outputs.index(noise.parameter),
                ]
            scale = noise.scale(parameters, int(group), predicted)
            if not np.all(np.isfinite(scale)) or np.any(np.asarray(scale) <= 0):
                return None
            values = pointwise_log_likelihood(
                dataset.observations[mask],
                expected[mask],
                dataset.likelihood_by_output[name].error_model.kind,
                scale,
                0.0,
                None,
            )
            if values is None:
                return None
            pointwise[mask] = values
    return pointwise
