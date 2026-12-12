"""First native ODE likelihood composition (E09).

This module deliberately starts with one known-noise Normal output.  It uses
the E08 ``NativeOdeModel`` boundary, but the likelihood reduction itself is
still NumPy/Python; that is the bounded first step requested by E09, not a
claim that the complete target is native.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from kinedym.backends.native_ode import NativeOdeModel


class NativeLikelihoodError(ValueError):
    """The native likelihood request is outside the supported first slice."""


@dataclass(frozen=True, slots=True)
class NativeLikelihoodResult:
    output_name: str
    times: np.ndarray
    predictions: np.ndarray
    pointwise_log_likelihood: np.ndarray
    log_likelihood: float


def normal_log_likelihood(
    native_model: NativeOdeModel,
    *,
    times: Sequence[float],
    observations: Sequence[float],
    output_name: str,
    sigma: float,
    parameters: Mapping[str, float],
) -> NativeLikelihoodResult:
    """Evaluate from t=0 at exactly the supplied parameter regime."""
    return normal_log_likelihoods(
        native_model,
        times_by_output={output_name: times},
        observations_by_output={output_name: observations},
        sigma_by_output={output_name: sigma},
        parameters=parameters,
    )[output_name]


def normal_log_likelihoods(
    native_model: NativeOdeModel,
    *,
    times_by_output: Mapping[str, Sequence[float]],
    observations_by_output: Mapping[str, Sequence[float]],
    sigma_by_output: Mapping[str, float],
    parameters: Mapping[str, float],
) -> dict[str, NativeLikelihoodResult]:
    """Compose known-noise Normal likelihoods for multiple, ragged outputs.

    One native solve is performed over the union of all requested times.  Each
    output is then reduced independently against its own time/observation
    sequence.  This does not allocate dense derivative buffers and does not
    implement priors, hierarchy, or a complete target.
    """
    if set(times_by_output) != set(observations_by_output):
        raise NativeLikelihoodError(
            "times and observations must use the same output names"
        )
    if set(observations_by_output) != set(sigma_by_output):
        raise NativeLikelihoodError(
            "observations and sigma scales must use the same output names"
        )

    if not times_by_output:
        raise NativeLikelihoodError("at least one observed output is required")
    prepared: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for output_name, times in times_by_output.items():
        if output_name not in native_model.output_names:
            raise NativeLikelihoodError(f"unknown native output {output_name!r}")
        observations = np.asarray(observations_by_output[output_name], dtype=np.float64)
        requested_times = np.asarray(times, dtype=np.float64)
        if observations.ndim != 1 or requested_times.ndim != 1:
            raise NativeLikelihoodError(
                "times and observations must be one-dimensional"
            )
        if observations.shape != requested_times.shape:
            raise NativeLikelihoodError(
                "times and observations must have the same shape"
            )
        if requested_times.size == 0:
            raise NativeLikelihoodError(
                f"at least one observation is required for {output_name!r}"
            )
        if not np.all(np.isfinite(requested_times)) or np.any(requested_times < 0):
            raise NativeLikelihoodError("times must be finite and nonnegative")
        if not np.all(np.isfinite(observations)):
            raise NativeLikelihoodError("observations must be finite")
        sigma = float(sigma_by_output[output_name])
        if not np.isfinite(sigma) or sigma <= 0:
            raise NativeLikelihoodError("sigma must be finite and positive")
        prepared[output_name] = observations, requested_times, sigma

    # Complete validation before resetting or advancing the context. Every call
    # is a fresh IVP from t=0, including calls after a different parameter regime.
    ordered_times = sorted(
        {float(t) for _, times, _ in prepared.values() for t in times}
    )
    time_lookup = {time: index for index, time in enumerate(ordered_times)}
    native_model.reinitialize(parameters)
    solution = native_model.solve(ordered_times)
    results: dict[str, NativeLikelihoodResult] = {}
    for output_name, (observations, requested_times, sigma) in prepared.items():
        predictions = np.asarray(solution.outputs[output_name], dtype=np.float64)
        selected_predictions = predictions[
            [time_lookup[float(time)] for time in requested_times]
        ]
        residuals = (observations - selected_predictions) / sigma
        pointwise = -0.5 * residuals**2 - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)
        results[output_name] = NativeLikelihoodResult(
            output_name=output_name,
            times=requested_times,
            predictions=selected_predictions,
            pointwise_log_likelihood=pointwise,
            log_likelihood=float(np.sum(pointwise)),
        )
    return results
