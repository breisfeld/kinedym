"""Shared construction of ArviZ inference containers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def require_arviz() -> Any:
    """Import the estimation engine's required diagnostics dependency."""
    try:
        import arviz as az
    except ImportError as error:
        msg = "estimation diagnostics require Kinedym's core arviz dependency"
        raise ImportError(msg) from error
    return az


def build_inference_data(
    *,
    posterior: Mapping[str, Any],
    sample_stats: Mapping[str, Any] | None = None,
    log_likelihood: Mapping[str, Any] | None = None,
    observed_data: Mapping[str, Any] | None = None,
    posterior_predictive: Mapping[str, Any] | None = None,
) -> Any:
    """Build one labeled ``InferenceData`` for an inference run.

    This is the common shape boundary used while computing diagnostics and by
    the public result conversion. Callers retain responsibility for giving
    arrays their intended chain/draw/observation axes.
    """
    kwargs: dict[str, Any] = {
        "posterior": {name: np.asarray(values) for name, values in posterior.items()}
    }
    for name, values in (
        ("sample_stats", sample_stats),
        ("log_likelihood", log_likelihood),
        ("observed_data", observed_data),
        ("posterior_predictive", posterior_predictive),
    ):
        if values is not None:
            kwargs[name] = {key: np.asarray(array) for key, array in values.items()}
    return require_arviz().from_dict(**kwargs)
