"""Validate model parameter overrides before numerical execution."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from difflib import get_close_matches
from typing import Any

import numpy as np

from kinedym.ir import ModelIR


def bind_parameter_overrides(
    model: ModelIR,
    overrides: Mapping[str, Any],
    *,
    allowed_runtime_keys: Collection[str] = (),
    is_traced: Callable[[Any], bool] | None = None,
) -> dict[str, Any]:
    """Return checked overrides in declaration order.

    Runtime keys are reserved for backend data such as individual dose arrays;
    they are accepted only when the caller names them explicitly and are not
    returned as model parameters. Traced scalar values retain their type so
    differentiation remains possible. Their finiteness must be checked in the
    traced execution result rather than with a Python Boolean conversion.
    """
    names = tuple(parameter.name for parameter in model.parameters)
    known = set(names)
    unknown = [
        name
        for name in overrides
        if name not in known and name not in allowed_runtime_keys
    ]
    if unknown:
        name = unknown[0]
        folded = [item for item in names if item.lower() == str(name).lower()]
        suggestion = folded or get_close_matches(str(name), names, n=1)
        hint = f"; did you mean {suggestion[0]!r}?" if suggestion else ""
        raise ValueError(f"unknown model parameter {name!r}{hint}")

    bound: dict[str, Any] = {}
    for name in names:
        if name not in overrides:
            continue
        value = overrides[name]
        shape = getattr(value, "shape", None)
        if shape is None:
            try:
                shape = np.asarray(value).shape
            except (TypeError, ValueError) as error:
                raise ValueError(f"model parameter {name!r} must be scalar") from error
        if shape != ():
            raise ValueError(f"model parameter {name!r} must be scalar")
        if is_traced is not None and is_traced(value):
            bound[name] = value
            continue
        try:
            scalar = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"model parameter {name!r} must be a finite scalar"
            ) from error
        if not math.isfinite(scalar):
            raise ValueError(f"model parameter {name!r} must be finite")
        bound[name] = scalar
    return bound
