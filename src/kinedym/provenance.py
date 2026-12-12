"""Common immutable provenance for forward and repeated scientific runs."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, is_dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal, cast

import numpy as np
from scipy.sparse import issparse

from kinedym.dataclass_identity import identity_fields
from kinedym.ir import ModelIR
from kinedym.result_bundle import canonical_json_bytes

RUN_METADATA_SCHEMA = "kinedym.run-metadata/v2"

#: The implementation that produced the numbers: SciPy ``solve_ivp`` on the
#: interpreted or prepared right-hand side, compiled native LSODA, a closed-form
#: formula, or a trajectory supplied by the caller.
RunSolver = Literal[
    "scipy", "scipy-prepared", "native-lsoda", "closed-form", "supplied"
]
_MODEL_HASH_CACHE: OrderedDict[int, tuple[ModelIR, str]] = OrderedDict()
_MODEL_HASH_CACHE_SIZE = 128


class _FrozenMap(tuple[tuple[str, Any], ...]):
    """Distinguish frozen mappings from arrays of two-element rows."""


def without_source_spans(value: object) -> object:
    """Remove source locations from a serialized IR value."""
    if isinstance(value, Mapping):
        return {
            str(key): without_source_spans(item)
            for key, item in value.items()
            if key != "span"
        }
    if isinstance(value, (list, tuple)):
        return [without_source_spans(item) for item in value]
    return value


def model_sha256(model: ModelIR) -> str:
    """Hash the executable IR without source-location-only differences."""
    key = id(model)
    cached = _MODEL_HASH_CACHE.get(key)
    if cached is not None and cached[0] is model:
        _MODEL_HASH_CACHE.move_to_end(key)
        return cached[1]
    digest = hashlib.sha256(canonical_json_bytes(without_source_spans(model.to_json())))
    result = digest.hexdigest()
    _MODEL_HASH_CACHE[key] = (model, result)
    _MODEL_HASH_CACHE.move_to_end(key)
    if len(_MODEL_HASH_CACHE) > _MODEL_HASH_CACHE_SIZE:
        _MODEL_HASH_CACHE.popitem(last=False)
    return result


def _snapshot(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _snapshot(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return _FrozenMap(
            (str(key), _snapshot(item)) for key, item in sorted(value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_snapshot(item) for item in value)
    if isinstance(value, np.ndarray):
        if value.size <= 64:
            return _snapshot(value.tolist())
        return _FrozenMap(
            (
                ("shape", tuple(value.shape)),
                ("dtype", str(value.dtype)),
                ("sha256", hashlib.sha256(value.tobytes()).hexdigest()),
            )
        )
    if issparse(value):
        sparse = cast(Any, value)
        coordinates = sparse.tocoo()
        digest = hashlib.sha256()
        digest.update(np.asarray(coordinates.row, dtype=np.int64).tobytes())
        digest.update(np.asarray(coordinates.col, dtype=np.int64).tobytes())
        digest.update(np.asarray(coordinates.data).tobytes())
        return _FrozenMap(
            (
                ("shape", tuple(coordinates.shape)),
                ("format", sparse.format),
                ("nnz", int(coordinates.nnz)),
                ("sha256", digest.hexdigest()),
            )
        )
    if callable(value):
        module = getattr(value, "__module__", "?")
        name = getattr(value, "__qualname__", "?")
        return f"{module}.{name}"
    if hasattr(value, "shape"):
        return _FrozenMap(
            (("shape", tuple(value.shape)), ("type", type(value).__name__))
        )
    return repr(value)


def _json_value(value: Any) -> Any:
    if isinstance(value, _FrozenMap):
        return {key: _json_value(item) for key, item in value}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def json_ready(value: Any) -> Any:
    """Convert result arrays and non-finite estimates to strict JSON values."""
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: json_ready(getattr(value, item.name))
            for item in identity_fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@cache
def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unavailable"


@dataclass(frozen=True, slots=True)
class RunMetadata:
    model_sha256: str
    solver: RunSolver
    integrator: str
    solver_options: tuple[tuple[str, Any], ...]
    package_versions: tuple[tuple[str, str], ...]
    seed: int | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "schema": RUN_METADATA_SCHEMA,
            "model_sha256": self.model_sha256,
            "solver": self.solver,
            "integrator": self.integrator,
            "solver_options": {
                name: _json_value(value) for name, value in self.solver_options
            },
            "package_versions": dict(self.package_versions),
            "seed": self.seed,
        }


def _solver_settings(solver_options: object) -> tuple[tuple[str, Any], ...]:
    if not is_dataclass(solver_options) or isinstance(solver_options, type):
        return ()
    return tuple(
        (item.name, _snapshot(getattr(solver_options, item.name)))
        for item in identity_fields(solver_options)
    )


def numerical_settings_json(solver_options: object) -> dict[str, object]:
    """Use the same resolved numerical representation in results and previews."""
    return {
        name: _json_value(value) for name, value in _solver_settings(solver_options)
    }


def build_run_metadata(
    model: ModelIR,
    *,
    solver: RunSolver,
    integrator: str,
    solver_options: object | None = None,
    seed: int | None = None,
    extra_packages: tuple[str, ...] = (),
) -> RunMetadata:
    packages = ["kinedym", "numpy", "scipy", *extra_packages]
    return RunMetadata(
        model_sha256=model_sha256(model),
        solver=solver,
        integrator=integrator,
        solver_options=_solver_settings(solver_options),
        package_versions=tuple(
            (package, _package_version(package)) for package in packages
        ),
        seed=seed,
    )


def build_formula_metadata(
    formula: str,
    *,
    model_constants: Mapping[str, float],
    run_options: Mapping[str, float | int] | None = None,
    seed: int | None = None,
) -> RunMetadata:
    """Provenance for a closed-form helper that has no executable ModelIR."""
    specification = {"formula": formula, "constants": dict(model_constants)}
    return RunMetadata(
        model_sha256=hashlib.sha256(canonical_json_bytes(specification)).hexdigest(),
        solver="closed-form",
        integrator="closed-form",
        solver_options=tuple(
            (name, _snapshot(value))
            for name, value in sorted((run_options or {}).items())
        ),
        package_versions=tuple(
            (package, _package_version(package)) for package in ("kinedym", "numpy")
        ),
        seed=seed,
    )
