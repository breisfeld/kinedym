"""Versioned, pickle-free Morris confirmation arrays and verified metadata."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from zipfile import BadZipFile, is_zipfile

import numpy as np
from numpy.typing import NDArray

from kinedym.morris_confirmation import (
    MorrisEvaluatedDesign,
    MorrisPopulationConfirmationResult,
)
from kinedym.morris_confirmation_io import (
    JsonValue,
    _equal,
    _fields,
    _json,
    _mapping,
    _texts,
    read_morris_confirmation,
)
from kinedym.provenance import json_ready
from kinedym.result_bundle import canonical_json_bytes
from kinedym.study_models import StudyModelError

MORRIS_CONFIRMATION_NPZ_SCHEMA = "kinedym.morris-confirmation-npz/v1"


def _pack(
    result: MorrisPopulationConfirmationResult,
) -> tuple[dict[str, object], dict[str, NDArray[np.float64]]]:
    arrays: dict[str, NDArray[np.float64]] = {}

    def reference(name: str, values: NDArray[np.float64]) -> dict[str, str]:
        arrays[name] = values
        return {"npz_array": name}

    def design(prefix: str, evidence: MorrisEvaluatedDesign) -> dict[str, object]:
        return {
            "samples": reference(f"{prefix}_samples", evidence.samples),
            "metric_values": {
                name: reference(
                    f"{prefix}_values_{index}", evidence.metric_values[name]
                )
                for index, name in enumerate(result.metrics)
            },
            "effects": {
                name: reference(f"{prefix}_effects_{index}", evidence.effects[name])
                for index, name in enumerate(result.metrics)
            },
            "design": _json(json_ready(evidence.design)),
        }

    payload = result.to_json()
    payload["candidate_samples"] = reference(
        "candidate_samples", result.candidate_samples
    )
    payload["normalized_candidate_samples"] = reference(
        "normalized_candidate_samples", result.normalized_candidate_samples
    )
    payload["screen"] = design("screen", result.screen)
    payload["confirmation"] = [
        design(f"confirmation_{index}", batch)
        for index, batch in enumerate(result.confirmation)
    ]
    metrics = _mapping(payload["metrics"], "Morris NPZ summaries")
    for metric_index, (name, effects) in enumerate(result.metrics.items()):
        raw_effects = _mapping(metrics[name], "Morris NPZ effect labels")
        for group_index, (label, effect) in enumerate(effects.items()):
            raw = _mapping(raw_effects[label], "Morris NPZ effect")
            population = _mapping(raw["population"], "Morris NPZ population")
            population["batch_estimates"] = reference(
                f"batch_means_{metric_index}_{group_index}",
                np.asarray(effect.population.batch_estimates, dtype=np.float64),
            )
            raw["population"] = population
            raw_effects[label] = raw
        metrics[name] = raw_effects
    payload["metrics"] = metrics
    return {
        "schema": MORRIS_CONFIRMATION_NPZ_SCHEMA,
        "metric_names": list(result.metrics),
        "result": payload,
    }, arrays


def write_morris_confirmation_npz(
    result: MorrisPopulationConfirmationResult, path: str | Path
) -> Path:
    """Validate and snapshot all designs, outputs, effects and batch means."""
    verified = read_morris_confirmation(
        result.to_json(), metric_names=tuple(result.metrics)
    )
    metadata, arrays = _pack(verified)
    target = Path(path)
    # A file handle avoids numpy silently appending an extension to the path.
    with target.open("wb") as output:
        np.savez_compressed(
            output,
            allow_pickle=False,
            metadata=np.asarray(canonical_json_bytes(metadata).decode("utf-8")),
            **arrays,
        )
    return target


def _hydrate(
    value: JsonValue,
    arrays: Mapping[str, NDArray[np.float64]],
    seen: set[str],
) -> JsonValue:
    if isinstance(value, dict):
        if set(value) == {"npz_array"}:
            name = value["npz_array"]
            if not isinstance(name, str) or name not in arrays or name in seen:
                raise StudyModelError(
                    "Morris NPZ array reference is missing or repeated"
                )
            seen.add(name)
            return _json(arrays[name].tolist())
        return {name: _hydrate(item, arrays, seen) for name, item in value.items()}
    if isinstance(value, list):
        return [_hydrate(item, arrays, seen) for item in value]
    return value


def read_morris_confirmation_npz(
    path: str | Path,
) -> MorrisPopulationConfirmationResult:
    """Read complete NPZ evidence and independently verify its scientific fields."""
    try:
        if not is_zipfile(path):
            raise StudyModelError("Morris NPZ evidence must be a ZIP array archive")
        with np.load(Path(path), allow_pickle=False) as archive:
            if (
                len(archive.files) != len(set(archive.files))
                or "metadata" not in archive.files
            ):
                raise StudyModelError(
                    "Morris NPZ metadata is missing or entries repeat"
                )
            raw_metadata = np.asarray(archive["metadata"])
            if raw_metadata.shape != () or raw_metadata.dtype.kind != "U":
                raise StudyModelError(
                    "Morris NPZ metadata must be a scalar Unicode string"
                )
            text: object = raw_metadata.item()
            if not isinstance(text, str):
                raise StudyModelError("Morris NPZ metadata must be text")
            decoded: object = json.loads(text)
            metadata = _fields(
                decoded, {"schema", "metric_names", "result"}, "Morris NPZ metadata"
            )
            _equal(
                metadata["schema"], MORRIS_CONFIRMATION_NPZ_SCHEMA, "Morris NPZ schema"
            )
            metric_names = _texts(metadata["metric_names"], "Morris NPZ metric order")
            arrays: dict[str, NDArray[np.float64]] = {}
            for name in archive.files:
                if name == "metadata":
                    continue
                values = np.asarray(archive[name])
                if values.dtype.kind != "f" or values.dtype.itemsize != 8:
                    raise StudyModelError("Morris NPZ arrays require float64 data")
                arrays[name] = np.asarray(values, dtype=np.float64)
            seen: set[str] = set()
            payload = _hydrate(_json(metadata["result"]), arrays, seen)
            if seen != set(arrays):
                raise StudyModelError("Morris NPZ contains unreferenced arrays")
            result = read_morris_confirmation(payload, metric_names=metric_names)
            expected_metadata, expected_arrays = _pack(result)
            _equal(metadata, expected_metadata, "Morris NPZ canonical references")
            if set(arrays) != set(expected_arrays) or any(
                not np.array_equal(arrays[name], reference)
                for name, reference in expected_arrays.items()
            ):
                raise StudyModelError(
                    "Morris NPZ arrays disagree with their canonical roles"
                )
            return result
    except (ValueError, KeyError, OSError, BadZipFile) as error:
        if isinstance(error, StudyModelError):
            raise
        raise StudyModelError(f"invalid Morris NPZ evidence: {error}") from error
