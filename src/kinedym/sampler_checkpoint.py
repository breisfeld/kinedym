"""Versioned checkpoints for trusted, low-level sampler continuations.

Checkpoint payloads use cloudpickle because Mici chain states and NumPy
generators already cross process boundaries in this form. Loading a checkpoint
deserializes Python objects, so load only files from a trusted source.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import cloudpickle
import numpy as np
import scipy

from kinedym.demetropolisz import DEMetropolisZRun
from kinedym.joint_diagnostics import JOINT_DIAGNOSTICS_POLICY
from kinedym.native_nuts import NativeNutsRun
from kinedym.sampling import RandomWalkRun

CHECKPOINT_SCHEMA = "kinedym.sampler-checkpoint/v4"
VALUE_SAMPLER_CHECKPOINT_SCHEMA = "kinedym.sampler-checkpoint/v5"


def _checkpoint_schema(sampler: str) -> str:
    if sampler in {"demetropolisz", "random_walk"}:
        return VALUE_SAMPLER_CHECKPOINT_SCHEMA
    return CHECKPOINT_SCHEMA


_CHECKPOINT_MEMBERS = frozenset({"manifest.json", "state.pkl"})


def _validated_target_identity(identity: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", identity) is None:
        raise ValueError("target identity must be a lowercase SHA-256 hex digest")
    return identity


def _mici_version() -> str:
    try:
        return version("mici")
    except PackageNotFoundError as error:
        raise ValueError("native Mici checkpoint requires Mici") from error


def _source_fingerprint() -> str:
    """Identify the installed Python and native sources that resume will run."""
    package_root = Path(__file__).resolve().parent
    digest = sha256()
    sources = sorted(
        path
        for path in package_root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".c", ".h", ".lark"}
    )
    for path in sources:
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _environment(sampler: str) -> dict[str, str]:
    result = {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "kinedym": version("kinedym"),
        "kinedym_source_sha256": _source_fingerprint(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cloudpickle": version("cloudpickle"),
        "precision_diagnostics": JOINT_DIAGNOSTICS_POLICY,
    }
    if sampler in {"native_nuts", "native_hmc", "native_random_hmc"}:
        result["mici"] = _mici_version()
    if sampler == "native_nuts":
        # Legacy NUTS could mix value-only and sensitivity densities through
        # Mici's auxiliary cache. Never resume that state under the new policy,
        # including low-level callers that provide their own target identity.
        result["hamiltonian_density"] = "forward_sensitivity"
    return result


def _write_checkpoint(
    path: str | Path,
    state: RandomWalkRun | NativeNutsRun | DEMetropolisZRun,
    *,
    sampler: str,
    target_identity: str,
) -> Path:
    identity = _validated_target_identity(target_identity)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = cloudpickle.dumps(state)
    manifest = {
        "schema": _checkpoint_schema(sampler),
        "sampler": sampler,
        "target_identity": identity,
        "payload_sha256": sha256(payload).hexdigest(),
        "environment": _environment(sampler),
    }
    encoded_manifest = json.dumps(manifest, sort_keys=True).encode("utf-8")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".kinedym-checkpoint-",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", encoded_manifest)
            archive.writestr("state.pkl", payload)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination


def _read_checkpoint(
    path: str | Path,
    *,
    sampler: str,
    target_identity: str,
    compatible_target_identities: tuple[str, ...] = (),
) -> object:
    identity = _validated_target_identity(target_identity)
    allowed_identities = {
        identity,
        *(_validated_target_identity(item) for item in compatible_target_identities),
    }
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if (
                len(names) != len(_CHECKPOINT_MEMBERS)
                or frozenset(names) != _CHECKPOINT_MEMBERS
            ):
                raise ValueError("checkpoint contains unexpected or missing members")
            manifest_bytes = archive.read("manifest.json")
            payload = archive.read("state.pkl")
    except (OSError, KeyError, BadZipFile) as error:
        raise ValueError("checkpoint could not be read") from error
    try:
        manifest: object = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("checkpoint manifest is invalid") from error
    if not isinstance(manifest, dict):
        raise ValueError("checkpoint manifest must be an object")
    if manifest.get("schema") != _checkpoint_schema(sampler):
        raise ValueError("unsupported checkpoint schema")
    if manifest.get("sampler") != sampler:
        raise ValueError("checkpoint sampler does not match")
    saved_identity = manifest.get("target_identity")
    if not isinstance(saved_identity, str) or saved_identity not in allowed_identities:
        raise ValueError("checkpoint target identity does not match")
    if manifest.get("payload_sha256") != sha256(payload).hexdigest():
        raise ValueError("checkpoint payload checksum does not match")
    if manifest.get("environment") != _environment(sampler):
        raise ValueError("checkpoint environment does not match")
    # This is a trusted-file boundary. Validate metadata and checksum before
    # deserializing, then narrow the untyped cloudpickle result at each API.
    state: object = cloudpickle.loads(payload)
    if isinstance(state, NativeNutsRun) and not hasattr(state, "joint_continuation"):
        # Earlier v3 NUTS/HMC payloads predate the optional joint field.
        object.__setattr__(state, "joint_continuation", None)
    if isinstance(state, NativeNutsRun) and not hasattr(state, "execution_segments"):
        # Older trusted payloads have no execution history; do not invent it.
        object.__setattr__(state, "execution_segments", ())
    return state


def save_random_walk_checkpoint(
    path: str | Path,
    run: RandomWalkRun,
    *,
    target_identity: str,
) -> Path:
    """Save a complete random-walk run for deterministic continuation."""
    if not run.rng_by_chain or not run.block_proposals_by_chain:
        raise ValueError("random-walk run has no continuation state")
    return _write_checkpoint(
        path, run, sampler="random_walk", target_identity=target_identity
    )


def load_random_walk_checkpoint(
    path: str | Path,
    *,
    target_identity: str,
) -> RandomWalkRun:
    """Load a trusted run to pass as `continue_from`."""
    state = _read_checkpoint(
        path, sampler="random_walk", target_identity=target_identity
    )
    if not isinstance(state, RandomWalkRun):
        raise ValueError("checkpoint payload is not a random-walk run")
    return state


def save_demetropolisz_checkpoint(
    path: str | Path,
    run: DEMetropolisZRun,
    *,
    target_identity: str,
) -> Path:
    """Save DEMetropolisZ chain histories and random streams."""
    chains = run.samples.shape[0]
    if (
        len(run.rng_by_chain) != chains
        or len(run.history_by_chain) != chains
        or any(len(history) < 2 for history in run.history_by_chain)
    ):
        raise ValueError("DEMetropolisZ run has no continuation state")
    return _write_checkpoint(
        path, run, sampler="demetropolisz", target_identity=target_identity
    )


def load_demetropolisz_checkpoint(
    path: str | Path,
    *,
    target_identity: str,
) -> DEMetropolisZRun:
    """Load a trusted DEMetropolisZ run for deterministic continuation."""
    state = _read_checkpoint(
        path, sampler="demetropolisz", target_identity=target_identity
    )
    if not isinstance(state, DEMetropolisZRun):
        raise ValueError("checkpoint payload is not a DEMetropolisZ run")
    return state


def save_native_nuts_checkpoint(
    path: str | Path,
    run: NativeNutsRun,
    *,
    target_identity: str,
) -> Path:
    """Save native NUTS chains with independent or shared continuation state."""
    independent = (
        run.continuations is not None and len(run.continuations) == run.samples.shape[0]
    )
    joint = (
        run.joint_continuation is not None
        and len(run.joint_continuation.states) == run.samples.shape[0]
    )
    if independent == joint:
        raise ValueError("native NUTS run lacks one valid continuation policy")
    return _write_checkpoint(
        path, run, sampler="native_nuts", target_identity=target_identity
    )


def load_native_nuts_checkpoint(
    path: str | Path,
    *,
    target_identity: str,
) -> NativeNutsRun:
    """Load a trusted run with independent or shared continuation state."""
    state = _read_checkpoint(
        path, sampler="native_nuts", target_identity=target_identity
    )
    if not isinstance(state, NativeNutsRun):
        raise ValueError("checkpoint payload is not a resumable native NUTS run")
    independent = (
        state.continuations is not None
        and len(state.continuations) == state.samples.shape[0]
    )
    joint = (
        state.joint_continuation is not None
        and len(state.joint_continuation.states) == state.samples.shape[0]
    )
    if independent == joint:
        raise ValueError("checkpoint payload is not a resumable native NUTS run")
    return state


def save_native_hmc_checkpoint(
    path: str | Path,
    run: NativeNutsRun,
    *,
    target_identity: str,
) -> Path:
    """Save independently adapted native HMC chains and their continuations."""
    if run.continuations is None or len(run.continuations) != run.samples.shape[0]:
        raise ValueError("native HMC run lacks a continuation for each chain")
    return _write_checkpoint(
        path, run, sampler="native_hmc", target_identity=target_identity
    )


def load_native_hmc_checkpoint(
    path: str | Path,
    *,
    target_identity: str,
    compatible_target_identities: tuple[str, ...] = (),
) -> NativeNutsRun:
    """Load trusted native HMC chains and their continuation states."""
    state = _read_checkpoint(
        path,
        sampler="native_hmc",
        target_identity=target_identity,
        compatible_target_identities=compatible_target_identities,
    )
    if (
        not isinstance(state, NativeNutsRun)
        or state.continuations is None
        or len(state.continuations) != state.samples.shape[0]
    ):
        raise ValueError("checkpoint payload is not a resumable native HMC run")
    return state


def save_native_random_hmc_checkpoint(
    path: str | Path,
    run: NativeNutsRun,
    *,
    target_identity: str,
) -> Path:
    """Save independently adapted randomized-HMC chains and their continuations."""
    if run.continuations is None or len(run.continuations) != run.samples.shape[0]:
        raise ValueError("native random HMC run lacks a continuation for each chain")
    return _write_checkpoint(
        path, run, sampler="native_random_hmc", target_identity=target_identity
    )


def load_native_random_hmc_checkpoint(
    path: str | Path,
    *,
    target_identity: str,
    compatible_target_identities: tuple[str, ...] = (),
) -> NativeNutsRun:
    """Load trusted randomized-HMC chains and their continuation states."""
    state = _read_checkpoint(
        path,
        sampler="native_random_hmc",
        target_identity=target_identity,
        compatible_target_identities=compatible_target_identities,
    )
    if (
        not isinstance(state, NativeNutsRun)
        or state.continuations is None
        or len(state.continuations) != state.samples.shape[0]
    ):
        raise ValueError("checkpoint payload is not a resumable native random HMC run")
    return state
