"""Capture the software and platform identity relevant to Run replay."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import io
import locale
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

from kinedym.capabilities import capability_contracts
from kinedym.result_bundle import canonical_json_bytes, sha256_bytes, sha256_file
from kinedym.study_models import StudyModelError

REPRODUCIBILITY_ENVIRONMENT_SCHEMA = "kinedym.reproducibility-environment/v1"

_RELEVANT_ENVIRONMENT_VARIABLES = (
    "BLIS_NUM_THREADS",
    "CC",
    "CUDA_VISIBLE_DEVICES",
    "CXX",
    "JAX_ENABLE_X64",
    "JAX_PLATFORMS",
    "LANG",
    "LC_ALL",
    "MKL_CBWR",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PYTHONHASHSEED",
    "SCIPY_ARRAY_API",
    "TZ",
)


@dataclass(frozen=True, slots=True)
class PackageIdentity:
    name: str
    version: str

    def __post_init__(self) -> None:
        _nonempty(self.name, "package name")
        _nonempty(self.version, "package version")

    def to_json(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version}

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> PackageIdentity:
        _fields(payload, {"name", "version"}, "package identity")
        return cls(
            name=_string(payload, "name", "package identity"),
            version=_string(payload, "version", "package identity"),
        )


@dataclass(frozen=True, slots=True)
class ReproducibilityEnvironment:
    python_implementation: str
    python_version: str
    python_compiler: str
    os_system: str
    os_release: str
    os_version: str
    machine: str
    processor: str
    libc: str
    byteorder: str
    cpu_count: int | None
    timezone: tuple[str, ...]
    locale_encoding: str
    packages: tuple[PackageIdentity, ...]
    numerical_builds: tuple[tuple[str, str], ...]
    environment: tuple[tuple[str, str], ...]
    kinedym_source_sha256: str
    capability_sha256: str
    lockfile_sha256: str | None
    git_commit: str | None
    git_dirty: bool | None
    schema: str = REPRODUCIBILITY_ENVIRONMENT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != REPRODUCIBILITY_ENVIRONMENT_SCHEMA:
            raise StudyModelError(
                f"unsupported reproducibility environment schema {self.schema!r}"
            )
        for value, field in (
            (self.python_implementation, "Python implementation"),
            (self.python_version, "Python version"),
            (self.python_compiler, "Python compiler"),
            (self.os_system, "OS system"),
            (self.os_release, "OS release"),
            (self.machine, "machine architecture"),
            (self.byteorder, "byte order"),
            (self.locale_encoding, "locale encoding"),
        ):
            _nonempty(value, field)
        if self.cpu_count is not None and self.cpu_count < 1:
            raise StudyModelError("CPU count must be positive or null")
        _unique_pairs(self.numerical_builds, "numerical build")
        _unique_pairs(self.environment, "environment variable")
        package_names = [package.name.casefold() for package in self.packages]
        if len(package_names) != len(set(package_names)):
            raise StudyModelError("package names must be unique")
        for digest, field in (
            (self.kinedym_source_sha256, "Kinedym source SHA-256"),
            (self.capability_sha256, "capability SHA-256"),
        ):
            _digest(digest, field)
        if self.lockfile_sha256 is not None:
            _digest(self.lockfile_sha256, "lockfile SHA-256")

    def to_json(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "python": {
                "implementation": self.python_implementation,
                "version": self.python_version,
                "compiler": self.python_compiler,
            },
            "platform": {
                "system": self.os_system,
                "release": self.os_release,
                "version": self.os_version,
                "machine": self.machine,
                "processor": self.processor,
                "libc": self.libc,
                "byteorder": self.byteorder,
                "cpu_count": self.cpu_count,
                "timezone": list(self.timezone),
                "locale_encoding": self.locale_encoding,
            },
            "packages": [package.to_json() for package in self.packages],
            "numerical_builds": dict(self.numerical_builds),
            "environment": dict(self.environment),
            "kinedym_source_sha256": self.kinedym_source_sha256,
            "capability_sha256": self.capability_sha256,
            "lockfile_sha256": self.lockfile_sha256,
            "git": {"commit": self.git_commit, "dirty": self.git_dirty},
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, object]) -> ReproducibilityEnvironment:
        context = "reproducibility environment"
        _fields(
            payload,
            {
                "schema",
                "python",
                "platform",
                "packages",
                "numerical_builds",
                "environment",
                "kinedym_source_sha256",
                "capability_sha256",
                "lockfile_sha256",
                "git",
            },
            context,
        )
        python = _object(payload, "python", context)
        _fields(python, {"implementation", "version", "compiler"}, "python")
        system = _object(payload, "platform", context)
        _fields(
            system,
            {
                "system",
                "release",
                "version",
                "machine",
                "processor",
                "libc",
                "byteorder",
                "cpu_count",
                "timezone",
                "locale_encoding",
            },
            "platform",
        )
        git = _object(payload, "git", context)
        _fields(git, {"commit", "dirty"}, "git")
        raw_packages = _array(payload, "packages", context)
        packages: list[PackageIdentity] = []
        for index, value in enumerate(raw_packages):
            if not isinstance(value, Mapping):
                raise StudyModelError(f"packages[{index}] must be an object")
            packages.append(PackageIdentity.from_json(value))
        return cls(
            schema=_string(payload, "schema", context),
            python_implementation=_string(python, "implementation", "python"),
            python_version=_string(python, "version", "python"),
            python_compiler=_string(python, "compiler", "python"),
            os_system=_string(system, "system", "platform"),
            os_release=_string(system, "release", "platform"),
            os_version=_string(system, "version", "platform"),
            machine=_string(system, "machine", "platform"),
            processor=_string(system, "processor", "platform"),
            libc=_string(system, "libc", "platform"),
            byteorder=_string(system, "byteorder", "platform"),
            cpu_count=_optional_int(system, "cpu_count", "platform"),
            timezone=_string_array(system, "timezone", "platform"),
            locale_encoding=_string(system, "locale_encoding", "platform"),
            packages=tuple(packages),
            numerical_builds=_string_mapping(payload, "numerical_builds", context),
            environment=_string_mapping(payload, "environment", context),
            kinedym_source_sha256=_string(payload, "kinedym_source_sha256", context),
            capability_sha256=_string(payload, "capability_sha256", context),
            lockfile_sha256=_optional_string(payload, "lockfile_sha256", context),
            git_commit=_optional_string(git, "commit", "git"),
            git_dirty=_optional_bool(git, "dirty", "git"),
        )


def capture_reproducibility_environment(
    project_root: str | Path | None = None,
) -> ReproducibilityEnvironment:
    """Capture an allowlisted, secret-free identity for scientific replay."""
    root = None if project_root is None else Path(project_root).resolve()
    uname = platform.uname()
    libc_name, libc_version = platform.libc_ver()
    packages_by_name: dict[str, PackageIdentity] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        packages_by_name[name.casefold()] = PackageIdentity(name, distribution.version)
    lockfile = None if root is None else root / "uv.lock"
    lockfile_digest = (
        sha256_file(lockfile) if lockfile is not None and lockfile.is_file() else None
    )
    git_commit, git_dirty = _git_identity(root)
    environment = tuple(
        (name, value)
        for name in _RELEVANT_ENVIRONMENT_VARIABLES
        if (value := os.environ.get(name)) is not None
    )
    return ReproducibilityEnvironment(
        python_implementation=platform.python_implementation().strip(),
        python_version=platform.python_version().strip(),
        python_compiler=platform.python_compiler().strip(),
        os_system=uname.system.strip(),
        os_release=uname.release.strip(),
        os_version=uname.version.strip(),
        machine=uname.machine.strip(),
        processor=uname.processor.strip() or "unknown",
        libc=f"{libc_name} {libc_version}".strip() or "unknown",
        byteorder=sys.byteorder,
        cpu_count=os.cpu_count(),
        timezone=tuple(time.tzname),
        locale_encoding=locale.getencoding(),
        packages=tuple(packages_by_name[name] for name in sorted(packages_by_name)),
        numerical_builds=(
            ("numpy", _configuration_report(np.show_config)),
            ("scipy", _configuration_report(scipy.show_config)),
        ),
        environment=environment,
        kinedym_source_sha256=package_source_fingerprint(
            Path(__file__).resolve().parent
        ),
        capability_sha256=sha256_bytes(canonical_json_bytes(capability_contracts())),
        lockfile_sha256=lockfile_digest,
        git_commit=git_commit,
        git_dirty=git_dirty,
    )


def environment_digest(environment: ReproducibilityEnvironment) -> str:
    return sha256_bytes(canonical_json_bytes(environment.to_json()))


def _configuration_report(show: object) -> str:
    if not callable(show):
        raise StudyModelError(
            "numerical library configuration reporter is not callable"
        )
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        show()
    return output.getvalue().strip() or "not reported"


def package_source_fingerprint(package_root: Path) -> str:
    """Hash the package files and their relative names, excluding bytecode."""
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in package_root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    for path in files:
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _git_identity(root: Path | None) -> tuple[str | None, bool | None]:
    if root is None or not (root / ".git").exists():
        return None, None
    try:
        commit = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ("git", "status", "--porcelain"),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    return commit or None, bool(status)


def _fields(payload: Mapping[str, object], required: set[str], context: str) -> None:
    actual = set(payload)
    missing = sorted(required - actual)
    unknown = sorted(actual - required)
    if missing:
        raise StudyModelError(f"{context} is missing fields: {', '.join(missing)}")
    if unknown:
        raise StudyModelError(f"{context} has unknown fields: {', '.join(unknown)}")


def _string(payload: Mapping[str, object], key: str, context: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str):
        raise StudyModelError(f"{context}.{key} must be a string")
    return value


def _object(
    payload: Mapping[str, object], key: str, context: str
) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping) or not all(
        isinstance(item, str) for item in value
    ):
        raise StudyModelError(f"{context}.{key} must be an object")
    return value


def _array(payload: Mapping[str, object], key: str, context: str) -> Sequence[object]:
    value = payload.get(key)
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise StudyModelError(f"{context}.{key} must be an array")
    return value


def _string_array(
    payload: Mapping[str, object], key: str, context: str
) -> tuple[str, ...]:
    values = _array(payload, key, context)
    if not all(isinstance(value, str) for value in values):
        raise StudyModelError(f"{context}.{key} must contain only strings")
    return tuple(value for value in values if isinstance(value, str))


def _string_mapping(
    payload: Mapping[str, object], key: str, context: str
) -> tuple[tuple[str, str], ...]:
    values = _object(payload, key, context)
    if not all(isinstance(value, str) for value in values.values()):
        raise StudyModelError(f"{context}.{key} values must be strings")
    return tuple(
        (name, value)
        for name, value in sorted(values.items())
        if isinstance(value, str)
    )


def _optional_string(
    payload: Mapping[str, object], key: str, context: str
) -> str | None:
    value = payload.get(key)
    if value is not None and not isinstance(value, str):
        raise StudyModelError(f"{context}.{key} must be a string or null")
    return value


def _optional_int(payload: Mapping[str, object], key: str, context: str) -> int | None:
    value = payload.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
        raise StudyModelError(f"{context}.{key} must be an integer or null")
    return value


def _optional_bool(
    payload: Mapping[str, object], key: str, context: str
) -> bool | None:
    value = payload.get(key)
    if value is not None and not isinstance(value, bool):
        raise StudyModelError(f"{context}.{key} must be a boolean or null")
    return value


def _nonempty(value: str, field: str) -> None:
    if not value or value != value.strip():
        raise StudyModelError(f"{field} must be non-empty without outer whitespace")


def _digest(value: str, field: str) -> None:
    invalid = any(character not in "0123456789abcdef" for character in value)
    if len(value) != 64 or invalid:
        raise StudyModelError(f"{field} must be a lowercase SHA-256 digest")


def _unique_pairs(values: Sequence[tuple[str, str]], label: str) -> None:
    names = [name for name, _ in values]
    if len(names) != len(set(names)):
        raise StudyModelError(f"{label} names must be unique")
    for name, _ in values:
        _nonempty(name, f"{label} name")


__all__ = [
    "REPRODUCIBILITY_ENVIRONMENT_SCHEMA",
    "PackageIdentity",
    "ReproducibilityEnvironment",
    "capture_reproducibility_environment",
    "environment_digest",
]
