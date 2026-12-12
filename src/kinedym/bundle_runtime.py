"""Capture the Kinedym runtime identity and select verified replay source."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

from kinedym.reproducibility import package_source_fingerprint
from kinedym.result_bundle import BundleError

RUNTIME_RECORD = "environment/kinedym-runtime.json"
_RUNTIME_SCHEMA = "kinedym.bundle-runtime/v1"

type RuntimeMode = Literal["compact", "self-contained"]


@dataclass(frozen=True, slots=True)
class BundleRuntime:
    mode: RuntimeMode
    version: str
    source_sha256: str

    def to_json(self) -> dict[str, str]:
        return {
            "schema": _RUNTIME_SCHEMA,
            "mode": self.mode,
            "version": self.version,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_json(cls, payload: object) -> BundleRuntime:
        if not isinstance(payload, dict) or payload.get("schema") != _RUNTIME_SCHEMA:
            raise BundleError("invalid bundle runtime record")
        match payload.get("mode"):
            case "compact":
                mode: RuntimeMode = "compact"
            case "self-contained":
                mode = "self-contained"
            case _:
                raise BundleError("invalid bundle runtime mode")
        release, digest = payload.get("version"), payload.get("source_sha256")
        if not isinstance(release, str) or not _valid_version(release):
            raise BundleError("invalid Kinedym version in the bundle runtime record")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise BundleError(
                "invalid Kinedym source fingerprint in the runtime record"
            )
        return cls(mode, release, digest)


def installed_kinedym_version() -> str | None:
    """Return the version advertised by the active Python installation."""
    try:
        return version("kinedym")
    except PackageNotFoundError:
        return None


def capture_bundle_runtime(code: Path, *, embed: bool) -> BundleRuntime:
    release = installed_kinedym_version()
    if release is None or not _valid_version(release):
        raise BundleError(
            "cannot capture the runtime without an installed Kinedym version"
        )
    package = Path(__file__).resolve().parent
    if embed:
        package = Path(
            shutil.copytree(
                package,
                code / "kinedym",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        )
        # The archived runtime reports its own version even alongside a newer
        # installation. Python reads this metadata from the replay import path.
        metadata = _embedded_distribution(code, release)
        metadata.parent.mkdir()
        metadata.write_text(
            f"Metadata-Version: 2.1\nName: kinedym\nVersion: {release}\n",
            encoding="utf-8",
        )
    return BundleRuntime(
        "self-contained" if embed else "compact",
        release,
        package_source_fingerprint(package),
    )


def replay_runtime(root: Path) -> tuple[Path, RuntimeMode]:
    """Resolve the import path for a verified bundle before starting replay."""
    code = root / "code"
    embedded = code / "kinedym"
    record = root / RUNTIME_RECORD
    if not record.is_file():
        if _has_runtime(embedded):
            return code, "self-contained"
        raise BundleError("bundle is missing its Kinedym runtime record and source")

    runtime = BundleRuntime.from_json(json.loads(record.read_bytes()))
    if runtime.mode == "self-contained":
        if (
            not _has_runtime(embedded)
            or not _embedded_distribution(code, runtime.version).is_file()
        ):
            raise BundleError(
                "self-contained bundle is missing its embedded Kinedym runtime"
            )
        if package_source_fingerprint(embedded) != runtime.source_sha256:
            raise BundleError(
                "embedded Kinedym source fingerprint differs from the runtime record"
            )
        return code, runtime.mode

    package = Path(__file__).resolve().parent
    installed = installed_kinedym_version()
    if installed is None or not _has_runtime(package):
        raise BundleError(
            f"compact bundle requires installed Kinedym {runtime.version}. "
            "No installed Kinedym runtime was found."
        )
    if installed != runtime.version:
        raise BundleError(
            f"compact bundle requires Kinedym {runtime.version}. "
            f"Installed Kinedym version is {installed}."
        )
    fingerprint = package_source_fingerprint(package)
    if fingerprint != runtime.source_sha256:
        raise BundleError(
            f"compact bundle requires Kinedym {runtime.version} with source SHA-256 "
            f"{runtime.source_sha256}. Installed source SHA-256 is {fingerprint}."
        )
    return package.parent, runtime.mode


def _valid_version(release: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*", release) is not None


def _embedded_distribution(code: Path, release: str) -> Path:
    return code / f"kinedym-{release}.dist-info" / "METADATA"


def _has_runtime(package: Path) -> bool:
    return (package / "__init__.py").is_file() and (package / "cli.py").is_file()
