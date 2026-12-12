"""Platform-specific paths and environment for frozen Workbench smoke tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def default_bundle_executable() -> Path:
    """Return the PyInstaller onedir executable for the current platform."""
    name = "kinedym-workbench.exe" if os.name == "nt" else "kinedym-workbench"
    return Path("dist/workbench/kinedym-workbench") / name


def smoke_environment(runtime: Path) -> dict[str, str]:
    """Build a minimal environment that retains required platform variables."""
    environment = {
        "PATH": str(runtime),
        "QT_QPA_PLATFORM": "offscreen",
        "ZIG_GLOBAL_CACHE_DIR": str(runtime / "zig-cache"),
    }
    for name in ("LANG", "SYSTEMROOT", "TEMP", "TMP", "WINDIR"):
        value = os.environ.get(name)
        if value is not None:
            environment[name] = value
    if sys.platform == "win32":
        windows = environment.get("SYSTEMROOT") or environment.get("WINDIR")
        if windows:
            environment["QT_QPA_FONTDIR"] = str(Path(windows) / "Fonts")
    else:
        environment["LANG"] = environment.get("LANG", "C.UTF-8")
        environment["XDG_RUNTIME_DIR"] = str(runtime)
    return environment
