"""Compiler selection for generated native C artifacts."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ctypes import CDLL

NativeCompilerChoice = Literal["gcc", "zig"]

_NATIVE_C_FLAGS = ("-std=c99", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror")


class NativeCompilerError(RuntimeError):
    """The selected C compiler is unavailable or cannot be identified."""


def selected_native_compiler(
    choice: NativeCompilerChoice | None = None,
) -> NativeCompilerChoice:
    """Use an explicit choice or the environment override for packaged Zig."""
    selected = (
        choice
        if choice is not None
        else os.environ.get("KINEDYM_NATIVE_COMPILER", "zig")
    )
    if selected == "gcc":
        return "gcc"
    if selected == "zig":
        return "zig"
    raise NativeCompilerError(
        f"KINEDYM_NATIVE_COMPILER must be 'gcc' or 'zig'; received {selected!r}"
    )


def native_library_name(stem: str) -> str:
    """Return the host's loadable-library filename for a native artifact."""
    if sys.platform == "win32":
        return f"{stem}.dll"
    if sys.platform == "darwin":
        return f"{stem}.dylib"
    return f"{stem}.so"


def release_windows_native_library(library: CDLL) -> None:
    """Release the loader reference so Windows can remove the artifact."""
    if sys.platform == "win32":
        from _ctypes import FreeLibrary

        FreeLibrary(library._handle)


@dataclass(frozen=True, slots=True)
class NativeCompilerSpec:
    """One resolved compiler and its reproducible C build settings."""

    choice: NativeCompilerChoice
    invocation: tuple[str, ...]
    version: str
    target: str
    package_version: str | None
    flags: tuple[str, ...] = _NATIVE_C_FLAGS

    def command(
        self,
        output: Path,
        sources: tuple[Path, ...],
        *,
        include_dirs: tuple[Path, ...] = (),
        defines: tuple[str, ...] = (),
    ) -> list[str]:
        """Build an argument list; no model data is interpreted as shell text."""
        command = [*self.invocation, *self.flags]
        command.extend(f"-D{define}" for define in defines)
        for directory in include_dirs:
            command.extend(("-I", str(directory)))
        command.extend(("-o", str(output)))
        command.extend(str(source) for source in sources)
        command.append("-lm")
        return command

    def manifest(self) -> dict[str, str | list[str] | None]:
        """Inputs that distinguish compiler artifacts in the persistent cache."""
        return {
            "choice": self.choice,
            "invocation": list(self.invocation),
            "version": self.version,
            "target": self.target,
            "package_version": self.package_version,
            "flags": list(self.flags),
            "host_os": platform.system(),
            "host_machine": platform.machine(),
            "library_suffix": Path(native_library_name("libnative")).suffix,
        }


def _output(command: tuple[str, ...]) -> str:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=30
        )
    except subprocess.CalledProcessError as error:
        diagnostic = (error.stderr or error.stdout or "no diagnostics").strip()
        raise NativeCompilerError(
            f"selected C compiler identification failed: {diagnostic}"
        ) from error
    except (OSError, subprocess.SubprocessError) as error:
        raise NativeCompilerError(
            f"cannot execute selected C compiler: {error}"
        ) from error
    if not result.stdout.strip():
        raise NativeCompilerError("selected C compiler returned no version or target")
    return result.stdout


def _first_line(command: tuple[str, ...]) -> str:
    return _output(command).splitlines()[0]


def _zig_target(invocation: tuple[str, ...]) -> str:
    for line in _output((*invocation, "--version")).splitlines():
        if line.startswith("Target: "):
            return line.removeprefix("Target: ")
    raise NativeCompilerError("zig cc did not report its target")


def resolve_native_compiler(
    choice: NativeCompilerChoice | None = None,
) -> NativeCompilerSpec:
    """Resolve GCC or the Zig package in this Python interpreter."""
    choice = selected_native_compiler(choice)
    if choice == "gcc":
        executable = shutil.which("gcc")
        if executable is None:
            raise NativeCompilerError(
                "no C compiler found on PATH; native LSODA requires gcc"
            )
        gcc_invocation = (executable,)
        return NativeCompilerSpec(
            choice="gcc",
            invocation=gcc_invocation,
            version=_first_line((*gcc_invocation, "--version")),
            target=_first_line((*gcc_invocation, "-dumpmachine")),
            package_version=None,
        )
    package = importlib.util.find_spec("ziglang")
    if package is None or package.origin is None:
        raise NativeCompilerError(
            "ziglang is absent from the active Python environment; "
            "install the project's locked dependencies to use packaged Zig"
        )
    windows = sys.platform == "win32"
    executable_path = Path(package.origin).with_name("zig.exe" if windows else "zig")
    if not executable_path.is_file():
        raise NativeCompilerError(
            f"packaged Zig executable is missing: {executable_path}"
        )
    try:
        package_version = importlib.metadata.version("ziglang")
    except importlib.metadata.PackageNotFoundError as error:
        raise NativeCompilerError("ziglang package metadata is unavailable") from error
    executable = str(executable_path.resolve())
    # The GNU target uses Zig's bundled Windows toolchain.
    invocation = (
        (executable, "cc", "-target", "native-windows-gnu")
        if windows
        else (executable, "cc")
    )
    flags = tuple(flag for flag in _NATIVE_C_FLAGS if not (windows and flag == "-fPIC"))
    return NativeCompilerSpec(
        choice="zig",
        invocation=invocation,
        version=_first_line((executable, "version")),
        target=_zig_target(invocation),
        package_version=package_version,
        # Keep the target and standalone LSODA solve consistent on PERC.
        flags=(*flags, "-ffp-contract=off"),
    )


def compile_native_library(
    spec: NativeCompilerSpec,
    output: Path,
    sources: tuple[Path, ...],
    *,
    include_dirs: tuple[Path, ...] = (),
    defines: tuple[str, ...] = (),
) -> None:
    """Compile one shared library with captured diagnostics and a finite timeout."""
    command = spec.command(output, sources, include_dirs=include_dirs, defines=defines)
    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired as error:
        raise NativeCompilerError(
            f"{spec.choice} native compilation timed out after 120 seconds"
        ) from error
    except subprocess.CalledProcessError as error:
        diagnostic = (error.stderr or error.stdout or "no diagnostics").strip()
        raise NativeCompilerError(
            f"{spec.choice} native compilation exited {error.returncode}: {diagnostic}"
        ) from error
    except OSError as error:
        raise NativeCompilerError(
            f"cannot start {spec.choice} native compiler: {error}"
        ) from error
