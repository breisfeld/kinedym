"""Probe a selected C compiler for the vendored native LSODA backend."""

from __future__ import annotations

from dataclasses import dataclass

from kinedym.backends.native_compiler import (
    NativeCompilerChoice,
    NativeCompilerError,
    resolve_native_compiler,
    selected_native_compiler,
)


@dataclass(frozen=True, slots=True)
class NativeAvailability:
    """Result of probing the native-route toolchain."""

    compiler: NativeCompilerChoice | None
    compiler_found: bool
    compiler_version: str | None
    available: bool
    reason: str | None

    @property
    def gcc_found(self) -> bool:
        """Compatibility alias for callers checking an explicit GCC probe."""
        return self.compiler == "gcc" and self.compiler_found

    @property
    def gcc_version(self) -> str | None:
        """Compatibility alias for callers checking an explicit GCC probe."""
        return self.compiler_version if self.compiler == "gcc" else None


def probe_native_availability(
    *, compiler: NativeCompilerChoice | None = None
) -> NativeAvailability:
    """Check the compiler without compiling a model."""
    try:
        selected = selected_native_compiler(compiler)
        spec = resolve_native_compiler(selected)
    except NativeCompilerError as error:
        return NativeAvailability(
            compiler=compiler,
            compiler_found=False,
            compiler_version=None,
            available=False,
            reason=str(error),
        )
    return NativeAvailability(
        compiler=selected,
        compiler_found=True,
        compiler_version=spec.version,
        available=True,
        reason=None,
    )


def native_available(*, compiler: NativeCompilerChoice | None = None) -> bool:
    """Return whether the native solver can compile a model."""
    return probe_native_availability(compiler=compiler).available


def native_fallback_reason(
    *, compiler: NativeCompilerChoice | None = None
) -> str | None:
    """Return the reason the native route is unavailable, or None."""
    return probe_native_availability(compiler=compiler).reason
