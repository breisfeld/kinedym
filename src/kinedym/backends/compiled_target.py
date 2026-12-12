"""Fit-owned compiled target, extending the generated LSODA artifact and ABI.

The sampler still owns proposals and RNG. Evaluation returns scalar components;
pointwise likelihoods are copied only when retained or explicitly requested.
Only UnsupportedTarget permits preselected fallback; build/runtime faults escape.
"""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from kinedym.backends.native_ode import (
    NativeOdeConfigurationError,
    NativeOdeInfrastructureError,
    NativeOdeModel,
    _check_status,
)
from kinedym.backends.target_codegen import build_target_extension


class CompiledTarget(NativeOdeModel):
    def __init__(self, prepared: Any, *, workdir: Any = None) -> None:
        self._target: Any = None
        self.prepared = prepared
        # Complete support selection before building anything or running a chain.
        self.extension = build_target_extension(prepared)
        self.position: np.ndarray | None = None
        self.pending_position: np.ndarray | None = None
        self.version = 0
        self.token = ctypes.c_ulong()
        self.parts = np.zeros(4)
        # The generated ABI uses C long, which is 32 bits on Windows.
        self.work = np.zeros(12, dtype=np.dtype(ctypes.c_long))
        self.error = ctypes.create_string_buffer(512)
        self.last_model_evaluations = 0
        self.model_evaluations = 0
        self.kernel_calls = 0
        self.likelihood_blocks = 0
        self.likelihood_observations = 0
        native = prepared.native_model
        self._build_identity = native._build_identity
        super().__init__(
            prepared.model,
            native.plan,
            workdir=workdir,
            compiler=native.compiler_spec.choice,
            cache_root=(
                native.cache.root
                if native.cache is not None
                else native.source_path.parent / "statistical-targets"
            ),
            rtol=native.rtol,
            atol=native.atol,
            max_num_steps=native.max_num_steps,
            max_step=native.max_step,
            state_jacobian=native.state_jacobian_requested,
            output_mode=native.output_mode,
        )
        try:
            lib = self._library
            pointer = ctypes.c_void_p
            vector = np.ctypeslib.ndpointer(
                dtype=np.float64, ndim=1, flags="C_CONTIGUOUS"
            )
            lib.kinedym_target_create.argtypes = []
            lib.kinedym_target_create.restype = pointer
            for name in ("destroy", "reset", "discard"):
                function = getattr(lib, f"kinedym_target_{name}")
                function.argtypes, function.restype = [pointer], None
            lib.kinedym_target_evaluate.argtypes = [
                pointer,
                vector,
                ctypes.c_ulong,
                vector,
                np.ctypeslib.ndpointer(
                    dtype=self.work.dtype, ndim=1, flags="C_CONTIGUOUS"
                ),
                ctypes.POINTER(ctypes.c_ulong),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            lib.kinedym_target_evaluate.restype = ctypes.c_int
            lib.kinedym_target_commit.argtypes = [
                pointer,
                ctypes.c_ulong,
                ctypes.c_ulong,
            ]
            lib.kinedym_target_commit.restype = ctypes.c_int
            lib.kinedym_target_values.argtypes = [
                pointer,
                ctypes.c_int,
                pointer,
                pointer,
            ]
            lib.kinedym_target_values.restype = ctypes.c_int
            lib.kinedym_target_touched_diagnostics.argtypes = [
                pointer,
                ctypes.POINTER(ctypes.c_long),
            ]
            lib.kinedym_target_touched_diagnostics.restype = ctypes.c_int
            self._target = lib.kinedym_target_create()
            if not self._target:
                raise NativeOdeInfrastructureError("native target allocation failed")
        except BaseException:
            self.close()
            raise

    def _prebuild_artifact_manifest(self, source_path: Path) -> dict[str, object]:
        from kinedym.backends import target_codegen

        manifest = super()._prebuild_artifact_manifest(source_path)
        manifest["statistical_target"] = {
            "abi_version": 1,
            "codegen_sha256": hashlib.sha256(
                Path(target_codegen.__file__).read_bytes()
            ).hexdigest(),
            "wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        return manifest

    def _generated_source(self) -> str:
        return super()._generated_source() + "\n" + self.extension

    def reset(self) -> None:
        self._require_open()
        self._library.kinedym_target_reset(self._target)
        self.version += 1
        self.position = self.pending_position = None

    def discard(self) -> None:
        self._require_open()
        self._library.kinedym_target_discard(self._target)
        self.pending_position = None

    def evaluate(self, position: np.ndarray) -> float:
        self._require_open()
        self.pending_position = None
        position = np.ascontiguousarray(position, dtype=np.float64)
        if position.shape != self.prepared.layout.initial.shape:
            self.discard()
            raise ValueError("compiled target coordinate shape mismatch")
        status = self._library.kinedym_target_evaluate(
            self._target,
            position,
            self.version,
            self.parts,
            self.work,
            ctypes.byref(self.token),
            self.error,
            len(self.error),
        )
        self.last_model_evaluations = int(self.work[6])
        self.model_evaluations += self.last_model_evaluations
        self.likelihood_observations += int(self.work[9])
        self.likelihood_blocks += int(self.work[10])
        self.kernel_calls += int(self.work[11])
        # Both fit-local and supplied native counters include actual compiled work.
        for index, name in enumerate(self._total_work):
            increment = int(self.work[index])
            self._total_work[name] += increment
            self.prepared.native_model._total_work[name] += increment
        self.status = status
        if status < 0:
            _check_status(
                status, "compiled target", self.error.value.decode("utf-8", "replace")
            )
        if status:
            self.parts[3] = -np.inf
            return -np.inf
        self.pending_position = position.copy()
        return float(np.sum(self.parts))

    def commit(self, position: np.ndarray) -> None:
        self._require_open()
        if self.pending_position is None or not np.array_equal(
            position, self.pending_position
        ):
            raise ValueError("no matching valid compiled candidate to commit")
        status = self._library.kinedym_target_commit(
            self._target, self.token, self.version
        )
        _check_status(status, "compiled target commit")
        self.version += 1
        self.position, self.pending_position = self.pending_position, None

    def touched_diagnostics(self) -> dict[str, int]:
        """N4: touched[] now gates target_prepare's per-group computation and
        the change-detection comparison (stages B/C), so a false-negative
        count is no longer computable at runtime -- see Stage A's validation
        in docs/developer/native_solver_acceleration_n4_plan.md for why that
        is trusted rather than re-checked here. over_approx counts touched
        groups that turned out not to actually change (a missed
        optimization opportunity, not a correctness concern).
        """
        self._require_open()
        over_approx = ctypes.c_long()
        status = self._library.kinedym_target_touched_diagnostics(
            self._target, ctypes.byref(over_approx)
        )
        _check_status(status, "compiled target touched diagnostics")
        return {"over_approx": over_approx.value}

    def pointwise_values(self, *, pending: bool = False) -> np.ndarray:
        self._require_open()
        result = np.empty(len(self.prepared.dataset.observations))
        status = self._library.kinedym_target_values(
            self._target, pending, result.ctypes.data, None
        )
        _check_status(status, "compiled target pointwise")
        return result

    def prediction_values(self, *, pending: bool = False) -> np.ndarray:
        self._require_open()
        prep = self.prepared
        packed = np.empty(
            (
                sum(len(indices) for indices in prep.group_indices),
                len(self.output_names),
            )
        )
        status = self._library.kinedym_target_values(
            self._target, pending, None, packed.ctypes.data
        )
        _check_status(status, "compiled target predictions")
        result = np.full(prep.prediction_shape, np.nan)
        offset = 0
        for group, indices in enumerate(prep.group_indices):
            result[group, indices] = packed[
                offset : offset + len(indices), prep.output_columns
            ]
            offset += len(indices)
        return result

    def replay(self, position: np.ndarray) -> Any:
        from kinedym.backends.native_ode import NativeOdeNumericalError
        from kinedym.hierarchical import TargetEvaluation

        failure = None
        try:
            self.evaluate(position)
        except NativeOdeNumericalError as error:
            failure = str(error)
            self.parts[3] = -np.inf
        ok = self.status == 0
        return TargetEvaluation(
            status="ok"
            if ok
            else "solver_failed"
            if self.status < 0
            else "prior_rejected"
            if self.status == 1
            else "likelihood_rejected",
            log_prior=float(self.parts[0]),
            log_jacobian=float(self.parts[1]),
            log_hierarchy=float(self.parts[2]),
            log_likelihood=float(self.parts[3]),
            pointwise_log_likelihood=self.pointwise_values(pending=True)
            if ok
            else None,
            predictions=self.prediction_values(pending=True) if ok else None,
            model_evaluations=self.last_model_evaluations,
            cache_hits=(
                self.prepared.layout.finest_groups - self.last_model_evaluations
            )
            if self.status in (0, 2)
            else 0,
            failure_message=failure,
        )

    def close(self) -> None:
        if getattr(self, "_target", None):
            self._library.kinedym_target_destroy(self._target)
            self._target = None
        # The support check can fail before NativeOdeModel initializes ownership.
        if hasattr(self, "_closed"):
            super().close()

    def _require_open(self) -> None:
        if self._closed or self._target is None:
            raise NativeOdeConfigurationError("compiled target is closed")
