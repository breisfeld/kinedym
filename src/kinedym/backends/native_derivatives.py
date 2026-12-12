"""Versioned derivative layout and request protocol for native models (E18).

This module reserves the interface needed by future derivative work.  It does
not implement or claim any derivative capability.  A generated native model
that reports only solve/output must reject every derivative request explicitly
rather than returning zeros or silently falling back.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from kinedym.backends.native_codegen import (
    KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES,
    KINEDYM_CAPABILITY_OUTPUT_DERIVATIVES,
    KINEDYM_CAPABILITY_STATE_JACOBIAN,
    KINEDYM_CAPABILITY_TARGET_GRADIENT,
)
from kinedym.backends.native_ode import NativeOdeModel


class NativeDerivativeCoordinate(StrEnum):
    """Coordinate measure requested by a caller."""

    SAMPLER = "sampler"
    PHYSICAL = "physical"


class NativeDerivativeBufferOrder(StrEnum):
    """Fixed storage order for every derivative buffer in this ABI."""

    C_ROW_MAJOR = "C row-major (last index fastest)"


@dataclass(frozen=True, slots=True)
class NativeDerivativeLayout:
    """Explicit derivative index and buffer contract.

    ``parameter_index_map`` / ``state_index_map`` / ``output_index_map`` are
    stable maps into the generated native model.  ``buffer_shapes`` gives the
    required shape for each requested capability.  No buffer is allocated by
    this layout; it is a protocol description only.
    """

    schema: int
    parameter_ids: tuple[str, ...]
    state_indices: tuple[int, ...]
    output_indices: tuple[int, ...]
    coordinate: NativeDerivativeCoordinate
    buffer_order: NativeDerivativeBufferOrder
    parameter_index_map: Mapping[str, int]
    state_index_map: Mapping[int, int]
    output_index_map: Mapping[int, int]
    buffer_shapes: Mapping[int, tuple[int, ...]]

    @property
    def state_jacobian_shape(self) -> tuple[int, ...] | None:
        return self.buffer_shapes.get(KINEDYM_CAPABILITY_STATE_JACOBIAN)

    @property
    def output_derivative_shape(self) -> tuple[int, ...] | None:
        return self.buffer_shapes.get(KINEDYM_CAPABILITY_OUTPUT_DERIVATIVES)

    @property
    def forward_sensitivity_shape(self) -> tuple[int, ...] | None:
        return self.buffer_shapes.get(KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES)

    @property
    def target_gradient_shape(self) -> tuple[int, ...] | None:
        return self.buffer_shapes.get(KINEDYM_CAPABILITY_TARGET_GRADIENT)


@dataclass(frozen=True, slots=True)
class NativeDerivativeRequest:
    """One explicit value-and-derivative request.

    ``times`` is required (non-empty, finite, monotone non-decreasing) for
    forward-sensitivity requests: those derivatives are functions of solve
    time.  The request operates on the native model's current context -- the
    caller is responsible for a fresh ``initialize``/``reinitialize`` before
    requesting, exactly as for an ordinary sensitivity solve.
    """

    capabilities: frozenset[int]
    parameter_ids: tuple[str, ...] = ()
    state_indices: tuple[int, ...] = ()
    output_indices: tuple[int, ...] = ()
    coordinate: NativeDerivativeCoordinate = NativeDerivativeCoordinate.SAMPLER
    include_values: bool = True
    times: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class NativeDerivativeResult:
    """The bounded response contract reserved for a future native backend."""

    request_capabilities: frozenset[int]
    parameter_ids: tuple[str, ...]
    state_indices: tuple[int, ...]
    output_indices: tuple[int, ...]
    coordinate: NativeDerivativeCoordinate
    values: Sequence[float] | None = None
    derivatives: Mapping[int, Sequence[float]] | None = None
    work_counters: Mapping[str, int] | None = None


class NativeDerivativeUnsupportedError(NotImplementedError):
    """A derivative capability is not provided by this native artifact."""


def native_derivative_layout(
    native_model: NativeOdeModel,
    request: NativeDerivativeRequest,
) -> NativeDerivativeLayout:
    """Build the explicit derivative layout for a request.

    This function performs index validation and describes future buffer
    shapes.  It does not allocate a buffer or claim that any derivative
    capability is available.
    """
    unknown_parameters = [
        parameter
        for parameter in request.parameter_ids
        if parameter not in native_model.parameter_names
    ]
    if unknown_parameters:
        raise ValueError(f"unknown native parameters: {unknown_parameters}")
    if len(set(request.parameter_ids)) != len(request.parameter_ids):
        raise ValueError("duplicate native parameter IDs")

    forward_requested = KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES in request.capabilities
    if forward_requested:
        if not request.times:
            raise ValueError(
                "forward-sensitivity requests require a non-empty time vector"
            )
        non_finite_times = [
            index
            for index, value in enumerate(request.times)
            if not math.isfinite(value)
        ]
        if non_finite_times:
            raise ValueError(f"request times must be finite: {non_finite_times}")
        if any(
            later < earlier
            for earlier, later in zip(request.times, request.times[1:], strict=False)
        ):
            raise ValueError("request times must be monotone non-decreasing")
        if not request.parameter_ids:
            raise ValueError(
                "forward-sensitivity requests must name the differentiated parameters"
            )
        if not request.state_indices:
            raise ValueError("forward-sensitivity requests must select state indices")
        # Only artifacts that actually integrate sensitivities carry a
        # selection contract; a value-only artifact's layout still describes
        # the request (its rejection happens at the capability check).
        integrated = getattr(native_model, "sensitivity_parameter_ids", ())
        if integrated:
            unselected = [
                parameter
                for parameter in request.parameter_ids
                if parameter not in integrated
            ]
            if unselected:
                raise ValueError(
                    f"native artifact does not integrate sensitivities for: "
                    f"{unselected}"
                )

    invalid_state_indices = [
        index
        for index in request.state_indices
        if not 0 <= index < len(native_model.state_names)
    ]
    if invalid_state_indices:
        raise ValueError(f"state indices are out of range: {invalid_state_indices}")
    if len(set(request.state_indices)) != len(request.state_indices):
        raise ValueError("duplicate native state indices")

    invalid_output_indices = [
        index
        for index in request.output_indices
        if not 0 <= index < len(native_model.output_names)
    ]
    if invalid_output_indices:
        raise ValueError(f"output indices are out of range: {invalid_output_indices}")
    if len(set(request.output_indices)) != len(request.output_indices):
        raise ValueError("duplicate native output indices")

    if request.coordinate not in NativeDerivativeCoordinate:
        raise ValueError(
            f"unknown derivative coordinate measure: {request.coordinate!r}"
        )

    parameter_count = len(request.parameter_ids)
    state_count = len(request.state_indices)
    output_count = len(request.output_indices)
    buffer_shapes: dict[int, tuple[int, ...]] = {}
    if KINEDYM_CAPABILITY_STATE_JACOBIAN in request.capabilities:
        buffer_shapes[KINEDYM_CAPABILITY_STATE_JACOBIAN] = (
            state_count,
            state_count,
        )
    if KINEDYM_CAPABILITY_OUTPUT_DERIVATIVES in request.capabilities:
        buffer_shapes[KINEDYM_CAPABILITY_OUTPUT_DERIVATIVES] = (
            output_count,
            parameter_count,
        )
    if KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES in request.capabilities:
        buffer_shapes[KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES] = (
            len(request.times),
            state_count,
            parameter_count,
        )
    if KINEDYM_CAPABILITY_TARGET_GRADIENT in request.capabilities:
        buffer_shapes[KINEDYM_CAPABILITY_TARGET_GRADIENT] = (parameter_count,)

    return NativeDerivativeLayout(
        schema=1,
        parameter_ids=request.parameter_ids,
        state_indices=request.state_indices,
        output_indices=request.output_indices,
        coordinate=request.coordinate,
        buffer_order=NativeDerivativeBufferOrder.C_ROW_MAJOR,
        parameter_index_map={
            parameter: index for index, parameter in enumerate(request.parameter_ids)
        },
        state_index_map={
            index: position for position, index in enumerate(request.state_indices)
        },
        output_index_map={
            index: position for position, index in enumerate(request.output_indices)
        },
        buffer_shapes=buffer_shapes,
    )


def request_native_derivatives(
    native_model: NativeOdeModel,
    request: NativeDerivativeRequest,
) -> NativeDerivativeResult:
    """Validate a derivative request, then execute the supported subset.

    Capability and layout validation happen before any native call.  Forward
    sensitivities run through ``solve_with_sensitivities`` on the model's
    current context and return the integrated state sensitivities
    ``(time, state, parameter)``, flattened C-order; the composed observation
    derivatives stay available through the ordinary sensitivity solve until
    the OUTPUT_DERIVATIVES capability is wired.  Every other derivative
    capability still ends in an explicit unsupported error rather than a
    fabricated zero.
    """
    available = native_model.capabilities
    # ``available`` is a capability bitmask; expand it into the set of set
    # bits so the request's capability set can be compared element-wise.
    available_bits = {
        1 << bit for bit in range(available.bit_length()) if available & (1 << bit)
    }
    unsupported = sorted(request.capabilities - available_bits)
    if unsupported:
        raise NativeDerivativeUnsupportedError(
            "native artifact does not provide requested derivative capabilities: "
            + ", ".join(f"{capability:#x}" for capability in unsupported)
        )

    layout = native_derivative_layout(native_model, request)

    if request.coordinate is not NativeDerivativeCoordinate.PHYSICAL:
        raise NativeDerivativeUnsupportedError(
            "sampler-coordinate derivative requests are not implemented; the "
            "native artifact differentiates physical parameters only"
        )

    supported = request.capabilities & {
        KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES,
    }
    if KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES in supported:
        solution = native_model.solve_with_sensitivities(request.times)
        state_rows = list(request.state_indices)
        parameter_positions = [
            native_model.sensitivity_parameter_ids.index(parameter)
            for parameter in request.parameter_ids
        ]
        state_sensitivities = solution.state_sensitivities[:, state_rows, :][
            :, :, parameter_positions
        ]
        derivatives = {
            KINEDYM_CAPABILITY_FORWARD_SENSITIVITIES: np.ascontiguousarray(
                state_sensitivities
            )
            .reshape(-1)
            .tolist(),
        }
        values = None
        if request.include_values:
            output_rows = list(request.output_indices)
            values = (
                np.ascontiguousarray(
                    np.stack(
                        [
                            solution.outputs[name]
                            for name in _selected_outputs(native_model, output_rows)
                        ],
                        axis=-1,
                    )
                )
                .reshape(-1)
                .tolist()
            )
        return NativeDerivativeResult(
            request_capabilities=request.capabilities,
            parameter_ids=request.parameter_ids,
            state_indices=request.state_indices,
            output_indices=request.output_indices,
            coordinate=request.coordinate,
            values=values,
            derivatives=derivatives,
            work_counters={
                "sens_rhs_evaluations": native_model.sensitivity_counters()[
                    "sens_rhs_evaluations"
                ]
            },
        )

    raise NativeDerivativeUnsupportedError(
        "validated native derivative requests are not implemented for "
        f"capabilities: {sorted(layout.buffer_shapes)}"
    )


def _selected_outputs(
    native_model: NativeOdeModel, output_rows: list[int]
) -> list[str]:
    return [native_model.output_names[row] for row in output_rows]
