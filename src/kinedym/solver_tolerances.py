"""Resolve absolute error weights against an immutable native state layout."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from kinedym.units import default_unit_system


@dataclass(frozen=True, slots=True)
class ToleranceQuantity:
    """A positive error-interval magnitude in the authored unit."""

    value: float
    unit: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _positive(self.value))
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("tolerance quantity requires a unit")
        default_unit_system().difference_unit(self.unit)

    def to_json(self) -> dict[str, float | str]:
        return {"value": self.value, "unit": self.unit}


type ToleranceValue = float | ToleranceQuantity
type WireToleranceValue = float | dict[str, float | str]

type AbsoluteTolerance = (
    ToleranceValue
    | Sequence[ToleranceValue]
    | Mapping[str, ToleranceValue]
    | NDArray[np.float64]
)
type SensitivityAbsoluteTolerance = (
    ToleranceValue
    | Sequence[ToleranceValue]
    | Mapping[tuple[str, str], ToleranceValue]
    | NDArray[np.float64]
)


class ToleranceKind(StrEnum):
    SCALAR = "scalar"
    VECTOR = "vector"
    NAMED = "named"


@dataclass(frozen=True, slots=True, eq=False)
class FrozenToleranceMap[K: Hashable](Mapping[K, ToleranceValue]):
    """An owned, immutable mapping that standard spawn pickling can transport."""

    entries: tuple[tuple[K, ToleranceValue], ...]

    def __getitem__(self, key: K) -> ToleranceValue:
        for name, value in self.entries:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[K]:
        return (name for name, _ in self.entries)

    def __len__(self) -> int:
        return len(self.entries)


@dataclass(frozen=True, slots=True)
class ResolvedAbsoluteTolerance:
    """Values are in the corresponding native state units, not output units."""

    kind: ToleranceKind
    state_names: tuple[str, ...]
    state_units: tuple[str | None, ...]
    values: tuple[float, ...]
    scalar: float | None = None
    requested_values: tuple[ToleranceValue, ...] = ()
    requested_scalar: ToleranceValue | None = None

    @property
    def has_quantities(self) -> bool:
        return isinstance(self.requested_scalar, ToleranceQuantity) or any(
            isinstance(value, ToleranceQuantity) for value in self.requested_values
        )

    def effective_json(self) -> dict[str, object]:
        """Numerically equivalent request forms share this canonical identity."""
        return {
            "schema": "kinedym.state-atol/v1",
            "state_names": list(self.state_names),
            "state_units": list(self.state_units),
            "values": list(self.values),
        }

    def to_json(self) -> dict[str, object]:
        requested: (
            WireToleranceValue
            | list[WireToleranceValue]
            | dict[str, WireToleranceValue]
        )
        values = tuple(
            _wire_value(value) for value in (self.requested_values or self.values)
        )
        scalar = (
            self.requested_scalar if self.requested_scalar is not None else self.scalar
        )
        if scalar is not None:
            requested = _wire_value(scalar)
        elif self.kind is ToleranceKind.NAMED:
            requested = dict(zip(self.state_names, values, strict=True))
        else:
            requested = list(values)
        return {
            **self.effective_json(),
            "schema": "kinedym.state-atol/v2"
            if self.has_quantities
            else "kinedym.state-atol/v1",
            "kind": self.kind.value,
            "requested": requested,
        }


def _positive(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError("absolute tolerances must be real numbers, not booleans")
    try:
        converted = float(value)
    except OverflowError as error:
        raise ValueError(
            "absolute tolerances must be positive finite numbers"
        ) from error
    if not math.isfinite(converted) or converted <= 0:
        raise ValueError("absolute tolerances must be positive finite numbers")
    return converted


def _value(value: ToleranceValue) -> ToleranceValue:
    return value if isinstance(value, ToleranceQuantity) else _positive(value)


def _wire_value(value: ToleranceValue) -> WireToleranceValue:
    return value.to_json() if isinstance(value, ToleranceQuantity) else value


def _native_values[K: Hashable](
    values: tuple[ToleranceValue, ...],
    names: tuple[K, ...],
    units: tuple[str | None, ...],
) -> tuple[float, ...]:
    result: list[float] = []
    for value, name, unit in zip(values, names, units, strict=True):
        if not isinstance(value, ToleranceQuantity):
            result.append(value)
            continue
        if unit is None:
            raise ValueError(
                f"tolerance quantity for {name!r} requires recorded native units"
            )
        try:
            scale = default_unit_system().difference_conversion_factor(value.unit, unit)
            # Decimal authored magnitudes and conversion scales avoid an extra
            # binary rounding before the final native-double boundary.
            with localcontext() as context:
                context.prec = 50
                converted = float(Decimal(str(value.value)) * Decimal(str(scale)))
            result.append(_positive(converted))
        except ValueError as error:
            raise ValueError(
                f"invalid tolerance quantity for {name!r}: {error}"
            ) from error
    return tuple(result)


def _native_scalar(
    requested: ToleranceValue | None, values: tuple[float, ...]
) -> float | None:
    if isinstance(requested, float):
        return requested
    if requested is not None and values and len(set(values)) == 1:
        return values[0]
    return None


def resolve_absolute_tolerance(
    requested: AbsoluteTolerance,
    state_names: Sequence[str],
    *,
    state_units: Sequence[str | None] | None = None,
) -> ResolvedAbsoluteTolerance:
    """Validate before native allocation and copy all caller-owned values."""
    names = tuple(state_names)
    if len(set(names)) != len(names):
        raise ValueError("absolute tolerance state names must be unique")
    units = (None,) * len(names) if state_units is None else tuple(state_units)
    if len(units) != len(names):
        raise ValueError("absolute tolerance units must match the state layout")
    kind, authored, scalar = _resolve_values(requested, names)
    values = _native_values(authored, names, units)
    return ResolvedAbsoluteTolerance(
        kind, names, units, values, _native_scalar(scalar, values), authored, scalar
    )


def _resolve_values[K: Hashable](
    requested: ToleranceValue
    | Sequence[ToleranceValue]
    | Mapping[K, ToleranceValue]
    | NDArray[np.float64],
    names: tuple[K, ...],
) -> tuple[ToleranceKind, tuple[ToleranceValue, ...], ToleranceValue | None]:
    if isinstance(requested, Mapping):
        if set(requested) != set(names):
            missing = sorted(set(names) - set(requested), key=repr)
            unknown = sorted(set(requested) - set(names), key=repr)
            raise ValueError(
                f"absolute tolerance names must match the component layout: "
                f"missing={missing!r}, unknown={unknown!r}"
            )
        values = tuple(_value(requested[name]) for name in names)
        return ToleranceKind.NAMED, values, None
    frozen = _scalar_or_vector(requested)
    if isinstance(frozen, (float, ToleranceQuantity)):
        return ToleranceKind.SCALAR, (frozen,) * len(names), frozen
    if len(frozen) != len(names):
        raise ValueError(f"absolute tolerance must have {len(names)} component values")
    return ToleranceKind.VECTOR, frozen, None


def _scalar_or_vector(
    requested: ToleranceValue | Sequence[ToleranceValue] | NDArray[np.float64],
) -> ToleranceValue | tuple[ToleranceValue, ...]:
    if isinstance(requested, ToleranceQuantity):
        return requested
    if isinstance(requested, (int, float)):
        return _positive(requested)
    if isinstance(requested, np.ndarray):
        if requested.ndim > 1 or requested.dtype.kind not in "fiu":
            raise ValueError("absolute tolerance array must contain one real dimension")
        if requested.ndim == 0:
            return _positive(float(requested))
        return tuple(_positive(float(value)) for value in requested)
    if isinstance(requested, Sequence) and not isinstance(requested, (str, bytes)):
        return tuple(_value(value) for value in requested)
    raise ValueError("absolute tolerance must be a scalar, vector or state map")


def freeze_absolute_tolerance(requested: AbsoluteTolerance) -> AbsoluteTolerance:
    """Validate values and own inputs; model-specific names/lengths bind later."""
    if isinstance(requested, Mapping):
        if any(not isinstance(name, str) for name in requested):
            raise ValueError("state tolerance map keys must be state names")
        return FrozenToleranceMap(
            tuple((name, _value(value)) for name, value in sorted(requested.items()))
        )
    return _scalar_or_vector(requested)


def freeze_sensitivity_tolerance(
    requested: SensitivityAbsoluteTolerance,
) -> SensitivityAbsoluteTolerance:
    if isinstance(requested, Mapping):
        if any(
            not isinstance(key, tuple)
            or len(key) != 2
            or not all(isinstance(name, str) for name in key)
            for key in requested
        ):
            raise ValueError(
                "sensitivity tolerance map keys must be (state, parameter) pairs"
            )
        return FrozenToleranceMap(
            tuple((key, _value(value)) for key, value in sorted(requested.items()))
        )
    return _scalar_or_vector(requested)


@dataclass(frozen=True, slots=True)
class ResolvedSensitivityTolerance:
    """Partial dy/dp weights in physical native coordinates, parameter-major."""

    kind: ToleranceKind
    state_names: tuple[str, ...]
    parameter_ids: tuple[str, ...]
    state_units: tuple[str | None, ...]
    parameter_units: tuple[str | None, ...]
    values: tuple[float, ...]
    scalar: float | None = None
    requested_values: tuple[ToleranceValue, ...] = ()
    requested_scalar: ToleranceValue | None = None

    @property
    def has_quantities(self) -> bool:
        return isinstance(self.requested_scalar, ToleranceQuantity) or any(
            isinstance(value, ToleranceQuantity) for value in self.requested_values
        )

    @property
    def coordinates(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (state, parameter)
            for parameter in self.parameter_ids
            for state in self.state_names
        )

    def effective_json(self) -> dict[str, object]:
        return {
            "schema": "kinedym.sensitivity-atol/v1",
            "coordinates": "partial_physical_model_parameters",
            "flattening": "parameter-major-state-minor",
            "component_unit_rule": "state_unit / parameter_unit",
            "state_names": list(self.state_names),
            "parameter_ids": list(self.parameter_ids),
            "state_units": list(self.state_units),
            "parameter_units": list(self.parameter_units),
            "values": list(self.values),
        }

    def to_json(self) -> dict[str, object]:
        requested: (
            WireToleranceValue | list[WireToleranceValue] | list[dict[str, str | float]]
        )
        authored = self.requested_values or self.values
        scalar = (
            self.requested_scalar if self.requested_scalar is not None else self.scalar
        )
        if scalar is not None:
            requested = _wire_value(scalar)
        elif self.kind is ToleranceKind.NAMED:
            named: list[dict[str, str | float]] = []
            for (state, parameter), value in zip(
                self.coordinates, authored, strict=True
            ):
                row: dict[str, str | float] = {"state": state, "parameter": parameter}
                if isinstance(value, ToleranceQuantity):
                    row.update(value.to_json())
                else:
                    row["value"] = value
                named.append(row)
            requested = named
        else:
            requested = [_wire_value(value) for value in authored]
        return {
            **self.effective_json(),
            "schema": "kinedym.sensitivity-atol/v2"
            if self.has_quantities
            else "kinedym.sensitivity-atol/v1",
            "kind": self.kind.value,
            "requested": requested,
        }


def resolve_sensitivity_tolerance(
    requested: SensitivityAbsoluteTolerance,
    state_names: Sequence[str],
    parameter_ids: Sequence[str],
    *,
    state_units: Sequence[str | None],
    parameter_units: Sequence[str | None],
) -> ResolvedSensitivityTolerance:
    """Resolve complete (state, parameter) maps or flat parameter-major vectors."""
    states, parameters = tuple(state_names), tuple(parameter_ids)
    state_unit_values, parameter_unit_values = (
        tuple(state_units),
        tuple(parameter_units),
    )
    if len(set(states)) != len(states) or len(set(parameters)) != len(parameters):
        raise ValueError("sensitivity tolerance coordinate names must be unique")
    if len(states) != len(state_unit_values) or len(parameters) != len(
        parameter_unit_values
    ):
        raise ValueError("sensitivity tolerance units must match the coordinate layout")
    coordinates = tuple(
        (state, parameter) for parameter in parameters for state in states
    )
    kind, authored, scalar = _resolve_values(requested, coordinates)
    units: list[str | None] = []
    for index, value in enumerate(authored):
        state_unit = state_unit_values[index % len(states)]
        parameter_unit = parameter_unit_values[index // len(states)]
        if (
            isinstance(value, ToleranceQuantity)
            and state_unit is not None
            and parameter_unit is not None
        ):
            system = default_unit_system()
            units.append(
                f"({system.difference_unit(state_unit)}) / "
                f"({system.difference_unit(parameter_unit)})"
            )
        else:
            units.append(None)
    values = _native_values(authored, coordinates, tuple(units))
    return ResolvedSensitivityTolerance(
        kind,
        states,
        parameters,
        state_unit_values,
        parameter_unit_values,
        values,
        _native_scalar(scalar, values),
        authored,
        scalar,
    )
