"""Read and identify the parameter rows used by a named ensemble."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import MappingProxyType

import numpy as np

from kinedym.diagnostics import InputBindingError, MissingInputError
from kinedym.ir import ModelIR, ParameterColumnIR
from kinedym.result_bundle import sha256_bytes
from kinedym.units import default_unit_system


@dataclass(frozen=True, slots=True)
class EnsembleParameterInput:
    logical_path: str
    sha256: str
    byte_count: int
    row_count: int
    columns: tuple[str, ...]
    parameters: Mapping[str, np.ndarray]
    revision_id: str | None
    bindings: tuple[ParameterColumnIR, ...] = ()

    def to_json(self) -> dict[str, object]:
        return {
            "path": self.logical_path,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "row_count": self.row_count,
            "columns": list(self.columns),
            "revision_id": self.revision_id,
            **(
                {"column_bindings": [binding.to_json() for binding in self.bindings]}
                if self.bindings
                else {}
            ),
        }


def load_ensemble_parameters(
    model: ModelIR,
    logical_path: str,
    path: Path,
    *,
    revision_id: str | None = None,
    bindings: tuple[ParameterColumnIR, ...] = (),
) -> EnsembleParameterInput:
    """Parse and hash the same bytes, without evaluating any model members."""
    try:
        data = path.read_bytes()
    except FileNotFoundError as error:
        raise MissingInputError(
            f"ensemble parameter file {logical_path!r} is missing"
        ) from error
    except OSError as error:
        raise InputBindingError(
            f"ensemble parameter file {logical_path!r}: {error}"
        ) from error
    try:
        reader = csv.reader(
            io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True
        )
        header = tuple(next(reader, ()))
        if not header or len(set(header)) != len(header):
            raise ValueError("the header must contain unique column names")
        columns = (
            tuple(binding.parameter for binding in bindings) if bindings else header
        )
        unknown = set(columns) - {parameter.name for parameter in model.parameters}
        if unknown:
            raise ValueError(f"column(s) {sorted(unknown)!r} are not model parameters")
        if len(set(columns)) != len(columns):
            raise ValueError("ensemble column bindings must name unique parameters")
        converters = (
            []
            if bindings
            else [(index, column, 1.0, 0.0) for index, column in enumerate(header)]
        )
        units = default_unit_system()
        for binding in bindings:
            if binding.column not in header:
                raise ValueError(
                    f"column {binding.column!r} for parameter "
                    f"{binding.parameter!r} is missing"
                )
            target_unit = model.units.get(binding.parameter) or "unitless"
            scale, offset = (
                units.conversion_parameters(binding.unit, target_unit)
                if binding.unit is not None
                else (1.0, 0.0)
            )
            converters.append(
                (header.index(binding.column), binding.column, scale, offset)
            )
        rows: list[list[float]] = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"line {reader.line_num} must have {len(header)} values"
                )
            values_for_row: list[float] = []
            for index, column, scale, offset in converters:
                try:
                    value = float(row[index])
                except ValueError as error:
                    raise ValueError(
                        f"line {reader.line_num}, column {column!r}: "
                        f"expected a number, got {row[index]!r}"
                    ) from error
                if scale != 1.0 or offset != 0.0:
                    value = value * scale + offset
                if not isfinite(value):
                    raise ValueError(
                        f"line {reader.line_num}, column {column!r}: "
                        "ensemble parameter values must be finite"
                    )
                values_for_row.append(value)
            rows.append(values_for_row)
        if not rows:
            raise ValueError("the file has no rows")
        values = np.asarray(rows, dtype=float)
    except (ValueError, csv.Error) as error:
        raise InputBindingError(
            f"ensemble parameter file {logical_path!r}: {error}"
        ) from error
    values.setflags(write=False)
    return EnsembleParameterInput(
        logical_path,
        sha256_bytes(data),
        len(data),
        len(rows),
        columns,
        MappingProxyType(
            {name: values[:, index] for index, name in enumerate(columns)}
        ),
        revision_id,
        bindings,
    )
