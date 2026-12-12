"""Portable tabular views of numerical results."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kinedym.presentation import format_number, quantity_label

if TYPE_CHECKING:
    from pandas import DataFrame

type TableCell = float | str | None


def result_table(
    names: tuple[str, ...], rows: Iterable[tuple[TableCell, ...]]
) -> ResultTable:
    """Build a table whose units vary by row or do not apply to whole columns."""
    return ResultTable(tuple(ResultColumn(name) for name in names), tuple(rows))


@dataclass(frozen=True, slots=True)
class ResultColumn:
    name: str
    unit: str | None = None

    @property
    def label(self) -> str:
        return quantity_label(self.name, self.unit)


@dataclass(frozen=True, slots=True)
class ResultTable:
    """Ordered columns and rows of full-precision portable scalars."""

    columns: tuple[ResultColumn, ...]
    rows: tuple[tuple[TableCell, ...], ...]

    def to_json(self) -> dict[str, object]:
        """Return the versioned table, including units and raw numbers."""
        return {
            "schema": "kinedym.result-table/v1",
            "columns": [
                {"name": column.name, "unit": column.unit} for column in self.columns
            ],
            "rows": [list(row) for row in self.rows],
        }

    def records(self, *, formatted: bool = False) -> list[dict[str, TableCell]]:
        """Return records with unit-bearing headings and optional float formatting."""
        headings = tuple(column.label for column in self.columns)
        return [
            {
                heading: format_number(value)
                if formatted and isinstance(value, float)
                else value
                for heading, value in zip(headings, row, strict=True)
            }
            for row in self.rows
        ]

    def to_pandas(self) -> DataFrame:
        """Build a pandas DataFrame and attach column units in its attributes."""
        try:
            from pandas import DataFrame
        except ModuleNotFoundError as error:
            if error.name != "pandas":
                raise
            raise ImportError("Install pandas to use to_pandas().") from error

        frame = DataFrame(self.rows, columns=[column.name for column in self.columns])
        frame.attrs["units"] = {
            column.name: column.unit
            for column in self.columns
            if column.unit is not None
        }
        return frame
