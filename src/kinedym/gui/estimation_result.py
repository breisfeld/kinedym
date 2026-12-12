"""Shared estimation-result imports and Qt posterior table adapter."""

from __future__ import annotations

from typing import override

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPersistentModelIndex, Qt

from kinedym.estimation_result import (
    EstimationResult,
    EstimationResultService,
    PosteriorColumn,
    parse_estimation_result,
)
from kinedym.presentation import format_number

__all__ = [
    "EstimationResult",
    "EstimationResultService",
    "PosteriorColumn",
    "PosteriorTableModel",
    "parse_estimation_result",
]


class PosteriorTableModel(QAbstractTableModel):
    """Virtual chain/draw table without allocating Qt objects per cell."""

    def __init__(self, result: EstimationResult) -> None:
        super().__init__()
        self.result = result

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return (
            0
            if parent is not None and parent.isValid()
            else self.result.chain_count * self.result.draw_count
        )

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return (
            0
            if parent is not None and parent.isValid()
            else 2 + len(self.result.columns)
        )

    @override
    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | float | int | None:
        if not index.isValid() or role not in {
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.EditRole,
        }:
            return None
        chain, draw = divmod(index.row(), self.result.draw_count)
        if index.column() < 2:
            return chain + 1 if index.column() == 0 else draw + 1
        posterior = self.result.columns[index.column() - 2].values[chain][draw]
        return (
            posterior if role == Qt.ItemDataRole.EditRole else format_number(posterior)
        )

    @override
    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> str | int | None:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Vertical:
            return section + 1
        if section == 0:
            return "chain"
        if section == 1:
            return "draw"
        return self.result.columns[section - 2].name
