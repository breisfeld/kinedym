"""Background loading and a table view for settings-only comparisons."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import override

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import QCheckBox, QLabel, QWidget

from kinedym.gui.workspace_layout import ResultTableView, scrollable_page
from kinedym.settings_comparison import SettingRow, SettingsComparison, SettingStatus

_STATUS_LABELS = {
    SettingStatus.SAME: "Same",
    SettingStatus.CHANGED: "Changed",
    SettingStatus.BASELINE_ONLY: "Only in baseline",
    SettingStatus.VARIANT_ONLY: "Only in variant",
}


class SettingsComparisonJob(QObject):
    """Verify both sources off the GUI thread and deliver the comparison."""

    finished = Signal()

    def __init__(
        self, task: Callable[[], SettingsComparison], tab_key: str, parent: QObject
    ) -> None:
        super().__init__(parent)
        self.tab_key = tab_key
        self.value: SettingsComparison | None = None
        self.error: str | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="settings-comparison"
        )
        self._future: Future[SettingsComparison] = self._executor.submit(task)
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)
        self._poll.start()

    def _observe(self) -> None:
        if not self._future.done():
            return
        self._poll.stop()
        try:
            self.value = self._future.result()
        except Exception as error:
            self.error = str(error)
        self.finished.emit()

    def close(self) -> None:
        self._poll.stop()
        self._future.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)


class SettingsTableModel(QAbstractTableModel):
    def __init__(self, comparison: SettingsComparison, parent: QObject) -> None:
        super().__init__(parent)
        self.comparison = comparison
        self.rows: tuple[SettingRow, ...] = comparison.differences

    def show_unchanged(self, visible: bool) -> None:
        self.beginResetModel()
        self.rows = self.comparison.rows if visible else self.comparison.differences
        self.endResetModel()

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    @override
    def columnCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else 5

    @override
    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> str | None:
        if (
            role not in {Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole}
            or not index.isValid()
            or not 0 <= index.row() < len(self.rows)
            or not 0 <= index.column() < 5
        ):
            return None
        row = self.rows[index.row()]
        return (
            row.section,
            row.name,
            "—" if row.baseline is None else row.baseline,
            "—" if row.variant is None else row.variant,
            _STATUS_LABELS[row.status],
        )[index.column()]

    @override
    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> str | None:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation is Qt.Orientation.Vertical:
            return str(section + 1)
        headers = ("Section", "Setting", "Baseline", "Variant", "Status")
        return headers[section] if 0 <= section < len(headers) else None


class SettingsComparisonWidget(QWidget):
    """Differences first; unchanged settings are available on request."""

    def __init__(self, comparison: SettingsComparison) -> None:
        super().__init__()
        self.comparison = comparison
        differences = len(comparison.differences)
        self.summary = QLabel(
            f"Baseline: {comparison.baseline.label}\n"
            f"Variant: {comparison.variant.label}\n"
            + (
                "The resolved settings are identical."
                if differences == 0
                else f"{differences} of {len(comparison.rows)} settings differ."
            )
            + " Values and units are compared exactly; nothing is converted."
        )
        self.summary.setAccessibleName("Settings comparison summary")
        self.summary.setWordWrap(True)
        self.show_unchanged = QCheckBox("Show unchanged settings")
        self.show_unchanged.setAccessibleName("Show unchanged settings")
        self.model = SettingsTableModel(comparison, self)
        self.table = ResultTableView()
        self.table.setAccessibleName("Settings differences")
        self.table.setModel(self.model)
        self.table.setWordWrap(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.show_unchanged.toggled.connect(self.model.show_unchanged)
        layout = scrollable_page(self, "Settings comparison")
        layout.addWidget(self.summary)
        layout.addWidget(self.show_unchanged)
        layout.addWidget(self.table)
