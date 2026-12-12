"""Virtual, asynchronously paginated history inside the existing Workbench."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import override

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QPersistentModelIndex,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from kinedym.study_history import (
    HistoryCursor,
    HistoryEntry,
    HistoryKind,
    HistoryOrder,
    HistoryPage,
    HistoryQuery,
    StudyHistoryService,
    history_timestamp,
)
from kinedym.study_models import RunState
from kinedym.study_repository import BOOKMARK_TAG

_ORDER_LABELS = {
    HistoryOrder.NEWEST: "Newest first",
    HistoryOrder.OLDEST: "Oldest first",
    HistoryOrder.NAME: "Name (A to Z)",
}
# Relative ranges are resolved when a page is requested, never stored.
_DATE_RANGES: tuple[tuple[str, timedelta | None], ...] = (
    ("Any time", None),
    ("Last 24 hours", timedelta(days=1)),
    ("Last 7 days", timedelta(days=7)),
    ("Last 30 days", timedelta(days=30)),
    ("Last 365 days", timedelta(days=365)),
)


class HistoryTableModel(QAbstractTableModel):
    def __init__(
        self, parent: QWidget, *, kind: HistoryKind = HistoryKind.RUNS
    ) -> None:
        super().__init__(parent)
        self._kind = kind
        self.entries: tuple[HistoryEntry, ...] = ()

    def replace_entries(self, entries: tuple[HistoryEntry, ...]) -> None:
        self.beginResetModel()
        self.entries = entries
        self.endResetModel()

    @override
    def rowCount(
        self, parent: QModelIndex | QPersistentModelIndex | None = None
    ) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.entries)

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
        if not index.isValid() or not 0 <= index.row() < len(self.entries):
            return None
        entry = self.entries[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return entry.entity_id
        if role == Qt.ItemDataRole.ToolTipRole:
            tags = f"Tags: {', '.join(entry.tags)}\n" if entry.tags else ""
            return (
                f"{entry.name}\n{entry.notes or ''}\n{tags}ID: {entry.entity_id}\n"
                f"SHA-256: {entry.sha256}"
            )
        if role != Qt.ItemDataRole.DisplayRole or not 0 <= index.column() < 5:
            return None
        return (
            f"★ {entry.name}" if BOOKMARK_TAG in entry.tags else entry.name,
            entry.kind_label if entry.state is None else entry.state.value.title(),
            entry.created_at,
            (
                entry.provenance
                if self._kind is HistoryKind.UNIFIED
                else entry.model_id or entry.analysis_name
            ),
            entry.entity_id,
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
        if self._kind is HistoryKind.UNIFIED:
            headers = ("Name", "Kind", "Created (UTC)", "Provenance", "Identifier")
        else:
            headers = (
                "Name",
                "Status",
                "Created (UTC)",
                "Model"
                if self._kind is HistoryKind.MODEL_REVISIONS
                else "Runs (baseline ↔ variant)"
                if self._kind is HistoryKind.COMPARISON_REVISIONS
                else "Analysis",
                "Identifier",
            )
        return headers[section] if 0 <= section < len(headers) else None


class HistoryBrowserWidget(QWidget):
    open_requested = Signal(str)
    comparison_requested = Signal(str, str)
    settings_requested = Signal(str, str)

    def __init__(
        self,
        root: str,
        query: HistoryQuery,
        *,
        analysis_choices: tuple[tuple[str, str], ...] = (),
        tag_choices: tuple[str, ...] = (),
        model_choices: tuple[tuple[str, str], ...] = (),
        seed_choices: tuple[int, ...] = (),
        quantity_choices: tuple[str, ...] = (),
        service: StudyHistoryService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.root = root
        self.query = query
        self.model = HistoryTableModel(self, kind=query.kind)
        self.comparison_entries: tuple[HistoryEntry, ...] = ()
        self._service = service or StudyHistoryService()
        self.page: HistoryPage | None = None
        self._cursor: HistoryCursor | None = None
        self._previous: list[HistoryCursor | None] = []
        self._generation = 0
        self._submitted_generation = 0
        self._pending = False
        self._closed = False
        self._future: Future[HistoryPage] | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="study-history"
        )
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(200)
        self._debounce.timeout.connect(self.refresh)
        layout = QVBoxLayout(self)
        filters = QHBoxLayout()
        self.search = QLineEdit(query.text)
        self.search.setAccessibleName("Search history")
        self.search.setPlaceholderText(
            "Search names, notes, tags or identifiers…"
            if query.kind is HistoryKind.RUNS
            else "Search names, notes, hashes or identifiers…"
            if query.kind is HistoryKind.MODEL_REVISIONS
            else "Search comparison names, notes, Run names or identifiers…"
            if query.kind is HistoryKind.COMPARISON_REVISIONS
            else "Search names, notes, identifiers and provenance…"
            if query.kind is HistoryKind.UNIFIED
            else "Search version labels, notes or identifiers…"
        )
        self.search.setClearButtonEnabled(True)
        filters.addWidget(self.search)
        self.analysis = QComboBox()
        self.analysis.setAccessibleName("Filter history by analysis")
        self.analysis.addItem("All analyses", None)
        for identifier, name in analysis_choices:
            self.analysis.addItem(name, identifier)
        self.analysis.setVisible(
            query.kind is HistoryKind.RUNS and bool(analysis_choices)
        )
        self.analysis.setCurrentIndex(
            max(0, self.analysis.findData(query.configuration_id))
        )
        self._analysis_choices = analysis_choices
        filters.addWidget(self.analysis)
        self.state = QComboBox()
        self.state.setAccessibleName("Filter history by Run status")
        self.state.addItem("All statuses", None)
        for state in RunState:
            self.state.addItem(state.value.title(), state.value)
        self.state.setCurrentIndex(
            max(
                0,
                self.state.findData(None if query.state is None else query.state.value),
            )
        )
        self.state.setVisible(query.kind is HistoryKind.RUNS)
        filters.addWidget(self.state)
        self.snapshots = QCheckBox("Include Run snapshots")
        self.snapshots.setAccessibleName("Include automatic Run model snapshots")
        self.snapshots.setChecked(query.include_run_snapshots)
        self.snapshots.setVisible(query.kind is HistoryKind.MODEL_REVISIONS)
        filters.addWidget(self.snapshots)
        self.tag = QComboBox()
        self.tag.setAccessibleName("Filter history by Run tag")
        self.tag.addItem("All tags", None)
        if BOOKMARK_TAG in tag_choices:
            self.tag.addItem("★ Bookmarked", BOOKMARK_TAG)
        for tag in tag_choices:
            if tag != BOOKMARK_TAG:
                self.tag.addItem(tag, tag)
        self.tag.setCurrentIndex(max(0, self.tag.findData(query.tag)))
        self.tag.setVisible(query.kind is HistoryKind.RUNS and bool(tag_choices))
        filters.addWidget(self.tag)
        runs = query.kind is HistoryKind.RUNS
        self.model_filter = QComboBox()
        self.model_filter.setAccessibleName("Filter history by model")
        self.model_filter.addItem("All models", None)
        for identifier, name in model_choices:
            self.model_filter.addItem(name, identifier)
        self.model_filter.setVisible(runs and bool(model_choices))
        filters.addWidget(self.model_filter)
        self.seed = QComboBox()
        self.seed.setAccessibleName("Filter history by random seed")
        self.seed.addItem("All seeds", None)
        for seed in seed_choices:
            self.seed.addItem(f"Seed {seed}", seed)
        self.seed.setVisible(runs and bool(seed_choices))
        filters.addWidget(self.seed)
        self.quantity = QComboBox()
        self.quantity.setAccessibleName("Filter history by reported quantity")
        self.quantity.addItem("All quantities", None)
        for name in quantity_choices:
            self.quantity.addItem(name, name)
        self.quantity.setVisible(runs and bool(quantity_choices))
        filters.addWidget(self.quantity)
        self.date_range = QComboBox()
        self.date_range.setAccessibleName("Filter history by creation date")
        for label, _span in _DATE_RANGES:
            self.date_range.addItem(label)
        filters.addWidget(self.date_range)
        self.order = QComboBox()
        self.order.setAccessibleName("Sort history")
        for order, label in _ORDER_LABELS.items():
            if order is not HistoryOrder.NAME or query.kind is HistoryKind.RUNS:
                self.order.addItem(label, order.value)
        self.order.setCurrentIndex(max(0, self.order.findData(query.order.value)))
        filters.addWidget(self.order)
        self.refresh_button = QPushButton("Refresh newest")
        self.refresh_button.clicked.connect(self.refresh)
        filters.addWidget(self.refresh_button)
        layout.addLayout(filters)
        self.table = QTableView()
        self.table.setAccessibleName("Paginated history")
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.doubleClicked.connect(self.open_selected)
        selection = self.table.selectionModel()
        if selection is not None:
            selection.selectionChanged.connect(self._update_buttons)
        layout.addWidget(self.table)
        navigation = QHBoxLayout()
        self.previous_button = QPushButton("Previous page")
        self.next_button = QPushButton("Next page")
        self.previous_button.clicked.connect(self.previous_page)
        self.next_button.clicked.connect(self.next_page)
        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.next_button)
        self.summary = QLabel("Loading history…")
        self.summary.setAccessibleName("History page status")
        self.summary.setWordWrap(True)
        navigation.addWidget(self.summary, 1)
        self.open_button = QPushButton(
            "Open Run"
            if query.kind is HistoryKind.RUNS
            else "Open Comparison"
            if query.kind is HistoryKind.COMPARISON_REVISIONS
            else "Open Selected"
            if query.kind is HistoryKind.UNIFIED
            else "Use Version…"
        )
        self.open_button.clicked.connect(self.open_selected)
        navigation.addWidget(self.open_button)
        layout.addLayout(navigation)
        comparison = QHBoxLayout()
        self.comparison_summary = QLabel("Choose a baseline and variant from any page.")
        self.comparison_summary.setAccessibleName("Runs retained for comparison")
        self.comparison_summary.setWordWrap(True)
        comparison.addWidget(self.comparison_summary, 1)
        self.retain_button = QPushButton("Add to comparison")
        self.retain_button.clicked.connect(self.retain_selected)
        comparison.addWidget(self.retain_button)
        self.clear_comparison_button = QPushButton("Clear comparison")
        self.clear_comparison_button.clicked.connect(self.clear_comparison)
        comparison.addWidget(self.clear_comparison_button)
        self.compare_button = QPushButton("Compare retained Runs")
        self.compare_button.clicked.connect(self.compare_retained)
        comparison.addWidget(self.compare_button)
        self.compare_settings_button = QPushButton("Compare settings")
        self.compare_settings_button.setAccessibleName(
            "Compare the retained Runs' captured settings"
        )
        self.compare_settings_button.clicked.connect(self.compare_retained_settings)
        comparison.addWidget(self.compare_settings_button)
        comparison_widget = QWidget()
        comparison_widget.setLayout(comparison)
        comparison_widget.setVisible(query.kind is HistoryKind.RUNS)
        layout.addWidget(comparison_widget)
        self.search.textChanged.connect(self._filter_edited)
        self.analysis.currentIndexChanged.connect(self._filter_edited)
        self.state.currentIndexChanged.connect(self._filter_edited)
        self.snapshots.toggled.connect(self._filter_edited)
        self.tag.currentIndexChanged.connect(self._filter_edited)
        self.model_filter.currentIndexChanged.connect(self._filter_edited)
        self.seed.currentIndexChanged.connect(self._filter_edited)
        self.quantity.currentIndexChanged.connect(self._filter_edited)
        self.date_range.currentIndexChanged.connect(self._filter_edited)
        self.order.currentIndexChanged.connect(self._filter_edited)
        self._request()

    @property
    def selected_entry(self) -> HistoryEntry | None:
        selection = self.table.selectionModel()
        indexes = [] if selection is None else selection.selectedRows()
        if self.page is None or not indexes:
            return None
        row = indexes[0].row()
        return self.model.entries[row] if 0 <= row < len(self.model.entries) else None

    def _filter_edited(self) -> None:
        self._generation += 1
        self._pending = False
        self.page = None
        self.model.replace_entries(())
        self._update_buttons()
        self._debounce.start()

    def refresh(self) -> None:
        self._debounce.stop()
        configuration_id = self.query.configuration_id
        if self._analysis_choices and self.query.kind is HistoryKind.RUNS:
            identifier: object = self.analysis.currentData()
            configuration_id = identifier if isinstance(identifier, str) else None
        state_value: object = self.state.currentData()
        state = RunState(state_value) if isinstance(state_value, str) else None
        tag_value: object = self.tag.currentData()
        model_value: object = self.model_filter.currentData()
        seed_value: object = self.seed.currentData()
        quantity_value: object = self.quantity.currentData()
        order_value: object = self.order.currentData()
        span = _DATE_RANGES[max(0, self.date_range.currentIndex())][1]
        self.query = replace(
            self.query,
            text=self.search.text(),
            configuration_id=configuration_id,
            state=state,
            include_run_snapshots=self.snapshots.isChecked(),
            tag=tag_value if isinstance(tag_value, str) else None,
            model_id=(
                (model_value if isinstance(model_value, str) else None)
                if self.query.kind is HistoryKind.RUNS
                else self.query.model_id
            ),
            seed=(
                seed_value
                if isinstance(seed_value, int) and not isinstance(seed_value, bool)
                else None
            ),
            quantity=quantity_value if isinstance(quantity_value, str) else None,
            order=(
                HistoryOrder(order_value)
                if isinstance(order_value, str)
                else HistoryOrder.NEWEST
            ),
            created_from=(
                None if span is None else history_timestamp(datetime.now(UTC) - span)
            ),
        )
        self._cursor = None
        self._previous.clear()
        self._request()

    def next_page(self) -> None:
        if self.page is None or self.page.next_cursor is None:
            return
        self._previous.append(self._cursor)
        self._cursor = self.page.next_cursor
        self._request()

    def previous_page(self) -> None:
        if self.page is None or not self._previous:
            return
        self._cursor = self._previous.pop()
        self._request()

    def open_selected(self) -> None:
        if not self._closed and (entry := self.selected_entry) is not None:
            self.open_requested.emit(entry.entity_id)

    def retain_selected(self) -> None:
        entry = self.selected_entry
        if entry is not None and self._can_retain(entry):
            self.comparison_entries += (entry,)
            self._show_comparison_entries()
        self._update_buttons()

    def retain_baseline(self, entry: HistoryEntry) -> None:
        if not self._closed and self.query.kind is HistoryKind.RUNS:
            self.comparison_entries = (entry,)
            self._show_comparison_entries()
            self._update_buttons()

    def _show_comparison_entries(self) -> None:
        self.comparison_summary.setText(
            "\n".join(
                f"{role}: {selected.name} · {selected.entity_id}"
                for role, selected in zip(
                    ("Baseline", "Variant"), self.comparison_entries, strict=False
                )
            )
        )

    def _can_retain(self, entry: HistoryEntry | None) -> bool:
        return (
            not self._closed
            and self.query.kind is HistoryKind.RUNS
            and entry is not None
            and entry.state is RunState.COMPLETED
            and len(self.comparison_entries) < 2
            and all(
                previous.entity_id != entry.entity_id
                for previous in self.comparison_entries
            )
        )

    def clear_comparison(self) -> None:
        self.comparison_entries = ()
        self.comparison_summary.setText("Choose a baseline and variant from any page.")
        self._update_buttons()

    def compare_retained(self) -> None:
        if not self._closed and len(self.comparison_entries) == 2:
            self.comparison_requested.emit(
                *(entry.entity_id for entry in self.comparison_entries)
            )

    def compare_retained_settings(self) -> None:
        if not self._closed and len(self.comparison_entries) == 2:
            self.settings_requested.emit(
                *(entry.entity_id for entry in self.comparison_entries)
            )

    def _request(self) -> None:
        if self._closed:
            return
        self._generation += 1
        self.page = None
        self.model.replace_entries(())
        self.summary.setText("Loading history…")
        self._update_buttons()
        if self._future is not None:
            self._pending = True
            return
        self._start()

    def _start(self) -> None:
        self._submitted_generation = self._generation
        self._future = self._executor.submit(
            self._service.load, self.root, self.query, before=self._cursor
        )
        self._poll.start()

    def _observe(self) -> None:
        if self._closed:
            return
        future = self._future
        if future is None or not future.done():
            return
        self._future = None
        self._poll.stop()
        try:
            page = future.result()
        except Exception as error:
            if self._submitted_generation == self._generation:
                self.summary.setText(f"Could not load history: {error}")
        else:
            if self._submitted_generation == self._generation:
                self.page = page
                self.model.replace_entries(page.entries)
                self.summary.setText(
                    f"{len(page.entries)} of {page.total} matches · "
                    f"page {len(self._previous) + 1} · "
                    f"{_ORDER_LABELS[self.query.order].lower()}"
                    + (
                        f" · {page.unknown_facts} Runs not yet indexed are "
                        "excluded from model, seed and quantity filters"
                        if page.unknown_facts
                        else ""
                    )
                )
        self._update_buttons()
        if self._pending:
            self._pending = False
            self._start()

    def _update_buttons(self) -> None:
        self.previous_button.setEnabled(self.page is not None and bool(self._previous))
        self.next_button.setEnabled(
            self.page is not None and self.page.next_cursor is not None
        )
        self.open_button.setEnabled(
            not self._closed and self.selected_entry is not None
        )
        self.retain_button.setEnabled(self._can_retain(self.selected_entry))
        self.clear_comparison_button.setEnabled(bool(self.comparison_entries))
        self.compare_button.setEnabled(len(self.comparison_entries) == 2)
        self.compare_settings_button.setEnabled(len(self.comparison_entries) == 2)

    def close_requests(self) -> None:
        self._closed = True
        self.clear_comparison()
        self._poll.stop()
        self._debounce.stop()
        if self._future is not None:
            self._future.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)


class HistorySelectionDialog(QDialog):
    def __init__(self, root: str, query: HistoryQuery, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Browse Model Versions"
            if query.kind is HistoryKind.MODEL_REVISIONS
            else "Open Saved Comparison"
            if query.kind is HistoryKind.COMPARISON_REVISIONS
            else "Browse Provenance Timeline"
            if query.kind is HistoryKind.UNIFIED
            else "Browse Named Analysis Versions"
        )
        self.resize(950, 520)
        self.selected_entry: HistoryEntry | None = None
        layout = QVBoxLayout(self)
        self.browser = HistoryBrowserWidget(root, query, parent=self)
        self.browser.open_requested.connect(self._choose)
        layout.addWidget(self.browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _choose(self, _identifier: str) -> None:
        self.selected_entry = self.browser.selected_entry
        if self.selected_entry is not None:
            self.accept()

    @override
    def done(self, result: int) -> None:
        self.browser.close_requests()
        super().done(result)
