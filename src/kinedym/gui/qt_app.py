"""PySide6 desktop shell for the Kinedym Workbench."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from difflib import unified_diff
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast, override
from uuid import uuid4

from PySide6.QtCharts import (
    QAreaSeries,
    QBarCategoryAxis,
    QBarSeries,
    QBarSet,
    QCategoryAxis,
    QChart,
    QLineSeries,
    QScatterSeries,
    QValueAxis,
)
from PySide6.QtCore import (
    QByteArray,
    QItemSelectionModel,
    QPoint,
    QSettings,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAccessible,
    QAccessibleAnnouncementEvent,
    QAction,
    QCloseEvent,
    QColor,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPalette,
    QPen,
    QShortcut,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStyle,
    QTabBar,
    QTabWidget,
    QTextBrowser,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kinedym.analysis_editor import AnalysisEditorService
from kinedym.analysis_restore import AnalysisRestorePreview, AnalysisRestoreResult
from kinedym.backends import DEFAULT_SCIPY_SOLVER_OPTIONS
from kinedym.capabilities import (
    ExecutionContract,
    ExecutionSurface,
    execution_contracts,
)
from kinedym.comparison_analysis import Alignment
from kinedym.compiler import compile_source
from kinedym.diagnostics import SuggestedFix
from kinedym.editor_symbols import rename_imported_model
from kinedym.effective_setting import EffectiveSetting
from kinedym.estimation_analysis import (
    ESTIMATION_WORKERS_SETTING,
    EstimationAnalysisConfigurationService,
    EstimationAnalysisPreview,
)
from kinedym.estimation_preflight import EstimationPreflight
from kinedym.estimation_settings_edit import EstimationSettingsEdit
from kinedym.estimation_validation import estimation_chain_count
from kinedym.forward_analysis import (
    REPLICATION_WORKERS,
    DatasetSnapshotService,
    ForwardAnalysisConfigurationService,
)
from kinedym.forward_preflight import ForwardPreflight
from kinedym.forward_settings_edit import (
    FORWARD_SOURCE_SETTINGS,
    forward_settings_source,
)
from kinedym.gui.analysis_autosave import AnalysisDraftAutosave
from kinedym.gui.analysis_restore import AnalysisRestoreDialog, AnalysisRestoreJob
from kinedym.gui.background_task import BackgroundTask
from kinedym.gui.code_editor import CompletingCodeEditor, SourceCodeEditor
from kinedym.gui.comparison_job import (
    ComparisonJob,
    ComparisonPresentation,
    load_comparison,
)
from kinedym.gui.comparison_measures import (
    forward_measures_table,
    scenario_measures_table,
)
from kinedym.gui.effective_settings import (
    EffectiveSettingsView,
    captured_settings,
    forward_settings,
    scenario_settings,
    setting_label,
)
from kinedym.gui.estimation_diagnostic_view import EstimationDiagnosticWidget
from kinedym.gui.estimation_diagnostics import (
    EstimationDiagnosticKind,
    estimation_diagnostic_spec,
)
from kinedym.gui.estimation_result import (
    EstimationResult,
    EstimationResultService,
    PosteriorTableModel,
)
from kinedym.gui.estimation_settings_dialog import EstimationSettingsDialog
from kinedym.gui.example_browser import ExampleLibraryDialog
from kinedym.gui.example_library import install_example
from kinedym.gui.forward_comparison import (
    ForwardComparison,
    ForwardRunComparisonService,
)
from kinedym.gui.forward_result import (
    ForwardResult,
    ForwardResultService,
    ForwardTableModel,
    forward_metric_plot_specs,
)
from kinedym.gui.lazy_plots import LazyPlotTabs
from kinedym.gui.model_autosave import ModelDraftAutosave
from kinedym.gui.model_restore import ModelRestoreDialog, ModelRestoreJob, RestoreChoice
from kinedym.gui.morris_confirmation_view import (
    MorrisConfirmationControls,
    MorrisConfirmationTableModel,
    confirmation_cost_summary,
    confirmation_metric_widget,
    confirmation_summary,
)
from kinedym.gui.plot_decimation import (
    MAX_CHART_POINTS,
    decimate_series,
)
from kinedym.gui.posterior_predictive_result import (
    PosteriorPredictiveResult,
    PosteriorPredictiveResultService,
    PosteriorPredictiveTableModel,
    posterior_predictive_plot_specs,
)
from kinedym.gui.report_composer_widget import ReportComposerWidget
from kinedym.gui.report_export import ReportHtmlExporter
from kinedym.gui.report_pdf_export import ReportPdfExporter
from kinedym.gui.report_specs import ReportBlock, ReportBlockKind, ReportSpecService
from kinedym.gui.result_loading import (
    PreparedForwardPlot,
    PreparedPredictivePlot,
    PreparedScenarioPlot,
    ResultLoader,
    ResultPresentation,
    prepare_forward_plots,
    prepare_predictive_plots,
    prepare_scenario_plots,
)
from kinedym.gui.result_saved_views import ResultSavedViewService
from kinedym.gui.result_view import (
    ScenarioResult,
    ScenarioResultService,
    ScenarioTableModel,
    SeriesKind,
    scenario_plot_specs,
)
from kinedym.gui.run_comparison import RunComparisonService, ScenarioComparison
from kinedym.gui.run_index_job import RunIndexJob
from kinedym.gui.run_tags import RunTagsDialog, toggled_bookmark
from kinedym.gui.saved_comparison_widgets import (
    ComparisonInputHeader,
    ComparisonMetadataDialog,
    ComparisonSaveBar,
    SaveComparisonDialog,
)
from kinedym.gui.saved_comparisons import SavedComparisonService
from kinedym.gui.saved_views import (
    SavedViewKind,
    SavedViewOption,
    SavedViewService,
    SavedViewSource,
    SavedViewSpec,
)
from kinedym.gui.scenario_replay import ScenarioReplayDialog, ScenarioReplayJob
from kinedym.gui.scenario_restore import ScenarioRestoreJob
from kinedym.gui.sensitivity_result import (
    SensitivityIndexTableModel,
    SensitivityInteractionTableModel,
    SensitivityMetric,
    SensitivityPlotSpec,
    SensitivityResult,
    SensitivityResultService,
    interaction_pairs,
    sensitivity_plot_specs,
)
from kinedym.gui.settings_comparison_view import (
    SettingsComparisonJob,
    SettingsComparisonWidget,
)
from kinedym.gui.shortcuts import ShortcutCommand, shortcut_for
from kinedym.gui.study_explorer import (
    AnalysisTemplate,
    CreatedAnalysis,
    DeclaredTask,
    ExplorerNode,
    ExplorerNodeKind,
    StudyExplorerService,
    StudyExplorerSnapshot,
    analysis_mode_label,
    explorer_nodes,
)
from kinedym.gui.study_history import HistoryBrowserWidget, HistorySelectionDialog
from kinedym.gui.worker_protocol import (
    EstimationAnalysisWorkerManager,
    ForwardAnalysisWorkerManager,
    PosteriorPredictiveWorkerManager,
    ScenarioWorkerManager,
    WorkerEvent,
    WorkerEventType,
)
from kinedym.gui.workspace_layout import (
    ResultChartView,
    ResultTableView,
    WorkspaceActions,
    scrollable_page,
)
from kinedym.ir import ForwardNumericalSettingIR, SensitivityMethod
from kinedym.model_editor import DECAY_STARTER, EditorDiagnostic, ModelEditorService
from kinedym.model_library import ModelLibraryService
from kinedym.model_restore import ModelRestorePreview, ModelRestoreResult
from kinedym.morris_confirmation import MorrisPopulationConfirmationRequest
from kinedym.numerical_configuration import (
    declared_numerical_values,
    forward_numerical_options,
    resolved_numerical_values,
)
from kinedym.parser.execution import SCENARIO_INTEGRATION_OPTIONS
from kinedym.posterior_predictive import PosteriorPredictiveConfigurationService
from kinedym.posterior_transfer import PosteriorTransferService
from kinedym.presentation import format_number, quantity_label
from kinedym.result_bundle import sha256_bytes
from kinedym.run_detail import IntegrityState, RunDetail, RunDetailService
from kinedym.run_facts import RunFactsService
from kinedym.scenario_configuration import (
    ScenarioConfigurationService,
    ScenarioPreview,
    resolved_scenario_values,
    scenario_task_name,
)
from kinedym.scenario_replay import ScenarioFork, ScenarioReplayPreview
from kinedym.scenario_restore import (
    ScenarioCheckpoint,
    ScenarioRestorePreview,
    ScenarioRestoreResult,
)
from kinedym.scenario_runtime import (
    DEFAULT_REPORT_POINTS,
    ScenarioValidationError,
    normalize_scenario_times,
)
from kinedym.scenario_settings_edit import (
    named_scenario_source,
    scenario_solver_source,
    variant_scenario_source,
)
from kinedym.settings_comparison import (
    SettingsComparison,
    SettingsComparisonService,
    SettingsSourceKind,
)
from kinedym.sobol_replication import ReplicatedSobolRequest
from kinedym.source import SourceFile, SourcePosition, SourceSpan
from kinedym.source_fixes import apply_fixes
from kinedym.study_archive import (
    STUDY_ARCHIVE_SUFFIX,
    related_studies,
    study_archive_output_path,
    study_import_destination,
    verify_study,
)
from kinedym.study_history import (
    HistoryEntry,
    HistoryKind,
    HistoryQuery,
    StudyHistoryService,
)
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisDraft,
    AnalysisKind,
    AnalysisVersion,
    ComparisonKind,
    ConfigurationValue,
    LibraryModel,
    LibraryVersion,
    ModelRevision,
    ModelUserMetadata,
    RunRecord,
    RunState,
    StudyLifecycleState,
)
from kinedym.study_repository import BOOKMARK_TAG, StudyRepository
from kinedym.study_snapshot import InputRole, SnapshotSource
from kinedym.study_submission import transient_configuration

type SimulationResult = (
    ScenarioResult
    | ForwardResult
    | EstimationResult
    | SensitivityResult
    | PosteriorPredictiveResult
)


#: List-item data role holding a diagnostic's machine-applicable fixes.
_DIAGNOSTIC_FIXES_ROLE = Qt.ItemDataRole.UserRole + 1


def _document_position(document: QTextDocument, position: SourcePosition) -> int:
    """Qt cursor position (UTF-16 units) of a source line and column."""
    block = document.findBlockByNumber(position.line - 1)
    if not block.isValid():
        return document.characterCount() - 1
    prefix = block.text()[: position.column - 1]
    return block.position() + len(prefix.encode("utf-16-le")) // 2


def _select_source_span(editor: QPlainTextEdit, span: SourceSpan) -> None:
    document = editor.document()
    cursor = editor.textCursor()
    cursor.setPosition(_document_position(document, span.start))
    cursor.setPosition(
        _document_position(document, span.end), QTextCursor.MoveMode.KeepAnchor
    )
    if not cursor.hasSelection():
        cursor.movePosition(
            QTextCursor.MoveOperation.NextCharacter, QTextCursor.MoveMode.KeepAnchor
        )
    editor.setTextCursor(cursor)


class ModelEditorWidget(CompletingCodeEditor):
    """Text editor state for one immutable base revision."""

    def __init__(
        self, revision_id: str, filename: str, display_name: str, text: str
    ) -> None:
        super().__init__(filename)
        self.revision_id = revision_id
        self.display_name = display_name
        self.study_root: str | None = None
        self.autosave: ModelDraftAutosave | None = None
        self.restore_job: ModelRestoreJob | None = None
        self.component_restore_job: ScenarioRestoreJob | None = None
        self.setPlainText(text)
        self.document().setModified(False)
        self.setAccessibleName(f"Model editor for {display_name}")

    @property
    def restoring(self) -> bool:
        return self.restore_job is not None or self.component_restore_job is not None

    @property
    def is_scratch(self) -> bool:
        return not self.revision_id

    def set_display_name(self, display_name: str) -> None:
        self.display_name = display_name
        self.setAccessibleName(f"Model editor for {display_name}")


class ScenarioEditorWidget(QWidget):
    """Scenario form paired with its exact read-only resolved preview."""

    def __init__(
        self,
        configuration_id: str,
        variant_id: str | None,
        model_name: str,
        simulation_name: str,
        preview: ScenarioPreview,
    ) -> None:
        super().__init__()
        self.setAccessibleName("Analysis settings")
        self.configuration_id = configuration_id
        self.study_root: str | None = None
        self.autosave: AnalysisDraftAutosave | None = None
        self.restore_job: AnalysisRestoreJob | None = None
        self.component_restore_job: ScenarioRestoreJob | None = None
        self.restore_model: ModelEditorWidget | None = None
        self.applying_preview = False
        self.variant_id = variant_id
        self.model_revision_id = preview.configuration.model_revision_id
        self.configuration_generation = preview.configuration_generation
        self._original = {field.name: field.value for field in preview.fields}
        self._solver_baseline: dict[str, str | int | float | bool] = {}
        self.time_unit = preview.preflight.time_unit
        self._scenario_binding: tuple[ConfigurationValue, ...] = ()
        self.simulation_identity = QLabel(f"Analysis: {simulation_name}")
        self.simulation_identity.setAccessibleName("Analysis name")
        self.model_identity = QLabel(f"Model: {model_name}")
        self.model_identity.setWordWrap(True)
        self.simulation_identity.setWordWrap(True)
        self.model_identity.setAccessibleName("Scenario model identity")
        self.model_identity.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self.points = QSpinBox()
        self.points.setRange(2, 10_000_000)
        self.until = QDoubleSpinBox()
        self.until.setRange(0.0, 1e12)
        self.until.setDecimals(6)
        self.until.setSpecialValueText("Not set")
        self.until.setAccessibleName("End time")
        self.until.setSuffix(f" [{preview.preflight.time_unit}]")
        self.until.setToolTip(
            "End time for evenly spaced sampling in a direct simulation."
        )
        self.output_times = QLineEdit()
        self.output_times.setAccessibleName("Output times")
        self.output_times.setPlaceholderText("0, 0.5, 2")
        self.output_times.setToolTip(
            f"Comma-separated times in [{preview.preflight.time_unit}]. "
            "The trajectory includes zero."
        )
        self.time_grid = preview.time_grid
        self.time_grid_diagnostics = preview.time_grid_diagnostics
        self.report_grid_message = QLabel()
        self.report_grid_message.setWordWrap(True)
        self.report_grid_message.setAccessibleName("Effective report grid")
        contracts = execution_contracts()
        self._scipy_contracts = {
            contract.method: contract
            for contract in contracts
            if contract.surface is ExecutionSurface.SCIPY_TRACKED
        }
        self._native_value_contract = next(
            contract
            for contract in contracts
            if contract.surface is ExecutionSurface.NATIVE_VALUE
        )
        self.method = QComboBox()
        self.method.addItems(sorted(self._scipy_contracts))
        self.rtol = QDoubleSpinBox()
        self.atol = QDoubleSpinBox()
        self._authored_atol: str | None = None
        for tolerance in (self.rtol, self.atol):
            tolerance.setDecimals(14)
            tolerance.setRange(1e-15, 1.0)
            tolerance.setSingleStep(1e-7)
        self.max_step = QDoubleSpinBox()
        self.max_step.setDecimals(10)
        self.max_step.setRange(0.0, 1e12)
        self.max_step.setSpecialValueText("adaptive / infinity")
        self.root_event_time_unit = preview.root_event_time_unit
        self.root_step_message = QLabel()
        self.root_step_message.setWordWrap(True)
        self.root_step_message.setAccessibleName("Root-event solver requirements")
        self.fixed_step = QDoubleSpinBox()
        self.fixed_step.setDecimals(10)
        self.fixed_step.setRange(0.0, 1e12)
        self.fixed_step.setSpecialValueText("adaptive")
        self.min_step = QDoubleSpinBox()
        self.min_step.setDecimals(15)
        self.min_step.setRange(0.0, 1e12)
        if self._scipy_contracts["LSODA"].support("min_step").supported:
            self.min_step.setSpecialValueText("automatic")
        else:
            self.min_step.setSpecialValueText("Unavailable")
            self.min_step.setEnabled(False)
        self.vectorized = QComboBox()
        self.vectorized.addItems(["Off", "On"])
        self.dense_max_steps = QSpinBox()
        self.dense_max_steps.setRange(0, 2_147_483_647)
        self.dense_max_steps.setSpecialValueText("off")
        self.dense_backend = QComboBox()
        self.dense_backend.addItem("SciPy", "scipy")
        self.dense_backend.addItem("Native LSODA", "native-lsoda")
        self.dense_metrics = QComboBox()
        self.dense_metrics.addItems(["Off", "On"])
        self.dense_max_steps.valueChanged.connect(self._update_dense_controls)

        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow("End time", self.until)
        form.addRow("Output points", self.points)
        form.addRow("Output times", self.output_times)
        form.addRow(self.report_grid_message)
        self.solver_summary = QLabel()
        self.solver_summary.setAccessibleName("Effective solver settings")
        self.solver_summary.setWordWrap(True)
        form.addRow("Solver", self.solver_summary)
        form.addRow("Maximum step", self.max_step)
        form.addRow("Fixed step", self.fixed_step)
        form.addRow(self.root_step_message)

        self.advanced_solver_button = QPushButton("Show advanced solver settings")
        self.advanced_solver_button.setCheckable(True)
        advanced = QWidget()
        advanced_form = QFormLayout(advanced)
        advanced_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        advanced_form.addRow("Integrator", self.method)
        advanced_form.addRow("Relative tolerance", self.rtol)
        advanced_form.addRow("Absolute tolerance", self.atol)
        advanced_form.addRow("Minimum step", self.min_step)
        advanced_form.addRow("Vectorized RHS", self.vectorized)
        advanced_form.addRow("Dense step budget", self.dense_max_steps)
        advanced_form.addRow("Dense solver backend", self.dense_backend)
        advanced_form.addRow("Metrics from dense solve", self.dense_metrics)
        advanced.hide()
        self.advanced_solver_button.toggled.connect(advanced.setVisible)
        self.advanced_solver_button.toggled.connect(
            lambda expanded: self.advanced_solver_button.setText(
                "Hide advanced solver settings"
                if expanded
                else "Show advanced solver settings"
            )
        )

        self.effective_settings = EffectiveSettingsView()
        self.difference = QTextBrowser()
        self.difference.setAccessibleName("Variant difference")
        preview_tabs = QTabWidget()
        preview_tabs.addTab(self.effective_settings, "Resolved settings")
        preview_tabs.addTab(self.difference, "Variant diff")

        self.save_button = QPushButton("Save settings")
        self.save_button.setEnabled(variant_id is None)
        self.review_solver_button = QPushButton("Review solver source changes…")
        self.review_solver_button.setToolTip(
            "Write the scenario's solver settings to its DSL declaration."
        )
        self.save_named_scenario_button = QPushButton("Save as named scenario…")
        self.run_button = QPushButton("Run analysis…")
        self.run_button.setAccessibleDescription(
            "Capture the current model and settings in a new Run."
        )
        self.more_button = QPushButton("More…")
        self.more_menu = QMenu(self.more_button)
        self.refresh_action = self.more_menu.addAction("Refresh preview")
        self.reload_action = self.more_menu.addAction("Reload saved settings…")
        self.variant_action = self.more_menu.addAction("Save as variant…")
        self.version_action = self.more_menu.addAction("Save Named Version…")
        self.version_action.setEnabled(variant_id is None)
        self.restore_version_action = self.more_menu.addAction("Restore Named Version…")
        self.restore_version_action.setEnabled(variant_id is None)
        self.compare_versions_action = self.more_menu.addAction(
            "Compare Named Versions…"
        )
        self.compare_versions_action.setEnabled(variant_id is None)
        self.restore_run_action = self.more_menu.addAction(
            "Restore Selected Run Settings…"
        )
        self.restore_run_action.setEnabled(variant_id is None)
        self.include_model_action = self.more_menu.addAction(
            "Include model source when restoring"
        )
        self.include_model_action.setCheckable(True)
        self.include_model_action.setEnabled(variant_id is None)
        self.reuse_model_action = self.more_menu.addAction(
            "Create another analysis with model…"
        )
        self.more_button.setMenu(self.more_menu)
        buttons = WorkspaceActions()
        self.edit_model_button = QPushButton("Edit model…")
        buttons.addWidget(self.edit_model_button)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.more_button)
        layout = scrollable_page(self, "Scenario settings")
        layout.addWidget(self.simulation_identity)
        layout.addWidget(self.model_identity)
        workflow = QLabel(
            "Edit the model or settings, then run to capture the current inputs. "
            "Open plots and tables from Results in the left-hand pane. "
            "Saving changed inputs moves the previous result to History."
        )
        workflow.setWordWrap(True)
        layout.addWidget(workflow)
        layout.addLayout(form)
        layout.addWidget(self.advanced_solver_button)
        layout.addWidget(advanced)
        layout.addWidget(self.review_solver_button)
        layout.addWidget(self.save_named_scenario_button)
        layout.addWidget(preview_tabs)
        layout.addLayout(buttons)
        self.points.valueChanged.connect(self._update_report_grid_message)
        self.until.valueChanged.connect(self._update_report_grid_message)
        self.output_times.textChanged.connect(self._update_report_grid_message)
        self.max_step.valueChanged.connect(self._update_root_step_requirement)
        self.fixed_step.valueChanged.connect(self._update_root_step_requirement)
        for field in (
            self.rtol,
            self.atol,
            self.min_step,
            self.fixed_step,
            self.dense_max_steps,
        ):
            field.valueChanged.connect(self._update_solver_summary)
        for selector in (
            self.method,
            self.vectorized,
            self.dense_backend,
            self.dense_metrics,
        ):
            selector.currentIndexChanged.connect(self._update_solver_summary)
        self.apply_preview(preview)
        self._update_solver_summary()

    def _update_solver_summary(self) -> None:
        dense_on = self.dense_max_steps.value() > 0
        native = any(
            item.name == "integration" and item.value == "lsoda"
            for item in self._scenario_binding
        ) or (dense_on and self.dense_backend.currentIndex() == 1)
        integrator = "Native LSODA" if native else f"SciPy {self.method.currentText()}"
        if self.fixed_step.value():
            integrator = "Fixed-step Euler"
        summary = [integrator]
        if not self.fixed_step.value():
            atol = self._authored_atol or f"{self.atol.value():g}"
            summary.append(f"rtol {self.rtol.value():g}, atol {atol}")
        if self.min_step.value():
            summary.append(f"minimum step {self.min_step.value():g}")
        if self.vectorized.currentIndex():
            summary.append("vectorized RHS")
        if dense_on:
            summary.append(f"dense budget {self.dense_max_steps.value():,} steps")
            if self.dense_metrics.currentIndex():
                summary.append("declared metrics")
        self.solver_summary.setText(" · ".join(summary))
        contract = (
            self._native_value_contract
            if native
            else self._scipy_contracts.get(self.method.currentText())
        )
        if contract is None:
            return
        for feature, control in (
            ("min_step", self.min_step),
            ("vectorized_rhs", self.vectorized),
            ("reusable_dense_output", self.dense_max_steps),
        ):
            guidance = contract.feature_guidance(feature)
            if self.fixed_step.value():
                guidance = "Choose adaptive integration to use this setting."
            control.setToolTip(guidance)
            control.setAccessibleDescription(guidance)

    @property
    def is_direct(self) -> bool:
        return all(value.name != "task" for value in self._scenario_binding)

    @property
    def explicit_output_times(self) -> str:
        return self.output_times.text() if self.is_direct else ""

    @property
    def needs_end_time(self) -> bool:
        return self.is_direct and not self.explicit_output_times

    def _update_report_grid_message(self) -> None:
        grid = self.time_grid
        self.points.setEnabled(self.needs_end_time)
        self.until.setEnabled(self.needs_end_time)
        self.output_times.setEnabled(self.is_direct)
        time_unit = self.until.suffix().strip(" []")
        if self.explicit_output_times:
            try:
                times = normalize_scenario_times(
                    self.explicit_output_times, time_unit=time_unit
                )
            except ValueError as error:
                message = str(error)
            else:
                message = f"Output times span 0 to {times[-1]:g} [{time_unit}]."
        elif self.is_direct:
            message = (
                f"Output points request {self.points.value():,} samples "
                f"from 0 to {self.until.value():g} [{time_unit}]."
                if self.until.value() > 0
                else "Enter an End time or Output times for the direct simulation."
            )
        elif grid is None:
            message = "\n".join(item.message for item in self.time_grid_diagnostics)
        else:
            count = grid.preview_count()
            interval = f"0 to {grid.last_time:g} [{grid.time_unit}]"
            source = (
                "The metric schedule requests"
                if grid.from_metrics
                else "The scenario schedule requests"
                if grid.from_model_outputs
                else "Scenario reports request"
            )
            message = (
                f"{source} {count:,} points from {interval}."
                if count is not None
                else f"{source} merged sample times from {interval}."
            )
            if grid.reports:
                message += "\n" + ", ".join(
                    f"{report.output}: {report.point_count:,} requested"
                    for report in grid.reports
                )
        self.report_grid_message.setText(message)
        self.run_button.setEnabled(self.run_issue is None)

    @property
    def root_step_issue(self) -> str | None:
        if self.root_event_time_unit is None:
            return None
        if self.fixed_step.value() > 0:
            return "Set Fixed step to adaptive to integrate root events."
        if self.max_step.value() > 0:
            return None
        return (
            f"Enter a finite Maximum step in {self.root_event_time_unit} to resolve "
            "the fastest expected root-event guard variation."
        )

    @property
    def end_time_issue(self) -> str | None:
        if self.needs_end_time and self.until.value() <= 0:
            return "Enter an End time or Output times for the direct simulation."
        return None

    @property
    def output_times_issue(self) -> str | None:
        if self.explicit_output_times:
            try:
                normalize_scenario_times(
                    self.explicit_output_times,
                    time_unit=self.until.suffix().strip(" []"),
                )
            except ValueError as error:
                return str(error)
        return None

    @property
    def run_issue(self) -> str | None:
        return self.output_times_issue or self.end_time_issue or self.root_step_issue

    def _update_root_step_requirement(self) -> None:
        issue = self.root_step_issue
        self.root_step_message.setText(issue or "")
        self.root_step_message.setVisible(issue is not None)
        self.run_button.setEnabled(self.run_issue is None)

    def set_model_name(self, model_name: str) -> None:
        self.model_identity.setText(f"Model: {model_name}")

    def set_simulation_name(self, name: str) -> None:
        self.simulation_identity.setText(f"Analysis: {name}")

    def values(self) -> tuple[ConfigurationValue, ...]:
        maximum: str | float = (
            "infinity" if self.max_step.value() == 0.0 else self.max_step.value()
        )
        fixed: str | float = (
            "adaptive" if self.fixed_step.value() == 0.0 else self.fixed_step.value()
        )
        grid = (
            ConfigurationValue("points", self.points.value()),
            *(
                (ConfigurationValue("until", self.until.value()),)
                if self.until.value() > 0
                else ()
            ),
        )
        if self.explicit_output_times:
            grid = (ConfigurationValue("times", self.explicit_output_times),)
        return (
            *grid,
            ConfigurationValue("method", self.method.currentText()),
            ConfigurationValue("rtol", self.rtol.value()),
            ConfigurationValue("atol", self._authored_atol or self.atol.value()),
            ConfigurationValue("max_step", maximum),
            ConfigurationValue("fixed_step", fixed),
            *self._scenario_binding,
            *(
                value
                for value in self._optional_solver_values()
                if value.value not in (0, "scipy", False)
            ),
        )

    def _update_dense_controls(self, steps: int) -> None:
        self.dense_backend.setEnabled(steps > 0)
        self.dense_metrics.setEnabled(steps > 0)

    def _dense_values(self) -> tuple[ConfigurationValue, ...]:
        steps = self.dense_max_steps.value()
        return (
            ConfigurationValue("dense_max_steps", steps),
            ConfigurationValue(
                "dense_backend",
                "native-lsoda"
                if steps and self.dense_backend.currentIndex() == 1
                else "scipy",
            ),
            ConfigurationValue(
                "dense_metrics", steps > 0 and self.dense_metrics.currentIndex() == 1
            ),
        )

    def _optional_solver_values(self) -> tuple[ConfigurationValue, ...]:
        return (
            *self._dense_values(),
            ConfigurationValue("min_step", self.min_step.value()),
            ConfigurationValue("vectorized", self.vectorized.currentIndex() == 1),
        )

    def changed_values(self) -> tuple[ConfigurationValue, ...]:
        changes = tuple(
            value
            for value in self.values()
            if self._original.get(value.name) != value.value
        ) + tuple(
            value
            for value in self._optional_solver_values()
            if value.name in self._original and value.value in (0, "scipy", False)
        )
        if self.is_direct:
            return changes
        return (
            *(
                item
                for item in changes
                if item.name not in SCENARIO_INTEGRATION_OPTIONS
            ),
            *self.solver_changes(),
        )

    def _integration_values(self) -> tuple[ConfigurationValue, ...]:
        values = tuple(
            v for v in self.values() if v.name in SCENARIO_INTEGRATION_OPTIONS
        )
        if not self.min_step.value():
            values += (ConfigurationValue("min_step", 0.0),)
        return values

    def solver_changes(self) -> tuple[ConfigurationValue, ...]:
        return tuple(
            value
            for value in self._integration_values()
            if self._solver_baseline.get(value.name) != value.value
        )

    def run_values(self) -> tuple[ConfigurationValue, ...]:
        values = tuple(
            item
            for item in self.values()
            if self.is_direct or item.name not in SCENARIO_INTEGRATION_OPTIONS
        )
        names = {value.name for value in values}
        return (*values, *(v for v in self.changed_values() if v.name not in names))

    def apply_preview(
        self, preview: ScenarioPreview, *, pending: tuple[ConfigurationValue, ...] = ()
    ) -> None:
        self.time_grid = preview.time_grid
        self.time_grid_diagnostics = preview.time_grid_diagnostics
        self.root_event_time_unit = preview.root_event_time_unit
        self.time_unit = preview.preflight.time_unit
        for control in (self.until, self.max_step, self.min_step, self.fixed_step):
            control.setSuffix(f" [{self.time_unit}]")
        self.output_times.setToolTip(
            f"Comma-separated times in [{self.time_unit}]. "
            "The trajectory includes zero."
        )
        self.set_values(
            tuple(
                ConfigurationValue(field.name, field.value, field.unit)
                for field in preview.fields
            )
        )
        overrides = {item.name for item in pending}
        overrides.update(
            field.name for field in preview.fields if field.origin == "run_override"
        )
        self._solver_baseline = {
            **{
                name: value
                for name, value in self._solver_baseline.items()
                if name in overrides
            },
            **{
                value.name: value.value
                for value in self._integration_values()
                if value.name not in overrides
            },
        }
        self.review_solver_button.setVisible(
            not self.is_direct and self.variant_id is None
        )
        self.save_named_scenario_button.setVisible(
            self.is_direct or self.variant_id is not None
        )
        self._update_report_grid_message()
        self._update_root_step_requirement()
        self.effective_settings.show_settings(
            scenario_settings(preview),
            preview.canonical_json,
            sources=preview.sources,
            notice="\n".join(item.message for item in preview.preflight.diagnostics),
        )
        lines = [
            f"{item.name}: {item.base_value!r} → {item.resolved_value!r}"
            for item in preview.differences
        ]
        self.difference.setPlainText("\n".join(lines) or "No variant overrides.")

    def set_values(self, values: tuple[ConfigurationValue, ...]) -> None:
        fields = {value.name: value.value for value in values}
        self._scenario_binding = tuple(
            value
            for value in values
            if value.name in {"task", "first_step", "integration", "lband", "uband"}
        )
        self.applying_preview = True
        try:
            self.points.setValue(
                _integer_setting({"points": DEFAULT_REPORT_POINTS, **fields}, "points")
            )
            self.until.setValue(_float_setting({"until": 0.0, **fields}, "until"))
            self.output_times.setText(_text_setting({"times": "", **fields}, "times"))
            self.method.setCurrentText(_text_setting(fields, "method"))
            self.rtol.setValue(_float_setting(fields, "rtol"))
            atol = fields.get("atol")
            self._authored_atol = atol if isinstance(atol, str) else None
            self.atol.setReadOnly(self._authored_atol is not None)
            self.atol.setSpecialValueText(self._authored_atol or "")
            self.atol.setValue(
                self.atol.minimum()
                if self._authored_atol is not None
                else _float_setting(fields, "atol")
            )
            self.max_step.setValue(_optional_step_setting(fields, "max_step"))
            self.fixed_step.setValue(_optional_step_setting(fields, "fixed_step"))
            self.min_step.setValue(
                _float_setting({"min_step": 0.0, **fields}, "min_step")
            )
            self.vectorized.setCurrentIndex(int(fields.get("vectorized") is True))
            self.dense_max_steps.setValue(
                _integer_setting({"dense_max_steps": 0, **fields}, "dense_max_steps")
            )
            self.dense_backend.setCurrentIndex(
                int(fields.get("dense_backend") == "native-lsoda")
            )
            self.dense_metrics.setCurrentIndex(int(fields.get("dense_metrics") is True))
            self._update_dense_controls(self.dense_max_steps.value())
        finally:
            self.applying_preview = False

    def can_represent(self, values: tuple[ConfigurationValue, ...]) -> bool:
        """Check exact display without allowing Qt to clamp historical controls."""
        current = self.values()
        self.set_values(values)
        representable = _same_configuration_values(self.values(), values)
        self.set_values(current)
        return representable

    def accept_saved_preview(
        self, preview: ScenarioPreview, *, update_recovery: bool = True
    ) -> None:
        """Display a persisted preview and reset the unsaved-change baseline."""

        self._original = {field.name: field.value for field in preview.fields}
        self.configuration_generation = preview.configuration_generation
        self.model_revision_id = preview.configuration.model_revision_id
        self.apply_preview(preview)
        self._solver_baseline = {
            item.name: item.value for item in self._integration_values()
        }
        if self.autosave is not None and update_recovery:
            configuration = replace(
                self.autosave.configuration,
                model_revision_id=preview.configuration.model_revision_id,
                values=preview.configuration.values,
            )
            self.autosave.reset_baseline(configuration, preview)


class DeclaredAnalysisWidget(QWidget):
    """Summary and Run action for one model-declared analysis task."""

    confirmation_changed = Signal()

    def __init__(
        self,
        configuration: AnalysisConfiguration,
        model_name: str = "Model",
        configuration_issue: str | None = None,
        *,
        configuration_generation: int | None = None,
        native_tolerance_summary: tuple[str, ...] = (),
        sensitivity_design_summary: tuple[str, ...] = (),
        morris_available: bool = False,
        morris_confirmation: MorrisPopulationConfirmationRequest | None = None,
        numerical_settings: tuple[ConfigurationValue, ...] | None = None,
        numerical_guidance: tuple[str, ...] = (),
        numerical_declarations: tuple[ForwardNumericalSettingIR, ...] = (),
        estimation_worker_limit: int | None = None,
        sobol_replication: ReplicatedSobolRequest | None = None,
    ) -> None:
        super().__init__()
        self.configuration_generation = configuration_generation
        self.configuration_id = configuration.configuration_id
        self.model_revision_id = configuration.model_revision_id
        self.kind = configuration.kind
        self._configuration = configuration
        self._model_name = model_name
        self._configuration_issue = configuration_issue
        self.summary = QTextBrowser()
        self.summary.setAccessibleName("Declared analysis summary")
        self.summary.setMaximumHeight(190)
        self.effective_settings = EffectiveSettingsView()
        task_name = next(
            (
                str(value.value)
                for value in configuration.values
                if value.name == "task"
            ),
            "Model-declared task",
        )
        dataset_count = sum(
            value.name == "dataset_revision_id"
            or value.name.startswith("dataset_revision_id:")
            for value in configuration.values
        )
        dataset_summary = (
            "Required dataset binding is missing"
            if configuration_issue is not None
            and configuration.kind is AnalysisKind.ENSEMBLE
            and dataset_count == 0
            else (
                "No datasets required"
                if dataset_count == 0
                else f"{dataset_count} snapshotted dataset"
                + ("" if dataset_count == 1 else "s")
            )
        )
        self.task_name = task_name
        self._dataset_summary = dataset_summary
        self._sensitivity_design_summary = sensitivity_design_summary
        self._render_summary()
        self.run_button = QPushButton("Run Saved Analysis")
        self.run_button.setAccessibleDescription(
            "Start a new named Run from this saved model-declared analysis."
        )
        self.run_button.setEnabled(configuration_issue is None)
        if configuration_issue is not None:
            self.run_button.setToolTip(configuration_issue)
        self.inspect_inputs_button = QPushButton("Inspect Inputs…", self)
        self.inspect_inputs_button.setVisible(
            self.kind is not AnalysisKind.POSTERIOR_PREDICTIVE
        )
        self.input_preflight = QPlainTextEdit()
        self.input_preflight.setAccessibleName("Analysis input preflight")
        self.input_preflight.setReadOnly(True)
        self.input_preflight.setMaximumHeight(200)
        self.input_preflight.hide()
        self.estimation_solver = ""
        self.estimation_time_unit: str | None = None
        self.edit_settings_button = QPushButton("Edit scientific settings…")
        self.edit_settings_button.setVisible(self.kind is AnalysisKind.ESTIMATION)
        self.edit_settings_button.setEnabled(False)
        self.review_forward_settings_button = QPushButton(
            "Review forward source changes…"
        )
        self.review_forward_settings_button.setVisible(numerical_settings is not None)
        self._numerical_declarations = declared_numerical_values(numerical_declarations)
        self.numerical_edits: dict[str, QLineEdit] = {}
        self._initial_numerical_text: dict[str, str] = {}
        self._forward_contracts: dict[tuple[str, str], ExecutionContract] = {}
        self.numerical_origins: dict[str, QLabel] = {}
        self.numerical_page = QWidget()
        numeric_layout = QFormLayout(self.numerical_page)
        numeric_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        if configuration.kind in {
            AnalysisKind.ENSEMBLE,
            AnalysisKind.MONTE_CARLO,
            AnalysisKind.SENSITIVITY,
        }:
            saved_names = {value.name for value in configuration.values}
            declared_names = {value.name for value in numerical_declarations}
            settings = {
                value.name: value
                for value in (
                    numerical_settings
                    if numerical_settings is not None
                    else resolved_numerical_values(configuration.values)
                )
            }
            for name, default in (
                ("solver.min_step", DEFAULT_SCIPY_SOLVER_OPTIONS.min_step),
                ("solver.vectorized", DEFAULT_SCIPY_SOLVER_OPTIONS.vectorized),
            ):
                settings.setdefault(name, ConfigurationValue(name, default))
            for value in settings.values():
                text = str(value.value)
                edit = QLineEdit(text)
                edit.setAccessibleName(value.name)
                self.numerical_edits[value.name] = edit
                self._initial_numerical_text[value.name] = text
                origin = (
                    "Saved analysis"
                    if value.name in saved_names
                    else "Model declaration"
                    if value.name in declared_names
                    else "Engine default"
                )
                label = QLabel(origin)
                self.numerical_origins[value.name] = label
                edit.textChanged.connect(
                    lambda current, initial=text, saved=origin, target=label: (
                        target.setText(
                            saved if current.strip() == initial else "This Run"
                        )
                    )
                )
                row = QVBoxLayout()
                row.setContentsMargins(0, 0, 0, 0)
                row.addWidget(edit, 1)
                row.addWidget(label)
                numeric_layout.addRow(
                    value.name.replace("solver.", "Solver ")
                    .replace("metric.", "Metric ")
                    .replace("_", " "),
                    row,
                )
            self._forward_contracts = {
                (contract.backend, contract.method): contract
                for contract in execution_contracts()
                if contract.surface
                in {ExecutionSurface.SCIPY_TRACKED, ExecutionSurface.NATIVE_VALUE}
            }
            for name in ("solver.backend", "solver.method", "solver.fixed_step"):
                if name in self.numerical_edits:
                    self.numerical_edits[name].textChanged.connect(
                        self._update_forward_solver_guidance
                    )
            self._update_forward_solver_guidance()
        self._sobol_replication = sobol_replication
        self.scramble_workers: QSpinBox | None = None
        if sobol_replication is not None:
            field = QSpinBox()
            field.setRange(1, 2_147_483_647)
            field.setValue(sobol_replication.workers)
            field.setAccessibleName("Sobol scramble workers")
            field.setToolTip("Maximum concurrent scramble processes for this Run.")
            numeric_layout.addRow("Scramble workers", field)
            self.scramble_workers = field
        self.chain_workers: QSpinBox | None = None
        self._saved_chain_workers = 1
        if estimation_worker_limit is not None:
            workers = next(
                (
                    setting.value
                    for setting in configuration.values
                    if setting.name == ESTIMATION_WORKERS_SETTING
                ),
                1,
            )
            if isinstance(workers, int) and not isinstance(workers, bool):
                self._saved_chain_workers = workers
            field = QSpinBox()
            field.setRange(1, min(estimation_worker_limit, 2_147_483_647))
            field.setValue(self._saved_chain_workers)
            field.setAccessibleName("Estimation chain workers")
            field.setToolTip("Maximum concurrent chain processes for this Run.")
            numeric_layout.addRow("Chain workers", field)
            self.chain_workers = field
        if numerical_guidance:
            guidance = QLabel("\n".join(numerical_guidance))
            guidance.setWordWrap(True)
            numeric_layout.addRow(guidance)
        self.native_tolerances: QPlainTextEdit | None = None
        if native_tolerance_summary:
            display = QPlainTextEdit()
            display.setReadOnly(True)
            display.setAccessibleName("Resolved native tolerances")
            display.setPlainText("\n".join(native_tolerance_summary))
            numeric_layout.addRow("Native component tolerances", display)
            self.native_tolerances = display
        self.numerical_page.setVisible(False)
        self.numerical_button = QPushButton("Show advanced numerical settings")
        self.numerical_button.setCheckable(True)
        self.numerical_button.setVisible(
            bool(self.numerical_edits)
            or self.native_tolerances is not None
            or bool(numerical_guidance)
            or self.chain_workers is not None
            or self.scramble_workers is not None
        )
        self.numerical_button.toggled.connect(self._toggle_numerical_settings)
        self.reuse_model_button = QPushButton("Create Another Analysis with Model…")
        self.reuse_model_button.setAccessibleDescription(
            "Reuse this immutable model in another supported analysis mode."
        )
        if configuration_issue is not None:
            self.reuse_model_button.setText("Create Replacement Analysis…")
        layout = scrollable_page(self, "Declared analysis settings")
        layout.addWidget(self.summary)
        layout.addWidget(self.effective_settings, 1)
        layout.addWidget(self.edit_settings_button)
        self.confirmation_controls = (
            MorrisConfirmationControls(morris_confirmation)
            if morris_available
            else None
        )
        self.confirmation_preview = QLabel(self)
        self.confirmation_preview.setWordWrap(True)
        self.confirmation_preview.setAccessibleName(
            "Current Morris confirmation estimate"
        )
        if self.confirmation_controls is not None:
            layout.addWidget(self.confirmation_controls)
            self.confirmation_controls.changed.connect(self.confirmation_changed.emit)
            layout.addWidget(self.confirmation_preview)
        layout.addWidget(self.numerical_button)
        layout.addWidget(self.numerical_page)
        layout.addWidget(self.review_forward_settings_button)
        layout.addWidget(self.inspect_inputs_button)
        layout.addWidget(self.input_preflight)
        layout.addWidget(self.run_button)
        layout.addWidget(self.reuse_model_button)

    def run_overrides(self) -> tuple[ConfigurationValue, ...]:
        values = self.numerical_overrides()
        if self.confirmation_controls is not None:
            values += self.confirmation_controls.overrides()
        if self.chain_workers is not None:
            workers = self.chain_workers.value()
            if workers != self._saved_chain_workers:
                values += (ConfigurationValue(ESTIMATION_WORKERS_SETTING, workers),)
        if self.scramble_workers is not None and self._sobol_replication is not None:
            workers = self.scramble_workers.value()
            if workers != self._sobol_replication.workers:
                values += (ConfigurationValue(REPLICATION_WORKERS, workers),)
        return values

    def show_estimation_settings(
        self, preview: EstimationAnalysisPreview, *, draft: bool
    ) -> None:
        descriptor = preview.descriptor
        self.estimation_solver = descriptor.solver
        self.estimation_time_unit = next(
            (
                item.unit
                for item in descriptor.effective_settings
                if item.name == "max_step"
            ),
            None,
        )
        workers = preview.workers
        self.effective_settings.show_settings(
            (
                *descriptor.effective_settings,
                EffectiveSetting(
                    "Chain workers",
                    1 if workers is None else workers,
                    "Engine default"
                    if workers is None
                    else "This Run"
                    if workers != self._saved_chain_workers
                    else "Saved analysis",
                ),
                *(
                    EffectiveSetting("Dataset", source.logical_path, "Study binding")
                    for source in preview.sources
                    if source.role is InputRole.DATASET
                ),
            ),
            preview.canonical_json,
            sources=descriptor.setting_sources,
            notice="Model draft settings" if draft else "Saved analysis settings",
        )
        if self.chain_workers is not None:
            self.chain_workers.setMaximum(
                min(
                    estimation_chain_count(dict(descriptor.sampler_options)),
                    2_147_483_647,
                )
            )
        if self.native_tolerances is not None:
            self.native_tolerances.setPlainText(
                "\n".join(descriptor.native_tolerance_summary)
            )
        self.run_button.setText("Run Model Draft" if draft else "Run Saved Analysis")
        self.run_button.setAccessibleDescription(
            "Start a new named Run from the model draft."
            if draft
            else "Start a new named Run from this saved model-declared analysis."
        )
        self.edit_settings_button.setEnabled(True)

    def _update_forward_solver_guidance(self) -> None:
        backend_edit = self.numerical_edits.get("solver.backend")
        method_edit = self.numerical_edits.get("solver.method")
        if backend_edit is None or method_edit is None:
            return
        backend = backend_edit.text().strip()
        route = "native-lsoda" if backend == "lsoda" else backend
        contract = self._forward_contracts.get((route, method_edit.text().strip()))
        fixed_edit = self.numerical_edits.get("solver.fixed_step")
        fixed_step = fixed_edit is not None and fixed_edit.text().strip() != "adaptive"
        for name, feature in (
            ("solver.min_step", "min_step"),
            ("solver.vectorized", "vectorized_rhs"),
        ):
            edit = self.numerical_edits.get(name)
            if edit is None:
                continue
            guidance = "" if contract is None else contract.feature_guidance(feature)
            if fixed_step:
                guidance = "Choose adaptive integration to use this setting."
            edit.setToolTip(guidance)
            edit.setAccessibleDescription(guidance)

    def numerical_overrides(self) -> tuple[ConfigurationValue, ...]:
        if not self.numerical_edits:
            return ()
        values: list[ConfigurationValue] = []
        integer_names = {
            "solver.lband",
            "solver.uband",
            "metric.initial_intervals",
            "metric.max_refinements",
            "metric.max_points",
        }
        for name, edit in self.numerical_edits.items():
            text = edit.text().strip()
            if text == self._initial_numerical_text[name]:
                continue
            value: str | int | float | bool
            if name == "solver.vectorized":
                if text.lower() not in {"true", "false"}:
                    raise ValueError("Vectorized must be true or false.")
                value = text.lower() == "true"
            elif (
                name in {"solver.backend", "solver.method"}
                or text in {"none", "adaptive", "infinity"}
                or (name == "solver.atol" and text.startswith(("[", "{")))
            ):
                value = text
            elif name in integer_names:
                value = int(text)
            else:
                value = float(text)
            values.append(ConfigurationValue(name, value))
        effective = {
            item.name: item
            for item in (
                *self._numerical_declarations,
                *self._configuration.values,
                *values,
            )
        }
        forward_numerical_options(tuple(effective.values()))
        return tuple(values)

    def _toggle_numerical_settings(self, expanded: bool) -> None:
        self.numerical_page.setVisible(expanded)
        self.numerical_button.setText(
            "Hide advanced numerical settings"
            if expanded
            else "Show advanced numerical settings"
        )

    def set_model_name(self, model_name: str) -> None:
        self._model_name = model_name
        self._render_summary()

    def set_analysis_name(self, analysis_name: str) -> None:
        self._configuration = replace(self._configuration, name=analysis_name)
        self._render_summary()

    def _render_summary(self) -> None:
        self.summary.setPlainText(
            f"Analysis: {self._configuration.name}\n"
            f"Kind: {analysis_mode_label(self._configuration.kind)}\n"
            f"Model: {self._model_name} (shared immutable revision)\n"
            f"Declared task: {self.task_name}\n"
            f"Data inputs: {self._dataset_summary}\n\n"
            + (
                "Predictions use the pinned model and posterior source."
                if self.kind is AnalysisKind.POSTERIOR_PREDICTIVE
                else "Scientific settings come from the task declared in the model. "
                "Run captures the matching open editor, including unsaved changes."
            )
            + (
                "\n\nSaved task estimate:\n"
                + "\n".join(self._sensitivity_design_summary)
                if self._sensitivity_design_summary
                else ""
            )
            + (
                ""
                if self._configuration_issue is None
                else f"\n\nCannot run this saved analysis: {self._configuration_issue}"
            )
        )


class DatasetDetailWidget(QWidget):
    """Readable metadata and content preview for one immutable dataset revision."""

    def __init__(
        self,
        name: str,
        source_path: str,
        byte_count: int,
        sha256: str,
        content: bytes,
    ) -> None:
        super().__init__()
        self.summary = QTextBrowser()
        self.summary.setAccessibleName("Dataset snapshot summary")
        self.summary.setPlainText(
            f"Dataset: {name}\n"
            "Snapshot: verified immutable Study input\n"
            f"Size: {byte_count:,} bytes\n"
            f"Stored path: {source_path}\n"
            f"SHA-256: {sha256}"
        )
        self.preview = QPlainTextEdit()
        self.preview.setAccessibleName("Dataset content preview")
        self.preview.setReadOnly(True)
        self.preview.setPlainText(content[:65536].decode("utf-8", errors="replace"))
        if len(content) > 65536:
            self.preview.appendPlainText("\n… preview limited to the first 64 KiB …")
        layout = QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addWidget(self.preview)


class ScenarioResultWidget(QWidget):
    """Virtual table presentation for one verified scenario artifact."""

    def __init__(
        self,
        result: ScenarioResult,
        save_views: Callable[[], None] | None = None,
        *,
        display_name: str = "Simulation",
        prepared: tuple[PreparedScenarioPlot, ...] | None = None,
        deferred: bool = False,
        export_data: Callable[[], None] | None = None,
        compare: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.model = ScenarioTableModel(result)
        self.table = ResultTableView()
        self.model.setParent(self.table)
        self.table.setAccessibleName("Scenario result table")
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.filter = QLineEdit()
        self.filter.setAccessibleName("Filter scenario result rows")
        self.filter.setPlaceholderText("Filter displayed numeric values")
        self.filter.textChanged.connect(self.model.apply_filter)
        provenance = QLabel(f"{display_name} · {result.row_count} rows")
        provenance.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.addWidget(self.filter)
        table_layout.addWidget(self.table)
        self.views = QTabWidget()
        self.plots = ScenarioPlotsWidget(
            result, display_name, prepared=prepared, deferred=deferred
        )
        self.views.addTab(self.plots, "Plots")
        self.views.addTab(table_page, "Table")
        if result.metrics:
            metrics = QTextBrowser()
            metrics.setAccessibleName("Scenario metrics")
            rows = []
            for metric in result.metrics:
                value = (
                    "Unavailable"
                    if metric.value is None
                    else format_number(metric.value)
                )
                quantity = quantity_label(value, metric.unit)
                rows.append(f"{metric.name}\t{quantity}")
            metrics.setPlainText("\n".join(rows))
            self.views.addTab(metrics, "Metrics")
        if result.dense_trajectory is not None:
            self.views.addTab(self._dense_query_page(result), "Dense queries")
        layout = scrollable_page(self, "Scenario results")
        provenance.setWordWrap(True)
        layout.addWidget(provenance)
        self.save_views_button = QPushButton("Save views for report")
        self.save_views_button.setAccessibleName("Save scenario views for report")
        self.save_views_button.setEnabled(save_views is not None)
        if save_views is not None:
            self.save_views_button.clicked.connect(save_views)
        actions = WorkspaceActions()
        actions.addWidget(self.save_views_button)
        if export_data is not None:
            export_button = QPushButton("Export trajectory CSV…")
            export_button.setAccessibleDescription(
                "Export all recorded trajectory rows."
            )
            export_button.clicked.connect(export_data)
            actions.addWidget(export_button)
        if compare is not None:
            compare_button = QPushButton("Compare with…")
            compare_button.setAccessibleDescription(
                "Use this Run as the baseline and choose another Run in history."
            )
            compare_button.clicked.connect(compare)
            actions.addWidget(compare_button)
        layout.addWidget(self.views)
        layout.addLayout(actions)

    @staticmethod
    def _dense_query_page(result: ScenarioResult) -> QWidget:
        trajectory = result.dense_trajectory
        assert trajectory is not None
        page = QWidget()
        layout = QVBoxLayout(page)
        start, stop = trajectory.interval
        interval = ", ".join(map(format_number, (start, stop)))
        summary = QLabel(
            quantity_label(f"Completed interval [{interval}]", result.time_unit)
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)
        controls = QFormLayout()
        controls.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        times = QLineEdit()
        times.setPlaceholderText("Separate times with spaces or commas")
        controls.addRow(f"Query times [{result.time_unit}]", times)
        side = QComboBox()
        side.addItems(["After reset", "Before reset"])
        controls.addRow("At a reset", side)
        if trajectory.reset_times:
            resets = QComboBox()
            resets.addItem("Choose a recorded reset")
            resets.addItems([repr(time) for time in trajectory.reset_times])
            resets.activated.connect(
                lambda index: times.setText(resets.itemText(index)) if index else None
            )
            controls.addRow(f"Recorded resets [{result.time_unit}]", resets)
        layout.addLayout(controls)
        sample = QPushButton("Sample states")
        layout.addWidget(sample)
        output = QTextBrowser()
        output.setAccessibleName("Dense query states")
        layout.addWidget(output)
        units = {
            series.name: series.unit
            for series in result.series
            if series.kind is SeriesKind.STATE
        }
        labels = [
            f"Time [{result.time_unit}]",
            *(
                f"{name} [{units[name]}]" if units.get(name) else name
                for name in trajectory.state_names
            ),
        ]

        def query() -> None:
            try:
                requested = [
                    float(value) for value in times.text().replace(",", " ").split()
                ]
                if not requested:
                    raise ValueError("Enter at least one query time.")
                states = trajectory.sample(
                    requested, side="post" if side.currentIndex() == 0 else "pre"
                )
            except (ValueError, RuntimeError) as error:
                output.setPlainText(str(error))
                return
            output.setPlainText(
                "\n".join(
                    [
                        "\t".join(labels),
                        *(
                            "\t".join(format_number(value) for value in (time, *row))
                            for time, row in zip(requested, states, strict=True)
                        ),
                    ]
                )
            )

        sample.clicked.connect(query)
        times.returnPressed.connect(query)
        return page


class ScenarioPlotsWidget(LazyPlotTabs):
    """Qt Charts adapter for immutable, unit-compatible plot specifications."""

    def __init__(
        self,
        result: ScenarioResult,
        display_name: str = "Simulation",
        *,
        prepared: tuple[PreparedScenarioPlot, ...] | None = None,
        deferred: bool = False,
    ) -> None:
        super().__init__(deferred=deferred)
        self.setAccessibleName("Scenario result plots")
        prepared_plots = (
            prepare_scenario_plots(result) if prepared is None else prepared
        )
        self.specifications = tuple(plot.specification for plot in prepared_plots)
        for plot in prepared_plots:

            def make_plot(plot: PreparedScenarioPlot = plot) -> QWidget:
                specification = plot.specification
                chart = QChart()
                if len(specification.series) > 8:
                    chart.legend().setAlignment(Qt.AlignmentFlag.AlignRight)
                chart.setTitle(
                    f"{specification.title}\n"
                    f"{display_name} · {specification.uncertainty_kind}"
                )
                time_axis = QValueAxis()
                time_axis.setTitleText(quantity_label("Time", specification.time_unit))
                value_axis = QValueAxis()
                quantity = (
                    specification.series[0].name
                    if len(specification.series) == 1
                    else "Value"
                )
                value_axis.setTitleText(
                    quantity_label(
                        quantity, specification.value_unit or "unit not declared"
                    )
                )
                chart.addAxis(time_axis, Qt.AlignmentFlag.AlignBottom)
                chart.addAxis(value_axis, Qt.AlignmentFlag.AlignLeft)
                for index, series_specification in enumerate(specification.series):
                    series = QLineSeries()
                    series.setName(series_specification.name)
                    series.setPen(QPen(QColor.fromHsv((index * 83) % 360, 180, 190), 2))
                    displayed = plot.displayed[index]
                    for time, value in zip(
                        displayed.x,
                        displayed.y,
                        strict=True,
                    ):
                        series.append(time, value)
                    chart.addSeries(series)
                    series.attachAxis(time_axis)
                    series.attachAxis(value_axis)
                _set_axis_range(
                    time_axis, (specification.times[0], specification.times[-1])
                )
                _set_axis_range(value_axis, plot.bounds)
                view = ResultChartView(chart)
                view.setAccessibleName(f"Scenario plot {specification.title}")
                view.setAccessibleDescription(
                    _decimation_description(len(specification.times))
                )
                view.setRenderHint(QPainter.RenderHint.Antialiasing)
                return view

            self.add_plot(plot.specification.title, make_plot)
        if any(specification.series_group for specification in self.specifications):
            strongest = max(
                range(len(self.specifications)),
                key=lambda index: (
                    prepared_plots[index].bounds[1] - prepared_plots[index].bounds[0]
                ),
            )
            self.setCurrentIndex(strongest)


class ForwardResultWidget(QWidget):
    """ECDF plots and virtual table for one verified forward artifact."""

    def __init__(
        self,
        result: ForwardResult,
        save_views: Callable[[], None] | None = None,
        *,
        display_name: str = "Simulation",
        prepared: tuple[PreparedForwardPlot, ...] | None = None,
        deferred: bool = False,
        compare: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.model = ForwardTableModel(result)
        self.table = ResultTableView()
        self.model.setParent(self.table)
        self.table.setAccessibleName("Forward result table")
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.addWidget(self.table)
        self.plots = LazyPlotTabs(deferred=deferred)
        self.plots.setAccessibleName("Forward metric distribution plots")
        prepared_plots = prepare_forward_plots(result) if prepared is None else prepared
        for plot in prepared_plots:

            def make_plot(plot: PreparedForwardPlot = plot) -> QWidget:
                specification = plot.specification
                chart = QChart()
                unit = specification.unit or "unit not declared"
                chart.setTitle(
                    f"{specification.metric}\n{display_name} · empirical distribution"
                )
                series = QLineSeries()
                series.setName("Empirical CDF")
                displayed = plot.displayed
                for value, probability in zip(
                    displayed.x,
                    displayed.y,
                    strict=True,
                ):
                    series.append(value, probability)
                value_axis = QValueAxis()
                value_axis.setTitleText(quantity_label(specification.metric, unit))
                probability_axis = QValueAxis()
                probability_axis.setTitleText("Cumulative probability")
                probability_axis.setRange(0.0, 1.0)
                chart.addAxis(value_axis, Qt.AlignmentFlag.AlignBottom)
                chart.addAxis(probability_axis, Qt.AlignmentFlag.AlignLeft)
                chart.addSeries(series)
                series.attachAxis(value_axis)
                series.attachAxis(probability_axis)
                _set_axis_range(
                    value_axis,
                    (specification.sorted_values[0], specification.sorted_values[-1]),
                )
                view = ResultChartView(chart)
                view.setAccessibleName(f"{specification.metric} empirical distribution")
                view.setAccessibleDescription(
                    _decimation_description(len(specification.sorted_values))
                )
                view.setRenderHint(QPainter.RenderHint.Antialiasing)
                return view

            self.plots.add_plot(plot.specification.metric, make_plot)
        provenance = QLabel(f"{display_name} · {result.row_count} retained members")
        self.views = QTabWidget()
        self.views.addTab(self.plots, "Metric distributions")
        self.views.addTab(table_page, "Retained values")
        layout = scrollable_page(self, "Forward results")
        provenance.setWordWrap(True)
        layout.addWidget(provenance)
        self.save_views_button = QPushButton("Save views for report")
        self.save_views_button.setAccessibleName("Save forward views for report")
        self.save_views_button.setEnabled(save_views is not None)
        if save_views is not None:
            self.save_views_button.clicked.connect(save_views)
        actions = WorkspaceActions()
        actions.addWidget(self.save_views_button)
        if compare is not None:
            compare_button = QPushButton("Compare with…")
            compare_button.setAccessibleDescription(
                "Use this Run as the baseline and choose another Run in history."
            )
            compare_button.clicked.connect(compare)
            actions.addWidget(compare_button)
        layout.addWidget(self.views)
        layout.addLayout(actions)


class EstimationResultWidget(QWidget):
    """Posterior table and ArviZ diagnostics for verified estimation evidence."""

    def __init__(
        self,
        result: EstimationResult,
        save_views: Callable[[], None] | None = None,
        *,
        display_name: str = "Simulation",
        save_diagnostics: Callable[[tuple[str, ...]], None] | None = None,
    ) -> None:
        super().__init__()
        self.model = PosteriorTableModel(result)
        self.table = ResultTableView()
        self.model.setParent(self.table)
        self.table.setAccessibleName("Estimation posterior samples")
        self.table.setModel(self.model)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.addWidget(self.table)
        self.diagnostics = QTabWidget()
        self.diagnostics.setAccessibleName("Estimation posterior diagnostics")
        self._result = result
        self._save_diagnostics = save_diagnostics
        self._save_views = save_views
        self.variable_search = QLineEdit()
        self.variable_search.setAccessibleName("Search posterior variables")
        self.variable_search.setPlaceholderText("Search posterior variables")
        self.variables = QListWidget()
        self.variables.setAccessibleName("Diagnostic posterior variables")
        self.variables.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.variables.setMaximumHeight(130)
        for column in result.columns:
            self.variables.addItem(column.name)
        self.variables.item(0).setSelected(True)
        self._diagnostic_variables: tuple[str, ...] = (result.columns[0].name,)
        self.variable_status = QLabel(
            "Select up to four variables for diagnostics and saved views."
        )
        self.variable_status.setWordWrap(True)
        self.variable_search.textChanged.connect(self._filter_variables)
        self.variables.itemSelectionChanged.connect(self._select_variables)
        self._rebuild_diagnostics()
        provenance = QLabel(
            f"{display_name} · Completed · {result.qualification_label.lower()}"
        )
        provenance.setAccessibleName("Execution and inference qualification")
        provenance.setWordWrap(True)
        provenance.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.views = QTabWidget()
        self.views.addTab(self.diagnostics, "Diagnostics")
        self.views.addTab(table_page, "Posterior draws")
        qualification = QTextBrowser()
        qualification.setAccessibleName("Inference qualification evidence")
        evidence = [
            result.qualification_label,
            f"Exploratory screen: {result.quality_status}",
            *result.quality_warnings,
        ]
        if result.health is not None:
            evidence.extend((f"Health: {result.health.status}", *result.health.reasons))
            evidence.extend(
                f"{name}: {'unavailable' if value is None else format(value, '.8g')}"
                for name, value in result.health.metrics
            )
        else:
            evidence.append("Detailed health evidence is unavailable in this result.")
        for decision in result.precision_checkpoints:
            evidence.append(
                f"{decision.draws_per_chain} draws per chain: "
                f"{'passed' if decision.qualified else 'failed'}"
            )
            evidence.extend(decision.failures)
        qualification.setPlainText("\n".join(evidence))
        self.views.addTab(qualification, "Qualification")
        if result.draw_count < 3:
            self.views.setCurrentWidget(table_page)
        layout = scrollable_page(self, "Estimation results")
        provenance.setWordWrap(True)
        layout.addWidget(provenance)
        layout.addWidget(self.variable_search)
        layout.addWidget(self.variables)
        layout.addWidget(self.variable_status)
        if result.health is not None and result.health.reasons:
            reasons = QLabel(
                "Inference diagnostics: " + "; ".join(result.health.reasons)
            )
            reasons.setWordWrap(True)
            reasons.setAccessibleName("Inference health reasons")
            layout.addWidget(reasons)
        if result.quality_warnings:
            warnings = QLabel("Diagnostics: " + "; ".join(result.quality_warnings))
            warnings.setWordWrap(True)
            warnings.setAccessibleName("Estimation quality warnings")
            layout.addWidget(warnings)
        self.save_views_button = QPushButton("Save views for report")
        self.save_views_button.setAccessibleName("Save estimation views for report")
        self.save_views_button.setEnabled(
            save_views is not None or save_diagnostics is not None
        )
        self.save_views_button.clicked.connect(self._save_selected_views)
        layout.addWidget(self.save_views_button)
        layout.addWidget(self.views)

    @property
    def diagnostic_variables(self) -> tuple[str, ...]:
        return self._diagnostic_variables

    def _filter_variables(self, query: str) -> None:
        for row in range(self.variables.count()):
            item = self.variables.item(row)
            item.setHidden(query.casefold() not in item.text().casefold())

    def _select_variables(self) -> None:
        selected = tuple(item.text() for item in self.variables.selectedItems())
        if not 1 <= len(selected) <= 4:
            self.save_views_button.setEnabled(False)
            self.variable_status.setText(
                "Select between one and four variables; "
                "the previous diagnostic selection is retained."
            )
            return
        self.save_views_button.setEnabled(
            self._save_views is not None or self._save_diagnostics is not None
        )
        self.variable_status.setText("Selected: " + ", ".join(selected))
        if selected != self._diagnostic_variables:
            self._diagnostic_variables = selected
            self._rebuild_diagnostics()

    def _rebuild_diagnostics(self) -> None:
        current = max(self.diagnostics.currentIndex(), 0)
        while self.diagnostics.count():
            page = self.diagnostics.widget(0)
            if isinstance(page, EstimationDiagnosticWidget):
                page.stop_rendering()
            self.diagnostics.removeTab(0)
            if page is not None:
                page.deleteLater()
        if self._result.draw_count < 3:
            self.diagnostics.addTab(
                QLabel(
                    "Too few retained draws for posterior diagnostic plots. "
                    "Increase the sampler effort and rerun to assess inference."
                ),
                "Insufficient draws",
            )
            return
        for kind in EstimationDiagnosticKind:
            specification = estimation_diagnostic_spec(
                self._result, kind, variables=self._diagnostic_variables
            )
            self.diagnostics.addTab(
                EstimationDiagnosticWidget(self._result, specification, deferred=True),
                kind.value.replace("_", " ").title(),
            )
        self.diagnostics.setCurrentIndex(min(current, self.diagnostics.count() - 1))

    def _save_selected_views(self) -> None:
        if self._save_diagnostics is not None:
            self._save_diagnostics(self._diagnostic_variables)
        elif self._save_views is not None:
            self._save_views()


class SensitivityResultWidget(QWidget):
    """Native Qt index plots and virtual table for a sensitivity Run."""

    def __init__(
        self,
        result: SensitivityResult,
        save_views: Callable[[], None] | None = None,
        *,
        display_name: str = "Simulation",
    ) -> None:
        super().__init__()
        self.model: SensitivityIndexTableModel | MorrisConfirmationTableModel
        self.model = (
            MorrisConfirmationTableModel(result)
            if result.confirmation is not None
            else SensitivityIndexTableModel(result)
        )
        self.table = ResultTableView()
        self.model.setParent(self.table)
        self.table.setAccessibleName(
            "Morris screen, population and conditional error"
            if result.confirmation is not None
            else "Sensitivity indices"
        )
        self.table.setModel(self.model)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.addWidget(self.table)
        self.plots = QTabWidget()
        self.plots.setAccessibleName(
            "Morris confirmation plots"
            if result.confirmation is not None
            else "Sensitivity index plots"
        )
        if result.confirmation is not None:
            for metric in result.metrics:
                self.plots.addTab(
                    confirmation_metric_widget(
                        result.confirmation,
                        metric.name,
                        display_name,
                        metric_unit=metric.unit,
                    ),
                    metric.name,
                )
        for specification in (
            () if result.confirmation is not None else sensitivity_plot_specs(result)
        ):
            if (
                result.grouping is not None
                and result.method is SensitivityMethod.MORRIS
            ):
                self.plots.addTab(
                    _grouped_morris_plot(
                        specification, result.confidence_level, display_name
                    ),
                    specification.metric,
                )
                continue
            available = tuple(
                index
                for index in specification.indices
                if index.primary is not None and index.secondary is not None
            )
            if not available:
                self.plots.addTab(
                    QLabel(
                        "Indices unavailable for this metric; see the indices table."
                    ),
                    specification.metric,
                )
                continue
            primary = QBarSet(specification.primary_label)
            primary.append(
                [index.primary for index in available if index.primary is not None]
            )
            secondary = QBarSet(specification.secondary_label)
            secondary.append(
                [index.secondary for index in available if index.secondary is not None]
            )
            series = QBarSeries()
            series.append(primary)
            series.append(secondary)
            chart = QChart()
            chart.addSeries(series)
            chart.setTitle(
                f"{specification.metric}\n{display_name} · {specification.method.value}"
            )
            categories = QBarCategoryAxis()
            categories.append([index.label for index in available])
            values = QValueAxis()
            values.setTitleText(
                "Sensitivity index"
                if specification.method is SensitivityMethod.SOBOL
                else quantity_label("Elementary effect", specification.metric_unit)
            )
            all_values = tuple(
                value
                for index in available
                for value in (index.primary, index.secondary)
                if value is not None
            )
            _set_axis_range(values, (0.0, *all_values))
            chart.addAxis(categories, Qt.AlignmentFlag.AlignBottom)
            chart.addAxis(values, Qt.AlignmentFlag.AlignLeft)
            series.attachAxis(categories)
            series.attachAxis(values)
            view = ResultChartView(chart)
            view.setAccessibleName(f"{specification.metric} sensitivity indices")
            view.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.plots.addTab(view, specification.metric)
        provenance = QLabel(
            f"{display_name} · {result.method.value} · "
            f"{result.sample_count} evaluated rows · "
            f"{result.uncertainty_summary} · "
            f"{result.confidence_level:.1%} pointwise confidence (half-widths)"
        )
        if result.confirmation is not None:
            provenance.setText(
                display_name
                + "\n"
                + "\n".join(confirmation_summary(result.confirmation))
            )
            provenance.setWordWrap(True)
        if result.replication is not None:
            provenance.setText(
                provenance.text() + "\n" + "\n".join(result.replication.summary)
            )
            provenance.setWordWrap(True)
        if result.morris_design is not None:
            provenance.setText(
                provenance.text() + "\n" + "\n".join(result.morris_design.plan.summary)
            )
            provenance.setWordWrap(True)
        if result.sobol_design is not None:
            provenance.setText(
                provenance.text() + "\n" + "\n".join(result.sobol_design.plan.summary)
            )
            provenance.setWordWrap(True)
        if result.grouping is not None and result.confirmation is None:
            provenance.setText(
                provenance.text() + "\n" + "\n".join(result.grouping.summary)
            )
            if result.method is SensitivityMethod.MORRIS:
                provenance.setText(
                    provenance.text()
                    + "\nMorris sigma is unavailable for groups with multiple members."
                )
            provenance.setWordWrap(True)
        self.views = QTabWidget()
        self.views.addTab(
            self.plots,
            "Confirmation plots" if result.confirmation is not None else "Index plots",
        )
        self.views.addTab(
            table_page,
            "Screen / population / error"
            if result.confirmation is not None
            else "Indices",
        )
        self.interaction_model = SensitivityInteractionTableModel(result)
        self.interaction_table = ResultTableView(self)
        self.interaction_model.setParent(self.interaction_table)
        self.interaction_table.setAccessibleName("Sobol pairwise interactions")
        self.interaction_table.setModel(self.interaction_model)
        self.interaction_plots = QTabWidget(self)
        if any(interaction_pairs(metric) is not None for metric in result.metrics):
            for metric in result.metrics:
                if interaction_pairs(metric) is not None:
                    self.interaction_plots.addTab(
                        _sensitivity_interaction_plot(
                            metric, result.confidence_level, display_name
                        ),
                        metric.name,
                    )
            self.views.addTab(self.interaction_plots, "Interaction plots")
            self.views.addTab(self.interaction_table, "Interactions")
        else:
            self.interaction_table.hide()
            self.interaction_plots.hide()
        layout = scrollable_page(self, "Sensitivity results")
        provenance.setWordWrap(True)
        layout.addWidget(provenance)
        self.save_views_button = QPushButton("Save views for report")
        self.save_views_button.setAccessibleName("Save sensitivity views for report")
        self.save_views_button.setEnabled(save_views is not None)
        if save_views is not None:
            self.save_views_button.clicked.connect(save_views)
        layout.addWidget(self.save_views_button)
        layout.addWidget(self.views)


def _grouped_morris_plot(
    specification: SensitivityPlotSpec, confidence_level: float, display_name: str
) -> QWidget:
    chart = QChart()
    chart.setTitle(f"{specification.metric} · Morris group effects\n{display_name}")
    categories = QCategoryAxis()
    categories.setStartValue(-0.5)
    categories.setRange(-0.5, len(specification.indices) - 0.5)
    values = QValueAxis()
    values.setTitleText(
        quantity_label("Group mean absolute effect", specification.metric_unit)
    )
    points = QScatterSeries()
    points.setName(f"Mean absolute effect; {confidence_level:.1%} pointwise intervals")
    chart.addSeries(points)
    chart.addAxis(categories, Qt.AlignmentFlag.AlignBottom)
    chart.addAxis(values, Qt.AlignmentFlag.AlignLeft)
    points.attachAxis(categories)
    points.attachAxis(values)
    bounds = [0.0]
    for position, index in enumerate(specification.indices):
        categories.append(index.label, position + 0.5)
        if index.primary is None:
            continue
        points.append(float(position), index.primary)
        bounds.append(index.primary)
        if index.primary_confidence is None:
            continue
        lower = index.primary - index.primary_confidence
        upper = index.primary + index.primary_confidence
        bounds.extend((lower, upper))
        interval = QLineSeries()
        interval.setColor(points.color())
        interval.append(float(position), lower)
        interval.append(float(position), upper)
        chart.addSeries(interval)
        interval.attachAxis(categories)
        interval.attachAxis(values)
        for marker in chart.legend().markers(interval):
            marker.setVisible(False)
    padding = (max(bounds) - min(bounds)) * 0.05
    _set_axis_range(values, (min(bounds) - padding, max(bounds) + padding))
    view = ResultChartView(chart)
    view.setAccessibleName(
        f"{specification.metric} Morris group effects and pointwise intervals"
    )
    view.setRenderHint(QPainter.RenderHint.Antialiasing)
    return view


def _sensitivity_interaction_plot(
    metric: SensitivityMetric, confidence_level: float, display_name: str
) -> QWidget:
    pairs = interaction_pairs(metric)
    if pairs is None or not pairs:
        unit = "group" if metric.grouped is not None else "parameter"
        return QLabel(f"Second-order requested; no {unit} pairs.")
    if not any(pair.estimate is not None for pair in pairs):
        return QLabel("Second-order indices unavailable for this metric.")
    chart = QChart()
    kind = (
        "group interactions" if metric.grouped is not None else "pairwise interactions"
    )
    chart.setTitle(
        f"{metric.name} · {kind} · "
        f"{confidence_level} pointwise confidence\n{display_name}"
    )
    categories = QCategoryAxis()
    categories.setStartValue(-0.5)
    categories.setRange(-0.5, len(pairs) - 0.5)
    values = QValueAxis()
    values.setTitleText("Second-order Sobol index")
    points = QScatterSeries()
    points.setName("Second order; bars show pointwise intervals")
    chart.addSeries(points)
    bounds = [0.0]
    chart.addAxis(categories, Qt.AlignmentFlag.AlignBottom)
    chart.addAxis(values, Qt.AlignmentFlag.AlignLeft)
    points.attachAxis(categories)
    points.attachAxis(values)
    for position, pair in enumerate(pairs):
        categories.append(f"({pair.label_a}, {pair.label_b})", position + 0.5)
        if pair.estimate is None:
            continue
        points.append(float(position), pair.estimate)
        bounds.append(pair.estimate)
        if pair.confidence_half_width is None:
            continue
        lower = pair.estimate - pair.confidence_half_width
        upper = pair.estimate + pair.confidence_half_width
        bounds.extend((lower, upper))
        interval = QLineSeries()
        interval.setColor(points.color())
        interval.append(float(position), lower)
        interval.append(float(position), upper)
        chart.addSeries(interval)
        interval.attachAxis(categories)
        interval.attachAxis(values)
        for marker in chart.legend().markers(interval):
            marker.setVisible(False)
    padding = (max(bounds) - min(bounds)) * 0.05
    _set_axis_range(values, (min(bounds) - padding, max(bounds) + padding))
    view = ResultChartView(chart)
    view.setAccessibleName(
        f"{metric.name} Sobol pairwise interactions and pointwise intervals"
    )
    view.setRenderHint(QPainter.RenderHint.Antialiasing)
    return view


class PosteriorPredictiveResultWidget(QWidget):
    """Credible bands and virtual draws for a pinned predictive Run."""

    def __init__(
        self,
        result: PosteriorPredictiveResult,
        save_views: Callable[[], None] | None = None,
        *,
        display_name: str = "Simulation",
        prepared: tuple[PreparedPredictivePlot, ...] | None = None,
        deferred: bool = False,
    ) -> None:
        super().__init__()
        self.model = PosteriorPredictiveTableModel(result)
        self.table = ResultTableView()
        self.model.setParent(self.table)
        self.table.setAccessibleName("Posterior predictive latent draws")
        self.table.setModel(self.model)
        table_page = QWidget()
        table_layout = QVBoxLayout(table_page)
        table_layout.addWidget(self.table)
        self.plots = LazyPlotTabs(deferred=deferred)
        self.plots.setAccessibleName("Posterior parameter credible bands")
        prepared_plots = (
            prepare_predictive_plots(result) if prepared is None else prepared
        )
        for plot in prepared_plots:

            def make_plot(plot: PreparedPredictivePlot = plot) -> QWidget:
                specification = plot.specification
                displayed = plot.displayed
                displayed_lower, displayed_median, displayed_upper = displayed.values
                lower = QLineSeries()
                upper = QLineSeries()
                median = QLineSeries()
                median.setName("Posterior median")
                median.setPen(QPen(QColor("#173c55"), 2))
                for time, low, middle, high in zip(
                    displayed.x,
                    displayed_lower,
                    displayed_median,
                    displayed_upper,
                    strict=True,
                ):
                    lower.append(time, low)
                    upper.append(time, high)
                    median.append(time, middle)
                color = QColor("#4c91bd")
                if displayed_lower == displayed_upper:
                    band: QAreaSeries | QLineSeries = upper
                    band.setPen(QPen(color, 2))
                else:
                    band = QAreaSeries()
                    # PySide transfers ownership of the boundaries through the setters.
                    band.setUpperSeries(upper)
                    band.setLowerSeries(lower)
                    color.setAlpha(90)
                    band.setBrush(color)
                band.setName(specification.uncertainty_kind)
                chart = QChart()
                chart.addSeries(band)
                chart.addSeries(median)
                chart.setTitle(
                    f"{specification.output}\n"
                    f"{display_name} · {specification.uncertainty_kind}"
                )
                time_axis = QValueAxis()
                time_axis.setTitleText(quantity_label("Time", specification.time_unit))
                value_axis = QValueAxis()
                value_axis.setTitleText(
                    quantity_label(specification.output, specification.value_unit)
                )
                _set_axis_range(
                    time_axis, (specification.times[0], specification.times[-1])
                )
                _set_axis_range(value_axis, plot.bounds)
                chart.addAxis(time_axis, Qt.AlignmentFlag.AlignBottom)
                chart.addAxis(value_axis, Qt.AlignmentFlag.AlignLeft)
                for series in (band, median):
                    series.attachAxis(time_axis)
                    series.attachAxis(value_axis)
                view = ResultChartView(chart)
                view.setAccessibleName(f"{specification.output} credible band")
                view.setAccessibleDescription(
                    _decimation_description(len(specification.times))
                )
                view.setRenderHint(QPainter.RenderHint.Antialiasing)
                return view

            self.plots.add_plot(plot.specification.output, make_plot)
        provenance = QLabel(f"{display_name} · posterior predictive simulation")
        self.views = QTabWidget()
        self.views.addTab(self.plots, "Credible bands")
        self.views.addTab(table_page, "Latent draws")
        layout = scrollable_page(self, "Posterior predictive results")
        provenance.setWordWrap(True)
        layout.addWidget(provenance)
        self.save_views_button = QPushButton("Save views for report")
        self.save_views_button.setAccessibleName(
            "Save posterior predictive views for report"
        )
        self.save_views_button.setEnabled(save_views is not None)
        if save_views is not None:
            self.save_views_button.clicked.connect(save_views)
        layout.addWidget(self.save_views_button)
        layout.addWidget(self.views)


class ForwardComparisonWidget(QWidget):
    """ECDF overlays for an immutable two-Run forward comparison."""

    def __init__(
        self,
        comparison: ForwardComparison,
        baseline_name: str = "Baseline",
        variant_name: str = "Variant",
    ) -> None:
        super().__init__()
        self.comparison = comparison
        self.save_bar = ComparisonSaveBar()
        warnings = QTextBrowser()
        warnings.setAccessibleName("Forward Run comparison warnings")
        warnings.setPlainText(
            "\n".join(
                f"{warning.code}: {warning.message}" for warning in comparison.warnings
            )
            or "No input differences detected."
        )
        self.plots = QTabWidget()
        self.plots.setAccessibleName("Forward Run comparison plots")
        for metric in comparison.metrics:
            chart = QChart()
            unit = metric.unit or "unit not declared"
            chart.setTitle(
                f"{metric.name}\n"
                f"{baseline_name} compared with {variant_name} · "
                "empirical distributions"
            )
            baseline = QLineSeries()
            baseline.setName(baseline_name)
            baseline.setPen(QPen(QColor("#1c70b9"), 2))
            variant = QLineSeries()
            variant.setName(variant_name)
            variant.setPen(QPen(QColor("#cc7934"), 2))
            displayed_baseline = decimate_series(
                metric.baseline_values, metric.baseline_probabilities
            )
            for value, probability in zip(
                displayed_baseline.x,
                displayed_baseline.y,
                strict=True,
            ):
                baseline.append(value, probability)
            displayed_variant = decimate_series(
                metric.variant_values, metric.variant_probabilities
            )
            for value, probability in zip(
                displayed_variant.x,
                displayed_variant.y,
                strict=True,
            ):
                variant.append(value, probability)
            value_axis = QValueAxis()
            value_axis.setTitleText(quantity_label(metric.name, unit))
            probability_axis = QValueAxis()
            probability_axis.setTitleText("Cumulative probability")
            probability_axis.setRange(0.0, 1.0)
            chart.addAxis(value_axis, Qt.AlignmentFlag.AlignBottom)
            chart.addAxis(probability_axis, Qt.AlignmentFlag.AlignLeft)
            for series in (baseline, variant):
                chart.addSeries(series)
                series.attachAxis(value_axis)
                series.attachAxis(probability_axis)
            _set_axis_range(value_axis, metric.baseline_values + metric.variant_values)
            view = ResultChartView(chart)
            view.setAccessibleName(f"{metric.name} Run comparison")
            view.setAccessibleDescription(
                "Baseline: "
                f"{_decimation_description(len(metric.baseline_values))} "
                "Variant: "
                f"{_decimation_description(len(metric.variant_values))}"
            )
            view.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.plots.addTab(view, metric.name)
        layout = scrollable_page(self, "Distribution comparison")
        layout.addWidget(self.save_bar)
        layout.addWidget(warnings)
        self.measures = forward_measures_table(comparison.metrics)
        layout.addWidget(self.measures)
        layout.addWidget(self.plots)


class ScenarioComparisonWidget(QWidget):
    """Qt Charts presentation of one immutable two-Run comparison."""

    alignment_requested = Signal(str)

    def __init__(
        self,
        comparison: ScenarioComparison,
        baseline_name: str = "Baseline",
        variant_name: str = "Variant",
    ) -> None:
        super().__init__()
        self.comparison = comparison
        self.save_bar = ComparisonSaveBar()
        warnings = QTextBrowser()
        warnings.setAccessibleName("Run comparison warnings")
        warnings.setPlainText(
            "\n".join(
                f"{warning.code}: {warning.message}" for warning in comparison.warnings
            )
            or "No input or grid differences detected."
        )
        self.plots = QTabWidget()
        self.plots.setAccessibleName("Run comparison plots")
        for specification in comparison.series:
            chart = QChart()
            unit = specification.unit or "unit not declared"
            chart.setTitle(
                f"{specification.name}\n"
                f"{baseline_name} compared with {variant_name} · "
                "deterministic trajectories"
            )
            baseline = QLineSeries()
            baseline.setName(baseline_name)
            baseline.setPen(QPen(QColor("#1c70b9"), 2))
            variant = QLineSeries()
            variant.setName(variant_name)
            variant.setPen(QPen(QColor("#cc7934"), 2))
            displayed_baseline = decimate_series(
                specification.baseline_times,
                specification.baseline_values,
            )
            for time, value in zip(
                displayed_baseline.x,
                displayed_baseline.y,
                strict=True,
            ):
                baseline.append(time, value)
            displayed_variant = decimate_series(
                specification.variant_times,
                specification.variant_values,
            )
            for time, value in zip(
                displayed_variant.x,
                displayed_variant.y,
                strict=True,
            ):
                variant.append(time, value)
            time_axis = QValueAxis()
            time_axis.setTitleText(quantity_label("Time", specification.time_unit))
            value_axis = QValueAxis()
            value_axis.setTitleText(quantity_label(specification.name, unit))
            chart.addAxis(time_axis, Qt.AlignmentFlag.AlignBottom)
            chart.addAxis(value_axis, Qt.AlignmentFlag.AlignLeft)
            for series in (baseline, variant):
                chart.addSeries(series)
                series.attachAxis(time_axis)
                series.attachAxis(value_axis)
            _set_axis_range(
                time_axis,
                specification.baseline_times + specification.variant_times,
            )
            _set_axis_range(
                value_axis,
                specification.baseline_values + specification.variant_values,
            )
            view = ResultChartView(chart)
            view.setAccessibleName(f"{specification.name} Run comparison")
            view.setAccessibleDescription(
                "Baseline: "
                f"{_decimation_description(len(specification.baseline_times))} "
                "Variant: "
                f"{_decimation_description(len(specification.variant_times))}"
            )
            view.setRenderHint(QPainter.RenderHint.Antialiasing)
            self.plots.addTab(view, specification.name)
        layout = scrollable_page(self, "Trajectory comparison")
        layout.addWidget(self.save_bar)
        self.alignment = QComboBox()
        self.alignment.setAccessibleName("Comparison time alignment")
        for alignment_value, alignment_label in (
            ("native", "Native time points (no interpolation)"),
            ("linear", "Interpolate variant: linear"),
            ("pchip", "Interpolate variant: PCHIP (shape-preserving)"),
        ):
            self.alignment.addItem(alignment_label, alignment_value)
        self.alignment.setCurrentIndex(
            max(0, self.alignment.findData(comparison.alignment.value))
        )
        self.alignment.setToolTip(
            "Interpolation is opt-in, stays inside the overlapping time range, and "
            "is refused when either model has events or discontinuities"
        )
        self.alignment.activated.connect(
            lambda _index: self.alignment_requested.emit(
                str(self.alignment.currentData())
            )
        )
        layout.addWidget(self.alignment)
        layout.addWidget(warnings)
        self.measures = scenario_measures_table(comparison.series)
        layout.addWidget(self.measures)
        layout.addWidget(self.plots)


class AnalysisCreationDialog(QDialog):
    """Collect and review the inputs for one reusable analysis."""

    def __init__(
        self,
        models: tuple[tuple[ExplorerNode, tuple[AnalysisTemplate, ...]], ...],
        datasets: tuple[ExplorerNode, ...],
        parent: QWidget | None = None,
        *,
        initial_model_revision_id: str | None = None,
        preferred_kind: AnalysisKind = AnalysisKind.SCENARIO,
        declared_task_only: bool = False,
        import_dataset: Callable[[str, AnalysisKind], ExplorerNode | None]
        | None = None,
        create_analysis: Callable[
            [ExplorerNode, AnalysisTemplate | None, str, tuple[str, ...]],
            CreatedAnalysis | None,
        ]
        | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(
            "Review Task Inputs" if declared_task_only else "Create Analysis"
        )
        self.setModal(True)
        self._preferred_kind = preferred_kind
        self._declared_task_only = declared_task_only
        self._models = models
        self._datasets = datasets
        self._import_dataset = import_dataset
        self._create_analysis = create_analysis
        self.created_analysis: CreatedAnalysis | None = None
        self.imported_datasets = False
        self._visible_templates: tuple[AnalysisTemplate, ...] = ()
        self._dataset_selectors: list[QComboBox] = []
        self._dataset_rows: list[QWidget] = []
        self._suggested_name = ""

        introduction = QLabel(
            "Choose one model and how to analyze it. The saved analysis can be "
            "run repeatedly. The model and data are shared by analyses in this Study."
        )
        introduction.setWordWrap(True)
        self.model = QComboBox()
        self.model.setAccessibleName("Analysis model")
        self.model.addItems([item.title for item, _templates in models])
        for index, (item, _templates) in enumerate(models):
            if item.entity_id == initial_model_revision_id:
                self.model.setCurrentIndex(index)
                break
        self.mode = QComboBox()
        self.mode.setAccessibleName("Analysis kind and task")
        self.model.setEnabled(not declared_task_only)
        self.mode.setEnabled(not declared_task_only)
        self.mode_description = QLabel()
        self.mode_description.setWordWrap(True)
        self.mode_description.setAccessibleName("Selected analysis kind explanation")
        self.name = QLineEdit()
        self.name.setAccessibleName("Analysis name")
        self.requirements = QLabel()
        self.requirements.setWordWrap(True)
        self.requirements.setAccessibleName("Analysis data requirements")
        self.shared_bindings = QLabel()
        self.shared_bindings.setTextFormat(Qt.TextFormat.PlainText)
        self.shared_bindings.setWordWrap(True)
        self.shared_bindings.setAccessibleName("Shared dataset bindings")
        self.validation = QLabel()
        self.validation.setAccessibleName("Analysis creation validation")
        self.validation.setWordWrap(True)
        self.form = QFormLayout()
        self.form.addRow("Model", self.model)
        self.form.addRow("Analysis kind and task", self.mode)
        self.form.addRow("What it does", self.mode_description)
        self.form.addRow("Analysis name", self.name)
        self.form.addRow("Data requirements", self.requirements)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.create_button = buttons.addButton(
            "Run task" if declared_task_only else "Create Analysis",
            QDialogButtonBox.ButtonRole.AcceptRole,
        )
        self.create_button.setAccessibleDescription(
            "Save this reusable analysis and open its workspace."
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        self.model.currentIndexChanged.connect(self._update_modes)
        self.mode.currentIndexChanged.connect(self._update_requirements)

        layout = QVBoxLayout(self)
        layout.addWidget(introduction)
        layout.addLayout(self.form)
        layout.addWidget(self.shared_bindings)
        layout.addWidget(self.validation)
        layout.addWidget(buttons)
        self._update_modes()

    @property
    def selected_model(self) -> ExplorerNode:
        return self._models[self.model.currentIndex()][0]

    @property
    def selected_template(self) -> AnalysisTemplate | None:
        index = self.mode.currentIndex()
        if self._declared_task_only:
            return self._visible_templates[index] if index >= 0 else None
        return self._visible_templates[index - 1] if index > 0 else None

    @property
    def analysis_name(self) -> str:
        return self.name.text().strip()

    @property
    def dataset_revision_ids(self) -> tuple[str, ...]:
        identifiers: list[str] = []
        for selector in self._dataset_selectors:
            identifier = selector.currentData()
            if isinstance(identifier, str):
                identifiers.append(identifier)
        return tuple(identifiers)

    def _update_modes(self) -> None:
        self._visible_templates = self._models[self.model.currentIndex()][1]
        labels = [
            f"{analysis_mode_label(template.kind)} — {template.task_name}"
            for template in self._visible_templates
        ]
        preferred_index = (
            0
            if self._preferred_kind is AnalysisKind.SCENARIO
            else next(
                (
                    index
                    for index, template in enumerate(self._visible_templates, 1)
                    if template.kind is self._preferred_kind
                ),
                0,
            )
        )
        previously_blocked = self.mode.blockSignals(True)
        try:
            self.mode.clear()
            if not self._declared_task_only:
                self.mode.addItem("Scenario — model trajectory")
            self.mode.addItems(labels)
            self.mode.setCurrentIndex(
                0 if self._declared_task_only else preferred_index
            )
        finally:
            self.mode.blockSignals(previously_blocked)
        self._update_requirements()

    def _default_name(self) -> str:
        template = self.selected_template
        if template is None:
            return "Baseline scenario"
        return template.task_name

    def _update_requirements(self) -> None:
        use_suggestion = (
            not self.name.text().strip() or self.name.text() == self._suggested_name
        )
        self.validation.clear()
        for row in self._dataset_rows:
            self.form.removeRow(row)
        self._dataset_rows.clear()
        self._dataset_selectors.clear()
        template = self.selected_template
        kind = AnalysisKind.SCENARIO if template is None else template.kind
        self.mode_description.setText(_analysis_mode_description(kind))
        paths = () if template is None else template.required_dataset_paths
        self.requirements.setText(
            "No dataset required for this mode."
            if not paths
            else f"Select {len(paths)} snapshotted data input"
            + ("." if len(paths) == 1 else "s.")
        )
        for path in paths:
            selector = QComboBox()
            selector.setAccessibleName(f"Dataset for {path}")
            for dataset in self._datasets:
                selector.addItem(dataset.title, dataset.entity_id)
            selector.setPlaceholderText("Select a dataset revision")
            selector.setCurrentIndex(-1)
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(selector, 1)
            if self._import_dataset is not None:
                button = QPushButton("Import…")
                button.setAccessibleName(f"Import dataset for {path}")
                button.setAccessibleDescription(
                    "Add an immutable dataset to the Study."
                )
                button.clicked.connect(
                    lambda _checked=False, route=path, combo=selector: (
                        self._import_for_path(route, kind, combo)
                    )
                )
                layout.addWidget(button)
            self.form.addRow(f"Dataset for {path}", row)
            self._dataset_rows.append(row)
            self._dataset_selectors.append(selector)
            selector.currentIndexChanged.connect(self._update_shared_bindings)
        self._update_shared_bindings()
        if use_suggestion:
            self._suggested_name = self._default_name()
            self.name.setText(self._suggested_name)

    def _import_for_path(
        self, path: str, kind: AnalysisKind, selector: QComboBox
    ) -> None:
        if self._import_dataset is None:
            return
        try:
            dataset = self._import_dataset(path, kind)
        except (OSError, RuntimeError, ValueError) as error:
            self.validation.setText(str(error))
            return
        if dataset is None:
            return
        self._datasets += (dataset,)
        self.imported_datasets = True
        for combo in self._dataset_selectors:
            previously_blocked = combo.blockSignals(True)
            index = combo.currentIndex()
            combo.addItem(dataset.title, dataset.entity_id)
            combo.setCurrentIndex(combo.count() - 1 if combo is selector else index)
            combo.blockSignals(previously_blocked)
        self._update_shared_bindings()
        self.validation.clear()

    def _update_shared_bindings(self) -> None:
        template = self.selected_template
        paths = () if template is None else template.required_dataset_paths
        labels: dict[str, str] = {}
        groups: dict[str, list[str]] = {}
        for path, selector in zip(paths, self._dataset_selectors, strict=True):
            identifier = selector.currentData()
            if isinstance(identifier, str):
                labels[identifier] = selector.currentText()
                groups.setdefault(identifier, []).append(path)
        messages = [
            f"The same dataset revision ({labels[identifier]}) supplies "
            + ", ".join(sources)
            for identifier, sources in groups.items()
            if len(sources) > 1
        ]
        self.shared_bindings.setText("\n".join(messages))
        self.shared_bindings.setVisible(bool(messages))

    def _accept_if_valid(self) -> None:
        if not self.analysis_name:
            self.validation.setText("Enter a name for this reusable analysis.")
            self.name.setFocus()
            return
        template = self.selected_template
        if template is not None and len(self.dataset_revision_ids) != len(
            template.required_dataset_paths
        ):
            self.validation.setText("Select a dataset revision for each required file.")
            return
        if self._create_analysis is not None:
            try:
                self.created_analysis = self._create_analysis(
                    self.selected_model,
                    template,
                    self.analysis_name,
                    self.dataset_revision_ids,
                )
            except (OSError, RuntimeError, ValueError) as error:
                self.validation.setText(str(error))
                return
            if self.created_analysis is None:
                return
        self.accept()


def _analysis_mode_description(kind: AnalysisKind) -> str:
    descriptions = {
        AnalysisKind.SCENARIO: (
            "Simulate one configured case and inspect its time-course result."
        ),
        AnalysisKind.ENSEMBLE: (
            "Run the declared task across a snapshotted collection of inputs."
        ),
        AnalysisKind.MONTE_CARLO: (
            "Explore model variability by sampling its declared distributions."
        ),
        AnalysisKind.SENSITIVITY: (
            "Measure which declared inputs most strongly influence model outputs."
        ),
        AnalysisKind.ESTIMATION: (
            "Estimate model parameters from one or more snapshotted datasets."
        ),
        AnalysisKind.POSTERIOR_PREDICTIVE: (
            "Evaluate predictions using evidence from a completed estimation."
        ),
    }
    return descriptions[kind]


class PublishLibraryVersionDialog(QDialog):
    """Publish a model revision as an immutable library version."""

    def __init__(
        self,
        models: tuple[LibraryModel, ...],
        revisions: tuple[ModelRevision, ...],
        metadata: dict[str, ModelUserMetadata | None],
        parent: QWidget | None = None,
        *,
        initial_model_id: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Publish Library Version")
        self.setModal(True)
        self._models = models
        self._revisions = revisions
        self._metadata = metadata

        introduction = QLabel(
            "Choose a library model and a model revision to publish as a new "
            "immutable library version."
        )
        introduction.setWordWrap(True)
        self.model = QComboBox()
        self.model.setAccessibleName("Library model")
        self.model.addItems([item.name for item in models])
        for index, item in enumerate(models):
            if item.model_id == initial_model_id:
                self.model.setCurrentIndex(index)
                break
        self.revision = QComboBox()
        self.revision.setAccessibleName("Model revision")
        self.name = QLineEdit()
        self.name.setAccessibleName("Version name")
        self.notes = QLineEdit()
        self.notes.setAccessibleName("Version notes")
        self.validation = QLabel()
        self.validation.setWordWrap(True)
        self.validation.setAccessibleName("Publish version validation")

        form = QFormLayout()
        form.addRow("Library model", self.model)
        form.addRow("Model revision", self.revision)
        form.addRow("Version name (optional)", self.name)
        form.addRow("Version notes (optional)", self.notes)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.publish_button = buttons.addButton(
            "Publish Version", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        self.model.currentIndexChanged.connect(self._update_revisions)

        layout = QVBoxLayout(self)
        layout.addWidget(introduction)
        layout.addLayout(form)
        layout.addWidget(self.validation)
        layout.addWidget(buttons)
        self._update_revisions()

    @property
    def selected_model(self) -> LibraryModel:
        return self._models[self.model.currentIndex()]

    @property
    def selected_revision(self) -> ModelRevision | None:
        index = self.revision.currentIndex()
        if 0 <= index < len(self._revisions):
            return self._revisions[index]
        return None

    @property
    def version_name(self) -> str | None:
        text = self.name.text().strip()
        return text or None

    @property
    def version_notes(self) -> str | None:
        text = self.notes.text().strip()
        return text or None

    def _update_revisions(self) -> None:
        current_revision = self.selected_revision
        self.revision.clear()
        labels: list[str] = []
        for revision in self._revisions:
            metadata = self._metadata.get(revision.revision_id)
            name = metadata.name if metadata is not None else revision.revision_id[:8]
            labels.append(f"{name} · {revision.created_at}")
        self.revision.addItems(labels)
        if current_revision is not None:
            for index, revision in enumerate(self._revisions):
                if revision.revision_id == current_revision.revision_id:
                    self.revision.setCurrentIndex(index)
                    break

    def _accept_if_valid(self) -> None:
        if self.selected_revision is None:
            self.validation.setText("Select a model revision to publish.")
            self.revision.setFocus()
            return
        self.accept()


class CreateStudyFromLibraryVersionDialog(QDialog):
    """Create a new Study from a published library version."""

    def __init__(
        self,
        versions: tuple[tuple[LibraryModel, LibraryVersion], ...],
        parent: QWidget | None = None,
        *,
        initial_version_id: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Create Study from Library Version")
        self.setModal(True)
        self._versions = versions

        introduction = QLabel(
            "Choose a published library version and a location for the new Study. "
            "The analysis mode is derived from the model source."
        )
        introduction.setWordWrap(True)
        self.version = QComboBox()
        self.version.setAccessibleName("Library version")
        labels = [
            f"{model.name} — {version.name or 'Version'} · {version.published_at}"
            for model, version in versions
        ]
        self.version.addItems(labels)
        for index, (_model, version) in enumerate(versions):
            if version.version_id == initial_version_id:
                self.version.setCurrentIndex(index)
                break
        self.name = QLineEdit()
        self.name.setAccessibleName("New Study name")
        self.analysis_name_edit = QLineEdit()
        self.analysis_name_edit.setAccessibleName("Analysis name")
        self.analysis_name_edit.setPlaceholderText(
            "Defaults to library model name and derived mode"
        )
        self.validation = QLabel()
        self.validation.setWordWrap(True)
        self.validation.setAccessibleName("Create Study validation")

        form = QFormLayout()
        form.addRow("Library version", self.version)
        form.addRow("Study name", self.name)
        form.addRow("Analysis name (optional)", self.analysis_name_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.create_button = buttons.addButton(
            "Create Study", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(introduction)
        layout.addLayout(form)
        layout.addWidget(self.validation)
        layout.addWidget(buttons)

    @property
    def selected_version(self) -> tuple[LibraryModel, LibraryVersion]:
        return self._versions[self.version.currentIndex()]

    @property
    def study_name(self) -> str:
        return self.name.text().strip()

    @property
    def analysis_name(self) -> str | None:
        text = self.analysis_name_edit.text().strip()
        return text or None

    def _accept_if_valid(self) -> None:
        if not self.study_name:
            self.validation.setText("Enter a name for the new Study.")
            self.name.setFocus()
            return
        self.accept()


class RunMetadataDialog(QDialog):
    """Collect a human-readable identity before starting one Run."""

    def __init__(
        self,
        default_name: str,
        parent: QWidget | None = None,
        *,
        default_notes: str | None = None,
        title: str = "Start Run",
        analysis_summary: tuple[str, ...] = (),
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)

        introduction = QLabel(
            "Name this Run so it is easy to recognize in history. "
            "Add optional notes about the scientific purpose."
        )
        introduction.setWordWrap(True)
        self.name = QLineEdit(default_name)
        self.name.setAccessibleName("Run name")
        self.notes = QPlainTextEdit()
        self.notes.setPlainText(default_notes or "")
        self.notes.setAccessibleName("Run notes")
        self.notes.setPlaceholderText(
            "Purpose, assumptions, or observations for this Run…"
        )
        self.validation = QLabel()
        self.validation.setAccessibleName("Run details validation")

        form = QFormLayout()
        form.addRow("Run name", self.name)
        form.addRow("Notes", self.notes)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(introduction)
        if analysis_summary:
            estimate = QLabel("\n".join(analysis_summary))
            estimate.setAccessibleName("Planned Morris confirmation work")
            estimate.setWordWrap(True)
            layout.addWidget(estimate)
        layout.addLayout(form)
        layout.addWidget(self.validation)
        layout.addWidget(buttons)

    @property
    def simulation_name(self) -> str:
        return self.name.text().strip()

    @property
    def simulation_notes(self) -> str | None:
        notes = self.notes.toPlainText().strip()
        return notes or None

    def _accept_if_valid(self) -> None:
        if not self.simulation_name:
            self.validation.setText("Enter a name before starting the Run.")
            self.name.setFocus()
            return
        self.accept()


class ModelMetadataDialog(QDialog):
    """Collect a recognizable name and optional notes for a model revision."""

    def __init__(
        self,
        default_name: str,
        parent: QWidget | None = None,
        *,
        default_notes: str | None = None,
        default_analysis_name: str | None = None,
        title: str = "Name model",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        introduction = QLabel(
            "Use a stable scientific name that will identify this model across "
            "all of its analyses. Notes are optional."
        )
        introduction.setWordWrap(True)
        self.name = QLineEdit(default_name)
        self.name.setAccessibleName("Model name")
        self.notes = QPlainTextEdit(default_notes or "")
        self.notes.setAccessibleName("Model notes")
        self.notes.setPlaceholderText("Purpose, assumptions, or model lineage…")
        self.analysis_name = (
            None if default_analysis_name is None else QLineEdit(default_analysis_name)
        )
        if self.analysis_name is not None:
            self.analysis_name.setAccessibleName("Initial scenario analysis name")
        self.validation = QLabel()
        form = QFormLayout()
        form.addRow("Model name", self.name)
        form.addRow("Notes", self.notes)
        if self.analysis_name is not None:
            form.addRow("Initial scenario analysis", self.analysis_name)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(introduction)
        layout.addLayout(form)
        layout.addWidget(self.validation)
        layout.addWidget(buttons)

    @property
    def model_name(self) -> str:
        return self.name.text().strip()

    @property
    def model_notes(self) -> str | None:
        notes = self.notes.toPlainText().strip()
        return notes or None

    @property
    def initial_analysis_name(self) -> str:
        if self.analysis_name is None:
            return self.model_name
        return self.analysis_name.text().strip()

    def _accept_if_valid(self) -> None:
        if not self.model_name:
            self.validation.setText("Enter a model name.")
            self.name.setFocus()
            return
        if not self.initial_analysis_name:
            self.validation.setText("Enter a name for the initial scenario analysis.")
            if self.analysis_name is not None:
                self.analysis_name.setFocus()
            return
        self.accept()


class WorkbenchPreferencesDialog(QDialog):
    """Small, persistent appearance preferences editor."""

    def __init__(self, font_size: int, theme: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setModal(True)

        self.font_size = QSpinBox()
        self.font_size.setRange(8, 24)
        self.font_size.setSuffix(" pt")
        self.font_size.setValue(font_size)
        self.font_size.setAccessibleDescription(
            "Set the font size used throughout the Workbench."
        )

        self.theme = QComboBox()
        self.theme.addItem("System", "system")
        self.theme.addItem("Light", "light")
        self.theme.addItem("Dark", "dark")
        theme_index = self.theme.findData(theme)
        self.theme.setCurrentIndex(max(0, theme_index))
        self.theme.setAccessibleDescription(
            "Use the operating-system appearance or force a light or dark theme."
        )

        form = QFormLayout()
        form.addRow("Application font size", self.font_size)
        form.addRow("Color theme", self.theme)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    @property
    def selected_theme(self) -> str:
        value = self.theme.currentData()
        return value if isinstance(value, str) else "system"


@dataclass(slots=True)
class _TemporaryStudy:
    directory: TemporaryDirectory[str]
    name: str
    run_id: str | None = None
    kept: bool = False


class WorkbenchWindow(QMainWindow):
    """Initial Study explorer shell; scientific work remains in services."""

    _MAX_RECENT_STUDIES = 10

    def __init__(
        self,
        service: StudyExplorerService | None = None,
        editor_service: ModelEditorService | None = None,
        scenario_service: ScenarioConfigurationService | None = None,
        run_detail_service: RunDetailService | None = None,
        result_service: ScenarioResultService | None = None,
        comparison_service: RunComparisonService | None = None,
        forward_result_service: ForwardResultService | None = None,
        forward_comparison_service: ForwardRunComparisonService | None = None,
        estimation_result_service: EstimationResultService | None = None,
        sensitivity_result_service: SensitivityResultService | None = None,
        posterior_predictive_result_service: (
            PosteriorPredictiveResultService | None
        ) = None,
        result_saved_view_service: ResultSavedViewService | None = None,
        worker_manager: ScenarioWorkerManager | None = None,
        settings: QSettings | None = None,
        analysis_editor_service: AnalysisEditorService | None = None,
        saved_comparison_service: SavedComparisonService | None = None,
    ) -> None:
        super().__init__()
        self._service = service or StudyExplorerService()
        self._library_service = ModelLibraryService(editor_service)
        self._editor_service = editor_service or ModelEditorService()
        self._scenario_service = scenario_service or ScenarioConfigurationService()
        self._analysis_editor_service = (
            analysis_editor_service or AnalysisEditorService()
        )
        self._run_detail_service = run_detail_service or RunDetailService()
        self._result_service = result_service or ScenarioResultService()
        self._comparison_service = comparison_service or RunComparisonService(
            self._run_detail_service, self._result_service
        )
        self._forward_result_service = forward_result_service or ForwardResultService()
        self._estimation_result_service = (
            estimation_result_service or EstimationResultService()
        )
        self._sensitivity_result_service = (
            sensitivity_result_service or SensitivityResultService()
        )
        self._posterior_predictive_result_service = (
            posterior_predictive_result_service or PosteriorPredictiveResultService()
        )
        self._result_saved_view_service = (
            result_saved_view_service or ResultSavedViewService()
        )
        self._forward_comparison_service = (
            forward_comparison_service
            or ForwardRunComparisonService(
                self._run_detail_service, self._forward_result_service
            )
        )
        self._saved_comparison_service = (
            saved_comparison_service
            or SavedComparisonService(
                self._run_detail_service,
                self._comparison_service,
                self._forward_comparison_service,
            )
        )
        self._settings_comparison_service = SettingsComparisonService(
            self._run_detail_service, self._analysis_editor_service
        )
        self._worker_manager = worker_manager or ScenarioWorkerManager()
        self._settings = settings or QSettings("Kinedym", "Workbench")
        application = QApplication.instance()
        if not isinstance(application, QApplication):
            raise RuntimeError("WorkbenchWindow requires a QApplication")
        self._system_palette = QPalette(application.palette())
        self._system_font = QFont(application.font())
        self._snapshot: StudyExplorerSnapshot | None = None
        self._temporary_studies: dict[str, _TemporaryStudy] = {}
        self._active_run_name: str | None = None
        self._explorer_expansion: dict[tuple[str, str, str], bool] = {}
        self._rendered_explorer_query = ""
        self._running_scenario_id: str | None = None
        self._running_scenario_variant_id: str | None = None
        self._run_inspections: dict[
            tuple[str, str], BackgroundTask[ResultPresentation]
        ] = {}
        self._run_requests: dict[tuple[str, str], tuple[str, str | None, int]] = {}
        self._view_save_jobs: dict[str, BackgroundTask[tuple[SavedViewSpec, ...]]] = {}
        self._csv_export_job: BackgroundTask[tuple[Path, int]] | None = None
        self._result_focus_generation = 0
        self._hydration_task: BackgroundTask[StudyExplorerSnapshot] | None = None
        self._hydration_stop = threading.Event()
        self._results_pending = False
        self._comparison_jobs: dict[tuple[str, str, str], ComparisonJob] = {}
        self._settings_jobs: dict[tuple[str, str, str], SettingsComparisonJob] = {}
        self._run_facts_service = RunFactsService(self._run_detail_service)
        self._index_job: RunIndexJob | None = None
        # (Study root, Run count) last indexed, so refreshes do not rescan.
        self._indexed_state: tuple[str, int] | None = None
        self._replay_job: ScenarioReplayJob | None = None
        self.setWindowTitle("Kinedym Workbench")
        self.resize(1200, 760)

        self.explorer = QTreeWidget()
        self.explorer.setHeaderLabels(["Model / Analysis / Run", "Details / status"])
        self.explorer.setColumnWidth(0, 250)
        self.explorer.setIndentation(16)
        self.explorer.setAccessibleName("Study Explorer")
        self.history_explorer = QTreeWidget()
        self.history_explorer.setHeaderLabels(["Runs", "Status / source"])
        self.history_explorer.setAccessibleName("Run History Explorer")
        self.library_explorer = QTreeWidget()
        self.library_explorer.setHeaderLabels(
            ["Library model", "Published versions / draft"]
        )
        self.library_explorer.setAccessibleName("Model Library Explorer")
        for tree in (self.explorer, self.history_explorer, self.library_explorer):
            tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            tree.currentItemChanged.connect(self._show_selection)
            tree.itemSelectionChanged.connect(self._update_run_comparison_action)
            tree.itemActivated.connect(self._open_tree_item)
            tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tree.customContextMenuRequested.connect(
                lambda position, source=tree: self._show_explorer_context_menu(
                    source, position
                )
            )
        self.explorer_search = QLineEdit()
        self.explorer_search.setAccessibleName("Search Study Explorer")
        self.explorer_search.setAccessibleDescription(
            "Filter Study contents by name, identifier, type, or status."
        )
        self.explorer_search.setPlaceholderText("Search Study contents…")
        self.explorer_search.setClearButtonEnabled(True)
        self.explorer_search.textChanged.connect(self._schedule_explorer_search)
        self.clear_explorer_search_shortcut = QShortcut(
            QKeySequence(Qt.Key.Key_Escape), self.explorer_search
        )
        self.clear_explorer_search_shortcut.setContext(
            Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        self.clear_explorer_search_shortcut.activated.connect(
            self._clear_explorer_search
        )
        self._explorer_search_timer = QTimer(self)
        self._explorer_search_timer.setSingleShot(True)
        self._explorer_search_timer.setInterval(200)
        self._explorer_search_timer.timeout.connect(self._apply_explorer_search)
        self.explorer_search_status = QLabel()
        self.explorer_search_status.setAccessibleName("Study search results")
        self.explorer_search_status.setWordWrap(True)
        self.explorer_search_status.setVisible(False)

        explorer_panel = QWidget()
        explorer_layout = QVBoxLayout(explorer_panel)
        explorer_layout.setContentsMargins(0, 0, 0, 0)
        explorer_layout.addWidget(self.explorer_search)
        explorer_layout.addWidget(self.explorer_search_status)
        self.explorer_tabs = QTabWidget()
        self.explorer_tabs.setAccessibleName(
            "Study work, Run history and Model Library"
        )
        self.explorer_tabs.addTab(self.explorer, "Study")
        self.explorer_tabs.addTab(self.history_explorer, "History")
        self.explorer_tabs.addTab(self.library_explorer, "Library")
        self.explorer_tabs.currentChanged.connect(self._on_explorer_tab_changed)
        explorer_layout.addWidget(self.explorer_tabs)
        self.browse_history_button = QPushButton("Browse all Runs…")
        self.browse_history_button.setAccessibleName("Browse complete Run history")
        self.browse_history_button.setEnabled(False)
        self.browse_history_button.clicked.connect(lambda: self.open_run_history())
        explorer_layout.addWidget(self.browse_history_button)

        self.tabs = QTabWidget()
        self.tabs.setAccessibleName("Editors and results")
        self.tabs.addTab(self._landing_page(), "Home")
        self.tabs.setTabsClosable(True)
        self.tabs.tabBar().setTabButton(0, QTabBar.ButtonPosition.RightSide, None)
        self.tabs.tabCloseRequested.connect(self._close_workspace_tab)

        self.inspector = QTextBrowser()
        self.inspector.setAccessibleName("Selection inspector")
        self.inspector.setPlaceholderText(
            "Select a Study Explorer item to learn what it is and what you can do."
        )
        self.selection_action_button = QPushButton()
        self.selection_action_button.setAccessibleName("Open selected Study item")
        self.selection_action_button.setVisible(False)
        self.selection_action_button.clicked.connect(self._open_selected_item)
        self.edit_run_tags_button = QPushButton("Tags and bookmark…")
        self.edit_run_tags_button.setAccessibleName(
            "Edit selected Run tags and bookmark"
        )
        self.edit_run_tags_button.setVisible(False)
        self.edit_run_tags_button.clicked.connect(self._edit_selected_run_tags)
        self.edit_run_metadata_button = QPushButton("Edit name and notes…")
        self.edit_run_metadata_button.setAccessibleName(
            "Edit selected Run name and notes"
        )
        self.edit_run_metadata_button.setAccessibleDescription(
            "Edit the Run name and notes. The Run retains its provenance."
        )
        self.edit_run_metadata_button.setVisible(False)
        self.edit_run_metadata_button.clicked.connect(self._edit_selected_run_metadata)
        self.edit_model_metadata_button = QPushButton("Edit model name and notes…")
        self.edit_model_metadata_button.setAccessibleName(
            "Edit selected model name and notes"
        )
        self.edit_model_metadata_button.setVisible(False)
        self.edit_model_metadata_button.clicked.connect(
            self._edit_selected_model_metadata
        )
        self.rename_analysis_button = QPushButton("Rename analysis…")
        self.rename_analysis_button.setAccessibleName("Rename selected analysis")
        self.rename_analysis_button.setVisible(False)
        self.rename_analysis_button.clicked.connect(self._rename_selected_analysis)
        self.edit_comparison_button = QPushButton("Edit comparison details…")
        self.edit_comparison_button.setAccessibleName(
            "Edit selected saved comparison name and notes"
        )
        self.edit_comparison_button.setVisible(False)
        self.edit_comparison_button.clicked.connect(
            self._edit_selected_comparison_metadata
        )
        self.retry_run_button = QPushButton("Create analysis from Run…")
        self.retry_run_button.setAccessibleName("Create analysis from the selected Run")
        self.retry_run_button.setAccessibleDescription(
            "Create an analysis from this Run's verified model and settings. "
            "The new analysis can open the captured results."
        )
        self.retry_run_button.setVisible(False)
        self.retry_run_button.clicked.connect(self._retry_selected_run)
        self.rerun_frozen_button = QPushButton("Rerun Frozen Inputs…")
        self.fork_frozen_button = QPushButton("Fork from Frozen Inputs…")
        self.rerun_frozen_button.setAccessibleName("Rerun selected frozen scenario")
        self.fork_frozen_button.setAccessibleName("Fork selected frozen scenario")
        self.rerun_frozen_button.setVisible(False)
        self.fork_frozen_button.setVisible(False)
        self.rerun_frozen_button.clicked.connect(
            lambda: self._start_scenario_replay(fork=False)
        )
        self.fork_frozen_button.clicked.connect(
            lambda: self._start_scenario_replay(fork=True)
        )
        self.compare_runs_button = QPushButton("Compare selected Runs")
        self.compare_runs_button.setAccessibleName("Compare two selected Runs")
        self.compare_runs_button.setAccessibleDescription(
            "Compare the two completed Runs selected in the Study Explorer."
        )
        self.compare_runs_button.setVisible(False)
        self.compare_runs_button.clicked.connect(self.compare_selected_runs)
        self.technical_details_button = QPushButton("Show technical details")
        self.technical_details_button.setAccessibleName(
            "Show selected item technical details"
        )
        self.technical_details_button.setCheckable(True)
        self.technical_details_button.setVisible(False)
        self.technical_details_button.toggled.connect(self._show_technical_details)
        self._selected_explorer_item: QTreeWidgetItem | None = None
        self._selection_summary = ""
        self._selection_entity_id = ""

        self.inspector_panel = QWidget()
        inspector_layout = scrollable_page(self.inspector_panel, "Selection details")
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.addWidget(self.inspector)
        inspector_layout.addWidget(self.selection_action_button)
        inspector_layout.addWidget(self.edit_run_metadata_button)
        inspector_layout.addWidget(self.edit_run_tags_button)
        inspector_layout.addWidget(self.edit_model_metadata_button)
        inspector_layout.addWidget(self.rename_analysis_button)
        inspector_layout.addWidget(self.edit_comparison_button)
        inspector_layout.addWidget(self.retry_run_button)
        inspector_layout.addWidget(self.rerun_frozen_button)
        inspector_layout.addWidget(self.fork_frozen_button)
        inspector_layout.addWidget(self.compare_runs_button)
        inspector_layout.addWidget(self.technical_details_button)

        self.workspace_status = QLabel()
        self.workspace_status.setAccessibleName("Workspace save status")
        self.workspace_status.setWordWrap(True)
        self.restore_source_button = QPushButton("Use selected source as draft…")
        self.restore_source_button.setAccessibleName(
            "Restore selected source into open model"
        )
        self.restore_source_button.setVisible(False)
        self.restore_source_button.clicked.connect(self.restore_selected_model_source)
        inspector_layout.addWidget(self.restore_source_button)
        self.save_model_button = QPushButton("Save model as new revision…")
        self.save_model_button.clicked.connect(self.save_active_model)
        self.save_model_button.setVisible(False)
        self.keep_study_button = QPushButton("Keep as Study…")
        self.keep_study_button.setAccessibleDescription(
            "Save this temporary Study with its verified Runs and drafts."
        )
        self.keep_study_button.clicked.connect(self._keep_temporary_study)
        self.keep_study_button.hide()
        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.addWidget(self.workspace_status)
        workspace_layout.addWidget(self.save_model_button)
        workspace_layout.addWidget(self.keep_study_button)
        workspace_layout.addWidget(self.tabs)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(explorer_panel)
        splitter.addWidget(workspace)
        splitter.addWidget(self.inspector_panel)
        splitter.setSizes([380, 650, 270])
        self.main_splitter = splitter

        bottom_tabs = QTabWidget()
        bottom_tabs.setAccessibleName("Jobs logs and diagnostics")
        jobs = QWidget()
        jobs_layout = QVBoxLayout(jobs)
        self.job_status = QLabel("No active jobs.")
        self.job_status.setAccessibleDescription("Current or most recent Run status.")
        self.job_log = QListWidget()
        self.job_log.setAccessibleName("Run job log")
        self.job_log.setAccessibleDescription(
            "Live ordered messages from the active isolated Run worker."
        )
        self.cancel_job_button = QPushButton("Cancel active Run")
        self.cancel_job_button.setAccessibleName("Cancel active Run")
        self.cancel_job_button.setAccessibleDescription(
            "Request cancellation of the active Run without discarding its log."
        )
        self.cancel_job_button.setEnabled(False)
        self.cancel_job_button.clicked.connect(self.cancel_active_run)
        jobs_layout.addWidget(self.job_status)
        jobs_layout.addWidget(self.job_log)
        jobs_layout.addWidget(self.cancel_job_button)
        bottom_tabs.addTab(jobs, "Jobs / Logs")
        self.diagnostics = QListWidget()
        self._diagnostic_sources: dict[str, SourceFile] = {}
        self._diagnostic_fixes: tuple[tuple[str, SuggestedFix], ...] = ()
        self.diagnostics.setAccessibleName("Model diagnostics")
        self.diagnostics.itemActivated.connect(self._navigate_diagnostic)
        self.diagnostics.currentItemChanged.connect(self._update_fix_actions)
        self.apply_fix_button = QPushButton("Apply Fix")
        self.apply_fix_button.setAccessibleDescription(
            "Apply the selected diagnostic's automatic fix to the model draft."
        )
        self.apply_fix_button.clicked.connect(self.apply_selected_fix)
        self.apply_all_fixes_button = QPushButton("Apply All Fixes")
        self.apply_all_fixes_button.setAccessibleDescription(
            "Apply every automatic fix, such as missing units that the model's "
            "equations determine, to the model draft."
        )
        self.apply_all_fixes_button.clicked.connect(self.apply_all_fixes)
        fix_actions = QHBoxLayout()
        fix_actions.setContentsMargins(0, 0, 0, 0)
        fix_actions.addWidget(self.apply_fix_button)
        fix_actions.addWidget(self.apply_all_fixes_button)
        fix_actions.addStretch(1)
        diagnostics_panel = QWidget()
        diagnostics_layout = QVBoxLayout(diagnostics_panel)
        diagnostics_layout.setContentsMargins(0, 0, 0, 0)
        diagnostics_layout.addLayout(fix_actions)
        diagnostics_layout.addWidget(self.diagnostics)
        self._update_fix_actions()
        bottom_tabs.addTab(diagnostics_panel, "Diagnostics")
        bottom_tabs.setVisible(False)
        self.activity_tabs = bottom_tabs

        vertical = QSplitter(Qt.Orientation.Vertical)
        vertical.addWidget(splitter)
        vertical.addWidget(bottom_tabs)
        vertical.setSizes([650, 110])
        self.activity_splitter = vertical
        self.setCentralWidget(vertical)
        self._primary_focus_order: tuple[QWidget, ...] = (
            self.explorer_search,
            self.explorer_tabs,
            self.explorer,
            self.history_explorer,
            self.browse_history_button,
            self.tabs,
            self.inspector,
            self.selection_action_button,
            self.edit_run_metadata_button,
            self.edit_run_tags_button,
            self.edit_model_metadata_button,
            self.rename_analysis_button,
            self.edit_comparison_button,
            self.retry_run_button,
            self.rerun_frozen_button,
            self.fork_frozen_button,
            self.compare_runs_button,
            self.technical_details_button,
            self.job_log,
            self.cancel_job_button,
            self.diagnostics,
        )
        for current, following in zip(
            self._primary_focus_order,
            self._primary_focus_order[1:],
            strict=False,
        ):
            QWidget.setTabOrder(current, following)

        study_menu = self.menuBar().addMenu("&Study")
        self.open_study_action = study_menu.addAction("&Open…")
        open_shortcut = shortcut_for(ShortcutCommand.OPEN_STUDY)
        self.open_study_action.setShortcut(open_shortcut.sequence)
        self.open_study_action.setStatusTip(open_shortcut.description)
        self.open_study_action.triggered.connect(self._choose_study)
        self.open_examples_action = study_menu.addAction("Open &Example Library…")
        self.open_examples_action.setStatusTip(
            "Create a working copy of an example with completed results"
        )
        self.open_examples_action.triggered.connect(self._open_example)
        self.related_studies_action = study_menu.addAction("Open Related Study…")
        self.related_studies_action.triggered.connect(self._open_related_study)
        self.recent_studies_menu = study_menu.addMenu("Open &Recent")
        self.recent_studies_menu.setStatusTip("Open a recently used Study")
        self._rebuild_recent_studies_menu()
        self.temporary_studies_menu = study_menu.addMenu("Temporary Studies")
        self.temporary_studies_menu.setEnabled(False)
        self.keep_study_action = study_menu.addAction("&Keep as Study…")
        self.keep_study_action.setEnabled(False)
        self.keep_study_action.triggered.connect(self._keep_temporary_study)
        self.create_study_action = study_menu.addAction("&New Study…")
        self.create_study_action.setStatusTip("Create an empty named Study")
        self.create_study_action.triggered.connect(self._create_study)
        self.import_study_action = study_menu.addAction("&Import Study Archive…")
        self.import_study_action.setStatusTip(
            "Verify and import a portable Study archive"
        )
        self.import_study_action.triggered.connect(self._import_study)
        self.add_model_action = study_menu.addAction("&Add Model…")
        self.add_model_action.setStatusTip(
            "Validate and add a model to the current Study"
        )
        self.add_model_action.setEnabled(False)
        self.add_model_action.triggered.connect(self._add_model)
        self.add_data_action = study_menu.addAction("Add &Data…")
        self.add_data_action.setStatusTip("Snapshot a dataset into the current Study")
        self.add_data_action.setEnabled(False)
        self.add_data_action.triggered.connect(self._add_dataset)
        study_menu.addSeparator()
        self.publish_library_version_action = study_menu.addAction(
            "Publish &Library Version…"
        )
        self.publish_library_version_action.setStatusTip(
            "Publish a model revision as a new library version"
        )
        self.publish_library_version_action.setEnabled(False)
        self.publish_library_version_action.triggered.connect(
            self._publish_library_version_from_menu
        )
        self.create_study_from_library_action = study_menu.addAction(
            "Create Study from &Library Version…"
        )
        self.create_study_from_library_action.setStatusTip(
            "Create a new Study directory from a published library version"
        )
        self.create_study_from_library_action.setEnabled(False)
        self.create_study_from_library_action.triggered.connect(
            self._create_study_from_library_version_menu
        )
        study_menu.addSeparator()
        self.provenance_timeline_action = study_menu.addAction(
            "View Provenance &Timeline…"
        )
        self.provenance_timeline_action.setStatusTip(
            "Browse a unified timeline of Runs, models, analyses and comparisons"
        )
        self.provenance_timeline_action.setEnabled(False)
        self.provenance_timeline_action.triggered.connect(self.open_provenance_timeline)
        self.archive_study_action = study_menu.addAction("&Archive Study")
        self.archive_study_action.setStatusTip(
            "Hide this Study from ordinary listings without deleting any data"
        )
        self.archive_study_action.setEnabled(False)
        self.archive_study_action.triggered.connect(self._archive_study)
        self.unarchive_study_action = study_menu.addAction("&Unarchive Study")
        self.unarchive_study_action.setStatusTip(
            "Restore this archived Study to active visibility"
        )
        self.unarchive_study_action.setEnabled(False)
        self.unarchive_study_action.triggered.connect(self._unarchive_study)
        copy_action = study_menu.addAction("&Copy Study…")
        copy_action.triggered.connect(self._copy_study)
        self.export_study_archive_action = study_menu.addAction(
            "&Export Study Archive…"
        )
        self.export_study_archive_action.setStatusTip(
            "Write a verified .kstudy.zip archive"
        )
        self.export_study_archive_action.setEnabled(False)
        self.export_study_archive_action.triggered.connect(self._export_study_archive)
        self.clean_up_project_action = study_menu.addAction("&Clean Up Project…")
        self.clean_up_project_action.setStatusTip(
            "Show and optionally quarantine reclaimable project files"
        )
        self.clean_up_project_action.setEnabled(False)
        self.clean_up_project_action.triggered.connect(self._clean_up_project)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = edit_menu.addAction("&Undo")
        self.redo_action = edit_menu.addAction("&Redo")
        edit_menu.addSeparator()
        self.cut_action = edit_menu.addAction("Cu&t")
        self.copy_action = edit_menu.addAction("&Copy")
        self.paste_action = edit_menu.addAction("&Paste")
        self.select_all_action = edit_menu.addAction("Select &All")
        source_edits = (
            (self.undo_action, QKeySequence.StandardKey.Undo, SourceCodeEditor.undo),
            (self.redo_action, QKeySequence.StandardKey.Redo, SourceCodeEditor.redo),
            (self.cut_action, QKeySequence.StandardKey.Cut, SourceCodeEditor.cut),
            (self.copy_action, QKeySequence.StandardKey.Copy, SourceCodeEditor.copy),
            (self.paste_action, QKeySequence.StandardKey.Paste, SourceCodeEditor.paste),
            (
                self.select_all_action,
                QKeySequence.StandardKey.SelectAll,
                SourceCodeEditor.selectAll,
            ),
        )
        self._source_edit_actions = tuple(action for action, _, _ in source_edits)
        for action, key, operation in source_edits:
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            action.setShortcuts(key)
            action.triggered.connect(
                lambda _checked=False, apply=operation: self._edit_active_source(apply)
            )
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.dataChanged.connect(self._update_source_edit_actions)
        edit_menu.aboutToShow.connect(self._update_source_edit_actions)
        edit_menu.addSeparator()
        self.preferences_action = edit_menu.addAction("&Preferences…")
        self.preferences_action.setMenuRole(QAction.MenuRole.PreferencesRole)
        self.preferences_action.setStatusTip(
            "Choose the Workbench font size and color theme"
        )
        self.preferences_action.triggered.connect(self._show_preferences)
        edit_menu.addSeparator()
        self.find_action = edit_menu.addAction("&Find in Study")
        find_shortcut = shortcut_for(ShortcutCommand.FIND_IN_STUDY)
        self.find_action.setShortcut(find_shortcut.sequence)
        self.find_action.setStatusTip(find_shortcut.description)
        self.find_action.triggered.connect(self._focus_explorer_search)

        view_menu = self.menuBar().addMenu("&View")
        self.show_inspector_action = view_menu.addAction("Show Selection &Inspector")
        self.show_inspector_action.setCheckable(True)
        self.show_inspector_action.setChecked(True)
        self.show_inspector_action.setStatusTip(
            "Show or hide the selected Study item's details"
        )
        self.show_inspector_action.toggled.connect(self.inspector_panel.setVisible)
        self.show_activity_action = view_menu.addAction("Show &Jobs and Diagnostics")
        self.show_activity_action.setCheckable(True)
        self.show_activity_action.setStatusTip(
            "Show or hide Run logs and model diagnostics"
        )
        self.show_activity_action.toggled.connect(self._set_activity_panel_visible)
        self.close_tab_action = view_menu.addAction("&Close Tab")
        self.close_tab_action.setShortcut(QKeySequence.StandardKey.Close)
        self.close_tab_action.setStatusTip("Close the current workspace tab")
        self.close_tab_action.setEnabled(False)
        self.close_tab_action.triggered.connect(self._close_current_workspace_tab)

        analysis_menu = self.menuBar().addMenu("&Analysis")
        self.new_analysis_action = analysis_menu.addAction("&New Analysis…")
        self.new_analysis_action.setStatusTip(
            "Reuse a registered model in a supported analysis mode"
        )
        self.new_analysis_action.setEnabled(False)
        self.new_analysis_action.triggered.connect(self._create_analysis)
        self.switch_analysis_action = analysis_menu.addAction(
            "Switch Current Analysis…"
        )
        self.switch_analysis_action.setEnabled(False)
        self.switch_analysis_action.triggered.connect(self._switch_current_analysis)

        results_menu = self.menuBar().addMenu("&Results")
        compare_action = results_menu.addAction("Compare Selected &Runs")
        compare_action.setEnabled(False)
        compare_shortcut = shortcut_for(ShortcutCommand.COMPARE_RUNS)
        compare_action.setShortcut(compare_shortcut.sequence)
        compare_action.setStatusTip(compare_shortcut.description)
        compare_action.triggered.connect(self.compare_selected_runs)
        self.compare_runs_action = compare_action
        self.compare_settings_action = results_menu.addAction(
            "Compare &Settings of Selected Runs"
        )
        self.compare_settings_action.setStatusTip(
            "Compare the verified captured settings of two Runs in any state"
        )
        self.compare_settings_action.setEnabled(False)
        self.compare_settings_action.triggered.connect(self.compare_selected_settings)
        self.open_saved_comparison_action = results_menu.addAction(
            "Open Saved &Comparison…"
        )
        self.open_saved_comparison_action.setStatusTip(
            "Browse saved comparison revisions and reopen one after verification"
        )
        self.open_saved_comparison_action.setEnabled(False)
        self.open_saved_comparison_action.triggered.connect(self.open_saved_comparison)

        report_menu = self.menuBar().addMenu("&Report")
        self.compose_report_action = report_menu.addAction("&Compose Report")
        compose_shortcut = shortcut_for(ShortcutCommand.COMPOSE_REPORT)
        self.compose_report_action.setShortcut(compose_shortcut.sequence)
        self.compose_report_action.setStatusTip(compose_shortcut.description)
        self.compose_report_action.setEnabled(False)
        self.compose_report_action.triggered.connect(self.open_report_composer)

        model_menu = self.menuBar().addMenu("&Model")
        self.validate_action = model_menu.addAction("&Validate")
        validate_shortcut = shortcut_for(ShortcutCommand.VALIDATE_MODEL)
        self.validate_action.setShortcut(validate_shortcut.sequence)
        self.validate_action.setStatusTip(validate_shortcut.description)
        self.validate_action.triggered.connect(self.validate_active_model)
        self.validate_action.setEnabled(False)
        self.inspect_model_action = model_menu.addAction("&Inspect Resolved Model…")
        self.inspect_model_action.setStatusTip(
            "Show the current model's equations and scenario settings"
        )
        self.inspect_model_action.triggered.connect(self.inspect_active_model)
        self.inspect_model_action.setEnabled(False)
        self.format_action = model_menu.addAction("&Format")
        self.format_action.triggered.connect(self.format_active_model)
        self.format_action.setEnabled(False)
        self.rename_import_action = model_menu.addAction("Rename imported model…")
        self.rename_import_action.triggered.connect(self.rename_active_model_import)
        self.rename_import_action.setEnabled(False)
        self.save_revision_action = model_menu.addAction("Save Model as New &Revision")
        save_shortcut = shortcut_for(ShortcutCommand.SAVE_MODEL_REVISION)
        self.save_revision_action.setShortcut(save_shortcut.sequence)
        self.save_revision_action.setStatusTip(save_shortcut.description)
        self.save_revision_action.triggered.connect(self.save_active_model)
        self.save_revision_action.setEnabled(False)
        self.restore_source_action = model_menu.addAction(
            "Use Selected Source as Draft…"
        )
        self.restore_source_action.setStatusTip(
            "Copy the selected model version or completed Run source "
            "into the active editor"
        )
        self.restore_source_action.setEnabled(False)
        self.restore_source_action.triggered.connect(self.restore_selected_model_source)
        self.model_history_action = model_menu.addAction("Browse Model Versions…")
        self.model_history_action.setStatusTip(
            "Browse revisions of the active model and preview using one as a draft"
        )
        self.model_history_action.setEnabled(False)
        self.model_history_action.triggered.connect(self.browse_model_versions)
        self.analyze_model_action = model_menu.addAction(
            "Create &Analysis from Active Model…"
        )
        self.analyze_model_action.setStatusTip(
            "Reuse the model open in the workspace in a supported analysis mode"
        )
        self.analyze_model_action.setEnabled(False)
        self.analyze_model_action.triggered.connect(
            self._create_analysis_from_active_model
        )

        help_menu = self.menuBar().addMenu("&Help")
        self.getting_started_action = help_menu.addAction("&Getting Started")
        self.getting_started_action.setShortcut(QKeySequence.StandardKey.HelpContents)
        self.getting_started_action.setStatusTip(
            "Show the Workbench workflow and starting actions"
        )
        self.getting_started_action.triggered.connect(self._show_getting_started)

        analysis_menu.addSeparator()
        self.run_active_action = analysis_menu.addAction("Run Active Analysis")
        run_shortcut = shortcut_for(ShortcutCommand.RUN_ACTIVE_ANALYSIS)
        self.run_active_action.setShortcut(run_shortcut.sequence)
        self.run_active_action.setStatusTip(run_shortcut.description)
        self.run_active_action.setEnabled(False)
        self.run_active_action.triggered.connect(self.run_active_analysis)
        toolbar = QToolBar("Main actions", self)
        toolbar.setObjectName("main-actions")
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.addAction(self.create_study_action)
        toolbar.addAction(self.open_study_action)
        toolbar.addSeparator()
        toolbar.addAction(self.new_analysis_action)
        toolbar.addAction(self.run_active_action)
        self.addToolBar(toolbar)
        self.main_toolbar = toolbar
        self.tabs.currentChanged.connect(self._workspace_tab_changed)

        self._worker_timer = QTimer(self)
        self._worker_timer.setInterval(100)
        self._worker_timer.timeout.connect(self._poll_worker_events)
        self._worker_timer.start()
        self._apply_saved_appearance()
        self._restore_window_preferences()
        self._update_context_actions()

    def _setting_text(self, key: str, default: str) -> str:
        value = self._settings.value(key, default)
        return value if isinstance(value, str) else default

    def _saved_font_size(self) -> int:
        value = self._settings.value(
            "appearance/font_size", self._system_font.pointSize()
        )
        if isinstance(value, int):
            size = value
        elif isinstance(value, str):
            try:
                size = int(value)
            except ValueError:
                return max(8, self._system_font.pointSize())
        else:
            return max(8, self._system_font.pointSize())
        return min(24, max(8, size))

    def _apply_saved_appearance(self) -> None:
        self._apply_appearance(
            self._saved_font_size(),
            self._setting_text("appearance/theme", "system"),
        )

    def _apply_appearance(self, font_size: int, theme: str) -> None:
        application = QApplication.instance()
        if not isinstance(application, QApplication):
            return
        font = QFont(self._system_font)
        font.setPointSize(font_size)
        application.setFont(font)
        if theme == "dark":
            palette = QPalette()
            palette.setColor(QPalette.ColorRole.Window, QColor(45, 45, 45))
            palette.setColor(QPalette.ColorRole.WindowText, QColor(240, 240, 240))
            palette.setColor(QPalette.ColorRole.Base, QColor(30, 30, 30))
            palette.setColor(QPalette.ColorRole.AlternateBase, QColor(45, 45, 45))
            palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(240, 240, 240))
            palette.setColor(QPalette.ColorRole.ToolTipText, QColor(30, 30, 30))
            palette.setColor(QPalette.ColorRole.Text, QColor(240, 240, 240))
            palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(173, 173, 173))
            palette.setColor(QPalette.ColorRole.Button, QColor(55, 55, 55))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor(240, 240, 240))
            palette.setColor(QPalette.ColorRole.BrightText, Qt.GlobalColor.red)
            palette.setColor(QPalette.ColorRole.Link, QColor(80, 160, 255))
            palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
            palette.setColor(QPalette.ColorRole.HighlightedText, Qt.GlobalColor.white)
        elif theme == "light":
            palette = QPalette()
            palette.setColor(QPalette.ColorRole.Window, QColor(245, 245, 245))
            palette.setColor(QPalette.ColorRole.WindowText, QColor(25, 25, 25))
            palette.setColor(QPalette.ColorRole.Base, Qt.GlobalColor.white)
            palette.setColor(QPalette.ColorRole.AlternateBase, QColor(235, 235, 235))
            palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(255, 255, 220))
            palette.setColor(QPalette.ColorRole.ToolTipText, QColor(25, 25, 25))
            palette.setColor(QPalette.ColorRole.Text, QColor(25, 25, 25))
            palette.setColor(QPalette.ColorRole.Button, QColor(245, 245, 245))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor(25, 25, 25))
            palette.setColor(QPalette.ColorRole.BrightText, Qt.GlobalColor.red)
            palette.setColor(QPalette.ColorRole.Link, QColor(0, 100, 200))
            palette.setColor(QPalette.ColorRole.Highlight, QColor(48, 140, 230))
            palette.setColor(QPalette.ColorRole.HighlightedText, Qt.GlobalColor.white)
        else:
            palette = self._system_palette
        application.setPalette(palette)
        self._update_home_typography(font_size)

    def _update_home_typography(self, font_size: int) -> None:
        title_font = QFont(self.home_title.font())
        title_font.setPointSize(round(font_size * 1.7))
        title_font.setWeight(QFont.Weight.DemiBold)
        self.home_title.setFont(title_font)
        for heading in (self.start_heading, self.current_study_heading):
            heading_font = QFont(heading.font())
            heading_font.setPointSize(round(font_size * 1.2))
            heading_font.setWeight(QFont.Weight.DemiBold)
            heading.setFont(heading_font)

    def _show_preferences(self) -> None:
        dialog = WorkbenchPreferencesDialog(
            self._saved_font_size(),
            self._setting_text("appearance/theme", "system"),
            self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        font_size = dialog.font_size.value()
        theme = dialog.selected_theme
        self._settings.setValue("appearance/font_size", font_size)
        self._settings.setValue("appearance/theme", theme)
        self._settings.sync()
        self._apply_appearance(font_size, theme)

    def _restore_window_preferences(self) -> None:
        geometry = self._settings.value("window/geometry")
        if isinstance(geometry, QByteArray) and not geometry.isEmpty():
            self.restoreGeometry(geometry)
        main_splitter = self._settings.value("window/main_splitter")
        if isinstance(main_splitter, QByteArray) and not main_splitter.isEmpty():
            self.main_splitter.restoreState(main_splitter)
        inspector = self._settings.value(
            "window/show_selection_inspector", True, type=bool
        )
        if isinstance(inspector, bool):
            self.show_inspector_action.setChecked(inspector)
        activity_splitter = self._settings.value("window/activity_splitter")
        if (
            isinstance(activity_splitter, QByteArray)
            and not activity_splitter.isEmpty()
        ):
            self.activity_splitter.restoreState(activity_splitter)

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        if self._replay_job is not None:
            self.statusBar().showMessage(
                "Finish the frozen input operation before closing."
            )
            event.ignore()
            return
        if any(
            isinstance(editor := self.tabs.widget(index), ScenarioEditorWidget)
            and editor.autosave is not None
            and editor.autosave.busy
            for index in range(self.tabs.count())
        ):
            self.statusBar().showMessage(
                "Wait for the analysis settings operation before closing."
            )
            event.ignore()
            return
        if any(
            isinstance(editor := self.tabs.widget(index), ModelEditorWidget)
            and editor.restoring
            for index in range(self.tabs.count())
        ):
            self.statusBar().showMessage(
                "Finish or cancel model restoration before closing."
            )
            event.ignore()
            return
        modified_tabs = tuple(
            self.tabs.tabText(index)
            for index in range(1, self.tabs.count())
            if (
                isinstance(editor := self.tabs.widget(index), ModelEditorWidget)
                and editor.document().isModified()
            )
            or (
                isinstance(editor, ScenarioEditorWidget)
                and bool(editor.changed_values())
            )
        )
        pending = []
        if modified_tabs:
            names = "\n".join(f"• {name}" for name in modified_tabs)
            pending.append(f"The following editors have unsaved changes:\n\n{names}")
        if any(not study.kept for study in self._temporary_studies.values()):
            pending.append("Closing will discard the temporary Studies and their Runs.")
        if pending:
            choice = QMessageBox.question(
                self,
                "Discard unsaved work?",
                "\n\n".join(pending) + "\n\nClose the Workbench and discard this work?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice is not QMessageBox.StandardButton.Discard:
                event.ignore()
                return
        if self._worker_manager.active:
            run_name = self._active_run_name or "The active Run"
            choice = QMessageBox.question(
                self,
                "Cancel active Run and close?",
                f"{run_name} is still running. Cancel it and close the Workbench?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice is not QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            try:
                self._worker_manager.shutdown()
            except subprocess.TimeoutExpired:
                self.statusBar().showMessage(
                    "Waiting for the cancelled worker to exit."
                )
                event.ignore()
                return
        self._stop_presentations()
        self._settings.setValue("window/geometry", self.saveGeometry())
        self._settings.setValue("window/main_splitter", self.main_splitter.saveState())
        self._settings.setValue(
            "window/show_selection_inspector", self.show_inspector_action.isChecked()
        )
        self._settings.setValue(
            "window/activity_splitter", self.activity_splitter.saveState()
        )
        self._settings.sync()
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if isinstance(widget, ModelEditorWidget):
                self._close_editor_autosave(
                    widget, discard=widget.document().isModified()
                )
            elif isinstance(widget, ScenarioEditorWidget):
                self._close_editor_autosave(
                    widget, discard=bool(widget.changed_values())
                )
            elif isinstance(widget, HistoryBrowserWidget):
                widget.close_requests()
        self._cancel_result_hydration()
        for (root, _), job in self._run_inspections.items():
            job.close(drain=self._is_temporary_study(root))
            job.deleteLater()
        self._run_inspections.clear()
        self._run_requests.clear()
        for save_job in self._view_save_jobs.values():
            save_job.close(drain=bool(self._temporary_studies))
            save_job.deleteLater()
        self._view_save_jobs.clear()
        if self._csv_export_job is not None:
            self._csv_export_job.close()
            self._csv_export_job.deleteLater()
            self._csv_export_job = None
        for comparison_job in self._comparison_jobs.values():
            comparison_job.close()
            comparison_job.deleteLater()
        self._comparison_jobs.clear()
        self._discard_settings_jobs()
        self._stop_run_indexing()
        if self._snapshot is not None and self._is_temporary_study(self._snapshot.root):
            self._snapshot = None
        for temporary in self._temporary_studies.values():
            temporary.directory.cleanup()
        self._temporary_studies.clear()
        super().closeEvent(event)

    def _landing_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(48, 48, 48, 48)

        self.home_title = QLabel("Kinedym Workbench")
        self.start_heading = QLabel("Start or open a Study")

        self.open_study_button = QPushButton("Open Study…")
        self.open_study_button.setAccessibleDescription(
            "Choose an existing Kinedym Study directory."
        )
        self.open_study_button.clicked.connect(self._choose_study)
        self.open_examples_button = QPushButton("Open Example Library…")
        self.open_examples_button.setAccessibleDescription(
            "Browse worked examples and open an editable copy with completed results."
        )
        self.open_examples_button.clicked.connect(self._open_example)
        tutorial = _tutorial_study_path()
        self.open_tutorial_button = QPushButton("Open Tutorial Study")
        self.open_tutorial_button.setAccessibleDescription(
            "Open the generated full-analysis tutorial Study."
        )
        self.open_tutorial_button.setEnabled(tutorial is not None)
        self.open_tutorial_button.setToolTip(
            "Explore the included completed analyses."
            if tutorial is not None
            else "Tutorial not installed. Build the Workbench distribution with "
            "`just build-workbench-distribution`."
        )
        if tutorial is not None:
            self.open_tutorial_button.clicked.connect(
                lambda: self._open_with_error(tutorial)
            )
        self.create_study_button = QPushButton("Create New Study…")
        self.create_study_button.setAccessibleDescription(
            "Name and create an empty Kinedym Study."
        )
        self.create_study_button.clicked.connect(self._create_study)
        self.scratch_button = QPushButton("Start a blank model")
        self.scratch_button.setAccessibleDescription(
            "Draft a model before creating a Study."
        )
        self.scratch_button.clicked.connect(self._open_scratch_model)
        self.starter_button = QPushButton("Start with a decay model")
        self.starter_button.setAccessibleDescription(
            "Open a runnable model and plot it in a temporary Study."
        )
        self.starter_button.clicked.connect(
            lambda: self._open_scratch_model(starter=True)
        )
        open_model_button = QPushButton("Open Model File…")
        open_model_button.clicked.connect(self._open_scratch_file)
        self.import_study_button = QPushButton("Import Study Archive…")
        self.import_study_button.setAccessibleDescription(
            "Verify and import a portable Kinedym Study archive."
        )
        self.import_study_button.clicked.connect(self._import_study)
        self.add_model_button = QPushButton("Add Model to Current Study…")
        self.add_model_button.setAccessibleDescription(
            "Validate a Kinedym source file and add its first scenario analysis."
        )
        self.add_model_button.setEnabled(False)
        self.add_model_button.clicked.connect(self._add_model)
        self.add_data_button = QPushButton("Add Data to Current Study…")
        self.add_data_button.setAccessibleDescription(
            "Name and snapshot a dataset into the current Study."
        )
        self.add_data_button.setEnabled(False)
        self.add_data_button.clicked.connect(self._add_dataset)
        self.new_analysis_button = QPushButton("New Analysis…")
        self.new_analysis_button.setAccessibleDescription(
            "Reuse a registered model in a supported analysis mode."
        )
        self.new_analysis_button.setEnabled(False)
        self.new_analysis_button.clicked.connect(self._create_analysis)

        self.current_study_heading = QLabel("Build the current Study")
        self.current_study_actions = QWidget()
        current = QVBoxLayout(self.current_study_actions)
        current.setContentsMargins(0, 0, 0, 0)
        current.addWidget(self.current_study_heading)
        current.addWidget(self.add_model_button)
        current.addWidget(self.add_data_button)
        current.addWidget(self.new_analysis_button)
        self.current_study_actions.hide()

        self.more_start_options = QPushButton("More start options")
        self.more_start_options.setCheckable(True)
        self.more_start_options.setAccessibleDescription(
            "Show model files, Study creation, archive import, and the tutorial."
        )
        more = QWidget()
        more_layout = QVBoxLayout(more)
        more_layout.setContentsMargins(16, 0, 0, 0)
        more_layout.addWidget(self.scratch_button)
        more_layout.addWidget(open_model_button)
        more_layout.addWidget(self.create_study_button)
        more_layout.addWidget(self.import_study_button)
        more_layout.addWidget(self.open_tutorial_button)
        more.hide()
        self.more_start_options.toggled.connect(more.setVisible)
        layout.addWidget(self.home_title)
        layout.addSpacing(16)
        layout.addWidget(self.start_heading)
        layout.addWidget(self.open_study_button)
        layout.addWidget(self.starter_button)
        layout.addWidget(self.open_examples_button)
        layout.addWidget(self.more_start_options)
        layout.addWidget(more)
        layout.addSpacing(16)
        layout.addWidget(self.current_study_actions)
        layout.addStretch()
        scroll_area = QScrollArea()
        scroll_area.setAccessibleName("Workbench home")
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(page)
        return scroll_area

    def _show_getting_started(self) -> None:
        self.tabs.setCurrentIndex(0)
        self.open_study_button.setFocus()

    @property
    def snapshot(self) -> StudyExplorerSnapshot | None:
        return self._snapshot

    @property
    def primary_focus_order(self) -> tuple[QWidget, ...]:
        """Stable top-level keyboard order used by accessibility checks."""
        return self._primary_focus_order

    def open_study(self, root: str | Path, *, replace_approved: bool = False) -> None:
        snapshot = self._service.open_study(root)
        changing_study = (
            self._snapshot is not None and self._snapshot.root != snapshot.root
        )
        if (
            changing_study
            and not replace_approved
            and not self._can_replace_active_scenario()
        ):
            return
        if changing_study:
            self._cancel_result_hydration()
            for (root, _), pending in self._run_inspections.items():
                pending.close(drain=self._is_temporary_study(root))
                pending.deleteLater()
            self._run_inspections.clear()
            self._run_requests.clear()
            self._stop_presentations()
            self._poll_worker_events()
            for job_key, comparison_job in self._comparison_jobs.items():
                if job_key[1] == "save" and (
                    saving := self._comparison_tab(job_key[0], comparison_job.tab_key)
                ):
                    saving.save_bar.set_saving(False)
                comparison_job.close()
                comparison_job.deleteLater()
            self._comparison_jobs.clear()
            self._discard_settings_jobs()
            self._stop_run_indexing()
            for history_index in reversed(range(self.tabs.count())):
                history = self.tabs.widget(history_index)
                if isinstance(history, HistoryBrowserWidget):
                    history.close_requests()
                    self.tabs.removeTab(history_index)
                    history.deleteLater()
            index, editor = self._open_scenario_tab()
            if editor is not None:
                self._close_editor_autosave(
                    editor, discard=bool(editor.changed_values())
                )
                self.tabs.removeTab(index)
                editor.deleteLater()
            self.tabs.setCurrentIndex(0)
        self._display(snapshot)
        self._remember_study(Path(root))
        if snapshot.recovery:
            self.statusBar().showMessage(
                "Recovered executions: "
                + "; ".join(
                    f"{item.action.value}: {item.detail}" for item in snapshot.recovery
                )
            )

    def _open_related_study(self) -> None:
        if self._snapshot is None:
            return
        root = Path(self._snapshot.root)
        parent = root.parent.parent if root.parent.name == "related-studies" else root
        choices = tuple(
            dict.fromkeys((*related_studies(parent), *related_studies(root)))
        )
        if len(choices) < 2:
            self.statusBar().showMessage("This Study has no linked Studies.")
            return
        labels: list[str] = []
        for index, choice in enumerate(choices, 1):
            with StudyRepository.open(choice) as repository:
                kind = analysis_mode_label(repository.study.analysis_kind)
                labels.append(f"{index}. {repository.study.name} ({kind})")
        label, accepted = QInputDialog.getItem(
            self, "Related Studies", "Study", labels, 0, False
        )
        if accepted:
            self.open_study(choices[labels.index(label)])

    def _recent_studies(self) -> tuple[Path, ...]:
        value = self._settings.value("navigation/recent_studies", [])
        values: tuple[str, ...]
        if isinstance(value, str):
            values = (value,)
        elif isinstance(value, list):
            values = tuple(item for item in value if isinstance(item, str))
        else:
            values = ()
        return tuple(Path(item) for item in values)

    def _remember_study(self, root: Path) -> None:
        resolved = root.expanduser().resolve()
        if self._is_temporary_study(resolved):
            return
        recent = [path for path in self._recent_studies() if path != resolved]
        recent.insert(0, resolved)
        self._settings.setValue(
            "navigation/recent_studies",
            [str(path) for path in recent[: self._MAX_RECENT_STUDIES]],
        )
        self._remember_directory(resolved.parent)
        self._settings.sync()
        self._rebuild_recent_studies_menu()

    def _rebuild_recent_studies_menu(self) -> None:
        self.recent_studies_menu.clear()
        recent = self._recent_studies()
        if not recent:
            empty_action = self.recent_studies_menu.addAction("No Recent Studies")
            empty_action.setEnabled(False)
            return
        for path in recent:
            action = self.recent_studies_menu.addAction(f"{path.name} — {path.parent}")
            action.setToolTip(str(path))
            action.setStatusTip(str(path))
            action.setEnabled(path.is_dir())
            if path.is_dir():
                action.triggered.connect(
                    lambda _checked=False, study_path=path: self._open_with_error(
                        study_path
                    )
                )
            else:
                action.setToolTip(f"Study is no longer available: {path}")
        self.recent_studies_menu.addSeparator()
        clear_action = self.recent_studies_menu.addAction("Clear Recent Studies")
        clear_action.triggered.connect(self._clear_recent_studies)

    def _clear_recent_studies(self) -> None:
        self._settings.remove("navigation/recent_studies")
        self._settings.sync()
        self._rebuild_recent_studies_menu()

    def _last_directory(self) -> str:
        value = self._setting_text("navigation/last_directory", "")
        if not value:
            return ""
        saved = Path(value)
        return str(saved) if saved.is_dir() else ""

    def _remember_directory(self, path: Path) -> None:
        directory = path if path.is_dir() else path.parent
        if directory.is_dir():
            self._settings.setValue(
                "navigation/last_directory", str(directory.expanduser().resolve())
            )
            self._settings.sync()

    def open_report_composer(self) -> None:
        if self._snapshot is None:
            QMessageBox.information(
                self, "No Study open", "Open a Study before composing a report."
            )
            return
        for index in range(self.tabs.count()):
            if isinstance(
                composer := self.tabs.widget(index), ReportComposerWidget
            ) and composer.study_root == Path(self._snapshot.root):
                self.tabs.setCurrentIndex(index)
                return
        composer = ReportComposerWidget(self._snapshot.root)
        index = self.tabs.addTab(composer, "Report composer")
        self.tabs.setCurrentIndex(index)

    def _display(self, snapshot: StudyExplorerSnapshot) -> None:
        self._cancel_result_hydration()
        if self._snapshot is not None and self._snapshot.root != snapshot.root:
            self.history_explorer.clearSelection()
        self._snapshot = snapshot
        self.current_study_actions.show()
        self.browse_history_button.setEnabled(True)
        self.provenance_timeline_action.setEnabled(True)
        self.browse_history_button.setText(
            f"Browse all {snapshot.run_count} Runs…"
            if snapshot.run_count > 50
            else "Browse all Runs…"
        )
        self._results_pending = True
        model_nodes = explorer_nodes(
            snapshot, ExplorerNodeKind.MODEL, ExplorerNodeKind.MODEL_REVISION
        )
        analysis_nodes = explorer_nodes(snapshot, ExplorerNodeKind.ANALYSIS)
        model_names = {
            node.entity_id: node.title
            for node in model_nodes
            if node.entity_id is not None
        }
        analysis_names = {
            node.entity_id: node.title
            for node in analysis_nodes
            if node.entity_id is not None
        }
        with StudyRepository.open(snapshot.root) as repository:
            variant_names = {
                variant.variant_id: variant.name
                for variant in repository.list_variants()
            }
            configuration_count = len(repository.list_configurations())
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if isinstance(widget, ModelEditorWidget):
                display_name = model_names.get(widget.revision_id)
                if display_name is not None:
                    modified = widget.document().isModified()
                    widget.set_display_name(display_name)
                    self.tabs.setTabText(
                        index, f"{display_name} *" if modified else display_name
                    )
            elif isinstance(widget, ScenarioEditorWidget | DeclaredAnalysisWidget):
                display_name = model_names.get(widget.model_revision_id)
                if display_name is not None:
                    widget.set_model_name(display_name)
                analysis_name = analysis_names.get(widget.configuration_id)
                if analysis_name is not None:
                    if isinstance(widget, ScenarioEditorWidget) and widget.variant_id:
                        variant_name = variant_names.get(widget.variant_id)
                        if variant_name is not None:
                            analysis_name = f"{analysis_name} · {variant_name}"
                    if isinstance(widget, ScenarioEditorWidget):
                        widget.set_simulation_name(analysis_name)
                    self.tabs.setTabText(index, analysis_name)
                    if isinstance(widget, DeclaredAnalysisWidget):
                        widget.set_analysis_name(analysis_name)
        self.add_model_button.setEnabled(True)
        self.add_model_action.setEnabled(True)
        self.add_data_button.setEnabled(True)
        self.add_data_action.setEnabled(True)
        has_models = bool(model_nodes)
        self.new_analysis_button.setEnabled(has_models)
        self.new_analysis_action.setEnabled(has_models)
        self.switch_analysis_action.setEnabled(configuration_count > 1)
        self.compose_report_action.setEnabled(True)
        self.open_saved_comparison_action.setEnabled(True)
        try:
            library_models = self._library_service.list_library_models(
                snapshot.root, limit=1
            )
            has_library_versions = bool(library_models) and bool(
                self._library_service.list_library_versions(
                    snapshot.root, library_models[0].model_id, limit=1
                )
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError):
            has_library_versions = False
        self.publish_library_version_action.setEnabled(has_models)
        self.create_study_from_library_action.setEnabled(has_library_versions)
        self.archive_study_action.setEnabled(
            snapshot.lifecycle_state is StudyLifecycleState.ACTIVE
        )
        self.unarchive_study_action.setEnabled(
            snapshot.lifecycle_state is StudyLifecycleState.ARCHIVED
        )
        self.export_study_archive_action.setEnabled(True)
        self.clean_up_project_action.setEnabled(True)
        self._update_context_actions()
        prefix = ""
        if snapshot.lifecycle_state is StudyLifecycleState.ARCHIVED:
            prefix = "[Archived] "
        elif self._is_temporary_study(snapshot.root):
            prefix = "[Temporary] "
        self.setWindowTitle(f"{prefix}{snapshot.study_name} — Kinedym Workbench")
        self._apply_explorer_search()
        self.statusBar().showMessage(str(snapshot.root))
        self._schedule_run_indexing(snapshot)
        self._start_result_hydration(snapshot)

    def _schedule_explorer_search(self) -> None:
        self._explorer_search_timer.start()

    def _focus_explorer_search(self) -> None:
        self.explorer_search.setFocus()
        self.explorer_search.selectAll()

    def _clear_explorer_search(self) -> None:
        if self.explorer_search.text():
            self.explorer_search.clear()
            self._apply_explorer_search()

    def _on_explorer_tab_changed(self, _index: int) -> None:
        active = self.explorer_tabs.currentWidget()
        inactive_trees = [
            tree
            for tree in (self.explorer, self.history_explorer, self.library_explorer)
            if tree is not active
        ]
        for inactive in inactive_trees:
            inactive.clearSelection()
        if isinstance(active, QTreeWidget):
            self._show_selection(active.currentItem(), None)

    def _workspace_tab_changed(self, _index: int) -> None:
        self._result_focus_generation += 1
        self._update_context_actions()
        widget = self.tabs.currentWidget()
        if (
            isinstance(widget, DeclaredAnalysisWidget)
            and widget.confirmation_controls is not None
        ):
            self._preview_morris_confirmation(widget)

    def _edit_active_source(self, edit: Callable[[SourceCodeEditor], None]) -> None:
        editor = self.tabs.currentWidget()
        if isinstance(editor, SourceCodeEditor):
            edit(editor)

    def _bind_source_editor(self, editor: SourceCodeEditor) -> None:
        editor.addActions(self._source_edit_actions)
        editor.edit_state_changed.connect(self._update_source_edit_actions)

    def _update_source_edit_actions(self) -> None:
        widget = self.tabs.currentWidget()
        editor = widget if isinstance(widget, SourceCodeEditor) else None
        writable = editor is not None and not editor.isReadOnly()
        selected = editor is not None and editor.textCursor().hasSelection()
        self.undo_action.setEnabled(
            writable and editor is not None and editor.document().isUndoAvailable()
        )
        self.redo_action.setEnabled(
            writable and editor is not None and editor.document().isRedoAvailable()
        )
        self.cut_action.setEnabled(writable and selected)
        self.copy_action.setEnabled(selected)
        self.paste_action.setEnabled(
            writable and editor is not None and editor.canPaste()
        )
        self.select_all_action.setEnabled(
            editor is not None and not editor.document().isEmpty()
        )

    def _update_context_actions(self) -> None:
        self._update_keep_study_action()
        self._update_source_edit_actions()
        model_editor = self.active_model_editor()
        has_active_model = model_editor is not None and not model_editor.restoring
        self._update_restore_action()
        self.model_history_action.setEnabled(
            has_active_model
            and model_editor is not None
            and self._snapshot is not None
            and model_editor.study_root == self._snapshot.root
        )
        self.validate_action.setEnabled(has_active_model)
        self.inspect_model_action.setEnabled(has_active_model)
        self.format_action.setEnabled(has_active_model)
        self.rename_import_action.setEnabled(has_active_model)
        scratch = model_editor is not None and model_editor.is_scratch
        self.save_revision_action.setText(
            "Save Model as &Study…" if scratch else "Save Model as New &Revision"
        )
        self.save_revision_action.setEnabled(
            has_active_model
            and model_editor is not None
            and (
                bool(model_editor.toPlainText().strip())
                if scratch
                else model_editor.document().isModified()
            )
        )
        self.analyze_model_action.setEnabled(
            has_active_model
            and model_editor is not None
            and not model_editor.is_scratch
            and not model_editor.document().isModified()
        )
        self._update_run_active_action()
        self.close_tab_action.setEnabled(
            self.tabs.currentIndex() > 0
            and (model_editor is None or not model_editor.restoring)
        )
        widget = self.tabs.currentWidget()
        if isinstance(widget, ModelEditorWidget) and widget.is_scratch:
            self.workspace_status.setText(
                "Run this model in a temporary Study or save it for later."
            )
            self.save_model_button.setText("Save as Study…")
            self.save_model_button.setVisible(True)
            self.save_model_button.setEnabled(bool(widget.toPlainText().strip()))
        elif isinstance(widget, ModelEditorWidget):
            self.workspace_status.setText(
                "Unsaved model edits — recovery autosave keeps these edits. "
                "Scenario Run captures them; existing Runs keep their model."
                if widget.document().isModified()
                else "Saved model revision — edits in this tab require Save Model as "
                "New Revision. Existing analyses keep their earlier model revision."
            )
            self.save_model_button.setText("Save Model as New Revision")
            self.save_model_button.setVisible(True)
            self.save_model_button.setEnabled(
                widget.document().isModified() and not widget.restoring
            )
        elif isinstance(widget, ScenarioEditorWidget):
            self.workspace_status.setText(
                "Unsaved solver settings — Run captures these values without changing "
                "the saved analysis settings."
                if widget.changed_values()
                else "Saved solver settings — Run captures the current model "
                "and settings."
            )
            self.save_model_button.setVisible(False)
        else:
            self.workspace_status.clear()
            self.save_model_button.setVisible(False)

    def _close_current_workspace_tab(self) -> None:
        self._close_workspace_tab(self.tabs.currentIndex())

    def _close_editor_autosave(
        self, editor: ModelEditorWidget | ScenarioEditorWidget, *, discard: bool
    ) -> None:
        if editor.autosave is None:
            return
        pending = editor.autosave.close(discard=discard)
        if pending is not None and self._is_temporary_study(editor.study_root):
            pending.exception()

    def _close_workspace_tab(self, index: int) -> None:
        if index <= 0:
            return
        widget = self.tabs.widget(index)
        if widget is None:
            return
        if (
            isinstance(widget, ScenarioEditorWidget)
            and widget.autosave is not None
            and widget.autosave.busy
        ):
            self.statusBar().showMessage(
                "Wait for the analysis settings operation before closing this tab."
            )
            return
        if isinstance(widget, ModelEditorWidget) and widget.restoring:
            self.statusBar().showMessage(
                "Finish or cancel model restoration before closing this tab."
            )
            return
        if (
            isinstance(widget, ModelEditorWidget) and widget.document().isModified()
        ) or (
            isinstance(widget, ScenarioEditorWidget) and bool(widget.changed_values())
        ):
            choice = QMessageBox.question(
                self,
                "Discard unsaved changes?",
                "This editor has unsaved changes. Close it and discard them?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice is not QMessageBox.StandardButton.Discard:
                return
        if isinstance(widget, ModelEditorWidget):
            self._close_editor_autosave(widget, discard=widget.document().isModified())
        elif isinstance(widget, ScenarioEditorWidget):
            self._close_editor_autosave(widget, discard=bool(widget.changed_values()))
        elif isinstance(widget, HistoryBrowserWidget):
            widget.close_requests()
        self._stop_presentations(widget)
        self.tabs.removeTab(index)
        widget.deleteLater()
        self._update_context_actions()

    def _stop_presentations(self, widget: QWidget | None = None) -> None:
        parent = self if widget is None else widget
        if isinstance(parent, ReportComposerWidget):
            parent.cancel_export()
        for composer in parent.findChildren(ReportComposerWidget):
            composer.cancel_export()
        for diagnostic in parent.findChildren(EstimationDiagnosticWidget):
            diagnostic.stop_rendering()

    def _set_activity_panel_visible(self, visible: bool) -> None:
        self.activity_tabs.setVisible(visible)
        self.show_activity_action.setChecked(visible)

    def _apply_explorer_search(self) -> None:
        history_selection = {
            self._explorer_item_key(item)
            for item in self.history_explorer.selectedItems()
        }
        selected_key = (
            None
            if self._selected_explorer_item is None
            else self._explorer_item_key(self._selected_explorer_item)
        )
        if not self._rendered_explorer_query.strip():
            for tree in (self.explorer, self.history_explorer, self.library_explorer):
                for item in self._tree_items(tree):
                    self._explorer_expansion[self._explorer_item_key(item)] = (
                        item.isExpanded()
                    )
        self._selected_explorer_item = None
        self.explorer.clear()
        self.history_explorer.clear()
        self.library_explorer.clear()
        if self._snapshot is None:
            return
        query = self.explorer_search.text()
        self._rendered_explorer_query = query
        snapshot = self._snapshot
        current_run_ids = {
            node.entity_id
            for node in explorer_nodes(snapshot, ExplorerNodeKind.RESULTS)
        }
        for index in reversed(range(self.tabs.count())):
            widget = self.tabs.widget(index)
            if (
                widget is not None
                and isinstance(
                    run_id := widget.property("kinedym_current_result_id"), str
                )
                and (
                    (
                        run_id not in current_run_ids
                        and not self._results_pending
                        and snapshot.root not in self._temporary_studies
                    )
                    or widget.property("kinedym_current_result_study") != snapshot.root
                )
            ):
                self._close_workspace_tab(index)
        result = self._service.search(snapshot, query)
        for node in result.snapshot.groups:
            tree = (
                self.history_explorer
                if node.title in _HISTORY_GROUPS
                else self.explorer
            )
            item = self._tree_item(node)
            tree.addTopLevelItem(item)
        self._build_library_tree(query)
        if not query.strip():
            for tree in (self.explorer, self.history_explorer, self.library_explorer):
                for item in self._tree_items(tree):
                    kind = item.data(1, Qt.ItemDataRole.UserRole)
                    current = (
                        kind == "analysis"
                        and item.data(0, Qt.ItemDataRole.UserRole)
                        == snapshot.active_configuration_id
                    )
                    item.setExpanded(
                        self._explorer_expansion.get(
                            self._explorer_item_key(item),
                            current
                            or kind in {"model", "results", "library_model"}
                            or (kind == "run" and tree is self.explorer),
                        )
                    )
        if query.strip():
            self.explorer.expandAll()
            self.history_explorer.expandAll()
            self.library_explorer.expandAll()
            if self.explorer.topLevelItemCount() == 0:
                self.explorer_tabs.setCurrentWidget(self.history_explorer)
            elif self.history_explorer.topLevelItemCount() == 0:
                self.explorer_tabs.setCurrentWidget(self.explorer)
        else:
            for index in range(self.history_explorer.topLevelItemCount()):
                history = self.history_explorer.topLevelItem(index)
                if history is not None:
                    history.setExpanded(True)
        if query.strip():
            description = _search_result_message(result.match_count)
            if snapshot.run_count > 50:
                description += (
                    " Search covers current work and the latest 50 Runs. "
                    "Use Browse all Runs for the full history."
                )
            self.explorer_search_status.setText(description)
            self.explorer_search_status.setVisible(True)
        else:
            description = (
                "Search current work, the latest 50 Runs and the Model Library; "
                "use Browse all Runs for the full history."
                if snapshot.run_count > 50
                else "Search Study contents and Model Library"
            )
            self.explorer_search_status.clear()
            self.explorer_search_status.setVisible(False)
        self.explorer_search.setAccessibleDescription(description)
        selected = next(
            (
                item
                for tree in (
                    self.explorer,
                    self.history_explorer,
                    self.library_explorer,
                )
                for item in self._tree_items(tree)
                if selected_key is not None
                and self._explorer_item_key(item) == selected_key
            ),
            None,
        )
        if selected is not None:
            tree = selected.treeWidget()
            if tree is self.history_explorer:
                tree.setCurrentItem(
                    selected, 0, QItemSelectionModel.SelectionFlag.NoUpdate
                )
            elif tree is not None:
                tree.setCurrentItem(selected)
        if history_selection:
            for item in self._tree_items(self.history_explorer):
                if self._explorer_item_key(item) in history_selection:
                    item.setSelected(True)
        self._show_selection(selected, None)

    def _build_library_tree(self, query: str) -> None:
        if self._snapshot is None:
            return
        try:
            models = self._library_service.list_library_models(
                self._snapshot.root, text=query, limit=200
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError):
            return
        for model in models:
            try:
                versions = self._library_service.list_library_versions(
                    self._snapshot.root, model.model_id, text=query, limit=200
                )
            except (OSError, sqlite3.Error, ValueError, RuntimeError):
                versions = ()
            model_item = QTreeWidgetItem([model.name, _library_model_detail(model)])
            model_item.setData(0, Qt.ItemDataRole.UserRole, model.model_id)
            model_item.setData(1, Qt.ItemDataRole.UserRole, "library_model")
            model_item.setData(0, int(Qt.ItemDataRole.UserRole) + 1, model.notes or "")
            model_item.setIcon(
                0, self.style().standardIcon(QStyle.StandardPixmap.SP_DirIcon)
            )
            if model.draft_revision_id is not None:
                draft = QTreeWidgetItem(
                    ["Draft", f"revision {model.draft_revision_id}"]
                )
                draft.setData(0, Qt.ItemDataRole.UserRole, model.draft_revision_id)
                draft.setData(1, Qt.ItemDataRole.UserRole, "library_draft")
                draft.setData(0, int(Qt.ItemDataRole.UserRole) + 1, model.model_id)
                draft.setIcon(
                    0, self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)
                )
                model_item.addChild(draft)
            for version in versions:
                version_item = QTreeWidgetItem(
                    [version.name or "Version", version.published_at]
                )
                version_item.setData(0, Qt.ItemDataRole.UserRole, version.version_id)
                version_item.setData(1, Qt.ItemDataRole.UserRole, "library_version")
                version_item.setData(
                    0, int(Qt.ItemDataRole.UserRole) + 1, version.notes or ""
                )
                version_item.setData(
                    0, int(Qt.ItemDataRole.UserRole) + 2, model.model_id
                )
                version_item.setIcon(
                    0,
                    self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon),
                )
                model_item.addChild(version_item)
            self.library_explorer.addTopLevelItem(model_item)

    @staticmethod
    def _tree_items(tree: QTreeWidget) -> tuple[QTreeWidgetItem, ...]:
        def descendants(item: QTreeWidgetItem) -> tuple[QTreeWidgetItem, ...]:
            return (
                item,
                *(
                    nested
                    for index in range(item.childCount())
                    if (child := item.child(index)) is not None
                    for nested in descendants(child)
                ),
            )

        return tuple(
            item
            for index in range(tree.topLevelItemCount())
            if (root := tree.topLevelItem(index)) is not None
            for item in descendants(root)
        )

    @staticmethod
    def _explorer_item_key(item: QTreeWidgetItem) -> tuple[str, str, str]:
        parent = item.parent()
        kind = str(item.data(1, Qt.ItemDataRole.UserRole))
        related_id = str(item.data(0, int(Qt.ItemDataRole.UserRole) + 2))
        if kind == "model" and related_id:
            return kind, related_id, ""
        task = item.data(0, int(Qt.ItemDataRole.UserRole) + 6)
        if isinstance(task, DeclaredTask):
            return (
                task.template.kind.value,
                task.template.task_name,
                task.model_revision_id,
            )
        return (
            kind,
            str(item.data(0, Qt.ItemDataRole.UserRole)),
            related_id
            + ("" if parent is None else str(parent.data(0, Qt.ItemDataRole.UserRole))),
        )

    def _tree_item(self, node: ExplorerNode) -> QTreeWidgetItem:
        item = QTreeWidgetItem([node.title, node.detail])
        item.setIcon(0, self._explorer_icon(node))
        item.setData(0, Qt.ItemDataRole.UserRole, node.entity_id or "")
        item.setData(1, Qt.ItemDataRole.UserRole, node.kind.value)
        item.setData(0, int(Qt.ItemDataRole.UserRole) + 1, node.description)
        item.setData(0, int(Qt.ItemDataRole.UserRole) + 2, node.related_id or "")
        item.setData(0, int(Qt.ItemDataRole.UserRole) + 3, node.retry_supported)
        item.setData(0, int(Qt.ItemDataRole.UserRole) + 4, node.replay_supported)
        item.setData(0, int(Qt.ItemDataRole.UserRole) + 5, list(node.tags))
        if node.declared_task is not None:
            item.setData(0, int(Qt.ItemDataRole.UserRole) + 6, node.declared_task)
        explanation, action = _selection_guidance(node.kind.value, node.detail)
        if node.kind.value == "group":
            action = _group_action(node.title)
        tooltip = (
            f"{explanation} Use {action} in the selection panel or double-click."
            if action
            else explanation
        )
        item.setToolTip(0, tooltip)
        if node.detail:
            item.setToolTip(1, node.detail)
        for child in node.children:
            item.addChild(self._tree_item(child))
        if not node.children:
            item.setChildIndicatorPolicy(
                QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicator
            )
        return item

    def _explorer_icon(self, node: ExplorerNode) -> QIcon:
        standard = QStyle.StandardPixmap
        if node.kind.value == "run":
            state = node.detail.partition(" · ")[0].casefold()
            run_icons = {
                "completed": standard.SP_DialogApplyButton,
                "failed": standard.SP_MessageBoxCritical,
                "cancelled": standard.SP_MessageBoxWarning,
                "interrupted": standard.SP_MessageBoxWarning,
                "pending": standard.SP_BrowserReload,
                "running": standard.SP_BrowserReload,
            }
            pixmap = run_icons.get(state, standard.SP_MessageBoxInformation)
        else:
            pixmap = {
                "group": standard.SP_DirIcon,
                "model": standard.SP_FileIcon,
                "model_revision": standard.SP_FileIcon,
                "dataset": standard.SP_DriveHDIcon,
                "analysis": standard.SP_CommandLink,
                "declared_task": standard.SP_MediaPlay,
                "analysis_version": standard.SP_FileDialogDetailedView,
                "variant": standard.SP_ArrowRight,
                "artifact": standard.SP_FileIcon,
                "run_component": standard.SP_FileDialogDetailedView,
                "results": standard.SP_FileDialogDetailedView,
                "result_view": standard.SP_FileIcon,
                "comparison": standard.SP_FileDialogContentsView,
            }.get(node.kind.value, standard.SP_FileIcon)
        return self.style().standardIcon(pixmap)

    def _open_tree_item(self, item: QTreeWidgetItem, _column: int) -> None:
        kind = item.data(1, Qt.ItemDataRole.UserRole)
        revision_id = item.data(0, Qt.ItemDataRole.UserRole)
        if kind == "declared_task":
            task = item.data(0, int(Qt.ItemDataRole.UserRole) + 6)
            if isinstance(task, DeclaredTask):
                self._launch_declared_task(task)
        elif (
            kind in {"model", "model_revision"}
            and isinstance(revision_id, str)
            and revision_id
        ):
            self.open_model_revision(revision_id)
        elif kind == "dataset" and isinstance(revision_id, str) and revision_id:
            self.open_dataset_revision(revision_id)
        elif kind == "analysis" and isinstance(revision_id, str) and revision_id:
            self.open_analysis_configuration(revision_id)
        elif (
            kind == "analysis_version" and isinstance(revision_id, str) and revision_id
        ):
            self._open_analysis_version(revision_id, item.text(0))
        elif kind == "variant" and isinstance(revision_id, str) and revision_id:
            parent = item.parent()
            if parent is not None:
                configuration_id = parent.data(0, Qt.ItemDataRole.UserRole)
                if isinstance(configuration_id, str) and configuration_id:
                    self.open_scenario_configuration(configuration_id, revision_id)
        elif kind == "run" and isinstance(revision_id, str) and revision_id:
            self.open_run_detail(revision_id)
        elif kind == "run_component" and isinstance(revision_id, str) and revision_id:
            section = item.data(0, int(Qt.ItemDataRole.UserRole) + 2)
            self.open_run_detail(
                revision_id, section if isinstance(section, str) else None
            )
        elif kind == "artifact":
            run_id = item.data(0, int(Qt.ItemDataRole.UserRole) + 2)
            if isinstance(run_id, str) and run_id:
                self.open_run_detail(run_id, "Artifacts")
        elif kind == "comparison":
            latest_revision = item.data(0, int(Qt.ItemDataRole.UserRole) + 2)
            if self._snapshot is not None and isinstance(latest_revision, str):
                self._open_saved_comparison(self._snapshot.root, latest_revision)
        elif kind in {"results", "result_view"}:
            section = item.data(0, int(Qt.ItemDataRole.UserRole) + 2)
            if isinstance(revision_id, str) and revision_id:
                self._open_simulation_result(
                    revision_id, section if isinstance(section, str) else None
                )
        elif kind == "library_draft" and isinstance(revision_id, str) and revision_id:
            self.open_model_revision(revision_id)
        elif kind == "library_version" and isinstance(revision_id, str) and revision_id:
            self._create_study_from_library_version(revision_id)

    def _open_analysis_version(self, version_id: str, label: str) -> None:
        if self._snapshot is None:
            return
        root = self._snapshot.root
        for index in range(self.tabs.count()):
            tab = self.tabs.widget(index)
            if (
                tab is not None
                and tab.property("analysis_version_id") == version_id
                and tab.property("analysis_version_study") == root
            ):
                self.tabs.setCurrentIndex(index)
                return
        try:
            version = self._analysis_editor_service.load_version(root, version_id)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open analysis version", str(error))
            return
        view = EffectiveSettingsView()
        view.setAccessibleName(f"Frozen analysis settings for {label}")
        view.show_settings(
            captured_settings(version.resolved, "Captured analysis version"),
            json.dumps(version.to_json(), indent=2),
            notice=version.configuration.name,
        )
        view.setProperty("analysis_version_id", version_id)
        view.setProperty("analysis_version_study", root)
        self.tabs.setCurrentIndex(self.tabs.addTab(view, label))

    def _open_simulation_result(self, run_id: str, section: str | None) -> None:
        self._request_run_presentation(run_id, section, "simulation")

    def _present_simulation_result(
        self,
        presentation: ResultPresentation,
        section: str | None,
        *,
        focus: bool = True,
    ) -> None:
        if self._snapshot is None or self._snapshot.root != presentation.root:
            return
        detail, result = presentation.detail, presentation.result
        run_id = detail.run.run_id
        if result is None:
            return
        result_widget = next(
            (
                widget
                for index in range(self.tabs.count())
                if isinstance(
                    widget := self.tabs.widget(index),
                    ScenarioResultWidget
                    | ForwardResultWidget
                    | EstimationResultWidget
                    | SensitivityResultWidget
                    | PosteriorPredictiveResultWidget,
                )
                and widget.model.result.run_id == run_id
                and widget.property("kinedym_current_result_study")
                == self._snapshot.root
            ),
            None,
        )
        if result_widget is None:
            result_widget = self._simulation_result_widget(
                result, _run_display_name(detail), presentation
            )
            result_widget.setAccessibleName("Simulation results")
            result_widget.setProperty("kinedym_current_result_id", run_id)
            result_widget.setProperty(
                "kinedym_current_result_study", self._snapshot.root
            )
            self.tabs.addTab(result_widget, f"Results: {_run_display_name(detail)}")
        if focus:
            self.tabs.setCurrentWidget(result_widget)
        self._select_simulation_section(result_widget, section)
        temporary = self._temporary_studies.get(presentation.root)
        if (
            temporary is not None
            and isinstance(result, ScenarioResult)
            and detail.integrity is IntegrityState.VERIFIED
            and detail.input_integrity is IntegrityState.VERIFIED
        ):
            temporary.run_id = run_id
            self._update_keep_study_action()

    @staticmethod
    def _select_simulation_section(
        result_widget: ScenarioResultWidget
        | ForwardResultWidget
        | EstimationResultWidget
        | SensitivityResultWidget
        | PosteriorPredictiveResultWidget,
        section: str | None,
    ) -> None:
        if section == "table":
            result_widget.views.setCurrentIndex(1)
        elif section == "diagnostics":
            result_widget.views.setCurrentIndex(0)
        elif section == "interactions" and isinstance(
            result_widget, SensitivityResultWidget
        ):
            result_widget.views.setCurrentWidget(result_widget.interaction_table)
        elif (
            section is not None
            and section.startswith("interaction:")
            and isinstance(result_widget, SensitivityResultWidget)
        ):
            pair_index = int(section.removeprefix("interaction:"))
            if 0 <= pair_index < result_widget.interaction_plots.count():
                result_widget.views.setCurrentWidget(result_widget.interaction_plots)
                result_widget.interaction_plots.setCurrentIndex(pair_index)
        elif (
            section is not None
            and section.startswith("plot:")
            and not isinstance(result_widget, EstimationResultWidget)
        ):
            plot_index = int(section.removeprefix("plot:"))
            if 0 <= plot_index < result_widget.plots.count():
                result_widget.views.setCurrentWidget(result_widget.plots)
                result_widget.plots.setCurrentIndex(plot_index)

    def _simulation_result_widget(
        self,
        result: SimulationResult,
        display_name: str,
        presentation: ResultPresentation,
    ) -> (
        ScenarioResultWidget
        | ForwardResultWidget
        | EstimationResultWidget
        | SensitivityResultWidget
        | PosteriorPredictiveResultWidget
    ):
        root = presentation.root
        widget: (
            ForwardResultWidget
            | EstimationResultWidget
            | SensitivityResultWidget
            | PosteriorPredictiveResultWidget
        )
        if isinstance(result, ScenarioResult):
            return ScenarioResultWidget(
                result,
                lambda: self._save_scenario_views(result, root=presentation.root),
                display_name=display_name,
                prepared=presentation.scenario_plots,
                deferred=True,
                export_data=lambda: self._export_result_csv(root, result, "trajectory"),
                compare=lambda: self._compare_from_result(presentation),
            )
        if isinstance(result, ForwardResult):
            widget = ForwardResultWidget(
                result,
                lambda: self._save_forward_views(result, root=presentation.root),
                display_name=display_name,
                prepared=presentation.forward_plots,
                deferred=True,
                compare=lambda: self._compare_from_result(presentation),
            )
            export = "retained members"
        elif isinstance(result, EstimationResult):
            widget = EstimationResultWidget(
                result,
                lambda: self._save_estimation_views(result, root=presentation.root),
                display_name=display_name,
                save_diagnostics=lambda variables: self._save_estimation_views(
                    result, variables, root=presentation.root
                ),
            )
            export = "posterior draws"
        elif isinstance(result, SensitivityResult):
            widget = SensitivityResultWidget(
                result,
                lambda: self._save_sensitivity_views(result, root=presentation.root),
                display_name=display_name,
            )
            export = "sensitivity indices"
        else:
            widget = PosteriorPredictiveResultWidget(
                result,
                lambda: self._save_posterior_predictive_views(result, root=root),
                display_name=display_name,
                prepared=presentation.predictive_plots,
                deferred=True,
            )
            export = "predictive draws"
        button = QPushButton(f"Export {export} CSV…")
        button.setAccessibleDescription(f"Export all {export} from the verified Run.")
        button.clicked.connect(lambda: self._export_result_csv(root, result, export))
        layout = widget.layout()
        assert isinstance(layout, QVBoxLayout)
        layout.insertWidget(1, button, alignment=Qt.AlignmentFlag.AlignLeft)
        return widget

    def open_analysis_configuration(self, configuration_id: str) -> None:
        if self._snapshot is None:
            return
        with StudyRepository.open(self._snapshot.root) as repository:
            draft = (
                repository.get_analysis_draft(configuration_id)
                if (repository.get_configuration(configuration_id) is not None)
                else None
            )
            configuration = None if draft is None else draft.configuration
        if configuration is None or draft is None:
            QMessageBox.critical(
                self, "Could not open Analysis", "The saved analysis no longer exists."
            )
            return
        if configuration.kind is AnalysisKind.SCENARIO:
            self.open_scenario_configuration(configuration_id)
            return
        with StudyRepository.open(self._snapshot.root) as repository:
            repository.set_active_configuration(configuration_id)
        self._display(self._service.open_study(self._snapshot.root))
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, DeclaredAnalysisWidget)
                and widget.configuration_id == configuration_id
            ):
                self.tabs.setCurrentIndex(index)
                return
        configuration_issue: str | None = None
        native_tolerance_summary: tuple[str, ...] = ()
        numerical_guidance: tuple[str, ...] = ()
        settings: tuple[EffectiveSetting, ...] = ()
        setting_sources: tuple[SourceFile, ...] = ()
        technical = ""
        inputs: tuple[SnapshotSource, ...] = ()
        estimation_preview: EstimationAnalysisPreview | None = None
        estimation_worker_limit = None
        sobol_replication = None
        sensitivity_design_summary: tuple[str, ...] = ()
        morris_available = False
        morris_confirmation = None
        numerical_settings = None
        numerical_declarations: tuple[ForwardNumericalSettingIR, ...] = ()
        if configuration.kind in {
            AnalysisKind.ENSEMBLE,
            AnalysisKind.MONTE_CARLO,
            AnalysisKind.SENSITIVITY,
        }:
            try:
                forward_preview = ForwardAnalysisConfigurationService().resolve(
                    self._snapshot.root, configuration.configuration_id
                )
                engine = forward_preview.configuration.engine
                numerical_settings = engine.options
                numerical_declarations = forward_preview.descriptor.numerical_settings
                settings = forward_settings(
                    configuration,
                    forward_preview.configuration,
                    forward_preview.descriptor,
                )
                setting_sources = forward_preview.descriptor.setting_sources
                technical = forward_preview.canonical_json
                inputs = forward_preview.sources
                replicate_plan = forward_preview.descriptor.sobol_replication
                sobol_replication = forward_preview.replication
                morris_available = forward_preview.descriptor.method == "morris"
                morris_confirmation = forward_preview.confirmation
                confirmation_plan = forward_preview.descriptor.morris_confirmation
                if confirmation_plan is not None:
                    sensitivity_design_summary = confirmation_plan.summary
                elif replicate_plan is not None:
                    effective_workers = min(
                        forward_preview.descriptor.sobol_workers,
                        replicate_plan.replicates,
                    )
                    sensitivity_design_summary = (
                        *replicate_plan.summary,
                        "Requested workers: "
                        f"{forward_preview.descriptor.sobol_workers}; "
                        "effective workers: "
                        f"{effective_workers}.",
                    )
                elif forward_preview.descriptor.morris_design is not None:
                    sensitivity_design_summary = (
                        forward_preview.descriptor.morris_design.summary
                    )
                elif forward_preview.descriptor.sobol_design is not None:
                    sensitivity_design_summary = (
                        forward_preview.descriptor.sobol_design.summary
                    )
                if forward_preview.descriptor.grouping is not None:
                    sensitivity_design_summary += (
                        forward_preview.descriptor.grouping.summary
                    )
            except (OSError, ValueError, RuntimeError) as error:
                configuration_issue = str(error)
        elif configuration.kind is AnalysisKind.ESTIMATION:
            try:
                estimation_preview = EstimationAnalysisConfigurationService().resolve(
                    self._snapshot.root, configuration.configuration_id
                )
                descriptor = estimation_preview.descriptor
                native_tolerance_summary = descriptor.native_tolerance_summary
                numerical_guidance = descriptor.numerical_guidance
                estimation_worker_limit = estimation_chain_count(
                    dict(descriptor.sampler_options)
                )
            except (OSError, ValueError, RuntimeError) as error:
                configuration_issue = str(error)
        elif configuration.kind is AnalysisKind.POSTERIOR_PREDICTIVE:
            try:
                prediction = PosteriorPredictiveConfigurationService().resolve(
                    self._snapshot.root, configuration.configuration_id
                )
                settings = (
                    *captured_settings(
                        prediction.configuration,
                        "Saved prediction",
                        time_unit=prediction.time_unit,
                    ),
                    EffectiveSetting(
                        "Posterior samples", "Verified estimation Run", "Study binding"
                    ),
                )
                technical = prediction.canonical_json
                inputs = prediction.sources
            except (OSError, ValueError, RuntimeError) as error:
                configuration_issue = str(error)
        view = DeclaredAnalysisWidget(
            configuration,
            self._model_display_name(configuration.model_revision_id),
            configuration_issue,
            configuration_generation=draft.generation,
            native_tolerance_summary=native_tolerance_summary,
            sensitivity_design_summary=sensitivity_design_summary,
            morris_available=morris_available,
            morris_confirmation=morris_confirmation,
            numerical_settings=numerical_settings,
            numerical_guidance=numerical_guidance,
            numerical_declarations=numerical_declarations,
            estimation_worker_limit=estimation_worker_limit,
            sobol_replication=sobol_replication,
        )
        view.effective_settings.open_source = self._open_setting_source
        if estimation_preview is not None:
            view.show_estimation_settings(estimation_preview, draft=False)
        elif settings:
            view.effective_settings.show_settings(
                (
                    *settings,
                    *(
                        EffectiveSetting(
                            "Dataset", source.logical_path, "Study binding"
                        )
                        for source in inputs
                        if source.role is InputRole.DATASET
                    ),
                ),
                technical,
                sources=setting_sources,
                notice="Saved analysis settings",
            )
        elif configuration_issue is not None:
            view.effective_settings.show_issue(
                "Resolve the input issue to inspect settings."
            )
        view.run_button.clicked.connect(self.run_active_analysis)
        view.inspect_inputs_button.clicked.connect(
            lambda: self._inspect_declared_inputs(view)
        )
        view.edit_settings_button.clicked.connect(
            lambda: self._edit_estimation_settings(view)
        )
        view.review_forward_settings_button.clicked.connect(
            lambda: self._review_forward_settings(view)
        )
        model_revision_id = configuration.model_revision_id
        view.reuse_model_button.clicked.connect(
            lambda _checked=False: self._create_analysis(
                model_revision_id=model_revision_id
            )
        )
        index = self.tabs.addTab(view, configuration.name)
        self.tabs.setCurrentIndex(index)
        view.confirmation_changed.connect(
            lambda: self._preview_morris_confirmation(view)
        )

    def _review_forward_settings(self, view: DeclaredAnalysisWidget) -> None:
        if self._snapshot is None or view.configuration_generation is None:
            return
        root = self._snapshot.root
        revision_id = view.model_revision_id
        generation = view.configuration_generation
        model = self._matching_model_editor(revision_id)
        service = ForwardAnalysisConfigurationService()
        try:
            pending = view.run_overrides()
            saved = self._editor_service.load_revision(root, revision_id)
            source = SourceFile(
                saved.filename, saved.text if model is None else model.toPlainText()
            )
            with StudyRepository.open(root) as repository:
                configuration = repository.get_analysis_draft(
                    view.configuration_id, expected_generation=generation
                ).configuration
                effective = transient_configuration(configuration, pending)
                authored = tuple(
                    item
                    for item in effective.values
                    if item.name in FORWARD_SOURCE_SETTINGS
                )
                if not authored:
                    self.statusBar().showMessage(
                        "Change a numerical setting to review its source edit."
                    )
                    return
                baseline, baseline_plan = service.inspect_resolved_configuration(
                    repository, effective, source_text=source.text
                )
                proposed = forward_settings_source(
                    source,
                    configuration.kind.value,
                    view.task_name,
                    baseline.descriptor.time_unit,
                    authored,
                    backend="lsoda"
                    if baseline.configuration.engine.solver == "native-lsoda"
                    else "scipy",
                )
                remaining = replace(
                    configuration,
                    values=tuple(
                        item
                        for item in configuration.values
                        if item.name not in FORWARD_SOURCE_SETTINGS
                    ),
                )
                run_controls = tuple(
                    item for item in pending if item.name not in FORWARD_SOURCE_SETTINGS
                )
                candidate, plan = service.inspect_resolved_configuration(
                    repository,
                    transient_configuration(remaining, run_controls),
                    source_text=proposed,
                )
            if (
                candidate.configuration != baseline.configuration
                or plan.to_json() != baseline_plan.to_json()
            ):
                raise ValueError(
                    "The proposed source changed the resolved forward inputs."
                )
            if not self._approve_scenario_source(
                "Review forward source changes",
                f"Save a new model revision and use its settings for {view.task_name}.",
                saved.text,
                proposed,
            ):
                return
            if (
                self._snapshot is None
                or self._snapshot.root != root
                or self.tabs.indexOf(view) < 0
                or self._matching_model_editor(revision_id) is not model
                or (
                    model is not None
                    and (model.isReadOnly() or model.toPlainText() != source.text)
                )
                or view.run_overrides() != pending
            ):
                raise ValueError(
                    "The analysis or model changed. Review the source again."
                )
            revision = self._editor_service.save_revision(
                root,
                saved.filename,
                proposed,
                revision_id,
                bind_analysis=AnalysisDraft(remaining, generation),
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not save forward source", str(error))
            return
        self._apply_saved_scenario_source(model, revision, proposed)
        self.tabs.removeTab(self.tabs.indexOf(view))
        view.deleteLater()
        self.open_analysis_configuration(view.configuration_id)
        refreshed = self.tabs.currentWidget()
        if (
            isinstance(refreshed, DeclaredAnalysisWidget)
            and refreshed.scramble_workers is not None
        ):
            for setting in run_controls:
                if setting.name == REPLICATION_WORKERS and isinstance(
                    setting.value, int
                ):
                    refreshed.scramble_workers.setValue(setting.value)
        self.statusBar().showMessage("Saved the forward settings in the model source.")

    def _edit_estimation_settings(self, view: DeclaredAnalysisWidget) -> None:
        if self._snapshot is None or view.kind is not AnalysisKind.ESTIMATION:
            return
        root = self._snapshot.root
        self.open_model_revision(view.model_revision_id)
        editor = self.active_model_editor()
        if (
            editor is None
            or editor.revision_id != view.model_revision_id
            or editor.study_root != root
            or editor.isReadOnly()
        ):
            return
        self.tabs.setCurrentWidget(view)
        source = SourceFile(editor.filename, editor.toPlainText())
        try:
            draft = EstimationSettingsEdit.read(source, view.task_name)
            overrides = view.run_overrides()

            def inspect(
                text: str,
            ) -> tuple[EstimationAnalysisPreview, EstimationPreflight]:
                return EstimationAnalysisConfigurationService().inspect_resolved_inputs(
                    root,
                    view.configuration_id,
                    source_text=text,
                    expected_generation=view.configuration_generation,
                    run_overrides=overrides,
                )

            dialog = EstimationSettingsDialog(
                draft, view.estimation_solver, view.estimation_time_unit, inspect, self
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not edit scientific settings", str(error))
            return
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        inspection = dialog.inspection
        edits = dialog.edits
        dialog.deleteLater()
        if not accepted or inspection is None:
            return
        try:
            with StudyRepository.open(root) as repository:
                current = repository.get_analysis_draft(
                    view.configuration_id,
                    expected_generation=view.configuration_generation,
                )
            if (
                self._snapshot is None
                or self._snapshot.root != root
                or self.tabs.indexOf(editor) < 0
                or self.tabs.indexOf(view) < 0
                or editor.isReadOnly()
                or editor.filename != source.filename
                or editor.toPlainText() != source.text
                or editor.revision_id != current.configuration.model_revision_id
            ):
                raise ValueError("The model draft changed. Review the settings again.")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(
                self, "Could not apply scientific settings", str(error)
            )
            return
        document = editor.document()
        cursor = QTextCursor(document)
        cursor.beginEditBlock()
        for edit in reversed(edits):
            cursor.setPosition(_document_position(document, edit.span.start))
            cursor.setPosition(
                _document_position(document, edit.span.end),
                QTextCursor.MoveMode.KeepAnchor,
            )
            cursor.insertText(edit.replacement)
        cursor.endEditBlock()
        preview, plan = inspection
        view.show_estimation_settings(preview, draft=True)
        view.input_preflight.hide()
        view.effective_settings.show_preflight_details(
            json.dumps(plan.to_json(), indent=2)
        )
        self.statusBar().showMessage(
            "Applied the reviewed settings to the model draft."
        )

    def _inspect_declared_inputs(self, view: DeclaredAnalysisWidget) -> None:
        if self._snapshot is None or view.kind is AnalysisKind.POSTERIOR_PREDICTIVE:
            return
        root = self._snapshot.root
        configuration_id = view.configuration_id
        source_text = self._open_model_source(view.model_revision_id)
        generation = view.configuration_generation
        estimation = view.kind is AnalysisKind.ESTIMATION
        view.input_preflight.show()
        try:
            overrides = view.run_overrides()
        except ValueError as error:
            view.input_preflight.setPlainText(str(error))
            return

        def inspect() -> (
            tuple[EstimationAnalysisPreview, EstimationPreflight] | ForwardPreflight
        ):
            if estimation:
                return EstimationAnalysisConfigurationService().inspect_resolved_inputs(
                    root,
                    configuration_id,
                    source_text=source_text,
                    expected_generation=generation,
                    run_overrides=overrides,
                )
            return ForwardAnalysisConfigurationService().inspect_inputs(
                root,
                configuration_id,
                source_text=source_text,
                expected_generation=generation,
                run_overrides=overrides,
            )

        view.inspect_inputs_button.setEnabled(False)
        view.input_preflight.setPlainText("Checking model and dataset bindings…")
        job = BackgroundTask(inspect, view)
        job.finished.connect(
            lambda: self._show_declared_preflight(view, job, source_text)
        )

    def _show_declared_preflight(
        self,
        view: DeclaredAnalysisWidget,
        job: BackgroundTask[
            tuple[EstimationAnalysisPreview, EstimationPreflight] | ForwardPreflight
        ],
        source_text: str | None,
    ) -> None:
        view.inspect_inputs_button.setEnabled(True)
        inspection = job.value
        if source_text != self._open_model_source(view.model_revision_id):
            view.input_preflight.setPlainText(
                "The model changed during inspection. Inspect Inputs again."
            )
            job.deleteLater()
            return
        plan: EstimationPreflight | ForwardPreflight | None
        if isinstance(inspection, tuple):
            preview, plan = inspection
            view.show_estimation_settings(preview, draft=source_text is not None)
        else:
            plan = inspection
        source_summary = (
            "Source read from the open model editor."
            if source_text is not None
            else "Source read from the saved model revision."
        )
        if plan is None:
            message = job.error or "Analysis inputs are unavailable."
            if job.error_category is not None:
                message = f"{job.error_category.label} · {message}"
            view.input_preflight.setPlainText(message)
        elif isinstance(plan, ForwardPreflight):
            dataset = plan.parameter_input
            lines = [
                f"{plan.task} · {plan.model}",
                source_summary,
                f"{plan.integrator} ({plan.backend})",
                f"Result · {plan.result_shape.replace('_', ' ')}",
                f"{plan.member_count:,} model evaluations · {plan.grid_kind} "
                f"metric grid [{plan.time_unit}]",
            ]
            if dataset is not None:
                lines.extend(
                    (
                        dataset.logical_path,
                        f"{dataset.row_count:,} rows · " + ", ".join(dataset.columns),
                    )
                )
            view.input_preflight.setPlainText("\n".join(lines))
        else:
            view.input_preflight.setPlainText(
                "\n".join(
                    (
                        f"{plan.task} · {plan.model}",
                        source_summary,
                        f"{plan.sampler} · {plan.integrator} ({plan.solver})",
                        "Result · posterior",
                        f"{plan.observation_count:,} observations at "
                        f"{len(plan.observation_times):,} distinct times "
                        f"[{plan.time_unit}]",
                        *(binding.logical_path for binding in plan.inputs),
                        *(
                            f"{source.path} · time column {source.time_column} "
                            f"[{source.time_unit or plan.time_unit}] · "
                            + ", ".join(
                                f"{mapping.output} from {mapping.column}"
                                for mapping in source.observations
                            )
                            for source in plan.observation_sources
                        ),
                        *(
                            f"Dose schedule {schedule.event} · "
                            f"{schedule.source.path} · {schedule.row_count:,} rows · "
                            f"time {schedule.source.time_column} "
                            f"[{schedule.source.time_unit or plan.time_unit}] · "
                            f"dose {schedule.source.value_column} · "
                            f"individual {schedule.source.level_mapping.column}"
                            for schedule in plan.dose_schedules
                        ),
                    )
                )
            )
        if plan is not None:
            view.effective_settings.show_preflight_details(
                json.dumps(plan.to_json(), indent=2)
            )
        job.deleteLater()

    def _preview_morris_confirmation(self, widget: DeclaredAnalysisWidget) -> None:
        if self._snapshot is None or self.tabs.indexOf(widget) < 0:
            return
        try:
            preview = ForwardAnalysisConfigurationService().resolve_inputs(
                self._snapshot.root,
                widget.configuration_id,
                source_text=self._open_model_source(widget.model_revision_id),
                run_overrides=widget.run_overrides(),
            )
            plan = preview.descriptor.morris_confirmation
            widget.confirmation_preview.setText(
                "Current Run estimate:\n" + "\n".join(confirmation_cost_summary(plan))
                if plan is not None
                else "Legacy Morris mode; no independent confirmation requested."
            )
            widget.run_button.setEnabled(True)
        except (OSError, ValueError, RuntimeError) as error:
            widget.confirmation_preview.setText(str(error))
            widget.run_button.setEnabled(False)

    def open_dataset_revision(self, revision_id: str) -> None:
        if self._snapshot is None:
            return
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                widget is not None
                and widget.property("kinedym_dataset_id") == revision_id
            ):
                self.tabs.setCurrentIndex(index)
                return
        try:
            with StudyRepository.open(self._snapshot.root) as repository:
                revision = repository.get_dataset_revision(revision_id)
                if revision is None:
                    raise RuntimeError("The dataset snapshot no longer exists.")
                path = repository.root / revision.source_path
                content = path.read_bytes()
            invalid = (
                len(content) != revision.byte_count
                or sha256_bytes(content) != revision.sha256
            )
            if invalid:
                raise RuntimeError("The dataset snapshot failed its integrity check.")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open Data", str(error))
            return
        view = DatasetDetailWidget(
            revision.name,
            revision.source_path,
            revision.byte_count,
            revision.sha256,
            content,
        )
        view.setProperty("kinedym_dataset_id", revision_id)
        index = self.tabs.addTab(view, revision.name)
        self.tabs.setCurrentIndex(index)

    def open_run_detail(self, run_id: str, section: str | None = None) -> None:
        self._request_run_presentation(run_id, section, "detail")

    def _request_run_presentation(
        self, run_id: str, section: str | None, purpose: str
    ) -> None:
        if self._snapshot is None:
            return
        root = self._snapshot.root
        self._result_focus_generation += 1
        generation = self._result_focus_generation
        key = (root, run_id)
        self._run_requests[key] = (purpose, section, generation)
        if key in self._run_inspections:
            return
        property_name = (
            "kinedym_run_id" if purpose == "detail" else "kinedym_current_result_id"
        )
        root_property = (
            "kinedym_run_study"
            if purpose == "detail"
            else "kinedym_current_result_study"
        )
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                widget is not None
                and widget.property(property_name) == run_id
                and widget.property(root_property) == root
            ):
                self.tabs.setCurrentIndex(index)
                if purpose == "simulation" and isinstance(
                    widget,
                    ScenarioResultWidget
                    | ForwardResultWidget
                    | EstimationResultWidget
                    | SensitivityResultWidget
                    | PosteriorPredictiveResultWidget,
                ):
                    self._select_simulation_section(widget, section)
                else:
                    _select_named_tab(widget, section)
                self._run_requests.pop(key, None)
                return
        loader = self._result_loader()
        job = BackgroundTask(lambda: loader.presentation(root, run_id), self)
        self._run_inspections[key] = job
        job.finished.connect(lambda: self._run_inspection_finished(key))
        self.statusBar().showMessage("Verifying inputs and loading Run results…")

    def _run_inspection_finished(self, key: tuple[str, str]) -> None:
        job = self._run_inspections.pop(key, None)
        request = self._run_requests.pop(key, None)
        if job is None:
            return
        job.close()
        job.deleteLater()
        if request is None or self._snapshot is None or self._snapshot.root != key[0]:
            return
        purpose, section, generation = request
        focus = generation == self._result_focus_generation
        if job.error is not None:
            if focus:
                QMessageBox.critical(self, "Could not open Run", job.error)
        elif job.value is not None:
            if purpose == "simulation":
                self._present_simulation_result(job.value, section, focus=focus)
            else:
                self._present_run_detail(
                    job.value.detail, section, job.value, focus=focus
                )
            if focus:
                self.statusBar().showMessage("Run inputs and results verified.")

    def _present_run_detail(
        self,
        detail: RunDetail,
        section: str | None,
        presentation: ResultPresentation,
        *,
        focus: bool = True,
    ) -> None:
        view = self._run_detail_widget(detail, presentation.result, presentation)
        view.setProperty("kinedym_run_id", detail.run.run_id)
        view.setProperty("kinedym_run_study", presentation.root)
        index = self.tabs.addTab(view, _run_display_name(detail))
        if focus:
            self.tabs.setCurrentIndex(index)
        _select_named_tab(view, section)

    def compare_selected_runs(self) -> None:
        if self._snapshot is None:
            return
        run_ids = tuple(
            entity_id
            for item in self.history_explorer.selectedItems()
            if item.data(1, Qt.ItemDataRole.UserRole) == "run"
            and isinstance(entity_id := item.data(0, Qt.ItemDataRole.UserRole), str)
            and entity_id
        )
        if len(run_ids) != 2:
            QMessageBox.information(
                self,
                "Compare Runs",
                "Select exactly two Runs in the History panel.",
            )
            return
        self._compare_runs(self._snapshot.root, run_ids[0], run_ids[1])

    def _compare_runs(
        self,
        root: str,
        baseline_id: str,
        variant_id: str,
        alignment: Alignment = Alignment.NATIVE,
    ) -> None:
        if (
            self._snapshot is None
            or self._snapshot.root != root
            or baseline_id == variant_id
        ):
            return
        # Native comparisons keep their original key; interpolated ones are
        # separate tabs so both views can be inspected side by side.
        suffix = "" if alignment is Alignment.NATIVE else f"|{alignment.value}"
        comparison_key = f"{baseline_id}|{variant_id}{suffix}"
        if self._focus_comparison_tab(root, comparison_key):
            return
        key = (root, baseline_id, f"{variant_id}{suffix}")
        if key in self._comparison_jobs:
            return
        detail_service = self._run_detail_service
        scenario_comparison_service = self._comparison_service
        forward_comparison_service = self._forward_comparison_service
        self._start_comparison_job(
            key,
            comparison_key,
            lambda: load_comparison(
                root,
                baseline_id,
                variant_id,
                detail_service,
                scenario_comparison_service,
                forward_comparison_service,
                alignment,
            ),
        )
        self.statusBar().showMessage(
            "Verifying retained Runs and preparing comparison…"
        )

    def _compare_from_result(self, presentation: ResultPresentation) -> None:
        if self._snapshot is None or self._snapshot.root != presentation.root:
            return
        detail = presentation.detail
        run = detail.run
        self.open_run_history(
            baseline=HistoryEntry(
                run.run_id,
                _run_display_name(detail),
                run.created_at,
                detail.configuration_name,
                run.state,
                None if detail.user_metadata is None else detail.user_metadata.notes,
                run.request_sha256,
                configuration_id=run.configuration_id,
            )
        )

    def compare_selected_settings(self) -> None:
        if self._snapshot is None:
            return
        run_ids = tuple(
            entity_id
            for item in self.history_explorer.selectedItems()
            if item.data(1, Qt.ItemDataRole.UserRole) == "run"
            and isinstance(entity_id := item.data(0, Qt.ItemDataRole.UserRole), str)
            and entity_id
        )
        if len(run_ids) != 2:
            QMessageBox.information(
                self,
                "Compare Settings",
                "Select exactly two Runs in the History panel.",
            )
            return
        self._compare_settings(self._snapshot.root, run_ids[0], run_ids[1])

    def _compare_settings(self, root: str, baseline_id: str, variant_id: str) -> None:
        self._compare_settings_sources(
            root,
            (SettingsSourceKind.RUN, baseline_id),
            (SettingsSourceKind.RUN, variant_id),
        )

    def compare_active_analysis_versions(self) -> None:
        editor = self.active_scenario_editor()
        if editor is None or editor.study_root is None or self._snapshot is None:
            return
        root = editor.study_root
        chosen: list[str] = []
        for role in ("baseline", "variant"):
            dialog = HistorySelectionDialog(
                root,
                HistoryQuery(HistoryKind.ANALYSIS_VERSIONS, editor.configuration_id),
                self,
            )
            dialog.setWindowTitle(f"Choose the {role} named version")
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            selected = dialog.selected_entry
            dialog.browser.close_requests()
            dialog.deleteLater()
            if not accepted or selected is None:
                return
            if selected.entity_id in chosen:
                QMessageBox.information(
                    self,
                    "Compare Named Versions",
                    "Choose two different named versions.",
                )
                return
            chosen.append(selected.entity_id)
        if self._snapshot is not None and self._snapshot.root == root:
            self._compare_settings_sources(
                root,
                (SettingsSourceKind.ANALYSIS_VERSION, chosen[0]),
                (SettingsSourceKind.ANALYSIS_VERSION, chosen[1]),
            )

    def _compare_settings_sources(
        self,
        root: str,
        baseline: tuple[SettingsSourceKind, str],
        variant: tuple[SettingsSourceKind, str],
    ) -> None:
        if self._snapshot is None or self._snapshot.root != root or baseline == variant:
            return
        tab_key = f"{baseline[0].value}:{baseline[1]}|{variant[0].value}:{variant[1]}"
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, SettingsComparisonWidget)
                and widget.property("kinedym_settings_key") == tab_key
                and widget.property("kinedym_settings_study") == root
            ):
                self.tabs.setCurrentIndex(index)
                return
        key = (
            root,
            f"{baseline[0].value}:{baseline[1]}",
            f"{variant[0].value}:{variant[1]}",
        )
        if key in self._settings_jobs:
            return
        service = self._settings_comparison_service
        job = SettingsComparisonJob(
            lambda: service.compare(root, baseline, variant),
            tab_key,
            self,
        )
        self._settings_jobs[key] = job
        job.finished.connect(lambda: self._settings_finished(key))
        self.statusBar().showMessage("Verifying captured settings…")

    def _settings_finished(self, key: tuple[str, str, str]) -> None:
        job = self._settings_jobs.pop(key, None)
        if job is None:
            return
        job.close()
        job.deleteLater()
        if self._snapshot is None or self._snapshot.root != key[0]:
            return
        if job.error is not None:
            QMessageBox.critical(self, "Could not compare settings", job.error)
        elif job.value is not None:
            self._present_settings(key[0], job.tab_key, job.value)
            self.statusBar().showMessage("Verified settings comparison ready.")

    def _present_settings(
        self, root: str, tab_key: str, comparison: SettingsComparison
    ) -> None:
        view = SettingsComparisonWidget(comparison)
        view.setProperty("kinedym_settings_key", tab_key)
        view.setProperty("kinedym_settings_study", root)
        title = f"Settings: {comparison.baseline.name} ↔ {comparison.variant.name}"
        self.tabs.setCurrentIndex(self.tabs.addTab(view, title))

    def _schedule_run_indexing(self, snapshot: StudyExplorerSnapshot) -> None:
        state = (snapshot.root, snapshot.run_count)
        if self._index_job is not None or self._indexed_state == state:
            return
        job = RunIndexJob(snapshot.root, self._run_facts_service, self)
        self._index_job = job
        job.finished.connect(lambda: self._run_indexing_finished(job, state))

    def _run_indexing_finished(self, job: RunIndexJob, state: tuple[str, int]) -> None:
        if self._index_job is not job:
            return
        self._index_job = None
        job.close()
        job.deleteLater()
        if self._snapshot is None or self._snapshot.root != state[0]:
            return
        self._indexed_state = state
        current = self.tabs.currentWidget()
        if (
            job.value is not None
            and job.value.indexed
            and isinstance(current, HistoryBrowserWidget)
            and current.query.kind is HistoryKind.RUNS
        ):
            self.statusBar().showMessage(
                f"Indexed {len(job.value.indexed)} Runs for history filters."
            )
        if self._snapshot.run_count != state[1]:
            self._schedule_run_indexing(self._snapshot)

    def _stop_run_indexing(self) -> None:
        if self._index_job is not None:
            self._index_job.close(drain=self._is_temporary_study(self._index_job.root))
            self._index_job.deleteLater()
            self._index_job = None
        self._indexed_state = None

    def _discard_settings_jobs(self) -> None:
        for job in self._settings_jobs.values():
            job.close()
            job.deleteLater()
        self._settings_jobs.clear()

    def open_saved_comparison(self) -> None:
        if self._snapshot is None:
            return
        root = self._snapshot.root
        dialog = HistorySelectionDialog(
            root, HistoryQuery(HistoryKind.COMPARISON_REVISIONS), self
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        entry = dialog.selected_entry
        dialog.browser.close_requests()
        dialog.deleteLater()
        if accepted and entry is not None:
            self._open_saved_comparison(root, entry.entity_id)

    def _open_saved_comparison(self, root: str, revision_id: str) -> None:
        if self._snapshot is None or self._snapshot.root != root:
            return
        comparison_key = f"revision:{revision_id}"
        if self._focus_comparison_tab(root, comparison_key):
            return
        key = (root, "revision", revision_id)
        if key in self._comparison_jobs:
            return
        service = self._saved_comparison_service
        self._start_comparison_job(
            key,
            comparison_key,
            lambda: service.load(root, revision_id),
        )
        self.statusBar().showMessage("Verifying saved comparison evidence…")

    def _save_comparison(
        self, view: ScenarioComparisonWidget | ForwardComparisonWidget
    ) -> None:
        root = view.property("kinedym_comparison_study")
        comparison_key = view.property("kinedym_comparison_key")
        if (
            self._snapshot is None
            or root != self._snapshot.root
            or not isinstance(comparison_key, str)
        ):
            QMessageBox.information(
                self,
                "Save Comparison",
                "Open this comparison's Study before saving it.",
            )
            return
        key = (root, "save", comparison_key)
        if key in self._comparison_jobs:
            return
        comparison = view.comparison
        kind = (
            ComparisonKind.FORWARD
            if isinstance(comparison, ForwardComparison)
            else ComparisonKind.SCENARIO
        )
        try:
            choices = self._saved_comparison_service.choices(root, kind)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not save comparison", str(error))
            return
        reference = view.save_bar.reference
        dialog = SaveComparisonDialog(
            choices,
            self,
            current_comparison_id=(
                None if reference is None else reference.comparison.comparison_id
            ),
            suggested_name=self.tabs.tabText(self.tabs.indexOf(view)),
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        comparison_id = dialog.comparison_id
        name = None if comparison_id is not None else dialog.comparison_name
        notes = dialog.comparison_notes
        dialog.deleteLater()
        if not accepted or self._snapshot is None or self._snapshot.root != root:
            return
        baseline_id = comparison.baseline_run_id
        variant_id = comparison.variant_run_id
        alignment = (
            comparison.alignment
            if isinstance(comparison, ScenarioComparison)
            else Alignment.NATIVE
        )
        view.save_bar.set_saving(True)
        service = self._saved_comparison_service
        self._start_comparison_job(
            key,
            comparison_key,
            lambda: service.save(
                root,
                baseline_id,
                variant_id,
                name=name,
                notes=notes,
                comparison_id=comparison_id,
                alignment=alignment,
            ),
        )
        self.statusBar().showMessage("Verifying Runs and saving comparison…")

    def _focus_comparison_tab(self, root: str, comparison_key: str) -> bool:
        view = self._comparison_tab(root, comparison_key)
        if view is None:
            return False
        self.tabs.setCurrentWidget(view)
        return True

    def _comparison_tab(
        self, root: str, comparison_key: str
    ) -> ScenarioComparisonWidget | ForwardComparisonWidget | None:
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, ScenarioComparisonWidget | ForwardComparisonWidget)
                and widget.property("kinedym_comparison_key") == comparison_key
                and widget.property("kinedym_comparison_study") == root
            ):
                return widget
        return None

    def _start_comparison_job(
        self,
        key: tuple[str, str, str],
        comparison_key: str,
        task: Callable[[], ComparisonPresentation],
    ) -> None:
        job = ComparisonJob(task, comparison_key, self)
        self._comparison_jobs[key] = job
        job.finished.connect(lambda: self._comparison_finished(key))

    def _comparison_finished(self, key: tuple[str, str, str]) -> None:
        job = self._comparison_jobs.pop(key, None)
        if job is None:
            return
        job.close()
        job.deleteLater()
        root = key[0]
        saving = key[1] == "save"
        view = self._comparison_tab(root, job.tab_key) if saving else None
        if view is not None:
            view.save_bar.set_saving(False)
        if self._snapshot is None or self._snapshot.root != root:
            return
        if job.error is not None:
            QMessageBox.critical(
                self,
                "Could not save comparison" if saving else "Could not compare Runs",
                job.error,
            )
        elif job.value is not None and saving:
            saved = job.value.saved
            if saved is None:
                return
            if view is not None:
                # The saved revision now names this tab; reopening it focuses here.
                view.setProperty(
                    "kinedym_comparison_key", f"revision:{saved.revision.revision_id}"
                )
                view.save_bar.show_saved(saved)
                self.tabs.setTabText(self.tabs.indexOf(view), saved.comparison.name)
            self.statusBar().showMessage(f"Saved comparison “{saved.comparison.name}”.")
            self._refresh_explorer(root)
        elif job.value is not None:
            self._present_comparison(root, job.tab_key, job.value)
            self.statusBar().showMessage("Verified Run comparison ready.")

    def _present_comparison(
        self, root: str, comparison_key: str, presentation: ComparisonPresentation
    ) -> None:
        first_name = presentation.baseline_name
        second_name = presentation.variant_name
        comparison = presentation.comparison
        view: ScenarioComparisonWidget | ForwardComparisonWidget
        if isinstance(comparison, ForwardComparison):
            view = ForwardComparisonWidget(comparison, first_name, second_name)
        else:
            view = ScenarioComparisonWidget(comparison, first_name, second_name)
        layout = view.layout()
        assert isinstance(layout, QVBoxLayout)
        layout.insertWidget(1, ComparisonInputHeader(presentation))
        view.setProperty("kinedym_comparison_key", comparison_key)
        view.setProperty("kinedym_comparison_study", root)
        title = f"{first_name} ↔ {second_name}"
        if presentation.saved is not None:
            view.save_bar.show_saved(presentation.saved)
            title = presentation.saved.comparison.name
        view.save_bar.save_button.clicked.connect(lambda: self._save_comparison(view))
        if isinstance(view, ScenarioComparisonWidget):
            view.alignment_requested.connect(
                lambda value: self._compare_runs(
                    root,
                    comparison.baseline_run_id,
                    comparison.variant_run_id,
                    Alignment(value),
                )
            )
        index = self.tabs.addTab(view, title)
        self.tabs.setCurrentIndex(index)

    def _run_detail_widget(
        self,
        detail: RunDetail,
        result: (
            ScenarioResult
            | ForwardResult
            | EstimationResult
            | SensitivityResult
            | PosteriorPredictiveResult
            | None
        ),
        presentation: ResultPresentation,
    ) -> QWidget:
        tabs = QTabWidget()
        display_name = _run_display_name(detail)
        tabs.setAccessibleName(f"Run detail for {display_name}")
        summary = QTextBrowser()
        summary.setPlainText(
            _run_summary(
                detail, result if isinstance(result, EstimationResult) else None
            )
        )
        if isinstance(result, ScenarioResult):
            edit_button = QPushButton("Create analysis from Run…")
            edit_button.setAccessibleDescription(
                "Create an analysis from this Run's verified inputs and results."
            )
            run_id = detail.run.run_id
            edit_button.clicked.connect(
                lambda _checked=False: self._make_run_editable(run_id)
            )
            tabs.setCornerWidget(edit_button, Qt.Corner.TopRightCorner)
        tabs.addTab(summary, "Summary")
        inputs = EffectiveSettingsView()
        resolved = detail.resolved_configuration
        manifest = detail.input_manifest
        if resolved is None or manifest is None:
            inputs.show_issue(
                f"Frozen inputs unavailable: {detail.input_integrity_detail}"
            )
        else:
            time_unit = (
                result.time_unit
                if isinstance(result, (ScenarioResult, PosteriorPredictiveResult))
                else None
            )
            inputs.show_settings(
                (
                    *captured_settings(resolved, "Captured Run", time_unit=time_unit),
                    *(
                        EffectiveSetting(
                            "Input file",
                            Path(item.logical_path).name,
                            "Frozen snapshot",
                        )
                        for item in manifest.files
                    ),
                ),
                json.dumps(
                    {
                        "settings": resolved.to_json(),
                        "input_manifest": manifest.to_json(),
                    },
                    indent=2,
                ),
            )
        tabs.addTab(inputs, "Resolved inputs")
        environment = QTextBrowser()
        environment.setPlainText(_environment_summary(detail))
        tabs.addTab(environment, "Environment")
        artifacts = QTextBrowser()
        artifacts.setPlainText(_artifact_summary(detail))
        tabs.addTab(artifacts, "Artifacts")
        if detail.run.state is not RunState.COMPLETED:
            diagnostics = QTextBrowser()
            diagnostics.setAccessibleName("Partial Run diagnostics")
            diagnostics.setPlainText(_partial_diagnostics_summary(detail))
            tabs.addTab(diagnostics, "Diagnostics")
        if isinstance(result, ScenarioResult):
            tabs.addTab(
                self._simulation_result_widget(result, display_name, presentation),
                "Result table",
            )
        elif isinstance(result, ForwardResult):
            tabs.addTab(
                self._simulation_result_widget(result, display_name, presentation),
                "Forward result",
            )
        elif isinstance(result, EstimationResult):
            prediction_button = QPushButton("Create prediction Study…")
            source_root = None if self._snapshot is None else self._snapshot.root
            prediction_button.clicked.connect(
                lambda: self._create_prediction_study(source_root, result)
            )
            tabs.setCornerWidget(prediction_button, Qt.Corner.TopRightCorner)
            tabs.addTab(
                self._simulation_result_widget(result, display_name, presentation),
                "Estimation result",
            )
        elif isinstance(result, SensitivityResult):
            tabs.addTab(
                self._simulation_result_widget(result, display_name, presentation),
                "Sensitivity result",
            )
        elif isinstance(result, PosteriorPredictiveResult):
            tabs.addTab(
                self._simulation_result_widget(result, display_name, presentation),
                "Posterior prediction",
            )
        return tabs

    def _create_prediction_study(
        self, root: str | None, result: EstimationResult
    ) -> None:
        if root is None or not self._can_replace_active_scenario():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Posterior prediction")
        layout = QFormLayout(dialog)
        layout.addRow(QLabel(result.qualification_label))
        times = QLineEdit("0,1,2")
        outputs = QLineEdit()
        outputs.setPlaceholderText("Comma-separated output names")
        layout.addRow("Prediction times", times)
        layout.addRow("Outputs", outputs)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        destination, _filter = QFileDialog.getSaveFileName(
            self, "New prediction Study", "", "Kinedym Study (*.kstudy)"
        )
        if not destination:
            return
        try:
            configuration = PosteriorTransferService().create_prediction_study(
                root,
                destination,
                result.run_id,
                result.samples_artifact_id,
                times=times.text(),
                outputs=outputs.text(),
            )
            PosteriorPredictiveConfigurationService().resolve(
                destination, configuration.configuration_id
            )
            self.open_study(Path(destination))
            self.open_analysis_configuration(configuration.configuration_id)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not create prediction Study", str(error))

    def _export_result_csv(
        self, root: str, result: SimulationResult, scope: str
    ) -> None:
        if self._csv_export_job is not None:
            self.statusBar().showMessage("A CSV export is already running.")
            return
        dialog = QFileDialog(
            self,
            f"Export {scope} CSV",
            str(Path(self._last_directory()) / f"{scope.replace(' ', '-')}.csv"),
            "CSV files (*.csv)",
        )
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("csv")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        path = Path(dialog.selectedFiles()[0])
        loader = self._result_loader()
        job = BackgroundTask(
            lambda: loader.export_csv(root, result, path),
            self,
        )
        self._csv_export_job = job
        job.finished.connect(lambda: self._finish_csv_export(job))
        self.statusBar().showMessage(f"Verifying the Run and exporting {scope}…")

    def _finish_csv_export(self, job: BackgroundTask[tuple[Path, int]]) -> None:
        self._csv_export_job = None
        exported = job.value
        job.deleteLater()
        if exported is None:
            QMessageBox.critical(
                self, "Could not export CSV", job.error or "The export failed."
            )
            return
        path, rows = exported
        self._remember_directory(path)
        self.statusBar().showMessage(f"Exported {rows:,} rows to {path}")

    def _save_scenario_views(
        self, result: ScenarioResult, *, root: str | None = None
    ) -> None:
        root = self._require_study_root() if root is None else root
        service = self._result_saved_view_service
        self._save_result_views(lambda: service.save_scenario(root, result), root)

    def _save_forward_views(
        self, result: ForwardResult, *, root: str | None = None
    ) -> None:
        root = self._require_study_root() if root is None else root
        service = self._result_saved_view_service
        self._save_result_views(lambda: service.save_forward(root, result), root)

    def _save_estimation_views(
        self,
        result: EstimationResult,
        variables: tuple[str, ...] | None = None,
        *,
        root: str | None = None,
    ) -> None:
        root = self._require_study_root() if root is None else root
        service = self._result_saved_view_service
        self._save_result_views(
            lambda: service.save_estimation(root, result, variables=variables), root
        )

    def _save_sensitivity_views(
        self, result: SensitivityResult, *, root: str | None = None
    ) -> None:
        root = self._require_study_root() if root is None else root
        service = self._result_saved_view_service
        self._save_result_views(lambda: service.save_sensitivity(root, result), root)

    def _save_posterior_predictive_views(
        self, result: PosteriorPredictiveResult, *, root: str | None = None
    ) -> None:
        root = self._require_study_root() if root is None else root
        service = self._result_saved_view_service
        self._save_result_views(
            lambda: service.save_posterior_predictive(root, result), root
        )

    def _save_result_views(
        self, save: Callable[[], tuple[SavedViewSpec, ...]], root: str
    ) -> None:
        identifier = str(uuid4())
        job = BackgroundTask(save, self)
        self._view_save_jobs[identifier] = job
        job.finished.connect(lambda: self._result_views_saved(identifier, root))
        self.statusBar().showMessage("Saving verified report views…")

    def _result_views_saved(self, identifier: str, root: str) -> None:
        job = self._view_save_jobs.pop(identifier, None)
        if job is None:
            return
        job.close()
        job.deleteLater()
        if self._snapshot is None or self._snapshot.root != root:
            return
        if job.error is not None:
            QMessageBox.critical(self, "Could not save report views", job.error)
        elif job.value is not None:
            self.statusBar().showMessage(f"Saved {len(job.value)} report views")

    def _require_study_root(self) -> str:
        if self._snapshot is None:
            raise RuntimeError("open a Study before saving report views")
        return self._snapshot.root

    def open_scenario_configuration(
        self,
        configuration_id: str,
        variant_id: str | None = None,
        *,
        replace_approved: bool = False,
    ) -> None:
        if self._snapshot is None:
            return
        previous_index, previous = self._open_scenario_tab()
        if (
            previous is not None
            and previous.configuration_id == configuration_id
            and previous.variant_id == variant_id
        ):
            with StudyRepository.open(self._snapshot.root) as repository:
                selection_changed = (
                    repository.active_configuration_id() != configuration_id
                )
                if selection_changed:
                    repository.set_active_configuration(configuration_id)
            if selection_changed:
                self._display(self._service.open_study(self._snapshot.root))
            self.tabs.setCurrentWidget(previous)
            return
        if not replace_approved and not self._can_replace_active_scenario():
            return
        recovered_settings = False
        recovery_values: tuple[ConfigurationValue, ...] | None = None
        recovery_validation_error: str | None = None
        try:
            preview = self._scenario_service.resolve(
                self._snapshot.root,
                configuration_id,
                variant_id,
                allow_incomplete_solver=True,
            )
            base_preview = preview
            with StudyRepository.open(self._snapshot.root) as repository:
                draft = repository.get_analysis_draft(
                    configuration_id,
                    expected_generation=preview.configuration_generation,
                )
                recovery = (
                    None
                    if variant_id is not None
                    else repository.get_analysis_recovery(configuration_id)
                )
            if recovery is not None and recovery.configuration is not None:
                compatible = (
                    recovery.base_generation == draft.generation
                    and recovery.configuration.model_revision_id
                    == draft.configuration.model_revision_id
                    and recovery.configuration.kind is draft.configuration.kind
                )
                buttons = (
                    QMessageBox.StandardButton.Discard
                    | QMessageBox.StandardButton.Cancel
                )
                if compatible:
                    buttons |= QMessageBox.StandardButton.Yes
                choice = QMessageBox.question(
                    self,
                    "Recover analysis settings?",
                    "This analysis has unsaved recovery settings. "
                    "Recover them, discard them, or cancel?"
                    if compatible
                    else "Saved settings changed since recovery was captured. "
                    "Recovery is preserved. Discard it explicitly to open the "
                    "current saved setup, or cancel.",
                    buttons,
                    QMessageBox.StandardButton.Yes
                    if compatible
                    else QMessageBox.StandardButton.Cancel,
                )
                if choice not in {
                    QMessageBox.StandardButton.Yes,
                    QMessageBox.StandardButton.Discard,
                }:
                    return
                if choice is QMessageBox.StandardButton.Yes:
                    if not compatible:
                        raise RuntimeError(
                            "Recovery settings are stale; inspect or discard them "
                            "before reopening."
                        )
                    try:
                        preview = self._scenario_service.resolve(
                            self._snapshot.root,
                            configuration_id,
                            run_overrides=recovery.configuration.values,
                            expected_generation=draft.generation,
                        )
                    except ScenarioValidationError as error:
                        # Valid controls can form an invalid mix with the model.
                        # Keep them editable; execution still validates the mix.
                        recovery_values = resolved_scenario_values(
                            recovery.configuration.values
                        )
                        recovery_validation_error = str(error)
                    recovered_settings = True
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open scenario", str(error))
            return
        with StudyRepository.open(self._snapshot.root) as repository:
            selection_changed = repository.active_configuration_id() != configuration_id
            if selection_changed:
                repository.set_active_configuration(configuration_id)
        if selection_changed:
            self._display(self._service.open_study(self._snapshot.root))
        editor = ScenarioEditorWidget(
            configuration_id,
            variant_id,
            self._model_display_name(preview.configuration.model_revision_id),
            self._scenario_display_name(configuration_id, variant_id),
            base_preview,
        )
        editor.study_root = self._snapshot.root
        editor.effective_settings.open_source = self._open_setting_source
        editor.apply_preview(preview)
        if recovery_values is not None:
            editor.set_values(recovery_values)
            editor.effective_settings.show_issue(
                recovery_validation_error or "Invalid model/settings mix."
            )
        if recovered_settings and {value.name: value for value in editor.values()} != {
            value.name: value
            for value in (
                preview.configuration.values
                if recovery_values is None
                else recovery_values
            )
        }:
            editor.deleteLater()
            QMessageBox.critical(
                self,
                "Could not recover analysis settings",
                "These recovery values cannot be represented exactly by the "
                "current form. Recovery is preserved for inspection through "
                "the Python API.",
            )
            return
        if variant_id is None:
            editor.autosave = AnalysisDraftAutosave(
                self._snapshot.root,
                draft.configuration,
                base_preview,
                recovery,
                self._analysis_editor_service,
                editor,
            )
            editor.autosave.failed.connect(
                lambda message: self._scenario_edit_failed(editor, message)
            )
            editor.autosave.busy_changed.connect(
                lambda busy: editor.setEnabled(not busy)
            )
            editor.autosave.saved.connect(lambda: self._scenario_settings_saved(editor))
            editor.autosave.version_created.connect(
                lambda: self._scenario_version_created(editor)
            )
            editor.autosave.settled.connect(
                lambda: self._analysis_restore_ready(editor)
            )
            for control in (
                editor.points,
                editor.until,
                editor.rtol,
                editor.atol,
                editor.max_step,
                editor.fixed_step,
                editor.min_step,
                editor.dense_max_steps,
            ):
                control.valueChanged.connect(
                    lambda _value: self._scenario_values_changed(editor)
                )
            editor.method.currentTextChanged.connect(
                lambda _value: self._scenario_values_changed(editor)
            )
            editor.output_times.textChanged.connect(
                lambda _value: self._scenario_values_changed(editor)
            )
            for selector in (
                editor.dense_backend,
                editor.dense_metrics,
                editor.vectorized,
            ):
                selector.currentIndexChanged.connect(
                    lambda _value: self._scenario_values_changed(editor)
                )
            editor.autosave.values_changed(editor.values())
        editor.refresh_action.triggered.connect(self.refresh_active_scenario)
        editor.review_solver_button.clicked.connect(self._review_scenario_solver_source)
        editor.save_named_scenario_button.clicked.connect(self._save_as_named_scenario)
        editor.reload_action.triggered.connect(self.reload_active_scenario)
        editor.save_button.clicked.connect(self.save_active_scenario)
        editor.variant_action.triggered.connect(self.save_active_variant)
        editor.version_action.triggered.connect(self.save_active_analysis_version)
        editor.restore_version_action.triggered.connect(
            self.restore_active_analysis_version
        )
        editor.compare_versions_action.triggered.connect(
            self.compare_active_analysis_versions
        )
        editor.restore_run_action.triggered.connect(self.restore_selected_run_settings)
        editor.run_button.clicked.connect(self.run_active_scenario)
        editor.edit_model_button.clicked.connect(
            lambda _checked=False: self.open_model_revision(editor.model_revision_id)
        )
        editor.points.valueChanged.connect(self._update_context_actions)
        editor.until.valueChanged.connect(self._update_context_actions)
        editor.output_times.textChanged.connect(self._update_context_actions)
        editor.method.currentTextChanged.connect(self._update_context_actions)
        for setting in (editor.rtol, editor.atol, editor.max_step, editor.fixed_step):
            setting.valueChanged.connect(self._update_context_actions)
        model_revision_id = preview.configuration.model_revision_id
        editor.reuse_model_action.triggered.connect(
            lambda _checked=False: self._create_analysis(
                model_revision_id=model_revision_id
            )
        )
        name = self._scenario_display_name(configuration_id, variant_id)
        if previous is None:
            index = self.tabs.addTab(editor, name)
        else:
            if previous.autosave is not None:
                previous.autosave.close(discard=bool(previous.changed_values()))
            self.tabs.removeTab(previous_index)
            previous.deleteLater()
            index = self.tabs.insertTab(previous_index, editor, name)
        self.tabs.setCurrentIndex(index)

    def _open_scenario_tab(self) -> tuple[int, ScenarioEditorWidget | None]:
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if isinstance(widget, ScenarioEditorWidget):
                return index, widget
        return -1, None

    def _can_replace_active_scenario(self) -> bool:
        if self._worker_manager.active:
            self.statusBar().showMessage("Wait for or cancel the active Run first.")
            return False
        if self._replay_job is not None:
            self.statusBar().showMessage(
                "Finish the frozen input operation before replacing this Study."
            )
            return False
        _index, editor = self._open_scenario_tab()
        if editor is not None and editor.autosave is not None and editor.autosave.busy:
            self.statusBar().showMessage(
                "Wait for the settings operation before replacing this analysis."
            )
            return False
        if editor is None or not editor.changed_values():
            return True
        choice = QMessageBox.question(
            self,
            "Discard unsaved solver settings?",
            "This analysis has unsaved solver settings. "
            "Replace it and discard those changes?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return choice is QMessageBox.StandardButton.Discard

    def _scenario_display_name(
        self, configuration_id: str, variant_id: str | None
    ) -> str:
        if self._snapshot is None:
            return "Scenario"
        with StudyRepository.open(self._snapshot.root) as repository:
            configuration = repository.get_configuration(configuration_id)
            analysis = "Scenario" if configuration is None else configuration.name
            if variant_id is None:
                return analysis
            variant = repository.get_variant(variant_id)
            return f"{analysis} · {variant.name if variant is not None else 'Variant'}"

    def active_scenario_editor(self) -> ScenarioEditorWidget | None:
        widget = self.tabs.currentWidget()
        return widget if isinstance(widget, ScenarioEditorWidget) else None

    def _result_loader(self) -> ResultLoader:
        return ResultLoader(
            self._run_detail_service,
            self._scenario_service,
            self._result_service,
            self._forward_result_service,
            self._estimation_result_service,
            self._sensitivity_result_service,
            self._posterior_predictive_result_service,
        )

    def _cancel_result_hydration(self) -> None:
        self._hydration_stop.set()
        if self._hydration_task is not None:
            self._hydration_task.close(
                drain=self._snapshot is not None
                and self._is_temporary_study(self._snapshot.root)
            )
            self._hydration_task.deleteLater()
            self._hydration_task = None
        self._results_pending = False

    def _start_result_hydration(self, snapshot: StudyExplorerSnapshot) -> None:
        loader = self._result_loader()
        service = self._service
        stop = threading.Event()
        self._hydration_stop = stop
        _index, editor = self._open_scenario_tab()
        variants = (
            {} if editor is None else {editor.configuration_id: editor.variant_id}
        )
        node_builder = WorkbenchWindow._current_analysis_run_node
        recent_runs = {
            node.entity_id: node
            for node in explorer_nodes(snapshot, ExplorerNodeKind.RUN)
        }

        def task() -> StudyExplorerSnapshot:
            def decorate(node: ExplorerNode) -> ExplorerNode:
                if stop.is_set():
                    return node
                if (
                    node.kind is ExplorerNodeKind.ANALYSIS
                    and node.entity_id is not None
                ):
                    loaded = loader.configuration_result(
                        snapshot.root,
                        node.entity_id,
                        variants.get(node.entity_id),
                        stop.is_set,
                    )
                    if loaded is not None:
                        detail, result = loaded
                        return replace(
                            node,
                            children=(
                                *node.children,
                                node_builder(
                                    detail, result, recent_runs.get(result.run_id)
                                ),
                            ),
                        )
                return replace(
                    node, children=tuple(decorate(child) for child in node.children)
                )

            hydrated = replace(
                snapshot, groups=tuple(decorate(node) for node in snapshot.groups)
            )
            return service.with_declared_tasks(hydrated, stop.is_set)

        job = BackgroundTask(task, self)
        self._hydration_task = job
        job.finished.connect(
            lambda: self._result_hydration_finished(job, snapshot.root)
        )

    def _result_hydration_finished(
        self, job: BackgroundTask[StudyExplorerSnapshot], root: str
    ) -> None:
        if self._hydration_task is not job:
            return
        self._hydration_task = None
        self._results_pending = False
        job.close()
        job.deleteLater()
        if self._snapshot is None or self._snapshot.root != root:
            return
        if job.value is not None:
            self._snapshot = job.value
            self._apply_explorer_search()
        elif job.error is not None:
            self.statusBar().showMessage(
                "Could not inspect current results: " + job.error
            )

    @staticmethod
    def _current_analysis_run_node(
        detail: RunDetail, result: SimulationResult, history_node: ExplorerNode | None
    ) -> ExplorerNode:
        run = history_node or ExplorerNode(
            ExplorerNodeKind.RUN,
            result.run_id,
            _run_display_name(detail),
            f"Completed · {_friendly_timestamp(detail.run.created_at)}",
            related_id=detail.run.configuration_id,
        )
        return replace(
            run, children=(WorkbenchWindow._simulation_result_node(detail, result),)
        )

    @staticmethod
    def _simulation_result_node(
        detail: RunDetail, result: SimulationResult
    ) -> ExplorerNode:
        if isinstance(result, ScenarioResult):
            labels = tuple(spec.title for spec in scenario_plot_specs(result))
        elif isinstance(result, ForwardResult):
            labels = tuple(spec.metric for spec in forward_metric_plot_specs(result))
        elif isinstance(result, SensitivityResult):
            labels = (
                tuple(metric.name for metric in result.metrics)
                if result.confirmation is not None
                else tuple(spec.metric for spec in sensitivity_plot_specs(result))
            )
        elif isinstance(result, PosteriorPredictiveResult):
            labels = tuple(
                spec.output for spec in posterior_predictive_plot_specs(result)
            )
        else:
            labels = ()
        plots = tuple(
            ExplorerNode(
                ExplorerNodeKind.RESULT_VIEW,
                result.run_id,
                f"Plot: {label}",
                "",
                related_id=f"plot:{index}",
            )
            for index, label in enumerate(labels)
        )
        if isinstance(result, EstimationResult):
            plots = (
                ExplorerNode(
                    ExplorerNodeKind.RESULT_VIEW,
                    result.run_id,
                    "Diagnostics",
                    "",
                    related_id="diagnostics",
                ),
            )
        table = ExplorerNode(
            ExplorerNodeKind.RESULT_VIEW,
            result.run_id,
            "Posterior draws" if isinstance(result, EstimationResult) else "Table",
            "",
            related_id="table",
        )
        interactions: tuple[ExplorerNode, ...] = ()
        if isinstance(result, SensitivityResult) and any(
            interaction_pairs(metric) is not None for metric in result.metrics
        ):
            pair_metrics = tuple(
                metric.name
                for metric in result.metrics
                if interaction_pairs(metric) is not None
            )
            interactions = (
                *(
                    ExplorerNode(
                        ExplorerNodeKind.RESULT_VIEW,
                        result.run_id,
                        f"Interactions: {name}",
                        "",
                        related_id=f"interaction:{index}",
                    )
                    for index, name in enumerate(pair_metrics)
                ),
                ExplorerNode(
                    ExplorerNodeKind.RESULT_VIEW,
                    result.run_id,
                    "Interaction table",
                    "",
                    related_id="interactions",
                ),
            )
        return ExplorerNode(
            ExplorerNodeKind.RESULTS,
            result.run_id,
            "Results",
            "",
            (*plots, table, *interactions),
        )

    def refresh_active_scenario(self) -> None:
        editor = self.active_scenario_editor()
        if editor is None or self._snapshot is None:
            return
        pending = editor.changed_values()
        try:
            preview = self._scenario_service.resolve(
                self._snapshot.root,
                editor.configuration_id,
                editor.variant_id,
                pending,
                expected_generation=editor.configuration_generation,
                source_text=self._open_model_source(editor.model_revision_id),
                allow_incomplete_solver=True,
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Invalid analysis settings", str(error))
            return
        editor.apply_preview(preview, pending=pending)
        self._update_run_active_action()

    def _review_scenario_solver_source(self) -> None:
        scenario = self.active_scenario_editor()
        if (
            scenario is None
            or self._snapshot is None
            or scenario.is_direct
            or scenario.variant_id is not None
            or (scenario.autosave is not None and scenario.autosave.busy)
        ):
            return
        root = self._snapshot.root
        revision_id = scenario.model_revision_id
        generation = scenario.configuration_generation
        model = self._matching_model_editor(revision_id)
        pending = scenario.changed_values()
        try:
            with StudyRepository.open(root) as repository:
                draft = repository.get_analysis_draft(
                    scenario.configuration_id, expected_generation=generation
                )
            configuration = draft.configuration
            if configuration.model_revision_id != revision_id:
                raise ValueError("Reload the saved analysis before editing its source.")
            task = scenario_task_name(configuration.values)
            if task is None:
                return
            overrides = {
                item.name: item
                for item in (*configuration.values, *pending)
                if item.name in SCENARIO_INTEGRATION_OPTIONS
            }
            if not overrides:
                self.statusBar().showMessage(
                    "Change a solver setting to review its source edit."
                )
                return
            saved = self._editor_service.load_revision(root, revision_id)
            source = SourceFile(
                saved.filename, saved.text if model is None else model.toPlainText()
            )
            proposed = scenario_solver_source(
                source, task, scenario.time_unit, tuple(overrides.values())
            )
            remaining = tuple(
                item
                for item in configuration.values
                if item.name not in SCENARIO_INTEGRATION_OPTIONS
            )
            reviewed = self._scenario_service.resolve(
                root,
                configuration.configuration_id,
                expected_generation=generation,
                source_text=proposed,
                proposed_values=remaining,
            )
            reviewed.preflight.require_ready()
            if not self._approve_scenario_solver_source(
                task, saved.text, proposed, tuple(overrides)
            ):
                return
            if (
                self._snapshot is None
                or self._snapshot.root != root
                or self.active_scenario_editor() is not scenario
                or self._matching_model_editor(revision_id) is not model
                or (
                    model is not None
                    and (model.isReadOnly() or model.toPlainText() != source.text)
                )
                or scenario.changed_values() != pending
                or (scenario.autosave is not None and scenario.autosave.busy)
            ):
                raise ValueError(
                    "The scenario or model changed. Review the source again."
                )
            revision = self._editor_service.save_revision(
                root,
                saved.filename,
                proposed,
                revision_id,
                bind_analysis=AnalysisDraft(
                    replace(configuration, values=remaining), generation
                ),
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(
                self, "Could not save scenario solver source", str(error)
            )
            return
        self._apply_saved_scenario_source(model, revision, proposed)
        try:
            preview = self._scenario_service.resolve(
                root, configuration.configuration_id
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(
                self, "Saved source. Could not reload analysis", str(error)
            )
            return
        scenario.accept_saved_preview(preview)
        remaining_changes = {
            item.name: item
            for item in pending
            if item.name not in SCENARIO_INTEGRATION_OPTIONS
        }
        if remaining_changes:
            values = {item.name: item for item in scenario.values()}
            values.update(remaining_changes)
            scenario.set_values(tuple(values.values()))
            self._scenario_values_changed(scenario)
        self._display(self._service.open_study(root))
        self._update_context_actions()
        self.statusBar().showMessage("Saved solver settings in the model source.")

    def _approve_scenario_solver_source(
        self, task: str, before: str, after: str, fields: tuple[str, ...]
    ) -> bool:
        settings = ", ".join(setting_label(name) for name in fields)
        return self._approve_scenario_source(
            "Review scenario solver source",
            f"Save a new model revision for {task} and use it for this analysis. "
            f"The model will supply {settings}.",
            before,
            after,
        )

    def _save_as_named_scenario(self) -> None:
        scenario = self.active_scenario_editor()
        if (
            scenario is None
            or self._snapshot is None
            or (not scenario.is_direct and scenario.variant_id is None)
            or (scenario.autosave is not None and scenario.autosave.busy)
        ):
            return
        root = self._snapshot.root
        revision_id = scenario.model_revision_id
        generation = scenario.configuration_generation
        variant_id = scenario.variant_id
        direct = scenario.is_direct
        model = self._matching_model_editor(revision_id)
        values = scenario.run_values()
        try:
            with StudyRepository.open(root) as repository:
                draft = repository.get_analysis_draft(
                    scenario.configuration_id, expected_generation=generation
                )
            if draft.configuration.model_revision_id != revision_id:
                raise ValueError("Reload the saved analysis before editing its source.")
            saved = self._editor_service.load_revision(root, revision_id)
            source = SourceFile(
                saved.filename, saved.text if model is None else model.toPlainText()
            )
            baseline = self._scenario_service.resolve(
                root,
                scenario.configuration_id,
                variant_id,
                run_overrides=values,
                source_text=source.text,
                expected_generation=generation,
            )
            grid = baseline.preflight.require_ready()
            settings = baseline.configuration.values
            if direct:
                task, proposed = named_scenario_source(
                    source,
                    grid,
                    tuple(
                        item
                        for item in settings
                        if item.name in SCENARIO_INTEGRATION_OPTIONS
                    ),
                    dense_metrics=baseline.dense_metrics,
                )
            else:
                task, proposed = variant_scenario_source(source, baseline)
            branch = baseline.variant_chain
            name = branch[-1].name if branch else task
            source_fields = SCENARIO_INTEGRATION_OPTIONS | {"points", "until", "times"}
            proposed_values = (
                ConfigurationValue("task", task),
                *(
                    item
                    for item in settings
                    if item.name not in source_fields and item.name != "task"
                ),
            )
            named = self._scenario_service.resolve(
                root,
                scenario.configuration_id,
                source_text=proposed,
                expected_generation=generation,
                proposed_values=proposed_values,
            )
            proposed_grid = named.preflight.require_ready()
            if direct:
                proposed_grid = replace(proposed_grid, from_model_outputs=False)
            if (
                proposed_grid != grid
                or named.configuration.engine != baseline.configuration.engine
                or named.configuration.outputs != baseline.configuration.outputs
            ):
                raise ValueError(
                    "The proposed scenario changed the grid, solver, "
                    "or output settings."
                )
            metrics = baseline.dense_metrics
            if metrics is not None:
                proposed_metrics = named.dense_metrics
                if proposed_metrics is None or not proposed_metrics.matches(metrics):
                    raise ValueError(
                        "The proposed scenario changed the dense metric plan."
                    )
            message = (
                "Create a named analysis from the resolved branch "
                + " → ".join(
                    (draft.configuration.name, *(variant.name for variant in branch))
                )
                + "."
                if branch
                else "Create a named analysis with the current settings and schedule."
            )
            if not self._approve_scenario_source(
                "Review named scenario source",
                f"Add {task} to a new model revision. {message}",
                saved.text,
                proposed,
            ):
                return
            if (
                self._snapshot is None
                or self._snapshot.root != root
                or self.active_scenario_editor() is not scenario
                or scenario.variant_id != variant_id
                or self._matching_model_editor(revision_id) is not model
                or (
                    model is not None
                    and (model.isReadOnly() or model.toPlainText() != source.text)
                )
                or scenario.run_values() != values
                or (scenario.autosave is not None and scenario.autosave.busy)
            ):
                raise ValueError(
                    "The simulation or model changed. Review the source again."
                )
            new_id = str(uuid4())
            revision = self._editor_service.save_revision(
                root,
                saved.filename,
                proposed,
                revision_id,
                bind_analysis=AnalysisDraft(
                    replace(draft.configuration, name=name, values=proposed_values),
                    generation,
                ),
                derived_analysis_id=new_id,
                expected_variants=branch,
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not create named scenario", str(error))
            return
        self._apply_saved_scenario_source(model, revision, proposed)
        self.open_scenario_configuration(new_id, replace_approved=True)
        self.statusBar().showMessage(f"Saved named scenario {task}.")

    def _apply_saved_scenario_source(
        self, model: ModelEditorWidget | None, revision: ModelRevision, text: str
    ) -> None:
        if model is None:
            return
        if model.toPlainText() != text:
            cursor = model.textCursor()
            cursor.beginEditBlock()
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(text)
            cursor.endEditBlock()
        self._accept_saved_model_revision(model, revision)

    def _approve_scenario_source(
        self, title: str, message: str, before: str, after: str
    ) -> bool:
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(760, 560)
        layout = QVBoxLayout(dialog)
        guidance = QLabel(message)
        guidance.setTextFormat(Qt.TextFormat.PlainText)
        guidance.setWordWrap(True)
        layout.addWidget(guidance)
        diff = QPlainTextEdit(
            "".join(
                unified_diff(
                    before.splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile="Saved model",
                    tofile="Proposed model",
                )
            )
            or "The saved source already has the proposed values."
        )
        diff.setAccessibleName("Proposed model source diff")
        diff.setReadOnly(True)
        layout.addWidget(diff, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        apply = buttons.addButton(
            "Save Model and Analysis", QDialogButtonBox.ButtonRole.AcceptRole
        )
        apply.setAutoDefault(False)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        dialog.deleteLater()
        return accepted

    def reload_active_scenario(self) -> None:
        editor = self.active_scenario_editor()
        if editor is None or self._snapshot is None:
            return
        if editor.autosave is not None and editor.autosave.busy:
            self.statusBar().showMessage(
                "Wait for the settings operation before reloading."
            )
            return
        if editor.changed_values():
            choice = QMessageBox.question(
                self,
                "Replace unsaved solver settings?",
                "Reload the saved settings and discard this form's unsaved changes?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice is not QMessageBox.StandardButton.Discard:
                return
        try:
            preview = self._scenario_service.resolve(
                self._snapshot.root,
                editor.configuration_id,
                editor.variant_id,
                allow_incomplete_solver=True,
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not reload scenario", str(error))
            return
        editor.accept_saved_preview(preview)
        editor.set_model_name(self._model_display_name(editor.model_revision_id))
        self._update_context_actions()
        self.statusBar().showMessage("Saved scenario settings reloaded.")

    def save_active_scenario(self) -> None:
        editor = self.active_scenario_editor()
        if editor is None or self._snapshot is None:
            return
        if editor.autosave is not None:
            try:
                with StudyRepository.open(
                    editor.study_root or self._snapshot.root
                ) as repository:
                    repository.require_configuration_generation(
                        editor.configuration_id, editor.configuration_generation
                    )
                editor.autosave.save_settings(editor.run_values())
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.critical(self, "Could not save scenario", str(error))
            return
        try:
            self._scenario_service.update_configuration(
                self._snapshot.root,
                editor.configuration_id,
                editor.values(),
                expected_generation=editor.configuration_generation,
            )
            preview = self._scenario_service.resolve(
                self._snapshot.root, editor.configuration_id, editor.variant_id
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not save scenario", str(error))
            return
        editor.accept_saved_preview(preview)
        self._display(self._service.open_study(self._snapshot.root))
        self._update_context_actions()
        self.statusBar().showMessage("Analysis settings saved.")

    def _scenario_values_changed(self, editor: ScenarioEditorWidget) -> None:
        if editor.autosave is not None and not editor.applying_preview:
            editor.autosave.values_changed(editor.values())

    def _scenario_edit_failed(self, editor: ScenarioEditorWidget, message: str) -> None:
        if editor.restore_job is not None:
            self._finish_analysis_restore(editor, message)
        if editor.component_restore_job is not None:
            self._finish_component_restore(editor, message)
        self.statusBar().showMessage(message)
        editor.setToolTip(message)

    def _scenario_settings_saved(self, editor: ScenarioEditorWidget) -> None:
        autosave = editor.autosave
        if autosave is None or autosave.saved_result is None:
            return
        current_values = editor.values()
        result = autosave.saved_result
        editor.accept_saved_preview(result.preview, update_recovery=False)
        if {value.name: value for value in current_values} != {
            value.name: value for value in result.preview.configuration.values
        }:
            editor.set_values(current_values)
        autosave.values_changed(editor.values())
        if self._snapshot is not None and self._snapshot.root == editor.study_root:
            self._display(self._service.open_study(self._snapshot.root))
        self._update_context_actions()
        self.statusBar().showMessage("Analysis settings saved.")

    def save_active_analysis_version(self) -> None:
        editor = self.active_scenario_editor()
        if editor is None or editor.autosave is None:
            return
        label, accepted = QInputDialog.getText(
            self,
            "Save Analysis Version",
            "Version label (settings reference the saved model revision)",
        )
        if not accepted or not label.strip():
            return
        try:
            editor.autosave.save_version(editor.values(), label.strip())
        except RuntimeError as error:
            QMessageBox.critical(self, "Could not save analysis version", str(error))

    def _scenario_version_created(self, editor: ScenarioEditorWidget) -> None:
        autosave = editor.autosave
        if autosave is not None and autosave.created_version is not None:
            label = autosave.created_version_label or "Settings"
            if self._snapshot is not None and self._snapshot.root == editor.study_root:
                self._display(self._service.open_study(self._snapshot.root))
            self.statusBar().showMessage(f"Analysis version saved: {label}")

    def restore_active_analysis_version(self) -> None:
        editor = self.active_scenario_editor()
        if editor is None or editor.autosave is None or editor.study_root is None:
            return
        if editor.autosave.busy:
            return
        try:
            with StudyRepository.open(editor.study_root) as repository:
                versions = repository.analysis_versions(editor.configuration_id)
                choices: list[str] = []
                for version in versions:
                    metadata = repository.get_analysis_version_metadata(
                        version.version_id
                    )
                    if metadata is None:
                        raise RuntimeError("Analysis version has no label metadata.")
                    choices.append(
                        f"{metadata.label} — {version.created_at} "
                        f"({version.version_id})"
                    )
            if not versions:
                QMessageBox.information(
                    self,
                    "Restore Analysis Version",
                    "This analysis has no named versions.",
                )
                return
            choice, accepted = QInputDialog.getItem(
                self,
                "Restore Analysis Version",
                "Version (latest 50)",
                [*choices, "Browse all named versions…"]
                if len(versions) == 50
                else choices,
                0,
                False,
            )
            if accepted and choice == "Browse all named versions…":
                dialog = HistorySelectionDialog(
                    editor.study_root,
                    HistoryQuery(
                        HistoryKind.ANALYSIS_VERSIONS, editor.configuration_id
                    ),
                    self,
                )
                accepted = dialog.exec() == QDialog.DialogCode.Accepted
                selected = dialog.selected_entry
                dialog.browser.close_requests()
                dialog.deleteLater()
                if (
                    accepted
                    and selected is not None
                    and self._snapshot is not None
                    and self._snapshot.root == editor.study_root
                    and self.tabs.indexOf(editor) >= 0
                ):
                    self._start_analysis_restore(
                        editor, selected.entity_id, False, selected.name
                    )
                return
            if accepted and choice in choices:
                version = versions[choices.index(choice)]
                self._start_analysis_restore(editor, version.version_id, False, choice)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not restore settings", str(error))

    def restore_selected_run_settings(self) -> None:
        editor = self.active_scenario_editor()
        item = self._selected_explorer_item
        if editor is None or item is None:
            return
        identifier = item.data(0, Qt.ItemDataRole.UserRole)
        if item.data(1, Qt.ItemDataRole.UserRole) != "run" or not isinstance(
            identifier, str
        ):
            QMessageBox.information(
                self,
                "Restore Run Settings",
                "Select a completed scenario Run in the explorer first.",
            )
            return
        self._start_analysis_restore(editor, identifier, True, item.text(0))

    def _analysis_restore_source(self, editor: ScenarioEditorWidget) -> str | None:
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, ModelEditorWidget)
                and widget.study_root == editor.study_root
                and widget.revision_id == editor.model_revision_id
            ):
                return widget.toPlainText()
        return None

    def _start_analysis_restore(
        self,
        editor: ScenarioEditorWidget,
        source_id: str,
        source_is_run: bool,
        source_name: str,
    ) -> None:
        if editor.include_model_action.isChecked():
            self._start_component_restore(editor, source_id, source_is_run, source_name)
            return
        autosave = editor.autosave
        if (
            autosave is None
            or autosave.busy
            or editor.restore_job is not None
            or self._snapshot is None
            or editor.study_root != self._snapshot.root
        ):
            return
        job = AnalysisRestoreJob(
            self._snapshot.root,
            editor.configuration_id,
            source_id,
            source_is_run,
            source_name,
            self._analysis_restore_source(editor),
            editor,
        )
        editor.restore_job = job
        job.finished.connect(lambda: self._analysis_restore_finished(editor))
        self.statusBar().showMessage(
            "Saving recovery edits before previewing settings restoration…"
        )
        try:
            autosave.synchronize()
        except RuntimeError as error:
            self._finish_analysis_restore(editor, str(error))

    def _analysis_restore_ready(self, editor: ScenarioEditorWidget) -> None:
        if editor.component_restore_job is not None:
            editor.component_restore_job.settings_ready = True
            self._component_restore_ready(editor)
            return
        job = editor.restore_job
        if job is not None:
            self.statusBar().showMessage(
                "Verifying historical settings and validating the target model…"
            )
            job.preview()

    def _analysis_restore_finished(self, editor: ScenarioEditorWidget) -> None:
        job, autosave = editor.restore_job, editor.autosave
        if job is None or autosave is None:
            return
        if job.error is not None:
            self._finish_analysis_restore(editor, job.error)
            return
        value = job.value
        if isinstance(value, AnalysisVersion):
            job.saved_current = True
        if isinstance(value, AnalysisRestoreResult):
            approved = job.approved_preview
            if approved is None or value.recovery.configuration is None:
                self._finish_analysis_restore(
                    editor, "The restore approval is unavailable."
                )
                return
            changed = not _same_configuration_values(
                editor.values(), approved.current_values
            )
            autosave.accept_restored_recovery(value.recovery)
            if not changed:
                editor.set_values(value.recovery.configuration.values)
                editor.effective_settings.show_issue(
                    value.validation_error
                    or "Historical settings restored as an editable draft. "
                    "Refresh preview to inspect the resolved inputs."
                )
            autosave.values_changed(editor.values())
            self._finish_analysis_restore(editor)
            self.statusBar().showMessage(
                "Restore recorded; newer settings edits were kept."
                if changed
                else "Historical settings restored as an editable draft."
            )
            return
        if self._analysis_restore_source(editor) != job.source_text:
            self._finish_analysis_restore(
                editor, "The model editor changed. Preview settings restoration again."
            )
            return
        if isinstance(value, AnalysisVersion):
            approved = job.approved_preview
            if approved is None or not _same_configuration_values(
                editor.values(), approved.current_values
            ):
                self._finish_analysis_restore(
                    editor, "Newer settings edits were kept. Preview restoration again."
                )
                return
            job.apply(approved)
        elif isinstance(value, AnalysisRestorePreview):
            if (
                value.configuration_generation != autosave.configuration_generation
                or value.recovery_generation != autosave.generation
                or value.configuration.model_revision_id != editor.model_revision_id
                or not _same_configuration_values(editor.values(), value.current_values)
            ):
                self._finish_analysis_restore(
                    editor,
                    "Settings changed while preparing restoration. Preview it again.",
                )
                return
            # The form must display every value exactly; never clamp historical inputs.
            if not editor.can_represent(value.configuration.values):
                self._finish_analysis_restore(
                    editor,
                    "These settings cannot be represented exactly by this form. "
                    "Use the Python API to inspect them.",
                )
                return
            dialog = AnalysisRestoreDialog(
                value,
                job.source_name,
                bool(editor.changed_values()) or value.replaces_draft,
                self,
            )
            accepted = dialog.exec()
            choice = dialog.choice
            dialog.deleteLater()
            if (
                accepted != QDialog.DialogCode.Accepted
                or choice is RestoreChoice.CANCEL
            ):
                self._finish_analysis_restore(editor)
                return
            if (
                not _same_configuration_values(editor.values(), value.current_values)
                or self._analysis_restore_source(editor) != job.source_text
            ):
                self._finish_analysis_restore(
                    editor,
                    "The draft changed while reviewing restoration. Preview it again.",
                )
                return
            job.approved_preview = value
            if choice is RestoreChoice.SAVE:
                job.save_current(value)
            else:
                job.apply(value)

    def _finish_analysis_restore(
        self,
        editor: ScenarioEditorWidget,
        error: str | None = None,
    ) -> None:
        job = editor.restore_job
        if job is None:
            return
        editor.restore_job = None
        job.close()
        if editor.autosave is not None:
            editor.autosave.resume()
        if error is not None:
            if job.saved_current:
                error = (
                    "Current settings were saved as a named version. "
                    "Restoration stopped: " + error
                )
            QMessageBox.critical(self, "Could not restore settings", error)
        job.deleteLater()

    def _start_component_restore(
        self,
        editor: ScenarioEditorWidget,
        source_id: str,
        source_is_run: bool,
        source_name: str,
    ) -> None:
        if (
            editor.autosave is None
            or editor.autosave.busy
            or editor.restore_job is not None
            or editor.component_restore_job is not None
            or self._snapshot is None
            or editor.study_root != self._snapshot.root
        ):
            return
        self.open_model_revision(editor.model_revision_id)
        model = self.active_model_editor()
        self.tabs.setCurrentWidget(editor)
        if (
            model is None
            or model.autosave is None
            or model.restoring
            or model.study_root != editor.study_root
            or model.revision_id != editor.model_revision_id
        ):
            self.statusBar().showMessage(
                "Open the target model revision and finish any pending "
                "restoration first."
            )
            return
        try:
            with StudyRepository.open(self._snapshot.root) as repository:
                identity = repository.model_identity_for_revision(model.revision_id)
                peers = [
                    widget
                    for index in range(self.tabs.count())
                    if isinstance(widget := self.tabs.widget(index), ModelEditorWidget)
                    and widget.study_root == editor.study_root
                    and repository.model_identity_for_revision(
                        widget.revision_id
                    ).model_id
                    == identity.model_id
                ]
            if len(peers) != 1:
                raise RuntimeError(
                    "Close other editors for this model before restoring both drafts. "
                    "Their unsaved buffers are preserved."
                )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not restore both drafts", str(error))
            return
        job = ScenarioRestoreJob(
            self._snapshot.root,
            editor.configuration_id,
            source_id,
            source_is_run,
            source_name,
            editor,
        )
        editor.component_restore_job = job
        editor.restore_model = model
        model.component_restore_job = job
        model.setReadOnly(True)
        job.finished.connect(lambda: self._component_restore_finished(editor))
        self._update_context_actions()
        self.statusBar().showMessage(
            "Saving both recovery drafts before previewing restoration…"
        )
        try:
            editor.autosave.synchronize()
            model.autosave.synchronize()
        except RuntimeError as error:
            self._finish_component_restore(editor, str(error))

    def _component_model_ready(self, model: ModelEditorWidget) -> None:
        _index, editor = self._open_scenario_tab()
        job = model.component_restore_job
        if (
            editor is not None
            and job is not None
            and editor.component_restore_job is job
        ):
            job.model_ready = True
            self._component_restore_ready(editor)

    def _component_model_failed(self, model: ModelEditorWidget, message: str) -> None:
        _index, editor = self._open_scenario_tab()
        if (
            editor is not None
            and model.component_restore_job is not None
            and editor.component_restore_job is model.component_restore_job
        ):
            self._finish_component_restore(editor, message)

    def _component_restore_ready(self, editor: ScenarioEditorWidget) -> None:
        job = editor.component_restore_job
        if (
            job is not None
            and job.model_ready
            and job.settings_ready
            and not job.preview_started
        ):
            self.statusBar().showMessage("Verifying historical source and settings…")
            job.preview()

    @staticmethod
    def _component_buffers_match(
        editor: ScenarioEditorWidget,
        preview: ScenarioRestorePreview,
    ) -> bool:
        model = editor.restore_model
        return (
            model is not None
            and model.autosave is not None
            and editor.autosave is not None
            and model.revision_id == preview.model.target_revision_id
            and model.autosave.generation == preview.model.expected_generation
            and model.toPlainText() == preview.model.current_text
            and editor.autosave.generation == preview.analysis.recovery_generation
            and editor.autosave.configuration_generation
            == preview.analysis.configuration_generation
            and editor.model_revision_id
            == preview.analysis.configuration.model_revision_id
            and _same_configuration_values(
                editor.values(), preview.analysis.current_values
            )
        )

    def _component_restore_finished(self, editor: ScenarioEditorWidget) -> None:
        job, model = editor.component_restore_job, editor.restore_model
        if (
            job is None
            or model is None
            or model.autosave is None
            or editor.autosave is None
        ):
            return
        if job.error is not None:
            self._finish_component_restore(editor, job.error)
            return
        value = job.value
        if isinstance(value, ScenarioCheckpoint):
            job.saved_current = True
            approved = job.approved_preview
            if approved is None or not self._component_buffers_match(editor, approved):
                self._finish_component_restore(
                    editor, "Newer draft edits were kept. Preview restoration again."
                )
                return
            self.statusBar().showMessage("Restoring model and settings together…")
            job.apply(approved)
        elif isinstance(value, ScenarioRestorePreview):
            if not self._component_buffers_match(editor, value):
                self._finish_component_restore(
                    editor,
                    "A draft changed while preparing restoration. Preview it again.",
                )
                return
            if not editor.can_represent(value.analysis.configuration.values):
                self._finish_component_restore(
                    editor,
                    "Historical settings cannot be represented exactly by this form.",
                )
                return
            dialog = AnalysisRestoreDialog(
                value.analysis,
                job.source_name,
                bool(editor.changed_values())
                or model.document().isModified()
                or value.analysis.replaces_draft
                or value.model.replaces_draft,
                self,
                model=value.model,
            )
            accepted = dialog.exec()
            choice = dialog.choice
            dialog.deleteLater()
            if (
                accepted != QDialog.DialogCode.Accepted
                or choice is RestoreChoice.CANCEL
            ):
                self._finish_component_restore(editor)
                return
            if not self._component_buffers_match(editor, value):
                self._finish_component_restore(
                    editor, "A draft changed during review. Preview restoration again."
                )
                return
            job.approved_preview = value
            if choice is RestoreChoice.SAVE:
                self.statusBar().showMessage(
                    "Saving the current model and settings as a named version…"
                )
                job.save_current(value)
            else:
                self.statusBar().showMessage("Restoring model and settings together…")
                job.apply(value)
        elif isinstance(value, ScenarioRestoreResult):
            approved = job.approved_preview
            if (
                approved is None
                or value.model.draft.text is None
                or value.analysis.recovery.configuration is None
            ):
                self._finish_component_restore(
                    editor, "The combined restore approval is unavailable."
                )
                return
            model_changed = model.toPlainText() != approved.model.current_text
            settings_changed = not _same_configuration_values(
                editor.values(), approved.analysis.current_values
            )
            model.autosave.accept_restored_draft(value.model.draft)
            editor.autosave.accept_restored_recovery(value.analysis.recovery)
            if not model_changed:
                cursor = model.textCursor()
                cursor.beginEditBlock()
                cursor.select(QTextCursor.SelectionType.Document)
                cursor.insertText(value.model.draft.text)
                cursor.endEditBlock()
                model.setTextCursor(cursor)
            if not settings_changed:
                editor.set_values(value.analysis.recovery.configuration.values)
                editor.effective_settings.show_issue(
                    value.analysis.validation_error
                    or "Model and settings restored as editable drafts. "
                    "Refresh preview to inspect the resolved inputs."
                )
            model.autosave.text_changed(model.toPlainText())
            editor.autosave.values_changed(editor.values())
            model.document().setModified(
                model.toPlainText() != model.autosave.source_text
            )
            self._show_diagnostics(
                value.model.validation.diagnostics, value.model.validation.sources
            )
            self._finish_component_restore(editor)
            self.statusBar().showMessage(
                "Combined restore recorded; newer draft edits were kept."
                if model_changed or settings_changed
                else "Model and settings restored together as editable drafts."
            )

    def _finish_component_restore(
        self,
        editor: ScenarioEditorWidget,
        error: str | None = None,
    ) -> None:
        job, model = editor.component_restore_job, editor.restore_model
        if job is None:
            return
        editor.component_restore_job = None
        editor.restore_model = None
        job.close()
        if model is not None:
            model.component_restore_job = None
            model.setReadOnly(False)
            if model.autosave is not None:
                model.autosave.resume()
        if editor.autosave is not None:
            editor.autosave.resume()
        if (
            self._snapshot is not None
            and self._snapshot.root == job.root
            and (job.saved_current or isinstance(job.value, ScenarioRestoreResult))
        ):
            self._display(self._service.open_study(job.root))
        self._update_context_actions()
        if error is not None:
            if job.saved_current:
                error = (
                    "The current model/settings pair was saved. Restoration stopped: "
                    + error
                )
            QMessageBox.critical(self, "Could not restore both drafts", error)
        job.deleteLater()

    def save_active_variant(self) -> None:
        editor = self.active_scenario_editor()
        if editor is None or self._snapshot is None:
            return
        name, accepted = QInputDialog.getText(self, "New Variant", "Variant name")
        if not accepted or not name.strip():
            return
        overrides = editor.changed_values()
        if not overrides:
            QMessageBox.information(self, "New Variant", "No settings have changed.")
            return
        try:
            variant = self._scenario_service.create_variant(
                self._snapshot.root,
                editor.configuration_id,
                name.strip(),
                overrides,
                editor.variant_id,
                expected_generation=editor.configuration_generation,
            )
            preview = self._scenario_service.resolve(
                self._snapshot.root, editor.configuration_id, variant.variant_id
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not save variant", str(error))
            return
        editor.variant_id = variant.variant_id
        editor.save_button.setEnabled(False)
        editor.accept_saved_preview(preview)
        if editor.autosave is not None:
            editor.autosave.close(discard=True)
            editor.autosave = None
        editor.version_action.setEnabled(False)
        editor.restore_version_action.setEnabled(False)
        editor.restore_run_action.setEnabled(False)
        editor.include_model_action.setEnabled(False)
        with StudyRepository.open(self._snapshot.root) as repository:
            repository.set_active_scenario_run(editor.configuration_id, None)
        self._display(self._service.open_study(self._snapshot.root))
        self._update_context_actions()
        self.statusBar().showMessage(f"Saved variant {variant.name}")

    def _open_model_source(self, revision_id: str) -> str | None:
        editor = self._matching_model_editor(revision_id)
        return None if editor is None else editor.toPlainText()

    def _matching_model_editor(self, revision_id: str) -> ModelEditorWidget | None:
        if self._snapshot is None:
            return None
        for index in range(self.tabs.count()):
            editor = self.tabs.widget(index)
            if (
                isinstance(editor, ModelEditorWidget)
                and editor.study_root == self._snapshot.root
                and editor.revision_id == revision_id
            ):
                return editor
        return None

    def run_active_scenario(
        self, *, first_run_name: str | None = None, declared_task: bool = False
    ) -> None:
        if self._worker_manager.active:
            self.statusBar().showMessage("Wait for or cancel the active Run first.")
            return
        self._poll_worker_events()
        if self._worker_manager.worker_module != "kinedym.gui.scenario_worker":
            self._worker_manager = ScenarioWorkerManager()
        editor = self.active_scenario_editor()
        if editor is not None and editor.autosave is not None and editor.autosave.busy:
            self.statusBar().showMessage(
                "Wait for the settings operation before running."
            )
            return
        if editor is None or self._snapshot is None:
            return
        if (issue := editor.run_issue) is not None:
            self.statusBar().showMessage(issue)
            if editor.output_times_issue is not None:
                control: QWidget = editor.output_times
            elif editor.end_time_issue is not None:
                control = editor.until
            elif editor.fixed_step.value():
                control = editor.fixed_step
            else:
                control = editor.max_step
            control.setFocus()
            return
        metadata = (
            self._prompt_run_metadata(editor.configuration_id)
            if first_run_name is None
            else (first_run_name, None)
        )
        if metadata is None:
            return
        simulation_name, notes = metadata
        source_text = (
            None if declared_task else self._open_model_source(editor.model_revision_id)
        )
        try:
            if declared_task:
                self._scenario_service.resolve(
                    self._snapshot.root,
                    editor.configuration_id,
                    expected_generation=editor.configuration_generation,
                ).preflight.require_ready()
            self._worker_manager.start(
                self._snapshot.root,
                editor.configuration_id,
                editor.variant_id,
                simulation_name=simulation_name,
                notes=notes,
                expected_generation=editor.configuration_generation,
                source_text=source_text,
                run_overrides=() if declared_task else editor.run_values(),
            )
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.critical(self, "Could not start Run", str(error))
            return
        self._active_run_name = simulation_name
        self._running_scenario_id = editor.configuration_id
        self._running_scenario_variant_id = editor.variant_id
        self.job_log.clear()
        self._show_job_status(f"{simulation_name}: starting")
        self.cancel_job_button.setEnabled(True)
        self.activity_tabs.setCurrentIndex(0)
        self._set_activity_panel_visible(True)

    def run_active_analysis(self, *, declared_run_name: str | None = None) -> None:
        if self._worker_manager.active:
            self.statusBar().showMessage("Wait for or cancel the active Run first.")
            return
        self._poll_worker_events()
        widget = self.tabs.currentWidget()
        if isinstance(widget, ModelEditorWidget):
            if widget.is_scratch:
                self._save_scratch_model(widget, run=True)
            else:
                self._run_model_scenario(widget)
            return
        if isinstance(widget, ScenarioEditorWidget):
            if declared_run_name is None:
                self.run_active_scenario()
            else:
                self.run_active_scenario(
                    first_run_name=declared_run_name, declared_task=True
                )
            return
        if not isinstance(widget, DeclaredAnalysisWidget) or self._snapshot is None:
            return
        try:
            with StudyRepository.open(self._snapshot.root) as repository:
                configuration = repository.get_configuration(widget.configuration_id)
                draft = (
                    None
                    if configuration is None
                    else repository.get_analysis_draft(
                        widget.configuration_id,
                        expected_generation=widget.configuration_generation,
                    )
                )
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.critical(self, "Could not start Run", str(error))
            return
        if configuration is None or draft is None:
            QMessageBox.critical(
                self, "Could not start Run", "The saved analysis no longer exists."
            )
            return
        configuration = draft.configuration
        if configuration.kind is not widget.kind or (
            configuration.model_revision_id != widget.model_revision_id
        ):
            QMessageBox.critical(
                self,
                "Could not start Run",
                "The open analysis tab is stale. Reopen the saved analysis and "
                "try again.",
            )
            return
        source_text = (
            None
            if declared_run_name is not None
            or configuration.kind is AnalysisKind.POSTERIOR_PREDICTIVE
            else self._open_model_source(configuration.model_revision_id)
        )
        try:
            run_overrides = widget.run_overrides() if declared_run_name is None else ()
            if configuration.kind is AnalysisKind.POSTERIOR_PREDICTIVE:
                PosteriorPredictiveConfigurationService().resolve(
                    self._snapshot.root,
                    configuration.configuration_id,
                    run_overrides=run_overrides,
                )
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.critical(self, "Could not start Run", str(error))
            return
        confirmation_summary_lines: tuple[str, ...] = ()
        if configuration.kind is AnalysisKind.SENSITIVITY:
            try:
                preview = ForwardAnalysisConfigurationService().resolve_inputs(
                    self._snapshot.root,
                    configuration.configuration_id,
                    source_text=source_text,
                    run_overrides=run_overrides,
                )
            except (OSError, RuntimeError, ValueError) as error:
                QMessageBox.critical(self, "Could not start Run", str(error))
                return
            plan = preview.descriptor.morris_confirmation
            if plan is not None:
                confirmation_summary_lines = (
                    *confirmation_cost_summary(plan),
                    "Population and conditional observed-screen error intervals; "
                    "general coverage remains unqualified.",
                )
                widget.confirmation_preview.setText(
                    "\n".join(confirmation_summary_lines)
                )
        if confirmation_summary_lines:
            metadata = self._prompt_run_metadata(
                widget.configuration_id, analysis_summary=confirmation_summary_lines
            )
        elif declared_run_name is not None:
            metadata = (declared_run_name, None)
        else:
            metadata = self._prompt_run_metadata(widget.configuration_id)
        if metadata is None:
            return
        simulation_name, notes = metadata
        if configuration.kind in {
            AnalysisKind.ENSEMBLE,
            AnalysisKind.MONTE_CARLO,
            AnalysisKind.SENSITIVITY,
        }:
            manager: ScenarioWorkerManager = ForwardAnalysisWorkerManager()
        elif configuration.kind is AnalysisKind.ESTIMATION:
            manager = EstimationAnalysisWorkerManager()
        elif configuration.kind is AnalysisKind.POSTERIOR_PREDICTIVE:
            manager = PosteriorPredictiveWorkerManager()
        else:
            QMessageBox.critical(
                self, "Could not start Run", "This analysis mode is not executable."
            )
            return
        try:
            manager.start(
                self._snapshot.root,
                widget.configuration_id,
                simulation_name=simulation_name,
                notes=notes,
                expected_generation=draft.generation,
                source_text=source_text,
                run_overrides=run_overrides,
            )
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.critical(self, "Could not start Run", str(error))
            return
        self._worker_manager = manager
        self._active_run_name = simulation_name
        self._running_scenario_id = None
        self._running_scenario_variant_id = None
        self.job_log.clear()
        self._show_job_status(f"{simulation_name}: starting")
        self.cancel_job_button.setEnabled(True)
        self.activity_tabs.setCurrentIndex(0)
        self._set_activity_panel_visible(True)

    def _run_model_scenario(self, editor: ModelEditorWidget) -> None:
        if (
            self._snapshot is None
            or editor.study_root != self._snapshot.root
            or editor.restoring
        ):
            return
        root = self._snapshot.root
        configuration_id: str | None
        try:
            with StudyRepository.open(root) as repository:
                scenarios = tuple(
                    item
                    for item in repository.list_configurations()
                    if item.kind is AnalysisKind.SCENARIO
                    and item.model_revision_id == editor.revision_id
                )
                active_id = repository.active_configuration_id()
            if not scenarios:
                if not self._can_replace_active_scenario():
                    return
                created = self._service.create_scenario_analysis(
                    root, editor.revision_id, "Baseline scenario"
                )
                self._display(created.snapshot)
                configuration_id = created.configuration_id
                self.open_scenario_configuration(
                    configuration_id, replace_approved=True
                )
            else:
                configuration_id = next(
                    (
                        item.configuration_id
                        for item in scenarios
                        if item.configuration_id == active_id
                    ),
                    None,
                )
                if configuration_id is None:
                    if len(scenarios) == 1:
                        configuration_id = scenarios[0].configuration_id
                    else:
                        labels = [
                            f"{index}. {item.name}"
                            for index, item in enumerate(scenarios, 1)
                        ]
                        label, accepted = QInputDialog.getItem(
                            self, "Run model", "Scenario", labels, 0, False
                        )
                        if not accepted:
                            return
                        choice = scenarios[labels.index(label)]
                        configuration_id = choice.configuration_id
                self.open_scenario_configuration(configuration_id)
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.critical(self, "Could not open scenario", str(error))
            return
        scenario = self.active_scenario_editor()
        if scenario is not None and scenario.configuration_id == configuration_id:
            self.run_active_scenario()

    def _prompt_run_metadata(
        self, configuration_id: str, *, analysis_summary: tuple[str, ...] = ()
    ) -> tuple[str, str | None] | None:
        if self._snapshot is None:
            return None
        default_name = "Run"
        for node in explorer_nodes(self._snapshot, ExplorerNodeKind.ANALYSIS):
            if node.entity_id == configuration_id:
                default_name = node.title
                break
        dialog = RunMetadataDialog(
            default_name, self, analysis_summary=analysis_summary
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return dialog.simulation_name, dialog.simulation_notes

    def cancel_active_run(self) -> None:
        self._worker_manager.cancel()
        name = self._active_run_name or "Run"
        self._show_job_status(f"{name}: cancellation requested; awaiting process exit.")
        self.cancel_job_button.setEnabled(False)

    def _poll_worker_events(self) -> None:
        for event in self._worker_manager.poll_events():
            self._display_worker_event(event)
        self._update_run_active_action()

    def _update_run_active_action(self) -> None:
        widget = self.tabs.currentWidget()
        self.run_active_action.setEnabled(
            not self._worker_manager.active
            and (
                isinstance(widget, DeclaredAnalysisWidget)
                or (
                    isinstance(widget, ModelEditorWidget)
                    and not widget.restoring
                    and (
                        widget.is_scratch
                        or (
                            self._snapshot is not None
                            and widget.study_root == self._snapshot.root
                        )
                    )
                )
                or (
                    isinstance(widget, ScenarioEditorWidget)
                    and widget.run_issue is None
                )
            )
        )

    def _show_job_status(self, message: str, *, announce: bool = True) -> None:
        if message == self.job_status.text():
            return
        self.job_status.setText(message)
        if announce:
            QAccessible.updateAccessibility(QAccessibleAnnouncementEvent(self, message))

    def _display_worker_event(self, event: WorkerEvent) -> None:
        state = "" if event.state is None else event.state.value
        detail = event.message or state or event.type.value
        self.job_log.addItem(f"{event.sequence}: {event.type.value} — {detail}")
        name = self._active_run_name or "Run"
        self._show_job_status(
            f"{name}: {detail}",
            announce=event.type
            in {
                WorkerEventType.ACCEPTED,
                WorkerEventType.STATE,
                WorkerEventType.TERMINAL,
            },
        )
        owner_root = self._worker_manager.study_root
        if owner_root is not None and (
            self._snapshot is None or Path(self._snapshot.root) != owner_root
        ):
            return
        if event.type is WorkerEventType.TERMINAL:
            self.cancel_job_button.setEnabled(False)
            self._set_activity_panel_visible(
                event.state in {RunState.FAILED, RunState.INTERRUPTED}
            )
            if self._snapshot is not None:
                self._activate_completed_scenario_run(event)
                self._display(self._service.open_study(self._snapshot.root))
                if (
                    event.state is RunState.COMPLETED
                    and self._snapshot.root in self._temporary_studies
                ):
                    self._open_simulation_result(event.run_id, "plot:0")
            self.statusBar().showMessage(f"{name}: {detail}")
            self._running_scenario_id = None
            self._running_scenario_variant_id = None

    def _activate_completed_scenario_run(self, event: WorkerEvent) -> None:
        if (
            self._snapshot is None
            or self._running_scenario_id is None
            or event.state is not RunState.COMPLETED
        ):
            return
        try:
            detail = self._run_detail_service.load(self._snapshot.root, event.run_id)
            preview = self._scenario_service.resolve(
                self._snapshot.root,
                self._running_scenario_id,
                self._running_scenario_variant_id,
            )
            resolved = detail.resolved_configuration
            if (
                detail.integrity is not IntegrityState.VERIFIED
                or resolved is None
                or resolved.model_revision_id != preview.configuration.model_revision_id
                or resolved.values != preview.configuration.values
            ):
                return
            with StudyRepository.open(self._snapshot.root) as repository:
                repository.set_active_scenario_run(
                    self._running_scenario_id, event.run_id
                )
        except (OSError, ValueError, RuntimeError) as error:
            self.statusBar().showMessage(f"Could not show current result: {error}")

    def open_model_revision(self, revision_id: str) -> None:
        if self._snapshot is None:
            return
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, ModelEditorWidget)
                and widget.revision_id == revision_id
                and widget.study_root == self._snapshot.root
            ):
                self.tabs.setCurrentIndex(index)
                return
        try:
            document = self._editor_service.load_revision(
                self._snapshot.root, revision_id
            )
            draft = self._editor_service.load_draft(self._snapshot.root, revision_id)
            recovered = False
            discard_recovery = False
            if draft is not None and draft.text is not None:
                choice = QMessageBox.question(
                    self,
                    "Recover model edits?",
                    "This model has recovery text from unsaved edits. Recover it, "
                    "discard it and open the saved revision, or cancel?",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.Discard
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Yes,
                )
                if choice is QMessageBox.StandardButton.Cancel:
                    return
                recovered = choice is QMessageBox.StandardButton.Yes
                discard_recovery = choice is QMessageBox.StandardButton.Discard
                if recovered:
                    document = self._editor_service.load_revision(
                        self._snapshot.root, draft.base_revision_id
                    )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open model", str(error))
            return
        editor = ModelEditorWidget(
            document.revision_id,
            document.filename,
            self._model_display_name(document.revision_id),
            draft.text
            if recovered and draft is not None and draft.text is not None
            else document.text,
        )
        editor.study_root = self._snapshot.root
        self._bind_source_editor(editor)
        editor.autosave = ModelDraftAutosave(
            self._snapshot.root,
            document.revision_id,
            document.text,
            draft,
            self._editor_service,
            editor,
        )
        editor.autosave.failed.connect(self.statusBar().showMessage)
        autosave = editor.autosave
        autosave.settled.connect(lambda: self._restore_editor_ready(editor))
        autosave.settled.connect(lambda: self._component_model_ready(editor))
        autosave.failed.connect(
            lambda message: self._restore_autosave_failed(editor, message)
        )
        autosave.failed.connect(
            lambda message: self._component_model_failed(editor, message)
        )
        editor.textChanged.connect(lambda: autosave.text_changed(editor.toPlainText()))
        if discard_recovery:
            autosave.text_changed(document.text)
            autosave.flush()
        index = self.tabs.addTab(editor, editor.display_name)
        editor.document().modificationChanged.connect(
            lambda modified, model_editor=editor: self._mark_tab_modified(
                model_editor, modified
            )
        )
        self.tabs.setCurrentIndex(index)
        if recovered:
            editor.document().setModified(True)
        self.validate_active_model()

    def _update_restore_action(self) -> None:
        item = self._selected_explorer_item
        editor = self.active_model_editor()
        kind = None if item is None else item.data(1, Qt.ItemDataRole.UserRole)
        supported = kind in {"model", "model_revision"} or (
            kind == "run"
            and item is not None
            and item.text(1).casefold().startswith("completed ·")
        )
        can_restore = (
            supported
            and editor is not None
            and not editor.restoring
            and editor.autosave is not None
            and self._snapshot is not None
            and editor.study_root == self._snapshot.root
        )
        self.restore_source_action.setEnabled(can_restore)
        self.restore_source_button.setVisible(
            kind in {"model", "model_revision", "run"}
        )
        self.restore_source_button.setEnabled(can_restore)
        self.restore_source_button.setToolTip(
            "Open the target model editor, then select a source model or completed Run."
        )

    def restore_selected_model_source(self) -> None:
        editor = self.active_model_editor()
        item = self._selected_explorer_item
        if (
            editor is None
            or editor.autosave is None
            or editor.restoring
            or item is None
            or self._snapshot is None
            or editor.study_root != self._snapshot.root
        ):
            return
        source_id = item.data(0, Qt.ItemDataRole.UserRole)
        kind = item.data(1, Qt.ItemDataRole.UserRole)
        if not isinstance(source_id, str) or kind not in {
            "model",
            "model_revision",
            "run",
        }:
            return
        self._start_model_source_restore(editor, source_id, kind == "run", item.text(0))

    def browse_model_versions(self) -> None:
        editor = self.active_model_editor()
        if (
            editor is None
            or editor.autosave is None
            or editor.restoring
            or self._snapshot is None
            or editor.study_root != self._snapshot.root
        ):
            return
        root = self._snapshot.root
        try:
            with StudyRepository.open(root) as repository:
                model_id = repository.model_identity_for_revision(
                    editor.revision_id
                ).model_id
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not browse model versions", str(error))
            return
        dialog = HistorySelectionDialog(
            root, HistoryQuery(HistoryKind.MODEL_REVISIONS, model_id=model_id), self
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        entry = dialog.selected_entry
        dialog.browser.close_requests()
        dialog.deleteLater()
        if (
            accepted
            and entry is not None
            and self._snapshot is not None
            and self._snapshot.root == root
            and self.tabs.indexOf(editor) >= 0
        ):
            self._start_model_source_restore(editor, entry.entity_id, False, entry.name)

    def _start_model_source_restore(
        self, editor: ModelEditorWidget, source_id: str, from_run: bool, label: str
    ) -> None:
        if (
            self._snapshot is None
            or editor.study_root != self._snapshot.root
            or editor.restoring
            or editor.autosave is None
        ):
            return
        job = ModelRestoreJob(self._snapshot.root, source_id, from_run, label, editor)
        editor.restore_job = job
        editor.setReadOnly(True)
        job.finished.connect(lambda: self._restore_job_finished(editor))
        self._update_context_actions()
        self.statusBar().showMessage(
            "Saving recovery edits before previewing restoration…"
        )
        try:
            editor.autosave.synchronize()
        except RuntimeError as error:
            self._finish_model_restore(editor, str(error))

    def _restore_autosave_failed(self, editor: ModelEditorWidget, message: str) -> None:
        if editor.restore_job is not None:
            self._finish_model_restore(editor, message)

    def _restore_editor_ready(self, editor: ModelEditorWidget) -> None:
        if editor.restore_job is not None:
            self.statusBar().showMessage(
                "Verifying historical source and preparing the diff…"
            )
            editor.restore_job.preview(editor.revision_id)

    def _restore_job_finished(self, editor: ModelEditorWidget) -> None:
        job = editor.restore_job
        autosave = editor.autosave
        if job is None or autosave is None:
            return
        if job.error is not None:
            self._finish_model_restore(editor, job.error)
            return
        value = job.value
        if isinstance(value, ModelRestorePreview):
            if (
                value.expected_generation != autosave.generation
                or value.current_text != editor.toPlainText()
                or value.target_revision_id != editor.revision_id
            ):
                self._finish_model_restore(
                    editor,
                    "The draft changed while preparing restoration. "
                    "Your editor is unchanged; reopen it before restoring.",
                )
                return
            approved = job.approved_preview
            if approved is not None:
                if (
                    value.source_text != approved.source_text
                    or value.source_sha256 != approved.source_sha256
                    or value.source_revision_id != approved.source_revision_id
                    or value.source_run_id != approved.source_run_id
                ):
                    self._finish_model_restore(
                        editor, "The historical source changed; preview it again."
                    )
                    return
                job.approved_preview = value
                self.statusBar().showMessage("Restoring historical source…")
                job.apply(value)
                return
            dialog = ModelRestoreDialog(
                value,
                job.source_name,
                editor.display_name,
                editor.document().isModified() or value.replaces_draft,
                self,
            )
            accepted = dialog.exec()
            choice = dialog.choice
            dialog.deleteLater()
            if accepted != QDialog.DialogCode.Accepted:
                self._finish_model_restore(editor)
                return
            if (
                editor.toPlainText() != value.current_text
                or editor.revision_id != value.target_revision_id
            ):
                self._finish_model_restore(
                    editor,
                    "The editor changed while reviewing restoration. Preview it again.",
                )
                return
            job.approved_preview = value
            if choice is RestoreChoice.SAVE:
                self.statusBar().showMessage(
                    "Saving the current model as a new version…"
                )
                job.save_current(value, editor.filename)
            elif choice is RestoreChoice.REPLACE:
                self.statusBar().showMessage("Restoring historical source…")
                job.apply(value)
            else:
                self._finish_model_restore(editor)
        elif isinstance(value, ModelRevision):
            approved = job.approved_preview
            if approved is None:
                self._finish_model_restore(
                    editor, "The restore approval is unavailable."
                )
                return
            job.saved_current = True
            editor.revision_id = value.revision_id
            editor.filename = (
                value.source_path
                if editor.study_root is None
                else str(Path(editor.study_root) / value.source_path)
            )
            autosave.accept_saved_version(
                value.revision_id,
                approved.current_text,
                approved.expected_generation + 1,
            )
            changed = editor.toPlainText() != approved.current_text
            editor.document().setModified(changed)
            if changed:
                autosave.text_changed(editor.toPlainText())
                self._finish_model_restore(
                    editor, "Newer editor changes were kept. Preview restoration again."
                )
            else:
                job.preview(editor.revision_id)
        elif isinstance(value, ModelRestoreResult):
            approved = job.approved_preview
            if approved is None or value.draft.text is None:
                self._finish_model_restore(
                    editor, "The restored source is unavailable."
                )
                return
            changed = editor.toPlainText() != approved.current_text
            if not changed:
                cursor = editor.textCursor()
                cursor.beginEditBlock()
                cursor.select(QTextCursor.SelectionType.Document)
                cursor.insertText(value.draft.text)
                cursor.endEditBlock()
                editor.setTextCursor(cursor)
            autosave.accept_restored_draft(value.draft)
            autosave.text_changed(editor.toPlainText())
            editor.document().setModified(editor.toPlainText() != autosave.source_text)
            self._show_diagnostics(
                value.validation.diagnostics, value.validation.sources
            )
            self._finish_model_restore(editor)
            self.statusBar().showMessage(
                "Restore recorded; newer editor changes were kept."
                if changed
                else "Historical source restored as an editable draft."
            )

    def _finish_model_restore(
        self, editor: ModelEditorWidget, error: str | None = None
    ) -> None:
        job = editor.restore_job
        if job is None:
            return
        editor.restore_job = None
        job.close()
        editor.setReadOnly(False)
        if editor.autosave is not None:
            editor.autosave.resume()
        if (
            self._snapshot is not None
            and self._snapshot.root == job.root
            and (job.saved_current or isinstance(job.value, ModelRestoreResult))
        ):
            self._display(self._service.open_study(job.root))
        self._update_context_actions()
        if error is not None:
            if job.saved_current:
                error = (
                    "The current model was saved as a new version. Restoration failed: "
                    + error
                )
            QMessageBox.critical(self, "Could not restore model", error)
        else:
            self.statusBar().showMessage("Model restore preview closed.")
        job.deleteLater()

    def _model_display_name(self, revision_id: str) -> str:
        if self._snapshot is not None:
            for node in explorer_nodes(
                self._snapshot, ExplorerNodeKind.MODEL, ExplorerNodeKind.MODEL_REVISION
            ):
                if node.entity_id == revision_id:
                    return node.title
        return "Model"

    def active_model_editor(self) -> ModelEditorWidget | None:
        widget = self.tabs.currentWidget()
        return widget if isinstance(widget, ModelEditorWidget) else None

    def _create_analysis_from_active_model(self) -> None:
        editor = self.active_model_editor()
        if editor is not None:
            if editor.document().isModified():
                QMessageBox.information(
                    self,
                    "Save model first",
                    "Save the model as a new revision before creating an analysis "
                    "from these edits.",
                )
                return
            self._create_analysis(model_revision_id=editor.revision_id)

    def validate_active_model(self) -> None:
        editor = self.active_model_editor()
        if editor is None:
            return
        result = self._editor_service.validate(editor.filename, editor.toPlainText())
        self._show_diagnostics(result.diagnostics, result.sources)
        message = (
            "Model source is valid."
            if result.valid
            else "Model source has validation errors."
        )
        self.statusBar().showMessage(message)

    def inspect_active_model(self) -> None:
        editor = self.active_model_editor()
        if editor is None or editor.restoring:
            return
        result = self._editor_service.inspect(editor.filename, editor.toPlainText())
        self._show_diagnostics(result.diagnostics, result.sources)
        if result.text is None:
            self.statusBar().showMessage(
                "Resolve the model errors to inspect its equations."
            )
            return

        dialog = QDialog(self)
        dialog.setWindowTitle(f"Resolved Model — {editor.display_name}")
        dialog.resize(820, 680)
        layout = QVBoxLayout(dialog)
        source = (
            "Open draft" if editor.document().isModified() else "Saved model revision"
        )
        layout.addWidget(QLabel(source))
        preview = QPlainTextEdit()
        preview.setAccessibleName("Resolved equations and scenario settings")
        preview.setReadOnly(True)
        preview.setPlainText(result.text)
        layout.addWidget(preview)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        preview.setFocus()
        dialog.exec()
        dialog.deleteLater()

    def format_active_model(self) -> None:
        editor = self.active_model_editor()
        if editor is None or editor.restoring:
            return
        result = self._editor_service.format(editor.filename, editor.toPlainText())
        self._show_diagnostics(result.diagnostics, result.sources)
        if result.text is None:
            self.statusBar().showMessage("Formatting failed; source was not changed.")
            return
        if result.text == editor.toPlainText():
            self.statusBar().showMessage("Model source is already formatted.")
            return
        cursor = editor.textCursor()
        position, anchor = cursor.position(), cursor.anchor()
        cursor.beginEditBlock()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(result.text)
        cursor.endEditBlock()
        end = editor.document().characterCount() - 1
        cursor.setPosition(min(anchor, end))
        cursor.setPosition(min(position, end), QTextCursor.MoveMode.KeepAnchor)
        editor.setTextCursor(cursor)
        editor.document().setModified(True)
        self.statusBar().showMessage("Formatting applied; save to create a revision.")

    def rename_active_model_import(self) -> None:
        editor = self.active_model_editor()
        if editor is None or editor.isReadOnly() or editor.restoring:
            return
        cursor = editor.textCursor()
        position = cursor.position()
        cursor.clearSelection()
        cursor.movePosition(
            QTextCursor.MoveOperation.Start, QTextCursor.MoveMode.KeepAnchor
        )
        offset = len(cursor.selectedText())
        replacement, accepted = QInputDialog.getText(
            self,
            "Rename imported model",
            "With the cursor on the alias or a task's model name, enter the new alias.",
        )
        if not accepted:
            return
        try:
            rename = rename_imported_model(
                SourceFile(editor.filename, editor.toPlainText()), offset, replacement
            )
        except (OSError, RuntimeError, ValueError) as error:
            self.statusBar().showMessage(str(error))
            return
        if rename.locations:
            cursor.select(QTextCursor.SelectionType.Document)
            cursor.insertText(rename.text)
            cursor.setPosition(min(position, editor.document().characterCount() - 1))
            editor.setTextCursor(cursor)
            self.statusBar().showMessage(
                "Updated the alias and its analysis references."
            )

    def save_active_model(self) -> None:
        editor = self.active_model_editor()
        if editor is not None and editor.is_scratch:
            self._save_scratch_model(editor)
            return
        if (
            editor is None
            or self._snapshot is None
            or editor.restoring
            or not editor.document().isModified()
        ):
            return
        previous_revision_id = editor.revision_id
        _scenario_index, scenario = self._open_scenario_tab()
        if (
            scenario is not None
            and scenario.model_revision_id == editor.revision_id
            and editor.study_root == self._snapshot.root
            and scenario.autosave is not None
            and scenario.autosave.busy
        ):
            self.statusBar().showMessage(
                "Wait for the settings operation before saving the model."
            )
            return
        scenario_values = None if scenario is None else scenario.run_values()
        try:
            revision = self._editor_service.save_revision(
                editor.study_root or self._snapshot.root,
                editor.filename,
                editor.toPlainText(),
                editor.revision_id,
            )
        except (OSError, ValueError, RuntimeError) as error:
            self.validate_active_model()
            QMessageBox.critical(self, "Could not save model revision", str(error))
            return
        self._accept_saved_model_revision(editor, revision)
        if (
            scenario is not None
            and scenario.model_revision_id == previous_revision_id
            and editor.study_root == self._snapshot.root
        ):
            try:
                self._scenario_service.update_model_revision(
                    self._snapshot.root,
                    scenario.configuration_id,
                    revision.revision_id,
                    expected_generation=scenario.configuration_generation,
                )
                preview = self._scenario_service.resolve(
                    self._snapshot.root,
                    scenario.configuration_id,
                    scenario.variant_id,
                )
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.critical(
                    self, "Could not update the analysis model", str(error)
                )
                return
            scenario.model_revision_id = revision.revision_id
            scenario.accept_saved_preview(preview)
            if scenario_values is not None:
                carried = {item.name: item for item in scenario_values}
                if not scenario.is_direct:
                    carried = {
                        **{
                            item.name: item
                            for item in preview.configuration.values
                            if item.name in SCENARIO_INTEGRATION_OPTIONS
                        },
                        **carried,
                    }
                scenario.set_values(tuple(carried.values()))
                self._scenario_values_changed(scenario)
            self.tabs.setCurrentWidget(scenario)
        self._display(self._service.open_study(self._snapshot.root))
        self.statusBar().showMessage(f"Saved model revision {revision.revision_id}")

    @staticmethod
    def _accept_saved_model_revision(
        editor: ModelEditorWidget, revision: ModelRevision
    ) -> None:
        editor.revision_id = revision.revision_id
        editor.filename = (
            revision.source_path
            if editor.study_root is None
            else str(Path(editor.study_root) / revision.source_path)
        )
        if editor.autosave is not None:
            editor.autosave.version_saved(revision.revision_id, editor.toPlainText())
        editor.document().setModified(False)

    def _show_diagnostics(
        self,
        diagnostics: tuple[EditorDiagnostic, ...],
        sources: tuple[SourceFile, ...],
    ) -> None:
        self.diagnostics.clear()
        self._diagnostic_sources = {source.filename: source for source in sources}
        all_fixes: list[tuple[str, SuggestedFix]] = []
        for diagnostic in diagnostics:
            fixes = tuple(
                (diagnostic.code, fix)
                for fix in diagnostic.suggested_fixes
                if fix.machine_applicable
            )
            all_fixes.extend(fixes)
            self._add_diagnostic_location(
                f"{diagnostic.severity.upper()} {diagnostic.code} — "
                f"{diagnostic.message}",
                diagnostic.span,
                fixes,
            )
            for related in diagnostic.related_locations:
                self._add_diagnostic_location(
                    f"Related — {related.message}", related.span
                )
            for fix in diagnostic.suggested_fixes:
                if fix.machine_applicable:
                    self._add_diagnostic_location(
                        f"Fix — {fix.message} Replace with `{fix.replacement}`",
                        fix.span,
                        ((diagnostic.code, fix),),
                    )
                else:
                    self._add_diagnostic_location(
                        f"Suggestion — {fix.message}", fix.span or diagnostic.span
                    )
        self._diagnostic_fixes = tuple(all_fixes)
        self._update_fix_actions()
        if self.diagnostics.count():
            self.activity_tabs.setCurrentIndex(1)
            self._set_activity_panel_visible(True)

    def _add_diagnostic_location(
        self,
        label: str,
        span: SourceSpan | None,
        fixes: tuple[tuple[str, SuggestedFix], ...] = (),
    ) -> None:
        if span is not None:
            source_name = self._diagnostic_source_name(span.filename)
            if Path(span.filename).is_absolute():
                label = label.replace(span.filename, source_name)
            label += f" — {source_name}:{span.start.line}:{span.start.column}"
        item = QListWidgetItem(label)
        item.setToolTip(label)
        item.setData(Qt.ItemDataRole.UserRole, span)
        item.setData(_DIAGNOSTIC_FIXES_ROLE, fixes)
        self.diagnostics.addItem(item)

    def _diagnostic_source_name(self, filename: str) -> str:
        for index in range(self.tabs.count()):
            editor = self.tabs.widget(index)
            if isinstance(editor, ModelEditorWidget) and editor.filename == filename:
                return editor.display_name
        parts = Path(filename).parts
        other_paths = [
            Path(name).parts for name in self._diagnostic_sources if name != filename
        ]
        for length in range(1, len(parts) + 1):
            suffix = parts[-length:]
            if all(other[-length:] != suffix for other in other_paths):
                return str(Path(*suffix))
        return filename

    def _selected_diagnostic_fixes(self) -> tuple[tuple[str, SuggestedFix], ...]:
        item = self.diagnostics.currentItem()
        fixes = None if item is None else item.data(_DIAGNOSTIC_FIXES_ROLE)
        return fixes if isinstance(fixes, tuple) else ()

    def _update_fix_actions(self) -> None:
        self.apply_fix_button.setEnabled(bool(self._selected_diagnostic_fixes()))
        self.apply_all_fixes_button.setEnabled(bool(self._diagnostic_fixes))

    def apply_selected_fix(self) -> None:
        self._apply_diagnostic_fixes(self._selected_diagnostic_fixes())

    def apply_all_fixes(self) -> None:
        self._apply_diagnostic_fixes(self._diagnostic_fixes)

    def _apply_diagnostic_fixes(
        self, fixes: tuple[tuple[str, SuggestedFix], ...]
    ) -> None:
        """Edit the open draft the diagnostics were computed from, as one undo step."""
        filenames = {fix.span.filename for _, fix in fixes if fix.span is not None}
        applied_count = 0
        for filename in sorted(filenames):
            source = self._diagnostic_sources.get(filename)
            editor = next(
                (
                    widget
                    for index in range(self.tabs.count())
                    if isinstance(widget := self.tabs.widget(index), ModelEditorWidget)
                    and widget.filename == filename
                ),
                None,
            )
            if (
                source is None
                or editor is None
                or editor.restoring
                or editor.toPlainText() != source.text
            ):
                self.statusBar().showMessage(
                    "The model changed since it was checked; validate it again "
                    "before applying fixes."
                )
                return
            result = apply_fixes(filename, source.text, fixes)
            document = editor.document()
            cursor = QTextCursor(document)
            cursor.beginEditBlock()
            # Last first, so earlier positions stay valid.
            for item in reversed(result.applied):
                span = item.fix.span
                if span is None or item.fix.replacement is None:
                    continue
                cursor.setPosition(_document_position(document, span.start))
                cursor.setPosition(
                    _document_position(document, span.end),
                    QTextCursor.MoveMode.KeepAnchor,
                )
                cursor.insertText(item.fix.replacement)
            cursor.endEditBlock()
            applied_count += len(result.applied)
            self.tabs.setCurrentWidget(editor)
        if not applied_count:
            return
        self.validate_active_model()
        self.statusBar().showMessage(
            f"Applied {applied_count} fix{'es' if applied_count != 1 else ''}; "
            "save the model to keep them."
        )

    def _navigate_diagnostic(self, item: QListWidgetItem) -> None:
        span = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(span, SourceSpan):
            return
        source = self._diagnostic_sources.get(span.filename)
        if source is None:
            self.statusBar().showMessage("The diagnostic source is unavailable.")
            return
        if self._focus_source_editor(source, span):
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Diagnostic Source")
        dialog.resize(820, 550)
        layout = QVBoxLayout(dialog)
        filename = QLabel(self._diagnostic_source_name(source.filename))
        filename.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(filename)
        preview = SourceCodeEditor(source.text)
        preview.setAccessibleName("Source used for model validation")
        preview.setReadOnly(True)
        layout.addWidget(preview)
        _select_source_span(preview, span)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        preview.setFocus()
        dialog.exec()
        dialog.deleteLater()

    def _focus_source_editor(self, source: SourceFile, span: SourceSpan) -> bool:
        for index in range(self.tabs.count()):
            editor = self.tabs.widget(index)
            if (
                isinstance(editor, ModelEditorWidget)
                and editor.filename == source.filename
                and editor.toPlainText() == source.text
            ):
                self.tabs.setCurrentWidget(editor)
                _select_source_span(editor, span)
                editor.setFocus()
                return True
        return False

    def _open_setting_source(self, source: SourceFile, span: SourceSpan) -> None:
        if self._focus_source_editor(source, span):
            return
        for index in range(self.tabs.count()):
            view = self.tabs.widget(index)
            if (
                isinstance(view, QPlainTextEdit)
                and view.property("settings_source") == source.filename
                and view.toPlainText() == source.text
            ):
                self.tabs.setCurrentWidget(view)
                _select_source_span(view, span)
                view.setFocus()
                return
        view = SourceCodeEditor(source.text)
        view.setReadOnly(True)
        self._bind_source_editor(view)
        view.setAccessibleName("Source used for effective settings")
        view.setProperty("settings_source", source.filename)
        self.tabs.setCurrentIndex(self.tabs.addTab(view, Path(source.filename).name))
        _select_source_span(view, span)
        view.setFocus()

    def _mark_tab_modified(self, editor: ModelEditorWidget, modified: bool) -> None:
        index = self.tabs.indexOf(editor)
        if index < 0:
            return
        title = self.tabs.tabText(index).removesuffix(" *")
        self.tabs.setTabText(index, f"{title} *" if modified else title)
        self._update_context_actions()

    def _choose_study(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Open Study", self._last_directory()
        )
        if selected:
            self._open_with_error(Path(selected))

    def _create_study(self) -> None:
        selected, _filter = QFileDialog.getSaveFileName(
            self,
            "Create Study",
            str(Path(self._last_directory()) / "Untitled Study.kstudy"),
            "Kinedym Study (*.kstudy)",
        )
        if not selected:
            return
        destination = Path(selected)
        if not destination.name.endswith(".kstudy"):
            destination = Path(f"{destination}.kstudy")
        name = destination.stem.strip() or "Untitled Study"
        self._remember_directory(destination)
        try:
            self._display(self._service.create_study(destination, name))
            self._remember_study(destination)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not create Study", str(error))

    def _open_scratch_file(self) -> None:
        source, _filter = QFileDialog.getOpenFileName(
            self, "Open Model", self._last_directory(), "Kinedym models (*.kdym)"
        )
        if not source:
            return
        path = Path(source).resolve()
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            QMessageBox.critical(self, "Could not open model", str(error))
            return
        self._remember_directory(path)
        self._open_scratch_buffer(path, text)

    def _open_scratch_model(self, *, starter: bool = False) -> None:
        name = "Decay starter.kdym" if starter else "Untitled Model.kdym"
        path = Path(self._last_directory()).absolute() / name
        self._open_scratch_buffer(path, DECAY_STARTER if starter else "")

    def _open_scratch_buffer(self, path: Path, text: str) -> None:
        for index in range(1, self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, ModelEditorWidget)
                and widget.is_scratch
                and widget.filename == str(path)
            ):
                self.tabs.setCurrentIndex(index)
                widget.setFocus()
                return
        editor = ModelEditorWidget("", str(path), path.stem, text)
        self._bind_source_editor(editor)
        index = self.tabs.addTab(editor, editor.display_name)
        editor.document().modificationChanged.connect(
            lambda modified: self._mark_tab_modified(editor, modified)
        )
        editor.textChanged.connect(self._update_context_actions)
        self.tabs.setCurrentIndex(index)
        editor.setFocus()

    def _save_scratch_model(
        self, editor: ModelEditorWidget, *, run: bool = False
    ) -> None:
        source = SourceFile(editor.filename, editor.toPlainText())
        checked = compile_source(source)
        if not checked.ok or checked.value is None:
            self.validate_active_model()
            return
        program = checked.value
        tasks = [task.name for task in program.scenario_tasks]
        task_name = tasks[0] if len(tasks) == 1 else None
        if run and len(tasks) > 1:
            task_name, accepted = QInputDialog.getItem(
                self, "Run scratch model", "Scenario", tasks, 0, False
            )
            if not accepted:
                return
        if not program.models or (
            run and task_name is None and len(program.models) != 1
        ):
            self.statusBar().showMessage("Add one model or choose a named scenario.")
            return
        if not self._can_replace_active_scenario():
            return
        name = program.models[0].name
        temporary: TemporaryDirectory[str] | None = None
        try:
            if run:
                temporary = TemporaryDirectory(
                    prefix="kinedym-scratch-", ignore_cleanup_errors=True
                )
                destination = Path(temporary.name) / f"{name}.kstudy"
            else:
                selected, _filter = QFileDialog.getSaveFileName(
                    self,
                    "Save Model as Study",
                    str(Path(self._last_directory()) / f"{name}.kstudy"),
                    "Kinedym Study (*.kstudy)",
                )
                if not selected:
                    return
                destination = Path(selected)
                if destination.suffix.casefold() != ".kstudy":
                    destination = Path(f"{destination}.kstudy")
            registered = self._editor_service.create_scenario_study(
                destination, source, task_name=task_name
            )
            root = str(destination.resolve())
            if temporary is not None:
                self._temporary_studies[root] = _TemporaryStudy(temporary, name)
                self._rebuild_temporary_studies_menu()
            self.open_study(destination, replace_approved=True)
            self.open_model_revision(registered.model_revision.revision_id)
        except (OSError, ValueError, RuntimeError) as error:
            if temporary is not None and all(
                study.directory is not temporary
                for study in self._temporary_studies.values()
            ):
                temporary.cleanup()
            QMessageBox.critical(self, "Could not open scratch Study", str(error))
            return
        saved = self.active_model_editor()
        if saved is None or saved.revision_id != registered.model_revision.revision_id:
            return
        editor.document().setModified(False)
        self._close_workspace_tab(self.tabs.indexOf(editor))
        if run:
            configuration_id = registered.configuration.configuration_id
            self.open_scenario_configuration(configuration_id, replace_approved=True)
            scenario = self.active_scenario_editor()
            if scenario is not None and scenario.configuration_id == configuration_id:
                self.run_active_scenario(first_run_name=registered.configuration.name)

    def _rebuild_temporary_studies_menu(self) -> None:
        self.temporary_studies_menu.clear()
        for root, study in self._temporary_studies.items():
            if not study.kept:
                action = self.temporary_studies_menu.addAction(study.name)
                action.triggered.connect(
                    lambda _checked=False, path=Path(root): self._open_with_error(path)
                )
        self.temporary_studies_menu.setEnabled(
            not self.temporary_studies_menu.isEmpty()
        )

    def _is_temporary_study(self, root: str | Path | None) -> bool:
        return root is not None and any(
            Path(root).is_relative_to(origin) for origin in self._temporary_studies
        )

    def _update_keep_study_action(self) -> None:
        current = (
            None
            if self._snapshot is None
            else self._temporary_studies.get(self._snapshot.root)
        )
        available = (
            current is not None and not current.kept and current.run_id is not None
        )
        self.keep_study_button.setVisible(available)
        self.keep_study_action.setEnabled(available)

    def _keep_temporary_study(self) -> None:
        if self._snapshot is None:
            return
        root = self._snapshot.root
        temporary = self._temporary_studies.get(root)
        if temporary is None or temporary.kept or temporary.run_id is None:
            return
        run_id = temporary.run_id
        if self._worker_manager.active or self._replay_job is not None:
            self.statusBar().showMessage(
                "Finish the active Run before keeping this Study."
            )
            return
        editors = [
            editor
            for index in range(self.tabs.count())
            if isinstance(editor := self.tabs.widget(index), ModelEditorWidget)
            and editor.study_root == root
        ]
        _, scenario = self._open_scenario_tab()
        if any(editor.restoring for editor in editors) or (
            scenario is not None
            and scenario.autosave is not None
            and scenario.autosave.busy
        ):
            self.statusBar().showMessage(
                "Finish editing operations before keeping this Study."
            )
            return
        selected, _filter = QFileDialog.getSaveFileName(
            self,
            "Keep as Study",
            str(Path(self._last_directory()) / Path(root).name),
            "Kinedym Study (*.kstudy)",
        )
        if not selected:
            return
        destination = Path(selected)
        if destination.suffix.casefold() != ".kstudy":
            destination = Path(f"{destination}.kstudy")
        model_drafts = {
            editor.revision_id: editor.toPlainText()
            for editor in editors
            if editor.document().isModified()
        }
        analysis_draft = None
        if (
            scenario is not None
            and scenario.study_root == root
            and scenario.autosave is not None
            and scenario.changed_values()
        ):
            analysis_draft = (
                replace(scenario.autosave.configuration, values=scenario.values()),
                scenario.configuration_generation,
            )
        try:
            resolved = destination.resolve()
            if any(
                resolved.is_relative_to(study.directory.name)
                for study in self._temporary_studies.values()
            ):
                raise ValueError(
                    "Choose a location outside the temporary Workbench folders."
                )
            saved = self._service.keep_study(
                root,
                destination,
                model_drafts=model_drafts,
                analysis_draft=analysis_draft,
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not keep Study", str(error))
            return
        temporary.kept = True
        self._rebuild_temporary_studies_menu()
        self._update_keep_study_action()
        try:
            self.open_study(saved, replace_approved=True)
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(
                self, "Could not reopen kept Study", f"{saved}\n\n{error}"
            )
            return
        for editor in editors:
            self._close_editor_autosave(editor, discard=False)
            self.tabs.removeTab(self.tabs.indexOf(editor))
            editor.deleteLater()
        self.open_run_detail(run_id, "Result table")

    def _open_example(self) -> None:
        dialog = ExampleLibraryDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        case = dialog.selected_case
        selected, _filter = QFileDialog.getSaveFileName(
            self,
            "Choose where to save your editable example Study",
            str(Path(self._last_directory()) / f"{case.slug}.kstudy"),
            "Kinedym Study (*.kstudy)",
        )
        if not selected:
            return
        target = Path(selected)
        if not target.name.endswith(".kstudy"):
            target = Path(f"{target}.kstudy")
        try:
            root = install_example(case.slug, target)
            self._remember_directory(root)
            self.open_study(root)
            with StudyRepository.open(root) as repository:
                configurations = {
                    item.configuration_id: item
                    for item in repository.list_configurations()
                }
                runs = repository.list_runs()
                if not runs:
                    raise ValueError("example has no completed Runs")
                run = next(
                    (
                        item
                        for item in runs
                        if configurations[item.configuration_id].kind
                        is AnalysisKind.SCENARIO
                    ),
                    runs[0],
                )
                kind = configurations[run.configuration_id].kind
            result_tab = {
                AnalysisKind.SCENARIO: "Result table",
                AnalysisKind.ESTIMATION: "Estimation result",
                AnalysisKind.MONTE_CARLO: "Forward result",
                AnalysisKind.ENSEMBLE: "Forward result",
            }.get(kind, "Summary")
            self.open_run_detail(run.run_id, result_tab)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open example", str(error))

    def _import_study(self) -> None:
        archive, _filter = QFileDialog.getOpenFileName(
            self,
            "Import Study archive",
            self._last_directory(),
            f"Kinedym Study archive (*{STUDY_ARCHIVE_SUFFIX})",
        )
        if not archive:
            return
        archive_path = Path(archive)
        if not archive_path.name.casefold().endswith(STUDY_ARCHIVE_SUFFIX):
            QMessageBox.critical(
                self,
                "Could not import Study",
                f"Study archive filename must end in {STUDY_ARCHIVE_SUFFIX}",
            )
            return
        self._remember_directory(archive_path)
        destination, _filter = QFileDialog.getSaveFileName(
            self,
            "Choose imported Study location",
            str(Path(self._last_directory()) / archive_path.stem),
            "Kinedym Study (*.kstudy)",
        )
        if not destination:
            return
        try:
            target = study_import_destination(destination)
            self._display(self._service.import_study(archive_path, target))
            self._remember_directory(target)
            self._remember_study(target)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not import Study", str(error))

    def _archive_study(self) -> None:
        if self._snapshot is None:
            return
        reply = QMessageBox.question(
            self,
            "Archive Study",
            f"Archive {self._snapshot.study_name!r}?\n\n"
            "This hides the Study from ordinary listings without deleting any data.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self._display(self._service.archive_study(self._snapshot.root))
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not archive Study", str(error))

    def _unarchive_study(self) -> None:
        if self._snapshot is None:
            return
        try:
            self._display(self._service.unarchive_study(self._snapshot.root))
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not unarchive Study", str(error))

    def _export_study_archive(self) -> None:
        if self._snapshot is None:
            return
        root_name = Path(self._snapshot.root).name
        if root_name.casefold().endswith(".kstudy"):
            suggested = f"{root_name}.zip"
        else:
            suggested = (
                f"{root_name or self._snapshot.study_name}{STUDY_ARCHIVE_SUFFIX}"
            )
        destination, _filter = QFileDialog.getSaveFileName(
            self,
            "Export Study archive",
            str(Path(self._last_directory()) / suggested),
            f"Kinedym Study archive (*{STUDY_ARCHIVE_SUFFIX})",
        )
        if not destination:
            return
        try:
            target = study_archive_output_path(destination)
            self._service.export_study(self._snapshot.root, target)
            self._remember_directory(target)
            QMessageBox.information(
                self,
                "Study archive exported",
                f"Wrote verified Study archive to {target}",
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not export Study archive", str(error))

    def _clean_up_project(self) -> None:
        if self._snapshot is None:
            return
        try:
            snapshot, report = self._service.garbage_collect(
                self._snapshot.root, dry_run=True
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not inspect project", str(error))
            return
        paths = cast(list[str], report.get("relative_paths", []))
        run_ids = cast(list[str], report.get("run_ids", []))
        artifact_ids = cast(list[str], report.get("artifact_ids", []))
        total = len(paths) + len(run_ids) + len(artifact_ids)
        if total == 0:
            QMessageBox.information(
                self,
                "Project is clean",
                "No reclaimable files, runs or artifacts were found.",
            )
            return
        summary = (
            f"{len(paths)} file(s), {len(run_ids)} run directory/directories and "
            f"{len(artifact_ids)} artifact record(s) are reclaimable."
        )
        reply = QMessageBox.question(
            self,
            "Clean up project",
            f"{summary}\n\nQuarantine reclaimable runs and delete the rest?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            return
        try:
            if reply == QMessageBox.StandardButton.Yes:
                snapshot, report = self._service.garbage_collect(
                    self._snapshot.root, dry_run=False
                )
                quarantined = len(
                    cast(tuple[str, ...], report.get("quarantined_paths", ()))
                )
                removed_files = len(
                    cast(tuple[str, ...], report.get("removed_paths", ()))
                )
                removed_artifacts = len(
                    cast(tuple[str, ...], report.get("removed_artifacts", ()))
                )
                QMessageBox.information(
                    self,
                    "Project cleaned up",
                    f"Quarantined {quarantined} run(s), removed {removed_files} "
                    f"file(s) and {removed_artifacts} artifact record(s).",
                )
            self._display(snapshot)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not clean up project", str(error))

    def _add_model(self) -> None:
        if self._snapshot is None:
            QMessageBox.information(
                self, "Add Model", "Create or open a Study before adding a model."
            )
            return
        selected, _filter = QFileDialog.getOpenFileName(
            self,
            "Add Kinedym model",
            self._last_directory(),
            "Kinedym models (*.kdym)",
        )
        if not selected:
            return
        self._remember_directory(Path(selected))
        default_name = Path(selected).stem.replace("_", " ").strip().title()
        dialog = ModelMetadataDialog(
            default_name,
            self,
            default_analysis_name="Baseline scenario",
            title="Add Model",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if not self._can_replace_active_scenario():
            return
        try:
            registered = self._editor_service.register_model(
                self._snapshot.root,
                selected,
                dialog.model_name,
                dialog.initial_analysis_name,
                dialog.model_notes,
            )
            if registered.configuration.kind is AnalysisKind.SCENARIO:
                scenario_index, scenario = self._open_scenario_tab()
                if scenario is not None:
                    if scenario.autosave is not None:
                        scenario.autosave.close(discard=bool(scenario.changed_values()))
                    self.tabs.removeTab(scenario_index)
                    scenario.deleteLater()
            self._display(self._service.open_study(self._snapshot.root))
            self.open_model_revision(registered.model_revision.revision_id)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not add Model", str(error))

    def _add_dataset(self) -> None:
        if self._snapshot is None:
            QMessageBox.information(
                self, "Add Data", "Create or open a Study before adding data."
            )
            return
        selected, _filter = QFileDialog.getOpenFileName(
            self,
            "Add dataset",
            self._last_directory(),
            "Data files (*.csv *.tsv *.json);;All files (*)",
        )
        if not selected:
            return
        self._remember_directory(Path(selected))
        default_name = Path(selected).stem.replace("_", " ").strip().title()
        name, accepted = QInputDialog.getText(
            self,
            "Name dataset",
            "Dataset name",
            text=default_name,
        )
        if not accepted or not name.strip():
            return
        try:
            self._display(
                self._service.add_dataset(self._snapshot.root, selected, name)
            )
            self.statusBar().showMessage(f"Added dataset {name.strip()}")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not add Data", str(error))

    def _launch_declared_task(self, task: DeclaredTask) -> None:
        if self._snapshot is None:
            return
        if self._snapshot.lifecycle_state is StudyLifecycleState.ARCHIVED:
            self.statusBar().showMessage("Restore this Study before running a task.")
            return
        if task.requirements:
            self._create_analysis(
                model_revision_id=task.model_revision_id, declared_task=task
            )
            return
        if not self._can_replace_active_scenario():
            return
        try:
            template = task.template
            created = self._service.create_declared_analysis(
                self._snapshot.root,
                task.model_revision_id,
                template.task_name,
                template.kind,
                template.task_name,
                task.dataset_revision_ids,
                reuse_existing=True,
            )
            self._open_created_analysis(created, declared_run_name=template.task_name)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not run task", str(error))

    def _create_analysis(
        self,
        *,
        model_revision_id: str | None = None,
        declared_task: DeclaredTask | None = None,
    ) -> None:
        if self._snapshot is None:
            return
        root = self._snapshot.root
        models = explorer_nodes(
            self._snapshot, ExplorerNodeKind.MODEL, ExplorerNodeKind.MODEL_REVISION
        )
        if not models:
            QMessageBox.information(
                self,
                "Create Analysis",
                "Add a model before creating an analysis.",
            )
            return
        models_with_templates: list[
            tuple[ExplorerNode, tuple[AnalysisTemplate, ...]]
        ] = []
        try:
            with StudyRepository.open(self._snapshot.root) as repository:
                datasets = tuple(
                    ExplorerNode(
                        ExplorerNodeKind.DATASET,
                        revision.revision_id,
                        revision.name
                        if revision.name == Path(revision.source_path).name
                        else f"{revision.name} ({Path(revision.source_path).name})",
                        revision.snapshot_status.value,
                    )
                    for revision in repository.list_dataset_revisions()
                )
            for model in models:
                if model.entity_id is not None and (
                    declared_task is None
                    or model.entity_id == declared_task.model_revision_id
                ):
                    models_with_templates.append(
                        (
                            replace(model, title=f"{model.title} ({model.detail})")
                            if model.kind is ExplorerNodeKind.MODEL_REVISION
                            else model,
                            (declared_task.template,)
                            if declared_task is not None
                            else self._service.available_analysis_templates(
                                self._snapshot.root, model.entity_id
                            ),
                        )
                    )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not inspect Model", str(error))
            return
        if not models_with_templates:
            return

        def create(
            model: ExplorerNode,
            template: AnalysisTemplate | None,
            name: str,
            dataset_ids: tuple[str, ...],
        ) -> CreatedAnalysis | None:
            if model.entity_id is None or not self._can_replace_active_scenario():
                return None
            if template is None:
                return self._service.create_scenario_analysis(
                    root, model.entity_id, name
                )
            return self._service.create_declared_analysis(
                root,
                model.entity_id,
                name,
                template.kind,
                template.task_name,
                dataset_ids,
                reuse_existing=declared_task is not None,
            )

        dialog = AnalysisCreationDialog(
            tuple(models_with_templates),
            datasets,
            self,
            initial_model_revision_id=model_revision_id,
            preferred_kind=self._snapshot.study_kind,
            declared_task_only=declared_task is not None,
            import_dataset=lambda path, kind: self._import_analysis_dataset(
                root, path, kind
            ),
            create_analysis=create,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            if dialog.imported_datasets:
                self._display(self._service.open_study(root))
            return
        try:
            if dialog.created_analysis is not None:
                self._open_created_analysis(
                    dialog.created_analysis,
                    declared_run_name=dialog.analysis_name
                    if declared_task is not None
                    else None,
                )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open Analysis", str(error))

    def _open_created_analysis(
        self, created: CreatedAnalysis, *, declared_run_name: str | None
    ) -> None:
        if self._snapshot is None:
            return
        if created.snapshot.root != self._snapshot.root:
            self.open_study(created.snapshot.root, replace_approved=True)
        else:
            scenario_index, scenario = self._open_scenario_tab()
            if scenario is not None:
                if scenario.autosave is not None:
                    scenario.autosave.close(discard=bool(scenario.changed_values()))
                self.tabs.removeTab(scenario_index)
                scenario.deleteLater()
            self._display(created.snapshot)
        self.open_analysis_configuration(created.configuration_id)
        widget = self.tabs.currentWidget()
        if (
            declared_run_name is not None
            and isinstance(widget, ScenarioEditorWidget | DeclaredAnalysisWidget)
            and widget.configuration_id == created.configuration_id
        ):
            self.run_active_analysis(declared_run_name=declared_run_name)

    def _import_analysis_dataset(
        self, root: str, logical_path: str, kind: AnalysisKind
    ) -> ExplorerNode | None:
        source, _filter = QFileDialog.getOpenFileName(
            self,
            f"Import {logical_path}",
            self._last_directory(),
            "Data files (*.csv *.tsv *.json);;All files (*)",
        )
        if not source:
            return None
        path = Path(source)
        required = Path(logical_path).name
        if (
            kind in {AnalysisKind.ENSEMBLE, AnalysisKind.ESTIMATION}
            and path.name != required
        ):
            raise ValueError(f"Select a file named {required!r} for {logical_path!r}.")
        revision = DatasetSnapshotService().register(root, path)
        self._remember_directory(path)
        return ExplorerNode(
            ExplorerNodeKind.DATASET,
            revision.revision_id,
            revision.name,
            revision.snapshot_status.value,
        )

    def _switch_current_analysis(self) -> None:
        if self._snapshot is None:
            return
        with StudyRepository.open(self._snapshot.root) as repository:
            configurations = repository.list_configurations()
            active_id = repository.active_configuration_id()
        if active_id is None:
            active_id = self._snapshot.active_configuration_id
        if len(configurations) < 2:
            return
        choices = tuple(
            sorted(
                configurations,
                key=lambda item: (item.name.casefold(), item.configuration_id),
            )
        )
        labels = [
            f"{item.name} ({item.kind.value}) · {item.configuration_id[:8]}"
            for item in choices
        ]
        selected, accepted = QInputDialog.getItem(
            self,
            "Switch Current Analysis",
            "Saved analysis",
            labels,
            next(
                (
                    index
                    for index, item in enumerate(choices)
                    if item.configuration_id == active_id
                ),
                0,
            ),
            False,
        )
        if not accepted:
            return
        index = labels.index(selected)
        configuration = choices[index]
        if configuration.configuration_id == active_id:
            return
        self.open_analysis_configuration(configuration.configuration_id)

    def _copy_study(self) -> None:
        if self._snapshot is None:
            QMessageBox.information(self, "Copy Study", "Open a Study first.")
            return
        selected = QFileDialog.getExistingDirectory(
            self, "Copy Study To", self._last_directory()
        )
        if selected:
            self._remember_directory(Path(selected))
            source = Path(self._snapshot.root)
            destination = Path(selected) / source.name
            try:
                self._display(self._service.copy_study(source, destination))
                self._remember_study(destination)
            except (OSError, ValueError, RuntimeError) as error:
                QMessageBox.critical(self, "Could not copy Study", str(error))

    def _publish_library_version_from_menu(self) -> None:
        if self._snapshot is None:
            return
        self._run_publish_library_version_dialog(None)

    def _publish_library_version(self) -> None:
        item = self._selected_explorer_item
        if item is None or self._snapshot is None:
            return
        model_id = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(model_id, str) or not model_id:
            return
        self._run_publish_library_version_dialog(model_id)

    def _run_publish_library_version_dialog(self, initial_model_id: str | None) -> None:
        if self._snapshot is None:
            return
        try:
            with StudyRepository.open(self._snapshot.root) as repository:
                revisions = repository.list_model_revisions()
                metadata = {
                    revision.revision_id: repository.get_model_user_metadata(
                        revision.revision_id
                    )
                    for revision in revisions
                }
            models = self._library_service.list_library_models(
                self._snapshot.root, limit=200
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not list library models", str(error))
            return
        if not models:
            reply = QMessageBox.question(
                self,
                "No library models",
                "There are no library models yet. Create one from a model revision?",
            )
            if reply is not QMessageBox.StandardButton.Yes:
                return
            self._create_library_model()
            return
        if not revisions:
            QMessageBox.information(
                self, "No model revisions", "Register a model before publishing."
            )
            return
        dialog = PublishLibraryVersionDialog(
            models, revisions, metadata, self, initial_model_id=initial_model_id
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        selected_model = dialog.selected_model
        selected_revision = dialog.selected_revision
        if selected_revision is None:
            return
        try:
            version = self._library_service.publish_version(
                self._snapshot.root,
                selected_model.model_id,
                selected_revision.revision_id,
                name=dialog.version_name,
                notes=dialog.version_notes,
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not publish version", str(error))
            return
        self._apply_explorer_search()
        self.statusBar().showMessage(
            f"Published library version {version.version_id[:8]}."
        )

    def _create_library_model(self) -> None:
        if self._snapshot is None:
            return
        try:
            with StudyRepository.open(self._snapshot.root) as repository:
                revisions = repository.list_model_revisions()
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not list model revisions", str(error))
            return
        if not revisions:
            QMessageBox.information(
                self,
                "No model revisions",
                "Register a model before creating a library model.",
            )
            return
        metadata: dict[str, ModelUserMetadata | None] = {}
        try:
            with StudyRepository.open(self._snapshot.root) as repository:
                metadata = {
                    revision.revision_id: repository.get_model_user_metadata(
                        revision.revision_id
                    )
                    for revision in revisions
                }
        except (OSError, sqlite3.Error, ValueError, RuntimeError):
            pass
        labels: list[str] = []
        for revision in revisions:
            user_metadata = metadata.get(revision.revision_id)
            if user_metadata is not None:
                display_name = user_metadata.name
            else:
                display_name = revision.revision_id[:8]
            labels.append(f"{display_name} · {revision.created_at}")
        selected_label, accepted = QInputDialog.getItem(
            self,
            "Create Library Model",
            "Choose a draft model revision",
            labels,
            0,
            False,
        )
        if not accepted:
            return
        revision = revisions[labels.index(selected_label)]
        name, accepted = QInputDialog.getText(
            self, "Create Library Model", "Library model name"
        )
        clean_name = name.strip()
        if not accepted or not clean_name:
            return
        try:
            self._library_service.create_library_model(
                self._snapshot.root,
                clean_name,
                draft_revision_id=revision.revision_id,
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not create library model", str(error))
            return
        self._apply_explorer_search()
        self.statusBar().showMessage(f"Created library model {clean_name}.")

    def _create_study_from_library_version_menu(self) -> None:
        if self._snapshot is None:
            return
        self._run_create_study_from_library_version_dialog(None)

    def _create_study_from_selected_library_version(self) -> None:
        item = self._selected_explorer_item
        if item is None or self._snapshot is None:
            return
        version_id = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(version_id, str) or not version_id:
            return
        self._create_study_from_library_version(version_id)

    def _create_study_from_library_version(self, version_id: str) -> None:
        self._run_create_study_from_library_version_dialog(version_id)

    def _create_study_from_latest_library_version(self) -> None:
        item = self._selected_explorer_item
        if item is None or self._snapshot is None:
            return
        model_id = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(model_id, str) or not model_id:
            return
        try:
            versions = self._library_service.list_library_versions(
                self._snapshot.root, model_id, limit=1
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not list versions", str(error))
            return
        if not versions:
            QMessageBox.information(
                self, "No versions", "This library model has no published versions."
            )
            return
        self._run_create_study_from_library_version_dialog(versions[0].version_id)

    def _run_create_study_from_library_version_dialog(
        self, initial_version_id: str | None
    ) -> None:
        if self._snapshot is None:
            return
        try:
            models = self._library_service.list_library_models(
                self._snapshot.root, limit=200
            )
            pairs: list[tuple[LibraryModel, LibraryVersion]] = []
            for model in models:
                versions = self._library_service.list_library_versions(
                    self._snapshot.root, model.model_id, limit=200
                )
                pairs.extend((model, version) for version in versions)
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not list library versions", str(error))
            return
        if not pairs:
            QMessageBox.information(
                self,
                "No library versions",
                "There are no published library versions to create a Study from.",
            )
            return
        dialog = CreateStudyFromLibraryVersionDialog(
            tuple(pairs), self, initial_version_id=initial_version_id
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        model, version = dialog.selected_version
        selected, _filter = QFileDialog.getSaveFileName(
            self,
            "Choose Study location",
            str(Path(self._last_directory()) / f"{dialog.study_name}.kstudy"),
            "Kinedym Study (*.kstudy)",
        )
        if not selected:
            return
        destination = Path(selected)
        if not destination.name.endswith(".kstudy"):
            destination = Path(f"{destination}.kstudy")
        self._remember_directory(destination)
        try:
            self._library_service.create_study_from_library_version(
                self._snapshot.root,
                version.version_id,
                destination,
                dialog.study_name,
                analysis_name=dialog.analysis_name,
            )
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not create Study", str(error))
            return
        try:
            self._display(self._service.open_study(destination))
            self._remember_study(destination)
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open new Study", str(error))
            return
        self.statusBar().showMessage(
            f"Created Study {dialog.study_name} from library version."
        )

    def _open_with_error(self, root: Path) -> None:
        try:
            self.open_study(root)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(
                self,
                "Could not open Study",
                f"{error}\n\n"
                "Choose a Study directory containing study.json and study.sqlite.",
            )

    def _show_selection(
        self, current: QTreeWidgetItem | None, _previous: QTreeWidgetItem | None
    ) -> None:
        self._selected_explorer_item = current
        self._update_restore_action()
        self.technical_details_button.setChecked(False)
        if current is None:
            self.inspector.clear()
            self.selection_action_button.setVisible(False)
            self.edit_run_metadata_button.setVisible(False)
            self.edit_run_tags_button.setVisible(False)
            self.edit_model_metadata_button.setVisible(False)
            self.rename_analysis_button.setVisible(False)
            self.edit_comparison_button.setVisible(False)
            self.retry_run_button.setVisible(False)
            self.rerun_frozen_button.setVisible(False)
            self.fork_frozen_button.setVisible(False)
            self._update_run_comparison_action()
            self.technical_details_button.setVisible(False)
            return
        title = current.text(0)
        detail = current.text(1)
        description = current.data(0, int(Qt.ItemDataRole.UserRole) + 1)
        entity_id = current.data(0, Qt.ItemDataRole.UserRole)
        kind = current.data(1, Qt.ItemDataRole.UserRole)
        kind_text = kind if isinstance(kind, str) else ""
        explanation, action = _selection_guidance(kind_text, detail)
        if kind_text == "group":
            action = _group_action(title)
        lines = [title, explanation]
        if detail:
            lines.append(detail)
        if isinstance(description, str) and description:
            heading = "Requirements" if kind_text == "declared_task" else "Notes"
            lines.append(f"{heading}\n{description}")
        self._selection_summary = "\n\n".join(lines)
        self._selection_entity_id = entity_id if isinstance(entity_id, str) else ""
        self.inspector.setPlainText(self._selection_summary)
        self.selection_action_button.setText(action)
        self.selection_action_button.setVisible(bool(action))
        self.edit_run_metadata_button.setVisible(kind_text == "run")
        self.edit_run_tags_button.setVisible(kind_text == "run")
        self.edit_model_metadata_button.setVisible(
            kind_text in {"model", "model_revision"}
        )
        self.rename_analysis_button.setVisible(kind_text == "analysis")
        self.edit_comparison_button.setVisible(kind_text == "comparison")
        self.retry_run_button.setVisible(
            kind_text == "run"
            and current.data(0, int(Qt.ItemDataRole.UserRole) + 3) is True
        )
        can_replay = (
            kind_text == "run"
            and current.data(0, int(Qt.ItemDataRole.UserRole) + 4) is True
        )
        self.rerun_frozen_button.setVisible(can_replay)
        self.fork_frozen_button.setVisible(can_replay)
        if kind_text == "run":
            completed = detail.casefold().startswith("completed ·")
            self.retry_run_button.setText(
                "Create analysis from Run…" if completed else "Open analysis settings…"
            )
        self.technical_details_button.setVisible(bool(self._selection_entity_id))
        self._update_run_comparison_action()

    def _update_run_comparison_action(self) -> None:
        selected_runs = tuple(
            item
            for item in self.history_explorer.selectedItems()
            if item.data(1, Qt.ItemDataRole.UserRole) == "run"
        )
        can_compare = len(selected_runs) == 2 and all(
            item.text(1).casefold().startswith("completed ·") for item in selected_runs
        )
        self.compare_runs_action.setEnabled(can_compare)
        self.compare_settings_action.setEnabled(len(selected_runs) == 2)
        self.compare_runs_button.setVisible(can_compare)
        if can_compare:
            names = " and ".join(item.text(0) for item in selected_runs)
            self.compare_runs_button.setToolTip(f"Compare {names}")

    def _show_explorer_context_menu(self, tree: QTreeWidget, position: QPoint) -> None:
        item = tree.itemAt(position)
        if item is None:
            return
        tree.setCurrentItem(item)
        menu = self._explorer_context_menu(item)
        if not menu.isEmpty():
            menu.exec(tree.viewport().mapToGlobal(position))

    def _explorer_context_menu(self, item: QTreeWidgetItem) -> QMenu:
        menu = QMenu(self)
        kind = item.data(1, Qt.ItemDataRole.UserRole)
        kind_text = kind if isinstance(kind, str) else ""
        _explanation, primary_action = _selection_guidance(kind_text, item.text(1))
        if kind_text == "group":
            primary_action = _group_action(item.text(0))
        if primary_action:
            menu.addAction(primary_action, self._open_selected_item)
        if kind_text == "library_model":
            model_id = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(model_id, str) and model_id:
                menu.addAction("Publish version…", self._publish_library_version)
                menu.addAction(
                    "Create Study from latest version…",
                    self._create_study_from_latest_library_version,
                )
        elif kind_text == "library_version":
            menu.addAction(
                "Create Study from this version…",
                self._create_study_from_selected_library_version,
            )
        elif kind_text == "library_draft":
            menu.addAction("Open draft revision", self._open_selected_item)
        if kind_text == "run":
            menu.addAction("Edit name and notes…", self._edit_selected_run_metadata)
            menu.addAction(
                "Remove bookmark"
                if BOOKMARK_TAG in _item_tags(item)
                else "Bookmark Run",
                self._toggle_selected_run_bookmark,
            )
            menu.addAction("Edit tags and bookmark…", self._edit_selected_run_tags)
            if item.data(0, int(Qt.ItemDataRole.UserRole) + 4) is True:
                menu.addAction(
                    "Rerun Frozen Inputs…",
                    lambda: self._start_scenario_replay(fork=False),
                )
                menu.addAction(
                    "Fork from Frozen Inputs…",
                    lambda: self._start_scenario_replay(fork=True),
                )
            if item.data(0, int(Qt.ItemDataRole.UserRole) + 3) is True:
                menu.addAction(
                    (
                        "Create analysis from Run…"
                        if item.text(1).casefold().startswith("completed ·")
                        else "Open analysis settings…"
                    ),
                    self._retry_selected_run,
                )
        elif kind_text in {"model", "model_revision"}:
            menu.addAction(
                "Edit model name and notes…", self._edit_selected_model_metadata
            )
        elif kind_text == "analysis":
            menu.addAction("Rename analysis…", self._rename_selected_analysis)
        elif kind_text == "comparison":
            menu.addAction(
                "Edit comparison name and notes…",
                self._edit_selected_comparison_metadata,
            )
            menu.addAction(
                "Browse comparison revisions…", self._browse_selected_comparison
            )
        if (
            kind_text in {"model", "model_revision", "run"}
            and self.restore_source_action.isEnabled()
        ):
            menu.addAction(self.restore_source_action)
        entity_id = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(entity_id, str) and entity_id:
            menu.addSeparator()
            menu.addAction(
                "Show technical details", self._show_context_technical_details
            )
        return menu

    def _show_context_technical_details(self) -> None:
        self.show_inspector_action.setChecked(True)
        self.technical_details_button.setChecked(True)
        self.inspector.setFocus()

    def _open_selected_item(self) -> None:
        item = self._selected_explorer_item
        if item is None:
            return
        kind = item.data(1, Qt.ItemDataRole.UserRole)
        if kind == "group":
            action = _group_action(item.text(0))
            if action == "Add model":
                self._add_model()
            elif action == "Add data":
                self._add_dataset()
            elif action == "Create analysis":
                self._create_analysis()
            return
        self._open_tree_item(item, 0)

    def _edit_selected_run_metadata(self) -> None:
        item = self._selected_explorer_item
        if item is None or self._snapshot is None:
            return
        kind = item.data(1, Qt.ItemDataRole.UserRole)
        run_id = item.data(0, Qt.ItemDataRole.UserRole)
        notes = item.data(0, int(Qt.ItemDataRole.UserRole) + 1)
        if kind != "run" or not isinstance(run_id, str) or not run_id:
            return
        dialog = RunMetadataDialog(
            item.text(0),
            self,
            default_notes=notes if isinstance(notes, str) else None,
            title="Edit Run details",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            snapshot = self._service.update_run_user_metadata(
                self._snapshot.root,
                run_id,
                dialog.simulation_name,
                dialog.simulation_notes,
            )
            self._display(snapshot)
            self.statusBar().showMessage("Updated Run name and notes.")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not update Run details", str(error))

    def _selected_run_tags(self) -> tuple[str, tuple[str, ...], QTreeWidgetItem] | None:
        item = self._selected_explorer_item
        run_id = None if item is None else item.data(0, Qt.ItemDataRole.UserRole)
        if (
            item is None
            or item.data(1, Qt.ItemDataRole.UserRole) != "run"
            or not isinstance(run_id, str)
            or not run_id
        ):
            return None
        return run_id, _item_tags(item), item

    def _edit_selected_run_tags(self) -> None:
        selected = self._selected_run_tags()
        if selected is None or self._snapshot is None:
            return
        run_id, tags, item = selected
        dialog = RunTagsDialog(item.text(0), tags, self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        chosen = dialog.selected_tags if accepted else tags
        dialog.deleteLater()
        if accepted:
            self._apply_run_tags(run_id, chosen, "Updated Run tags.")

    def _toggle_selected_run_bookmark(self) -> None:
        selected = self._selected_run_tags()
        if selected is None:
            return
        run_id, tags, _item = selected
        updated = toggled_bookmark(tags)
        self._apply_run_tags(
            run_id,
            updated,
            "Bookmarked Run." if BOOKMARK_TAG in updated else "Removed bookmark.",
        )

    def _apply_run_tags(self, run_id: str, tags: tuple[str, ...], message: str) -> None:
        if self._snapshot is None:
            return
        try:
            snapshot = self._service.update_run_tags(self._snapshot.root, run_id, tags)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not update Run tags", str(error))
            return
        self._display(snapshot)
        self.statusBar().showMessage(message)

    def _edit_selected_model_metadata(self) -> None:
        item = self._selected_explorer_item
        if item is None or self._snapshot is None:
            return
        kind = item.data(1, Qt.ItemDataRole.UserRole)
        revision_id = item.data(0, Qt.ItemDataRole.UserRole)
        notes = item.data(0, int(Qt.ItemDataRole.UserRole) + 1)
        if (
            kind not in {"model", "model_revision"}
            or not isinstance(revision_id, str)
            or not revision_id
        ):
            return
        dialog = ModelMetadataDialog(
            item.text(0),
            self,
            default_notes=notes if isinstance(notes, str) else None,
            title="Edit model details",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            snapshot = self._service.update_model_user_metadata(
                self._snapshot.root,
                revision_id,
                dialog.model_name,
                dialog.model_notes,
            )
            self._display(snapshot)
            self.statusBar().showMessage("Updated model name and notes.")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not update model details", str(error))

    def _rename_selected_analysis(self) -> None:
        item = self._selected_explorer_item
        if item is None or self._snapshot is None:
            return
        kind = item.data(1, Qt.ItemDataRole.UserRole)
        configuration_id = item.data(0, Qt.ItemDataRole.UserRole)
        if (
            kind != "analysis"
            or not isinstance(configuration_id, str)
            or not configuration_id
        ):
            return
        name, accepted = QInputDialog.getText(
            self,
            "Rename saved analysis",
            "Analysis name",
            text=item.text(0),
        )
        if not accepted:
            return
        try:
            snapshot = self._service.rename_analysis(
                self._snapshot.root, configuration_id, name
            )
            self._display(snapshot)
            self.statusBar().showMessage("Renamed saved analysis.")
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not rename analysis", str(error))

    def _selected_comparison(self) -> tuple[str, QTreeWidgetItem] | None:
        item = self._selected_explorer_item
        comparison_id = None if item is None else item.data(0, Qt.ItemDataRole.UserRole)
        if (
            item is None
            or item.data(1, Qt.ItemDataRole.UserRole) != "comparison"
            or not isinstance(comparison_id, str)
            or not comparison_id
        ):
            return None
        return comparison_id, item

    def _edit_selected_comparison_metadata(self) -> None:
        selected = self._selected_comparison()
        if selected is None or self._snapshot is None:
            return
        comparison_id, item = selected
        root = self._snapshot.root
        notes = item.data(0, int(Qt.ItemDataRole.UserRole) + 1)
        dialog = ComparisonMetadataDialog(
            item.text(0), notes if isinstance(notes, str) else None, self
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        name, new_notes = dialog.comparison_name, dialog.comparison_notes
        dialog.deleteLater()
        if not accepted or self._snapshot is None or self._snapshot.root != root:
            return
        try:
            snapshot = self._service.update_saved_comparison_metadata(
                root, comparison_id, name, new_notes
            )
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not edit comparison", str(error))
            return
        for index in range(self.tabs.count()):
            view = self.tabs.widget(index)
            if (
                isinstance(view, ScenarioComparisonWidget | ForwardComparisonWidget)
                and view.property("kinedym_comparison_study") == root
                and (reference := view.save_bar.reference) is not None
                and reference.comparison.comparison_id == comparison_id
            ):
                comparison = replace(
                    reference.comparison, name=name, notes=new_notes or None
                )
                view.save_bar.show_saved(replace(reference, comparison=comparison))
                self.tabs.setTabText(index, comparison.name)
        self._display(snapshot)
        self.statusBar().showMessage("Updated saved comparison details.")

    def _browse_selected_comparison(self) -> None:
        selected = self._selected_comparison()
        if selected is None or self._snapshot is None:
            return
        root = self._snapshot.root
        dialog = HistorySelectionDialog(
            root,
            HistoryQuery(HistoryKind.COMPARISON_REVISIONS, comparison_id=selected[0]),
            self,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        entry = dialog.selected_entry
        dialog.browser.close_requests()
        dialog.deleteLater()
        if accepted and entry is not None:
            self._open_saved_comparison(root, entry.entity_id)

    def _refresh_explorer(self, root: str) -> None:
        if self._snapshot is None or self._snapshot.root != root:
            return
        try:
            self._display(self._service.open_study(root))
        except (OSError, ValueError, RuntimeError) as error:
            self.statusBar().showMessage(f"Could not refresh Study contents: {error}")

    def open_run_history(
        self,
        configuration_id: str | None = None,
        *,
        baseline: HistoryEntry | None = None,
    ) -> None:
        if self._snapshot is None:
            return
        root = self._snapshot.root
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, HistoryBrowserWidget)
                and widget.root == root
                and widget.query.kind is HistoryKind.RUNS
                and widget.property("history_analysis_id") == (configuration_id or "")
            ):
                if baseline is not None:
                    widget.retain_baseline(baseline)
                self.tabs.setCurrentIndex(index)
                return
        choices = tuple(
            (node.entity_id, node.title)
            for node in explorer_nodes(self._snapshot, ExplorerNodeKind.ANALYSIS)
            if node.entity_id is not None
        )
        try:
            with StudyRepository.open(root) as repository:
                tags = repository.run_tags()
                seeds = repository.indexed_seeds()
                quantities = repository.quantity_names()
                models: dict[str, str] = {}
                for revision in repository.list_model_revisions(
                    include_run_snapshots=False
                ):
                    metadata = repository.get_model_user_metadata(revision.revision_id)
                    model_id = repository.model_identity_for_revision(
                        revision.revision_id
                    ).model_id
                    if metadata is not None:
                        models.setdefault(model_id, metadata.name)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not open Run history", str(error))
            return
        browser = HistoryBrowserWidget(
            root,
            HistoryQuery(configuration_id=configuration_id),
            analysis_choices=choices,
            tag_choices=tags,
            model_choices=tuple(
                sorted(models.items(), key=lambda item: (item[1].casefold(), item[0]))
            ),
            seed_choices=seeds,
            quantity_choices=quantities,
        )
        browser.setProperty("history_analysis_id", configuration_id or "")
        browser.open_requested.connect(
            lambda run_id: self._open_history_run(root, run_id)
        )
        browser.comparison_requested.connect(
            lambda baseline_id, variant_id: self._compare_runs(
                root, baseline_id, variant_id
            )
        )
        browser.settings_requested.connect(
            lambda baseline_id, variant_id: self._compare_settings(
                root, baseline_id, variant_id
            )
        )
        if baseline is not None:
            browser.retain_baseline(baseline)
        self.tabs.setCurrentIndex(self.tabs.addTab(browser, "Run history"))

    def open_provenance_timeline(self) -> None:
        if self._snapshot is None:
            return
        root = self._snapshot.root
        for index in range(self.tabs.count()):
            widget = self.tabs.widget(index)
            if (
                isinstance(widget, HistoryBrowserWidget)
                and widget.root == root
                and widget.query.kind is HistoryKind.UNIFIED
            ):
                self.tabs.setCurrentIndex(index)
                return
        browser = HistoryBrowserWidget(
            root,
            HistoryQuery(HistoryKind.UNIFIED),
            service=StudyHistoryService(),
        )
        browser.open_requested.connect(
            lambda _entity_id: self._open_unified_timeline_entity(root)
        )
        self.tabs.setCurrentIndex(self.tabs.addTab(browser, "Provenance timeline"))

    def _open_unified_timeline_entity(self, root: str) -> None:
        if self._snapshot is None or self._snapshot.root != root:
            return
        browser = self.sender()
        if not isinstance(browser, HistoryBrowserWidget):
            return
        entry = browser.selected_entry
        if entry is None:
            return
        if entry.kind is HistoryKind.RUNS:
            self._open_history_run(root, entry.entity_id)
        elif entry.kind is HistoryKind.MODEL_REVISIONS:
            self.open_model_revision(entry.entity_id)
        elif entry.kind is HistoryKind.COMPARISON_REVISIONS:
            self._open_saved_comparison(root, entry.entity_id)
        elif entry.kind is HistoryKind.ANALYSIS_VERSIONS:
            self._open_analysis_version(entry.entity_id, entry.name)

    def _open_history_run(self, root: str, run_id: str) -> None:
        if self._snapshot is not None and self._snapshot.root == root:
            self.open_run_detail(run_id)

    def _start_scenario_replay(self, *, fork: bool) -> None:
        item = self._selected_explorer_item
        if (
            self._snapshot is None
            or item is None
            or item.data(1, Qt.ItemDataRole.UserRole) != "run"
            or item.data(0, int(Qt.ItemDataRole.UserRole) + 4) is not True
            or self._replay_job is not None
        ):
            return
        if not fork and self._worker_manager.active:
            self.statusBar().showMessage("Wait for or cancel the active Run first.")
            return
        run_id = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(run_id, str):
            return
        job = ScenarioReplayJob(self._snapshot.root, run_id, fork=fork, parent=self)
        self._replay_job = job
        job.finished.connect(lambda: self._scenario_replay_finished(job))
        self.statusBar().showMessage("Verifying captured scenario inputs…")
        job.preview()

    def _scenario_replay_finished(self, job: ScenarioReplayJob) -> None:
        if self._replay_job is not job:
            return
        if self._snapshot is None or self._snapshot.root != job.root:
            self._finish_scenario_replay(job)
            return
        if job.error is not None:
            message = job.error
            self._finish_scenario_replay(job)
            QMessageBox.critical(self, "Could not use frozen inputs", message)
            return
        if isinstance(job.value, ScenarioFork):
            name = job.value.configuration.name
            self._finish_scenario_replay(job)
            self._display(self._service.open_study(job.root))
            self.statusBar().showMessage(f"Created independent analysis {name}.")
            return
        if not isinstance(job.value, ScenarioReplayPreview):
            self._finish_scenario_replay(job)
            return
        dialog = ScenarioReplayDialog(job.value, fork=job.fork, parent=self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        approval, name = dialog.approval, dialog.name.text().strip()
        dialog.deleteLater()
        if not accepted:
            self._finish_scenario_replay(job)
            self.statusBar().showMessage("Frozen input operation cancelled.")
            return
        if job.fork:
            self.statusBar().showMessage("Creating independent analysis…")
            job.create_fork(approval, name)
            return
        self._finish_scenario_replay(job)
        if self._worker_manager.active:
            self.statusBar().showMessage("Wait for or cancel the active Run first.")
            return
        manager = ScenarioWorkerManager()
        try:
            manager.start(
                job.root,
                approval.configuration_id,
                simulation_name=name,
                replay=approval,
            )
        except (OSError, RuntimeError, ValueError) as error:
            QMessageBox.critical(self, "Could not start frozen rerun", str(error))
            return
        self._worker_manager = manager
        self._active_run_name = name
        self._running_scenario_id = None
        self._running_scenario_variant_id = None
        self.job_log.clear()
        self._show_job_status(f"{name}: starting")
        self.cancel_job_button.setEnabled(True)
        self.activity_tabs.setCurrentIndex(0)
        self._set_activity_panel_visible(True)

    def _finish_scenario_replay(self, job: ScenarioReplayJob) -> None:
        self._replay_job = None
        job.close()
        job.deleteLater()

    def _retry_selected_run(self) -> None:
        item = self._selected_explorer_item
        if item is None:
            return
        run_id = item.data(0, Qt.ItemDataRole.UserRole)
        configuration_id = item.data(0, int(Qt.ItemDataRole.UserRole) + 2)
        retry_supported = item.data(0, int(Qt.ItemDataRole.UserRole) + 3)
        if not isinstance(configuration_id, str) or not configuration_id:
            return
        if retry_supported is not True:
            return
        if item.text(1).casefold().startswith("completed ·"):
            if isinstance(run_id, str) and run_id:
                self._make_run_editable(run_id)
        else:
            self.open_scenario_configuration(configuration_id)

    def _make_run_editable(self, run_id: str) -> None:
        if self._snapshot is None or not self._can_replace_active_scenario():
            return
        try:
            configuration = self._scenario_service.copy_completed_run(
                self._snapshot.root, run_id
            )
            self._display(self._service.open_study(self._snapshot.root))
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "Could not create analysis from Run", str(error))
            return
        self.explorer_tabs.setCurrentWidget(self.explorer)
        self.open_scenario_configuration(
            configuration.configuration_id, replace_approved=True
        )
        self.statusBar().showMessage(f"Created analysis {configuration.name}")

    def _show_technical_details(self, visible: bool) -> None:
        self.technical_details_button.setText(
            "Hide technical details" if visible else "Show technical details"
        )
        if visible and self._selection_entity_id:
            technical_details = (
                f"{self._selection_summary}\n\n"
                f"Technical ID\n{self._selection_entity_id}"
            )
            self.inspector.setPlainText(technical_details)
        else:
            self.inspector.setPlainText(self._selection_summary)


def _selection_guidance(kind: str, detail: str = "") -> tuple[str, str]:
    if kind == "declared_task":
        state = detail.rpartition(" · ")[2]
        if state == "Archived Study":
            return "Restore the Study to run its tasks.", ""
        if state == "Needs data":
            return (
                "This task needs Study datasets before it can run.",
                "Review task inputs",
            )
        if state == "Linked Study":
            return (
                "Run this declaration in a Study of its analysis kind.",
                "Run in linked Study",
            )
        return "Run this declaration with its saved model inputs.", "Run task"
    guidance = {
        "group": (
            "A section of the Study. Expand it to browse its contents.",
            "",
        ),
        "model": (
            "A model and its analyses. Open the current revision to review the source.",
            "Open model",
        ),
        "model_revision": (
            "An earlier model revision. Open it to review the saved source.",
            "Open revision",
        ),
        "dataset": (
            "A snapshotted dataset used as a reproducible analysis input.",
            "Open dataset",
        ),
        "comparison": (
            "A saved comparison of two Runs. Opening it re-verifies the latest "
            "revision's Runs and result files.",
            "Open comparison",
        ),
        "analysis": (
            "An analysis with its own settings and Runs.",
            "Open analysis",
        ),
        "analysis_version": (
            "A named snapshot of analysis settings and its model revision.",
            "Inspect version",
        ),
        "variant": (
            "A named set of changes to its parent analysis.",
            "Open variant",
        ),
        "artifact": (
            "A verified file produced by this Run. Open the Run to view its results.",
            "View Run artifacts",
        ),
        "run_component": (
            "A frozen part of the Run. Open it to inspect the capture.",
            "Inspect frozen Run",
        ),
        "results": (
            "Verified results for this Run. Expand to choose a view.",
            "View results",
        ),
        "result_view": (
            "A plot or table from this Run.",
            "Open result view",
        ),
        "library_model": (
            "A project-level reusable model with published versions.",
            "Publish version",
        ),
        "library_version": (
            "An immutable published version of a library model.",
            "Create Study from version",
        ),
        "library_draft": (
            "The current draft revision associated with this library model.",
            "Open draft",
        ),
    }
    if kind == "run":
        return _run_selection_guidance(detail)
    return guidance.get(kind, ("A Study item.", ""))


def _run_selection_guidance(detail: str) -> tuple[str, str]:
    state = detail.partition(" · ")[0].casefold()
    if state == "completed":
        return (
            "A completed analysis attempt with results ready to review.",
            "View results",
        )
    if state == "failed":
        return (
            "This analysis attempt failed. Review its status and provenance.",
            "Review failure",
        )
    if state in {"pending", "running"}:
        return (
            "This analysis attempt is still active. Open it to review progress.",
            "View progress",
        )
    return (
        "An immutable analysis attempt. Open it to review status and provenance.",
        "Review Run",
    )


def _select_named_tab(widget: QWidget, name: str | None) -> None:
    if name is None or not isinstance(widget, QTabWidget):
        return
    for index in range(widget.count()):
        if widget.tabText(index) == name:
            widget.setCurrentIndex(index)
            return


def _tutorial_study_path(distribution_root: Path | None = None) -> Path | None:
    if distribution_root is None:
        distribution_root = (
            Path(sys.executable).resolve().parents[2]
            if hasattr(sys, "_MEIPASS")
            else Path.cwd() / "dist"
        )
    candidate = distribution_root / "tutorial" / "kinedym-tutorial.kstudy"
    required = (candidate / "study.json", candidate / "study.sqlite")
    return candidate if all(path.is_file() for path in required) else None


_HISTORY_GROUPS = frozenset({"Run History", "Saved Comparisons"})


def _item_tags(item: QTreeWidgetItem) -> tuple[str, ...]:
    value: object = item.data(0, int(Qt.ItemDataRole.UserRole) + 5)
    if not isinstance(value, list):
        return ()
    return tuple(tag for tag in value if isinstance(tag, str))


def _group_action(title: str) -> str:
    return {
        "Models": "Add model",
        "Inputs": "Add data",
        "Analysis Settings": "Create analysis",
    }.get(title, "")


def _library_model_detail(model: LibraryModel) -> str:
    detail = "library model"
    if model.draft_revision_id is not None:
        detail += " · draft set"
    return detail


def main(arguments: Sequence[str] | None = None) -> int:
    """Launch the desktop workbench, optionally opening one Study path."""

    supplied = tuple(arguments) if arguments is not None else tuple(sys.argv)
    if len(supplied) == 4 and supplied[1] == "--internal-worker":
        return _run_internal_worker(supplied[2], supplied[3])
    if len(supplied) >= 3 and supplied[1] == "--internal-cli":
        from kinedym.cli import main as cli_main

        return cli_main(list(supplied[2:]))
    application = QApplication(list(supplied))
    if len(supplied) in {3, 4, 5, 6, 7, 8} and supplied[1] == "--smoke-test":
        configuration_id = supplied[3] if len(supplied) >= 4 else None
        forward_configuration_id = supplied[4] if len(supplied) >= 5 else None
        estimation_configuration_id = supplied[5] if len(supplied) >= 6 else None
        sensitivity_configuration_id = supplied[6] if len(supplied) >= 7 else None
        ensemble_configuration_id = supplied[7] if len(supplied) == 8 else None
        return _run_smoke_test(
            Path(supplied[2]),
            configuration_id,
            forward_configuration_id,
            estimation_configuration_id,
            sensitivity_configuration_id,
            ensemble_configuration_id,
        )
    window = WorkbenchWindow()
    window.show()
    if len(supplied) > 1:
        window._open_with_error(Path(supplied[1]))
    return application.exec()


def _run_smoke_test(
    root: Path,
    configuration_id: str | None,
    forward_configuration_id: str | None = None,
    estimation_configuration_id: str | None = None,
    sensitivity_configuration_id: str | None = None,
    ensemble_configuration_id: str | None = None,
) -> int:
    """Exercise production Study loading and optional frozen worker execution."""
    try:
        window = WorkbenchWindow()
        window.open_study(root)
        run_id: str | None = None
        forward_run_id: str | None = None
        report_evidence: dict[str, object] = {}
        if configuration_id is not None:
            run_id = window._worker_manager.start(root, configuration_id)
            exit_code = window._worker_manager.wait(timeout=120)
            events = window._worker_manager.poll_events()
            detail = events[-1].message if events else "no worker events"
            if exit_code != 0:
                raise RuntimeError(f"smoke-test worker returned {exit_code}: {detail}")
            if not events or events[-1].state is not RunState.COMPLETED:
                raise RuntimeError(f"smoke-test worker did not complete: {detail}")
            report_evidence = _smoke_report(root, run_id)
        if forward_configuration_id is not None:
            forward_root = _smoke_mode_root(root, AnalysisKind.MONTE_CARLO)
            forward_manager = ForwardAnalysisWorkerManager()
            forward_run_id = forward_manager.start(
                forward_root, forward_configuration_id
            )
            exit_code = forward_manager.wait(timeout=120)
            events = forward_manager.poll_events()
            detail = events[-1].message if events else "no worker events"
            if exit_code != 0:
                raise RuntimeError(
                    f"smoke-test forward worker returned {exit_code}: {detail}"
                )
            if not events or events[-1].state is not RunState.COMPLETED:
                raise RuntimeError(
                    f"smoke-test forward worker did not complete: {detail}"
                )
            report_evidence["forward_run_id"] = forward_run_id
            report_evidence.update(_smoke_forward_report(forward_root, forward_run_id))
        if estimation_configuration_id is not None:
            estimation_root = _smoke_mode_root(root, AnalysisKind.ESTIMATION)
            estimation_manager = EstimationAnalysisWorkerManager()
            estimation_run_id = estimation_manager.start(
                estimation_root, estimation_configuration_id
            )
            exit_code = estimation_manager.wait(timeout=120)
            events = estimation_manager.poll_events()
            detail = events[-1].message if events else "no worker events"
            if exit_code != 0:
                raise RuntimeError(
                    f"smoke-test estimation worker returned {exit_code}: {detail}"
                )
            if not events or events[-1].state is not RunState.COMPLETED:
                raise RuntimeError(
                    f"smoke-test estimation worker did not complete: {detail}"
                )
            report_evidence["estimation_run_id"] = estimation_run_id
            report_evidence.update(
                _smoke_estimation_report(estimation_root, estimation_run_id)
            )
            predictive_root, predictive_configuration_id = (
                _smoke_predictive_configuration(
                    estimation_root,
                    estimation_run_id,
                    destination=(
                        None
                        if estimation_root == root
                        else root / "related-studies" / "posterior_predictive"
                    ),
                )
            )
            predictive_manager = PosteriorPredictiveWorkerManager()
            predictive_run_id = predictive_manager.start(
                predictive_root, predictive_configuration_id
            )
            exit_code = predictive_manager.wait(timeout=120)
            events = predictive_manager.poll_events()
            detail = events[-1].message if events else "no worker events"
            if exit_code != 0:
                raise RuntimeError(
                    f"smoke-test predictive worker returned {exit_code}: {detail}"
                )
            if not events or events[-1].state is not RunState.COMPLETED:
                raise RuntimeError(
                    f"smoke-test predictive worker did not complete: {detail}"
                )
            report_evidence["predictive_run_id"] = predictive_run_id
            report_evidence.update(
                _smoke_predictive_report(predictive_root, predictive_run_id)
            )
        if sensitivity_configuration_id is not None:
            sensitivity_root = _smoke_mode_root(root, AnalysisKind.SENSITIVITY)
            sensitivity_manager = ForwardAnalysisWorkerManager()
            sensitivity_run_id = sensitivity_manager.start(
                sensitivity_root, sensitivity_configuration_id
            )
            exit_code = sensitivity_manager.wait(timeout=120)
            events = sensitivity_manager.poll_events()
            detail = events[-1].message if events else "no worker events"
            if exit_code != 0:
                raise RuntimeError(
                    f"smoke-test sensitivity worker returned {exit_code}: {detail}"
                )
            if not events or events[-1].state is not RunState.COMPLETED:
                raise RuntimeError(
                    f"smoke-test sensitivity worker did not complete: {detail}"
                )
            report_evidence["sensitivity_run_id"] = sensitivity_run_id
            report_evidence.update(
                _smoke_sensitivity_report(sensitivity_root, sensitivity_run_id)
            )
        if ensemble_configuration_id is not None:
            ensemble_root = _smoke_mode_root(root, AnalysisKind.ENSEMBLE)
            ensemble_manager = ForwardAnalysisWorkerManager()
            ensemble_run_id = ensemble_manager.start(
                ensemble_root, ensemble_configuration_id
            )
            exit_code = ensemble_manager.wait(timeout=120)
            events = ensemble_manager.poll_events()
            detail = events[-1].message if events else "no worker events"
            if exit_code != 0:
                raise RuntimeError(
                    f"smoke-test ensemble worker returned {exit_code}: {detail}"
                )
            if not events or events[-1].state is not RunState.COMPLETED:
                raise RuntimeError(
                    f"smoke-test ensemble worker did not complete: {detail}"
                )
            report_evidence["ensemble_run_id"] = ensemble_run_id
            report_evidence.update(
                _smoke_ensemble_report(ensemble_root, ensemble_run_id)
            )
        verification = verify_study(root)
        if not verification.ok:
            raise RuntimeError("; ".join(verification.errors))
        snapshot = window._service.open_study(root)
        print(
            json.dumps(
                {
                    "schema": "kinedym.workbench-smoke/v1",
                    "study_id": snapshot.study_id,
                    "group_count": len(snapshot.groups),
                    "run_id": run_id,
                    "tutorial_available": window.open_tutorial_button.isEnabled(),
                    "verified": True,
                    **report_evidence,
                },
                sort_keys=True,
            )
        )
        window.close()
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Workbench smoke test failed: {error}", file=sys.stderr)
        return 1


def _smoke_report(root: Path, run_id: str) -> dict[str, object]:
    """Render scenario evidence through the frozen HTML and PDF report paths."""
    detail = RunDetailService().load(root, run_id)
    if not detail.artifacts:
        raise RuntimeError("smoke-test Run has no result artifact")
    artifact_id = detail.artifacts[0].artifact.artifact_id
    views = SavedViewService()
    view = views.create(
        root,
        title="Frozen Workbench trajectory",
        kind=SavedViewKind.PLOT,
        renderer="scenario_series",
        sources=(SavedViewSource(run_id, artifact_id),),
        transformation="identity",
        transformation_version="1",
        options=(SavedViewOption("series", "amount"),),
    )
    reports = ReportSpecService()
    report = reports.create(
        root,
        title="Frozen Workbench smoke report",
        notes="Generated by the production bundle smoke.",
        blocks=(
            ReportBlock(
                ReportBlockKind.VIEW,
                view.title,
                "Exact scenario evidence.",
                reports.view_reference(root, view.view_id),
            ),
        ),
    )
    html = ReportHtmlExporter().export(root, report.report_id)
    pdf = ReportPdfExporter().export(root, report.report_id)
    return {
        "report_id": report.report_id,
        "html_bytes": len(html.content),
        "pdf_bytes": pdf.size_bytes,
    }


def _smoke_forward_report(root: Path, run_id: str) -> dict[str, object]:
    """Render frozen Monte Carlo evidence through a saved analysis view."""
    detail = RunDetailService().load(root, run_id)
    if not detail.artifacts:
        raise RuntimeError("smoke-test forward Run has no result artifact")
    artifact_id = detail.artifacts[0].artifact.artifact_id
    views = SavedViewService()
    view = views.create(
        root,
        title="Frozen Workbench uncertainty",
        kind=SavedViewKind.PLOT,
        renderer="forward_metric_ecdf",
        sources=(SavedViewSource(run_id, artifact_id),),
        transformation="empirical_cdf",
        transformation_version="1",
        options=(SavedViewOption("metric", "final"),),
    )
    reports = ReportSpecService()
    report = reports.create(
        root,
        title="Frozen forward-analysis smoke report",
        notes="Generated by the production bundle smoke.",
        blocks=(
            ReportBlock(
                ReportBlockKind.VIEW,
                view.title,
                "Exact Monte Carlo evidence.",
                reports.view_reference(root, view.view_id),
            ),
        ),
    )
    html = ReportHtmlExporter().export(root, report.report_id)
    pdf = ReportPdfExporter().export(root, report.report_id)
    return {
        "forward_report_id": report.report_id,
        "forward_html_bytes": len(html.content),
        "forward_pdf_bytes": pdf.size_bytes,
    }


def _smoke_ensemble_report(root: Path, run_id: str) -> dict[str, object]:
    """Render frozen ensemble evidence through a saved analysis view."""
    detail = RunDetailService().load(root, run_id)
    if not detail.artifacts:
        raise RuntimeError("smoke-test ensemble Run has no result artifact")
    artifact_id = detail.artifacts[0].artifact.artifact_id
    views = SavedViewService()
    view = views.create(
        root,
        title="Frozen Workbench ensemble",
        kind=SavedViewKind.PLOT,
        renderer="forward_metric_ecdf",
        sources=(SavedViewSource(run_id, artifact_id),),
        transformation="empirical_cdf",
        transformation_version="1",
        options=(SavedViewOption("metric", "final"),),
    )
    reports = ReportSpecService()
    report = reports.create(
        root,
        title="Frozen ensemble smoke report",
        notes="Generated by the production bundle smoke.",
        blocks=(
            ReportBlock(
                ReportBlockKind.VIEW,
                view.title,
                "Exact ensemble evidence from the bound parameter dataset.",
                reports.view_reference(root, view.view_id),
            ),
        ),
    )
    html = ReportHtmlExporter().export(root, report.report_id)
    pdf = ReportPdfExporter().export(root, report.report_id)
    return {
        "ensemble_report_id": report.report_id,
        "ensemble_html_bytes": len(html.content),
        "ensemble_pdf_bytes": pdf.size_bytes,
    }


def _smoke_estimation_report(root: Path, run_id: str) -> dict[str, object]:
    """Render frozen posterior samples through the ArviZ diagnostic path."""
    detail = RunDetailService().load(root, run_id)
    result = EstimationResultService().load(root, detail)
    if result is None or not result.columns:
        raise RuntimeError("smoke-test estimation Run has no verified posterior")
    variable = result.columns[0].name
    view = SavedViewService().create(
        root,
        title="Frozen Workbench posterior",
        kind=SavedViewKind.PLOT,
        renderer="estimation_diagnostic",
        sources=(SavedViewSource(run_id, result.samples_artifact_id),),
        transformation="arviz_diagnostic",
        transformation_version="1",
        options=(
            SavedViewOption("diagnostic", "posterior"),
            SavedViewOption("variables", variable),
            SavedViewOption("credible_probability", 0.9),
            SavedViewOption("combined_chains", False),
        ),
    )
    reports = ReportSpecService()
    report = reports.create(
        root,
        title="Frozen estimation smoke report",
        notes="Generated by the production bundle smoke.",
        blocks=(
            ReportBlock(
                ReportBlockKind.VIEW,
                view.title,
                "ArviZ posterior diagnostic from exact sample evidence.",
                reports.view_reference(root, view.view_id),
            ),
        ),
    )
    html = ReportHtmlExporter().export(root, report.report_id)
    pdf = ReportPdfExporter().export(root, report.report_id)
    return {
        "estimation_report_id": report.report_id,
        "estimation_html_bytes": len(html.content),
        "estimation_pdf_bytes": pdf.size_bytes,
    }


def _smoke_mode_root(root: Path, kind: AnalysisKind) -> Path:
    candidate = root / "related-studies" / kind.value
    return candidate if candidate.is_dir() else root


def _smoke_predictive_configuration(
    root: Path,
    estimation_run_id: str,
    *,
    destination: Path | None = None,
) -> tuple[Path, str]:
    """Pin a prediction to the verified posterior used by the smoke test."""
    detail = RunDetailService().load(root, estimation_run_id)
    result = EstimationResultService().load(root, detail)
    source_configuration = detail.resolved_configuration
    if result is None or source_configuration is None:
        raise RuntimeError("smoke-test estimation Run has no verified posterior")
    if destination is not None:
        configuration = PosteriorTransferService().create_prediction_study(
            root,
            destination,
            estimation_run_id,
            result.samples_artifact_id,
            times="0,1,2",
            outputs="amount",
        )
        return destination, configuration.configuration_id

    with StudyRepository.open(root) as repository:
        configuration = AnalysisConfiguration(
            str(uuid4()),
            repository.study.study_id,
            "Posterior prediction",
            AnalysisKind.POSTERIOR_PREDICTIVE,
            source_configuration.model_revision_id,
            (
                ConfigurationValue("source_run_id", estimation_run_id),
                ConfigurationValue("source_artifact_id", result.samples_artifact_id),
                ConfigurationValue("times", "0,1,2"),
                ConfigurationValue("outputs", "amount"),
            ),
        )
        repository.add_configuration(configuration)
    return root, configuration.configuration_id


def _smoke_predictive_report(root: Path, run_id: str) -> dict[str, object]:
    """Render a frozen posterior-predictive credible band and report."""
    detail = RunDetailService().load(root, run_id)
    result = PosteriorPredictiveResultService().load(root, detail)
    if result is None:
        raise RuntimeError("smoke-test predictive Run has no verified result")
    view = SavedViewService().create(
        root,
        title="Frozen Workbench posterior prediction",
        kind=SavedViewKind.PLOT,
        renderer="posterior_predictive_band",
        sources=(SavedViewSource(run_id, result.artifact_id),),
        transformation="credible_band",
        transformation_version="1",
        options=(SavedViewOption("output", "amount"),),
    )
    reports = ReportSpecService()
    report = reports.create(
        root,
        title="Frozen posterior-predictive smoke report",
        notes="Generated by the production bundle smoke.",
        blocks=(
            ReportBlock(
                ReportBlockKind.VIEW,
                view.title,
                "Credible band pinned to exact posterior evidence.",
                reports.view_reference(root, view.view_id),
            ),
        ),
    )
    html = ReportHtmlExporter().export(root, report.report_id)
    pdf = ReportPdfExporter().export(root, report.report_id)
    return {
        "predictive_report_id": report.report_id,
        "predictive_html_bytes": len(html.content),
        "predictive_pdf_bytes": pdf.size_bytes,
    }


def _smoke_sensitivity_report(root: Path, run_id: str) -> dict[str, object]:
    """Render frozen sensitivity indices as a table and bar chart."""
    detail = RunDetailService().load(root, run_id)
    result = SensitivityResultService().load(root, detail)
    if result is None:
        raise RuntimeError("smoke-test sensitivity Run has no verified result")
    source = (SavedViewSource(run_id, result.artifact_id),)
    views = SavedViewService()
    table = views.create(
        root,
        title="Frozen Workbench sensitivity indices",
        kind=SavedViewKind.TABLE,
        renderer="sensitivity_indices",
        sources=source,
        transformation="indices",
        transformation_version="1",
        options=(SavedViewOption("metrics", "final"),),
    )
    plot = views.create(
        root,
        title="Frozen Workbench sensitivity bars",
        kind=SavedViewKind.PLOT,
        renderer="sensitivity_bar",
        sources=source,
        transformation="indices",
        transformation_version="1",
        options=(SavedViewOption("metric", "final"),),
    )
    reports = ReportSpecService()
    report = reports.create(
        root,
        title="Frozen sensitivity smoke report",
        notes="Generated by the production bundle smoke.",
        blocks=tuple(
            ReportBlock(
                ReportBlockKind.VIEW,
                view.title,
                "Exact Morris sensitivity evidence.",
                reports.view_reference(root, view.view_id),
            )
            for view in (table, plot)
        ),
    )
    html = ReportHtmlExporter().export(root, report.report_id)
    pdf = ReportPdfExporter().export(root, report.report_id)
    return {
        "sensitivity_report_id": report.report_id,
        "sensitivity_html_bytes": len(html.content),
        "sensitivity_pdf_bytes": pdf.size_bytes,
    }


def _run_internal_worker(worker_module: str, request: str) -> int:
    """Dispatch a frozen subprocess without relying on ``python -m``."""
    if worker_module == "kinedym.gui.scenario_worker":
        from kinedym.gui.scenario_worker import main as worker_main
    elif worker_module == "kinedym.gui.forward_worker":
        from kinedym.gui.forward_worker import main as worker_main
    elif worker_module == "kinedym.gui.estimation_worker":
        from kinedym.gui.estimation_worker import main as worker_main
    elif worker_module == "kinedym.gui.posterior_predictive_worker":
        from kinedym.gui.posterior_predictive_worker import main as worker_main
    elif worker_module == "kinedym.gui.presentation_worker":
        from kinedym.gui.presentation_worker import main as worker_main
    elif worker_module == "kinedym.process_supervisor":
        from kinedym.process_supervisor import main as worker_main
    else:
        print(f"unsupported internal worker: {worker_module}", file=sys.stderr)
        return 2
    return worker_main([request])


def _integer_setting(values: dict[str, str | int | float | bool], name: str) -> int:
    value = values[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _text_setting(values: dict[str, str | int | float | bool], name: str) -> str:
    value = values[name]
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    return value


def _float_setting(values: dict[str, str | int | float | bool], name: str) -> float:
    value = values[name]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be numeric")
    return float(value)


def _optional_step_setting(
    values: dict[str, str | int | float | bool], name: str
) -> float:
    value = values[name]
    if value in {"infinity", "adaptive"}:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be numeric or adaptive")
    return float(value)


def _run_summary(detail: RunDetail, estimation: EstimationResult | None = None) -> str:
    run = detail.run
    metadata = detail.user_metadata
    notes = None if metadata is None else metadata.notes
    return "\n".join(
        (
            f"Run: {_run_display_name(detail)}",
            f"Execution: {run.state.value.replace('_', ' ').title()}",
            *(
                ()
                if estimation is None
                else (
                    "Inference qualification: "
                    f"{estimation.inference_qualification.value.capitalize()}",
                )
            ),
            f"Started: {_friendly_timestamp(run.created_at)}",
            f"Finished: {_run_finished_summary(run)}",
            f"Analysis: {detail.configuration_name}",
            f"Model: {detail.model_name}",
            *(
                ()
                if detail.derivation is None
                else (f"Frozen rerun of: {detail.derivation.source_run_id}",)
            ),
            f"Notes: {notes or 'None'}",
            f"Integrity: {detail.integrity.value}",
            f"Integrity detail: {detail.integrity_detail}",
            f"Input integrity: {detail.input_integrity.value}",
            f"Input integrity detail: {detail.input_integrity_detail}",
            "",
            "Technical provenance",
            f"Run ID: {run.run_id}",
            f"Analysis ID: {run.configuration_id}",
            f"Reproducibility digest: {run.request_sha256}",
            *(
                ()
                if detail.derivation is None
                else (
                    f"Source input digest: {detail.derivation.source_input_digest}",
                    f"Derivation ID: {detail.derivation.derivation_id}",
                )
            ),
        )
    )


def _run_display_name(detail: RunDetail) -> str:
    metadata = detail.user_metadata
    return detail.configuration_name if metadata is None else metadata.simulation_name


def _friendly_timestamp(value: str) -> str:
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return timestamp.strftime("%b %d, %Y %H:%M UTC")


def _search_result_message(match_count: int) -> str:
    if match_count == 0:
        return "No matches. Try a name, type, status, or fewer words."
    if match_count == 1:
        return "1 matching Study content item"
    return f"{match_count} matching Study content items"


def _run_finished_summary(run: RunRecord) -> str:
    if run.finished_at is None:
        return "In progress"
    started = datetime.fromisoformat(run.created_at.replace("Z", "+00:00"))
    finished = datetime.fromisoformat(run.finished_at.replace("Z", "+00:00"))
    seconds = int((finished - started).total_seconds())
    return (
        f"{_friendly_timestamp(run.finished_at)} ({_friendly_elapsed(seconds)} elapsed)"
    )


def _friendly_elapsed(seconds: int) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def _environment_summary(detail: RunDetail) -> str:
    environment = detail.environment
    if environment is None:
        return f"Frozen environment unavailable: {detail.input_integrity_detail}"
    packages = "\n".join(
        f"  {package.name} {package.version}" for package in environment.packages
    )
    variables = "\n".join(
        f"  {name}={value}" for name, value in environment.environment
    )
    return "\n".join(
        (
            f"Python: {environment.python_implementation} {environment.python_version}",
            f"Python compiler: {environment.python_compiler}",
            f"OS: {environment.os_system} {environment.os_release}",
            f"OS version: {environment.os_version}",
            f"Machine: {environment.machine}",
            f"Processor: {environment.processor}",
            f"C library: {environment.libc}",
            f"Byte order: {environment.byteorder}",
            f"CPU count: {environment.cpu_count}",
            f"Timezone: {', '.join(environment.timezone)}",
            f"Locale encoding: {environment.locale_encoding}",
            f"Kinedym source SHA-256: {environment.kinedym_source_sha256}",
            f"Capability SHA-256: {environment.capability_sha256}",
            f"Lockfile SHA-256: {environment.lockfile_sha256 or 'unavailable'}",
            f"Git commit: {environment.git_commit or 'unavailable'}",
            f"Git dirty: {environment.git_dirty}",
            "Relevant environment variables:",
            variables or "  none",
            "Installed packages:",
            packages,
        )
    )


def _artifact_summary(detail: RunDetail) -> str:
    if not detail.artifacts and not detail.partial_files:
        return "No registered artifacts."
    registered = "\n\n".join(
        "\n".join(
            (
                f"Artifact ID: {item.artifact.artifact_id}",
                f"Integrity: {item.integrity.value}",
                f"Role: {item.artifact.role}",
                f"Media type: {item.artifact.media_type}",
                f"Path: {item.artifact.path}",
                f"Bytes: {item.artifact.byte_count}",
                f"SHA-256: {item.artifact.sha256}",
                f"Detail: {item.detail}",
            )
        )
        for item in detail.artifacts
    )
    partial = "\n\n".join(
        f"Partial output (unverified): {item.path}\nBytes observed: {item.byte_count}"
        for item in detail.partial_files
    )
    return "\n\n".join(part for part in (registered, partial) if part)


def _partial_diagnostics_summary(detail: RunDetail) -> str:
    parts = [
        "Partial files are unverified and may be incomplete. "
        "They are not completed scientific results."
    ]
    parts.extend(detail.inspection_warnings)
    for item in detail.partial_files:
        if item.text_preview is not None:
            parts.append(
                f"{item.path}\n{item.text_preview}"
                + ("\n[Preview truncated]" if item.preview_truncated else "")
            )
    if len(parts) == 1:
        parts.append("No partial text diagnostics available.")
    return "\n\n".join(parts)


def _decimation_description(source_count: int) -> str:
    displayed = min(source_count, MAX_CHART_POINTS)
    if displayed == source_count:
        return f"Displaying all {source_count} source points."
    return (
        f"Displaying {displayed} representative points from {source_count}; "
        "the complete source data remain available in the table and saved view."
    )


def _same_configuration_values(
    left: tuple[ConfigurationValue, ...], right: tuple[ConfigurationValue, ...]
) -> bool:
    return {item.name: item for item in left} == {item.name: item for item in right}


def _set_axis_range(axis: QValueAxis, values: tuple[float, ...]) -> None:
    minimum = min(values)
    maximum = max(values)
    if minimum == maximum:
        padding = max(abs(minimum) * 0.05, 1.0)
        axis.setRange(minimum - padding, maximum + padding)
    else:
        axis.setRange(minimum, maximum)
