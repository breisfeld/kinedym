"""Background input verification and review for frozen scenario replay."""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kinedym.scenario_replay import (
    ScenarioFork,
    ScenarioReplayPreview,
    ScenarioReplayService,
)
from kinedym.study_models import ScenarioReplayApproval


class ScenarioReplayDialog(QDialog):
    def __init__(
        self, preview: ScenarioReplayPreview, *, fork: bool, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self.preview = preview
        self.fork = fork
        self.setWindowTitle(
            "Fork from Frozen Inputs" if fork else "Rerun Frozen Inputs"
        )
        self.resize(760, 620)
        layout = QVBoxLayout(self)
        explanation = QLabel(
            "Create an independent model and editable analysis from this capture."
            if fork
            else "Create a new Run using this capture's model, inputs, settings, "
            "and random seed in the current environment."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        form = QFormLayout()
        self.name = QLineEdit(
            f"{preview.source_name} ({'fork' if fork else 'frozen rerun'})"
        )
        self.name.setAccessibleName("Fork name" if fork else "New Run name")
        form.addRow("Name", self.name)
        randomness = preview.inputs.configuration.randomness
        form.addRow("Source Run", QLabel(preview.run.run_id))
        form.addRow(
            "Captured randomness",
            QLabel(
                "Deterministic outputs"
                if randomness.seed is None
                else f"{randomness.algorithm}, seed {randomness.seed}"
            ),
        )
        layout.addLayout(form)
        tabs = QTabWidget()
        tabs.addTab(_text(preview.source_text), "Captured model")
        tabs.addTab(
            _text(json.dumps(preview.inputs.configuration.to_json(), indent=2)),
            "Captured settings",
        )
        tabs.addTab(
            _text(json.dumps(preview.inputs.manifest.to_json(), indent=2)),
            "Captured inputs",
        )
        tabs.addTab(
            _text(json.dumps(preview.inputs.environment.to_json(), indent=2)),
            "Captured environment",
        )
        tabs.addTab(
            _text(json.dumps(preview.current_environment.to_json(), indent=2)),
            "Current environment",
        )
        layout.addWidget(tabs)
        labels = {
            "python": "Python",
            "platform": "operating system",
            "packages": "installed packages",
            "numerical_builds": "numerical libraries",
            "environment": "environment variables",
            "kinedym_source_sha256": "Kinedym source",
            "capability_sha256": "capabilities",
            "lockfile_sha256": "dependency lockfile",
            "git": "source revision",
        }
        self.environment_summary = QLabel(
            "Environment differences: "
            + ", ".join(labels.get(key, key) for key in preview.environment_changes)
            if preview.environment_changes
            else "The recorded environment matches the current environment."
        )
        self.environment_summary.setWordWrap(True)
        layout.addWidget(self.environment_summary)
        assurance = QLabel(
            "Matching inputs and a seed do not guarantee identical numerical results."
        )
        assurance.setWordWrap(True)
        layout.addWidget(assurance)
        self.allow_environment_changes = QCheckBox(
            "Run with these environment differences"
        )
        self.allow_environment_changes.setVisible(
            not fork and bool(preview.environment_changes)
        )
        layout.addWidget(self.allow_environment_changes)
        self.problem = QLabel(preview.fork_unavailable_reason if fork else "")
        self.problem.setWordWrap(True)
        layout.addWidget(self.problem)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.submit_button = buttons.addButton(
            "Create Fork" if fork else "Rerun", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.name.textChanged.connect(self._update_submit)
        self.allow_environment_changes.toggled.connect(self._update_submit)
        self._update_submit()

    @property
    def approval(self) -> ScenarioReplayApproval:
        return self.preview.approval(
            allow_environment_changes=self.allow_environment_changes.isChecked()
        )

    def _update_submit(self) -> None:
        allowed = (
            self.preview.fork_unavailable_reason is None
            if self.fork
            else not self.preview.environment_changes
            or self.allow_environment_changes.isChecked()
        )
        self.submit_button.setEnabled(bool(self.name.text().strip()) and allowed)


class ScenarioReplayJob(QObject):
    finished = Signal()

    def __init__(
        self, root: str, source_run_id: str, *, fork: bool, parent: QObject
    ) -> None:
        super().__init__(parent)
        self.root = root
        self.source_run_id = source_run_id
        self.fork = fork
        self.value: ScenarioReplayPreview | ScenarioFork | None = None
        self.error: str | None = None
        self._future: Future[ScenarioReplayPreview] | Future[ScenarioFork] | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="scenario-replay"
        )
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._observe)
        self._service = ScenarioReplayService()

    def preview(self) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            self._service.preview, self.root, self.source_run_id
        )
        self._poll.start()

    def create_fork(self, approval: ScenarioReplayApproval, name: str) -> None:
        self._require_idle()
        self._future = self._executor.submit(
            self._service.fork, self.root, approval, name
        )
        self._poll.start()

    def _require_idle(self) -> None:
        if self._future is not None:
            raise RuntimeError("A frozen input operation is already pending.")
        self.value = None
        self.error = None

    def _observe(self) -> None:
        future = self._future
        if future is None or not future.done():
            return
        self._future = None
        self._poll.stop()
        try:
            self.value = future.result()
        except Exception as error:
            self.error = str(error)
        self.finished.emit()

    def close(self) -> None:
        self._poll.stop()
        self._executor.shutdown(wait=False)


def _text(value: str) -> QPlainTextEdit:
    editor = QPlainTextEdit(value)
    editor.setReadOnly(True)
    return editor
