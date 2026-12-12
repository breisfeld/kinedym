"""Transient ArviZ/Matplotlib rendering for estimation diagnostic specs."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Protocol, override, runtime_checkable

import numpy as np
from matplotlib import pyplot
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QCloseEvent, QHideEvent, QPixmap, QResizeEvent, QShowEvent
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from kinedym.gui.estimation_diagnostics import (
    EstimationDiagnosticKind,
    EstimationDiagnosticSpec,
)
from kinedym.gui.estimation_result import EstimationResult
from kinedym.gui.presentation_job import PresentationJob
from kinedym.gui.presentation_worker import diagnostic_request
from kinedym.gui.workspace_layout import plot_canvas_size
from kinedym.study_models import StudyModelError


@runtime_checkable
class _ArviZPlots(Protocol):
    def from_dict(self, *, posterior: Mapping[str, np.ndarray]) -> object: ...

    def plot_trace(
        self,
        data: object,
        *,
        var_names: Sequence[str],
        combined: bool,
        backend: str,
        show: bool,
    ) -> object: ...

    def plot_posterior(
        self,
        data: object,
        *,
        var_names: Sequence[str],
        hdi_prob: float,
        backend: str,
        show: bool,
    ) -> object: ...

    def plot_rank(
        self,
        data: object,
        *,
        var_names: Sequence[str],
        backend: str,
        show: bool,
    ) -> object: ...

    def plot_forest(
        self,
        data: object,
        *,
        var_names: Sequence[str],
        combined: bool,
        hdi_prob: float,
        backend: str,
        show: bool,
    ) -> object: ...

    def plot_autocorr(
        self,
        data: object,
        *,
        var_names: Sequence[str],
        combined: bool,
        backend: str,
        show: bool,
    ) -> object: ...


@runtime_checkable
class _CanvasConstructor(Protocol):
    def __call__(self, figure: Figure) -> QWidget: ...


@runtime_checkable
class _FigureCanvasFactory(Protocol):
    FigureCanvasQTAgg: _CanvasConstructor


class EstimationDiagnosticRenderer:
    """Render a checked spec while keeping backend objects transient."""

    def render(
        self, result: EstimationResult, specification: EstimationDiagnosticSpec
    ) -> Figure:
        if specification.run_id != result.run_id:
            raise StudyModelError("diagnostic specification belongs to another Run")
        if specification.samples_artifact_id != result.samples_artifact_id:
            raise StudyModelError(
                "diagnostic specification belongs to another samples artifact"
            )
        columns = {column.name: column for column in result.columns}
        if not set(specification.variables) <= set(columns):
            raise StudyModelError(
                "diagnostic specification names unavailable variables"
            )
        posterior = {
            name: np.asarray(columns[name].values, dtype=np.float64)
            for name in specification.variables
        }
        az = _arviz_plots()
        inference_data = az.from_dict(posterior=posterior)
        rendered: object
        variables = list(specification.variables)
        match specification.kind:
            case EstimationDiagnosticKind.TRACE:
                rendered = az.plot_trace(
                    inference_data,
                    var_names=variables,
                    combined=specification.combined_chains,
                    backend="matplotlib",
                    show=False,
                )
            case EstimationDiagnosticKind.POSTERIOR:
                rendered = az.plot_posterior(
                    inference_data,
                    var_names=variables,
                    hdi_prob=specification.credible_probability,
                    backend="matplotlib",
                    show=False,
                )
            case EstimationDiagnosticKind.RANK:
                rendered = az.plot_rank(
                    inference_data,
                    var_names=variables,
                    backend="matplotlib",
                    show=False,
                )
            case EstimationDiagnosticKind.FOREST:
                rendered = az.plot_forest(
                    inference_data,
                    var_names=variables,
                    combined=specification.combined_chains,
                    hdi_prob=specification.credible_probability,
                    backend="matplotlib",
                    show=False,
                )
            case EstimationDiagnosticKind.AUTOCORRELATION:
                rendered = az.plot_autocorr(
                    inference_data,
                    var_names=variables,
                    combined=specification.combined_chains,
                    backend="matplotlib",
                    show=False,
                )
        figure = _rendered_figure(rendered)
        figure.suptitle(
            f"{specification.kind.value.title()} · {result.task}\n"
            f"Run {specification.run_id}\n"
            f"Artifact {specification.samples_artifact_id}",
            fontsize=8,
        )
        # Recalculate margins when the embedded canvas changes size. ArviZ's
        # short default trace figure otherwise reserves most of a tall GUI pane
        # for the provenance title after resizing.
        figure.set_layout_engine("tight")
        # ArviZ registers its figures with pyplot. The embedded canvas owns the
        # figure now; release the global manager so browsing Studies does not
        # retain every diagnostic window indefinitely.
        pyplot.close(figure)
        return figure


class EstimationDiagnosticWidget(QWidget):
    """A diagnostic canvas; Workbench pages render lazily in isolated workers."""

    def __init__(
        self,
        result: EstimationResult,
        specification: EstimationDiagnosticSpec,
        renderer: EstimationDiagnosticRenderer | None = None,
        *,
        deferred: bool = False,
    ) -> None:
        super().__init__()
        self.specification = specification
        self._result = result
        self._figure: Figure | None = None
        self._job: PresentationJob | None = None
        self._pixmap: QPixmap | None = None
        self._deferred = deferred
        self.canvas: QWidget
        if deferred:
            placeholder = QLabel("Select this diagnostic to render it.")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setWordWrap(True)
            placeholder.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self.canvas = placeholder
        else:
            self._figure = (renderer or EstimationDiagnosticRenderer()).render(
                result, specification
            )
            self.canvas = _figure_canvas_factory().FigureCanvasQTAgg(self._figure)
        self.canvas.setAccessibleName(
            f"Estimation {specification.kind.value} diagnostic"
        )
        self.canvas.setMinimumSize(plot_canvas_size(self.fontMetrics()))
        provenance = QLabel(
            f"{result.chain_count} chains · {result.draw_count} draws per chain"
        )
        provenance.setToolTip(
            f"Run {specification.run_id}\nSamples {specification.samples_artifact_id}"
        )
        provenance.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.addWidget(provenance)
        layout.addWidget(self.canvas, 1)

    @property
    def figure(self) -> Figure:
        if self._figure is None:
            raise RuntimeError("isolated diagnostic pages expose a rendered image")
        return self._figure

    @override
    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self._deferred and self._pixmap is None and self._job is None:
            self._render()

    @override
    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self.canvas.setMinimumSize(plot_canvas_size(self.fontMetrics()))

    def _render(self) -> None:
        if isinstance(self.canvas, QLabel):
            self.canvas.setText("Rendering diagnostic…")
        result, specification = self._result, self.specification
        job = PresentationJob(lambda: diagnostic_request(result, specification), self)
        self._job = job
        job.finished.connect(lambda: self._rendered(job))

    def _rendered(self, job: PresentationJob) -> None:
        if self._job is not job:
            return
        self._job = None
        job.close()
        job.deleteLater()
        if not isinstance(self.canvas, QLabel):
            return
        if job.error is not None or job.value is None:
            self.canvas.setText(
                "Could not render diagnostic: " + (job.error or "no image returned")
            )
            return
        pixmap = QPixmap()
        if not pixmap.loadFromData(job.value, "PNG"):
            self.canvas.setText("The diagnostic worker did not return a valid image.")
            return
        self._pixmap = pixmap
        self._resize_image()

    def _resize_image(self) -> None:
        if self._pixmap is not None and isinstance(self.canvas, QLabel):
            self.canvas.setPixmap(
                self._pixmap.scaled(
                    self.canvas.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._resize_image()

    def stop_rendering(self) -> None:
        if self._job is not None:
            self._job.close()
            self._job.deleteLater()
            self._job = None

    @override
    def hideEvent(self, event: QHideEvent) -> None:
        self.stop_rendering()
        super().hideEvent(event)

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        self.stop_rendering()
        super().closeEvent(event)


def _rendered_figure(rendered: object) -> Figure:
    if isinstance(rendered, Axes):
        figure = rendered.figure
        if isinstance(figure, Figure):
            return figure
    if isinstance(rendered, np.ndarray):
        for raw_axis in rendered.flat:
            axis: object = raw_axis
            if isinstance(axis, Axes):
                figure = axis.figure
                if isinstance(figure, Figure):
                    return figure
    if isinstance(rendered, list | tuple):
        for axis in rendered:
            if isinstance(axis, Axes):
                figure = axis.figure
                if isinstance(figure, Figure):
                    return figure
    raise StudyModelError("ArviZ did not return a Matplotlib diagnostic figure")


def _arviz_plots() -> _ArviZPlots:
    module: object = importlib.import_module("arviz")
    if not isinstance(module, _ArviZPlots):
        raise StudyModelError("installed ArviZ lacks required diagnostic functions")
    return module


def _figure_canvas_factory() -> _FigureCanvasFactory:
    module: object = importlib.import_module("matplotlib.backends.backend_qtagg")
    if not isinstance(module, _FigureCanvasFactory):
        raise StudyModelError("installed Matplotlib lacks the PySide6 canvas")
    return module
