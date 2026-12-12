"""The public Python façade for loading models and running analyses."""

from importlib import import_module
from typing import TYPE_CHECKING

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.run_outcome import OutcomeStatus, RunOutcome
from kinedym.task_options import EstimationOverrides, MonteCarloOverrides

if TYPE_CHECKING:
    from kinedym.analysis import (
        EnsembleResult,
        MonteCarloResult,
        SensitivityAnalysisResult,
    )
    from kinedym.analysis_metrics import AnalysisTaskResult
    from kinedym.hierarchical import HierarchicalEstimateResult
    from kinedym.model_api import (
        LoadedModel,
        ModelError,
        ModelTask,
        ParameterQuantity,
        PreparedTask,
        TaskKind,
        TrajectoryResult,
        load_model,
    )
    from kinedym.morris_confirmation import MorrisPopulationConfirmationResult
    from kinedym.sobol_replication import ReplicatedSobolResult


__all__ = [
    "AnalysisTaskResult",
    "Diagnostic",
    "DiagnosticSeverity",
    "EnsembleResult",
    "EstimationOverrides",
    "HierarchicalEstimateResult",
    "LoadedModel",
    "ModelError",
    "ModelTask",
    "MonteCarloOverrides",
    "MonteCarloResult",
    "MorrisPopulationConfirmationResult",
    "OutcomeStatus",
    "ParameterQuantity",
    "PreparedTask",
    "ReplicatedSobolResult",
    "RunOutcome",
    "SensitivityAnalysisResult",
    "TaskKind",
    "TrajectoryResult",
    "load_model",
]

_DEFERRED_EXPORTS = {
    "AnalysisTaskResult": "kinedym.analysis_metrics",
    "EnsembleResult": "kinedym.analysis",
    "HierarchicalEstimateResult": "kinedym.hierarchical",
    "LoadedModel": "kinedym.model_api",
    "ModelError": "kinedym.model_api",
    "ModelTask": "kinedym.model_api",
    "MonteCarloResult": "kinedym.analysis",
    "MorrisPopulationConfirmationResult": "kinedym.morris_confirmation",
    "ParameterQuantity": "kinedym.model_api",
    "PreparedTask": "kinedym.model_api",
    "ReplicatedSobolResult": "kinedym.sobol_replication",
    "SensitivityAnalysisResult": "kinedym.analysis",
    "TaskKind": "kinedym.model_api",
    "TrajectoryResult": "kinedym.model_api",
    "load_model": "kinedym.model_api",
}


def __getattr__(name: str) -> object:
    module_name = _DEFERRED_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DEFERRED_EXPORTS.keys())
