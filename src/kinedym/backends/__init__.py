"""Backend entry points loaded when the caller selects them."""

from importlib import import_module
from typing import TYPE_CHECKING

from kinedym.backends.errors import IntegrationError

if TYPE_CHECKING:
    from kinedym.backends.dense_trajectory import DenseOutputOptions, DenseTrajectory
    from kinedym.backends.root_event_diagnostics import (
        EventRegimeBoundaryBracket,
        RootEventDiagnostics,
        RootEventOccurrence,
        locate_event_regime_boundary,
    )
    from kinedym.backends.scipy import (
        DEFAULT_SCIPY_SOLVER_OPTIONS,
        ScipySolution,
        StateVectorLayout,
        evaluate_counterfactual_outputs,
        evaluate_derived,
        evaluate_outputs,
        generate_module,
        generate_project,
        initial_conditions,
        solve_model,
        state_vector_layout,
        state_vector_order,
    )
    from kinedym.backends.solver_options import ScipySolverOptions
    from kinedym.expression_eval import eval_expression, parameter_environment


__all__ = [
    "DEFAULT_SCIPY_SOLVER_OPTIONS",
    "DenseOutputOptions",
    "DenseTrajectory",
    "EventRegimeBoundaryBracket",
    "IntegrationError",
    "RootEventDiagnostics",
    "RootEventOccurrence",
    "ScipySolution",
    "ScipySolverOptions",
    "StateVectorLayout",
    "eval_expression",
    "evaluate_counterfactual_outputs",
    "evaluate_derived",
    "evaluate_outputs",
    "generate_module",
    "generate_project",
    "initial_conditions",
    "locate_event_regime_boundary",
    "parameter_environment",
    "solve_model",
    "state_vector_layout",
    "state_vector_order",
]

_DEFERRED_EXPORTS = {
    "DEFAULT_SCIPY_SOLVER_OPTIONS": "kinedym.backends.scipy",
    "DenseOutputOptions": "kinedym.backends.dense_trajectory",
    "DenseTrajectory": "kinedym.backends.dense_trajectory",
    "EventRegimeBoundaryBracket": "kinedym.backends.root_event_diagnostics",
    "RootEventDiagnostics": "kinedym.backends.root_event_diagnostics",
    "RootEventOccurrence": "kinedym.backends.root_event_diagnostics",
    "ScipySolution": "kinedym.backends.scipy",
    "ScipySolverOptions": "kinedym.backends.solver_options",
    "StateVectorLayout": "kinedym.backends.scipy",
    "eval_expression": "kinedym.expression_eval",
    "evaluate_counterfactual_outputs": "kinedym.backends.scipy",
    "evaluate_derived": "kinedym.backends.scipy",
    "evaluate_outputs": "kinedym.backends.scipy",
    "generate_module": "kinedym.backends.scipy",
    "generate_project": "kinedym.backends.scipy",
    "initial_conditions": "kinedym.backends.scipy",
    "locate_event_regime_boundary": "kinedym.backends.root_event_diagnostics",
    "parameter_environment": "kinedym.expression_eval",
    "solve_model": "kinedym.backends.scipy",
    "state_vector_layout": "kinedym.backends.scipy",
    "state_vector_order": "kinedym.backends.scipy",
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
