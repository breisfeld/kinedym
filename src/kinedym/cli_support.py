"""Shared CLI diagnostics, result emission, and declared analysis lookup."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from kinedym.diagnostics import Diagnostic, DiagnosticSeverity, failure_category
from kinedym.results import CheckResult, ParseResult
from kinedym.run_outcome import HealthPolicy, RunOutcome
from kinedym.source import SourceFile

if TYPE_CHECKING:
    from kinedym.ir import (
        EnsembleTaskIR,
        EstimationTaskIR,
        MonteCarloTaskIR,
        ProgramIR,
        ScenarioTaskIR,
        SensitivityTaskIR,
    )
    from kinedym.parser.nodes import DocumentNode


_EXECUTION_ERRORS = (
    ArithmeticError,
    ImportError,
    IndexError,
    KeyError,
    NotImplementedError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


_EXECUTABLE_TASK_KINDS = (
    "scenario",
    "montecarlo",
    "ensemble",
    "sensitivity",
    "estimation",
)


_DIRECT_GRID_FLAGS = ("points", "until", "times")
_SOLVER_FLAGS = (
    "method",
    "rtol",
    "atol",
    "max_step",
    "min_step",
    "fixed_step",
    "vectorized",
)
_SCIPY_FLAGS = ("method", "min_step", "fixed_step", "vectorized")


_NAMED_RUN_FLAG_DEFAULTS = {
    "kind": None,
    "dose": None,
    "sobol_base_samples": None,
    "sobol_workers": None,
    "workers": None,
    "sobol_replicates": None,
    "morris_confirmation_trajectories": None,
    "morris_confirmation_batches": None,
    "integration": None,
    "profile": None,
    "health_policy": None,
    "checkpoint": None,
    "resume": False,
    "checkpoint_every": None,
    "retain_log_likelihood": False,
}


_METRIC_RUN_FLAG_DEFAULTS = {
    "metric_initial_intervals": None,
    "metric_rtol": 1e-4,
    "metric_atol": 1e-8,
    "metric_max_step": None,
    "metric_max_points": 100_001,
    "metric_max_refinements": 10,
    "output_stem": None,
}


_TERMINAL_TITLE: ContextVar[str | None] = ContextVar("_TERMINAL_TITLE", default=None)


type DeclaredTaskIR = (
    ScenarioTaskIR
    | MonteCarloTaskIR
    | EnsembleTaskIR
    | SensitivityTaskIR
    | EstimationTaskIR
)


class TaskDefinition(TypedDict):
    kind: str
    task: DeclaredTaskIR


def _task_definitions(program: ProgramIR) -> list[TaskDefinition]:
    groups: tuple[tuple[str, Sequence[DeclaredTaskIR]], ...] = (
        ("scenario", program.scenario_tasks),
        ("montecarlo", program.montecarlo_tasks),
        ("ensemble", program.ensemble_tasks),
        ("sensitivity", program.sensitivity_tasks),
        ("estimation", program.estimation_tasks),
    )
    return [{"kind": kind, "task": task} for kind, tasks in groups for task in tasks]


def _parse_and_check(
    path: Path,
    source_text: str | None = None,
    *,
    loaded_sources: dict[str, str] | None = None,
) -> tuple[ParseResult[DocumentNode], CheckResult[DocumentNode]]:
    from kinedym.checker.model import check_document
    from kinedym.compiler.document_resolver import resolve_document
    from kinedym.lexer.scanner import lex
    from kinedym.parser.parser import parse_tokens

    try:
        source = (
            SourceFile(str(path), source_text)
            if source_text is not None
            else SourceFile.from_path(path)
        )
    except OSError as error:
        diagnostic = Diagnostic(
            code="CLI006",
            severity=DiagnosticSeverity.ERROR,
            message=(
                f"could not read source file {str(path)!r}: "
                f"{error.strerror or str(error)}"
            ),
        )
        return (
            ParseResult(value=None, diagnostics=(diagnostic,)),
            CheckResult(value=None, diagnostics=()),
        )
    except UnicodeDecodeError as error:
        diagnostic = Diagnostic(
            code="CLI006",
            severity=DiagnosticSeverity.ERROR,
            message=f"could not read source file {str(path)!r}: {error}",
        )
        return (
            ParseResult(value=None, diagnostics=(diagnostic,)),
            CheckResult(value=None, diagnostics=()),
        )
    if loaded_sources is not None:
        loaded_sources[source.filename] = source.text
    lex_result = lex(source)
    if lex_result.value is None or _has_errors(lex_result.diagnostics):
        return (
            ParseResult(value=None, diagnostics=lex_result.diagnostics),
            CheckResult(value=None, diagnostics=()),
        )
    parse_result = parse_tokens(lex_result.value)
    parse_result = ParseResult(
        value=parse_result.value,
        diagnostics=(*lex_result.diagnostics, *parse_result.diagnostics),
    )
    if parse_result.value is None or not parse_result.ok:
        return parse_result, CheckResult(value=None, diagnostics=())
    resolution_diagnostics: list[Diagnostic] = []
    imported_sources: dict[str, str] | None = None if loaded_sources is None else {}
    resolved = resolve_document(
        parse_result.value,
        path.parent,
        diagnostics=resolution_diagnostics,
        loaded_sources=imported_sources,
    )
    if loaded_sources is not None and imported_sources is not None:
        for filename, content in imported_sources.items():
            loaded_sources.setdefault(filename, content)
    resolved_parse = ParseResult(
        value=resolved,
        diagnostics=(*parse_result.diagnostics, *tuple(resolution_diagnostics)),
    )
    if _has_errors(resolution_diagnostics):
        return resolved_parse, CheckResult(value=None, diagnostics=())
    checked = check_document(resolved)
    return resolved_parse, checked


def _execution_diagnostic(code: str, command: str, error: Exception) -> Diagnostic:
    # Translate an exception raised while executing a checked, buildable model
    # into a structured diagnostic so the CLI never surfaces a raw traceback.
    return Diagnostic(
        code=code,
        severity=DiagnosticSeverity.ERROR,
        message=f"{command} could not complete: {type(error).__name__}: {error}",
        category=failure_category(error),
    )


def _load_analysis_program(path: Path) -> tuple[ProgramIR | None, list[Diagnostic]]:
    from kinedym.compiler import build_program_ir

    parsed, checked = _parse_and_check(path)
    diagnostics = [*parsed.diagnostics, *checked.diagnostics]
    if parsed.value is None or _has_errors(diagnostics):
        return None, diagnostics
    built = build_program_ir(parsed.value)
    diagnostics.extend(built.diagnostics)
    return (None if _has_errors(diagnostics) else built.value), diagnostics


def _has_errors(diagnostics: tuple[Diagnostic, ...] | list[Diagnostic]) -> bool:
    return any(
        diagnostic.severity == DiagnosticSeverity.ERROR for diagnostic in diagnostics
    )


def _diagnostics_json(
    diagnostics: tuple[Diagnostic, ...] | list[Diagnostic],
) -> list[dict[str, object]]:
    payload: list[dict[str, object]] = []
    for diagnostic in diagnostics:
        entry = diagnostic.to_json()
        if diagnostic.category is not None:
            entry["category"] = diagnostic.category.value
        payload.append(entry)
    return payload


def _error_reasons(payload: Mapping[str, object]) -> tuple[str, ...]:
    reasons: list[str] = []
    diagnostics = payload.get("diagnostics")
    if isinstance(diagnostics, list):
        for item in diagnostics:
            if (
                isinstance(item, dict)
                and item.get("severity") == "error"
                and isinstance(item.get("message"), str)
            ):
                reasons.append(item["message"])
    errors = payload.get("errors")
    if isinstance(errors, list):
        reasons.extend(item for item in errors if isinstance(item, str))
    return tuple(reasons)


def _finish(
    payload: dict[str, object],
    outcome: RunOutcome,
    policy: HealthPolicy | None = None,
) -> int:
    """Write a payload whose `ok`, `outcome`, and exit code agree, and return it."""
    exit_code = outcome.exit_code(policy or "strict")
    payload["ok"] = exit_code == 0
    payload["outcome"] = outcome.to_json(policy)
    return _emit_payload(payload)


def _ensure_outcome(payload: dict[str, object]) -> int:
    """Record the verdict and return its exit code."""
    existing = payload.get("outcome")
    if isinstance(existing, Mapping) and isinstance(
        code := existing.get("exit_code"), int
    ):
        return code
    if "ok" not in payload:
        return 0
    outcome = (
        RunOutcome.succeeded()
        if payload["ok"] is True
        else RunOutcome.failed(_error_reasons(payload))
    )
    payload["outcome"] = outcome.to_json()
    return outcome.exit_code()


def _emit_payload(payload: dict[str, object]) -> int:
    exit_code = _ensure_outcome(payload)
    title = _TERMINAL_TITLE.get()
    if title is not None:
        from kinedym.cli_output import format_payload

        print(format_payload(title, payload))
    else:
        # Serialize completely before writing so a late invalid value cannot
        # leave a partial JSON object on stdout.
        rendered = json.dumps(payload, indent=2, allow_nan=False)
        sys.stdout.write(rendered + "\n")
    return exit_code
