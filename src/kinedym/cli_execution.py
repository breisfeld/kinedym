"""Execution, replay, import, and Study operations for the CLI."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import zipfile
from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import numpy as np

from kinedym.analysis import (
    _task_metric_grid,
    run_ensemble,
    run_monte_carlo,
    run_sensitivity_analysis,
)
from kinedym.analysis_export import export_tables
from kinedym.analysis_metrics import (
    AnalysisTaskResult,
    expression_time_series,
    metric_results_table,
    run_scenario_task,
    scenario_integration_values,
    scenario_metric_options,
    scenario_parameters,
)
from kinedym.backends import (
    ScipySolverOptions,
    evaluate_outputs,
    generate_project,
)
from kinedym.backends.dense_trajectory import DenseOutputOptions
from kinedym.backends.errors import IntegrationError
from kinedym.backends.native_ode import NativeOdeError
from kinedym.backends.solver_options import NativeValueSolverOptions
from kinedym.bundle_runtime import (
    RUNTIME_RECORD,
    capture_bundle_runtime,
    replay_runtime,
)
from kinedym.cli_support import (
    _DIRECT_GRID_FLAGS,
    _METRIC_RUN_FLAG_DEFAULTS,
    _NAMED_RUN_FLAG_DEFAULTS,
    _SCIPY_FLAGS,
    _SOLVER_FLAGS,
    DeclaredTaskIR,
    _diagnostics_json,
    _emit_payload,
    _ensure_outcome,
    _error_reasons,
    _execution_diagnostic,
    _finish,
    _has_errors,
    _load_analysis_program,
    _parse_and_check,
    _task_definitions,
)
from kinedym.cli_support import _EXECUTION_ERRORS as _COMMON_EXECUTION_ERRORS
from kinedym.compiler import build_program_ir
from kinedym.compiler.source_context import (
    REVISION_SOURCE_CLOSURE_FILENAME,
    capture_source_closure,
)
from kinedym.diagnostics import (
    Diagnostic,
    DiagnosticSeverity,
    FailureCategory,
)
from kinedym.ensemble_input import EnsembleParameterInput
from kinedym.estimation_preflight import (
    EstimationInputBinding,
    prepare_estimation_preflight,
)
from kinedym.forward_preflight import prepare_forward_preflight
from kinedym.hierarchical import (
    check_estimation_result_schema,
    check_estimation_samples_schema,
    check_resolved_estimation_schema,
)
from kinedym.ir import (
    EnsembleTaskIR,
    EstimationTaskIR,
    ModelIR,
    MonteCarloTaskIR,
    ProgramIR,
    ScenarioTaskIR,
    SensitivityMethod,
    SensitivityTaskIR,
)
from kinedym.mcsim_import import MCSimTranslation, import_mcsim
from kinedym.metric_dose import dose_metric_units, metric_dose
from kinedym.metric_resolution import (
    MetricConvergenceError,
    MetricGridOptions,
    MetricSolverOptions,
)
from kinedym.model_library import ModelLibraryError, ModelLibraryService
from kinedym.morris_confirmation import (
    MORRIS_CONFIRMATION_SCHEMA,
    MorrisPopulationConfirmationRequest,
    MorrisPopulationConfirmationResult,
    preflight_morris_confirmation,
    run_morris_population_confirmation,
)
from kinedym.morris_confirmation_io import _texts, read_morris_confirmation
from kinedym.morris_confirmation_npz import (
    read_morris_confirmation_npz,
    write_morris_confirmation_npz,
)
from kinedym.numerical_configuration import forward_numerical_options, numerical_options
from kinedym.pk_metrics import METRIC_FUNCTIONS
from kinedym.provenance import RunSolver, build_run_metadata, json_ready
from kinedym.result_bundle import (
    BundleError,
    BundleManifest,
    build_manifest,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    verify_bundle,
    write_bundle,
)
from kinedym.run_comparison import ScenarioComparison
from kinedym.run_facts import RunFactsService
from kinedym.run_outcome import OutcomeStatus, RunOutcome
from kinedym.scenario_configuration import scenario_task_name
from kinedym.scenario_execution import (
    ScenarioExecutionService,
    load_run_dense_trajectory,
)
from kinedym.scenario_runtime import (
    DEFAULT_REPORT_POINTS,
    ScenarioPreflight,
    ScenarioValidationError,
    missing_horizon_diagnostic,
    preflight_scenario,
    resolve_scenario_time_grid,
    solve_scenario_grid,
    solve_scenario_reports,
)
from kinedym.scenario_runtime import (
    require_bounded_root_steps as _require_bounded_root_steps,
)
from kinedym.scenario_runtime import (
    scenario_result as serialize_scenario_trajectory,
)
from kinedym.scenario_runtime import (
    single_model as _single_model,
)
from kinedym.sensitivity_options import MorrisDesignSettings, SobolDesignSettings
from kinedym.settings_comparison import SettingsComparisonService, SettingsSourceKind
from kinedym.sobol_replication import (
    ReplicatedSobolRequest,
    run_replicated_sobol_analysis,
    sobol_replication_plan,
)
from kinedym.source import SourceFile
from kinedym.stochastic_outputs import has_random_outputs
from kinedym.study_archive import (
    StudyArchiveError,
    export_study_archive,
    import_result_bundle,
    import_study_archive,
    study_archive_output_path,
    study_import_destination,
    verify_study,
)
from kinedym.study_artifacts import (
    ArtifactPublicationError,
    ArtifactPublicationService,
)
from kinedym.study_comparison import StudyComparisonService
from kinedym.study_history import HistoryKind, HistoryQuery, StudyHistoryService
from kinedym.study_lineage import StudyLineageError, StudyLineageService
from kinedym.study_models import (
    AnalysisConfiguration,
    AnalysisKind,
    ConfigurationValue,
    DatasetRevision,
    ModelRevision,
    ModelUserMetadata,
    RunRecord,
    RunState,
    RunUserMetadata,
    SnapshotStatus,
    Study,
)
from kinedym.study_repository import (
    BOOKMARK_TAG,
    HistoryOrder,
    StudyRepository,
    StudyRepositoryError,
)
from kinedym.study_retention import StudyRetentionError, StudyRetentionService
from kinedym.study_snapshot import (
    SnapshotError,
)

_EXECUTION_ERRORS = (*_COMMON_EXECUTION_ERRORS, NativeOdeError)

_ESTIMATION_REPLAY_RUNTIME_FIELDS = (
    "result.timing",
    "result.sampler_stats.initialization.elapsed_seconds",
    *(
        f"result.sampler_stats.target_preparation.{name}"
        for name in (
            # The native build command embeds the relocated vendor source paths.
            "artifact_identity",
            "elapsed_seconds",
            "setup_seconds",
            "parallel_joint_warmup_seconds",
            "worker_process_ids",
            "worker_process_ids_by_round",
            "worker_chain_cpu_seconds",
            "worker_peak_rss_mib",
            "worker_cpu_affinity",
            "execution_segments.*.elapsed_seconds",
            "execution_segments.*.process_ids_by_round",
            "mass_selection.pilot_seconds",
            "worker_target_preparation.*.elapsed_seconds",
        )
    ),
)


_PROVENANCE_ENVIRONMENT = (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "PYTHONHASHSEED",
)


class _FileAccessTracker:
    """Collect file reads made during one CLI execution window."""

    def __init__(self, source: Path) -> None:
        self._source = source.resolve()
        self._active = False
        self._reads: set[Path] = set()

    def start(self) -> None:
        sys.addaudithook(self._audit)
        self._active = True

    def stop(self) -> None:
        self._active = False

    def _audit(self, event: str, arguments: tuple[object, ...]) -> None:
        if not self._active or event not in {"open", "os.open"} or not arguments:
            return
        value = arguments[0]
        if not isinstance(value, (str, bytes, Path)):
            return
        if event == "open" and len(arguments) > 1:
            mode = arguments[1]
            if isinstance(mode, str) and "r" not in mode:
                return
        if event == "os.open" and len(arguments) > 1:
            flags = arguments[1]
            if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR):
                return
        try:
            # `value` may be `bytes` here (a rare raw-fd audit argument);
            # Path() rejects that at runtime with TypeError, which the
            # except clause below already handles.
            path = Path(value).expanduser()  # type: ignore[arg-type]
            if not path.is_absolute():
                path = Path.cwd() / path
            self._reads.add(path.resolve())
        except (OSError, RuntimeError, TypeError, ValueError):
            return

    def report(self) -> dict[str, object]:
        system_roots = (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())
        package_root = Path(__file__).resolve().parent
        observed = sorted(self._reads)
        external = [
            path.as_posix()
            for path in observed
            if path != self._source
            and package_root not in path.parents
            and not any(root == path or root in path.parents for root in system_roots)
            and not str(path).startswith("/dev/")
        ]
        return {
            "status": "review" if external else "clear",
            "observed_reads": [path.as_posix() for path in observed],
            "undeclared_external_reads": external,
        }


def _import_mcsim_command(args: argparse.Namespace) -> int:
    result = import_mcsim(
        args.model,
        args.input,
        time_unit=args.time_unit,
        allow_truncation_approximation=args.allow_truncation_approximation,
    )
    diagnostics = list(result.diagnostics)
    written_files: list[str] = []
    if result.ok and result.value is not None and args.output is not None:
        try:
            written_files = _write_mcsim_translation(
                result.value, args.output, force=args.force
            )
        except (OSError, ValueError) as error:
            diagnostics.append(
                Diagnostic(
                    code="MCSIM006",
                    severity=DiagnosticSeverity.ERROR,
                    message=f"Could not write translated files: {error}",
                )
            )
    ok = result.ok and not any(
        diagnostic.severity == DiagnosticSeverity.ERROR for diagnostic in diagnostics
    )
    payload: dict[str, object] = {
        "ok": ok,
        "translation": result.value.to_json() if result.value is not None else None,
        "diagnostics": _diagnostics_json(diagnostics),
    }
    if args.output is not None:
        payload["written_files"] = written_files
    return _emit_payload(payload)


def _write_mcsim_translation(
    translation: MCSimTranslation, output: Path, *, force: bool
) -> list[str]:
    if output.suffix != ".kdym":
        raise ValueError("--output must name a .kdym file")
    contents = [(output, translation.dsl)]
    for generated in translation.files:
        name = generated.path
        if name in {"", ".", ".."} or Path(name).name != name or "\\" in name:
            raise ValueError(f"unsafe auxiliary file name: {name!r}")
        contents.append((output.parent / name, generated.content))
    targets = [target for target, _ in contents]
    if len(set(targets)) != len(targets):
        raise ValueError("translated output file names collide")
    if not force:
        for target in targets:
            if target.exists() or target.is_symlink():
                raise FileExistsError(
                    f"{target} already exists; use --force to replace it"
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    with tempfile.TemporaryDirectory(
        prefix=".kinedym-mcsim-", dir=output.parent
    ) as staged_dir:
        staged = []
        for index, (_, content) in enumerate(contents):
            source = Path(staged_dir) / str(index)
            source.write_bytes(content.encode("utf-8"))
            staged.append(source)
        try:
            for source, target in zip(staged, targets, strict=True):
                if force:
                    os.replace(source, target)
                else:
                    os.link(source, target)
                    created.append(target)
        except OSError:
            for target in created:
                target.unlink(missing_ok=True)
            raise
    return [str(target) for target in targets]


def _replay_bundle(archive: Path, *, rtol: float, atol: float) -> int:
    verification = verify_bundle(archive)
    if not verification.ok or verification.manifest is None:
        return _emit_payload(
            {
                "ok": False,
                "replayed": False,
                "match": False,
                "errors": list(verification.errors),
            }
        )
    try:
        with tempfile.TemporaryDirectory(prefix="kinedym-replay-") as directory:
            root = Path(directory)
            with zipfile.ZipFile(archive) as source:
                source.extractall(root)
            runtime_path, runtime_mode = replay_runtime(root)
            command = json.loads((root / "resolved" / "command.json").read_text())
            expected = json.loads((root / "results" / "result.json").read_text())
            _check_replay_estimation_schemas(root, expected)
            _check_replay_morris_confirmation(root, expected)
            estimation = expected.get("kind") == "estimation"
            scenario_exports = (
                command.get("command") == "analyze"
                or command.get("metrics") is True
                or command.get("output_stem") is not None
            )
            if estimation or (
                command.get("name") is not None and "preflight" in expected
            ):
                _restore_replay_inputs(root, verification.manifest)
            expected = _replay_comparison_payload(
                expected, scenario_exports=scenario_exports
            )
            replay_argv = _replay_argv(
                command, root / "code" / "model.kdym", replay_root=root
            )
            replay_exit_code, replay_payload = _run_replay(
                replay_argv, root, runtime_path
            )
            comparison_payload = _replay_comparison_payload(
                replay_payload,
                scenario_exports=scenario_exports,
                source=Path(replay_argv[1]),
            )
            differences = (
                _replay_differences(expected, comparison_payload, rtol=rtol, atol=atol)
                if comparison_payload is not None
                else []
            )
            artifact_comparison = _replay_artifact_comparison(
                root, verification.manifest
            )
            artifacts_match = all(item["match"] for item in artifact_comparison)
            replay_outcome = (
                replay_payload.get("outcome") if replay_payload is not None else None
            )
            # An unqualified estimation still replays: strict policy only sets
            # its exit code. Bundles replay their archived code, so payloads
            # from before `outcome` existed report the legacy health gate.
            completed = replay_exit_code == 0 or (
                estimation
                and replay_payload is not None
                and (
                    (
                        isinstance(replay_outcome, dict)
                        and replay_outcome.get("status")
                        == OutcomeStatus.UNQUALIFIED.value
                    )
                    or (
                        replay_payload.get("execution_ok") is True
                        and replay_payload.get("health_gate")
                        == {"policy": "strict", "failed": True}
                    )
                )
            )
            matches = (
                completed
                and replay_payload is not None
                and artifacts_match
                and _replay_values_match(
                    expected, comparison_payload, rtol=rtol, atol=atol
                )
            )
            return _emit_payload(
                {
                    "ok": matches,
                    "replayed": completed,
                    "match": matches,
                    "runtime_mode": runtime_mode,
                    "command": replay_argv,
                    "comparison": {
                        "policy": "exact-json"
                        if rtol == 0 and atol == 0
                        else "numeric",
                        "rtol": rtol,
                        "atol": atol,
                        **(
                            {"excluded_fields": _ESTIMATION_REPLAY_RUNTIME_FIELDS}
                            if estimation
                            else {}
                        ),
                    },
                    "differences": differences,
                    "artifacts": artifact_comparison,
                    "errors": [] if replay_payload is not None else ["no replay JSON"],
                }
            )
    except (BundleError, OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return _emit_payload(
            {
                "ok": False,
                "replayed": False,
                "match": False,
                "errors": [f"{type(error).__name__}: {error}"],
            }
        )


def _restore_replay_inputs(root: Path, manifest: BundleManifest) -> None:
    input_manifest = root / "inputs" / "manifest.json"
    if not input_manifest.is_file():
        return
    records: object = json.loads(input_manifest.read_text())
    if not isinstance(records, list):
        raise BundleError("input manifest must be an array")
    inputs = {
        artifact.path for artifact in manifest.artifacts if artifact.role == "input"
    }
    code_root = (root / "code").resolve()
    for record in records:
        if not isinstance(record, dict):
            raise BundleError("input manifest entry must be an object")
        logical_path, archive_path = record.get("original"), record.get("bundle")
        if (
            not isinstance(logical_path, str)
            or not isinstance(archive_path, str)
            or archive_path not in inputs
        ):
            raise BundleError("input manifest entry requires a verified archived input")
        target = (code_root / logical_path).resolve()
        if (
            Path(logical_path).is_absolute()
            or not target.is_relative_to(code_root)
            or target.is_relative_to(code_root / "kinedym")
            or target.exists()
        ):
            raise BundleError(
                f"cannot restore bundle input {logical_path!r} beside the source"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / archive_path, target)


def _check_replay_morris_confirmation(root: Path, expected: object) -> None:
    """Bind binary confirmation evidence to retained JSON before model replay."""
    path = root / "results" / "tables" / "morris-confirmation.npz"
    if not isinstance(expected, Mapping):
        if path.exists():
            raise BundleError("Morris NPZ artifact has no matching confirmation result")
        return
    raw = expected.get("result")
    declared = (
        isinstance(raw, Mapping) and raw.get("schema") == MORRIS_CONFIRMATION_SCHEMA
    )
    if not declared and not path.exists():
        return
    if not declared:
        raise BundleError("Morris NPZ artifact has no matching confirmation result")
    ordered = _texts(expected.get("metric_names"), "bundled Morris metric order")
    retained = read_morris_confirmation(raw, metric_names=ordered)
    binary = read_morris_confirmation_npz(path)
    if tuple(binary.metrics) != ordered or binary.to_json() != retained.to_json():
        raise BundleError("Morris NPZ evidence differs from retained JSON")


def _check_replay_estimation_schemas(
    root: Path, expected: Mapping[str, object]
) -> None:
    """Reject incompatible estimation artifacts before starting replay."""
    if expected.get("kind") != "estimation":
        return
    result = expected.get("result")
    if not isinstance(result, Mapping):
        raise BundleError("estimation bundle result must be an object")
    check_estimation_result_schema(result)
    resolved_path = root / "resolved" / "estimation-task.json"
    resolved = json.loads(resolved_path.read_text())
    if not isinstance(resolved, Mapping):
        raise BundleError("resolved estimation artifact must be an object")
    check_resolved_estimation_schema(resolved)
    with np.load(
        root / "results" / "tables" / "samples.npz", allow_pickle=False
    ) as archive:
        check_estimation_samples_schema(archive)


def _replay_argv(
    command: dict[str, object], source: Path, *, replay_root: Path | None = None
) -> list[str]:
    command_name = command.get("command")
    # A replay invokes the bundled CLI, which owns its recorded syntax.
    if command_name not in {"run", "analyze", "task"}:
        raise BundleError(f"unsupported captured execution command {command_name!r}")
    argv = [str(command_name), str(source)]
    if command.get("name") is not None:
        argv.append(str(command["name"]))
    for key, value in command.items():
        if (
            key
            in {"command", "source", "bundle", "name", "archive_wheels", "output_stem"}
            or value is None
        ):
            continue
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            elif key == "vectorized":
                argv.append("--no-vectorized")
        else:
            argv.extend((flag, str(value)))
    output_stem = command.get("output_stem")
    if (
        command_name == "analyze"
        or command.get("metrics") is True
        or isinstance(output_stem, str)
    ):
        output_root = source.parent if replay_root is None else replay_root
        stem_name = (
            Path(output_stem).name if isinstance(output_stem, str) else "analysis"
        )
        if stem_name in {"", ".."}:
            stem_name = "analysis"
        argv.extend(("--output-stem", str(output_root / "replay-output" / stem_name)))
    return argv


def _replay_comparison_payload(
    payload: dict[str, object] | None,
    *,
    scenario_exports: bool = False,
    source: Path | None = None,
) -> dict[str, object] | None:
    if payload is None:
        return None
    normalized = dict(payload)
    if source is not None and "diagnostics" in normalized:
        normalized["diagnostics"] = _bundle_diagnostic_locations(
            normalized["diagnostics"], source
        )
    if scenario_exports:
        normalized["written_files"] = []
        normalized["plot_files"] = []
    if normalized.get("kind") == "estimation":
        normalized = deepcopy(normalized)
        for field in _ESTIMATION_REPLAY_RUNTIME_FIELDS:
            _remove_replay_runtime_field(normalized, tuple(field.split(".")))
    return normalized


def _remove_replay_runtime_field(payload: object, path: tuple[str, ...]) -> None:
    key, *remaining = path
    if key == "*" and isinstance(payload, list):
        for child in payload:
            _remove_replay_runtime_field(child, tuple(remaining))
    elif isinstance(payload, dict):
        if remaining:
            _remove_replay_runtime_field(payload.get(key), tuple(remaining))
        else:
            payload.pop(key, None)


def _bundle_diagnostic_locations(diagnostics: object, source: Path) -> object:
    """Refer to the primary source by its logical bundle path."""
    filenames = {source, source.resolve()}

    def relocate(value: object) -> object:
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, dict):
            return {
                key: (
                    "code/model.kdym"
                    if key == "filename"
                    and isinstance(item, str)
                    and Path(item) in filenames
                    else relocate(item)
                )
                for key, item in value.items()
            }
        return value

    return relocate(diagnostics)


def _replay_values_match(
    expected: object,
    actual: object,
    *,
    rtol: float,
    atol: float,
) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=rtol, abs_tol=atol)
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            _replay_values_match(expected[key], actual[key], rtol=rtol, atol=atol)
            for key in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _replay_values_match(left, right, rtol=rtol, atol=atol)
            for left, right in zip(expected, actual, strict=True)
        )
    return expected == actual


def _replay_differences(
    expected: object,
    actual: object,
    *,
    rtol: float,
    atol: float,
    limit: int = 50,
) -> list[dict[str, object]]:
    differences: list[dict[str, object]] = []

    def visit(left: object, right: object, path: str) -> None:
        if len(differences) >= limit:
            return
        if isinstance(left, bool) or isinstance(right, bool):
            if left != right:
                differences.append({"path": path, "expected": left, "actual": right})
            return
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if not math.isclose(float(left), float(right), rel_tol=rtol, abs_tol=atol):
                differences.append({"path": path, "expected": left, "actual": right})
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                if key not in left or key not in right:
                    differences.append(
                        {
                            "path": f"{path}.{key}",
                            "expected": left.get(key),
                            "actual": right.get(key),
                        }
                    )
                else:
                    visit(left[key], right[key], f"{path}.{key}")
            return
        if isinstance(left, list) and isinstance(right, list):
            for index in range(max(len(left), len(right))):
                if index >= len(left) or index >= len(right):
                    differences.append(
                        {
                            "path": f"{path}[{index}]",
                            "expected": left[index] if index < len(left) else None,
                            "actual": right[index] if index < len(right) else None,
                        }
                    )
                else:
                    visit(left[index], right[index], f"{path}[{index}]")
            return
        if left != right:
            differences.append({"path": path, "expected": left, "actual": right})

    visit(expected, actual, "$")
    return differences


def _replay_artifact_comparison(
    root: Path,
    manifest: object,
) -> list[dict[str, object]]:
    artifacts = getattr(manifest, "artifacts", ())
    comparison: list[dict[str, object]] = []
    for artifact in artifacts:
        if artifact.role not in {"figure", "table"}:
            continue
        expected_path = root / artifact.path
        replay_path = root / "replay-output" / Path(artifact.path).name
        if artifact.role == "table":
            replay_path = root / "replay-output" / Path(artifact.path).name
        expected_hash = artifact.sha256
        replay_hash = sha256_file(replay_path) if replay_path.is_file() else None
        comparison.append(
            {
                "path": artifact.path,
                "role": artifact.role,
                "expected_sha256": expected_hash,
                "replayed_sha256": replay_hash,
                "match": replay_hash == expected_hash,
                "replayed": replay_path.is_file(),
                "archived": expected_path.is_file(),
            }
        )
    return comparison


def _run_replay(
    argv: list[str], root: Path, runtime_path: Path
) -> tuple[int, dict[str, object] | None]:
    environment = os.environ.copy()
    python_path = str(runtime_path)
    if environment.get("PYTHONPATH"):
        python_path = os.pathsep.join((python_path, environment["PYTHONPATH"]))
    environment["PYTHONPATH"] = python_path
    result = subprocess.run(
        [sys.executable, "-P", "-m", "kinedym.cli", *argv],
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        payload = None
    return result.returncode, payload


def _warn_unused_task_options(
    args: argparse.Namespace, task: DeclaredTaskIR, diagnostics: list[Diagnostic]
) -> None:
    if not isinstance(task, EstimationTaskIR):
        for flag, value in (
            ("--profile", args.profile),
            ("--health-policy", args.health_policy),
        ):
            if value is not None:
                diagnostics.append(
                    Diagnostic(
                        "CLI017",
                        DiagnosticSeverity.WARNING,
                        f"{flag} is unused by {task.name!r}. It applies to estimation.",
                    )
                )
    if args.dose is not None and (
        isinstance(task, EstimationTaskIR)
        or not any(
            metric.time is None and METRIC_FUNCTIONS[metric.function].needs_dose
            for metric in task.metrics
        )
    ):
        diagnostics.append(
            Diagnostic(
                "CLI017",
                DiagnosticSeverity.WARNING,
                f"--dose is unused by {task.name!r}. "
                "It supplies dose-dependent metrics.",
            )
        )
    if isinstance(task, ScenarioTaskIR) and not task.metrics:
        for name in _METRIC_RUN_FLAG_DEFAULTS:
            if name != "output_stem" and getattr(args, name) is not None:
                flag = "--" + name.replace("_", "-")
                diagnostics.append(
                    Diagnostic(
                        "CLI017",
                        DiagnosticSeverity.WARNING,
                        f"{flag} is unused by {task.name!r}. "
                        "The scenario declares no metrics.",
                    )
                )


def _warn_fixed_step_options(
    args: argparse.Namespace,
    solver: MetricSolverOptions,
    diagnostics: list[Diagnostic],
) -> None:
    if isinstance(solver, ScipySolverOptions) and solver.fixed_step is not None:
        for name in ("method", "rtol", "atol", "max_step"):
            if getattr(args, name) is not None:
                flag = "--" + name.replace("_", "-")
                diagnostics.append(
                    Diagnostic(
                        "CLI017",
                        DiagnosticSeverity.WARNING,
                        f"{flag} is unused by fixed-step Euler.",
                    )
                )


def _run_named_analysis(args: argparse.Namespace) -> int:
    program, diagnostics = _load_analysis_program(args.source)
    if program is None:
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    task_definitions = _task_definitions(program)
    if args.name is None:
        diagnostics.append(
            Diagnostic(
                "CLI010",
                DiagnosticSeverity.ERROR,
                "task requires a name, or use --list to enumerate tasks",
            )
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    matches = [
        definition
        for definition in task_definitions
        if definition["task"].name == args.name
        and (args.kind is None or definition["kind"] == args.kind)
    ]
    if len(matches) != 1:
        diagnostics.append(
            Diagnostic(
                "CLI010",
                DiagnosticSeverity.ERROR,
                f"expected exactly one task named {args.name!r}, found {len(matches)}",
            )
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    kind = matches[0]["kind"]
    task = matches[0]["task"]
    _warn_unused_task_options(args, task, diagnostics)
    try:
        dose = metric_dose(args.dose)
    except ValueError as error:
        diagnostics.append(_execution_diagnostic("CLI009", "metric dose", error))
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    if kind != "scenario" and (
        args.metrics_only
        or any(getattr(args, name) is not None for name in _METRIC_RUN_FLAG_DEFAULTS)
    ):
        diagnostics.append(
            Diagnostic(
                "CLI009",
                DiagnosticSeverity.ERROR,
                "scenario output options require a scenario",
            )
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    replication_requested = isinstance(task, SensitivityTaskIR) and any(
        value is not None
        for value in (
            task.sobol_replicates,
            args.sobol_base_samples,
            args.sobol_replicates,
        )
    )
    if args.workers is not None and kind != "estimation" and not replication_requested:
        diagnostics.append(
            Diagnostic(
                "CLI009",
                DiagnosticSeverity.ERROR,
                "--workers requires estimation or replicated Sobol",
            )
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    if args.metrics_only and isinstance(task, ScenarioTaskIR) and not task.metrics:
        diagnostics.append(
            Diagnostic(
                "CLI009",
                DiagnosticSeverity.ERROR,
                "the named scenario declares no metrics",
            )
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    models = [model for model in program.models if model.name == task.model]
    if len(models) != 1:
        diagnostics.append(
            Diagnostic(
                "CLI001",
                DiagnosticSeverity.ERROR,
                f"task references model {task.model!r}, which is not unique",
            )
        )
        return _emit_payload(
            {
                "ok": False,
                "result": None,
                "diagnostics": _diagnostics_json(diagnostics),
            }
        )
    model = models[0]
    worker_override = args.workers if args.sobol_workers is None else args.sobol_workers
    if (
        args.sobol_base_samples is not None
        or args.sobol_replicates is not None
        or args.sobol_workers is not None
        or (replication_requested and args.workers is not None)
    ):
        try:
            if not isinstance(task, SensitivityTaskIR):
                raise ValueError(
                    "replicated Sobol flags require a Sobol sensitivity task"
                )
            if (
                args.sobol_base_samples is None
                and args.sobol_replicates is None
                and task.sobol_replicates is not None
            ):
                args.sobol_base_samples = task.samples
                args.sobol_replicates = task.sobol_replicates
            if args.sobol_base_samples is None or args.sobol_replicates is None:
                raise ValueError(
                    "replicated Sobol requires both --sobol-base-samples "
                    "and --sobol-replicates"
                )
            if not isinstance(task, SensitivityTaskIR):
                raise ValueError(
                    "replicated Sobol flags require a Sobol sensitivity task"
                )
            request = ReplicatedSobolRequest(
                args.sobol_base_samples,
                args.sobol_replicates,
                task.sobol_workers if worker_override is None else worker_override,
            )
            if task.sobol_replicates is not None and (
                task.samples,
                task.sobol_replicates,
            ) != (request.base_samples, request.replicates):
                raise ValueError(
                    "replicated Sobol flags conflict with the declared task budgets"
                )
            task = replace(request.configure(task), sobol_replicates=request.replicates)
        except ValueError as error:
            diagnostics.append(
                _execution_diagnostic("CLI009", "replicated Sobol request", error)
            )
            return _emit_payload(
                {
                    "ok": False,
                    "result": None,
                    "diagnostics": _diagnostics_json(diagnostics),
                }
            )
    confirmation_plan = None
    try:
        if (
            args.morris_confirmation_trajectories is not None
            or args.morris_confirmation_batches is not None
        ):
            if not isinstance(task, SensitivityTaskIR):
                raise ValueError(
                    "Morris confirmation flags require a Morris sensitivity task"
                )
            if (
                args.morris_confirmation_trajectories is None
                or args.morris_confirmation_batches is None
            ):
                raise ValueError(
                    "Morris confirmation requires both "
                    "--morris-confirmation-trajectories and "
                    "--morris-confirmation-batches"
                )
            selected_confirmation = MorrisPopulationConfirmationRequest(
                args.morris_confirmation_trajectories, args.morris_confirmation_batches
            )
            if (
                task.morris_confirmation is not None
                and task.morris_confirmation != selected_confirmation
            ):
                raise ValueError(
                    "Morris confirmation flags conflict with the declared task budgets"
                )
            task = replace(task, morris_confirmation=selected_confirmation)
        if isinstance(task, SensitivityTaskIR) and task.morris_confirmation is not None:
            confirmation_plan = preflight_morris_confirmation(
                model,
                task,
                task.morris_confirmation,
                dose=None if dose is None else dose.value,
            )
    except ValueError as error:
        diagnostics.append(
            _execution_diagnostic("CLI009", "Morris confirmation request", error)
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    if kind != "estimation" and (
        args.checkpoint is not None
        or args.resume
        or args.checkpoint_every is not None
        or args.retain_log_likelihood
    ):
        diagnostics.append(
            Diagnostic(
                "CLI009",
                DiagnosticSeverity.ERROR,
                "checkpoint options apply only to estimation tasks",
            )
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    access_tracker = (
        _FileAccessTracker(args.source)
        if args.bundle is not None and not args.dry_run
        else None
    )
    if not isinstance(task, EstimationTaskIR) and access_tracker is not None:
        access_tracker.start()
    forward_plan = None
    if not isinstance(task, EstimationTaskIR):
        try:
            metric_options = (
                _cli_metric_options(args, scenario_metric_options(task))
                if isinstance(task, ScenarioTaskIR)
                and any(
                    getattr(args, name) is not None
                    for name in _METRIC_RUN_FLAG_DEFAULTS
                    if name != "output_stem"
                )
                else None
            )
            forward_plan = prepare_forward_preflight(
                model,
                task,
                data_root=args.source.parent,
                integration=_cli_integration(args),
                solver_overrides=_cli_solver_overrides(args),
                dose=dose,
                metric_options=metric_options,
                metrics_only=args.metrics_only,
                workers=worker_override,
            )
        except ScenarioValidationError as error:
            diagnostics.extend(error.diagnostics)
        except _EXECUTION_ERRORS as error:
            diagnostics.append(_execution_diagnostic("CLI008", "task preflight", error))
        if forward_plan is None:
            if access_tracker is not None:
                access_tracker.stop()
            return _emit_payload(
                {
                    "ok": False,
                    "result": None,
                    "diagnostics": _diagnostics_json(diagnostics),
                }
            )
        _warn_fixed_step_options(args, forward_plan.solver_options, diagnostics)
    if args.dry_run and forward_plan is not None:
        replication_plan = (
            sobol_replication_plan(task, replicates=task.sobol_replicates)
            if isinstance(task, SensitivityTaskIR) and task.sobol_replicates is not None
            else None
        )
        morris_design_plan = (
            (task.morris or MorrisDesignSettings()).resolve(
                task.samples,
                len(task.parameters),
                len(task.metrics),
                group_count=len(task.groups) or None,
            )
            if isinstance(task, SensitivityTaskIR)
            and task.method is SensitivityMethod.MORRIS
            else None
        )
        sobol_design_plan = (
            (task.sobol or SobolDesignSettings()).resolve(
                task.samples,
                len(task.parameters),
                len(task.metrics),
                group_count=len(task.groups) or None,
            )
            if isinstance(task, SensitivityTaskIR)
            and task.method is SensitivityMethod.SOBOL
            else None
        )
        return _emit_payload(
            {
                "ok": True,
                "plan": {
                    "kind": kind,
                    "name": task.name,
                    "model": task.model,
                    "executable": True,
                    "preflight": forward_plan.to_json(),
                    "task": task.to_json(),
                    **(
                        {"sobol_design": json_ready(sobol_design_plan)}
                        if sobol_design_plan is not None
                        else {}
                    ),
                    **(
                        {
                            "sobol_replication": json_ready(replication_plan),
                            "sobol_replication_summary": replication_plan.summary,
                            "sobol_replication_execution": (
                                forward_plan.sobol_workers.to_json()
                            ),
                        }
                        if replication_plan is not None
                        and forward_plan.sobol_workers is not None
                        else {}
                    ),
                    **(
                        {
                            "morris_confirmation": json_ready(confirmation_plan),
                            "morris_confirmation_summary": confirmation_plan.summary,
                            "coverage_qualified": False,
                        }
                        if confirmation_plan is not None
                        else {}
                    ),
                    **(
                        {"morris_design": json_ready(morris_design_plan)}
                        if morris_design_plan is not None
                        else {}
                    ),
                },
                "diagnostics": _diagnostics_json(diagnostics),
            }
        )
    if kind == "estimation":
        if args.integration is not None or _cli_solver_overrides(args):
            diagnostics.append(
                Diagnostic(
                    "CLI009",
                    DiagnosticSeverity.ERROR,
                    "set estimation solver options in the integration declaration",
                )
            )
            return _emit_payload(
                {
                    "ok": False,
                    "result": None,
                    "diagnostics": _diagnostics_json(diagnostics),
                }
            )
        assert isinstance(task, EstimationTaskIR)
        checkpoint_every = (
            100 if args.checkpoint_every is None else args.checkpoint_every
        )
        health_policy: Literal["strict", "advisory"] = (
            "advisory" if args.health_policy == "advisory" else "strict"
        )
        if access_tracker is not None:
            access_tracker.start()
        try:
            if args.resume and args.checkpoint is None:
                raise ValueError("--resume requires --checkpoint")
            if args.retain_log_likelihood and args.checkpoint is None:
                raise ValueError("--retain-log-likelihood requires --checkpoint")
            if args.checkpoint_every is not None and args.checkpoint is None:
                raise ValueError("--checkpoint-every requires --checkpoint")
            if args.checkpoint is not None and checkpoint_every < 2:
                raise ValueError("checkpoint interval must be at least two draws")
            prepared, preflight = prepare_estimation_preflight(
                task,
                model,
                data_root=args.source.parent,
                workers=args.workers,
                sampler_overrides=None
                if args.profile is None
                else {"profile": args.profile},
            )
            if args.dry_run:
                return _emit_payload(
                    {
                        "ok": True,
                        "plan": {
                            "kind": kind,
                            "name": task.name,
                            "model": task.model,
                            "executable": True,
                            "task": task.to_json(),
                            "preflight": preflight.to_json(),
                        },
                        "diagnostics": _diagnostics_json(diagnostics),
                    }
                )
            result = (
                prepared.run()
                if args.checkpoint is None
                else prepared.run_checkpointed(
                    args.checkpoint,
                    resume=args.resume,
                    every=checkpoint_every,
                    retain_log_likelihood=args.retain_log_likelihood,
                )
            )
        except _EXECUTION_ERRORS as error:
            if access_tracker is not None:
                access_tracker.stop()
            diagnostics.append(_execution_diagnostic("CLI008", "estimation", error))
            failure: dict[str, object] = {
                "result": None,
                "diagnostics": _diagnostics_json(diagnostics),
            }
            return _finish(failure, RunOutcome.failed(_error_reasons(failure)))
        file_access = None
        if access_tracker is not None:
            access_tracker.stop()
            file_access = access_tracker.report()
        outcome = result.outcome
        seed = prepared.sampler_options.get("seed")
        payload: dict[str, object] = {
            "kind": "estimation",
            "task": task.name,
            "model": task.model,
            "result": result.to_json(),
            "preflight": preflight.to_json(),
            "run_metadata": build_run_metadata(
                model,
                solver=_solver_name(prepared.solver_options),
                integrator=_solver_integrator_name(prepared.solver_options),
                solver_options=prepared.solver_options,
                seed=seed if isinstance(seed, int) else None,
            ).to_json(),
            "diagnostics": _diagnostics_json(diagnostics),
        }
        if outcome.exit_code(health_policy) != 0:
            payload["failure_category"] = FailureCategory.QUALIFICATION.value
        payload["ok"] = outcome.exit_code(health_policy) == 0
        payload["outcome"] = outcome.to_json(health_policy)
        with tempfile.TemporaryDirectory(prefix="kinedym-estimation-") as directory:
            sample_path = result.write_samples(Path(directory) / "samples.npz")
            bundle = _create_bundle(
                args,
                program,
                payload,
                diagnostics,
                result_files=(sample_path,),
                figure_files=(),
                archive_wheels=args.archive_wheels,
                file_access=file_access,
                resolved_estimation=prepared.to_json(),
                input_bindings=preflight.inputs,
            )
        if bundle is not None:
            payload["bundle"] = str(bundle)
        if args.bundle is not None and bundle is None:
            return _finish(payload, RunOutcome.failed(_error_reasons(payload)))
        return _finish(payload, outcome, health_policy)
    assert forward_plan is not None
    assert not isinstance(task, EstimationTaskIR)
    task = replace(task, metrics=forward_plan.metrics)
    task_solver_options = forward_plan.solver_options
    if isinstance(task, (MonteCarloTaskIR, EnsembleTaskIR, SensitivityTaskIR)):
        morris_result: MorrisPopulationConfirmationResult | None = None
        try:
            if isinstance(task, MonteCarloTaskIR):
                task_result = run_monte_carlo(
                    model,
                    task,
                    dose=forward_plan.dose,
                    solver_options=task_solver_options,
                    metric_options=forward_plan.metric_options,
                ).to_json()
            elif isinstance(task, EnsembleTaskIR):
                task_result = run_ensemble(
                    model,
                    task,
                    parameter_input=forward_plan.parameter_input,
                    dose=forward_plan.dose,
                    solver_options=task_solver_options,
                    metric_options=forward_plan.metric_options,
                ).to_json()
            elif task.morris_confirmation is not None:
                morris_result = run_morris_population_confirmation(
                    model,
                    task,
                    request=task.morris_confirmation,
                    dose=forward_plan.dose,
                    solver_options=task_solver_options,
                    metric_options=forward_plan.metric_options,
                )
                task_result = morris_result.to_json()
            elif task.sobol_replicates is not None:
                assert forward_plan.sobol_workers is not None
                task_result = run_replicated_sobol_analysis(
                    model,
                    task,
                    replicates=task.sobol_replicates,
                    workers=forward_plan.sobol_workers.requested_workers,
                    dose=forward_plan.dose,
                    solver_options=task_solver_options,
                    metric_options=forward_plan.metric_options,
                ).to_json()
            else:
                task_result = run_sensitivity_analysis(
                    model,
                    task,
                    dose=forward_plan.dose,
                    solver_options=task_solver_options,
                    metric_options=forward_plan.metric_options,
                ).to_json()
        except _EXECUTION_ERRORS as error:
            if access_tracker is not None:
                access_tracker.stop()
            diagnostics.append(_execution_diagnostic("CLI008", "task", error))
            return _emit_payload(
                {
                    "ok": False,
                    "result": None,
                    "diagnostics": _diagnostics_json(diagnostics),
                }
            )
        file_access = None
        if access_tracker is not None:
            access_tracker.stop()
            file_access = access_tracker.report()
        forward_payload: dict[str, object] = {
            "ok": True,
            "result": task_result,
            "preflight": forward_plan.to_json(),
            "diagnostics": _diagnostics_json(diagnostics),
        }
        if morris_result is not None:
            forward_payload["metric_names"] = list(morris_result.metrics)
        worker_selection = forward_plan.sobol_workers
        if worker_selection is not None and worker_selection.requested_workers != 1:
            forward_payload["execution"] = {
                "schema": "kinedym.sobol-replicate-execution/v1",
                **worker_selection.to_json(),
                "dispatch": "spawn-supervised/v1",
            }
        bundle_program = program
        if morris_result is not None and isinstance(task, SensitivityTaskIR):
            bundle_program = replace(
                bundle_program,
                sensitivity_tasks=tuple(
                    task if item.name == task.name else item
                    for item in bundle_program.sensitivity_tasks
                ),
            )
        with tempfile.TemporaryDirectory(
            prefix="kinedym-forward-evidence-"
        ) as directory:
            result_files: tuple[Path, ...] = ()
            if morris_result is not None and args.bundle is not None:
                try:
                    result_files = (
                        write_morris_confirmation_npz(
                            morris_result, Path(directory) / "morris-confirmation.npz"
                        ),
                    )
                except _EXECUTION_ERRORS as error:
                    diagnostics.append(
                        _execution_diagnostic("CLI008", "Morris NPZ evidence", error)
                    )
                    return _emit_payload(
                        {
                            "ok": False,
                            "result": None,
                            "diagnostics": _diagnostics_json(diagnostics),
                        }
                    )
            bundle = _create_bundle(
                args,
                bundle_program,
                forward_payload,
                diagnostics,
                result_files=result_files,
                figure_files=(),
                archive_wheels=args.archive_wheels,
                file_access=file_access,
                input_bindings=()
                if forward_plan.parameter_input is None
                else (forward_plan.parameter_input,),
            )
        if bundle is not None:
            forward_payload["bundle"] = str(bundle)
        if args.bundle is not None and bundle is None:
            return _finish(
                forward_payload, RunOutcome.failed(_error_reasons(forward_payload))
            )
        return _emit_payload(forward_payload)
    if kind != "scenario":
        diagnostics.append(
            Diagnostic(
                "CLI010",
                DiagnosticSeverity.ERROR,
                f"task kind '{kind}' is not executable by the CLI dispatcher",
            )
        )
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    assert isinstance(task, ScenarioTaskIR)
    try:
        trajectory = None
        scenario_model = model
        if forward_plan.report_grid is not None and not args.metrics_only:
            requested = forward_plan.report_grid.sample_times()
            sampling_model, solution, parameters = solve_scenario_reports(
                model, task, requested, task_solver_options
            )
            if task.reports:
                scenario_model = replace(model, outputs=task.reports)
            native = isinstance(task_solver_options, NativeValueSolverOptions)
            step = task_solver_options.max_step
            report_preflight = ScenarioPreflight(
                sampling_model.name,
                sampling_model.time_unit,
                "native-lsoda" if native else "scipy",
                forward_plan.integrator,
                bool(sampling_model.root_events),
                step if step is not None and math.isfinite(step) else None,
                task_solver_options.fixed_step
                if isinstance(task_solver_options, ScipySolverOptions)
                else None,
                forward_plan.report_grid,
                (),
            )
            trajectory = serialize_scenario_trajectory(
                sampling_model,
                solution,
                preflight=report_preflight,
                requested_times=requested,
                parameters=parameters,
            )
        scenario_result = run_scenario_task(
            scenario_model,
            task,
            dose=forward_plan.dose,
            solver_options=task_solver_options,
            metric_options=forward_plan.metric_options,
            dense_output=(
                DenseOutputOptions()
                if isinstance(task_solver_options, NativeValueSolverOptions)
                else None
            ),
        )
    except _EXECUTION_ERRORS as error:
        if access_tracker is not None:
            access_tracker.stop()
        diagnostics.append(_execution_diagnostic("CLI008", "task", error))
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    scenario_payload: dict[str, object] = {
        "ok": True,
        "result": scenario_result.to_json(),
        "preflight": forward_plan.to_json(),
        **({"trajectory": trajectory} if trajectory is not None else {}),
    }
    return _publish_scenario_run(
        args,
        program,
        model,
        task,
        scenario_result,
        task_solver_options,
        scenario_payload,
        diagnostics,
        access_tracker,
    )


def _study_command(args: argparse.Namespace) -> int:
    try:
        if args.study_command == "create":
            return _study_create_command(args)
        if args.study_command == "branch":
            return _study_branch_command(args)
        if args.study_command == "branch-from-run":
            return _study_branch_from_run_command(args)
        if args.study_command == "change-mode":
            return _study_change_mode_command(args)
        if args.study_command == "compare-runs":
            return _study_compare_runs_command(args)
        if args.study_command == "register":
            return _study_register_command(args)
        if args.study_command == "run":
            return _study_run_command(args)
        if args.study_command == "query-dense":
            trajectory = load_run_dense_trajectory(args.root, args.run_id)
            samples = trajectory.sample(args.time, side=args.side)
            _emit_payload(
                {
                    "ok": True,
                    "times": args.time,
                    "side": args.side,
                    "interval": list(trajectory.interval),
                    "reset_times": list(trajectory.reset_times),
                    "states": dict(
                        zip(trajectory.state_names, samples.T.tolist(), strict=True)
                    ),
                }
            )
            return 0
        if args.study_command == "rename-analysis":
            return _study_rename_analysis_command(args)
        if args.study_command == "rename-model":
            return _study_rename_model_command(args)
        if args.study_command == "rename-run":
            return _study_rename_run_command(args)
        if args.study_command == "tag-run":
            return _study_tag_run_command(args)
        if args.study_command == "index-runs":
            return _study_index_runs_command(args)
        if args.study_command == "history":
            return _study_history_command(args)
        if args.study_command == "compare-settings":
            return _study_compare_settings_command(args)
        if args.study_command == "inspect":
            return _study_inspect_command(args)
        if args.study_command == "recover":
            return _study_recover_command(args)
        if args.study_command == "verify":
            return _study_verify_command(args)
        if args.study_command == "archive":
            return _study_archive_command(args)
        if args.study_command == "unarchive":
            return _study_unarchive_command(args)
        if args.study_command == "export":
            return _study_export_command(args)
        if args.study_command == "import":
            return _study_import_command(args)
        if args.study_command == "import-result":
            return _study_import_result_command(args)
        if args.study_command == "quarantine-run":
            return _study_quarantine_run_command(args)
        if args.study_command == "gc":
            return _study_gc_command(args)
        if args.study_command == "library-model":
            return _study_library_model_command(args)
        if args.study_command == "publish-version":
            return _study_publish_version_command(args)
        if args.study_command == "list-library":
            return _study_list_library_command(args)
        if args.study_command == "create-from-library":
            return _study_create_from_library_command(args)
        raise ValueError(f"unknown Study subcommand {args.study_command!r}")
    except (
        ArtifactPublicationError,
        BundleError,
        IntegrationError,
        MetricConvergenceError,
        ModelLibraryError,
        NativeOdeError,
        OSError,
        SnapshotError,
        StudyArchiveError,
        StudyLineageError,
        StudyRepositoryError,
        StudyRetentionError,
        ValueError,
    ) as error:
        return _emit_payload({"ok": False, "errors": [str(error)]})


def _study_create_command(args: argparse.Namespace) -> int:
    study = Study(str(uuid4()), args.name, _utc_now(), AnalysisKind(args.kind))
    repository = StudyRepository.create(args.root, study)
    repository.close()
    _emit_payload(
        {"ok": True, "root": str(args.root.resolve()), "study": study.to_json()}
    )
    return 0


def _study_branch_command(args: argparse.Namespace) -> int:
    created = StudyLineageService().branch_from_draft(
        args.source, args.destination, args.name, configuration_id=args.configuration_id
    )
    _emit_payload(
        {
            "ok": True,
            "source_root": str(args.source.resolve()),
            "root": str(args.destination.resolve()),
            "study": created.to_json(),
        }
    )
    return 0


def _study_branch_from_run_command(args: argparse.Namespace) -> int:
    created = StudyLineageService().branch_from_run(
        args.source, args.run_id, args.destination, args.name
    )
    _emit_payload(
        {
            "ok": True,
            "source_root": str(args.source.resolve()),
            "root": str(args.destination.resolve()),
            "run_id": args.run_id,
            "study": created.to_json(),
        }
    )
    return 0


def _study_change_mode_command(args: argparse.Namespace) -> int:
    kind = AnalysisKind(args.kind)
    if args.preview:
        preview_configuration, _warnings = StudyLineageService().preview_mode_change(
            args.source, kind
        )
        _emit_payload(
            {
                "ok": True,
                "source_root": str(args.source.resolve()),
                "preview": _study_analysis_json_from_configuration(
                    preview_configuration
                ),
            }
        )
        return 0
    created = StudyLineageService().derive_for_mode_change(
        args.source, kind, args.destination, args.name
    )
    _emit_payload(
        {
            "ok": True,
            "source_root": str(args.source.resolve()),
            "root": str(args.destination.resolve()),
            "study": created.to_json(),
        }
    )
    return 0


def _study_compare_runs_command(args: argparse.Namespace) -> int:
    comparison = StudyComparisonService().compare_runs(
        args.baseline,
        args.variant,
        args.baseline_run_id,
        args.variant_run_id,
    )
    _emit_payload(
        {
            "ok": True,
            "baseline_root": str(args.baseline.resolve()),
            "variant_root": str(args.variant.resolve()),
            "comparison": _comparison_json(comparison),
        }
    )
    return 0


def _comparison_json(comparison: ScenarioComparison) -> dict[str, object]:
    return {
        "baseline_run_id": comparison.baseline_run_id,
        "baseline_artifact_id": comparison.baseline_artifact_id,
        "variant_run_id": comparison.variant_run_id,
        "variant_artifact_id": comparison.variant_artifact_id,
        "alignment": comparison.alignment.value,
        "warnings": [
            {"code": warning.code, "message": warning.message}
            for warning in comparison.warnings
        ],
        "series": [
            {
                "name": series.name,
                "kind": series.kind.value,
                "time_unit": series.time_unit,
                "unit": series.unit,
                "measures": (
                    None
                    if series.measures is None
                    else {
                        "max_abs_difference": series.measures.max_abs_difference,
                        "max_rel_difference": series.measures.max_rel_difference,
                        "baseline_peak": series.measures.baseline_peak,
                        "variant_peak": series.measures.variant_peak,
                        "aligned_points": series.measures.aligned_points,
                        "skipped_points": series.measures.skipped_points,
                    }
                ),
            }
            for series in comparison.series
        ],
    }


def _study_analysis_json_from_configuration(
    configuration: AnalysisConfiguration,
) -> dict[str, Any]:
    return {
        "configuration_id": configuration.configuration_id,
        "name": configuration.name,
        "kind": configuration.kind.value,
        "model_revision_id": configuration.model_revision_id,
        "values": [
            {"name": value.name, "value": value.value} for value in configuration.values
        ],
    }


def _study_register_command(args: argparse.Namespace) -> int:
    parse_result, check_result = _parse_and_check(args.source)
    diagnostics = [*parse_result.diagnostics, *check_result.diagnostics]
    if parse_result.value is None or _has_errors(diagnostics):
        _emit_payload({"ok": False, "diagnostics": _diagnostics_json(diagnostics)})
        return 1
    build_result = build_program_ir(parse_result.value)
    diagnostics.extend(build_result.diagnostics)
    if build_result.value is None or _has_errors(diagnostics):
        _emit_payload({"ok": False, "diagnostics": _diagnostics_json(diagnostics)})
        return 1
    model = _single_model(build_result.value, diagnostics)
    if model is None:
        _emit_payload({"ok": False, "diagnostics": _diagnostics_json(diagnostics)})
        return 1

    with StudyRepository.open(args.root) as repository:
        model_id = str(uuid4())
        model_relative = f"models/{model_id}/source.kdym"
        model_bytes = _copy_registered_file(
            args.source, repository.root / model_relative
        )
        model_revision = ModelRevision(
            model_id,
            repository.study.study_id,
            model_relative,
            sha256_bytes(model_bytes),
            len(model_bytes),
            importlib.metadata.version("kinedym"),
            _utc_now(),
        )
        datasets: list[DatasetRevision] = []
        for source in args.dataset:
            dataset_id = str(uuid4())
            dataset_relative = f"datasets/{dataset_id}/{source.name}"
            dataset_bytes = _copy_registered_file(
                source, repository.root / dataset_relative
            )
            datasets.append(
                DatasetRevision(
                    dataset_id,
                    repository.study.study_id,
                    source.name,
                    dataset_relative,
                    sha256_bytes(dataset_bytes),
                    len(dataset_bytes),
                    SnapshotStatus.SNAPSHOTTED,
                    _utc_now(),
                )
            )
        configuration = AnalysisConfiguration(
            str(uuid4()),
            repository.study.study_id,
            args.analysis_name,
            AnalysisKind.SCENARIO,
            model_id,
            (),
        )
        with repository.transaction():
            model_metadata = ModelUserMetadata(
                model_id,
                args.model_name.strip(),
                None if args.model_notes is None else args.model_notes.strip() or None,
            )
            repository.add_model(model_revision, model_metadata)
            for dataset in datasets:
                repository.add_dataset_revision(dataset)
            repository.add_configuration(configuration)
        _emit_payload(
            {
                "ok": True,
                "analysis": _study_analysis_json(repository, configuration),
                "datasets": [dataset.to_json() for dataset in datasets],
                "diagnostics": _diagnostics_json(diagnostics),
            }
        )
    return 0


def _study_run_command(args: argparse.Namespace) -> int:
    diagnostics: list[Diagnostic] = []
    options = _solver_options(args, diagnostics)
    if options is None:
        return _study_run_diagnostics_failure(diagnostics)
    with StudyRepository.open(args.root) as repository:
        configuration = repository.get_configuration(args.configuration_id)
        scheduled = (
            configuration is not None
            and configuration.kind is AnalysisKind.SCENARIO
            and scenario_task_name(configuration.values) is not None
        )
    if scheduled and any(
        value is not None for value in (args.points, args.until, args.times)
    ):
        diagnostics.append(
            Diagnostic(
                "CLI015",
                DiagnosticSeverity.ERROR,
                "The selected scenario defines the report grid. "
                "Omit --points, --until, and --times.",
            )
        )
        return _study_run_diagnostics_failure(diagnostics)
    values = tuple(
        ConfigurationValue(name, value)
        for name, value, specified in (
            ("method", options.method, args.method),
            ("rtol", options.rtol, args.rtol),
            ("atol", _scalar_solver_atol(options), args.atol),
            (
                "max_step",
                "infinity" if math.isinf(options.max_step) else options.max_step,
                args.max_step,
            ),
            (
                "fixed_step",
                "adaptive" if options.fixed_step is None else options.fixed_step,
                args.fixed_step,
            ),
        )
        if not scheduled or specified is not None
    ) + tuple(
        # The saved configuration owns the sample count unless --points is given.
        ConfigurationValue(name, value)
        for name, value in (
            ("points", args.points),
            ("until", args.until),
            ("times", args.times),
            ("dense_max_steps", args.dense_max_steps),
            ("dense_backend", args.dense_backend),
            ("dense_metrics", args.dense_metrics),
            ("min_step", args.min_step),
            ("vectorized", args.vectorized),
        )
        if value is not None
    )
    try:
        execution = ScenarioExecutionService().execute(
            args.root,
            args.configuration_id,
            run_overrides=values,
            dataset_revision_ids=tuple(args.dataset_id),
            expected_generation=args.expected_configuration_generation,
            run_id=args.run_id,
            simulation_name=args.simulation_name,
            notes=args.notes,
        )
    except ScenarioValidationError as error:
        return _study_run_diagnostics_failure(error.diagnostics)
    with StudyRepository.open(args.root) as repository:
        _emit_payload(
            {
                "ok": True,
                "run": _study_run_json(repository, execution.run),
                "input_manifest": execution.input_manifest.to_json(),
                "publication_manifest": execution.publication_manifest.to_json(),
                "diagnostics": _diagnostics_json(execution.diagnostics),
            }
        )
    return 0


def _study_run_diagnostics_failure(
    diagnostics: list[Diagnostic] | tuple[Diagnostic, ...],
) -> int:
    return _emit_payload(
        {
            "ok": False,
            "errors": [
                item.message
                for item in diagnostics
                if item.severity is DiagnosticSeverity.ERROR
            ],
            "diagnostics": _diagnostics_json(diagnostics),
        }
    )


def _study_rename_analysis_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        renamed = repository.rename_analysis(args.configuration_id, args.name)
        _emit_payload(
            {
                "ok": True,
                "analysis": _study_analysis_json(repository, renamed),
            }
        )
    return 0


def _study_rename_model_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        revision = repository.get_model_revision(args.revision_id)
        if revision is None:
            raise StudyRepositoryError(f"unknown model revision {args.revision_id}")
        metadata = ModelUserMetadata(
            revision.revision_id,
            args.name.strip(),
            None if args.notes is None else args.notes.strip() or None,
        )
        repository.set_model_user_metadata(metadata)
        _emit_payload(
            {
                "ok": True,
                "model": _study_model_json(repository, revision),
            }
        )
    return 0


def _study_rename_run_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        run = repository.get_run(args.run_id)
        if run is None:
            raise StudyRepositoryError(f"unknown Run {args.run_id}")
        metadata = RunUserMetadata(
            run.run_id,
            args.name.strip(),
            None if args.notes is None else args.notes.strip() or None,
        )
        repository.set_run_user_metadata(metadata)
        _emit_payload(
            {
                "ok": True,
                "run": _study_run_json(repository, run),
            }
        )
    return 0


def _study_tag_run_command(args: argparse.Namespace) -> int:
    tags = (*args.tag, BOOKMARK_TAG) if args.bookmark else tuple(args.tag)
    with StudyRepository.open(args.root) as repository:
        stored = repository.set_run_tags(args.run_id, tags)
    _emit_payload({"ok": True, "run_id": args.run_id, "tags": list(stored)})
    return 0


def _study_index_runs_command(args: argparse.Namespace) -> int:
    report = RunFactsService().index_missing(args.root)
    _emit_payload(
        {
            "ok": True,
            "indexed": list(report.indexed),
            "unindexed": [
                {"run_id": run_id, "reason": reason}
                for run_id, reason in report.unindexed
            ],
        }
    )
    return 0


_HISTORY_KINDS = {
    "runs": HistoryKind.RUNS,
    "analysis-versions": HistoryKind.ANALYSIS_VERSIONS,
    "model-revisions": HistoryKind.MODEL_REVISIONS,
    "comparisons": HistoryKind.COMPARISON_REVISIONS,
}


def _study_history_command(args: argparse.Namespace) -> int:
    query = HistoryQuery(
        _HISTORY_KINDS[args.kind],
        configuration_id=args.analysis,
        state=None if args.state is None else RunState(args.state),
        text=args.search,
        limit=args.limit,
        model_id=args.model,
        include_run_snapshots=args.include_run_snapshots,
        comparison_id=args.comparison,
        order=HistoryOrder(args.order),
        created_from=args.created_from,
        created_before=args.created_before,
        tag=args.tag,
        seed=args.seed,
        quantity=args.quantity,
    )
    page = StudyHistoryService().load(
        args.root, query, before=None if args.after is None else tuple(args.after)
    )
    _emit_payload(
        {
            "ok": True,
            "study_id": page.study_id,
            "total": page.total,
            "unknown_facts": page.unknown_facts,
            "next_cursor": None if page.next_cursor is None else list(page.next_cursor),
            "entries": [
                {
                    "id": entry.entity_id,
                    "name": entry.name,
                    "created_at": entry.created_at,
                    "label": entry.kind_label,
                    "analysis": entry.analysis_name,
                    "state": None if entry.state is None else entry.state.value,
                    "notes": entry.notes,
                    "sha256": entry.sha256,
                    "tags": list(entry.tags),
                    "model_id": entry.model_id,
                    "comparison_id": entry.comparison_id,
                }
                for entry in page.entries
            ],
        }
    )
    return 0


def _study_compare_settings_command(args: argparse.Namespace) -> int:
    def source(role: str) -> tuple[SettingsSourceKind, str]:
        run_id = getattr(args, f"{role}_run")
        if run_id is not None:
            return SettingsSourceKind.RUN, run_id
        return SettingsSourceKind.ANALYSIS_VERSION, getattr(args, f"{role}_version")

    comparison = SettingsComparisonService().compare(
        args.root, source("baseline"), source("variant")
    )
    _emit_payload(
        {
            "ok": True,
            "baseline": comparison.baseline.label,
            "variant": comparison.variant.label,
            "difference_count": len(comparison.differences),
            "rows": [
                {
                    "section": row.section,
                    "name": row.name,
                    "baseline": row.baseline,
                    "variant": row.variant,
                    "status": row.status.value,
                }
                for row in comparison.rows
            ],
        }
    )
    return 0


def _study_inspect_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        if args.run is not None:
            run = repository.get_run(args.run)
            if run is None:
                raise StudyRepositoryError(f"unknown Run {args.run}")
            publication = None
            if run.state is RunState.COMPLETED:
                publication = ArtifactPublicationService(repository).verify_published(
                    run.run_id
                )
            _emit_payload(
                {
                    "ok": True,
                    "study": repository.study.to_json(),
                    "run": _study_run_json(repository, run),
                    "artifacts": [
                        artifact.to_json()
                        for artifact in repository.find_artifacts(run.run_id)
                    ],
                    "publication_manifest": (
                        None if publication is None else publication.to_json()
                    ),
                }
            )
            return 0
        _emit_payload(
            {
                "ok": True,
                "study": repository.study.to_json(),
                "models": [
                    _study_model_json(repository, model)
                    for model in repository.list_model_revisions()
                ],
                "datasets": [
                    dataset.to_json() for dataset in repository.list_dataset_revisions()
                ],
                "analyses": [
                    _study_analysis_json(repository, configuration)
                    for configuration in repository.list_configurations()
                ],
                "runs": [
                    _study_run_json(repository, run) for run in repository.list_runs()
                ],
            }
        )
    return 0


def _study_model_json(
    repository: StudyRepository, model: ModelRevision
) -> dict[str, object]:
    metadata = repository.get_model_user_metadata(model.revision_id)
    if metadata is None:
        raise StudyRepositoryError(
            f"model revision {model.revision_id} has no model metadata"
        )
    return {"revision": model.to_json(), "metadata": metadata.to_json()}


def _study_analysis_json(
    repository: StudyRepository, analysis: AnalysisConfiguration
) -> dict[str, object]:
    model = repository.get_model_revision(analysis.model_revision_id)
    if model is None:
        raise StudyRepositoryError(
            f"analysis {analysis.configuration_id} refers to missing model revision "
            f"{analysis.model_revision_id}"
        )
    return {
        "configuration": analysis.to_json(),
        "model": _study_model_json(repository, model),
    }


def _study_run_json(repository: StudyRepository, run: RunRecord) -> dict[str, object]:
    metadata = repository.get_run_user_metadata(run.run_id)
    if metadata is None:
        raise StudyRepositoryError(f"Run {run.run_id} has no user metadata")
    analysis = repository.get_configuration(run.configuration_id)
    if analysis is None:
        raise StudyRepositoryError(
            f"Run {run.run_id} refers to missing analysis {run.configuration_id}"
        )
    return {
        "record": run.to_json(),
        "metadata": metadata.to_json(),
        "analysis": _study_analysis_json(repository, analysis),
    }


def _study_recover_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        recovered = ArtifactPublicationService(repository).recover(only_unowned=True)
    _emit_payload(
        {
            "recovery": [
                {
                    "run_id": item.run_id,
                    "action": item.action.value,
                    "message": item.detail,
                }
                for item in recovered
            ]
        }
    )
    return 0


def _study_verify_command(args: argparse.Namespace) -> int:
    verification = verify_study(args.root)
    _emit_payload(
        {
            "ok": verification.ok,
            "root": str(verification.root),
            "errors": list(verification.errors),
            "warnings": list(verification.warnings),
        }
    )
    return 0 if verification.ok else 1


def _study_archive_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        archived = repository.archive_study()
    _emit_payload(
        {"ok": True, "root": str(args.root.resolve()), "study": archived.to_json()}
    )
    return 0


def _study_unarchive_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        active = repository.unarchive_study()
    _emit_payload(
        {"ok": True, "root": str(args.root.resolve()), "study": active.to_json()}
    )
    return 0


def _study_export_command(args: argparse.Namespace) -> int:
    archive = study_archive_output_path(args.archive)
    with StudyRepository.open(args.root) as repository:
        manifest = export_study_archive(repository, archive)
    _emit_payload(
        {
            "ok": True,
            "archive": str(archive.resolve()),
            "manifest": manifest.to_json(),
        }
    )
    return 0


def _study_import_command(args: argparse.Namespace) -> int:
    destination = study_import_destination(args.destination)
    with import_study_archive(args.archive, destination) as repository:
        study = repository.study
    _emit_payload(
        {"ok": True, "root": str(destination.resolve()), "study": study.to_json()}
    )
    return 0


def _study_import_result_command(args: argparse.Namespace) -> int:
    manifest = import_result_bundle(args.archive, args.destination)
    _emit_payload(
        {
            "ok": True,
            "root": str(args.destination.resolve()),
            "manifest": manifest.to_json(),
        }
    )
    return 0


def _study_quarantine_run_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        service = StudyRetentionService(repository)
        path = service.quarantine_run(args.run_id, quarantine_root=args.quarantine_root)
    _emit_payload({"ok": True, "run_id": args.run_id, "quarantine": str(path)})
    return 0


def _study_gc_command(args: argparse.Namespace) -> int:
    with StudyRepository.open(args.root) as repository:
        service = StudyRetentionService(repository)
        if args.dry_run:
            reclaimable = service.reclaimable_objects()
            _emit_payload(
                {
                    "ok": True,
                    "dry_run": True,
                    "relative_paths": sorted(reclaimable.relative_paths),
                    "run_ids": sorted(reclaimable.run_ids),
                    "artifact_ids": sorted(reclaimable.artifact_ids),
                }
            )
            return 0
        deleted = service.delete_reclaimable(quarantine_root=args.quarantine_root)
    _emit_payload(
        {
            "ok": True,
            "removed_paths": deleted.removed_paths,
            "removed_runs": deleted.removed_runs,
            "removed_artifacts": deleted.removed_artifacts,
            "quarantined_paths": deleted.quarantined_paths,
        }
    )
    return 0


def _study_library_model_command(args: argparse.Namespace) -> int:
    service = ModelLibraryService()
    if args.model_id is None:
        model = service.create_library_model(
            args.root,
            args.name,
            draft_revision_id=args.draft_revision,
            notes=args.notes,
        )
    else:
        model = service.update_library_model(
            args.root,
            args.model_id,
            name=args.name,
            draft_revision_id=args.draft_revision,
            notes=args.notes,
        )
    _emit_payload({"ok": True, "model": model.to_json()})
    return 0


def _study_publish_version_command(args: argparse.Namespace) -> int:
    service = ModelLibraryService()
    version = service.publish_version(
        args.root,
        args.model_id,
        args.revision_id,
        name=args.name,
        notes=args.notes,
    )
    _emit_payload({"ok": True, "version": version.to_json()})
    return 0


def _study_list_library_command(args: argparse.Namespace) -> int:
    service = ModelLibraryService()
    if args.model_id is None:
        models = service.list_library_models(
            args.root, text=args.search, limit=args.limit
        )
        _emit_payload(
            {
                "ok": True,
                "models": [model.to_json() for model in models],
            }
        )
        return 0
    versions = service.list_library_versions(
        args.root, args.model_id, text=args.search, limit=args.limit
    )
    _emit_payload(
        {
            "ok": True,
            "versions": [version.to_json() for version in versions],
        }
    )
    return 0


def _study_create_from_library_command(args: argparse.Namespace) -> int:
    service = ModelLibraryService()
    kind = AnalysisKind(args.kind) if args.kind is not None else None
    result = service.create_study_from_library_version(
        args.source_root,
        args.version_id,
        args.destination_root,
        args.name,
        kind,
        analysis_name=args.analysis_name,
    )
    _emit_payload(
        {
            "ok": True,
            "root": str(args.destination_root.resolve()),
            "study_id": result.study_id,
            "model_revision_id": result.model_revision_id,
            "configuration_id": result.configuration_id,
        }
    )
    return 0


def _copy_registered_file(source: Path, destination: Path) -> bytes:
    path = source.absolute()
    if path.is_symlink() or not path.is_file():
        raise StudyRepositoryError(f"registered source is missing or unsafe: {source}")
    before = path.stat()
    content = path.read_bytes()
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise StudyRepositoryError(f"registered source changed while copying: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    return content


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _scalar_solver_atol(options: ScipySolverOptions) -> float:
    value = options.atol
    if isinstance(value, int | float):
        return float(value)
    raise ValueError("Study CLI requires a scalar solver absolute tolerance")


def _describe_generated_project(args: argparse.Namespace) -> int:
    parse_result, check_result = _parse_and_check(args.source)
    diagnostics = [*parse_result.diagnostics, *check_result.diagnostics]
    if parse_result.value is None or _has_errors(diagnostics):
        _emit_payload({"ok": False, "diagnostics": _diagnostics_json(diagnostics)})
        return 1

    build_result = build_program_ir(parse_result.value)
    diagnostics.extend(build_result.diagnostics)
    generated_project = None
    if build_result.value is not None and not _has_errors(diagnostics):
        model = _single_model(build_result.value, diagnostics)
        if model is not None:
            try:
                generated_project = generate_project(model).to_json()
            except _EXECUTION_ERRORS as error:
                diagnostics.append(
                    _execution_diagnostic("CLI007", "describe --generate", error)
                )
                _emit_payload(
                    {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
                )
                return 1

    _emit_payload(
        {
            "ok": not _has_errors(diagnostics),
            "diagnostics": _diagnostics_json(diagnostics),
            "program": (
                None if build_result.value is None else build_result.value.to_json()
            ),
            "generated_project": generated_project,
        }
    )
    return 1 if _has_errors(diagnostics) else 0


def _run_trajectory(args: argparse.Namespace) -> int:
    parse_result, check_result = _parse_and_check(args.source)
    diagnostics = [*parse_result.diagnostics, *check_result.diagnostics]
    if parse_result.value is None or _has_errors(diagnostics):
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )

    build_result = build_program_ir(parse_result.value)
    diagnostics.extend(build_result.diagnostics)
    if build_result.value is None or _has_errors(diagnostics):
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )

    model = _single_model(build_result.value, diagnostics)
    if model is None:
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )

    solver_options = _forward_solver_options(args, diagnostics)
    if solver_options is None:
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    if (
        isinstance(solver_options, ScipySolverOptions)
        and solver_options.fixed_step is None
    ):
        args.method = solver_options.method
    try:
        preflight = preflight_scenario(
            model,
            points=args.points,
            until=args.until,
            times=args.times,
            solver_options=solver_options,
        )
    except _EXECUTION_ERRORS as error:
        diagnostics.append(_execution_diagnostic("CLI009", "run preflight", error))
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    diagnostics.extend(preflight.diagnostics)
    if preflight.ready:
        _warn_fixed_step_options(args, solver_options, diagnostics)
    if args.dry_run or not preflight.ready:
        return _emit_payload(
            {
                "ok": preflight.ready,
                "preflight": preflight.to_json(),
                "diagnostics": _diagnostics_json(diagnostics),
            }
        )
    times = preflight.require_ready().sample_times()
    access_tracker = (
        _FileAccessTracker(args.source) if args.bundle is not None else None
    )
    if access_tracker is not None:
        access_tracker.start()
    try:
        solution = solve_scenario_grid(model, times, {}, solver_options)
        outputs = evaluate_outputs(model, solution)
    except _EXECUTION_ERRORS as error:
        if access_tracker is not None:
            access_tracker.stop()
        diagnostics.append(_execution_diagnostic("CLI008", "run", error))
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    file_access = None
    if access_tracker is not None:
        access_tracker.stop()
        file_access = access_tracker.report()
    payload = {
        "ok": True,
        "model": model.name,
        "preflight": preflight.to_json(times),
        "diagnostics": _diagnostics_json(diagnostics),
        "run_metadata": (
            None if solution.run_metadata is None else solution.run_metadata.to_json()
        ),
        "times": solution.times.tolist(),
        "states": {
            name: solution.values[:, index].tolist()
            for index, name in enumerate(solution.state_names)
        },
        "outputs": {name: values.tolist() for name, values in outputs.items()},
        **({"output_seed": 0} if has_random_outputs(model) else {}),
    }
    bundle = _create_bundle(
        args,
        build_result.value,
        payload,
        diagnostics,
        result_files=(),
        figure_files=(),
        archive_wheels=args.archive_wheels,
        file_access=file_access,
    )
    if bundle is not None:
        payload["bundle"] = str(bundle)
    if args.bundle is not None and bundle is None:
        return _finish(payload, RunOutcome.failed(_error_reasons(payload)))
    return _emit_payload(payload)


def _cli_metric_options(
    args: argparse.Namespace, defaults: MetricGridOptions
) -> MetricGridOptions:
    return MetricGridOptions(
        initial_intervals=(
            defaults.initial_intervals
            if args.metric_initial_intervals is None
            else args.metric_initial_intervals
        ),
        rtol=defaults.rtol if args.metric_rtol is None else args.metric_rtol,
        atol=defaults.atol if args.metric_atol is None else args.metric_atol,
        max_step=defaults.max_step
        if args.metric_max_step is None
        else args.metric_max_step,
        max_points=defaults.max_points
        if args.metric_max_points is None
        else args.metric_max_points,
        max_refinements=defaults.max_refinements
        if args.metric_max_refinements is None
        else args.metric_max_refinements,
    )


def _run_metric_analysis(args: argparse.Namespace) -> int:
    program, diagnostics = _load_analysis_program(args.source)
    if program is None:
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )

    task = None
    if args.name is None:
        model = _single_model(program, diagnostics)
        if model is not None:
            task = _single_scenario_task(program, model, diagnostics)
    else:
        tasks = [item for item in program.scenario_tasks if item.name == args.name]
        if len(tasks) == 1:
            task = tasks[0]
            model = next(
                (item for item in program.models if item.name == task.model),
                None,
            )
        else:
            model = None
            diagnostics.append(
                Diagnostic(
                    "CLI010",
                    DiagnosticSeverity.ERROR,
                    f"expected exactly one scenario named {args.name!r}, "
                    f"found {len(tasks)}",
                )
            )
    if model is None:
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )

    if task is None:
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    _warn_unused_task_options(args, task, diagnostics)
    try:
        dose = metric_dose(args.dose)
    except ValueError as error:
        diagnostics.append(_execution_diagnostic("CLI009", "metric dose", error))
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    task = replace(task, metrics=dose_metric_units(task.metrics, dose, model.time_unit))

    cli_solver_settings = any(
        value is not None
        for value in (
            args.integration,
            args.method,
            args.rtol,
            args.atol,
            args.fixed_step,
            args.max_step,
            args.min_step,
            args.vectorized,
        )
    )
    try:
        authored_solver = scenario_integration_values(
            model, task, scenario_parameters(model, task, {})
        )
    except _EXECUTION_ERRORS as error:
        diagnostics.append(
            _execution_diagnostic("CLI009", "scenario integration", error)
        )
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    solver_options = _forward_solver_options(
        args, diagnostics, authored=authored_solver
    )
    if solver_options is None:
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    _warn_fixed_step_options(args, solver_options, diagnostics)
    if (
        isinstance(solver_options, ScipySolverOptions)
        and solver_options.fixed_step is None
    ):
        args.method = solver_options.method

    if not _require_bounded_root_steps(model, solver_options, diagnostics):
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )

    access_tracker = (
        _FileAccessTracker(args.source) if args.bundle is not None else None
    )
    if access_tracker is not None:
        access_tracker.start()
    try:
        cli_metric_settings = args.points is not None or any(
            getattr(args, name) is not None
            for name in _METRIC_RUN_FLAG_DEFAULTS
            if name != "output_stem"
        )
        # The report grid supplies the initial resolution for metric refinement.
        initial_points = DEFAULT_REPORT_POINTS if args.points is None else args.points
        if task.reports or task.output_schedule is not None:
            parameters = scenario_parameters(model, task, {})
            grid = resolve_scenario_time_grid(
                model,
                initial_points,
                diagnostics,
                parameters=parameters,
                reports=task.reports,
                output_schedule=task.output_schedule,
            )
            if grid is None:
                if access_tracker is not None:
                    access_tracker.stop()
                return _emit_payload(
                    {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
                )
            initial_points = grid.sample_times().size

        defaults = scenario_metric_options(task)
        if not task.numerical_settings or args.points is not None:
            defaults = replace(defaults, initial_intervals=max(2, initial_points - 1))
        metric_options = _cli_metric_options(args, defaults)
        if args.dry_run:
            plan = prepare_forward_preflight(
                model,
                task,
                solver_options=solver_options,
                metric_options=metric_options,
                dose=dose,
                metrics_only=True,
                integration_origin="run_options" if cli_solver_settings else "default",
                metric_origin=(
                    "run_options"
                    if cli_metric_settings
                    else "task"
                    if task.numerical_settings
                    or task.reports
                    or task.output_schedule is not None
                    else "default"
                ),
            )
            return _emit_payload(
                {
                    "ok": True,
                    "plan": {
                        "kind": "scenario",
                        "name": task.name,
                        "model": model.name,
                        "executable": True,
                        "task": task.to_json(),
                        "preflight": plan.to_json(),
                    },
                    "diagnostics": _diagnostics_json(diagnostics),
                }
            )

        result = run_scenario_task(
            model,
            task,
            dose=None if dose is None else dose.value,
            solver_options=solver_options,
            metric_options=metric_options,
            dense_output=(
                DenseOutputOptions()
                if isinstance(solver_options, NativeValueSolverOptions)
                else None
            ),
        )
    except _EXECUTION_ERRORS as error:
        if access_tracker is not None:
            access_tracker.stop()
        diagnostics.append(_execution_diagnostic("CLI008", "run --metrics", error))
        return _emit_payload(
            {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
        )
    return _publish_scenario_run(
        args,
        program,
        model,
        task,
        result,
        solver_options,
        {"ok": True, "model": model.name, "scenario": result.to_json()},
        diagnostics,
        access_tracker,
    )


def _publish_scenario_run(
    args: argparse.Namespace,
    program: ProgramIR,
    model: ModelIR,
    task: ScenarioTaskIR,
    result: AnalysisTaskResult,
    solver_options: MetricSolverOptions,
    payload: dict[str, object],
    diagnostics: list[Diagnostic],
    access_tracker: _FileAccessTracker | None,
) -> int:
    auto_bundle_outputs = (
        args.metrics
        and args.bundle is not None
        and args.output_stem is None
        and bool(task.plots)
    )
    with ExitStack() as stack:
        output_stem: Path | None = args.output_stem
        if auto_bundle_outputs:
            directory = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="kinedym-analysis-")
            )
            output_stem = Path(directory) / "analysis"
        written_files: tuple[Path, ...] = ()
        plot_files: tuple[Path, ...] = ()
        try:
            if output_stem is not None and task.export_formats:
                written_files = export_tables(
                    output_stem,
                    {"metrics": metric_results_table(result)},
                    formats=[
                        output_format.value for output_format in task.export_formats
                    ],
                )
            if output_stem is not None and task.plots:
                plot_files = _write_scenario_plots(
                    model, task, output_stem, solver_options, diagnostics
                )
        except (*_EXECUTION_ERRORS, OSError) as error:
            diagnostics.append(
                Diagnostic(
                    code="CLI005",
                    severity=DiagnosticSeverity.ERROR,
                    message=str(error),
                )
            )
        finally:
            if access_tracker is not None:
                access_tracker.stop()
        if _has_errors(diagnostics):
            return _emit_payload(
                {"ok": False, "diagnostics": _diagnostics_json(diagnostics)}
            )
        payload["diagnostics"] = _diagnostics_json(diagnostics)
        if args.metrics or output_stem is not None:
            payload["written_files"] = (
                [] if auto_bundle_outputs else [str(path) for path in written_files]
            )
            payload["plot_files"] = (
                [] if auto_bundle_outputs else [str(path) for path in plot_files]
            )
        bundle = _create_bundle(
            args,
            program,
            payload,
            diagnostics,
            result_files=written_files,
            figure_files=plot_files,
            figures_required=output_stem is not None and bool(task.plots),
            archive_wheels=args.archive_wheels,
            file_access=None if access_tracker is None else access_tracker.report(),
            input_bindings=None if args.metrics else (),
        )
        if bundle is not None:
            payload["bundle"] = str(bundle)
        if args.bundle is not None and bundle is None:
            return _finish(payload, RunOutcome.failed(_error_reasons(payload)))
        return _emit_payload(payload)


def _write_scenario_plots(
    model: ModelIR,
    task: ScenarioTaskIR,
    output_stem: Path,
    solver_options: MetricSolverOptions,
    diagnostics: list[Diagnostic],
) -> tuple[Path, ...]:
    """Render the plot declarations supported by scenario tasks."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from kinedym.visualization import plot_facet_time_series, plot_time_series

        parameters = scenario_parameters(model, task, {})
        if task.reports or task.output_schedule is not None:
            grid = resolve_scenario_time_grid(
                model,
                DEFAULT_REPORT_POINTS,
                diagnostics,
                parameters=parameters,
                reports=task.reports,
                output_schedule=task.output_schedule,
            )
            if grid is None:
                return ()
            times = grid.sample_times()
        elif task.metric_times:
            anchors = _task_metric_grid(
                model, task.metrics, parameters, metric_times=task.metric_times
            )
            times = np.union1d(
                anchors, np.linspace(0.0, anchors[-1], DEFAULT_REPORT_POINTS)
            )
        else:
            diagnostics.append(missing_horizon_diagnostic(model))
            return ()
        sampling_model, solution, parameters = solve_scenario_reports(
            model, task, times, solver_options
        )
        output_stem.parent.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for plot in task.plots:
            series = tuple(
                expression_time_series(
                    sampling_model, solution, expression, parameters=parameters
                )
                for expression in plot.expressions
            )
            figure = Figure()
            FigureCanvasAgg(figure)
            if plot.kind.value == "time_series":
                plot_time_series(
                    series, time_unit=model.time_unit, ax=figure.subplots()
                )
            elif plot.kind.value == "facet_time_series":
                plot_facet_time_series(series, time_unit=model.time_unit, figure=figure)
            else:
                diagnostics.append(
                    Diagnostic(
                        "CLI011",
                        DiagnosticSeverity.ERROR,
                        f"scenario plot kind '{plot.kind.value}' is not executable",
                        plot.span,
                    )
                )
                continue
            path = output_stem.with_name(f"{output_stem.name}_{plot.name}.png")
            figure.savefig(path, dpi=150, bbox_inches="tight")
            written.append(path)
            figure.clf()
        return tuple(written)
    except ImportError as error:
        diagnostics.append(
            Diagnostic(
                "CLI011",
                DiagnosticSeverity.WARNING,
                f"declared scenario plots require matplotlib: {error}",
            )
        )
        return ()
    except _EXECUTION_ERRORS as error:
        if "optional matplotlib" in str(error):
            diagnostics.append(
                Diagnostic(
                    "CLI011",
                    DiagnosticSeverity.WARNING,
                    f"declared scenario plots require matplotlib: {error}",
                )
            )
        else:
            diagnostics.append(_execution_diagnostic("CLI011", "plot", error))
        return ()


def _create_bundle(
    args: argparse.Namespace,
    program: ProgramIR,
    payload: dict[str, object],
    diagnostics: list[Diagnostic],
    *,
    result_files: tuple[Path, ...],
    figure_files: tuple[Path, ...],
    figures_required: bool = False,
    archive_wheels: bool = False,
    file_access: dict[str, object] | None = None,
    resolved_estimation: dict[str, object] | None = None,
    input_bindings: tuple[EstimationInputBinding | EnsembleParameterInput, ...]
    | None = None,
) -> Path | None:
    """Capture an environment-equivalent result bundle and its runtime identity."""
    archive = getattr(args, "bundle", None)
    if archive is None:
        return None
    # The archived payload must match what a replay prints, outcome included.
    _ensure_outcome(payload)
    source = Path(args.source).resolve()
    project_root = _project_root(source)
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        if figures_required and not figure_files:
            raise BundleError(
                "metric analysis bundle requires rendered figures for declared plots"
            )
        if resolved_estimation is not None:
            result_payload = payload.get("result")
            if not isinstance(result_payload, Mapping):
                raise BundleError("estimation bundle result must be an object")
            check_estimation_result_schema(result_payload)
            sample_archives = tuple(
                path for path in result_files if path.name == "samples.npz"
            )
            if len(sample_archives) != 1:
                raise BundleError(
                    "estimation bundle requires one results/tables/samples.npz artifact"
                )
            with np.load(sample_archives[0], allow_pickle=False) as sample_archive:
                check_estimation_samples_schema(sample_archive)
        with tempfile.TemporaryDirectory(prefix="kinedym-bundle-") as directory:
            staging = Path(directory)
            source_target = staging / "code" / "model.kdym"
            source_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, source_target)
            source_text = source_target.read_text(encoding="utf-8")
            closure = capture_source_closure(SourceFile(str(source), source_text))
            if closure is not None:
                # The resolver expects source.kdym beside a revision capsule.
                # Match the normalized text hashed by capture_source_closure,
                # including when the original file uses CRLF line endings.
                (source_target.parent / REVISION_SOURCE_CLOSURE_FILENAME).write_bytes(
                    closure
                )
                source_target.with_name("source.kdym").write_bytes(
                    source_text.encode("utf-8")
                )
            runtime = capture_bundle_runtime(
                source_target.parent, embed=args.embed_runtime
            )
            _write_bundle_json(staging / RUNTIME_RECORD, runtime.to_json())

            _write_bundle_json(
                staging / "resolved" / "program-ir.json", program.to_json()
            )
            _write_bundle_json(
                staging / "resolved" / "command.json",
                _bundle_command_metadata(args),
            )
            _write_bundle_json(
                staging / "resolved" / "diagnostics.json",
                _bundle_diagnostic_locations(
                    _diagnostics_json(diagnostics), Path(args.source)
                ),
            )
            if resolved_estimation is not None:
                check_resolved_estimation_schema(resolved_estimation)
                _write_bundle_json(
                    staging / "resolved" / "estimation-task.json",
                    resolved_estimation,
                )
            archived_payload = dict(payload)
            if "diagnostics" in archived_payload:
                archived_payload["diagnostics"] = _bundle_diagnostic_locations(
                    archived_payload["diagnostics"], Path(args.source)
                )
            _write_bundle_json(staging / "results" / "result.json", archived_payload)

            roles: dict[str, str] = {
                "code/model.kdym": "source",
                "resolved/program-ir.json": "resolved-ir",
                "resolved/command.json": "command",
                "resolved/diagnostics.json": "diagnostics",
                "results/result.json": "result",
                RUNTIME_RECORD: "runtime-identity",
            }
            if closure is not None:
                roles[f"code/{REVISION_SOURCE_CLOSURE_FILENAME}"] = "source-closure"
                roles["code/source.kdym"] = "source-context-primary"
            if resolved_estimation is not None:
                roles["resolved/estimation-task.json"] = "resolved-estimation"
            for path in (source_target.parent / "kinedym").rglob("*"):
                if path.is_file():
                    roles[path.relative_to(staging).as_posix()] = "runtime-source"
            input_records = []
            input_paths = (
                _declared_input_files(program, source, project_root)
                if input_bindings is None
                else [
                    (item.logical_path, source.parent / item.logical_path)
                    for item in input_bindings
                ]
            )
            for index, (logical_path, input_path) in enumerate(input_paths, start=1):
                target = staging / "inputs" / f"{index:03d}" / input_path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(input_path, target)
                if input_bindings is not None:
                    binding = input_bindings[index - 1]
                    if (
                        sha256_file(target) != binding.sha256
                        or target.stat().st_size != binding.byte_count
                    ):
                        raise BundleError(
                            "analysis input changed after preparation: "
                            f"{logical_path!r}"
                        )
                bundle_path = target.relative_to(staging).as_posix()
                roles[bundle_path] = "input"
                input_records.append({"original": logical_path, "bundle": bundle_path})
            _write_bundle_json(staging / "inputs" / "manifest.json", input_records)
            roles["inputs/manifest.json"] = "input-manifest"
            for path in result_files:
                target = staging / "results" / "tables" / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                roles[target.relative_to(staging).as_posix()] = (
                    "samples" if path.suffix == ".npz" else "table"
                )
            for path in figure_files:
                target = staging / "figures" / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
                roles[target.relative_to(staging).as_posix()] = "figure"
            _write_bundle_json(
                staging / "figures" / "manifest.json",
                {
                    "required": figures_required,
                    "status": "complete" if figure_files else "missing",
                    "files": [path.name for path in figure_files],
                },
            )
            roles["figures/manifest.json"] = "figure-manifest"
            _write_bundle_json(
                staging / "checks" / "privacy.json",
                _privacy_report(staging),
            )
            roles["checks/privacy.json"] = "privacy-report"
            _write_bundle_json(
                staging / "checks" / "file-access.json",
                file_access or {"status": "not-collected", "observed_reads": []},
            )
            roles["checks/file-access.json"] = "file-access-report"

            environment = staging / "environment"
            _write_bundle_json(environment / "platform.json", _platform_metadata())
            _write_bundle_json(environment / "variables.json", _environment_metadata())
            packages = _package_metadata()
            _write_bundle_json(environment / "packages.json", packages)
            for filename in ("pyproject.toml", "uv.lock"):
                candidate = project_root / filename
                if candidate.is_file():
                    shutil.copy2(candidate, environment / filename)
                    roles[f"environment/{filename}"] = "environment-spec"
                    if filename == "uv.lock":
                        wheel_metadata = _lock_wheel_metadata(candidate, packages)
                        if archive_wheels:
                            wheel_metadata = _archive_wheels(
                                staging, candidate, wheel_metadata
                            )
                            archived = cast(
                                "list[dict[str, str]]", wheel_metadata["archived"]
                            )
                            for wheel in archived:
                                roles[wheel["path"]] = "wheel-binary"
                        _write_bundle_json(environment / "wheels.json", wheel_metadata)
                        roles["environment/wheels.json"] = "wheel-index"
            git = _git_metadata(project_root)
            _write_bundle_json(environment / "git.json", git)

            timestamp_slug = created_at.replace(":", "").replace("+00:00", "Z")
            manifest = build_manifest(
                staging,
                bundle_id=f"{source.stem}-{timestamp_slug}",
                created_at=created_at,
                reproducibility="environment-equivalent",
                project={
                    "name": "kinedym",
                    "version": runtime.version,
                    "root": "<project>",
                    "git_commit": git.get("commit"),
                    "git_dirty": git.get("dirty"),
                },
                run={
                    "command": str(args.command),
                    "source": "code/model.kdym",
                    "runtime_mode": runtime.mode,
                    "comparison": {
                        "policy": "exact-json",
                        "rtol": 0.0,
                        "atol": 0.0,
                        **(
                            {"excluded_fields": _ESTIMATION_REPLAY_RUNTIME_FIELDS}
                            if resolved_estimation is not None
                            else {}
                        ),
                    },
                },
                roles=roles,
            )
            write_bundle(staging, archive, manifest)
    except (BundleError, OSError, ValueError, TypeError) as error:
        diagnostics.append(
            Diagnostic(
                "CLI012",
                DiagnosticSeverity.ERROR,
                f"could not create result bundle: {type(error).__name__}: {error}",
            )
        )
        payload["ok"] = False
        payload["diagnostics"] = _diagnostics_json(diagnostics)
        return None
    return Path(archive)


def _project_root(source: Path) -> Path:
    for candidate in (Path.cwd(), source.parent, *source.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return source.parent


def _declared_input_files(
    program: ProgramIR,
    source: Path,
    project_root: Path,
) -> list[tuple[str, Path]]:
    """Resolve external data declarations using the CLI's data-root convention."""
    logical_paths: list[str] = []
    logical_paths.extend(
        task.parameters_path for task in program.ensemble_tasks if task.parameters_path
    )
    for task in program.estimation_tasks:
        logical_paths.extend(source.path for source in task.data.sources)

    resolved: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for logical_path in logical_paths:
        candidate = next(
            (
                candidate
                for candidate in (
                    Path.cwd() / logical_path,
                    source.parent / logical_path,
                    project_root / logical_path,
                )
                if candidate.is_file()
            ),
            None,
        )
        if candidate is None:
            raise BundleError(f"declared input file does not exist: {logical_path!r}")
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        resolved.append((logical_path, candidate))
    return resolved


def _write_bundle_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value) + b"\n")


def _bundle_command_metadata(args: argparse.Namespace) -> dict[str, object]:
    metadata = _jsonable(vars(args))
    if not isinstance(metadata, dict):
        raise BundleError("CLI arguments did not serialize as an object")
    for name in (
        "morris_confirmation_trajectories",
        "morris_confirmation_batches",
        "integration",
    ):
        if metadata.get(name) is None:
            metadata.pop(name, None)
    if metadata.get("metrics") is not True:
        metadata.pop("metrics", None)
        for name in _METRIC_RUN_FLAG_DEFAULTS:
            if metadata.get(name) is None:
                metadata.pop(name, None)
        if metadata.get("name") is None:
            for name in (
                "name",
                "list",
                *(_NAMED_RUN_FLAG_DEFAULTS.keys() - {"integration"}),
            ):
                metadata.pop(name, None)
        else:
            for name in _DIRECT_GRID_FLAGS:
                metadata.pop(name, None)
    else:
        for name in _NAMED_RUN_FLAG_DEFAULTS.keys() - {"dose", "kind", "integration"}:
            metadata.pop(name, None)
    if metadata.get("metrics_only") is not True:
        metadata.pop("metrics_only", None)
    metadata.pop("output_format", None)
    metadata.pop("bundle", None)
    metadata.pop("embed_runtime", None)
    metadata["source"] = "code/model.kdym"
    return metadata


def _jsonable(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _platform_metadata() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "python_compiler": platform.python_compiler(),
        "system": platform.system(),
        "sys_platform": sys.platform,
        "os_name": os.name,
        "release": platform.release(),
        "version": platform.version(),
        "platform": platform.platform(aliased=True),
        "python_platform_tag": sysconfig.get_platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "architecture": platform.architecture()[0],
        "macos": platform.mac_ver()[0] or None,
        "windows": platform.win32_ver()[0] or None,
        "numpy": np.__version__,
    }


def _environment_metadata() -> dict[str, str]:
    return {
        name: os.environ[name] for name in _PROVENANCE_ENVIRONMENT if name in os.environ
    }


def _package_metadata() -> list[dict[str, str]]:
    packages = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        version = distribution.version
        if name and version:
            packages.append({"name": name, "version": version})
    return sorted(
        packages, key=lambda package: (package["name"].lower(), package["version"])
    )


def _lock_wheel_metadata(
    lock_path: Path,
    installed_packages: list[dict[str, str]],
) -> dict[str, object]:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    installed = {
        (package["name"].lower().replace("_", "-"), package["version"])
        for package in installed_packages
    }
    packages = []
    for package in lock.get("package", []):
        if not isinstance(package, dict):
            continue
        name = package.get("name")
        version = package.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            continue
        if (name.lower().replace("_", "-"), version) not in installed:
            continue
        wheels = [
            {key: wheel[key] for key in ("url", "hash", "size") if key in wheel}
            for wheel in package.get("wheels", [])
            if isinstance(wheel, dict) and "url" in wheel
        ]
        packages.append({"name": name, "version": version, "wheels": wheels})
    return {
        "source": "uv.lock",
        "platform": sysconfig.get_platform(),
        "packages": sorted(packages, key=lambda package: str(package["name"])),
        "binaries_archived": False,
    }


def _archive_wheels(
    staging: Path,
    lock_path: Path,
    wheel_metadata: dict[str, object],
) -> dict[str, object]:
    cache_roots = _uv_cache_roots()
    wheel_targets = staging / "environment" / "wheels"
    wheel_targets.mkdir(parents=True, exist_ok=True)
    archived: list[dict[str, str]] = []
    missing: list[str] = []
    non_wheel: list[str] = []
    cached_wheels = [
        path for root in cache_roots if root.is_dir() for path in root.rglob("*.whl")
    ]
    for package in cast("list[object]", wheel_metadata["packages"]):
        if not isinstance(package, dict):
            continue
        name = str(package["name"])
        version = str(package["version"])
        expected_hashes = {
            str(wheel["hash"]).removeprefix("sha256:")
            for wheel in package["wheels"]
            if isinstance(wheel, dict) and "hash" in wheel
        }
        if not expected_hashes:
            non_wheel.append(f"{name}=={version}")
            continue
        prefix = f"{name.replace('-', '_').lower()}-{version}-"
        candidate = next(
            (
                path
                for path in cached_wheels
                if path.name.lower().startswith(prefix)
                and sha256_file(path) in expected_hashes
            ),
            None,
        )
        if candidate is None:
            missing.append(f"{name}=={version}")
            continue
        target = wheel_targets / candidate.name
        if not target.exists():
            shutil.copy2(candidate, target)
        archived.append(
            {
                "name": name,
                "version": version,
                "path": target.relative_to(staging).as_posix(),
                "sha256": sha256_file(target),
            }
        )
    if missing:
        raise BundleError(
            "cached wheel archive is incomplete; missing: " + ", ".join(missing)
        )
    return {
        **wheel_metadata,
        "binaries_archived": True,
        "archived": archived,
        "non_wheel_packages": non_wheel,
        "cache_roots": ["<uv-cache>" for _ in cache_roots],
    }


def _uv_cache_roots() -> tuple[Path, ...]:
    configured = os.environ.get("UV_CACHE_DIR")
    if configured:
        return (Path(configured).expanduser(),)
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return (Path(local_app_data) / "uv" / "cache",)
        return (Path.home() / "AppData" / "Local" / "uv" / "cache",)
    return (Path.home() / ".cache" / "uv", Path.home() / "Library" / "Caches" / "uv")


def _privacy_report(root: Path) -> dict[str, object]:
    findings: list[dict[str, object]] = []
    absolute_path = re.compile(r"(?:/Users/|/home/|/root/|[A-Za-z]:\\Users\\)")
    credential_assignment = re.compile(
        r"\b(?:api[_-]?key|access[_-]?token|password|secret)\b[\"']?\s*[:=]",
        re.IGNORECASE,
    )
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name == "privacy.json":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        relative = path.relative_to(root).as_posix()
        for line_number, line in enumerate(text.splitlines(), start=1):
            if absolute_path.search(line):
                findings.append(
                    {"path": relative, "line": line_number, "kind": "absolute-path"}
                )
            if credential_assignment.search(line):
                findings.append(
                    {
                        "path": relative,
                        "line": line_number,
                        "kind": "credential-shaped-assignment",
                    }
                )
    return {
        "status": "review" if findings else "clear",
        "findings": findings,
        "values_redacted": True,
    }


def _git_metadata(root: Path) -> dict[str, object]:
    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    status = git("status", "--short")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status": status,
    }


def _single_scenario_task(
    program: ProgramIR,
    model: ModelIR,
    diagnostics: list[Diagnostic],
) -> ScenarioTaskIR | None:
    matching = [task for task in program.scenario_tasks if task.model == model.name]
    if len(matching) == 1:
        return matching[0]
    diagnostics.append(
        Diagnostic(
            code="CLI004",
            severity=DiagnosticSeverity.ERROR,
            message=(
                "run --metrics requires exactly one scenario task for "
                f"model '{model.name}', found {len(matching)}"
            ),
        )
    )
    return None


def _solver_name(solver_options: object) -> RunSolver:
    """Name the solver recorded on CLI estimation provenance."""
    return "scipy" if isinstance(solver_options, ScipySolverOptions) else "native-lsoda"


def _solver_integrator_name(solver_options: object) -> str:
    """Name the integrator recorded on CLI estimation provenance."""
    if isinstance(solver_options, ScipySolverOptions):
        return (
            "euler" if solver_options.fixed_step is not None else solver_options.method
        )
    return "LSODA"


def _cli_solver_overrides(args: argparse.Namespace) -> tuple[ConfigurationValue, ...]:
    return tuple(
        ConfigurationValue(f"solver.{name}", value)
        for name in _SOLVER_FLAGS
        if (value := getattr(args, name)) is not None
    )


def _cli_integration(args: argparse.Namespace) -> Literal["scipy", "lsoda"] | None:
    if any(getattr(args, name) is not None for name in _SCIPY_FLAGS):
        if args.integration == "lsoda":
            raise ValueError("SciPy solver flags require --integration scipy")
        return "scipy"
    if args.integration == "scipy":
        return "scipy"
    if args.integration == "lsoda":
        return "lsoda"
    return None


def _forward_solver_options(
    args: argparse.Namespace,
    diagnostics: list[Diagnostic],
    *,
    authored: tuple[ConfigurationValue, ...] = (),
) -> MetricSolverOptions | None:
    try:
        integration = _cli_integration(args)
        values = {item.name: item for item in (*authored, *_cli_solver_overrides(args))}
        if integration is not None:
            values["solver.backend"] = ConfigurationValue("solver.backend", integration)
        return forward_numerical_options(tuple(values.values()))[0]
    except ValueError as error:
        diagnostics.append(_execution_diagnostic("CLI009", "solver options", error))
        return None


def _solver_options(
    args: argparse.Namespace,
    diagnostics: list[Diagnostic],
) -> ScipySolverOptions | None:
    """Build solver options from CLI flags, or report `CLI009` for bad values."""
    try:
        return numerical_options(_cli_solver_overrides(args))[0]
    except ValueError as error:
        diagnostics.append(
            Diagnostic(
                code="CLI009",
                severity=DiagnosticSeverity.ERROR,
                message=str(error),
                category=FailureCategory.SOLVER,
            )
        )
        return None
