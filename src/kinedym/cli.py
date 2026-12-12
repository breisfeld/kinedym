"""Terminal entry point and lightweight source commands."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from kinedym.capabilities import SCIPY_METHODS
from kinedym.cli_support import (
    _DIRECT_GRID_FLAGS,
    _EXECUTABLE_TASK_KINDS,
    _EXECUTION_ERRORS,
    _METRIC_RUN_FLAG_DEFAULTS,
    _NAMED_RUN_FLAG_DEFAULTS,
    _SOLVER_FLAGS,
    _TERMINAL_TITLE,
    _diagnostics_json,
    _emit_payload,
    _execution_diagnostic,
    _finish,
    _has_errors,
    _load_analysis_program,
    _parse_and_check,
    _task_definitions,
)
from kinedym.diagnostics import Diagnostic, DiagnosticSeverity
from kinedym.run_outcome import RunOutcome
from kinedym.source import SourceFile
from kinedym.study_types import AnalysisKind, HistoryOrder, RunState

if TYPE_CHECKING:
    from kinedym.hierarchical import PreparedEstimationTask
    from kinedym.ir import EstimationTaskIR, ProgramIR
    from kinedym.source_fixes import AppliedFix


def _hierarchy_coordinate_summary(task: EstimationTaskIR) -> str:
    """Each hierarchy level's resolved sampling coordinate, in declared order."""
    from kinedym.hierarchy_coordinates import (
        hierarchy_levels,
        resolve_hierarchy_coordinates,
    )

    assert task.hierarchical_spec is not None
    levels = hierarchy_levels(task.hierarchical_spec)
    chosen, _ = resolve_hierarchy_coordinates(task.hierarchy_coordinates, levels)
    return ", ".join(
        f"{parameter}.{level} = "
        + (
            "noncentered (standardized offset)"
            if (parameter, level) in chosen
            else "centered (group value)"
        )
        for parameter, level in levels
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    output_format = getattr(args, "output_format", None)
    terminal = args.command not in {None, "editor", "format"} and (
        output_format == "text" or (output_format is None and sys.stdout.isatty())
    )
    subcommand = getattr(args, f"{args.command}_command", None)
    command = " ".join(
        part.replace("-", " ") for part in (args.command, subcommand) if part
    )
    token = _TERMINAL_TITLE.set(command.capitalize() if terminal else None)
    try:
        return _dispatch_command(args, parser)
    finally:
        _TERMINAL_TITLE.reset(token)


def _dispatch_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.command == "format":
        return _format_command(args)
    if args.command == "check":
        return _check_command(args)
    if args.command == "editor":
        return _rename_import_command(args)
    if args.command == "describe":
        if args.capabilities:
            if args.source is not None:
                parser.error(
                    "--capabilities describes the installation without a source"
                )
            return _capabilities_command()
        if args.source is None:
            parser.error("describe requires a source or --capabilities")
        if args.generate:
            from kinedym.cli_execution import _describe_generated_project

            return _describe_generated_project(args)
        return _describe_command(args)
    if args.command == "run":
        return _dispatch_run(args, parser)
    if args.command == "import-mcsim":
        from kinedym.cli_execution import _import_mcsim_command

        return _import_mcsim_command(args)
    if args.command == "bundle":
        return _bundle_command(args)
    if args.command == "study":
        from kinedym.cli_execution import _study_command

        return _study_command(args)

    parser.print_help()
    return 2


def _dispatch_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.archive_wheels and args.bundle is None:
        parser.error("--archive-wheels requires --bundle")
    if args.embed_runtime and args.bundle is None:
        parser.error("--embed-runtime requires --bundle")
    if args.dry_run and args.output_stem is not None:
        parser.error("--dry-run cannot write scenario exports")
    if args.metrics:
        if args.list or args.kind not in {None, "scenario"}:
            parser.error("--metrics requires a scenario analysis")
        if args.until is not None or args.times is not None:
            parser.error("--metrics uses the scenario's time grid")
        if any(
            getattr(args, field) != default
            for field, default in _NAMED_RUN_FLAG_DEFAULTS.items()
            if field not in {"kind", "dose", "integration"}
        ):
            parser.error(
                "--metrics uses the scenario metric and forward solver options"
            )
        from kinedym.cli_execution import _run_metric_analysis

        return _run_metric_analysis(args)
    scenario_flags = args.metrics_only or any(
        getattr(args, field) is not None for field in _METRIC_RUN_FLAG_DEFAULTS
    )
    if scenario_flags and (args.name is None or args.kind not in {None, "scenario"}):
        parser.error("scenario output options require a named scenario")
    if args.name is not None or args.list:
        if args.list and (
            args.name is not None or args.dry_run or args.bundle is not None
        ):
            diagnostic = Diagnostic(
                "CLI009",
                DiagnosticSeverity.ERROR,
                "--list cannot be combined with a name, --dry-run, or --bundle",
            )
            return _finish(
                {"result": None, "diagnostics": _diagnostics_json([diagnostic])},
                RunOutcome.failed([diagnostic.message]),
            )
        if any(getattr(args, field) is not None for field in _DIRECT_GRID_FLAGS):
            parser.error("direct trajectory sampling flags require run without a name")
        if args.list:
            if args.integration is not None or any(
                getattr(args, field) is not None for field in _SOLVER_FLAGS
            ):
                parser.error("solver flags require execution or --dry-run")
            return _list_analyses(args)
        from kinedym.cli_execution import _run_named_analysis

        return _run_named_analysis(args)
    if any(
        getattr(args, field) != default
        for field, default in _NAMED_RUN_FLAG_DEFAULTS.items()
        if field != "integration"
    ):
        parser.error("named analysis options require a name, --list, or --metrics")
    from kinedym.cli_execution import _run_trajectory

    return _run_trajectory(args)


def _dose_argument(text: str) -> str | float:
    try:
        return float(text)
    except ValueError:
        return text


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kinedym")
    subparsers = parser.add_subparsers(dest="command")

    source_help = "Path to a .kdym DSL source file."
    points_help = "Number of evenly spaced points from 0 to --until (default 101)."
    until_help = "End time in model time units for evenly spaced sampling."
    times_help = "Comma-separated output times in model time units. Zero is included."

    def add_solver_flags(
        subparser: argparse.ArgumentParser, *, method_default: str | None = "LSODA"
    ) -> None:
        subparser.add_argument(
            "--method",
            choices=sorted(SCIPY_METHODS),
            default=method_default,
            help="SciPy adaptive integrator (ignored with --fixed-step).",
        )
        subparser.add_argument(
            "--rtol", type=float, default=None, help="Solver relative tolerance."
        )
        subparser.add_argument(
            "--atol", type=float, default=None, help="Solver absolute tolerance."
        )
        subparser.add_argument(
            "--max-step",
            type=float,
            default=None,
            help="Maximum adaptive step in model time units; resolve root guards.",
        )
        subparser.add_argument(
            "--min-step",
            type=float,
            default=None,
            help="Minimum step for an LSODA runtime with the upstream repair.",
        )
        subparser.add_argument(
            "--vectorized",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Evaluate finite-difference RHS columns together with Radau or BDF.",
        )
        subparser.add_argument(
            "--fixed-step",
            type=float,
            default=None,
            dest="fixed_step",
            help="Use explicit Euler with this step size.",
        )

    check = subparsers.add_parser("check", help="Validate a DSL source file.")
    check.add_argument("source", type=Path, help=source_help)
    check.add_argument(
        "--stdin", action="store_true", help="Read source text from stdin."
    )
    check.add_argument(
        "--fix",
        action="store_true",
        help="Apply the fixes that are certain (such as a missing unit its uses "
        "determine) to the file, then report what remains.",
    )

    formatter = subparsers.add_parser("format", help="Format a DSL source file.")
    formatter.add_argument("source", type=Path, help=source_help)
    formatter.add_argument(
        "--stdin", action="store_true", help="Read source text from stdin."
    )
    format_mode = formatter.add_mutually_exclusive_group()
    format_mode.add_argument(
        "--check",
        action="store_true",
        help="Check formatting without changing the file.",
    )
    format_mode.add_argument(
        "--write", action="store_true", help="Write formatted source back to the file."
    )

    describe = subparsers.add_parser(
        "describe", help="Describe resolved models, units, schedules, and tasks."
    )
    describe.add_argument("source", type=Path, nargs="?", help=source_help)
    describe_view = describe.add_mutually_exclusive_group()
    describe_view.add_argument(
        "--prepare",
        action="store_true",
        help="Load estimation data for a prepared-data explanation without sampling.",
    )
    describe_view.add_argument(
        "--generate", action="store_true", help="Include the generated SciPy project."
    )
    describe_view.add_argument(
        "--capabilities",
        action="store_true",
        help="Show the installed solver, sampler, and analysis capabilities.",
    )

    def add_named_task_flags(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("name", nargs="?", help="Exact task name.")
        subparser.add_argument(
            "--kind",
            choices=["scenario", "montecarlo", "ensemble", "sensitivity", "estimation"],
            default=None,
            help="Restrict task lookup to one task kind.",
        )
        subparser.add_argument(
            "--list", action="store_true", help="List compiled tasks without executing."
        )
        subparser.add_argument(
            "--dose",
            type=_dose_argument,
            help='Dose for dose-dependent metrics, optionally with units ("100 mg").',
        )
        worker_flags = subparser.add_mutually_exclusive_group()
        worker_flags.add_argument(
            "--workers",
            type=int,
            default=None,
            help="Concurrent estimation chain or replicated Sobol workers.",
        )
        subparser.add_argument(
            "--sobol-base-samples",
            type=int,
            default=None,
            help=(
                "Explicit base samples per independent Sobol scramble; "
                "requires --sobol-replicates."
            ),
        )
        worker_flags.add_argument(
            "--sobol-workers",
            type=int,
            default=None,
            help="Alias for --workers on replicated Sobol tasks.",
        )
        subparser.add_argument(
            "--sobol-replicates",
            type=int,
            default=None,
            help=(
                "Independent Sobol scrambles (experimental); "
                "requires --sobol-base-samples."
            ),
        )
        subparser.add_argument(
            "--morris-confirmation-trajectories",
            type=int,
            default=None,
            help=(
                "Random trajectories per independent Morris confirmation batch; "
                "requires --morris-confirmation-batches."
            ),
        )
        subparser.add_argument(
            "--morris-confirmation-batches",
            type=int,
            default=None,
            help=(
                "Independent Morris confirmation batches; requires "
                "--morris-confirmation-trajectories (experimental)."
            ),
        )
        subparser.add_argument(
            "--integration",
            choices=("scipy", "lsoda"),
            default=None,
            help=(
                "ODE backend for direct runs and forward tasks. Continuous sweeps "
                "default to native lsoda."
            ),
        )
        subparser.add_argument(
            "--profile",
            choices=["smoke", "release"],
            default=None,
            help="Override an estimation task's declared inference profile.",
        )
        subparser.add_argument(
            "--health-policy",
            choices=["advisory", "strict"],
            default=None,
            help=(
                "strict (default): exit nonzero when result.health.status is "
                "'fail'. advisory: report the failed gate without changing the "
                "exit status. Applies to estimation."
            ),
        )
        subparser.add_argument(
            "--checkpoint",
            type=Path,
            help="Save a native estimation checkpoint after each draw interval.",
        )
        subparser.add_argument(
            "--resume", action="store_true", help="Continue an existing checkpoint."
        )
        subparser.add_argument(
            "--checkpoint-every",
            type=int,
            default=None,
            help="Retained draws per checkpoint interval (default 100, minimum two).",
        )
        subparser.add_argument(
            "--retain-log-likelihood",
            action="store_true",
            help="Compute pointwise log likelihood for a checkpointed estimate.",
        )

    run = subparsers.add_parser("run", help="Run a checked model or a named analysis.")
    run.add_argument("source", type=Path, help=source_help)
    add_named_task_flags(run)
    run.add_argument(
        "--points",
        type=int,
        help=points_help + " With --metrics, request an initial metric grid.",
    )
    run.add_argument("--until", type=float, help=until_help)
    run.add_argument("--times", help=times_help)
    add_solver_flags(run, method_default=None)
    run_mode = run.add_mutually_exclusive_group()
    run_mode.add_argument("--bundle", type=Path, help="Write a reproducibility bundle.")
    run_mode.add_argument(
        "--dry-run", action="store_true", help="Inspect the preflight without solving."
    )
    run.add_argument(
        "--archive-wheels", action="store_true", help="Copy matching cached wheels."
    )
    run.add_argument(
        "--embed-runtime",
        action="store_true",
        help="Include the Kinedym runtime source in the bundle.",
    )

    scenario_mode = run.add_mutually_exclusive_group()
    scenario_mode.add_argument(
        "--metrics-only",
        action="store_true",
        help="Return the named scenario's metrics without a trajectory.",
    )
    scenario_mode.add_argument(
        "--metrics",
        action="store_true",
        help="Use the legacy scenario metrics command and result format.",
    )
    run.add_argument("--metric-initial-intervals", type=int)
    run.add_argument("--metric-rtol", type=float)
    run.add_argument("--metric-atol", type=float)
    run.add_argument("--metric-max-step", type=float)
    run.add_argument("--metric-max-points", type=int)
    run.add_argument("--metric-max-refinements", type=int)
    run.add_argument(
        "--output-stem",
        type=Path,
        help="Write the scenario's declared metric tables and plots using this stem.",
    )

    import_mcsim_parser = subparsers.add_parser(
        "import-mcsim", help="Translate an MCSim model/input pair to Kinedym DSL."
    )
    import_mcsim_parser.add_argument("model", type=Path)
    import_mcsim_parser.add_argument("input", type=Path)
    import_mcsim_parser.add_argument(
        "--output", type=Path, help="Write the translated DSL and auxiliary files."
    )
    import_mcsim_parser.add_argument(
        "--force", action="store_true", help="Replace existing output files."
    )
    import_mcsim_parser.add_argument(
        "--allow-truncation-approximation",
        action="store_true",
        help=(
            "Permit dropping MCMC truncated-lognormal bounds; "
            "changes the target density."
        ),
    )
    import_mcsim_parser.add_argument(
        "--time-unit",
        default="h",
        help="Kinedym time unit to attach to MCSim report/schedule times.",
    )
    bundle = subparsers.add_parser("bundle", help="Inspect or verify result bundles.")
    bundle_subparsers = bundle.add_subparsers(dest="bundle_command", required=True)
    verify = bundle_subparsers.add_parser("verify", help="Verify bundle hashes.")
    verify.add_argument("archive", type=Path)
    inspect = bundle_subparsers.add_parser(
        "inspect", help="Show bundle metadata and integrity state."
    )
    inspect.add_argument("archive", type=Path)
    diff = bundle_subparsers.add_parser(
        "diff", help="Compare scientific inputs, results, and bundle integrity."
    )
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    replay = bundle_subparsers.add_parser(
        "replay", help="Replay a captured run bundle and compare its result."
    )
    replay.add_argument("archive", type=Path)
    replay.add_argument("--rtol", type=float, default=0.0)
    replay.add_argument("--atol", type=float, default=0.0)
    study = subparsers.add_parser("study", help="Create and operate Study directories.")
    study_subparsers = study.add_subparsers(dest="study_command", required=True)
    study_create = study_subparsers.add_parser("create", help="Create a new Study.")
    study_create.add_argument("root", type=Path)
    study_create.add_argument("--name", required=True)
    study_create.add_argument(
        "--kind",
        default=AnalysisKind.SCENARIO.value,
        choices=sorted(kind.value for kind in AnalysisKind),
        help="Preferred kind for initial model setup (default: scenario).",
    )
    study_branch = study_subparsers.add_parser(
        "branch", help="Create a new Study from the current draft of a source Study."
    )
    study_branch.add_argument("source", type=Path)
    study_branch.add_argument("destination", type=Path)
    study_branch.add_argument("--name", required=True)
    study_branch.add_argument(
        "--configuration-id",
        help="Branch from a specific analysis configuration; "
        "defaults to the source Study's active configuration.",
    )
    study_branch_run = study_subparsers.add_parser(
        "branch-from-run",
        help="Create a new Study from the verified frozen inputs of one Run.",
    )
    study_branch_run.add_argument("source", type=Path)
    study_branch_run.add_argument("run_id")
    study_branch_run.add_argument("destination", type=Path)
    study_branch_run.add_argument("--name", required=True)
    study_change_mode = study_subparsers.add_parser(
        "change-mode",
        help="Create a new Study with a different analysis kind from the source draft.",
    )
    study_change_mode.add_argument("source", type=Path)
    study_change_mode.add_argument("destination", type=Path)
    study_change_mode.add_argument(
        "--kind", required=True, choices=sorted(kind.value for kind in AnalysisKind)
    )
    study_change_mode.add_argument("--name", required=True)
    study_change_mode.add_argument(
        "--preview",
        action="store_true",
        help="Print the analysis configuration that would be created, "
        "without creating the Study.",
    )
    study_compare_runs = study_subparsers.add_parser(
        "compare-runs",
        help="Compare scenario Runs from two Studies.",
    )
    study_compare_runs.add_argument("baseline", type=Path)
    study_compare_runs.add_argument("variant", type=Path)
    study_compare_runs.add_argument("baseline_run_id")
    study_compare_runs.add_argument("variant_run_id")
    study_register = study_subparsers.add_parser(
        "register", help="Register an immutable model and scenario configuration."
    )
    study_register.add_argument("root", type=Path)
    study_register.add_argument("source", type=Path)
    study_register.add_argument("--model-name", required=True)
    study_register.add_argument("--analysis-name", required=True)
    study_register.add_argument("--model-notes")
    study_register.add_argument("--dataset", type=Path, action="append", default=[])
    study_run = study_subparsers.add_parser(
        "run", help="Execute and publish a registered scenario Run."
    )
    study_run.add_argument("root", type=Path)
    study_run.add_argument("configuration_id")
    study_run.add_argument("--run-id", help="Use a preallocated worker Run UUID.")
    study_run.add_argument(
        "--simulation-name", help="Human-readable name for this execution."
    )
    study_run.add_argument("--notes", help="Optional user notes for this execution.")
    study_run.add_argument(
        "--expected-configuration-generation",
        type=int,
        help="Reject submission if the saved analysis has changed since inspection.",
    )
    study_run.add_argument("--dataset-id", action="append", default=[])
    study_run.add_argument("--points", type=int, help=points_help)
    study_run.add_argument("--until", type=float, help=until_help)
    study_run.add_argument("--times", help=times_help)
    study_run.add_argument(
        "--dense-max-steps",
        type=int,
        help="Retain up to this many dense steps. Zero disables capture.",
    )
    study_run.add_argument("--dense-backend", choices=("scipy", "native-lsoda"))
    study_run.add_argument(
        "--dense-metrics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse the captured solve for the model's declared scenario metrics.",
    )
    add_solver_flags(study_run, method_default=None)
    study_query = study_subparsers.add_parser(
        "query-dense", help="Sample the portable states of a verified completed Run."
    )
    study_query.add_argument("root", type=Path)
    study_query.add_argument("run_id")
    study_query.add_argument("--time", type=float, action="append", default=[])
    study_query.add_argument("--side", choices=("pre", "post"), default="post")
    study_recover = study_subparsers.add_parser(
        "recover", help="Recover Runs whose execution owners have exited."
    )
    study_recover.add_argument("root", type=Path)
    study_rename_analysis = study_subparsers.add_parser(
        "rename-analysis", help="Change a saved analysis's human-readable name."
    )
    study_rename_analysis.add_argument("root", type=Path)
    study_rename_analysis.add_argument("configuration_id")
    study_rename_analysis.add_argument("--name", required=True)
    study_rename_model = study_subparsers.add_parser(
        "rename-model", help="Change a model's human-readable name and notes."
    )
    study_rename_model.add_argument("root", type=Path)
    study_rename_model.add_argument("revision_id")
    study_rename_model.add_argument("--name", required=True)
    study_rename_model.add_argument("--notes")
    study_rename_run = study_subparsers.add_parser(
        "rename-run", help="Change a Run's human-readable name and notes."
    )
    study_rename_run.add_argument("root", type=Path)
    study_rename_run.add_argument("run_id")
    study_rename_run.add_argument("--name", required=True)
    study_rename_run.add_argument("--notes")
    study_tag_run = study_subparsers.add_parser(
        "tag-run", help="Replace a Run's tags; tags never change Run records."
    )
    study_tag_run.add_argument("root", type=Path)
    study_tag_run.add_argument("run_id")
    study_tag_run.add_argument(
        "--tag", action="append", default=[], help="A tag; repeat for several."
    )
    study_tag_run.add_argument(
        "--bookmark", action="store_true", help="Also bookmark the Run."
    )
    study_index = study_subparsers.add_parser(
        "index-runs",
        help="Index finished Runs' model, seed and quantities from verified files.",
    )
    study_index.add_argument("root", type=Path)
    study_history = study_subparsers.add_parser(
        "history", help="List one bounded, filtered page of Study history."
    )
    study_history.add_argument("root", type=Path)
    study_history.add_argument(
        "--kind",
        choices=("runs", "analysis-versions", "model-revisions", "comparisons"),
        default="runs",
    )
    study_history.add_argument("--analysis", help="Analysis configuration ID.")
    study_history.add_argument("--model", help="Stable model ID.")
    study_history.add_argument("--comparison", help="Saved comparison ID.")
    study_history.add_argument("--state", choices=[state.value for state in RunState])
    study_history.add_argument("--search", default="", help="Literal search terms.")
    study_history.add_argument("--tag")
    study_history.add_argument("--seed", type=int)
    study_history.add_argument("--quantity", help="A reported quantity name.")
    study_history.add_argument(
        "--order", choices=[order.value for order in HistoryOrder], default="newest"
    )
    study_history.add_argument("--created-from", help="Inclusive UTC timestamp.")
    study_history.add_argument("--created-before", help="Exclusive UTC timestamp.")
    study_history.add_argument(
        "--include-run-snapshots",
        action="store_true",
        help="With --kind model-revisions, include automatic Run snapshots.",
    )
    study_history.add_argument("--limit", type=int, default=50)
    study_history.add_argument(
        "--after",
        nargs=2,
        metavar=("KEY", "ID"),
        help="Continue after a page's next_cursor.",
    )
    study_compare_settings = study_subparsers.add_parser(
        "compare-settings",
        help="Compare the verified captured settings of two Runs or named versions.",
    )
    study_compare_settings.add_argument("root", type=Path)
    for role in ("baseline", "variant"):
        source = study_compare_settings.add_mutually_exclusive_group(required=True)
        source.add_argument(f"--{role}-run")
        source.add_argument(f"--{role}-version")
    study_inspect = study_subparsers.add_parser(
        "inspect", help="Inspect Study records and provenance."
    )
    study_inspect.add_argument("root", type=Path)
    study_inspect.add_argument("--run")
    study_verify = study_subparsers.add_parser(
        "verify", help="Verify all immutable Study content."
    )
    study_verify.add_argument("root", type=Path)
    study_archive = study_subparsers.add_parser(
        "archive", help="Hide a Study from ordinary listings without deleting data."
    )
    study_archive.add_argument("root", type=Path)
    study_unarchive = study_subparsers.add_parser(
        "unarchive", help="Restore an archived Study to active visibility."
    )
    study_unarchive.add_argument("root", type=Path)
    study_export = study_subparsers.add_parser(
        "export", help="Export a verified .kstudy.zip archive."
    )
    study_export.add_argument("root", type=Path)
    study_export.add_argument("archive", type=Path)
    study_import = study_subparsers.add_parser(
        "import", help="Import a verified .kstudy.zip into a new .kstudy directory."
    )
    study_import.add_argument("archive", type=Path)
    study_import.add_argument("destination", type=Path)
    result_import = study_subparsers.add_parser(
        "import-result", help="Safely extract a verified .kresult.zip bundle."
    )
    result_import.add_argument("archive", type=Path)
    result_import.add_argument("destination", type=Path)
    quarantine_run = study_subparsers.add_parser(
        "quarantine-run", help="Move one run directory to recoverable trash."
    )
    quarantine_run.add_argument("root", type=Path)
    quarantine_run.add_argument("run_id")
    quarantine_run.add_argument("--to", type=Path, dest="quarantine_root")
    gc = study_subparsers.add_parser(
        "gc", help="Delete reclaimable files after dependency checks."
    )
    gc.add_argument("root", type=Path)
    gc.add_argument("--dry-run", action="store_true")
    gc.add_argument("--quarantine-root", type=Path)
    library_model = study_subparsers.add_parser(
        "library-model", help="Create or update a shared library model."
    )
    library_model.add_argument("root", type=Path)
    library_model.add_argument("name", help="Human-readable library model name.")
    library_model.add_argument(
        "--model-id", help="Update an existing model instead of creating one."
    )
    library_model.add_argument(
        "--draft-revision", help="Revision ID to use as the current draft."
    )
    library_model.add_argument("--notes")
    publish_version = study_subparsers.add_parser(
        "publish-version", help="Publish a library version from a model revision."
    )
    publish_version.add_argument("root", type=Path)
    publish_version.add_argument("model_id")
    publish_version.add_argument("revision_id")
    publish_version.add_argument("--name")
    publish_version.add_argument("--notes")
    list_library = study_subparsers.add_parser(
        "list-library", help="List library models and their published versions."
    )
    list_library.add_argument("root", type=Path)
    list_library.add_argument("--model-id")
    list_library.add_argument("--search", default="", help="Literal search terms.")
    list_library.add_argument("--limit", type=int, default=200)
    create_from_library = study_subparsers.add_parser(
        "create-from-library",
        help="Create a new Study directory from a published library version.",
    )
    create_from_library.add_argument("source_root", type=Path)
    create_from_library.add_argument("version_id")
    create_from_library.add_argument("destination_root", type=Path)
    create_from_library.add_argument("--name", required=True)
    create_from_library.add_argument(
        "--kind",
        choices=sorted(kind.value for kind in AnalysisKind),
        help="Override the analysis kind derived from the model source.",
    )
    create_from_library.add_argument("--analysis-name")

    editor = subparsers.add_parser("editor", help="Support source editing tools.")
    editor_commands = editor.add_subparsers(dest="editor_command", required=True)
    rename_import = editor_commands.add_parser(
        "rename-import", help="Verify edits for renaming an imported model alias."
    )
    rename_import.add_argument("source", type=Path, help=source_help)
    rename_import.add_argument(
        "--stdin", action="store_true", help="Read source text from stdin."
    )
    rename_import.add_argument(
        "--offset",
        type=int,
        required=True,
        help="Zero-based character offset in the source.",
    )
    rename_import.add_argument(
        "--name", required=True, help="New alias for the imported model."
    )

    for command in (
        check,
        describe,
        run,
        import_mcsim_parser,
        *bundle_subparsers.choices.values(),
        *study_subparsers.choices.values(),
    ):
        _add_output_flags(command)
    return parser


def _add_output_flags(parser: argparse.ArgumentParser) -> None:
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--json",
        action="store_const",
        const="json",
        dest="output_format",
        help="Emit the full structured result as JSON.",
    )
    output.add_argument(
        "--text",
        action="store_const",
        const="text",
        dest="output_format",
        help="Show a readable terminal summary.",
    )


def _capabilities_command() -> int:
    """Emit one capability report for the CLI and Python API."""
    from kinedym.capabilities import capability_contracts
    from kinedym.estimation_validation import DSL_SAMPLERS

    _emit_payload(
        {
            "ok": True,
            "contracts": capability_contracts(inspect_runtime=True),
            "analysis": {
                "estimation": {"samplers": sorted(DSL_SAMPLERS)},
                "sensitivity": {
                    "methods": ["morris", "sobol"],
                    "package": "SALib",
                    "installed": find_spec("SALib") is not None,
                },
            },
            "task_cli": {
                "executable": list(_EXECUTABLE_TASK_KINDS),
                "inspectable": [
                    "scenario",
                    "montecarlo",
                    "ensemble",
                    "sensitivity",
                    "estimation",
                ],
            },
            "formatting": {
                "command": "kinedym format",
                "options": ["--check", "--write"],
            },
        }
    )
    return 0


def _bundle_command(args: argparse.Namespace) -> int:
    from kinedym.result_bundle import verify_bundle

    if args.bundle_command == "replay":
        if args.rtol < 0 or args.atol < 0:
            return _emit_payload(
                {
                    "ok": False,
                    "replayed": False,
                    "match": False,
                    "errors": ["replay tolerances must be non-negative"],
                }
            )
        from kinedym.cli_execution import _replay_bundle

        return _replay_bundle(args.archive, rtol=args.rtol, atol=args.atol)
    if args.bundle_command == "diff":
        from kinedym.bundle_comparison import compare_bundles

        return _emit_payload(compare_bundles(args.left, args.right))
    if args.bundle_command in {"inspect", "verify"}:
        verification = verify_bundle(args.archive)
        if args.bundle_command == "inspect":
            return _emit_payload(
                {
                    "ok": verification.manifest is not None,
                    "verified": verification.ok,
                    "errors": list(verification.errors),
                    "manifest": (
                        None
                        if verification.manifest is None
                        else verification.manifest.to_json()
                    ),
                }
            )
        return _emit_payload(verification.to_json())
    return _emit_payload(
        {
            "ok": False,
            "diagnostics": [
                {
                    "code": "CLI013",
                    "severity": "error",
                    "message": "bundle requires a subcommand, such as 'verify'",
                }
            ],
        }
    )


def _format_command(args: argparse.Namespace) -> int:
    from kinedym.formatter import format_source

    if args.stdin and args.write:
        print("--stdin and --write cannot be combined", file=sys.stderr)
        return 2
    try:
        # Read bytes so --check also detects CRLF rather than silently
        # normalizing line endings before comparing with formatter output.
        source_text = (
            sys.stdin.read() if args.stdin else args.source.read_bytes().decode("utf-8")
        )
        source = SourceFile(str(args.source), source_text)
        result = format_source(source)
        if not result.ok or result.value is None:
            for diagnostic in result.diagnostics:
                print(diagnostic.render(), file=sys.stderr)
            return 1
        if args.check:
            if result.value != source.text:
                print(f"{args.source}: would reformat", file=sys.stderr)
                return 1
        elif args.write:
            if result.value != source.text:
                args.source.write_bytes(result.value.encode("utf-8"))
        else:
            sys.stdout.write(result.value)
    except (OSError, UnicodeError) as error:
        print(f"{args.source}: {error}", file=sys.stderr)
        return 2
    return 0


def _check_command(args: argparse.Namespace) -> int:
    from kinedym.compiler import build_program_ir

    fixed: tuple[AppliedFix, ...] = ()
    if args.fix:
        if args.stdin:
            print(
                "kinedym check --fix rewrites a file; it cannot read from --stdin",
                file=sys.stderr,
            )
            return 2
        fixed = _fix_source_file(args.source)
    source_texts: dict[str, str] | None = (
        {} if _TERMINAL_TITLE.get() is not None else None
    )
    source_text = sys.stdin.read() if args.stdin else None
    parse_result, check_result = _parse_and_check(
        args.source,
        source_text=source_text,
        loaded_sources=source_texts,
    )
    diagnostics = [*parse_result.diagnostics, *check_result.diagnostics]
    if parse_result.value is not None and not _has_errors(diagnostics):
        build_result = build_program_ir(parse_result.value)
        diagnostics.extend(build_result.diagnostics)
    ok = not _has_errors(diagnostics)
    if source_texts is not None:
        if args.fix:
            print(_render_applied_fixes(args.source, fixed))
        print(_render_diagnostics(diagnostics, source_texts))
        return 0 if ok else 1
    payload: dict[str, object] = {
        "ok": ok,
        "diagnostics": _diagnostics_json(diagnostics),
    }
    if args.fix:
        payload["fixed"] = [item.to_json() for item in fixed]
    if source_text is not None and "use" in source_text:
        from kinedym.editor_symbols import imported_observation_scopes

        scopes = imported_observation_scopes(SourceFile(args.source, source_text))
        if scopes:
            payload["imported_observations"] = [scope.to_json() for scope in scopes]
    return _emit_payload(payload)


_MAX_FIX_ROUNDS = 5


def _fix_source_file(path: Path) -> tuple[AppliedFix, ...]:
    """Apply machine-applicable fixes to `path` until none remain.

    Diagnostic offsets index the text as read with universal newlines, so
    fixing happens on that text; a file with CRLF line endings keeps them.
    """
    from kinedym.source_fixes import apply_machine_fixes

    try:
        with path.open(newline="") as stream:
            raw = stream.read()
    except (OSError, UnicodeDecodeError):
        return ()  # the check that follows reports the unreadable file
    newline = "\r\n" if "\r\n" in raw else "\n"
    original = text = raw.replace("\r\n", "\n")
    applied: list[AppliedFix] = []
    for _ in range(_MAX_FIX_ROUNDS):
        parse_result, check_result = _parse_and_check(path, text)
        result = apply_machine_fixes(
            str(path), text, (*parse_result.diagnostics, *check_result.diagnostics)
        )
        if not result.applied:
            break
        text = result.text
        applied.extend(result.applied)
    if text != original:
        with path.open("w", newline=newline) as stream:
            stream.write(text)
    return tuple(applied)


def _render_applied_fixes(path: Path, fixed: tuple[AppliedFix, ...]) -> str:
    if not fixed:
        return f"No automatic fixes for {path}."
    count = len(fixed)
    lines = [f"Applied {count} fix{'es' if count != 1 else ''} to {path}:"]
    for item in fixed:
        span = item.fix.span
        where = "" if span is None else f"{span.start.line}:{span.start.column}: "
        lines.append(
            f"  {where}{item.code} {item.fix.message} -> {item.fix.replacement}"
        )
    return "\n".join(lines)


def _rename_import_command(args: argparse.Namespace) -> int:
    from kinedym.editor_symbols import rename_imported_model

    try:
        source = (
            SourceFile(str(args.source), sys.stdin.read())
            if args.stdin
            else SourceFile.from_path(args.source)
        )
        rename = rename_imported_model(source, args.offset, args.name)
    except (OSError, RuntimeError, ValueError) as error:
        _emit_payload({"ok": False, "error": str(error)})
        return 1
    _emit_payload(
        {
            "ok": True,
            "edits": [
                {"span": span.to_json(), "replacement": rename.replacement}
                for span in rename.locations
            ],
        }
    )
    return 0


def _describe_command(args: argparse.Namespace) -> int:
    from kinedym.compiler import build_program_ir

    source_texts: dict[str, str] | None = (
        {} if _TERMINAL_TITLE.get() is not None else None
    )
    parse_result, check_result = _parse_and_check(
        args.source, loaded_sources=source_texts
    )
    diagnostics = [*parse_result.diagnostics, *check_result.diagnostics]

    def failed() -> int:
        if source_texts is not None:
            print(_render_diagnostics(diagnostics, source_texts))
            return 1
        return _emit_payload(
            {
                "ok": False,
                "description": None,
                "diagnostics": _diagnostics_json(diagnostics),
            }
        )

    if parse_result.value is None or _has_errors(diagnostics):
        return failed()
    build_result = build_program_ir(parse_result.value)
    diagnostics.extend(build_result.diagnostics)
    program = build_result.value
    ok = build_result.ok and not _has_errors(diagnostics)
    if not ok and (source_texts is not None or args.prepare):
        return failed()
    prepared = None
    if args.prepare and program is not None:
        from kinedym.backends.native_ode import NativeOdeError
        from kinedym.estimation_preflight import prepare_estimation_preflight

        if len(program.estimation_tasks) != 1:
            diagnostics.append(
                Diagnostic(
                    "CLI009",
                    DiagnosticSeverity.ERROR,
                    "--prepare requires exactly one estimation task",
                )
            )
            return failed()
        task = program.estimation_tasks[0]
        try:
            model = next(model for model in program.models if model.name == task.model)
            prepared, _ = prepare_estimation_preflight(
                task, model, data_root=args.source.parent
            )
        except (StopIteration, NativeOdeError, *_EXECUTION_ERRORS) as error:
            diagnostics.append(
                _execution_diagnostic("CLI008", "estimation preparation", error)
            )
            return failed()
    if source_texts is not None and program is not None:
        print(_human_description(program, prepared=prepared))
        if diagnostics:
            print(_render_diagnostics(diagnostics, source_texts))
        return 0
    return _emit_payload(
        {
            "ok": ok,
            "description": program.to_json() if program is not None else None,
            "diagnostics": _diagnostics_json(diagnostics),
            **({"prepared": prepared.to_json()} if prepared is not None else {}),
        }
    )


def _human_description(
    program: ProgramIR, *, prepared: PreparedEstimationTask | None = None
) -> str:
    """Render the lowered IR for inspection without executing a model."""
    from kinedym.backends.solver_options import (
        NativeNutsSolverOptions,
        ScipySolverOptions,
    )
    from kinedym.estimation_validation import task_integration_solver_options
    from kinedym.expression_format import human_expression_label
    from kinedym.ir import EstimationTaskIR, ScenarioTaskIR
    from kinedym.model_description import (
        model_description_lines,
        scenario_description_lines,
    )
    from kinedym.presentation import format_number, quantity_label

    lines: list[str] = ["Resolved Kinedym program"]
    model_time_units = {model.name: model.time_unit for model in program.models}
    for model in program.models:
        lines.extend(("", *model_description_lines(model)))
    task_groups = (
        ("tasks", program.tasks),
        ("scenario tasks", program.scenario_tasks),
        ("Monte Carlo tasks", program.montecarlo_tasks),
        ("ensemble tasks", program.ensemble_tasks),
        ("sensitivity tasks", program.sensitivity_tasks),
        ("estimation tasks", program.estimation_tasks),
    )
    for label, tasks in task_groups:
        if tasks:
            lines.extend(("", f"{label}:"))
            for task in tasks:
                lines.append(f"  {task.name} ({task.model})")
                if isinstance(task, ScenarioTaskIR):
                    lines.extend(
                        scenario_description_lines(task, model_time_units[task.model])
                    )
                    if task.metrics:
                        lines.append("    metrics:")
                        for metric in task.metrics:
                            expression = human_expression_label(metric.expression)
                            if metric.function:
                                expression = f"{metric.function}({expression})"
                            if metric.time is not None:
                                expression += (
                                    f" at {human_expression_label(metric.time)}"
                                )
                            name = quantity_label(
                                metric.name, metric.resolved_unit or metric.unit
                            )
                            lines.append(f"      {name} = {expression}")
                    if task.integration_options:
                        lines.append(
                            "    integration: " + ", ".join(task.integration_options)
                        )
                elif isinstance(task, EstimationTaskIR):
                    lines.append(
                        "    resolution: source-only "
                        "(dataset preparation and sampling not run)"
                    )
                    if task.sampler.name in {"nuts", "hmc", "random_hmc"}:
                        coordinate_text = "unconstrained parameter coordinates"
                    else:
                        coordinate_text = "native value/log-value proposal coordinates"
                    lines.append("    sampler coordinates: " + coordinate_text)
                    if task.hierarchical_spec is not None:
                        lines.append(
                            "    hierarchy coordinates: "
                            + _hierarchy_coordinate_summary(task)
                        )
                    data = task.data
                    for index, source in enumerate(data.sources, start=1):
                        time_label = quantity_label(
                            source.time_column, source.time_unit
                        )
                        lines.append(
                            f"    source {index}: {source.path}, time = {time_label}"
                        )
                        if source.observations:
                            observation_labels = []
                            for mapping in source.observations:
                                column = quantity_label(mapping.column, mapping.unit)
                                label = f"{mapping.output} <- {column}"
                                if mapping.likelihood is not None:
                                    resolved = task.likelihood_for(mapping)
                                    label += (
                                        " (likelihood = "
                                        f"{resolved.error_model.kind.value})"
                                    )
                                observation_labels.append(label)
                            lines.append(
                                "      observations: " + ", ".join(observation_labels)
                            )
                        if source.level_mappings:
                            lines.append(
                                "      groups: "
                                + ", ".join(
                                    f"{mapping.level} <- {mapping.column}"
                                    for mapping in source.level_mappings
                                )
                            )
                    if task.priors:
                        lines.append(
                            "    priors: "
                            + ", ".join(
                                f"{prior.parameter} ~ {prior.distribution}"
                                + (
                                    "("
                                    + ", ".join(
                                        f"{name} = {human_expression_label(value)}"
                                        for name, value in prior.named_arguments.items()
                                    )
                                    + ")"
                                    if prior.named_arguments
                                    else ""
                                )
                                for prior in task.priors
                            )
                        )
                    if task.covariates:
                        lines.append(
                            "    covariates: "
                            + ", ".join(
                                f"{covariate.parameter} <- {covariate.column}"
                                if covariate.column is not None
                                else covariate.parameter
                                for covariate in task.covariates
                            )
                        )
                    if task.latent_parameters:
                        lines.append(
                            "    latent parameters: "
                            + ", ".join(
                                quantity_label(parameter.name, parameter.unit)
                                for parameter in task.latent_parameters
                            )
                        )
                    if task.hierarchical_spec is not None:
                        lines.append("    hierarchy:")
                        for hier_param in task.hierarchical_spec.parameters:
                            spine = " -> ".join(hier_param.spine)
                            levels = ", ".join(
                                f"{level.level} ~ {level.distribution}"
                                for level in hier_param.levels
                            )
                            suffix = f" ({levels})" if levels else ""
                            lines.append(
                                f"      {hier_param.parameter}: {spine}{suffix}"
                            )
                    lines.append(f"    sampler: {task.sampler.name}")
                    if task.sampler.options:
                        lines.append(
                            "    sampler options: "
                            + ", ".join(
                                f"{name} = {human_expression_label(value)}"
                                for name, value in task.sampler.options.items()
                            )
                        )
                    if task.integration is None:
                        resolved_integration = task_integration_solver_options(
                            task,
                            next(
                                model
                                for model in program.models
                                if model.name == task.model
                            ),
                        )
                        solver = (
                            "scipy"
                            if isinstance(resolved_integration, ScipySolverOptions)
                            else "lsoda"
                        )
                        method = getattr(resolved_integration, "method", None)
                        rtol = getattr(resolved_integration, "rtol", None)
                        atol = getattr(resolved_integration, "atol", None)
                        if isinstance(resolved_integration, NativeNutsSolverOptions):
                            lines.append(
                                "    integration: default (lsoda, "
                                f"rtol={format_number(resolved_integration.rtol)}, "
                                f"atol={resolved_integration.atol}, "
                                "sensitivity_linear_solver="
                                f"{resolved_integration.sensitivity_linear_solver}, "
                                "sensitivity_rtol="
                                f"{resolved_integration.sensitivity_rtol}, "
                                "sensitivity_atol="
                                f"{resolved_integration.sensitivity_atol})"
                            )
                        else:
                            lines.append(
                                "    integration: default "
                                f"({solver}, method={method}, "
                                f"rtol={format_number(rtol)}, atol={atol})"
                                if method and rtol is not None and atol is not None
                                else f"    integration: default ({solver})"
                            )
                    else:
                        integration_options = ", ".join(
                            f"{name} = {human_expression_label(value)}"
                            for name, value in task.integration.options.items()
                        )
                        suffix = (
                            f", {integration_options}" if integration_options else ""
                        )
                        lines.append(
                            f"    integration: {task.integration.backend}{suffix}"
                        )
                    resolved_likelihood = task.likelihood
                    if resolved_likelihood.error_model.kind.value != "normal":
                        likelihood = resolved_likelihood.error_model.kind.value
                        if resolved_likelihood.error_model.trials_column is not None:
                            likelihood += (
                                " (trials = "
                                f"{resolved_likelihood.error_model.trials_column})"
                            )
                        lines.append(f"    likelihood: {likelihood}")
                    else:
                        lines.append("    likelihood: normal (default)")
                    if resolved_likelihood.noise is None:
                        lines.append("    noise: inferred (default policy)")
                    elif resolved_likelihood.noise.value is not None:
                        lines.append(
                            "    noise: fixed = "
                            f"{human_expression_label(resolved_likelihood.noise.value)}"
                        )
                    elif resolved_likelihood.noise.distribution is not None:
                        noise_distribution = resolved_likelihood.noise.distribution
                        if resolved_likelihood.noise.named_arguments:
                            noise_arguments = resolved_likelihood.noise.named_arguments
                            noise_distribution += (
                                "("
                                + ", ".join(
                                    f"{name} = {human_expression_label(value)}"
                                    for name, value in noise_arguments.items()
                                )
                                + ")"
                            )
                        lines.append(f"    noise: inferred from {noise_distribution}")
                    if resolved_likelihood.noise_proportional is not None:
                        proportional = resolved_likelihood.noise_proportional
                        if proportional.value is not None:
                            lines.append(
                                "    proportional noise: fixed = "
                                + human_expression_label(proportional.value)
                            )
                        elif proportional.distribution is not None:
                            proportional_distribution = proportional.distribution
                            if proportional.named_arguments:
                                proportional_arguments = proportional.named_arguments
                                proportional_items = proportional_arguments.items()
                                proportional_distribution += (
                                    "("
                                    + ", ".join(
                                        f"{name} = {human_expression_label(value)}"
                                        for name, value in proportional_items
                                    )
                                    + ")"
                                )
                            lines.append(
                                "    proportional noise: inferred from "
                                + proportional_distribution
                            )
    if prepared is not None:
        dataset = prepared.dataset
        lines.extend(("", "prepared estimation data:"))
        lines.append(
            "  resolution: prepared (data loaded; ODE solve and sampling not run)"
        )
        lines.append(
            f"  observations: {len(dataset.observed_outputs)} outputs, "
            f"{dataset.observations.shape[0]} rows"
        )
        lines.append("  outputs: " + ", ".join(dataset.observed_outputs))
        lines.append(
            "  time grid: "
            + ", ".join(format_number(float(value)) for value in dataset.unique_times)
        )
        if dataset.factors:
            lines.append(
                "  groups: "
                + ", ".join(
                    f"{factor.name}={factor.num_groups}" for factor in dataset.factors
                )
            )
        if dataset.noise_scales_by_output:
            lines.append(
                "  noise scales: "
                + ", ".join(
                    f"{name}={format_number(value)}"
                    for name, value in dataset.noise_scales_by_output.items()
                )
            )
        if prepared.native_numerics is not None:
            lines.append("  solver: native LSODA")
            lines.extend(
                f"  {line}" for line in prepared.native_numerics.summary_lines()
            )
        else:
            lines.append(
                f"  solver: {prepared.solver_options.method}, "
                f"rtol={format_number(prepared.solver_options.rtol)}, "
                f"atol={prepared.solver_options.atol}"
            )
    return "\n".join(lines)


def _render_diagnostics(
    diagnostics: Sequence[Diagnostic], source_texts: dict[str, str]
) -> str:
    """Diagnostics as human-readable text with source excerpts."""
    sources = {
        name: SourceFile(name, content) for name, content in source_texts.items()
    }
    messages = [diagnostic.render(sources=sources) for diagnostic in diagnostics]
    return "\n\n".join(messages) if messages else "No diagnostics."


def _list_analyses(args: argparse.Namespace) -> int:
    program, diagnostics = _load_analysis_program(args.source)
    if program is None:
        return _emit_payload(
            {"ok": False, "result": None, "diagnostics": _diagnostics_json(diagnostics)}
        )
    task_definitions = _task_definitions(program)
    if any(
        getattr(args, field) != default
        for field, default in _NAMED_RUN_FLAG_DEFAULTS.items()
        if field != "kind"
    ):
        diagnostics.append(
            Diagnostic(
                "CLI009",
                DiagnosticSeverity.ERROR,
                "execution override flags require a named task, without --list",
            )
        )
        return _emit_payload(
            {
                "ok": False,
                "result": None,
                "diagnostics": _diagnostics_json(diagnostics),
            }
        )
    tasks = [
        definition
        for definition in task_definitions
        if args.kind is None or definition["kind"] == args.kind
    ]
    return _emit_payload(
        {
            "ok": True,
            "tasks": [
                {
                    "kind": definition["kind"],
                    "name": definition["task"].name,
                    "model": definition["task"].model,
                    "metrics": len(getattr(definition["task"], "metrics", ())),
                    "plots": len(getattr(definition["task"], "plots", ())),
                    "export_formats": [
                        output_format.value
                        for output_format in getattr(
                            definition["task"], "export_formats", ()
                        )
                    ],
                }
                for definition in tasks
            ],
            "diagnostics": _diagnostics_json(diagnostics),
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
