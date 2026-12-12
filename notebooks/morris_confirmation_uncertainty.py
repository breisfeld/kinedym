"""Repeated-dose oral PK: random/optimized screens and independent confirmation."""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo
    from sensitivity_uncertainty_support import (
        MorrisRun,
        Tutorial,
        csv_data,
        evidence_data,
        load_tutorial,
        morris_cost_rows,
        morris_rows,
        morris_tasks,
        parameter_rows,
        plot_morris_batches,
        plot_morris_intervals,
        plot_morris_precision,
        plot_parameter_checks,
        plot_pk_context,
        run_morris,
        top_morris_parameters,
        work_rows,
    )

    from kinedym.ir import SensitivityTaskIR


@app.cell
def _() -> None:
    mo.md(r"""
    # Can we trust this particular Morris PK screen?

    The same four-dose oral, two-compartment model has seven uncertain inputs.
    Compare **eight random screening trajectories** with **eight trajectories
    selected from sixteen candidates** by local geometry optimization. The
    number of solved screening rows is equal. Candidate generation is extra
    geometric work; discarded candidates are not claimed as solved ODE rows.

    Both screens receive separate **unselected random confirmation batches**.
    The population target is the **finite-grid mean absolute elementary effect**
    for each PK endpoint, under the declared independent uniform bounds.
    This is not a continuous derivative or patient predictive interval.

    Parameter ranges are illustrative assumptions for a reusable PK workflow,
    not a calibrated drug/population model. Four doses are not assumed to have
    reached steady state. The renal multiplier scales only the renal clearance term.
    """)


@app.cell
def _() -> tuple[
    mo.ui.slider,
    mo.ui.slider,
    mo.ui.checkbox,
    mo.ui.slider,
    mo.ui.number,
    mo.ui.run_button,
]:
    batches = mo.ui.slider(4, 32, step=4, value=8, label="Confirmation batches B")
    trajectories = mo.ui.slider(
        2, 8, step=2, value=4, label="Random trajectories per batch C"
    )
    six_levels = mo.ui.checkbox(
        value=False, label="Use six grid levels instead of four"
    )
    renal = mo.ui.slider(
        0.3, 1.0, step=0.7, value=1.0, label="Renal clearance multiplier"
    )
    seed = mo.ui.number(0, 1_000_000, step=1, value=0, label="Root seed")
    run = mo.ui.run_button(label="Compare random and optimized screens")
    mo.vstack([mo.hstack([batches, trajectories, six_levels, renal, seed]), run])
    return batches, trajectories, six_levels, renal, seed, run


@app.cell
def _(
    batches: mo.ui.slider,
    trajectories: mo.ui.slider,
    six_levels: mo.ui.checkbox,
    renal: mo.ui.slider,
    seed: mo.ui.number,
) -> tuple[Tutorial, tuple[tuple[str, SensitivityTaskIR], ...]]:
    if seed.value is None:
        raise ValueError("Choose a seed, including zero")
    tutorial = load_tutorial("morris", float(renal.value))
    cases = morris_tasks(
        tutorial,
        int(batches.value),
        int(trajectories.value),
        6 if six_levels.value else 4,
        int(seed.value),
    )
    mo.vstack(
        [
            mo.md("## Parameter assumptions and honest costs"),
            mo.ui.table(parameter_rows(tutorial), selection=None),
            mo.ui.table(morris_cost_rows(cases), selection=None),
            mo.md(
                "Both screens run at B and 2B batches: **four complete executions**. "
                "Model rows exclude extra ODE solves needed for peak-grid convergence. "
                "Larger settings can take several minutes. The controls "
                "explicitly override "
                "the example task's confirmation budgets."
            ),
            mo.accordion({"Analysis DSL": mo.md(f"```text\n{tutorial.source}\n```")}),
            plot_pk_context(tutorial),
        ]
    )
    return tutorial, cases


@app.cell
def _(
    tutorial: Tutorial,
    cases: tuple[tuple[str, SensitivityTaskIR], ...],
    run: mo.ui.run_button,
) -> tuple[tuple[MorrisRun, ...]]:
    mo.stop(
        not run.value and mo.cli_args().get("execute") is not True,
        mo.md("Press **Compare random and optimized screens** to run."),
    )
    morris_runs = run_morris(tutorial, cases)
    return (morris_runs,)


@app.cell
def _(tutorial: Tutorial, morris_runs: tuple[MorrisRun, ...]) -> None:
    mo.vstack(
        [
            mo.md(
                "## Three distinct quantities\n"
                "| Quantity | Point | Interval |\n|---|---|---|\n"
                "| Observed screen | s | No population interval attached to s |\n"
                "| Finite-grid population effect | z | Between-batch Student-t "
                "[L,U] |\n"
                "| Error of this observed screen | s-z | Translated [s-U,s-L] |\n\n"
                "All intervals are approximate **95% pointwise** intervals. A positive "
                "screen error means that screen overstates the population effect. "
                "This conditional error is not expected optimization bias."
            ),
            mo.ui.table(morris_rows(morris_runs), selection=None),
            mo.hstack(
                [
                    mo.download(
                        csv_data(morris_rows(morris_runs)),
                        filename="pk-morris-summary.csv",
                    ),
                    mo.download(
                        evidence_data(tutorial, morris_runs),
                        filename="pk-morris-evidence.json",
                    ),
                ]
            ),
            mo.ui.tabs(
                {
                    "Screen, population and conditional error": plot_morris_intervals(
                        morris_runs
                    ),
                    "Individual confirmation batches": plot_morris_batches(
                        morris_runs[-1]
                    ),
                    "Precision versus cost": plot_morris_precision(morris_runs),
                }
            ),
            mo.md(
                "The interval figure uses the larger batch budget. Crosses are "
                "observed "
                "screens; circles/bars are population estimates and their intervals. "
                "The bottom panels translate these intervals to the error of each"
                " screen. "
                "An interval crossing zero does not prove equivalence or a stable"
                " ranking."
            ),
        ]
    )


@app.cell
def _(tutorial: Tutorial, morris_runs: tuple[MorrisRun, ...]) -> None:
    mo.vstack(
        [
            mo.md(
                "## Inspect drivers and computational work\n"
                "The same root seed and separate confirmation namespace "
                "deliberately give "
                "both screen types identical confirmation trajectories. "
                "Consequently z and "
                "its interval coincide at the same budget. This isolates screen "
                "selection "
                "without pretending they are two independent population "
                "estimates. B and "
                "2B also share a batch prefix."
            ),
            mo.ui.table(work_rows(morris_runs), selection=None),
            plot_parameter_checks(
                tutorial, top_morris_parameters(morris_runs[-1], "trough48")
            ),
            mo.md(
                "The follow-up curves vary the three largest estimated **pre-dose "
                "population effects** at their bounds, holding other inputs nominal. "
                "They recover direction and timing, which absolute Morris effects"
                " omit. "
                "This selection is exploratory, not a qualified ranking.\n\n"
                "## Questions to investigate\n"
                "1. Does optimizing trajectory geometry improve this observed "
                "screen's errors?\n"
                "2. Do AUC, peak and pre-dose endpoints prioritize different "
                "measurements?\n"
                "3. Does the conclusion persist at six levels, more batches and "
                "new seeds?\n\n"
                "**Scientific limits:** general coverage for this seven-input ODE"
                " application "
                "is unqualified. Existing bounded research does not qualify these"
                " budgets. "
                "Intervals are not simultaneous or rank intervals and do not "
                "include solver "
                "or peak-grid error (grid rtol 0.002, atol 1e-8). Zero observed spread "
                "does not establish exactness. Changing grid levels changes the "
                "target.\n\n"
                "[SALib's Morris definitions](https://salib.readthedocs.io/en/sta"
                "ble/api/SALib.analyze.html#module-SALib.analyze.morris) "
                "explain classic mu-star and sigma. Sigma describes elementary-effect "
                "variation, not the SE of z. These confirmation intervals use "
                "Kinedym's "
                "independent batches, not a bootstrap of an optimized screen."
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
