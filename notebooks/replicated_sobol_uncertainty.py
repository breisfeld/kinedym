"""Repeated-dose oral PK: replicated Sobol uncertainty and computational budgets."""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo
    from sensitivity_uncertainty_support import (
        SobolRun,
        Tutorial,
        csv_data,
        evidence_data,
        load_tutorial,
        parameter_rows,
        plot_parameter_checks,
        plot_pk_context,
        plot_scrambles,
        plot_sobol_intervals,
        plot_sobol_precision,
        run_sobol,
        scramble_rows,
        sobol_cost_rows,
        sobol_rows,
        sobol_tasks,
        top_sobol_parameters,
        work_rows,
    )

    from kinedym.ir import SensitivityTaskIR


@app.cell
def _() -> None:
    mo.md(r"""
    # Which PK parameters drive peak, exposure and pre-dose concentration?

    A **two-compartment oral PK model** receives 250 mg every 12 hours,
    four times. Absorption, bioavailability, distribution and renal/hepatic
    clearance vary. We analyze **Cmax over 48 h**, **AUC over 48 h**, and
    **plasma concentration at 48 h**, immediately before the next scheduled dose.
    This is a transient four-dose course, not an assertion of steady state.

    The parameter ranges are illustrative adult PK assumptions, not a fitted
    drug/population model. Independent uniforms define the question being asked;
    these are not posterior distributions. Replace them with justified ranges
    before applying this workflow to a particular drug.

    Here, **uncertainty means finite-design uncertainty in sensitivity indices**,
    conditional on that model, its input distributions and numerical settings.
    It is distinct from uncertainty about a patient's predicted concentration.
    """)


@app.cell
def _() -> tuple[
    mo.ui.slider,
    mo.ui.slider,
    mo.ui.slider,
    mo.ui.slider,
    mo.ui.number,
    mo.ui.run_button,
]:
    base = mo.ui.slider(2, 5, step=1, value=3, label="Base exponent (N = 2^value)")
    replicates = mo.ui.slider(4, 16, step=4, value=4, label="Scrambles R")
    workers = mo.ui.slider(1, 4, step=1, value=1, label="Workers")
    renal = mo.ui.slider(
        0.3, 1.0, step=0.7, value=1.0, label="Renal clearance multiplier (0.3 or 1.0)"
    )
    seed = mo.ui.number(0, 1_000_000, step=1, value=0, label="Root seed")
    run = mo.ui.run_button(label="Run the three budget comparisons")
    mo.vstack([mo.hstack([base, replicates, workers, renal, seed]), run])
    return base, replicates, workers, renal, seed, run


@app.cell
def _(
    base: mo.ui.slider,
    replicates: mo.ui.slider,
    workers: mo.ui.slider,
    renal: mo.ui.slider,
    seed: mo.ui.number,
) -> tuple[Tutorial, tuple[SensitivityTaskIR, ...]]:
    if seed.value is None:
        raise ValueError("Choose a seed, including zero")
    tutorial = load_tutorial("sobol", float(renal.value))
    tasks = sobol_tasks(
        tutorial,
        2 ** int(base.value),
        int(replicates.value),
        int(workers.value),
        int(seed.value),
    )
    mo.vstack(
        [
            mo.md("## Assumptions and planned work"),
            mo.ui.table(parameter_rows(tutorial), selection=None),
            mo.md(
                f"Fixed renal multiplier: **{renal.value:g}**. "
                "Only renal clearance is scaled; this is not a complete "
                "kidney-disease model."
            ),
            mo.ui.table(sobol_cost_rows(tasks), selection=None),
            mo.md(
                "The three runs compare (N,R), (4N,R), and (N,2R). "
                "All three execute when Run is pressed. These are model rows, not"
                " a wall-time "
                "promise: peak-metric grid refinement adds ODE solves. Actual "
                "work is recorded below. "
                "Larger settings can take several minutes."
            ),
            mo.accordion(
                {
                    "Analysis DSL (controls above are explicit overrides)": mo.md(
                        f"```text\n{tutorial.source}\n```"
                    )
                }
            ),
        ]
    )
    return tutorial, tasks


@app.cell
def _(tutorial: Tutorial) -> None:
    mo.vstack(
        [
            mo.md(
                "## Understand the regimen before interpreting sensitivity\n"
                "Lines use Kinedym's ODE solver. Dots use an independent "
                "matrix-exponential "
                "solution of the same linear compartment model, including each "
                "oral depot dose. "
                "The lower renal-clearance scenario changes accumulation and exposure."
            ),
            plot_pk_context(tutorial),
        ]
    )


@app.cell
def _(
    tutorial: Tutorial,
    tasks: tuple[SensitivityTaskIR, ...],
    run: mo.ui.run_button,
) -> tuple[tuple[SobolRun, ...]]:
    mo.stop(
        not run.value and mo.cli_args().get("execute") is not True,
        mo.md(
            "Press **Run the three budget comparisons** to calculate the "
            "tables and plots."
        ),
    )
    sobol_runs = run_sobol(tutorial, tasks)
    return (sobol_runs,)


@app.cell
def _(tutorial: Tutorial, sobol_runs: tuple[SobolRun, ...]) -> None:
    mo.vstack(
        [
            mo.md(
                "## Sensitivity estimates and pointwise intervals\n"
                "First order measures a parameter's direct variance contribution."
                " Total order "
                "includes its interactions. The table contains estimates, "
                "standard errors and "
                "95% Student-t bounds across independent complete scrambles. "
                "Bounds are not "
                "clipped to [0,1]; out-of-range estimates are useful warnings "
                "about finite designs."
            ),
            mo.ui.table(sobol_rows(sobol_runs), selection=None),
            mo.hstack(
                [
                    mo.download(
                        csv_data(sobol_rows(sobol_runs)),
                        filename="pk-sobol-summary.csv",
                    ),
                    mo.download(
                        evidence_data(tutorial, sobol_runs),
                        filename="pk-sobol-evidence.json",
                    ),
                ]
            ),
            mo.ui.tabs(
                {
                    "First / total order": plot_sobol_intervals(sobol_runs[1]),
                    "Individual scrambles": plot_scrambles(sobol_runs[1]),
                    "Precision versus cost": plot_sobol_precision(sobol_runs),
                }
            ),
            mo.md(
                "The index and scramble figures use the **larger-base** run. "
                "Intervals quantify uncertainty in the mean index, not the spread of "
                "individual scramble estimates. Increasing R estimates "
                "between-scramble "
                "variation better; increasing N addresses finite-base effects "
                "separately."
            ),
        ]
    )


@app.cell
def _(sobol_runs: tuple[SobolRun, ...]) -> None:
    mo.vstack(
        [
            mo.md("## Raw scramble estimates and measured work"),
            mo.ui.table(scramble_rows(sobol_runs[1]), selection=None),
            mo.download(
                csv_data(scramble_rows(sobol_runs[1])),
                filename="pk-sobol-scrambles.csv",
            ),
            mo.ui.table(work_rows(sobol_runs), selection=None),
            mo.md(
                "One seed and three budgets illustrate stability; they do not measure "
                "coverage. The runs deliberately reuse stream identities, so "
                "their errors "
                "are not independent. The defaults are demonstration budgets, not a "
                "recommended final sample size."
            ),
        ]
    )


@app.cell
def _(tutorial: Tutorial, sobol_runs: tuple[SobolRun, ...]) -> None:
    mo.vstack(
        [
            mo.md(
                "## Follow up the largest estimated AUC drivers\n"
                "These are directional one-at-a-time checks at the declared bounds; "
                "they explain concentration-curve changes and complement the "
                "global analysis. "
                "Selecting the top three here does not qualify a ranking."
            ),
            plot_parameter_checks(
                tutorial, top_sobol_parameters(sobol_runs[1], "auc48")
            ),
            mo.md(
                "## Questions to investigate\n"
                "1. Does renal impairment change the relative importance of "
                "hepatic clearance?\n"
                "2. Do early peaks and pre-dose concentrations identify different"
                " distribution/absorption drivers?\n"
                "3. Which estimates change with N even when more scrambles narrow"
                " their intervals?\n\n"
                "**Scientific limits:** pointwise intervals are approximate, not "
                "simultaneous "
                "or rank intervals, and do not bound finite-base bias or "
                "ODE/peak-grid error. "
                "The peak grid uses relative tolerance 0.002 and absolute "
                "tolerance 1e-8. "
                "Repeat with tighter numerical settings before attributing small "
                "changes to "
                "sampling. General coverage for this seven-input PK application "
                "is unqualified.\n\n"
                "[SALib's Sobol definitions](https://salib.readthedocs.io/en/stab"
                "le/api/SALib.analyze.html#module-SALib.analyze.sobol) "
                "provide background; these new intervals use Kinedym's "
                "between-scramble engine, "
                "rather than SALib's legacy bootstrap."
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
