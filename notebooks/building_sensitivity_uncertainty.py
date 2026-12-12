"""Building retrofit decisions: sensitivity uncertainty in thermal management."""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")

with app.setup:
    import marimo as mo
    from sensitivity_uncertainty_support import (
        BUILDING_TITLES,
        MorrisRun,
        SobolRun,
        Tutorial,
        csv_data,
        evidence_data,
        load_tutorial,
        morris_cost_rows,
        morris_rows,
        morris_tasks,
        parameter_rows,
        plot_building_context,
        plot_morris_batches,
        plot_morris_intervals,
        plot_morris_precision,
        plot_parameter_checks,
        plot_scrambles,
        plot_sobol_intervals,
        plot_sobol_precision,
        run_morris,
        run_sobol,
        sobol_cost_rows,
        sobol_rows,
        sobol_tasks,
        top_morris_parameters,
        top_sobol_parameters,
        work_rows,
    )

    from kinedym.ir import SensitivityTaskIR


@app.cell
def _() -> None:
    mo.md(r"""
    # What should we measure before planning a building retrofit?

    A two-node thermal network represents an occupied space with fast effective
    thermal mass and slower building fabric. Outdoor temperature cycles from
    25 to 35 C over three days. Solar gain, internal gains, heat exchange and a
    **capacity-limited proportional cooling controller** determine indoor temperature.

    Seven uncertain engineering quantities describe conductance, thermal storage,
    solar gains and cooling capacity. The endpoints answer different questions:

    - **Peak excess above 26 C [K]:** worst thermal condition; negative means the
      threshold was never reached.
    - **Delivered cooling energy [kWh]:** thermal energy removed over 72 hours.
      Converting this to electricity requires an additional efficiency/COP model.
    - **Comfort exceedance [K*h]:** integrated positive temperature excess above
      26 C, combining duration and severity.

    The nominal 24 C setpoint does not guarantee comfort when cooling saturates.
    Shading is a fixed intervention; the other inputs retain the same independent
    uniform uncertainty ranges. These illustrative ranges are not a calibrated
    building, climate, occupancy or regulatory-compliance model. The thermal
    capacities aggregate construction and contents, not just air heat capacity.
    """)


@app.cell
def _() -> tuple[
    mo.ui.checkbox, mo.ui.slider, mo.ui.slider, mo.ui.number, mo.ui.run_button
]:
    use_morris = mo.ui.checkbox(
        value=mo.cli_args().get("method") == "morris",
        label="Use Morris confirmation instead of replicated Sobol",
    )
    shading = mo.ui.slider(0.5, 1.0, step=0.5, value=1.0, label="Solar gain multiplier")
    budget = mo.ui.slider(
        2, 4, step=1, value=3, label="Budget exponent (N or B = 2^value)"
    )
    seed = mo.ui.number(0, 1_000_000, step=1, value=0, label="Root seed")
    run = mo.ui.run_button(label="Run the building sensitivity comparison")
    mo.vstack([mo.hstack([use_morris, shading, budget, seed]), run])
    return use_morris, shading, budget, seed, run


@app.cell
def _(
    use_morris: mo.ui.checkbox,
    shading: mo.ui.slider,
    budget: mo.ui.slider,
    seed: mo.ui.number,
) -> tuple[
    Tutorial, tuple[SensitivityTaskIR, ...], tuple[tuple[str, SensitivityTaskIR], ...]
]:
    if seed.value is None:
        raise ValueError("Choose a seed, including zero")
    tutorial = load_tutorial(
        "morris" if use_morris.value else "sobol",
        float(shading.value),
        domain="building",
    )
    tasks = (
        ()
        if use_morris.value
        else sobol_tasks(tutorial, 2 ** int(budget.value), 4, 1, int(seed.value))
    )
    cases = (
        morris_tasks(tutorial, 2 ** int(budget.value), 4, 4, int(seed.value))
        if use_morris.value
        else ()
    )
    mo.vstack(
        [
            mo.md("## What is assumed and what will run?"),
            mo.ui.table(parameter_rows(tutorial), selection=None),
            mo.ui.table(
                morris_cost_rows(cases) if cases else sobol_cost_rows(tasks),
                selection=None,
            ),
            mo.md(
                "Sobol executes (N,4), (4N,4), (N,8). Morris executes random and "
                "locally optimized eight-trajectory screens at B and 2B batches, "
                "four random trajectories per confirmation batch. All listed "
                "cases run. "
                "Peak-grid refinement adds ODE solves; actual work is recorded. "
                "These defaults illustrate uncertainty; increase budgets before "
                "making decisions."
            ),
            mo.accordion(
                {
                    "Analysis DSL (the controls override its budgets)": mo.md(
                        f"```text\n{tutorial.source}\n```"
                    )
                }
            ),
            plot_building_context(tutorial),
        ]
    )
    return tutorial, tasks, cases


@app.cell
def _(
    tutorial: Tutorial,
    tasks: tuple[SensitivityTaskIR, ...],
    cases: tuple[tuple[str, SensitivityTaskIR], ...],
    run: mo.ui.run_button,
) -> tuple[tuple[SobolRun, ...], tuple[MorrisRun, ...]]:
    mo.stop(
        not run.value and mo.cli_args().get("execute") is not True,
        mo.md(
            "Press **Run the building sensitivity comparison** to calculate results."
        ),
    )
    sobol_runs = run_sobol(tutorial, tasks) if tasks else ()
    morris_runs = run_morris(tutorial, cases) if cases else ()
    return sobol_runs, morris_runs


@app.cell
def _(
    tutorial: Tutorial,
    sobol_runs: tuple[SobolRun, ...],
    morris_runs: tuple[MorrisRun, ...],
) -> None:
    if sobol_runs:
        rows = sobol_rows(sobol_runs)
        figures = mo.ui.tabs(
            {
                "First / total order": plot_sobol_intervals(
                    sobol_runs[1], BUILDING_TITLES
                ),
                "Scramble variation": plot_scrambles(sobol_runs[1], BUILDING_TITLES),
                "Precision / cost": plot_sobol_precision(sobol_runs, BUILDING_TITLES),
            }
        )
        checks = plot_parameter_checks(
            tutorial, top_sobol_parameters(sobol_runs[1], "energy72"), domain="building"
        )
        work = work_rows(sobol_runs)
        evidence = evidence_data(tutorial, sobol_runs)
    else:
        rows = morris_rows(morris_runs)
        figures = mo.ui.tabs(
            {
                "Observed screen / population / error": plot_morris_intervals(
                    morris_runs, BUILDING_TITLES
                ),
                "Confirmation batches": plot_morris_batches(
                    morris_runs[-1], BUILDING_TITLES
                ),
                "Precision / cost": plot_morris_precision(morris_runs, BUILDING_TITLES),
            }
        )
        checks = plot_parameter_checks(
            tutorial,
            top_morris_parameters(morris_runs[-1], "energy72"),
            domain="building",
        )
        work = work_rows(morris_runs)
        evidence = evidence_data(tutorial, morris_runs)
    mo.vstack(
        [
            mo.md("## Estimates, uncertainty and raw numerical evidence"),
            mo.ui.table(rows, selection=None),
            mo.hstack(
                [
                    mo.download(
                        csv_data(rows), filename="building-sensitivity-summary.csv"
                    ),
                    mo.download(
                        evidence, filename="building-sensitivity-evidence.json"
                    ),
                ]
            ),
            figures,
            mo.md(
                "**Sobol:** dots/bars are means and approximate 95% pointwise "
                "between-scramble intervals. Individual scramble scatter is not the "
                "interval for that mean. N and R address different finite-design "
                "effects.\n\n"
                "**Morris:** crosses mark the observed screen s; population "
                "estimates z "
                "and intervals [L,U] come from independent random confirmation. "
                "The error of this screen is s-z with interval [s-U,s-L]. Random and "
                "optimized screens intentionally share confirmation streams; "
                "their population "
                "intervals coincide at equal budgets. This is not expected "
                "optimization bias."
            ),
            mo.ui.table(work, selection=None),
            mo.md(
                "## Directional checks for the largest estimated cooling-energy "
                "drivers\n"
                "Vary one selected parameter at a time within its declared bounds. "
                "These curves explain physical effects, not a qualified "
                "importance ranking."
            ),
            checks,
        ]
    )


@app.cell
def _() -> None:
    mo.md(r"""
    ## Turn the analysis into an engineering investigation

    1. Compare the energy, peak and discomfort drivers. Cooling capacity may affect
       comfort and energy differently once its limit is reached.
    2. Re-run with 50% solar gain. Does shading change which uncertain envelope or
       capacity measurements matter? Compare exported CSV files at equal budgets/seeds.
    3. Increase base size separately from replicate count, or increase confirmation
       batches at fixed grid. Repeat across new root seeds before trusting stability.
    4. Refine time-grid/solver settings and validate the thermal network against
       measured temperatures and equipment behavior before using it for retrofit design.

    Uncertainty here is **finite-design uncertainty in sensitivity**, conditional on
    the declared model and independent inputs. It is not a weather prediction band,
    an electricity-cost forecast or a regulatory comfort guarantee. No analytic true
    sensitivity indices are asserted for this nonlinear, controller-limited example.

    General coverage is unqualified. Intervals do not bound Sobol finite-base bias,
    solver error or peak-grid error, and are neither simultaneous nor rank intervals.
    The peak grid uses rtol 0.002 and atol 1e-8. Zero observed spread is not evidence
    of exactness. Changing Morris grid levels changes the finite-grid estimand.

    The smooth-time, event-free building uses the explicit prepared numeric RHS
    option; the dosed PK notebooks use the standard event-aware SciPy solve path.
    Effective model/task settings, numerical options, raw results and measured work
    are retained in the JSON download. The controller is continuous but has kinks
    at zero and full cooling; its behavior still requires numerical convergence checks.
    """)


if __name__ == "__main__":
    app.run()
