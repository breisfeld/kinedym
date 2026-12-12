import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from types import ModuleType as _ModuleType

        from kinedym import (
            LoadedModel as _LoadedModel,
        )
        from kinedym import (
            TrajectoryResult as _TrajectoryResult,
        )


@app.cell
def _() -> "tuple[_ModuleType]":
    import marimo as mo

    return (mo,)


@app.cell
def _(mo: "_ModuleType") -> tuple[marimo.ui.dropdown]:
    example = mo.ui.dropdown(
        options={
            "Analysis: exponential decay": "18_analysis_decay.kdym",
            "PBPK: flow-limited": "13_flow_limited_pbpk.kdym",
            "PBPK: diffusion-limited": "14_diffusion_limited_pbpk.kdym",
            "PBPK: full-feature": "20_full_feature_pbpk.kdym",
        },
        value="Analysis: exponential decay",
        label="Example",
    )
    mo.vstack(
        [
            mo.md("# Analysis Metrics, Model Structure & Plots"),
            mo.md(
                "Run the declared decay scenario to evaluate Cmax, Tmax, AUC, "
                "elimination rate, and half-life on its report grid. Open a "
                "PBPK example to inspect its compartments, state amounts, "
                "and concentration trajectories."
            ),
            example,
        ]
    )
    return (example,)


@app.cell
def _(example: marimo.ui.dropdown) -> "tuple[_LoadedModel, _TrajectoryResult]":
    from pathlib import Path

    from kinedym import TrajectoryResult, load_model

    root = Path(__file__).resolve().parents[1]
    loaded = load_model(path=root / "examples" / "dsl" / example.value)
    task = "DecayAnalysis" if example.value == "18_analysis_decay.kdym" else "Default"
    result = loaded.task(task, kind="scenario").run()
    assert isinstance(result, TrajectoryResult)
    return loaded, result


@app.cell
def _(loaded: "_LoadedModel", mo: "_ModuleType") -> None:
    model = loaded.model
    parameters = [{"parameter": parameter.name} for parameter in model.parameters]
    compartments = [
        {"compartment": compartment.name} for compartment in model.compartments
    ]
    states = [{"state": state.name, "unit": state.unit} for state in model.states]
    tables = [mo.vstack([mo.md("### Parameters"), mo.ui.table(parameters)])]
    if compartments:
        tables.append(mo.vstack([mo.md("### Compartments"), mo.ui.table(compartments)]))
    tables.append(mo.vstack([mo.md("### States"), mo.ui.table(states)]))
    mo.vstack([mo.md(f"## Model structure · {model.name}"), mo.hstack(tables)])
    return


@app.cell
def _(mo: "_ModuleType", result: "_TrajectoryResult") -> None:
    mo.stop(not result.metrics)
    mo.vstack(
        [
            mo.md("## Analysis metrics"),
            mo.ui.table(
                [
                    {"metric": metric.name, "value": metric.value, "unit": metric.unit}
                    for metric in result.metrics
                ]
            ),
        ]
    )
    return


@app.cell
def _(loaded: "_LoadedModel", mo: "_ModuleType", result: "_TrajectoryResult") -> None:
    from kinedym.analysis import optional_package_available
    from kinedym.analysis_metrics import TimeSeries
    from kinedym.visualization import plot_facet_time_series, plot_time_series

    mo.stop(
        not optional_package_available("matplotlib"),
        mo.callout("Install Matplotlib to display plots.", kind="warn"),
    )
    series = [
        TimeSeries(name=name, times=result.solution.times, values=values)
        for name, values in result.outputs.items()
    ]
    overlay = plot_time_series(series, time_unit=loaded.time_unit)
    figure, _ = plot_facet_time_series(series, columns=2, time_unit=loaded.time_unit)
    mo.vstack(
        [mo.md("## Overlay"), overlay.figure, mo.md("## Faceted trajectories"), figure]
    )
    return


if __name__ == "__main__":
    app.run()
