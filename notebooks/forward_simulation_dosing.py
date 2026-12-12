import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from types import ModuleType as _ModuleType

        from kinedym import (
            Diagnostic as _Diagnostic,
        )
        from kinedym import (
            LoadedModel as _LoadedModel,
        )
        from kinedym import (
            TrajectoryResult as _TrajectoryResult,
        )


@app.cell
def _() -> "tuple[_ModuleType, _ModuleType]":
    import pathlib

    import marimo as mo

    return mo, pathlib


@app.cell
def _(
    mo: "_ModuleType", pathlib: "_ModuleType"
) -> tuple[marimo.ui.dropdown, marimo.ui.slider, marimo.ui.slider]:
    _repository_root = pathlib.Path(__file__).resolve().parents[1]
    dosing_examples = {
        "IV bolus (one-compartment)": "06_one_compartment_iv.kdym",
        "Repeated IV bolus": "07_repeated_iv_bolus.kdym",
        "Repeated oral (two-compartment)": "08_repeated_oral_two_compartment.kdym",
        "Constant-rate infusion": "09_constant_rate_infusion.kdym",
        "First-order absorption": "10_first_order_absorption.kdym",
        "Flow-limited PBPK bolus": "13_flow_limited_pbpk.kdym",
    }
    example = mo.ui.dropdown(
        options=dosing_examples,
        value="Repeated IV bolus",
        label="Dosing example",
    )
    horizon = mo.ui.slider(6.0, 96.0, value=72.0, step=6.0, label="Horizon [h]")
    points = mo.ui.slider(50, 600, value=300, step=50, label="Time points")
    mo.vstack(
        [
            mo.md("# Forward Simulation & Dosing"),
            mo.md(
                "Compare IV boluses, repeated doses, infusion pulses, and "
                "first-order oral absorption. The oral models show each "
                "depot state and its release balance in the source."
            ),
            mo.hstack([example, horizon, points]),
        ]
    )
    return example, horizon, points


@app.cell
def _(
    example: marimo.ui.dropdown, pathlib: "_ModuleType"
) -> "tuple[list[_Diagnostic], _LoadedModel | None, str]":
    from kinedym import ModelError, load_model

    _repository_root = pathlib.Path(__file__).resolve().parents[1]
    source_path = _repository_root / "examples" / "dsl" / example.value
    source_text = source_path.read_text(encoding="utf-8")
    try:
        _loaded = load_model(path=source_path)
    except ModelError as _error:
        diagnostics = list(_error.diagnostics)
        loaded = None
    else:
        diagnostics = list(_loaded.diagnostics)
        loaded = _loaded
    return diagnostics, loaded, source_text


@app.cell
def _(diagnostics: "list[_Diagnostic]", mo: "_ModuleType", source_text: str) -> None:
    if diagnostics:
        rendered = "\n".join(diagnostic.render() for diagnostic in diagnostics)
        _status = mo.callout(mo.md(f"```text\n{rendered}\n```"), kind="warn")
    else:
        _status = mo.callout("Model checks clean.", kind="success")
    mo.vstack(
        [
            mo.md("## Source"),
            mo.md(f"```text\n{source_text}\n```"),
            _status,
        ]
    )
    return


@app.cell
def _(
    horizon: marimo.ui.slider,
    loaded: "_LoadedModel | None",
    points: marimo.ui.slider,
) -> "tuple[_TrajectoryResult | None]":
    import numpy as np

    trajectory = (
        None
        if loaded is None
        else loaded.simulate(
            times=np.linspace(0, float(horizon.value), int(points.value)).tolist()
        )
    )
    return (trajectory,)


@app.cell
def _(
    mo: "_ModuleType",
    trajectory: "_TrajectoryResult | None",
) -> None:
    from kinedym.presentation import format_number as _format_number

    if trajectory is None or not trajectory.outputs:
        _table = mo.md("No simulation output for this model.")
    else:
        _data = trajectory.table()
        _table = mo.vstack(
            [
                mo.md("## Simulation Output"),
                mo.ui.table(
                    _data.records(),
                    format_mapping={
                        _data.columns[0].label: _format_number,
                        "value": _format_number,
                    },
                    page_size=15,
                ),
            ]
        )
    _table  # noqa: B018
    return


@app.cell
def _(
    mo: "_ModuleType",
    trajectory: "_TrajectoryResult | None",
) -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.analysis_metrics import TimeSeries as _TimeSeries
    from kinedym.presentation import quantity_label as _quantity_label
    from kinedym.visualization import plot_time_series as _plot_time_series

    if trajectory is None or not trajectory.outputs:
        _plot = mo.md("")
    elif not _optional_package_available("matplotlib"):
        _plot = mo.callout(
            "Install the optional matplotlib package to display the plot.",
            kind="warn",
        )
    else:
        _figures = []
        for _unit in dict.fromkeys(trajectory.units.values()):
            _series = [
                _TimeSeries(name, trajectory.solution.times, values)
                for name, values in trajectory.outputs.items()
                if trajectory.units[name] == _unit
            ]
            _axis = _plot_time_series(
                _series,
                time_unit=trajectory.time_unit,
                value_label=_quantity_label("Value", _unit),
                title=", ".join(_item.name for _item in _series),
            )
            _figures.append(_axis.figure)
        _plot = mo.vstack([mo.md("## Trajectories"), *_figures])
    _plot  # noqa: B018
    return


if __name__ == "__main__":
    app.run()
