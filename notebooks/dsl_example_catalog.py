import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        import pathlib as _pathlib
        from collections.abc import Mapping as _Mapping
        from types import ModuleType as _ModuleType

        import numpy as _np

        from kinedym import Diagnostic as _Diagnostic
        from kinedym.analysis_metrics import (
            AnalysisMetricResult as _AnalysisMetricResult,
        )
        from kinedym.backends import ScipySolution as _ScipySolution
        from kinedym.ir import ModelIR as _ModelIR
        from kinedym.ir import ProgramIR as _ProgramIR


@app.cell
def _() -> "tuple[_ModuleType, _ModuleType, _ModuleType]":
    import json
    import pathlib

    import marimo as mo

    return (
        json,
        mo,
        pathlib,
    )


@app.cell
def _(mo: "_ModuleType", pathlib: "_ModuleType") -> tuple[marimo.ui.dropdown]:
    _repository_root = pathlib.Path(__file__).resolve().parents[1]
    _example_root = _repository_root / "examples" / "dsl"
    _names = sorted(
        path.relative_to(_example_root).as_posix()
        for path in _example_root.rglob("*.kdym")
    )
    example = mo.ui.dropdown(
        options=_names,
        value=_names[0],
        label="Example",
    )
    mo.vstack(
        [
            mo.md("# DSL Example Catalog"),
            mo.md(
                "Browse checked DSL examples, their IR, generated SciPy module, "
                "simulation output, and analysis metrics."
            ),
            example,
        ]
    )
    return (example,)


@app.cell
def _(
    example: marimo.ui.dropdown,
    pathlib: "_ModuleType",
) -> "tuple[list[_Diagnostic], _ProgramIR | None, _pathlib.Path, str]":
    from kinedym.compiler import compile_source
    from kinedym.source import SourceFile

    _repository_root = pathlib.Path(__file__).resolve().parents[1]
    source_path = _repository_root / "examples" / "dsl" / example.value
    source_text = source_path.read_text(encoding="utf-8")
    built = compile_source(SourceFile(str(source_path), source_text))
    program = built.value if built.ok else None
    diagnostics = list(built.diagnostics)
    return diagnostics, program, source_path, source_text


@app.cell
def _(mo: "_ModuleType", source_path: "_pathlib.Path", source_text: str) -> None:
    mo.vstack(
        [
            mo.md(f"## {source_path.name}"),
            mo.md("### DSL"),
            mo.md(f"```text\n{source_text}\n```"),
        ]
    )
    return


@app.cell
def _(diagnostics: "list[_Diagnostic]", mo: "_ModuleType") -> None:
    if diagnostics:
        diagnostic_text = "\n".join(diagnostic.render() for diagnostic in diagnostics)
        _display = mo.callout(mo.md(f"```text\n{diagnostic_text}\n```"), kind="warn")
    else:
        _display = mo.md("No diagnostics.")
    _display  # noqa: B018
    return


@app.cell
def _(
    json: "_ModuleType", mo: "_ModuleType", program: "_ProgramIR | None"
) -> "tuple[_ModelIR | None]":
    from kinedym.backends import generate_project as _generate_project

    model = program.models[0] if program is not None and program.models else None
    generated_project = _generate_project(model) if model is not None else None
    ir_json = json.dumps(program.to_json(), indent=2) if program is not None else "{}"
    generated_code = (
        generated_project.files[0].content
        if generated_project is not None and generated_project.files
        else ""
    )
    mo.vstack(
        [
            mo.md("### IR"),
            mo.md(f"```json\n{ir_json}\n```"),
            mo.md("### Generated SciPy Module"),
            mo.md(f"```python\n{generated_code}\n```"),
        ]
    )
    return (model,)


@app.cell
def _(
    model: "_ModelIR | None", program: "_ProgramIR | None", source_path: "_pathlib.Path"
) -> tuple[
    "_Mapping[str, _np.ndarray]",
    "_ScipySolution | None",
    tuple["_AnalysisMetricResult", ...],
]:
    from kinedym import AnalysisTaskResult, TrajectoryResult, load_model

    _analysis = None
    _trajectory: TrajectoryResult | None = None
    if model is not None and program is not None:
        _loaded = load_model(path=source_path, name=model.name)
        _task = next((task for task in _loaded.tasks if task.kind == "scenario"), None)
        _analysis = (
            _loaded.task(_task.name, kind="scenario").run()
            if _task is not None
            else None
        )
        if isinstance(_analysis, TrajectoryResult):
            _trajectory = _analysis
    outputs = _trajectory.outputs if _trajectory is not None else {}
    solution = _trajectory.solution if _trajectory is not None else None
    metrics = (
        _analysis.metrics
        if isinstance(_analysis, AnalysisTaskResult | TrajectoryResult)
        else ()
    )
    return outputs, solution, metrics


@app.cell
def _(
    mo: "_ModuleType",
    model: "_ModelIR | None",
    outputs: "_Mapping[str, _np.ndarray]",
    solution: "_ScipySolution | None",
) -> None:
    if model is None or solution is None:
        _display = mo.md("No simulation result.")
    else:
        rows = []
        for index, time in enumerate(solution.times):
            row = {f"time [{model.time_unit}]": float(time)}
            for name, values in outputs.items():
                row[name] = float(values[index])
            rows.append(row)
        _display = mo.vstack([mo.md("### Simulation Results"), mo.ui.table(rows)])
    _display  # noqa: B018
    return


@app.cell
def _(
    mo: "_ModuleType",
    model: "_ModelIR | None",
    outputs: "_Mapping[str, _np.ndarray]",
    solution: "_ScipySolution | None",
) -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.analysis_metrics import TimeSeries as _TimeSeries
    from kinedym.visualization import plot_time_series as _plot_time_series

    if model is None or solution is None or not outputs:
        _display = mo.md("")
    elif not _optional_package_available("matplotlib"):
        _display = mo.callout(
            "Install the optional matplotlib package to display plots.",
            kind="warn",
        )
    else:
        series = [
            _TimeSeries(name=name, times=solution.times, values=values)
            for name, values in outputs.items()
        ]
        axis = _plot_time_series(series, time_unit=model.time_unit)
        _display = mo.vstack([mo.md("### Plot"), axis.figure])
    _display  # noqa: B018
    return


@app.cell
def _(
    metrics: "tuple[_AnalysisMetricResult, ...]",
    mo: "_ModuleType",
) -> None:
    mo.stop(not metrics)
    mo.vstack(
        [
            mo.md("### Analysis Metrics"),
            mo.ui.table(
                [
                    {"metric": metric.name, "value": metric.value, "unit": metric.unit}
                    for metric in metrics
                ]
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
