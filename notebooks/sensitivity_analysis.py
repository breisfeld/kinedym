import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from pathlib import Path as _Path
        from types import ModuleType as _ModuleType


@app.cell
def _() -> "tuple[_ModuleType, _Path]":
    from pathlib import Path

    import marimo as mo

    source_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "dsl"
        / "19_sensitivity_decay.kdym"
    )
    return mo, source_path


@app.cell
def _(mo: "_ModuleType", source_path: "_Path") -> tuple[marimo.ui.run_button]:
    run = mo.ui.run_button(label="Run Sobol analysis")
    _text = source_path.read_text(encoding="utf-8")
    mo.vstack(
        [
            mo.md("# Global Sensitivity Analysis (Sobol)"),
            mo.md(
                "The `design sobol` block in `19_sensitivity_decay.kdym` sets "
                "the sampling budget. The named analysis evaluates how the "
                "elimination rate affects the remaining amount at 24 hours."
            ),
            mo.md(f"```text\n{_text}\n```"),
            run,
        ]
    )
    return (run,)


@app.cell
def _(mo: "_ModuleType", run: marimo.ui.run_button, source_path: "_Path") -> None:
    from kinedym import SensitivityAnalysisResult, load_model
    from kinedym.analysis import optional_package_available
    from kinedym.visualization import plot_sensitivity_indices

    mo.stop(not run.value, mo.md("Press **Run Sobol analysis** to execute."))
    result = (
        load_model(path=source_path).task("DecaySensitivity", kind="sensitivity").run()
    )
    assert isinstance(result, SensitivityAnalysisResult)

    def _round_index(value: float | None) -> float | None:
        return None if value is None else round(value, 4)

    rows = [
        {
            "metric": metric_name,
            "parameter": parameter,
            "first_order": _round_index(indices.first_order[parameter]),
            "first_order_conf": _round_index(indices.first_order_confidence[parameter]),
            "total_order": _round_index(indices.total_order[parameter]),
            "total_order_conf": _round_index(indices.total_order_confidence[parameter]),
        }
        for metric_name, indices in result.metrics.items()
        for parameter in result.parameter_names
    ]
    mo.vstack(
        [
            mo.md(f"## Sobol indices over {result.sample_count} evaluations"),
            mo.ui.table(rows),
            mo.md(
                "First-order measures a parameter's direct contribution to output "
                "variance. Total-order also includes its interactions."
            ),
            (
                plot_sensitivity_indices(result)[0]
                if optional_package_available("matplotlib")
                else mo.callout("Install matplotlib to plot the indices.", kind="warn")
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
