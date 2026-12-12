import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from types import ModuleType as _ModuleType

        from kinedym import MonteCarloResult as _MonteCarloResult


@app.cell
def _() -> "tuple[_ModuleType, _ModuleType]":
    import marimo as mo
    import numpy as np

    return mo, np


@app.cell
def _(
    mo: "_ModuleType",
) -> tuple[marimo.ui.slider, marimo.ui.slider, marimo.ui.slider, marimo.ui.number]:
    samples = mo.ui.slider(200, 5000, value=1000, step=200, label="Samples")
    k_mean = mo.ui.slider(0.05, 0.5, value=0.2, step=0.01, label="k mean [1/h]")
    k_sd = mo.ui.slider(0.005, 0.1, value=0.02, step=0.005, label="k sd [1/h]")
    seed = mo.ui.number(0, 999999, value=12345, label="Seed")
    mo.vstack(
        [
            mo.md("# Monte Carlo Uncertainty Propagation"),
            mo.md(
                "Propagate a Normal prior on the elimination rate `k` through the "
                "exponential-decay model and summarize the resulting exposure "
                "distribution."
            ),
            mo.hstack([samples, k_mean, k_sd, seed]),
        ]
    )
    return k_mean, k_sd, samples, seed


@app.cell
def _(
    k_mean: marimo.ui.slider,
    k_sd: marimo.ui.slider,
    samples: marimo.ui.slider,
    seed: marimo.ui.number,
) -> "tuple[_MonteCarloResult]":
    from kinedym.analysis import (
        run_exponential_decay_monte_carlo as _run_exponential_decay_monte_carlo,
    )

    assert seed.value is not None
    result = _run_exponential_decay_monte_carlo(
        samples=int(samples.value),
        seed=int(seed.value),
        k_mean=float(k_mean.value),
        k_sd=float(k_sd.value),
        time=12.0,
    )
    return (result,)


@app.cell
def _(mo: "_ModuleType", result: "_MonteCarloResult") -> None:
    mo.vstack(
        [
            mo.md("## Metric Summary"),
            mo.ui.table(result.table().records(formatted=True)),
            mo.md(f"Reproducible seed: `{result.seed}`."),
        ]
    )
    return


@app.cell
def _(mo: "_ModuleType", np: "_ModuleType", result: "_MonteCarloResult") -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.visualization import (
        plot_monte_carlo_metrics as _plot_monte_carlo_metrics,
    )

    if not _optional_package_available("matplotlib"):
        _plot = mo.callout(
            "Install the optional matplotlib package to display histograms.",
            kind="warn",
        )
    else:
        figure, _axes = _plot_monte_carlo_metrics(
            result, metrics=["final_amount"], parameters=["k"], bins=30
        )
        _plot = mo.vstack([mo.md("## Sample Distributions"), figure])
    _plot  # noqa: B018
    return


@app.cell
def _(
    k_mean: marimo.ui.slider,
    k_sd: marimo.ui.slider,
    mo: "_ModuleType",
    np: "_ModuleType",
    samples: marimo.ui.slider,
    seed: marimo.ui.number,
) -> None:
    from kinedym.analysis import (
        optional_package_available as _optional_package_available,
    )
    from kinedym.visualization import (
        plot_monte_carlo_interval as _plot_monte_carlo_interval,
    )

    if not _optional_package_available("matplotlib"):
        _display = mo.md("")
    else:
        assert seed.value is not None
        rng = np.random.default_rng(int(seed.value) + 1)
        k_draws = rng.normal(float(k_mean.value), float(k_sd.value), int(samples.value))
        times = np.linspace(0.0, 24.0, 121)
        trajectories = 100.0 * np.exp(-k_draws[:, None] * times[None, :])
        axis = _plot_monte_carlo_interval(times, trajectories, label="amount")
        axis.set_title("90% prediction band")
        axis.set_ylabel("amount [mg]")
        _display = mo.vstack([mo.md("## Trajectory Envelope"), axis.figure])
    _display  # noqa: B018
    return


if __name__ == "__main__":
    app.run()
