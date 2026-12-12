import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")

with app.setup:
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from types import ModuleType as _ModuleType


@app.cell
def _() -> "tuple[_ModuleType]":
    import marimo as mo

    return (mo,)


@app.cell
def _(
    mo: "_ModuleType",
) -> tuple[marimo.ui.slider, marimo.ui.run_button, marimo.ui.slider]:
    draws = mo.ui.slider(50, 500, value=100, step=50, label="Draws")
    tune = mo.ui.slider(50, 500, value=100, step=50, label="Tune")
    run = mo.ui.run_button(label="Run sampler")
    mo.vstack(
        [
            mo.md("# MCMC Backend Example"),
            mo.md(
                "Estimate the decay rate from synthetic observations with a named "
                "DSL fit using native NUTS and LSODA sensitivities."
            ),
            mo.hstack([draws, tune, run]),
        ]
    )
    return draws, run, tune


@app.cell
def _(draws: marimo.ui.slider, mo: "_ModuleType", tune: marimo.ui.slider) -> tuple[str]:
    source = f"""\
model Decay {{
  param k [1/h] = 0.2
  state amount [mg] = 100
  d(amount)/dt = -k * amount
  output amount
}}

estimation DecayFit for Decay {{
  data {{
    source "observations.csv" {{
      time = "time_h" [h]
      observe amount = "amount_mg" [mg]
    }}
  }}
  priors {{ k ~ lognormal(gm = 0.2 [1/h], sdlog = 0.5) }}
  likelihood {{ noise = 0.5 [mg] }}
  integration = lsoda(rtol = 1e-9, atol = 1e-12)
  sampler = nuts(chains = 2, draws = {int(draws.value)},
                 tune = {int(tune.value)}, seed = 2)
}}
"""
    mo.md(f"```text\n{source}\n```")
    return (source,)


@app.cell
def _(mo: "_ModuleType", run: marimo.ui.run_button, source: str) -> None:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from kinedym import load_model
    from kinedym.analysis import (
        generate_exponential_decay_dataset,
        optional_package_available,
    )
    from kinedym.visualization import plot_prior_posterior

    mo.stop(not run.value, mo.md("Press **Run sampler** to fit the named task."))
    dataset = generate_exponential_decay_dataset(seed=1, sigma=0.5)
    with TemporaryDirectory(prefix="kinedym-decay-fit-") as temporary:
        root = Path(temporary)
        rows = [
            f"{time},{value}"
            for time, value in zip(dataset.times, dataset.observations, strict=True)
        ]
        (root / "observations.csv").write_text(
            "time_h,amount_mg\n" + "\n".join(rows) + "\n", encoding="utf-8"
        )
        result = (
            load_model(text=source, base_dir=root)
            .task("DecayFit", kind="estimation")
            .run()
        )
    (posterior,) = result.population
    summary = mo.ui.table(
        [
            {
                "parameter": posterior.parameter,
                "posterior_mean": posterior.posterior_mean,
                "credible_interval_low": posterior.credible_interval[0],
                "credible_interval_high": posterior.credible_interval[1],
                "true_value": dataset.true_k,
                "r_hat": result.r_hat.get(posterior.parameter),
                "bulk_ess": result.ess.get(posterior.parameter),
                "divergences": result.divergences,
            }
        ]
    )
    plot = (
        plot_prior_posterior(
            posterior.samples.tolist(),
            ("lognormal", {"gm": 0.2, "sdlog": 0.5}),
            name="k [1/h]",
        ).figure
        if optional_package_available("matplotlib")
        else mo.callout("Install matplotlib to show the prior update.", kind="warn")
    )
    mo.vstack(
        [
            mo.md(f"**Completed · {result.inference_qualification.label}**"),
            summary,
            mo.md("## Prior to posterior"),
            plot,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
