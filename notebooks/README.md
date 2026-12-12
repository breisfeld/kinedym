# Interactive notebooks

These examples use [marimo](https://marimo.io) to run Kinedym calculations and
display the results in a browser. From the checkout root, start with

```bash
uv run --locked --extra notebooks marimo run notebooks/forward_simulation_dosing.py
```

Pick a dosing example and adjust the simulation horizon or the number of time
points. The table and plot update as you change the controls. To inspect or
modify the Python cells, open the same notebook in the editor.

```bash
uv run --locked --extra notebooks marimo edit notebooks/forward_simulation_dosing.py
```

For a pip installation, run `python -m pip install ".[notebooks]"` from the
checkout in your active virtual environment. Then run `marimo run` or
`marimo edit` directly. Keep this directory beside `examples/` so notebooks
can find their model files.

| Notebook | What to try |
| --- | --- |
| [Forward simulation and dosing](forward_simulation_dosing.py) | Compare single and repeated IV boluses, oral dosing, infusion, and PBPK trajectories. |
| [Analysis metrics and plots](analysis_metrics_and_plots.py) | Calculate peak, exposure, and half-life, then inspect model structure and trajectory plots. |
| [DSL example catalog](dsl_example_catalog.py) | Browse the DSL source, diagnostics, intermediate representation, generated SciPy code, and scenario outputs. |
| [Monte Carlo uncertainty](monte_carlo_uncertainty.py) | Vary an elimination rate and inspect the distribution of outputs and the prediction band. |
| [Sobol sensitivity analysis](sensitivity_analysis.py) | Compare first- and total-order sensitivity indices for a decay example. |
| [Flat Bayesian estimation](mcmc_backend_example.py) | Press **Run sampler** to fit an elimination rate with native NUTS and compare its prior and posterior. |
| [Hierarchical estimation](hierarchical_estimation.py) | Press **Run hierarchical NUTS** to fit synthetic study and individual effects and inspect shrinkage. |
| [Complex PBPK estimation](complex_pbpk_parameter_estimation.py) | Press **Run two-parameter estimation** to fit elimination and absorption and inspect the posterior predictions. |
| [Replicated Sobol uncertainty](replicated_sobol_uncertainty.py) | Compare multiple sensitivity budgets for a repeated-dose oral PK model. |
| [Morris confirmation](morris_confirmation_uncertainty.py) | Compare random and optimized screens against independent confirmation batches. |
| [Building sensitivity uncertainty](building_sensitivity_uncertainty.py) | Compare Sobol or Morris sensitivity for overheating, cooling energy, and comfort. |

The estimation notebooks generate their own synthetic observations. Native fits
may spend time compiling on the first run. The short runs illustrate the
workflow. Use the displayed qualification and diagnostics when interpreting
results. In the three advanced sensitivity notebooks, review the planned work
and press the run button after choosing settings. Larger budgets can take several
minutes. The [sensitivity tutorial guide](SENSITIVITY_UNCERTAINTY.md) explains the
models, interpretation, and how to save executed HTML reports.
