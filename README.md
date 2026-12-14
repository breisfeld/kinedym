# Kinedym

Kinedym is a Python framework for modeling, simulating, and fitting ordinary
differential equation (ODE) systems. It checks units and model definitions
before simulation, runs Monte Carlo and sensitivity analyses, and estimates
parameters with Bayesian models. Its examples cover general dynamical systems
as well as pharmacokinetic (PK) and physiologically based pharmacokinetic
(PBPK) models.

![Kinedym illustration showing modeling, simulation, and inference](images/package_image.jpeg)

Write a model once in the Kinedym language, then run it from the command line,
Python, or the desktop Workbench. Named tasks capture simulation times,
reported quantities, and analysis settings alongside the model equations.

## Install from source

Use **Python 3.13 or later**. The locked checkout selects Python 3.13 by default.
Run the following commands from a terminal with Git installed.

### With uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run

```bash
git clone https://github.com/breisfeld/kinedym.git
cd kinedym
uv sync --locked
uv run kinedym --help
```

The lockfile pins the runtime dependencies. Add the optional desktop and Excel
dependencies when you want them.

```bash
uv sync --locked --extra gui --extra xlsx
uv run --locked --extra gui --extra xlsx kinedym-workbench
```

Use `--extra gui` for Workbench and `--extra xlsx` for Excel workbook exports.
The core installation supports the CLI, Python API, and JSON and CSV workflows.

### With pip

From the cloned checkout, create and activate a virtual environment.

```bash
# Linux or macOS
python3.13 -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows PowerShell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install and check the package.

```bash
python -m pip install .
kinedym --help
```

Use `python -m pip install ".[gui,xlsx]"` for both optional features. With the
virtual environment active, omit `uv run` from the commands below, including
when launching `kinedym-workbench`.

## Simulate your first model

The [cooling example](examples/dsl/22_thermal_relaxation.kdym) models the
temperature difference between an object and its surroundings. You can use
the included file or save the following as `cooling.kdym` in the checkout.

```text
model Cooling {
  time_unit = [h]
  param cooling_rate [1/h] = 0.5
  state temperature_excess [K] = 10
  d(temperature_excess)/dt = -cooling_rate * temperature_excess
  output temperature_excess
}

scenario CoolingRun for Cooling {
  times = every 0.5 [h] until 6 [h]
  report temperature_excess
}
```

- `time_unit` sets the model clock and the time basis of each derivative.
- `param` defines a value you can change between runs or estimate from data.
- `state` gives an evolving quantity its initial value and unit.
- `d(temperature_excess)/dt` specifies how quickly the state changes.
- `output` exposes a quantity for reporting. The scenario selects report times
  and quantities.

Check the declarations and units, list the named tasks, preview the run plan,
and then simulate.

```bash
uv run kinedym check cooling.kdym
uv run kinedym run cooling.kdym --list
uv run kinedym run cooling.kdym CoolingRun --dry-run
uv run kinedym run cooling.kdym CoolingRun
```

Use `examples/dsl/22_thermal_relaxation.kdym` in place of `cooling.kdym` to
run the included copy. The dry run shows the solver and report grid. The run
prints JSON with times and named outputs under `trajectory`. The temperature
difference starts at 10 K and reaches about 3.679 K after two hours. Try changing
`cooling_rate` to `0.25` to see a slower response.

Use `uv run kinedym format cooling.kdym --write` to format the model in place.
For named calculations, add a `let` declaration. Kinedym infers the units of
an expression such as `amount / volume` from its inputs.

## Run the same scenario from Python

Save this script as `plot_cooling.py` in the checkout and run
`uv run python plot_cooling.py`. It loads the checked model, executes the named
scenario on its declared grid, and saves the plot as `cooling.png`.

```python
from pathlib import Path

import matplotlib.pyplot as plt

from kinedym import TrajectoryResult, load_model

source = Path("examples/dsl/22_thermal_relaxation.kdym")
model = load_model(path=source)
result = model.task("CoolingRun", kind="scenario").run()
assert isinstance(result, TrajectoryResult)

times = result.solution.times
temperature = result.outputs["temperature_excess"]
fig, ax = plt.subplots()
ax.plot(times, temperature)
ax.set(xlabel="Time (h)", ylabel="Temperature difference (K)")
fig.savefig("cooling.png", dpi=150, bbox_inches="tight")
```

To supply a grid from Python, call
`model.simulate(until="6 h", every="30 min")`. See the
[Python guide](docs/developer/compiler_api.md#load-and-run-a-model) for loading
model text, supplying unit-aware overrides, and binding datasets.

## Use Workbench

Launch with `uv run --locked --extra gui kinedym-workbench`.

1. On Home, choose **Start with a decay model** to open a ready-to-run model.
   To use the cooling example, choose **More start options → Open Model
   File…** and select the included `.kdym` file.
2. Select **Run** in the toolbar. If prompted, save the Study to a new
   `.kstudy` directory. For a temporary Study, use **Keep as Study…** when you
   are ready to save it.
3. Expand the completed Run and open **Results** to inspect the plot and
   numerical table. Edit the model or the scenario, then run it again to
   compare the outputs.
4. Choose **Open Example Library…** to open an editable copy of a worked
   Study with completed Runs. Use **Study → Export Study Archive…** to share
   a Study as a `.kstudy.zip` archive.

A Study is a directory that stores model revisions, datasets, run settings, and
results. Keep the directory together when moving it, or use the verified
archive. See the [Workbench guide](docs/gui/workbench.md) and
[Study CLI](docs/gui/study-cli.md).

## Try an analysis

Use `kinedym run <model.kdym> --list` to find the names declared in a model
file. Add `--dry-run` to a named task to inspect its plan before execution.
Run these examples from the checkout root.

### PK simulation and metrics

```bash
uv run kinedym run examples/dsl/07_repeated_iv_bolus.kdym Default
uv run kinedym run examples/dsl/13_flow_limited_pbpk.kdym Default
uv run kinedym run examples/dsl/18_analysis_decay.kdym DecayAnalysis --metrics-only --output-stem out/decay
```

The first two runs show scheduled doses and tissue exchange. The third computes
peak, exposure (area under the curve), and terminal half-life for an exponential
decay. The model's `export` block selects JSON and CSV metric outputs.

### Monte Carlo and sensitivity analysis

```bash
uv run kinedym run examples/dsl/use/montecarlo.kdym Uncertainty
uv run kinedym run examples/dsl/use/morris.kdym Screening
uv run kinedym run examples/dsl/use/sensitivity.kdym Drivers
```

The three tasks share the same decay model through a relative `use` statement.
The Monte Carlo task draws possible elimination rates and computes the amount
remaining after six hours. The Morris task screens inputs for influence. The
Sobol task estimates how input variation contributes to variation in the same
output metric. Keep the `models/` directory beside the tasks when copying them.

### Bayesian parameter estimation

```bash
uv run kinedym run examples/estimation/flat_decay.kdym Fit --dry-run
uv run kinedym run examples/estimation/flat_decay.kdym Fit
```

The [flat decay model](examples/estimation/flat_decay.kdym) fits an elimination
rate to [synthetic observations](examples/estimation/decay_data.csv). Its
`data` block names the time and observation columns and their units. The
`priors` and `likelihood` blocks specify a positive lognormal prior and normal
observation error. The task runs two NUTS chains and returns posterior summaries
and diagnostics. Allow time for Zig to compile the native LSODA target on the
first run. Keep the CSV at the path declared by the model.

For grouped observations, see the
[hierarchical decay example](examples/estimation/hierarchical_decay.kdym).
It models study and individual variation and binds body weight as a covariate.
The short random-walk run demonstrates how to set up and inspect a grouped fit.
Use advisory health policy to obtain its output and inspect the diagnostic
status, which is unqualified at this budget.

```bash
uv run kinedym run examples/estimation/hierarchical_decay.kdym CovariateFit --health-policy advisory
```

See the [sampler guide](docs/sampler_selection.md) for choosing a solver and
sampler. Use the diagnostics and posterior predictive checks to assess your own
fit.

### Save a result bundle

```bash
uv run kinedym run examples/dsl/22_thermal_relaxation.kdym CoolingRun --bundle out/cooling.kresult.zip
```

A result bundle captures the source, inputs, effective settings, results, and
environment metadata. Workbench Studies also keep run history, saved views, and
related analyses. Check the contents of a bundle or Study before sharing it if
its models or observations contain private data.

## Explore the notebooks

The interactive notebooks run Kinedym in a browser. Start with the dosing
example and adjust the regimen, simulation horizon, or report grid to see the
plot and table update.

```bash
uv run --locked --extra notebooks marimo run notebooks/forward_simulation_dosing.py
```

Use `marimo edit` in place of `marimo run` to inspect and change the Python
cells. If you installed with pip, add the extra with
`python -m pip install ".[notebooks]"` and run `marimo run` directly in the same
environment.

The [notebook catalog](notebooks/README.md) covers simulation, metrics,
Monte Carlo, Bayesian fitting, and sensitivity analysis. Use the buttons in
the fitting and advanced sensitivity notebooks to start their calculations.
The [sensitivity tutorial guide](notebooks/SENSITIVITY_UNCERTAINTY.md) also
shows how to export executed HTML reports.

## Find your way around

| I want to… | Start here |
| --- | --- |
| Browse runnable ODE, PK, and analysis models | [Example catalog](examples/README.md) |
| Learn model syntax, units, events, and task declarations | [Language reference](docs/language/structured_block_syntax.md) |
| See CLI options and output formats | [CLI reference](docs/developer/cli.md) |
| Load models, bind inputs, and run tasks from Python | [Python guide](docs/developer/compiler_api.md) |
| Choose an inference sampler and integration backend | [Sampler guide](docs/sampler_selection.md) |
| Import a GNU MCSim model and simulation input | [MCSim import guide](docs/developer/mcsim_import.md) |

## Troubleshooting

- **The shell cannot find `kinedym`.** Run `uv run kinedym --help` from the
  checkout, or activate the environment where you ran `python -m pip install .`.
- **A model fails validation.** Run `uv run kinedym check path/to/model.kdym`
  and use the diagnostic's source location. Check model and state units,
  derivative dimensions, and output names.
- **An analysis cannot find its input data.** Keep relative imports and CSV
  files in the layout shown by the example. In Workbench, use **Review task
  inputs** to bind the required dataset snapshots.
- **A solver or sampler is unavailable.** Run
  `uv run kinedym describe --capabilities` to inspect the installation. The
  standard simulation backend uses SciPy. Native LSODA and gradient-based
  estimation need Zig, supplied by the `ziglang` dependency on Linux, macOS, and
  Windows. Check the [backend guide](docs/developer/analysis_backends.md) for
  supported combinations.
- **Workbench fails to import PySide6.** Install the `gui` extra and launch
  using that same environment.

Report issues on [GitHub](https://github.com/breisfeld/kinedym/issues). Include
the command, operating system, Python version, diagnostic output, and a small
model that reproduces the problem if you can share it.

## Licensing

Kinedym’s original software is distributed under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Commercial licensing is
available by separate agreement.

Kinedym’s original documentation, including this README and the guides under
`docs/`, is distributed under the
[Creative Commons Attribution-NonCommercial 4.0 International License](docs/LICENSE)
(CC BY-NC 4.0), except where otherwise indicated.

### Third-party notices

The source distribution carries the
[liblsoda license](src/kinedym/_vendor/liblsoda/LICENSE) and the
[PyMC notice](src/kinedym/licenses/PyMC-LICENSE). The Workbench example library
includes [GNU MCSim cases](docs/gui/example-library.md), including translations
and adaptations, under the [GNU MCSim license](src/kinedym/licenses/GNU-MCSim-COPYING).
