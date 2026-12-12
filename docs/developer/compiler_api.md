# Compiler API

The CLI, Workbench, and Python entry points share the compiler and
analysis APIs.

## Source Locations

`SourceFile`, `SourcePosition`, and `SourceSpan` preserve where model elements
came from in DSL source. Every parser, checker, and IR object should carry spans
when the object originated from user source.

## Diagnostics

Diagnostics are structured data, not only terminal text. A diagnostic has:

- `code`
- `severity`
- `message`
- optional `source_span`
- optional `suggested_fixes`
- optional `related_locations`

Diagnostics can be rendered as text or serialized to JSON.

## Result Wrappers

Compiler stages return result wrappers:

- `ParseResult`
- `CheckResult`
- `BuildResult`
- `ImportResult`

Each result carries an optional value and zero or more diagnostics.

## Load and run a model

```python
from kinedym import load_model

model = load_model(path="examples/dsl/22_thermal_relaxation.kdym")
trajectory = model.task("CoolingRun", kind="scenario").run()

forward = load_model(path="examples/dsl/use/montecarlo.kdym")
uncertainty = forward.task("Uncertainty", kind="montecarlo").run()
```

Use `load_model(path=...)` to read a UTF-8 source file or
`load_model(text=..., base_dir=...)` to compile text in memory. Relative
imports and analysis data paths resolve from the file's directory or the
supplied base directory. Pass `name=` when the program contains several
models. If loading, compilation, or model selection fails, `ModelError`
contains structured `diagnostics` and prints their source locations.

Use `simulate()` for a direct trajectory and `model.task(...).run()` for a named analysis.
Simulation returns a `TrajectoryResult` with the solution arrays, named
outputs, and resolved preflight. Supply an end time with an optional
reporting interval or a sample count, or provide an explicit list of sample
times. An end time alone gives 101 evenly spaced points. An interval grid includes both zero
and the end time, with a shorter final interval when needed. Explicit times
are sorted and deduplicated, with zero included.

Use `model.prepare_simulation(until="2 h", points=25)` to inspect a direct
run. The prepared object's `inputs` include the grid and solver settings.
Its `run()` evaluates those inputs. Supply `ScipySolverOptions` or
`NativeValueSolverOptions` from `kinedym.backends.solver_options` to select
the integration backend explicitly.

Use `trajectory.time_unit` and `trajectory.units` to interpret the native arrays.
`trajectory.table()` gives one row per time and reported output, with columns
`time`, `name`, `value`, and `unit`. The time column records its unit in the
schema. A known dimensionless quantity uses `unitless`, and an unresolved
unit is represented by `None`. The table retains the numerical precision of
the arrays and can be serialized with `to_json()`. Use `to_pandas()` when pandas
is installed. The DataFrame's `attrs["units"]` stores units that apply to an
entire column. `trajectory.metric_table()` exposes scalar metrics when the
scenario declares them. A scenario that returns only metrics exposes them
through its `table()` method.

Numbers use model units. You can also supply `ParameterQuantity(value, unit)`
or a string with a number and a unit separated by whitespace. Use
`simulate(parameters=...)` for one simulation or `with_parameters(...)` for an
independent model with reusable overrides. Named scenario overrides take
precedence over the bound model defaults. Ensemble and estimation tasks accept
`data_root` to look for data in another directory.

```python
from kinedym import load_model

model = load_model(path="examples/dsl/01_exponential_decay.kdym")
trajectory = model.simulate(until="2 h", every="15 min", parameters={"k": "0.01 1/min"})
bound = model.with_parameters({"k": "0.01 1/min"})
scenario = bound.task("Default", kind="scenario").run()
```

### Discover and prepare named tasks

`model.tasks` lists the checked tasks for the selected model. Each task has a
`name` and a `kind`. Specify the kind in `model.task(name, kind=...)` to select
between tasks that share a name and to get a statically typed handle. An
unambiguous name also works without a kind. A Monte Carlo task returns a
`MonteCarloResult` and an estimation task returns a `HierarchicalEstimateResult`.
Use `result.table()` for the result's primary table. Monte Carlo and ensemble
results return metric summaries and also offer `table("metrics")` and
`table("parameters")` for values by member. Sensitivity tables expose indices
and confidence intervals. Use `table("interactions")` for ordinary Sobol pairs
or `table("scrambles")` for estimates by independent Sobol scramble.
Estimation tables contain posterior summaries. The original arrays remain
available with their full member, scramble, chain, and draw coordinates.

Use `prepare()` on any named task to inspect the resolved inputs before running.
Forward tasks accept typed `solver_options` and `metric_options` overrides.
Scenario tasks also accept `metrics_only=True` to return their scalar metric table.
For clearance metrics, pass an explicit dose such as `dose="100 mg"` or
`dose=ParameterQuantity(100, "mg")`. Prepared inputs show the dose and
consuming metrics. Its unit and the integrated output's units determine the
clearance unit. Choose the dose appropriate to the metric window, including
when the model declares multiple dose events.
For sensitivity, `prepared.inputs` includes the sampler seed, evaluated row count,
metric grid, and result shape. Replicated Sobol accepts a `workers` execution
option on `prepare()` and `run()`. Prepared inputs expose the requested and
effective counts in `sobol_workers`. Monte Carlo
accepts `samples` and `seed` overrides. Estimation accepts `chains`, `draws`,
`tune`, `max_draws`, and `seed`. A prepared run records the effective budgets,
solver settings, and any captured dataset bindings. `run(overrides=...)`
prepares and runs the same task in one call. Overrides apply to that run. Its
preflight shows the effective Monte Carlo sample count and identifies explicit
Monte Carlo seeds and estimation sampler overrides as run options.

```python
from kinedym import load_model

model = load_model(path="examples/dsl/use/montecarlo.kdym")
prepared = model.task("Uncertainty", kind="montecarlo").prepare(
    overrides={"samples": 2000, "seed": 7},
)
print(prepared.inputs.member_count, prepared.inputs.seed)
result = prepared.run()
```

Model declarations can be written directly in the model body.

```text
model Decay {
  time_unit = [h]
  param k [1/h] = 0.2
  state amount [mg] = 100
  d(amount)/dt = -k * amount
  output remaining = amount
}

scenario Baseline for Decay {
  times = [h](0, 30 [min], 1, 6)
  report remaining
  report amount { times = every 1 [h] until 4 [h] }
}
```

`let` defines a named expression. A declared unit fixes the numeric scale
and is checked against the initializer or expression. A named scenario
provides a shared `times` list, per-output schedules, or both. Reports can
select named model outputs or model expressions. The trajectory uses one
sorted, merged grid that includes time zero. The preflight records each
output's requested schedule in model time units.

Declare a compartment in the model body to expose its volume and, when it
has an amount state, its calculated concentration.

```text
model Clearance {
  time_unit = [h]
  param CL [L/h] = 5
  compartment central { volume [L] = 10 }
  state central.amount [mg] = 100
  d(central.amount)/dt = -CL * central.conc
  output concentration = central.conc
}
```

Use `kinedym describe path/to/model.kdym --text` to see the generated
`central.conc` equation alongside the state balance.

A model-level event uses `at` for a scheduled action or `condition` for a
continuous root. Use `add`, `set`, and `multiply` to name state operations.
With scheduled value rows, `event.value` supplies the value from each row.
Use a named rate in the balance for a continuous input.

```text
event dose {
  at = (0 [h] -> 50 [mg], 6 [h] -> 50 [mg])
  add central.amount = event.value
}
```

Sensitivity tasks accept `design sobol { base_samples = 8 }` or
`design morris { trajectories = 8 }`. Sobol accepts `scrambles`, `second_order`,
and `seed`. Morris accepts `levels`, `optimal_trajectories`,
`local_optimization`, and `seed`. The paired Morris confirmation budget stays
in the existing task settings.

Declare each observation file with `source` inside the estimation task's `data`
block. Specify the units of its time and observation columns and bind group
identifiers with `id`.

```text
source "observations.csv" {
  time = "time_min" [min]
  observe amount = "amount_mg" [mg]
  id individual = "subject"
}
```

Declare `integration` and `sampler` directly in the estimation task. The compiler
validates options for the chosen solver and sampler.

```text
integration = lsoda(rtol = 1e-9, atol = 1e-12)
sampler = nuts(chains = 2, draws = 1000, tune = 1000, seed = 42)
```

Use `load_model(path=...).task("Baseline", kind="scenario").run()` to execute a scenario with reports.
It returns a `TrajectoryResult` containing the trajectory, its named outputs,
its preflight, and any declared metrics. For a direct trajectory of all model
outputs, use `simulate(until=24, every=0.1)` for evenly spaced samples or
`simulate(times=[0.5, 2, 24])` for specific times. Both forms include the initial
sample at zero. Numbers use the model clock, and a `ParameterQuantity`
specifies a unit to convert into the model clock.

`evaluate_outputs(model, solution)` uses the effective parameters recorded by
the solve, including resolved parameter formulas. If you supply parameters,
they must reproduce those bindings. For an intentional alternate readout,
use `evaluate_counterfactual_outputs(model, solution, parameters)`. This
evaluates the existing states with model defaults and the supplied readout
overrides. A scenario evaluated on a supplied trajectory can use its covered
times and assertions about its bindings. Omit the solution to integrate with
the scenario's solver settings. Scenario metric results record the effective
parameter values, each metric's time domain and the refinement settings used.
A callable Jacobian is identified by name in solver metadata. Its executable
code and captured state must be supplied by the caller to replay that run.
An ordinary sensitivity task with `seed=None` records the generated seed.
Supply that seed to repeat its design and bootstrap streams.

## Inspect a simulation

Use `preflight_scenario` with a compiled model to inspect the effective solver,
report times, and readiness before solving. For a named scenario, use
`load_model(path=...).task("Baseline", kind="scenario").prepare().inputs`.
Named task preflight describes the expected result shape and effective settings,
including which operation consumes the seed and how its value was selected.
`kinedym run SOURCE TASK --dry-run` and the Workbench **Inspect inputs** view
expose the same task settings.

```python
from kinedym.scenario_runtime import preflight_scenario
from kinedym.source import SourceFile
from kinedym.compiler import compile_source

source = SourceFile.from_path("examples/dsl/01_exponential_decay.kdym")
compiled = compile_source(source)
assert compiled.value is not None
(model,) = compiled.value.models
plan = preflight_scenario(model, until=24, points=241)
print(plan.to_json())
times = plan.require_ready().sample_times()
assert len(times) == 241
```

`points=5` requests five samples through the supplied `until=` time.
`preflight_scenario(model, times=[0.5, 2, 24])` checks an explicit grid in
model time units. For a
root-event model, supply `solver_options=ScipySolverOptions(max_step=...)`.
Inspect `plan.diagnostics` for any readiness failures, including a conflicting
grid request or an invalid solver choice.
For classified failures, `Diagnostic.category` and the typed preflight
exceptions distinguish source, input binding, and solver problems. Estimation
results separately expose `inference_qualified` and `qualification` for runs
that completed sampling.

Use `kinedym.capabilities.execution_contracts()` to inspect solver and sampler
requirements in Python. Choose the surface matching your workflow, such as
`scipy-direct` for `load_model(path=...).simulate()` or `scipy-tracked` for a Workbench
scenario. The CLI exposes the same records with
`kinedym describe --capabilities --json`.

For a named scenario, ensemble, Monte Carlo, or sensitivity analysis, call
`prepare_forward_preflight(model, task, data_root=...)`. The returned
`ForwardPreflight` exposes the selected solver, nominal metric times or
per-member grid settings, and model evaluation count. For an ensemble, pass
the plan's `parameter_input` to `run_ensemble` to reuse the checked table.

For a named fit, call `prepare_estimation_preflight(task, model, data_root=...)`
with the compiled estimation task and its model. It returns the prepared
estimator and an `EstimationPreflight` with input hashes, column bindings,
converted observation times, group counts, and solver selection. Call `.run()`
on the prepared estimator when ready to sample. For a Study configuration,
`EstimationAnalysisConfigurationService().inspect_inputs(root, configuration_id)`
resolves the selected dataset revisions and returns the same type of plan.
For a model with imported doses, the plan's `dose_schedules` records each event's
source columns and row count. A file used for multiple roles has one entry in
`inputs` with all its roles.

A completed fit exposes `execution_ok` and `inference_qualification` on the
returned result. Use `InferenceQualification.QUALIFIED`,
`InferenceQualification.UNQUALIFIED`, or `InferenceQualification.UNASSESSED`
to handle the evidence in Python. The `inference_qualified` flag matches the
Study JSON field (`True`, `False`, or `None`). `result.outcome` gives the same
verdict as the CLI's `outcome`: a `RunOutcome` with `status` and `reasons`. Preparation or
execution errors raise an exception. An unqualified fit returns its posterior
draws and `health.reasons` for inspection.

`import_mcsim(model_path, input_path, time_unit="h")` returns
`ImportResult[MCSimTranslation]`. A successful translation contains validated
Kinedym DSL, suggested run configurations, and generated auxiliary files such as
normalized hierarchical MCMC data. See [MCSim Import](mcsim_import.md).

## Intermediate Representation

The semantic IR is backend-independent. Backend generators consume checked IR
rather than DSL syntax.

Core IR objects include:

- `ProgramIR` — top-level container: `models`, `sensitivity_tasks`,
  `scenario_tasks`, `montecarlo_tasks`, `ensemble_tasks`, `estimation_tasks`,
  and `functions`.

Estimation tasks are represented by `EstimationTaskIR`. Its `data` member
contains the imported file and output-column mappings, `priors` contains
distribution calls, and `sampler` contains the sampler name, backend, and all
named options. This keeps estimation intent in compiled DSL artifacts while
allowing execution backends to interpret their own options.
- `ModelIR`
- `ParameterIR`
- `DerivedIR`
- `StateIR`
- `CompartmentIR`
- `EventIR` records an instantaneous state action and its schedule. Continuous inputs appear in the checked expressions used by state balances.
- `EquationIR`
- `OutputIR`
- `FunctionIR` — a user-declared `function name(params) { return expr }`
  declaration; calls to it are inlined at build time (see
  `_inline_program_functions`), so no separate call-evaluation path exists
  downstream.
- `SensitivityTaskIR`, `SensitivityParameterIR` — a
  `sensitivity <name> for <model> { ... }` block: which parameters to vary,
  the sampling method/count, and a `metrics { }` block.
- `ScenarioTaskIR`, `PlotIR` — a `scenario <name> for <model> { ... }`
  block: one forward solve plus a `metrics { }` block, export formats, and
  plots.
- `MetricIR` — one `name = <metric>` entry, shared by every task's
  `metrics { }` block: `function` names a `kinedym.pk_metrics.METRIC_FUNCTIONS`
  key (`auc`, `cmax`, ...) for a whole-curve summary, or `time` is set for a
  `name = expression at <time>` point evaluation.

IR objects serialize to JSON for snapshot tests, GUI inspection, and debugging.
