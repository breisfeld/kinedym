# Analysis Backends

Checked task IR records the analysis request. Continuous ODE parameter sweeps
and estimation tasks default to compiled native LSODA. Public scenario solves
use SciPy by default. The [language reference](../language/structured_block_syntax.md)
describes the DSL. The [capability response](cli.md) is the machine-readable
summary of solver and sampler support.

## Result provenance

Forward solutions and scenario, Monte Carlo, ensemble, and sensitivity results
include `run_metadata` (`kinedym.run-metadata/v2`). It records the executable
model IR hash, actual integrator, solver settings, package versions and seed
when applicable. Scenario metrics also record effective parameter values,
physical time domains, metric-grid settings and stochastic output seeds.
Estimation results expose sampler settings and diagnostics. Use the CLI
`--bundle` option for source and input capture. For a caller-supplied Jacobian,
metadata identifies the callable by module and qualified name. Replaying that
run requires the callable and its original captured state.

## Optional in-memory dense trajectories

`solve_model` and `solve_compiled_rhs` can retain the local interpolants of a
deterministic adaptive solve. Enable capture with an explicit budget.

```python
from kinedym.backends import DenseOutputOptions, solve_model

solution = solve_model(
    model, [0.0, 2.0], dense_output=DenseOutputOptions(max_steps=10_000)
)
trajectory = solution.trajectory
assert trajectory is not None
values = trajectory.sample([1.3, 0.2, 1.3])  # (time, state)
columns = trajectory.sample_columns([1.3, 0.2, 1.3])  # (state, time)
```

Both calls query the completed solve without evaluating the RHS or running a
solver again. Query order and duplicates are preserved; an empty query returns
`(0, number_of_states)`. Times must be finite, real and one-dimensional, using
the same time unit as the solve's observation times.
The query accepts only times within `trajectory.interval`, including both
endpoints. Solves whose first requested time is positive still integrate from
zero, and the retained interval includes that initial portion. Each query
returns an independent array. Use `sample_columns` for `(state, time)` layout.

All six adaptive SciPy methods support scheduled state resets, forcing
breakpoints and root events through `solve_model`. Each smooth segment ends
at a breakpoint or reset. At a reset, `side="post"` (the default) samples the
state after the operations at that time. `side="pre"` gives the state before
the first operation. Both sides are available at time zero, including for a
zero-time singleton, and at the final time. A forcing or rate breakpoint with
no reset has the same state on both sides.

Root events require a finite `ScipySolverOptions(max_step=...)`. Use
`solution.root_events[i].time` to query both sides of a located crossing.
A terminal root makes its located time the upper end of the captured interval,
even if the last requested observation precedes it. Coincident root resets run
in source order. A coincident scheduled reset follows a nonterminal root.
A terminal root ends the solve after the root resets.

Arbitrary queries recognize exact reset times. Requested solve observations
retain the solver's existing time alignment. For models with scheduled resets
alone, a reset within the schedule tolerance of an interval endpoint is recorded
at the endpoint. Prepared RHS capture through `solve_compiled_rhs` supports
smooth models. Capture with discrete updates, fixed-step Euler or stochastic
outputs fails before integration.

The step budget applies to the total number of retained interpolants across
segments. Storage also scales with state count, interpolation order and the
number of resets. Reaching the budget before completion raises
`IntegrationError` with status `dense_step_limit`, completed interval and
finite-state context. Captured solutions record `dense_output` and
`dense_max_steps` in numerical metadata. The solver work counters include any
extra RHS evaluations DOP853 uses to construct interpolants.

`ScipySolution.to_json()` publishes the authoritative requested samples.
Use the [numeric coefficient artifact](#tracked-portable-dense-queries) to
reopen a captured trajectory. The in-memory trajectory and solution reject
pickling.

### Dense capture from a generated SciPy module

Pass `dense_max_steps` to the generated module's `solve` function. The module
can be run independently of Kinedym for deterministic models.

```python
solution = generated_model.solve([0.0, 2.0], dense_max_steps=10_000)
values = solution.trajectory.sample([1.3, 0.2])  # (time, state)
columns = solution.trajectory.sample_columns([1.3, 0.2])  # (state, time)
```

`solution.y` keeps the generated solver's `(state, time)` layout. Capture
retains one continuous solve between each pair of scheduled or forcing
boundaries. Requested rows agree with the ordinary solve to numerical
tolerance. For roots, pass a finite `max_step` and query at the located
time in `solution.root_events[i][0]`. The same pre/post query rules, terminal
endpoint and solve-wide step limit apply.

### Dense capture from native LSODA

Pass `dense_output` to an initialized value-only `NativeOdeModel`. The solver
copies its adaptive interpolation polynomials as it accepts steps. Queries
use those copies after the native model is reinitialized or closed.

```python
from kinedym.backends import DenseOutputOptions

native.initialize(parameters)
solution = native.solve([0.0, 2.0], dense_output=DenseOutputOptions(max_steps=10_000))
values = solution.trajectory.sample([1.3, 0.2])  # (time, state)
```

Native capture works with both `hard_stop` and `interpolate` observation
modes. `solution.outputs` contains the native solver's requested output
values. Capture also exposes the requested physical states in
`solution.state_values`, with rows aligned to `solution.times`.
The trajectory respects scheduled resets, forcing boundaries and located
roots. Choose `side="pre"` or `side="post"` at a reset. Pass a finite
`max_step` when constructing a root-event model. A terminal root sets the
trajectory endpoint even when the requested grid has no row there.

The budget bounds the retained polynomials across all event restarts within a
solve call. Exceeding it raises `NativeOdeConfigurationError`. Reinitialize
the model to retry. A continuation that captures another solve starts its
trajectory at the current native time.

## Post-Solve PK Analysis

`run_scenario_task(model, task, solution)` evaluates named point and PK
metrics from a checked `ScenarioTaskIR`. Without a supplied solution, it
solves the model and refines a metric grid. The CLI `run --metrics` command runs a
named scenario and can export tables and declared plots.

<!-- dsl-example: developer-scenario-task -->
```text
scenario DecayAnalysis for ExponentialDecay {
  metric_times = until 24 [h]
  metrics {
    peak = cmax(amount)
    peak_time = tmax(amount)
    exposure = auc(amount)
    terminal_rate = elimination_rate_constant(amount)
    terminal_half_life = half_life(amount)
  }

  export {
    formats = json, csv
  }

  plots {
    amount_time = time_series(amount)
  }
}
```

### Optional SciPy solver controls

`ScipySolverOptions(vectorized=True)` enables column-wise RHS evaluation for
adaptive Radau and BDF on smooth, deterministic, continuous ODE models.
Each column represents a perturbation of the same model state. Direct,
prepared and standalone generated solves preserve state ordering and the
analytic or sparse Jacobian routes. The default is `False`.

`ScipySolverOptions(min_step=...)` sets the minimum internal step for adaptive
SciPy LSODA. The default is zero. A positive value requires an installed SciPy
runtime that enforces the floor on both prerequisite problems. Kinedym checks
the runtime before solving. The floor applies within each continuous segment.
Dense sampling and requested report times can be closer together than the floor.
A hard segment shorter than the floor raises an integration error.

Pass `--vectorized` or `--min-step` to the CLI. Workbench scenario integrator
settings expose the applicable control. Tracked Runs keep nondefault settings
in the effective numerics so frozen replay reapplies them. Generated modules
accept the same keyword arguments to `solve`.

### Metric-grid resolution and error control

`MetricGridOptions` controls initial grid spacing, metric tolerances, maximum
points, and refinement count. A point-only metric uses its exact requested
time. Curve metrics refine until all metrics satisfy
`abs(new - previous) <= atol + rtol * abs(new)` on two consecutive
refinements. Exhausting the work limit raises `MetricConvergenceError`.
The metric-grid `max_step` limits initial metric spacing; it does not set the
ODE solver's internal maximum step. Root-event solves require
`ScipySolverOptions(max_step=...)` or CLI `--max-step` using a bound that
resolves the fastest expected guard variation. An unbounded step is rejected
before execution because crossings can otherwise be silently missed.
The selected bound is recorded in SciPy solution run metadata and on native
value and sensitivity solutions as `max_step`. A finite bound is an input to
event detection, not a certificate that all crossings were found: even a
finite but coarse bound can miss two or more guard crossings within a step.
Choose it from the fastest expected guard variation and check convergence of
event times and counts as the bound is reduced.
`ErrorsInVariablesTarget` applies the same requirement to uncertain-time fits
with root events; pass `ScipySolverOptions(max_step=...)` when constructing it.
Its `sample(...)` method defaults to random walk and also accepts
`sampler="demetropolisz"` for the same fixed-parameter latent-time target.
Direct SciPy solves may combine timed and root events. At a coincident time,
continuous root resets run first in declaration order, followed by scheduled
state jumps; the reported state includes both. A scheduled jump through a
guard does not itself create a root occurrence. Native LSODA follows the same
value order. Its sensitivities support distinct root and timed events, including
parameter-dependent scheduled times; a coincident root and scheduled event has
no native gradient because the event ordering changes at that boundary.
Standalone generated SciPy modules follow the direct SciPy root-reset order and
also require a finite `max_step`; their `solve` result includes `root_events`.
Generated modules record and check their Python, NumPy, and SciPy runtime
version series. See [artifact compatibility](artifact_compatibility.md).

#### Reusing one solve across metric grids

Pass `dense_output` when running a scenario through the Python API to capture
one adaptive solve and sample it on each refinement grid.

```python
from kinedym.analysis_metrics import run_scenario_task
from kinedym.backends import DenseOutputOptions
from kinedym.metric_resolution import MetricGridOptions

result = run_scenario_task(
    model,
    task,
    dense_output=DenseOutputOptions(max_steps=10_000),
    metric_options=MetricGridOptions(rtol=1e-4),
)
```

Pass `solver_options=NativeValueSolverOptions()` with `dense_output` to use
native LSODA for the same scenario. The options accept an explicit `max_step`
for root-event models. The result records `native-lsoda` as its solver.

This works with deterministic continuous-state models, including scheduled
resets and forcing breakpoints. Root-event models also add the located reset
times and one-sided probes to the metric grid. A solve that ends before the
metric horizon raises `MetricConvergenceError`. Point metrics use the solve's
requested observations, including their existing event-time alignment.

The same metric convergence and grid budgets apply. They measure changes
between grids sampled from the captured interpolants, so use solver
tolerances appropriate to the accuracy you need. The result records the grid
source, metric options and capture budget in `run_metadata.solver_options`.
Calling `run_scenario_task` with a supplied solution evaluates its sampled
observations. Tracked scenarios can opt into the same refinement using their
captured solve.

### Tracked portable dense queries

Set **Dense step budget** in the Workbench scenario editor, or pass
`--dense-max-steps` to `kinedym study run`. The tracked solver defaults to
SciPy. Select **Native LSODA** or pass `--dense-backend native-lsoda` to use the
native value solver with the LSODA integrator. Use an adaptive integrator and
a finite maximum step for root-event models.

```bash
kinedym study run STUDY CONFIGURATION_ID --dense-max-steps 10000 --dense-metrics
kinedym study query-dense STUDY RUN_ID --time 0.25 --time 1.75 --side post
```

**Evaluate declared scenario** in Workbench or `--dense-metrics` in the CLI
selects the model's single declared scenario with metrics. Its parameter overrides
apply to the Run. The tracked integrator settings,
requested report times, and any point metric times determine the one captured
solve. Curve refinement queries that capture. Point metrics use the solver's
requested observations. The frozen configuration includes the backend, capture
budget and, when enabled, the effective metric-grid settings. The report table
and plots use the requested report rows. Workbench shows the metric values in
**Metrics** and samples saved physical states in **Dense queries**.

`dense-trajectory.json` is a separate `kinedym.dense-trajectory/v1` artifact.
It stores the ordered state names, covered step boundaries, initial state,
numeric local polynomial coefficients and exact pre/post reset states. It
supports tracked SciPy's six adaptive methods and native LSODA. The reader
validates the method, basis, array dimensions, bounds and step budget. It
evaluates the encoded polynomial without constructing a solver. CLI queries
accept repeated `--time` flags, preserve order, and return the exact saved
reset times. Omit `--time` to inspect the interval and reset times alone.
Both query surfaces use the model's time units. Workbench also shows state
units from the requested result.

The Study publication manifest checksums the coefficient and metric artifacts
together with the requested result. Archive import and frozen replay preserve
their association with the Run. Python callers can use
`load_run_dense_trajectory(root, run_id)` from `kinedym.scenario_execution` to
open a verified Run, or `decode_dense_trajectory(data)` from
`kinedym.backends.dense_archive` to read standalone coefficient bytes.

`run_monte_carlo`, `run_ensemble`, and `run_sensitivity_analysis` use
the same metric evaluation path. Their task declarations can be listed,
inspected, and executed with `kinedym run` or run through the Python API.

## Visualization

`kinedym.visualization` supplies time-series, facet, Monte Carlo interval,
MCMC trace, posterior, and posterior-predictive helpers. Scenario `plots`
are recorded in task IR and rendered by `kinedym run --metrics` for table/figure
outputs and bundles.

## Parameter Estimation

An `estimation` task contains observation-column mappings, priors, an
optional hierarchy, sampler settings, and integration settings. It can be
prepared with `prepare_estimation_task(task, model, data_root=...)` and run
with `estimate_task_parameters(task, model, data_root=...)` or
`kinedym run source.kdym Fit --kind estimation`.

Kinedym does not select a sampler automatically. The default kernel is NUTS.
[Choosing an estimation sampler](../sampler_selection.md) maps model families
to `nuts`, `hmc`, `random_hmc`, `random_walk`, and `demetropolisz`.

Supported checked DSL combinations are:

| Sampler | Integration | Execution |
| --- | --- | --- |
| `nuts()` | `lsoda(...)` | Native Mici NUTS with compiled LSODA sensitivities |
| `hmc()` | `lsoda(...)` | Native Mici static HMC with compiled LSODA sensitivities |
| `random_hmc()` | `lsoda(...)` | Native Mici randomized-trajectory HMC with compiled LSODA sensitivities |
| `random_walk()` | `scipy(...)` | Component-wise Metropolis with SciPy solves |
| `random_walk()` | `lsoda(...)` | Component-wise Metropolis with value-only native LSODA solves |
| `demetropolisz()` | `scipy(...)` | History-based differential evolution Metropolis with SciPy solves |
| `demetropolisz()` | `lsoda(...)` | History-based differential evolution Metropolis with value-only native LSODA solves |

Random walk and DEMetropolisZ default to value-only native LSODA for continuous
ODEs and reuse a compiled model for proposals in each chain process. Select
`integration = scipy(...)` to use SciPy integration. Native LSODA requires a C
compiler and a model supported by native code generation. Native root-event fits require a finite
`max_step`, for example `integration = lsoda(max_step = 0.02)`. The same
selection works through checked DSL tasks, `PreparedEstimationTask.run()`,
process workers, and task checkpoints. `compile_target=True` in the Python
run API also compiles the supported density calculation around the native
solver; unsupported density forms fall back to the prepared native ODE path.
Default MAP initialization still uses SciPy's L-BFGS-B optimizer, with native
ODE evaluations inside its objective.
DEMetropolisZ uses the same prepared flat and hierarchical target as random
walk. Its Python entry points are `run_demetropolisz(logdensity, initial,
draws=..., tune=..., chains=..., seed=...)` for an array-valued target and
`estimate_hierarchical_parameters(..., sampler_kind="demetropolisz")` for a
model fit. `PreparedEstimationTask.run()` and the DSL route use the latter.
Python callers may pass finite `(chains, dimensions)` `initial_positions` with
`initialize_from_map=False`. The result includes per-chain acceptance, warmup
acceptance, final noise scale, history size, evaluation counts, and a per-draw
`accepted` sample statistic. JSON, NPZ, and ArviZ exports retain those values.
The complete proposal history and random stream are saved in checkpoints.
When a native ODE model is supplied, `compile_target=True` selects the same
generated target path as random walk; unsupported targets report a fallback
reason before sampling.
The proposal and tuning rules are adapted from PyMC 6.3.2 under Apache 2.0;
the distributed package includes PyMC's license and notices.

Native gradient inference requires the supported differentiable model slice
and a working native compiler. Unsupported models fail during preparation.
It supports flat fits and supported lognormal hierarchies, observation
families, fitted scheduled inputs, and distinct root events. Initial or
coincident roots and discrete updates are outside the gradient target.
A terminal root that truncates an observation rejects that proposal.
`integration = lsoda()` selects the native defaults for NUTS, static HMC, and randomized HMC:
state `rtol=1e-9`, `atol=1e-12`; sensitivity `rtol=1e-7`,
`atol=1e-9`. The native target also exposes the shared-state and
dense-augmented sensitivity linear solvers.
Native root-event solves require a finite `max_step` in model time units,
for example `integration = lsoda(max_step = 0.02)` for any supported sampler, or
`NativeOdeModel(..., max_step=0.02)` for direct value/sensitivity solves.
Both native paths check guard signs at accepted LSODA step endpoints, so
the bound must resolve the fastest expected guard variation. The native
`max_num_steps` limit caps the number of steps and does not bound their size.

Mici adapts step size and a diagonal or dense mass matrix during warmup.
Python callers can supply exact per-chain starts with
`prepared.run(initial_positions=starts)` or
`prepared.run_checkpointed(path, initial_positions=starts)`. Use
`center, slices = prepared.native_start_template()` to get the default native
coordinate vector and each named site's half-open slice, then make `starts`
with shape `(chains, len(center))`. Positive sites use log numeric values;
real sites use their model numeric values; non-centered group effects use
standard-normal offsets. The supplied vectors are used without random jitter.
Each start must be finite and have a finite target density and gradient.
Pass the same starts on resume: they are included in the checkpoint identity,
while the saved chain states determine the resumed positions.
`workers` limits concurrent chain processes. `max_draws` can continue
retained draws in rounds without repeating warmup, and
`precision_checkpoints` records each convergence decision. Fixed-budget
native random-walk, DEMetropolisZ, NUTS, HMC, and random-HMC estimation tasks can save
and resume through `PreparedEstimationTask.run_checkpointed(path, resume=True)`
or `kinedym run source.kdym Fit --checkpoint fit.kcheckpoint` followed by the
same command with `--resume`. `--checkpoint-every N` sets the retained-draw
interval (default 100, minimum 2). The task identity covers the full model,
observations, covariates, priors, solver and sampler settings, resolved profile,
and checkpoint interval. A changed target or environment is rejected before
sampling. Checkpoints are written atomically after completed intervals; an
interruption within an interval loses only that interval's work. Resumed
chains reproduce the in-memory staged continuation stream. For Mici, this
stream can differ from a single unbroken sampling call with the same total
draw count.

Task checkpointing supports multiple workers for random walk, DEMetropolisZ,
NUTS, static HMC and randomized HMC. HMC worker counts may change on resume,
with independent chain streams and a fixed chain count, kernel geometry and
target. `workers=1` remains the default. Adaptive stopping with
`max_draws` is supported when the checkpoint interval equals the `draws`
round size; the saved state includes each NUTS, HMC, or random-HMC precision decision.
For one-worker joint-adaptation NUTS, the checkpoint saves the shared Mici RNG,
adapted metric and step size, and final state of each chain. Parallel joint
adaptation saves each worker chain's continuation after shared warmup. With `auto_mass`, the
first checkpoint also saves the discarded pilot's mass selection and sampling
seed, so resume does not repeat the pilot.
HMC target identity v3 excludes worker count and includes the coherent Hamiltonian
density policy; every other target/kernel input remains part of the identity.
Execution segments record retained draw ranges, worker counts, elapsed time,
actual native solve attempts and process IDs. Current invocation telemetry is
separate from accumulated checkpoint history. A completed checkpoint can be
reopened with different workers without resampling or rewriting it. Historical
one-worker identity shapes are accepted only under the existing strict source
and environment checks; absent execution history is marked incomplete.

Native NUTS, static and randomized HMC obtain both density callbacks from forward-sensitivity
integration. A separate value-only integration can round differently at the same
position, so mixing those densities through Mici caches could change adapted
steps and retained draws across fresh targets. This coherent path is recorded as
`hamiltonian_density = forward_sensitivity`; scalar tolerance defaults and the
Gaussian kernel compatibility traces are preserved. NUTS target identity v3 and
the low-level checkpoint environment record this policy. Older NUTS checkpoints
using separate value/gradient densities cannot resume under the current policy;
start a fresh fit. Historical result archives remain readable. Independent lifecycle,
posterior, performance and additional-platform qualification remains separate.

Checkpointed estimation omits the pointwise log-likelihood array by default.
Set `retain_log_likelihood=True` in `run_checkpointed`, or pass
`--retain-log-likelihood` to both CLI commands, to compute it from retained
draws after sampling. This adds one target evaluation per retained random-walk
or DEMetropolisZ draw; NUTS, static HMC, and randomized HMC evaluate their
pointwise likelihood at retained states.
The low-level
`kinedym.sampler_checkpoint` API saves complete `RandomWalkRun` objects and
`DEMetropolisZRun` objects with per-chain proposal histories and random streams,
and single- or multi-chain `NativeNutsRun` objects with captured independent or
shared continuation state. Use `save_native_nuts_checkpoint` and
`load_native_nuts_checkpoint` for NUTS, the corresponding
`save_native_hmc_checkpoint` and `load_native_hmc_checkpoint` functions for
static HMC, or `save_native_random_hmc_checkpoint` and
`load_native_random_hmc_checkpoint` for randomized HMC. Each sampler has a distinct archive identifier. The
versioned archive checks the caller-supplied target SHA-256 identity, payload
checksum, source fingerprint, and Python/Kinedym/NumPy/SciPy/sampler package
versions before loading. The
target identity must cover the model, data, prior, and sampler configuration;
the caller is responsible for computing it consistently. Load only trusted
checkpoint files because restoring the Python sampler state deserializes
objects. Resume is supported only with the same checkpoint schema and recorded
environment versions. The current schema is v4; earlier archives are rejected.
See [artifact compatibility](artifact_compatibility.md) for the migration policy.

### Hierarchical and flat estimation execution

`HierarchicalEstimateResult` contains population and group estimates,
per-chain and pooled samples, posterior predictive summaries, diagnostics,
and timing. Check `diagnostics.health`, rank-normalized R-hat, bulk and
tail ESS, MCSE, divergences, and tree-depth counts before interpreting a
posterior. The public `quality` summary is an exploratory screen: its default
limits are R-hat 1.05, bulk/tail ESS 100, and relative MCSE 0.05. The
sampler `health` qualification gate uses R-hat 1.01, bulk/tail ESS 400,
and MCSE/SD 0.05, plus sampler-specific failure checks. Every Hamiltonian
geometry fails health on a retained divergence. NUTS uses Mici's flag; static
and randomized HMC record per-draw `integration_error` and `max_energy_error`
statistics and count a draw as divergent when its trajectory stopped on an
integrator error or any step's energy error exceeded 1,000. These statistics do
not change the draws. A nonfinite diagnostic fails both assessments. The CLI defaults to `--health-policy strict`,
so a failed health gate returns a nonzero exit status after recording the result.
Use `--health-policy advisory` only when an exploratory run should exit zero.

### Random-number contract

Explicit seeds make native random walk and native Mici runs reproducible
within a fixed software and platform environment. Independent chains use
separate random streams. A portable result bundle records settings and
input identity; bitwise identity across library versions or platforms is
not promised.

### Observation error models

Normal, lognormal, proportional, combined, binomial, Bernoulli, and Poisson
observation families are supported by the checked task surface. Discrete
families have no continuous noise scale. Binomial observations require a
trials column. Invalid prediction domains reject a proposal. A continuous
fit can specify a fixed noise value or a prior; when omitted, preparation
derives a robust data-based scale and records its source. The
[language reference](../language/structured_block_syntax.md) describes
per-output overrides and unit conversion.

## Sensitivity Analysis

`run_sensitivity_analysis(model, task)` executes checked Sobol or Morris
tasks using SALib. It samples uniform parameter ranges, evaluates each
sample through the shared SciPy metric path, and returns indices or
elementary-effect summaries. Results retain the sampled parameter matrix
and raw metric values for audit. A seed makes the design reproducible.

Both methods accept `SensitivityTaskIR.bootstrap_resamples` (default 100,
integer at least two) and `confidence_level` (default 0.95, strictly between
zero and one). Increasing bootstrap effort changes interval precision and
analysis cost, not the model evaluation budget or point estimates. Intervals
are pointwise; confidence columns contain half-widths and do not guarantee
simultaneous coverage. Fewer than 100 resamples generate a precision warning.
These controls do not establish calibrated frequentist coverage for every model.

Results capture requested/effective uncertainty settings, SALib version, the
interval scope and `sorted-metric-seedsequence/v1` bootstrap allocation. For a
seeded task each metric records its root seed, SeedSequence spawn key and bit
generator. Design and bootstrap draws remain separate, including seed zero;
reordering metrics preserves their streams. Adding or renaming a metric may
change its sorted allocation. A task with `seed=None` in Python retains the
legacy nondeterministic behavior and records no reproducible bootstrap streams.
Existing tasks retain their designs, indices, intervals and default warnings.
Tracked Runs capture these controls and replay from frozen source; old Run
records and legacy result files remain readable. The Workbench source editor
and CLI use the same checked task settings. See the runnable shared-model
example `examples/dsl/use/sensitivity.kdym`.

<!-- dsl-example: developer-sensitivity-task -->
```text
sensitivity DecaySensitivity for ExponentialDecay {
  design sobol { base_samples = 256 }
  bootstrap_resamples = 1000
  confidence_level = 0.9
  parameters {
    k = [0.1 [1/h], 0.3 [1/h]]
  }

  metrics {
    final_amount = amount at 24 [h]
  }
}
```

### Sobol interactions and design provenance

Set `second_order = true` in `design sobol` or use
`dataclasses.replace(task, sobol=SobolDesignSettings(calc_second_order=True))`
in Python (`SobolDesignSettings` is exported by `kinedym`). The default remains
false. Morris rejects the option and non-null Python Sobol settings. One shared
plan determines sampling/analysis flags, evaluation count, array size estimates,
CLI dry runs and tracked Run snapshots. For `D` independent parameters, the
row count is `N * (D + 2)` by default and `N * (2 * D + 2)` with interactions.
Positive counts retain the existing behavior; no power-of-two rounding is used.

`SensitivityMetricResult.second_order` is either `None` (not requested) or a
`SobolInteractions` record with schema `kinedym.sobol-interactions/v1`. Its
`SobolInteraction` pairs contain `parameter_a`, `parameter_b`, `estimate` and
`confidence_half_width`. All upper-triangle pairs occur exactly once in parameter
column order; the unused diagonal/lower triangle is never replaced by zero.
An enabled one-parameter design has an empty pair tuple, distinct from `None`.
Non-finite pair estimates/widths serialize as null, and the GUI/report readers
retain their unavailable meaning. Negative finite estimates are never clipped.
The JSON `second_order` field is omitted when not requested, preserving legacy
metric JSON and captured default results. First/total-order constant-output
values also reopen as unavailable instead of fabricated zero bars.

New Sobol results include `sobol_design`, schema `kinedym.sobol-design/v1`, with
the resolved plan, physical bounds, identity parameter groups and roles for every
retained row: base sample index, A/AB/BA/B matrix and the exchanged parameter.
Checks confirm dimensions, bounds, hybrid construction and row ordering before
model evaluation and when reopening results. Matrix/metric arrays remain in
their existing fields. Legacy results without design details remain readable;
second-order records require a matching explicit expanded design. Old frozen
Runs retain their resolution under the legacy disabled setting; enabling pairs
in a formerly implicit task is refused as a changed interpretation.

SALib 1.5.2 centers outputs over the complete design. The additional BA rows can
change that finite-sample centering, even when A/AB/B rows are identical to the
default design. Therefore enabled and disabled first-order estimates need not
be bitwise equal. Both designs are tested independently against their estimator
formulas; omitted and explicit-default settings still replay exactly. Bootstrap
streams retain the existing sorted metric allocation, including seed zero and
metric reordering. The new analytic tests use additive/product models with
known first/total/pair indices and an irrelevant parameter, two fixed design
sizes and seeds, and an independent 2,000-replicate block bootstrap for interval
magnitude. These regression checks are not a general coverage qualification.

The Workbench has separate interaction tables and interval plots, explorer
entries, saved view renderers (`sensitivity_interactions` and
`sensitivity_interaction_plot`) and report exports. Intervals are pointwise,
not simultaneous across pairs or metrics. Saved views pin the exact result
artifact. See `examples/dsl/use/sobol_interactions.kdym` for a runnable task that
uses the shared model; its 128 base samples and two parameters evaluate 768 rows.

### Experimental uncertainty from independent Sobol scrambles

`kinedym.sobol_replication.run_replicated_sobol_analysis` is a separate, opt-in
direct Python API. It preserves `run_sensitivity_analysis` and all existing
defaults. The independent D1 holdout found overly conservative Sobol bootstrap
intervals; this candidate instead estimates uncertainty across complete,
independently scrambled Saltelli designs. D1e3 provides bounded independent
confirmation, while general coverage remains unqualified. Its separate schema
is `kinedym.replicated-sobol/v1`. Explicit
Python requests and DSL/CLI authoring now support tracked execution, frozen
replay and schema-aware Workbench results and reports; see the tracked contract
below.

```python
from dataclasses import replace
from kinedym.sobol_replication import (
    run_replicated_sobol_analysis,
    sobol_replication_plan,
)

# task is a checked Sobol SensitivityTaskIR; model is its ModelIR.
candidate = replace(task, samples=256, seed=0, bootstrap_resamples=100)
plan = sobol_replication_plan(candidate, replicates=16)
print("\n".join(plan.summary))
result = run_replicated_sobol_analysis(model, candidate, replicates=16)
payload = result.to_json()
assert payload["coverage_qualified"] is False
```

These counts illustrate the API, not a qualified budget recommendation.
`samples=N` is a power of two of at least two **per scramble**. `replicates=R`
must be an integer of at least two. With `G` independent parameters or declared
groups, total model evaluations are `R*N*(G+2)`, or `R*N*(2*G+2)` with optional
second-order interactions. The plan also reports retained numeric array bytes,
excluding provenance/JSON overhead. Evaluation defaults to one worker; the prepared RHS path
is available explicitly with `use_prepared_rhs=True`. Bootstrap resamples are
not computed. A nondefault `bootstrap_resamples` is rejected to avoid silently
ignoring a requested legacy control. `task.confidence_level` sets the new interval.

Each scramble independently computes the Saltelli first-order/pair and Jansen
total-order index ratios, using complete-design centering and A/B variance as
in the legacy formulas. For each index, the reported estimate is the arithmetic
mean of the `R` ratios. Its standard error is their sample standard deviation
(`ddof=1`) divided by `sqrt(R)`; the half-width is this standard error times the
two-sided Student-t critical value with `R-1` degrees of freedom. Negative
estimates and intervals extending beyond zero/one are retained. Group labels
refer to group effects; independence still applies to the physical inputs.

These are approximate **pointwise** intervals. In particular, averaging
finite-design ratios can leave bias relative to the population Sobol index:
more scrambles reduce between-scramble error without necessarily removing that
bias. Increasing base size and increasing replicate count are separate choices.
Zero observed replicate spread is not evidence of exactness. The result records
these limitations and `coverage_qualified=False`; analytic regression tests do
not close D1's scientific gate. SciPy's
[QMC introduction](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html)
describes independent randomizations and approximate intervals on their mean.

Arrays preserve every scramble: `samples` has shape `(R, rows_per_scramble, D)`,
and each `metric_values` array has shape `(R, rows_per_scramble)`. Every index
retains its `R` individual estimates. Result provenance includes the root seed,
SeedSequence domain/spawn keys, each 64-bit scramble seed, stream-policy version,
per-scramble row roles, solver/model metadata and NumPy/SciPy/SALib versions.
Metric ordering does not allocate sampling streams. `seed=None` generates and
records a root seed that can be supplied to replay the complete design. A solve
failure or nonfinite response aborts without dropping/retrying a scramble.
Any undefined per-scramble variance makes that metric's aggregate estimates and
intervals unavailable (`null`), while preserving all available individual index
estimates. Raw responses and stream identities remain available for diagnosis.

### Parallel Sobol scrambles

Pass `workers=2` to `run_replicated_sobol_analysis` or
`ReplicatedSobolRequest`, declare `workers = 2` alongside the explicit Sobol
`samples` and `replicates`, or use task CLI `--workers 2`. Counts must be
positive integers. The CLI worker flag can override a declared replicated task;
it cannot enable replication without explicit budgets. Omission preserves one
worker and the historical IR/captured-input JSON.

The effective count is `min(workers, replicates)`. Larger counts use spawned
processes, each owning its prepared layout and solver contexts. Root/child
streams are allocated before dispatch; results are assembled in scramble order.
Changing worker count preserves every design row, metric value, individual
estimate and interval exactly in the qualified environment. Scientific engine
JSON excludes scheduling details. Parallel tracked artifacts separately record
requested/effective counts in `kinedym.sobol-replicate-execution/v1`; frozen
Runs and CLI bundles capture the execution choice as well as the scientific
inputs. Views and reports disclose the worker counts.

Any failed scramble, hard child exit or interruption aborts the entire run;
scrambles are never silently omitted or retried. Direct tracked interruption
retains an Interrupted Run; execution errors retain a Failed Run. Neither
publishes a partial result. Linux source tests verify resistant sibling and
detached-descendant cleanup and Workbench cancellation. Frozen applications
and descendant containment on other operating systems remain release gates.
This increment makes no timing or new scientific coverage claim.

Inside `count_execution()`, completed worker counters are merged in logical
scramble order. `uncollected_parallel_dispatches > 0` marks in-flight or aborted
work whose complete counts could not be collected; zero numeric counts in that
state must not be interpreted as zero work.

### Morris design settings and provenance

Use `dataclasses.replace(task, morris=MorrisDesignSettings(...))` in Python,
importing `MorrisDesignSettings` from `kinedym`. Defaults are four grid levels,
all `task.samples` candidate trajectories retained, and local optimization
requested. In the DSL, set `levels`, `optimal_trajectories`, and
`local_optimization` in `design morris`. A Python Sobol task also rejects a
non-null Morris settings object, including one that contains defaults. Counts and optimization
constraints are validated before model compilation or sampling.

The same resolved settings govern sampling, analysis, CLI dry runs and tracked
Run snapshots. Optimized designs evaluate retained trajectories only. Retaining
all candidates bypasses SALib selection, including an explicit retained count
equal to the candidate count. This handles the inclusive Kinedym contract even
though SALib's selection strategies require a strictly smaller retained count.
Brute-force selection obeys the installed SALib 1.5.2 limits (at most ten retained
trajectories and fewer than `sys.maxsize` combinations); local selection does not
promise a global optimum. Defaults preserve the captured seed-zero designs,
indices, confidence half-widths and bootstrap stream allocation.

New results include `morris_design` with schema `kinedym.morris-design/v1`:
physical bounds in column order, identity parameter groups, requested and
effective selection settings, candidate/retained counts, physical/effective
parameter counts, expected evaluation rows, numeric array size estimates and
one row-role record per retained row. Row roles identify the trajectory, point
within it (zero is the baseline) and parameter changed by each following step.
The retained matrix and metric arrays remain in their existing fields; the
candidate pool is not stored. A seeded candidate pool can be regenerated from
the captured source, settings and SALib version. Python `seed=None` remains
nondeterministic. Grid and trajectory integrity are checked before model rows
are evaluated and when reopening results. Legacy readers are supported by the
current reader's explicit legacy decoding; old results without design metadata
do not acquire invented grid or selection details.

Size estimates describe dense float64 candidate designs and retained
parameter/metric arrays. They exclude JSON/provenance overhead, transient
bootstrap arrays, solver state and optimization distance/score arrays. A
brute-force preview also reports the number of trajectory combinations.
Workbench and reports expose these counts and their scope. Old frozen Runs
retain their original resolution when the source requests legacy Morris
settings; nondefault reinterpretations are refused.

The `use_morris` Workbench example and `examples/dsl/use/morris.kdym` demonstrate
six levels and selection with a shared model. Analytic linear effects (including
an irrelevant parameter) and effects reconstructed from physical row changes
check multiple grids and both optimizers independently of SALib's analysis.
These checks do not close D1's separate multi-design coverage qualification.

Research uncertainty distinguishes the finite-grid population mean from the
expected summary of a fixed trajectory-selection procedure. Independent complete
optimized pools can measure repeatability about the latter without qualifying
population intervals. D1e7 preserves both the bounded passing procedure-target
study and its negative population comparison.

D1e8 passes a bounded independent unselected confirmation study. Its population estimate
`z` and interval `[L,U]` remain separate from the observed screen estimate `s`.
The translated interval `[s-U,s-L]` describes the error of that observed screen,
conditional on the screen; it does not estimate expected selection bias. This
research contract is not executable DSL syntax. All 400 scientific rows and
100 convergence checks pass for the frozen
three-input, four/six-level analytic fixtures and C8/B32 or B128 confirmation.
The direct engine accepts explicit confirmation settings as described below.

### Independent Morris confirmation: direct Python API

The experimental direct engine accepts explicit extra random-trajectory budgets:

```python
from kinedym.morris_confirmation import (
    MorrisPopulationConfirmationRequest,
    morris_population_confirmation_plan,
    run_morris_population_confirmation,
)

request = MorrisPopulationConfirmationRequest(trajectories_per_batch=8, batches=32)
plan = morris_population_confirmation_plan(task, request)
print(plan.summary)
result = run_morris_population_confirmation(model, task, request=request)
```

Here `model` and `task` are checked IR values. The DSL task uses `design morris`.
Both budgets are mandatory; require at least one trajectory per batch and two
batches. The task supplies its screening candidates/retention, grid, grouping,
confidence, physical bounds and seed. Nondefault bootstrap overrides and Sobol
controls conflict with this mode. Random-output models and invalid bounds fail
before sampling. Existing `run_sensitivity_analysis` behavior is unchanged.

The screen retains its declared-seed design and statistic. All independent
confirmation streams are allocated separately before evaluation; `seed=None`
generates a recorded root that can replay the complete result. Execution is
serial. A failed row or interruption propagates without dropping or retrying a
batch. The optional `use_prepared_rhs=True` follows the existing prepared SciPy
metric-evaluation path, with the same explicit solver/metric options.

`result.metrics[metric_name][parameter_or_group_name]` contains the observed
`screen_mean_absolute`, a `population` estimate/SE/pointwise interval and
`observed_screen_error`. The last interval is the translation `[s-U,s-L]`;
it is not expected selection bias or an interval centered on the screen point.
Only coherent absolute elementary effects are estimated. Constant effects can
have zero observed SE without establishing general interval qualification.

The distinct `kinedym.morris-population-confirmation/v1` JSON retains all
candidate coordinates in both physical and optimizer-normalized units, selected
positions including repeated positions, row roles, evaluated outputs,
individual effects, batch means, stream identities,
interval arithmetic, costs and package provenance. It contains no bootstrap
resample field. `coverage_qualified=False` remains explicit for all requests.
Costs include the screening rows plus `B*C*(G+1)` confirmation rows and disclose
retained numeric payload size separately from Python/JSON/provenance overhead.
Candidate geometry records generated rows separately from evaluated model rows;
unselected candidate outputs are not computed. Retaining the original normalized
coordinates avoids changing optimizer distance ties through a coordinate round trip.

Tracked programmatic execution accepts the same request:

```python
from kinedym.forward_analysis import ForwardAnalysisConfigurationService
from kinedym.forward_execution import ForwardAnalysisExecutionService
from kinedym.morris_confirmation_io import load_morris_confirmation

preview = ForwardAnalysisConfigurationService().resolve_inputs(
    study_root, configuration_id, confirmation=request
)
execution = ForwardAnalysisExecutionService().execute(
    study_root, configuration_id, confirmation=request
)
reopened = load_morris_confirmation(study_root, execution.run_id)
```

The Study configuration must select a Morris task. Preview captures budgets,
screening/confirmation costs, storage, metric order, estimator/interval/stream
identities, confidence and all numerical settings. The request can also be saved
with `confirmation_values(request)` or passed as transient run overrides to the
existing supervised worker. An incomplete pair, conflicting Sobol/bootstrap
settings or random-output model fails before a Run is created. Tracked execution
requires a declared seed; ordinary compiled tasks default to zero. It preserves
the original configuration and publishes no result when evaluation fails or is
interrupted. Frozen replay uses the captured source and settings after Study
relocation or edits to current files.

`load_morris_confirmation` verifies immutable input/output hashes and binds the
result to captured settings. `read_morris_confirmation` validates standalone
engine JSON; `parse_morris_confirmation_result` validates the tracked envelope.
These readers check geometry, complete axes, raw effects, batch means, SEs,
Student-t widths and interval translations. They do not evaluate serialized
solver options or rerun optimization using a different installed SALib version.
Tracked envelopes retain authored metric order explicitly because canonical JSON
sorts dictionary keys. Standalone callers can supply `metric_names` when that
order is known independently.

DSL tasks opt in with both `confirmation_trajectories` and
`confirmation_batches`. Their typed request is captured in IR only when present;
the public request import from `kinedym.morris_confirmation` remains supported.
CLI overrides use the paired `--morris-confirmation-trajectories` and
`--morris-confirmation-batches` flags. Declared and explicit budgets must agree.
The shared preflight validates the task, model and metrics before a Run or bundle
is allocated. `run_sensitivity_analysis` refuses declared confirmation instead
of silently returning legacy bootstrap results; use the explicit engine.

The versioned, pickle-free NPZ API is:

```python
from kinedym.morris_confirmation_npz import (
    read_morris_confirmation_npz,
    write_morris_confirmation_npz,
)

write_morris_confirmation_npz(result, "confirmation.npz")
restored = read_morris_confirmation_npz("confirmation.npz")
```

It retains both candidate coordinate systems, all screening/confirmation rows,
responses, trajectory effects and batch means as float64 arrays, plus versioned
Unicode JSON metadata. Canonical array references preserve authored metric/group
roles and order. Readers accept either float64 byte order and reject missing,
extra, duplicate, object or reduced-precision arrays, inconsistent summaries and
changed scientific identities. Solver options remain inert retained data.

CLI bundles include `results/tables/morris-confirmation.npz`, complete JSON,
effective IR and the original command. Replay checks the binary evidence against
the JSON before invoking the captured source. The runnable
`examples/dsl/use/morris_confirmation.kdym` exercises an ODE with 780 explicitly
planned solves. This engineering example makes no additional coverage claim.

Workbench Morris tabs expose an explicit per-run confirmation opt-in with two
empty required budget fields. A declared/saved request displays its counts
read-only and remains authoritative. Preflight resolves the current editor,
including unsaved changes, before the existing Run-name dialog displays actual
screening/confirmation costs. Invalid requests fail before Run creation.

`SensitivityResult.confirmation` holds the complete typed evidence; legacy index
fields are not populated with substitute estimates. `SensitivityResultService`
uses the strict loader to bind result views to frozen inputs and published
artifacts. The virtual confirmation table retains authored metric/group order,
screen `s`, population `z`, SE and `[L,U]`, and observed error `s-z` with
`[s-U,s-L]`. Renderer-neutral specifications feed separate native Qt charts for
all three quantities. The screen is never assigned a population interval.

Saved views use `morris_confirmation_table` and `morris_confirmation_intervals`
with the version-1 `population_confirmation` transformation. HTML and PDF reopen
the pinned artifact and validate its captured settings; legacy index renderers
reject this schema. Reports retain costs, pointwise/conditional interpretation,
group labels and scientific warnings. Source checks cover real GUI worker
launches, relocated/reopened reports, current-editor budgets, cancellation and
scientific failure with no partial published result. Report tables separate
screen, population and error quantities to keep PDF columns readable, using
eight significant digits for presentation; raw evidence retains full precision.
General interval coverage and full D1 remain open. Platform acceptance stays on
hold; these checks make
no new frozen-platform claim.

## Monte Carlo

`run_monte_carlo(model, task)` samples checked distributions with NumPy/SciPy,
reuses a compiled native LSODA model for continuous ODE draws, and returns parameter samples,
metric values, and summary statistics. Tasks default to a fixed seed when
none is declared. Distribution argument validation and unit roles are shared
across the checker, compiler, priors, and conditional declarations.

### Ensemble replay

`run_ensemble(model, task, data_root=...)` reads a CSV of parameter sets
and evaluates the same metrics without drawing parameter values. Unknown
parameter columns fail at execution.

### Explicit parameter groups

Sobol and Morris tasks accept a complete partition of their independently
uniform varied inputs. Declare group labels in the desired result order:

<!-- dsl-example: developer-sensitivity-groups -->
```text
  groups {
    kinetics = [clearance, volume]
    dose = [initial]
  }
```

In Python, set `SensitivityTaskIR.groups` to a tuple of
`SensitivityGroup(name, parameters)` records, imported from `kinedym`, for
example `SensitivityGroup("kinetics", ("clearance", "volume"))`. Every varied
parameter must appear exactly once. Empty groups/blocks, duplicate labels or
members, unknown parameters, missing parameters and overlapping groups fail
checking or API preflight. Omission retains the existing ungrouped behavior;
even explicit singleton groups produce distinct group results.

Physical matrix columns retain parameter order. Group labels, first/total
results and Sobol AB/BA blocks follow group declaration order, including when
that order differs from the first parameter belonging to each group. With `G`
groups, Sobol evaluates `N*(G+2)` rows, or `N*(2*G+2)` with second order; Morris
evaluates `retained_trajectories*(G+1)` rows. Array estimates retain all physical
parameter columns. Groups aggregate effects of independent uniform inputs;
they do not model correlated inputs or supply correlated-input sensitivity.

Grouped results add `grouping` (`kinedym.sensitivity-groups/v1`) with explicit
membership, physical column ownership and `independent_uniform_parameters`.
Their `morris_design`/`sobol_design` use version 2 schemas, retaining that same
grouping, physical bounds, resolved counts and group row roles. Each Morris
step changes every member of one group once. Each Sobol hybrid exchanges all
members of its named group. Geometry and counts are checked before evaluation
and on reopening. Version 1 designs and default result JSON are unchanged.

Each metric exposes `grouped` with schema `kinedym.grouped-sobol/v1` or
`kinedym.grouped-morris/v1`. The old per-parameter maps remain empty for grouped
results. Sobol group effects have `group`, `first_order`, `total_order` and their
`*_half_width` fields. Group pairs live in `grouped.second_order` as separate
`group_a`/`group_b` records, never parameter pairs; null means not requested,
while an enabled one-group design has an empty tuple. Morris group effects
have `group`, `mean`, `mean_absolute`, `sigma` and `mean_absolute_half_width`.
SALib averages member means, absolute means and bootstrap half-widths. Member
signs can cancel in the group mean. Sigma is undefined for multi-member groups
and remains null/Unavailable; it is reported only for singleton groups. These
intervals retain SALib's grouped statistic and pointwise meaning; grouping is
not a coverage qualification.

The installed SALib 1.5.2 Sobol helper treats a single group as ungrouped. The
adapter obtains physical A/B base points through its public Sobol sampler and
constructs the joint group hybrids explicitly. This allocates a temporary
ungrouped sampling matrix, excluded from retained-array estimates, but does
not evaluate extra model rows. For multiple groups the adapter reorders public
SALib hybrid blocks into declared order. Analysis operates on the resulting
group block layout; Morris statistics are reordered from SALib's physical
first-appearance order. Seed zero, independent per-metric bootstrap streams,
all retained physical rows and the fail-whole-run policy are preserved.

CLI previews, Workbench summaries, virtual tables, plots, saved views and
HTML/PDF reports identify group effects and membership. Morris group plots
show mean absolute effects with pointwise intervals, retaining table entries
for unavailable sigma. Tracked configurations capture the ordered group
partition; frozen replay refuses omitted or changed membership. The runnable
shared-model `examples/dsl/use/sensitivity_groups.kdym` evaluates 384 rows with
two physical parameters in one group.


### Prospective sensitivity qualification

The D1 study freezes independent analytic targets, seed allocation, design
sizes and accuracy/coverage limits before scientific executions. Its descriptor
is `benchmarking/capability_expansion/d1_sensitivity_protocol_20261028.json` and
its compact decision is `d1_sensitivity_qualification_20261028.json` in the same
directory. The generated evidence is external at
`/mnt/data/projects/kinedym/qualification/d1-sensitivity-20261028`.

The completed matrix contains 14,848 designs with 512 fresh replicates per
design condition, four uncertainty configurations each and 29 exact public-
engine bridges. All point-accuracy and convergence gates pass. The interval
qualification fails: 34 cells miss the coverage-adequacy gate and 319 miss the
calibration gate. Sobol coverage is 100% on these analytic cases, including at
nominal 90%; Morris coverage can be lower than nominal, with a worst tested
90% cell covering 428/512 replicates at both 100 and 1000 bootstrap resamples.
Misses are not confined to small retained designs. The assessment uses
pointwise Wilson bounds and prospectively fixed five-percentage-point margins;
it does not establish simultaneous or general coverage.

Confidence levels describe nominal bootstrap intervals. Increasing the number
of bootstrap resamples improves the Monte Carlo precision of the reported
half-width and does not guarantee calibrated coverage. 

`qualify_sensitivity.py freeze <new-directory>` captures the exact source,
protocol, seeds and runtime identities without overwriting an existing study.
Run its captured `code/benchmarking/capability_expansion/qualify_sensitivity.py`
with that snapshot's `code/src` on `PYTHONPATH`, all five thread caps set to one,
and `run <directory> --workers 96` on a host with sufficient CPU budget. Audit
from the captured source; scientific failures are retained without retries.
The 20261028 run preserves its original failed report writer and a separately
archived, corrected auditor under `reviewer/qualify_sensitivity_audit_v2.py`.
Its accepted report is `qualification-reviewed.json`; source hashes and the
unchanged numerical acceptance predicate are recorded in `audit-v1-failure.json`.

`review_sensitivity_evidence.py` independently reconstructs point estimates from
raw rows, verifies all analytic outputs, public bridge files, confidence-level
scaling and captured settings, then writes an immutable file-hash manifest.
The completed run archives this reviewer and its SHA-256 alongside the evidence.


### Explicit replicated Sobol requests in tracked Runs

The Python Study services accept an explicit `ReplicatedSobolRequest`; both
budgets are required. Confidence, seed, parameter/group order and metrics come
from the declared Sobol task. For tasks without declared replication budgets,
`base_samples` overrides `samples` for this request and denotes samples **per
independent scramble**. Requests must agree with existing DSL replication budgets.

```python
from kinedym.forward_analysis import ForwardAnalysisConfigurationService
from kinedym.forward_execution import ForwardAnalysisExecutionService
from kinedym.sobol_replication import ReplicatedSobolRequest

request = ReplicatedSobolRequest(base_samples=128, replicates=16)
preview = ForwardAnalysisConfigurationService().resolve_inputs(
    study_root, configuration_id, replication=request
)
execution = ForwardAnalysisExecutionService().execute(
    study_root, configuration_id, replication=request
)
```

This is opt-in. Tasks without replication retain the legacy Sobol/Morris estimator,
bootstrap settings and reader. Morris requests and nondefault bootstrap counts
are rejected before registering the replicated Run. Budgets must be dimensionless
integers; base samples must be a power of two >=2 and scrambles >=2. Declared
seed zero is preserved. Checked DSL tasks have an explicit nonnegative integer
seed, default zero; the direct engine's `seed=None` generation remains a separate
Python API behavior.

The canonical captured settings retain both budgets, per-scramble and total row
and numeric-storage estimates, confidence and pointwise scope, result schema,
point estimator, interval method, stream policy and the resolved root seed.
Bootstrap counts are absent from replicated capture because no bootstrap runs.
The nested engine result retains every physical design, raw metric array,
per-scramble estimate, interval, stream identity and package provenance. It uses
`kinedym.replicated-sobol/v1`; the Study wrapper uses the distinct retention policy
`replicated_sobol_designs_metrics_and_indices`. The schema-aware sensitivity
reader dispatches on that policy and validates scramble axes, costs, stream
identities, hybrid-design provenance, individual indices and Student-t
aggregation. Nested arrays remain in `SensitivityResult.replication`;
`bootstrap_resamples` is `None` and legacy row arrays are not populated.
Workbench tables/plots and saved HTML/PDF reports identify independent scrambles,
pointwise Student-t intervals, finite-base-size bias and bounded qualification.

To persist an explicit request, use `replication_values(request)` from
`kinedym.forward_analysis` as configuration values or worker run overrides.
An incomplete budget pair or conflicting duplicate overrides are rejected.
Frozen rerun reconstructs the captured request and source, disregarding later
saved-analysis edits. Changes to either budget or the recorded estimator/method
identity are refused if they would alter the captured resolution. Captured
numerical options continue through the existing Run execution path.

Scientific qualification is bounded by D1e3's frozen independent-uniform
analytic fixtures and N128/R16 configuration. Runtime `coverage_qualified=False`
remains unchanged for every request; the API does not select a budget or promote
an arbitrary model based on that study. Replicate execution defaults to one
worker; explicit worker counts use supervised spawned processes. A `design sobol`
block with `base_samples = N` and `scrambles = R`, or the paired task CLI flags
`--sobol-base-samples N --sobol-replicates R`, explicitly select this mode.
A DSL declaration requires both budgets and validates the same constraints as
the Python request. Saved requests or CLI flags may agree with a declared
replicated task; conflicting budgets are rejected before execution. Task dry runs
show per-scramble and total evaluation/storage costs. The legacy
`run_sensitivity_analysis` API rejects replicated tasks instead of silently
executing bootstrap; use the separate replicated engine API.
Parallel replicate workers are implemented as described above; Morris population
uncertainty and overall D1 release qualification remain open. The runnable
`examples/dsl/use/replicated_sobol.kdym` example uses
small demonstration budgets without a coverage qualification claim.

## Ranked review workload screen

`profile_ranked_review.py` compares repeated refinement with a bounded dense
trajectory and profiles a two-level fit with imported individual doses.
Run the following from the repository root on Linux.

```bash
PYTHONPATH=src:tests uv run python scripts/profile_ranked_review.py metrics smooth rerun
PYTHONPATH=src:tests uv run python scripts/profile_ranked_review.py metrics smooth dense
PYTHONPATH=src:tests uv run python scripts/profile_ranked_review.py metrics event-rich rerun
PYTHONPATH=src:tests uv run python scripts/profile_ranked_review.py metrics event-rich dense
PYTHONPATH=src:tests uv run python scripts/profile_ranked_review.py fit 1
PYTHONPATH=src:tests uv run python scripts/profile_ranked_review.py fit 2
```

The screen used LSODA with `max_step=0.01 h`. The independent AUC for an
initial bolus at zero or a unit bolus at `t` is `1 - exp(-(5 - t))` through
5 h. The event-rich model adds boluses at 1, 2, and 3 h.

| Workload | Route | Solves | Continuous segments | RHS calls | AUC absolute error |
|---|---|---:|---:|---:|---:|
| Smooth | Repeated refinement | 4 | 4 | 2,160 | 3.05e-6 |
| Smooth | Dense reuse | 1 | 1 | 540 | 3.05e-6 |
| Scheduled boluses | Repeated refinement | 4 | 16 | 2,640 | 1.11e-5 |
| Scheduled boluses | Dense reuse | 1 | 4 | 660 | 1.07e-5 |

The profiled fit used two chains, 40 warmup and 120 retained draws per chain.
It produced identical population draws, 483 group solves and 2,670 cached group
retrievals per chain using either one or two workers. Native build and compiler
identification took about 0.34 s in the parent. Parent target preparation took
about 0.015 s. With two workers, each target took about 0.029 s to prepare and
reported about 1.1 s of chain CPU time. Parent diagnostic projection took under
1 ms. A separate cold two-worker run attributed 1.48 s to ArviZ diagnostics,
including import. Summary JSON encoding took about 1.4 ms for a result under
18 kB.

Standalone runs reported peak parent RSS of 97–99 MiB for forward cases and
199–203 MiB for fitting. The operating system reports the child peak of about
131 MiB separately, including compiler processes. This is a per-process maximum.
Wall times were 5.6 s and 7.0 s for one and two workers on the measurement host.
The comparison covers one solver tolerance setting and a small fit.
