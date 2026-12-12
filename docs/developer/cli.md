# CLI Reference

The project installs a `kinedym` command through `uv`.

Commands show readable summaries when standard output is a terminal. When
stdout is redirected or piped, structured commands emit JSON. Use `--json`
for a machine-readable result in either environment, or `--text` to capture
the summary in a file. For Study and bundle operations, place the flag after
the operation, as in `kinedym study inspect decay.kstudy --json`.
`format` prints DSL source, and `editor` uses JSON for editor integrations.

Checking, formatting, source-only descriptions, and `run --list` load only
the components they need to inspect the source. Data preparation, generated
projects, and execution load their supporting runtimes when requested.

## `kinedym format`

Print formatted UTF-8 source to standard output, check its formatting, or write
the formatted source back to the file:

```bash
uv run kinedym format path/to/model.kdym
uv run kinedym format path/to/model.kdym --check
uv run kinedym format path/to/model.kdym --write
```

Use `--stdin` to format editor text without first saving it. The path remains
the source name in diagnostics. `--stdin` cannot be combined with `--write`.

`--check` and `--write` are mutually exclusive. The default command leaves the
file unchanged. `--check` exits `1` if formatting would change the file; an
already formatted file exits `0`. Lexical or block-structure errors also exit
`1`, with diagnostics on standard error and no formatted output or file changes.
File access and UTF-8 decoding errors exit `2`.

The formatter uses two spaces per block level, expands compact blocks, normalizes
token spacing, retains at most one consecutive blank line, and uses LF line
endings with a final newline for nonempty output. Comments, literal spelling,
unit text, and explicit expression line breaks are retained. Long expressions
are not automatically wrapped; use parentheses or trailing operators to wrap them.

Every result is lexed and parsed again to verify that token spelling and
block/statement boundaries are unchanged (`FORMAT001` if this check fails).
Formatting does not resolve names, check dimensions, load data, or execute a
model; use `kinedym check` for semantic validation. The Python API uses
`format_source` from `kinedym.formatter` and `SourceFile` from `kinedym.source`.
The result contains formatted `value` text or error `diagnostics`.

## `kinedym check`

Validate a DSL source file and report diagnostics.

```bash
uv run kinedym check path/to/model.kdym
```

Use `--stdin` to validate unsaved editor text while retaining the supplied path
for diagnostic locations. For example, `kinedym check model.kdym --stdin` reads
the model from standard input rather than from `model.kdym`.

The terminal view shows source excerpts, underlines, and diagnostic codes.
For errors in imported models, excerpts come from the issuing file.
Unavailable imports point to the `use` statement. Dimension errors in state
initializers, balances, and declared assignments also link to the expected
unit. The flag works with `--stdin`.

Use `--fix` to apply every machine-applicable fix to the file and then report
what remains. A machine-applicable fix is an edit that is certainly what the
source means: the unit that a literal's uses require (`CHECK117`), or the flat
balance form `d(x)/dt` for `x'` (`CHECK114`). Spelling guesses and other fixes
whose `applicability` is `maybe_incorrect` are reported, never applied. The
file is checked again after each round of fixes, CRLF line endings are kept,
and the JSON payload lists the applied edits under `fixed` (with `--text`, they
are printed before the remaining diagnostics). `--fix` cannot be combined with
`--stdin`.

```bash
uv run kinedym check path/to/model.kdym --fix --text
```

The command exits with `0` when no error diagnostics are present and `1` when
errors are found.

## `kinedym describe`

Inspect the checked, lowered program. The terminal view shows model time
units, compartment volumes, tissue connections, parameters, initial states,
derived quantities, balances, and scheduled and root actions. Named scenarios
show parameter overrides and report grids. Use `--json` for the complete
semantic IR.

```bash
uv run kinedym describe path/to/model.kdym
uv run kinedym describe path/to/model.kdym --json
```

This is a source-only view. It does not load estimation data, prepare a
dataset, run an ODE solve, or run MCMC. Estimation tasks are labeled
`resolution: source-only` so data-dependent values are not mistaken for
prepared results.

For estimation tasks, the text view also reports the likelihood family, fixed or
inferred noise declarations, sampler options, and explicit integration options.
When integration is omitted, it says `default` so the effective choice
is visible without implying that data preparation or sampling occurred.

Use `kinedym run path/to/model.kdym Fit --dry-run` to inspect one named fit,
including its effective sampler options and input bindings. Pass `--prepare` to
`describe` when you want the full source description with a prepared-data
section for its single estimation task:

```bash
uv run kinedym describe path/to/model.kdym --prepare
```

The output then adds the prepared observation outputs, converted time grid,
group counts, resolved data-derived noise scales, and solver settings. It labels
this section `prepared`. With `--json`, the resolved inputs appear under
`prepared`.

### Generated SciPy project

Use `--generate` to inspect the solver-independent IR and deterministic SciPy
files for a single-model source.

```bash
uv run kinedym describe path/to/model.kdym --generate --json
```

The JSON payload contains `program`, `generated_project`, and `diagnostics`.

### Installation capabilities

```bash
uv run kinedym describe --capabilities
uv run kinedym describe --capabilities --json
```

The JSON report gives the supported solver and sampler features, availability
conditions, executable task kinds, and formatter modes. Its `contracts`
field uses `kinedym.capabilities/v3`.

## `kinedym run`

Run a checked model or a named analysis.

```bash
uv run kinedym run examples/dsl/01_exponential_decay.kdym Default
uv run kinedym run examples/dsl/use/montecarlo.kdym --list
uv run kinedym run examples/dsl/use/montecarlo.kdym Uncertainty --dry-run
```

For a named scenario with `times` and `report` declarations, `--dry-run`
includes the merged report grid and individual output schedules. Executing it
returns the published data shape under `trajectory` alongside the scenario's
metric result. CLI bundles preserve the named scenario for replay.

The command returns structured JSON containing:

- `times`: evaluation times
- `states`: state trajectories by state name
- `outputs`: named model outputs or the selected scenario reports
- `preflight`: the effective solver, integrator, model time unit, and report
  grid. The grid includes its source, bounds, and point count. A terminal root
  event can stop execution before the final requested time.

Inspect the same plan without integrating the model with `run --dry-run`.
Readiness failures return diagnostics and exit with status 1. For a root-event
model, the plan identifies the required maximum step before integration begins.
For very large merged grids, the exact point count is available in the executed
result after the requested times have been expanded.

```bash
uv run kinedym run examples/dsl/01_exponential_decay.kdym Default --dry-run
```

The exponential decay example requests 241 points from 0 to 24 hours in its
`Default` scenario. For a direct run, use `--until` with optional `--points`
for evenly spaced samples (default 101), or use `--times` for a
comma-separated list. Both settings use the model's time unit. The list
is sorted, repeated times are combined, and the trajectory includes zero.
A direct run with neither setting reports `CLI016`. The same flags can
override the grid of a saved direct simulation in `study run`.

```bash
uv run kinedym run examples/dsl/01_exponential_decay.kdym --times 0.5,2,24
```

`run` without a task name requires one model per source. It supports stateless
models, explicit or helper-generated ODEs, scheduled events, and discrete
updates where the selected backend implements them. Named
scenario and estimation tasks can select their target model within multi-model
sources through `kinedym run path/to/model.kdym TaskName`.

Direct runs and named forward tasks share solver flags. Use `--integration scipy`
or `--integration lsoda` to select the backend. The latter uses native LSODA
for supported deterministic ODE models. `--method RK45` selects a SciPy method
and implies the SciPy backend when `--integration` is omitted. `--min-step`,
`--fixed-step`, and `--vectorized` also select SciPy when supplied without a
backend. `--rtol`, `--atol`, and `--max-step` apply to either backend.
The flags override matching forward task settings for that run. Estimation
tasks declare their solver settings in the DSL.

For root events, set `--max-step` in model time units to resolve the fastest
expected guard variation, for example `--max-step 0.05`. Adaptive event
detection looks for a sign change across each solver step; it can miss multiple
crossings within a step. Solver error tolerances alone do not bound this risk,
especially when a guard depends on time but the state changes slowly.
`--max-step` is also accepted by `run --metrics` and is distinct from
`--metric-max-step`, which controls the initial metric grid.
If a root-event solve has no finite step bound, the CLI returns error
`CLI014` in its JSON diagnostics. The Python solver raises `ValueError`.

The command exits with `0` on a successful run and `1` when parse, check, or
build errors prevent the model from running.

Dry runs and execution report warning `CLI017` when an explicitly supplied
option has no consumer, such as `--profile` on a scenario or `--method`
with fixed-step Euler. Checkpoint controls require a checkpointed estimation.

Pass `--bundle path/to/result.kresult.zip` to capture a shareable provenance
bundle. The compact default includes the model and its imported sources,
resolved inputs, command, diagnostics, results, and environment metadata.
It records the exact Kinedym version and package source SHA-256. Add
`--embed-runtime` to include the Kinedym source and native resources for
self-contained replay of the Kinedym runtime. Both modes declare
`environment-equivalent` reproducibility.

```bash
uv run kinedym run model.kdym TaskName --bundle compact.kresult.zip
uv run kinedym run model.kdym TaskName --bundle embedded.kresult.zip --embed-runtime
```

Declared ensemble and estimation data files are copied into the bundle's
`inputs/` directory with an input manifest. Missing declared files cause bundle
creation to fail rather than producing an incomplete archive.

Pass `--archive-wheels` with `--bundle` to copy matching wheels from the local
uv cache. Wheel hashes are checked against `uv.lock`; the command fails closed
if any resolved wheel is unavailable locally. Without this flag, bundles record
wheel metadata but do not copy binary wheel files.

Each bundle also includes `figures/manifest.json`, recording expected and
captured figure files.

### Scenario metrics and exports

Run a scenario by name. Use `--metrics-only` to omit its trajectory from the
result. `--output-stem` writes the declared metric tables and plots with either
result shape.

```bash
uv run kinedym run path/to/model.kdym DecayAnalysis --metrics-only --output-stem out/decay
uv run kinedym run path/to/model.kdym DecayAnalysis --metrics-only --metric-rtol 0.0002 --dry-run
```

The JSON response contains the evaluated metrics under `result` and records the
effective metric grid in `preflight`. Exports use the scenario's declared table
formats and write one PNG per supported plot declaration. Scenario `time_series` and
`facet_time_series` plots use the scenario's merged report grid when declared
and show the model's time unit on their axes. Pass
`--dose "100 mg"` to supply the administered dose used by the `clearance`
metric (`clearance = dose / auc`); without it, `clearance` evaluates to
`null`.

The metric grid refines until all available metric values converge.
`--metric-initial-intervals` sets the initial uniform interval count.
Use `--metric-rtol` (default `1e-4`) and `--metric-atol` (default `1e-8`) for
metric tolerances, independently of the ODE solver's `--rtol` and `--atol`.
`--metric-max-step` caps initial spacing in model time units and is useful for
known narrow peaks. `--metric-max-points` (default `100001`) and
`--metric-max-refinements` (default `10`) bound refinement work. Failure to
converge produces a structured diagnostic and exit status 1.

Use `--bundle` to capture the run and the exported tables and figures for replay.
The legacy `run --metrics` command remains available for scripts that use the
`scenario` JSON field, infer a single scenario, or use `--points` for its initial
grid. It retains its original solver and grid defaults.

For a legacy `run --metrics` bundle, declared plots are mandatory artifacts.
The CLI renders them in bundle staging when `--output-stem` is omitted. Bundle
creation fails if declared figures cannot be produced. Named runs write and
bundle the declared exports when `--output-stem` is supplied.

Verify a bundle after copying or unzipping it with:

```bash
uv run kinedym bundle verify path/to/result.kresult.zip
```

Use `bundle inspect` to print the manifest and integrity state without making
integrity failure the command's exit status when the manifest itself is still
readable.

Compare verified Runs with `kinedym bundle diff baseline.kresult.zip
variant.kresult.zip --text`. The report shows changes to captured model
parameters, task overrides, schedules, data checksums, solver and sampler
settings, and Run outcomes. JSON includes the same scientific comparison under
`scientific`, with both recorded root hashes, added and removed paths, changed
artifact records by path, and project and Run metadata changes at the top level.

Metric rows show the recorded values and units. For comparable numeric
parameters, overrides, scalar metrics, and ensemble or Monte Carlo summaries,
the command converts the right value to the left unit and reports the signed
difference as right minus left. A metric row explains any unavailable
difference, such as a changed expression or evaluation time, a missing value,
or incompatible units. Bundles that fail verification return the integrity
errors and a nonzero exit status.

Replay a verified execution bundle with `bundle replay`. The command
executes the archived model using the recorded solver settings and reports
whether the serialized result matches exactly. The current replay policy is recorded in
`manifest.run.comparison` as `exact-json` with zero numerical tolerances.
Replay runs in a fresh Python process. A compact bundle requires an installed
Kinedym with the captured version and source fingerprint. If the runtime is
missing or differs, replay exits before starting the solver and reports the
expected runtime. A self-contained bundle uses its embedded source and version
metadata. Both modes use the replay environment's Python and dependencies.
Use `--rtol` and `--atol` to permit bounded floating-point drift; both default
to zero, preserving exact JSON comparison.
Mismatch reports include up to 50 nested JSON-path differences.
For metric analysis bundles, replay compares generated table and figure hashes and
reports each artifact under `artifacts`.
Estimation replay restores the bundled datasets beside the archived model and
compares the prepared plan and scientific result. The comparison excludes
elapsed times and rates derived from elapsed time. A completed fit can match
under the strict health policy even when the fit failed the inference gate.

Scenario, Monte Carlo, ensemble, sensitivity, and estimation tasks can be
listed with `kinedym run <source> --list`, inspected with `--dry-run`, and
executed by name.

```bash
uv run kinedym run path/to/model.kdym Drivers --kind sensitivity
uv run kinedym run path/to/model.kdym Replay --kind ensemble
```

Continuous ODE Monte Carlo, ensemble, Sobol and Morris tasks use native LSODA
and reuse the compiled model across parameter rows. Use `--integration scipy`
to select SciPy. In Python, pass `solver_options=ScipySolverOptions()`.
In Workbench, set `Solver backend` to `scipy` under Numerical settings.

```bash
uv run kinedym run path/to/model.kdym Drivers
```

A forward dry run checks the selected solver, metric-time requirements, and
evaluation budget before running the task. Ensemble dry runs parse and identify
the actual parameter CSV, including its columns, row count, and content hash.
Repeated analyses resolve metric times per member. A named scenario reports its
nominal metric times after applying parameter overrides. Its integration block
supplies the solver settings, and `--max-step` can override the declared bound.

```bash
uv run kinedym run examples/dsl/forward_tasks/decay.kdym Replay --dry-run
```

The result records the same preflight. An ensemble bundle captures the selected
parameter CSV and restores it at the declared path during replay.

Forward task commands accept `--max-step` in model time units. Root-event
models require a finite bound. An ensemble CSV path resolves relative to the
source file. Estimation tasks set their step bound in
`integration = scipy(max_step = ...)` or
`integration = lsoda(max_step = ...)` and can be executed explicitly with:

```bash
uv run kinedym run path/to/model.kdym fit --kind estimation
```

An estimation dry run prepares the selected fit's data and integration settings
before any sampling. It reports which files were loaded, how their columns
were bound, the observation grid in model time units, and the sampler and
integrator. Missing files and invalid columns produce an error.

```bash
uv run kinedym run examples/estimation/flat_decay.kdym Fit --dry-run
```

The result records the same preflight. An estimation bundle includes the data
used by the selected fit and verifies those files against the preflight hashes.

Use `--workers N` for concurrent estimation chains or replicated Sobol
scrambles. The default is one worker. Estimation requires at most one worker
per chain. Replicated Sobol preflight reports the requested count and the
effective count, capped at the number of scrambles. Use the declared
scramble design or provide its two budget flags. `--sobol-workers` is an
alias for replicated Sobol.

Estimation checkpoints are available for native random walk, DEMetropolisZ,
NUTS (including joint adaptation and `auto_mass`), static HMC and randomized
HMC with one or more workers. A resumed run may use a different worker count:

```bash
uv run kinedym run path/to/model.kdym Fit --kind estimation --checkpoint fit.kcheckpoint --checkpoint-every 100
uv run kinedym run path/to/model.kdym Fit --kind estimation --checkpoint fit.kcheckpoint --checkpoint-every 100 --resume
```

The second command checks the full prepared target and settings before loading
the saved chain state. Use the same `--checkpoint-every` interval when resuming.
Checkpointed results omit pointwise log likelihood by default. Add
`--retain-log-likelihood` to both commands to compute it from retained draws
after sampling. For adaptive stopping with `max_draws`, set
`--checkpoint-every` equal to the sampler's `draws` round size. See
[analysis backends](analysis_backends.md) for sampler limits and the
trusted-file requirement, and
[Choosing an estimation sampler](../sampler_selection.md) for which kernel
to name. Kinedym does not select a sampler automatically; the default is NUTS.

The result contains the canonical posterior summary, diagnostics, sampler
telemetry, and fit-quality status. Add `--bundle` to archive that summary with
the existing provenance bundle; the bundle also includes compressed posterior
draws at `results/tables/samples.npz`. Where a backend exposes them, the archive
preserves chain-by-draw population, hierarchy, noise, node, sampler-statistic,
pointwise-log-likelihood, and adapted inverse-mass-matrix arrays. The JSON
summary records sampler health, initialization cost, evaluation/cache counts,
sampling time, and bulk/tail ESS per second without embedding large arrays.
Structured execution results with an `ok` field report their verdict in
`outcome`. The verdict determines both `ok` and the exit code.

| `outcome.status` | Meaning | Exit code |
| --- | --- | --- |
| `succeeded` | The run completed and nothing blocks using its result. | `0` |
| `unqualified` | An estimation completed but its inference failed the convergence qualification. The posterior is kept for review. | `1` (strict), `0` (advisory) |
| `failed` | The run did not produce a usable result, including a failed bundle write. | `1` |

`ok` is `true` exactly when the exit code is `0`. Invalid command syntax
reported by the argument parser exits `2`. `outcome.reasons` lists error
messages for `failed` and, for estimation, the sampler-health reasons and
exploratory quality screen warnings. An estimation also records
`outcome.health_policy`. A fit without a health decision succeeds with the
reason "inference qualification was not assessed".

An estimation task's sampler declares a named inference profile
(`smoke` -- today's defaults, or `release` -- at least four chains, held to
the same R-hat/ESS/MCSE thresholds), plus optional per-fit threshold
overrides: `sampler = nuts(profile = release, r_hat_threshold = 1.01, ...)`.
`smoke` is also the default when a task declares no profile at all, so
existing scripts and CI are unaffected until they opt in. The resolved
profile -- including which fields were explicitly overridden -- is recorded
on the result under `inference` and therefore in the JSON summary and any
bundle. `--profile {smoke,release}` overrides the task's declared profile
from the command line without editing the source file.

`--health-policy` controls the exit status of an `unqualified` estimation.
The reasons are in `outcome.reasons`; the full diagnostics are in
`result.diagnostics.health`.

- `strict` (default): exit `1` when the health gate fails, while still writing
  the full result payload and any requested bundle. Automation can reject an
  unqualified fit without losing the diagnostic output.
- `advisory`: report `outcome.status: unqualified` and exit `0`. Specify this explicitly for exploratory runs that should
  complete despite a failed health gate.

The dosed decay example binds the observation CSV and per-individual dose CSV
before sampling. The preflight lists both file hashes and shows the dose row
count and column mappings. Its small sampling budget is for demonstrating
input binding.

```bash
uv run kinedym run examples/estimation/dosed_decay.kdym FitDosedDecay --dry-run
uv run kinedym run examples/estimation/dosed_decay.kdym FitDosedDecay --health-policy advisory
```

## `kinedym import-mcsim`

Translate a deterministic, Monte Carlo, SetPoints, or supported MCMC GNU MCSim
model/input pair:

```bash
uv run kinedym import-mcsim model.model simulation.in --time-unit h
uv run kinedym import-mcsim model.model simulation.in --output translated/model.kdym
```

The JSON payload contains `translation.dsl`, suggested run settings,
`translation.files` auxiliary artifacts, and structured `MCSIM...` diagnostics.
With `--output`, the command writes the `.kdym` file and generated auxiliary
files beside it, and includes their paths in `written_files`. Existing files
require `--force` to replace them. The command exits `0` only when emitted DSL
passes the current Kinedym compiler and requested files are written. See
[MCSim Import](mcsim_import.md) for exact and approximate mappings.

## `kinedym editor`

Editor integrations use `editor rename-import` to verify edits to an imported
model alias. It accepts a zero-based character offset, a replacement name, and
unsaved source through `--stdin`. The response contains the verified JSON edits.

JSON diagnostics include a `category` when the failure is classified as
`source`, `input_binding`, or `solver`. If a completed fit fails the strict
inference policy, `failure_category` is `qualification` alongside the
existing health gate and execution status.
