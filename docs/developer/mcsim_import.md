# MCSim Import

Kinedym includes a transpiler for a GNU MCSim model file plus its simulation
input file. The [Workbench example library](../gui/example-library.md) includes
translated and hand-adapted examples.

## CLI

```bash
uv run kinedym import-mcsim model.model simulation.in --time-unit h
uv run kinedym import-mcsim model.model simulation.in --output translated/model.kdym
```

With `--output`, the command writes the `.kdym` source and any generated data
files beside it. It creates the output directory if needed and refuses to
replace any existing file unless `--force` is supplied. Without `--output`, it
only returns the translation as JSON. The JSON response also includes
`written_files` when `--output` is used.

The command returns JSON with:

- `translation.dsl`: compiler-validated Kinedym source;
- `translation.runs`: one suggested SciPy configuration per translated model;
- `translation.files`: generated auxiliary files, including normalized MCMC CSV;
- `translation.compatibility_version`: the MCSim source-semantics profile
  (currently `6.2.0`, not an autodetected version of the supplied files);
- structured `MCSIM...` diagnostics.

Each deterministic or Monte Carlo `Simulation`/`Experiment` becomes a separate
Kinedym model so local overrides retain their meaning. Hierarchical MCMC leaves
become groups in an estimation task for each independent cloned root branch,
with generated CSV data sources.

Deterministic, Monte Carlo, SetPoints, and estimation models have a named
`<model>_Trajectory` scenario. It stores the translated solver settings and the
`Print` or `PrintStep` grid for a nominal run. When outputs have different
schedules, each report keeps its own times and the solver uses their union.
The Monte Carlo and SetPoints tasks carry their own sampling inputs and point
metrics. Estimation takes its observation times and grouping from its data
sources. Use `kinedym run translated/model.kdym --list` to find the task, then
pass its name to `run`.

The Python API is:

```python
from kinedym.mcsim_import import import_mcsim

result = import_mcsim("model.model", "simulation.in", time_unit="h")
if result.ok:
    dsl = result.value.dsl
    auxiliary_files = result.value.files
```

## Deterministic Subset

Supported scalar deterministic constructs are:

- `States`, `Inputs`, and `Outputs`;
- global parameter/default assignments;
- `Initialize`, `Dynamics`, and `CalcOutputs`;
- `dt(state)` definitions and derivative references;
- constant simulation overrides and `StartTime(0)`;
- `Print`, `Prediction`, and `PrintStep`;
- `Integrate(Lsodes, ...)`, `Integrate(Cvodes, ...)`, and `Integrate(Euler, ...)`;
- scalar arithmetic, comparisons, simulation time, and shared math functions;
- `pow(base, exponent)`, translated to a grouped `^` expression, including
  nested calls and compound arguments;
- scalar conditional expressions (`condition ? true : false`), including nested
  conditionals, translated to `select(...)`.

The importer also normalizes C numeric spellings such as `5.` and `5.e2` to
`5.0` and `5.0e2` for the Kinedym expression parser. `pow` requires exactly two
nonempty arguments; invalid calls receive a source-located `MCSIM002` diagnostic.

`Lsodes` maps to SciPy LSODA and `Cvodes` maps to SciPy BDF. These are explicit
analogs, not algorithm identity. The trajectory scenario and the run metadata
both carry the translated solver settings, including Euler's fixed step.

## Events And Forcing Shortcuts

`Events(state, n, times..., operations..., values...)` assigned to a declared
Input becomes `n` scheduled Kinedym state resets. `Add`, `Multiply`, and `Replace`
are supported, including array component targets. Times and values can reference
parameters. The count must be a positive integer literal, all three lists must
have that length, and times must be nonnegative and strictly increasing within
each input. Ordering checks are made at import when the times are numeric or
direct numeric parameter references; valid ordering remains a precondition for
other parameter expressions or subsequent parameter overrides.

The 6.2.0 compatibility profile preserves input declaration order for simultaneous
resets, applies resets at time zero, and excludes resets at the final report
time. Parameter-dependent terminal times are guarded in the emitted schedule.
The scheduling input's numeric value is zero, including at event times, as
confirmed by the captured/live 6.2.0 oracle in
`tests/fixtures/mcsim/events_boundary_order`. This differs from the manual's
description of a unit spike. Numeric derivatives are expressed per chosen clock
unit, and references to MCSim's numeric `t` use `t / 1 [time_unit]`.

The importer preserves MCSim forcing semantics and applies `--time-unit` to
periods, rates, offsets, exposure durations, and schedule times:

| MCSim | Kinedym |
| --- | --- |
| `PerDose(m,p,t0,d)` | `repeat(pulse(m, duration=d), every=p, start=t0)` |
| `PerExp(m,p,t0,k)` | bounded `exponential` inside `repeat` |
| `PerTransit(m,p,t0,k,n)` | bounded `transit` inside `repeat` |
| `NDoses(n,m...,t...)` | `sequence` of additive `step` changes |
| `Spikes(n,m...,t...)` | `sequence` of `impulse` shapes |

`NDoses` remains held after its final transition. `Spikes` is an exact-time
forcing value, not a state impulse. MCSim ignores a spike at the final simulation
time while Kinedym reports an exact final-time match, so such translations emit
`MCSIM104`.

## Compile-time Arrays

One-dimensional state, input, output, and parameter arrays are expanded to
MCSim's scalar underscore names: `x[2]` becomes `x_2`. A declaration `x[2]`
declares only component two; `x[0-3]` declares four components with inclusive
bounds. Parameter components can be declared separately or initialized in a
range. Bare parameter declarations receive the original zero default.

Ranges in `Initialize`, `Dynamics`, and `CalcOutputs` assignments are unrolled.
The running bracket index `i` is bound to each left-hand component, including
singleton assignments such as `dt(x[1])`. Bracket expressions support integer
`+`, `-`, `*`, `/`, and parentheses, with C integer division toward zero.
Both bracket references and existing underscore aliases remain usable.

Simulation assignments, `NDoses`/`Spikes`/`Events` argument ranges, and
`Print`/`Prediction`/`PrintStep` report ranges are expanded too.
Statistical calls should name individual components rather than
array ranges. Bounds must be nonnegative integer literals; dynamic indices,
undeclared components, multidimensional arrays, and declarations exceeding
100,000 components receive diagnostics. Array model derivatives use the same
numeric-clock normalization as imported reset models.

## Forward Monte Carlo

`MonteCarlo` plus global `Distrib` declarations becomes one Kinedym
`montecarlo` task per simulation. Every MCSim printed output/time pair becomes a
point metric. Dependent distribution arguments remain parameter expressions;
Kinedym validates and topologically orders them.

Simulation assignments take precedence over global `Distrib` declarations, as
in MCSim; suppressed distributions emit `MCSIM105`. Call
`run_monte_carlo(..., solver_options=translation.runs[i].solver_options())` to
apply translated `Lsodes`, `Cvodes`, and Euler settings. `MCSIM106` makes this explicit
because solver configuration is run metadata rather than Monte Carlo task DSL.

Supported mappings include:

| MCSim | Kinedym |
| --- | --- |
| `Uniform`, `LogUniform` | `uniform`, `loguniform` |
| `Normal`, `Normal_v`, `Normal_cv` | `normal` with SD conversion |
| `LogNormal` | `lognormal(gm =, gsd =)` (geometric mean / SD, verbatim) |
| `LogNormal_v` | `lognormal(meanlog =, sdlog =)` (log-variance converted) |
| `TruncLogNormal`, `_v` | `trunclognormal` with natural-scale bounds intact |
| `TruncNormal`, `_v`, `_cv` | `truncnormal` with SD conversion |
| `Beta` | scaled `beta` |
| `Gamma`, `Chi2`, `Exponential` | `gamma`/`exponential` |
| `HalfNormal`, `HalfCauchy` | same family |
| `Poisson`, `Binomial` | same family |
| `Cauchy`, `StudentT` | `cauchy`, `student_t` |
| `NegativeBinomial`, `BinomialBeta` | `negative_binomial`, `binomial_beta` |
| `GenLogNormal`, `Piecewise` | `genlognormal`, `piecewise_density` |
| `TruncInvGamma` | `truncinvgamma` |

MCSim `LogNormal(gm, gsd)` maps to Kinedym Monte Carlo
`lognormal(gm = <gm>, gsd = <gsd>)` with no arithmetic: Kinedym's `gm`/`gsd`
pair *is* a geometric mean and geometric SD. `LogNormal_v(gm, logvar)`, whose
second argument is a log-scale variance, becomes
`lognormal(meanlog = log(<gm>), sdlog = sqrt(<logvar>))`.

The bundled MCSim `random_numbers` catalog now translates and executes all 25
distribution examples. The source profile also recognizes `NegativeBinomial`,
which is absent from that catalog. Kinedym samples equivalent distributions,
but its random stream and sampling algorithms do not reproduce MCSim draws
bit for bit. `UserSpecifiedLL` is a user-defined likelihood callback, not a
forward random sampler, and cannot be translated without its implementation.

## SetPoints Replay

`SetPoints(output, input, nRuns, parameter...)` becomes a Kinedym `ensemble`
task. The importer reads the MCSim table relative to the `.in` file, skips its
header and leading row-index column, takes the requested number of rows (or all
rows for `nRuns = 0`), and emits a named-parameter CSV alongside the DSL. The
command line `--output` option writes both files. Pass the matching
`translation.runs[i].solver_options()` when executing `run_ensemble` to apply
the translated solver settings.

Additional `Distrib` statements become an ensemble `vary` block. Each input row
is read first, then distributions are sampled in declaration order. A draw can
replace a file parameter or add a parameter; its arguments can reference file
parameters and earlier draws. Each simulation receives the same sampled row.
The generated tasks use seed `20260905`; changing all tasks to the same seed
preserves their shared draws. `MCSIM111` identifies the PCG64 stream difference
from MCSim. Individual random values need not match across engines.

As in native MCSim, `Distrib` must follow `SetPoints`, and a distribution cannot
reference its own target. Repeated Distrib targets and parameters assigned again
inside a Simulation remain rejected. A generated ensemble retains the final
sampled values in its result table. The original `perc.setpoint.in` now converts
and both exposure experiments execute.

## Hierarchical MCMC

The importer supports flat and nested continuous MCMC models, including signed
Normal hierarchies, multiple fitted parameters, inline `Print`/`Data`, and
multiple Normal, lognormal, or Binomial observation likelihoods. The importer
emits a named Kinedym hierarchy from anonymous MCSim level paths and normalized
CSV files with hierarchy labels, times, and observations. Each file has a
`source` block with a `time` binding in the selected model clock, `observe`
bindings in `unitless`, and `id` bindings for the hierarchy levels. A single
`likelihood` block holds the shared defaults and the settings for each output.
The estimation task uses `random_walk` and the translated integration
configuration (LSODA by default).

Supported scalar prior/conditional families are `Normal`, `Normal_v`,
`Normal_cv`, `LogNormal`, `LogNormal_v`, `TruncNormal` and its variance/CV forms,
`Uniform`, `LogUniform`, `Gamma`, `InvGamma`, `Exponential`, `HalfNormal`, `HalfCauchy`, and
`Chi2`. Variances become `sqrt(...)` expressions, Gamma uses shape/rate, and
inverse Gamma uses shape/scale. Both truncated-lognormal forms retain their
natural-scale bounds and normalized densities by default.

The forward distribution catalog is broader than the MCMC importer. MCMC still
rejects `Beta`, `Cauchy`, `StudentT`, `GenLogNormal`, `Piecewise`,
`TruncInvGamma`, `Poisson`, `Binomial`, `NegativeBinomial`, and `BinomialBeta` as
priors or hierarchical conditionals. Some of these have Kinedym equivalents in
one context but need additional density, support, or hierarchy work before an
MCSim posterior can be translated faithfully.

`LogUniform(lower, upper)` MCMC nodes emit
`mcsim_loguniform(lower = ..., upper = ...)`. This explicitly preserves GNU
MCSim 6.2.0's density `1 / (x * (upper - lower))`, including sampled bounds.
It differs from the normalized `loguniform` prior's
`1 / (x * log(upper/lower))`. Replacing one with the other changes posterior
weights when bounds are sampled. Forward Monte Carlo still uses the normalized
log-uniform sampling law, as MCSim does. Both bounds must be finite, strictly
positive, and ordered. A live fixture with sampled bounds and observation-error
scales replays the complete native target in `tests/test_mcsim_loguniform.py`.

Each cloned top-level MCSim branch becomes a separate Kinedym estimation task.
The generated task retains that branch's population and variance parameters and
uses named conditional levels, so branch and node posteriors can be compared
without pooling independent MCSim clones.

Hierarchy expansion retains the source order of `Level` and `Simulation`
children and resolves sampled dependencies before emitting conditional rows.
The supported profile follows GNU MCSim **6.2.0**, including its lookup behavior:
earlier sampled declarations at the same instance take precedence; when a name
is repeated across multiple ancestor instances, the outermost matching ancestor
wins. This is not always Kinedym's nearest-ancestor `parent(...)`. The importer
selects `population(...)`, `parent(...)`, or `at(...)` according to the resolved
site. Captured and optional live `-D=print-hierarchy` tests check this behavior.

Parameters occurring only at group levels no longer receive an invented
population prior. Every declared supported population prior is retained once,
including separately named variance parameters. Conditional expressions and
effective likelihoods are checked across all leaves, rather than copied from
the first branch without verification.

Same-level dependencies among top clones are represented by a singleton group
factor, since dependent population priors are not current DSL syntax. Unequal
child counts and skipped sampling levels are supported when each parameter's
sites form a complete set of groups at the levels where it occurs. Empty levels
do not create artificial random effects. Direct simulations and nested branches
can coexist under the root when they are independent components.

Numeric fixed assignments inherit through Level blocks. Differences in unfitted
scalar parameters become CSV-backed `covariates` where the DSL can preserve them.
Independent branches may use separate generated models for differing shared
conditions. Varying state/input assignments, initialized parameters, and
parameters with dependent parameter defaults remain rejected.

Likelihood sampled references are resolved separately from physical model
assignments. Fixed overrides of sampled sites remain rejected: MCSim retains a
density contribution for the fixed value, so removing that sampling site would
not generally preserve the target. The `Data(y)` and bare `y` likelihood target spellings are
both accepted. Inherited likelihood redefinition is rejected for the 6.2.0
profile after a live probe reproduced a source-program crash.

Each observed output receives its own DSL likelihood settings, including its
error family and scale. Hierarchical tasks use separate CSV sources per output,
preserving different observation schedules and the `-1` missing-data sentinel.
A simulation can have an entirely missing output if another output retains its
observations and sampling sites. An output missing throughout the whole branch
is currently rejected. Flat single-simulation tasks use one CSV and require
aligned nonmissing observation times across outputs.

`MCSIM103` records sampler differences: adaptation, thinning, and random streams
do not map exactly. Restart parameter initialization and prediction-only mode 1
are supported below. Other MCMC modes remain rejected. External observation
files are supported as described below.
Kinedym uses natural coordinates for signed group values and log-value
coordinates for positive group values. Named MCSim
log-variance parameters are retained and converted to log-scale standard
deviations during hierarchy assembly.

### Binomial observations and sampled scales

`Likelihood(Data(R), Binomial, Prediction(P), Data(N))` maps count observations
`R` to predicted probability `P`, with the matching `N` values in a generated
trial-count column. A fixed nonnegative integer trial count is also supported.
Data lengths must match the report schedule for `P`. Retained observations and
trials must be integers satisfying `0 <= R <= N`; missing observations (`-1`)
remove the corresponding trial row as well. No observation-noise parameter is
introduced for a Binomial likelihood. Multiple simulations sharing only
population parameters retain group labels and covariates without gaining random
effects. The original bundled Binomial MCMC example converts and executes.

Normal and lognormal likelihood scales may reference an existing sampled model
parameter. The emitted per-output `noise` binds to that parameter's current
value, including group-specific values, rather than introducing another prior:

| MCSim likelihood | Kinedym per-output noise |
| --- | --- |
| `Normal, Prediction(y), sd` | `sampled(sd)` |
| `Normal_v, Prediction(y), variance` | `sqrt(sampled(variance))` |
| `LogNormal, Prediction(y), gsd` | `log(sampled(gsd))` |
| `LogNormal_v, Prediction(y), logvariance` | `sqrt(sampled(logvariance))` |

The original parameter names, priors, hierarchy, and shared dependencies are
retained. Nonpositive or nonfinite resulting scales reject the proposal.
These bindings currently require `random_walk()`; compiled
observation kernels fall back to the parameter-aware evaluator. A likelihood
reference to a shadowed ancestor sampling site uses explicit source-site
lowering, preserving the MCSim parent binding. Arbitrary inline scale
expressions are not accepted; model-computed scales can use `Prediction`.

`tests/fixtures/mcsim/likelihood_scales` captures a live 6.2.0 run with shared
log-variance and group-specific Normal SDs. Tests replay its complete prior and
observation densities and compare the bundled Binomial example's saved
likelihoods. The bundled probit input also translates as one shared fit; its
saved MCSim prior and observation densities are replayed in regression tests.
All six bundled butadiene MCMC inputs now translate and prepare. Short native
traces additionally check their densities with tight solver tolerances. Those
comparisons explicitly account for the existing constant `log(2)` difference
per fixed-scale HalfNormal prior; they do not claim posterior convergence.

### Simulation-specific inputs

Simulations in a shared fit can use different scalar inputs, forcing schedules,
state initial values, and fixed parameter values. Generated covariate columns
retain each simulation's values. A generated simulation selector chooses its
forcing expressions, and only the selected schedule contributes forcing
discontinuities. Reset events retain the original simulation's final report
time, including MCSim's exclusion of events at that boundary.

Fixed overrides precede `Initialize`; generated initial-value parameters retain
that order for differing state values and initialized parameters. Global defaults
that depend on overridden values retain their values from model initialization.
General imperative initialization, such as forward references to values changed
later in the block, and sampling parameters rewritten by `Initialize` are not
validated by this lowering. MCSim names that Kinedym reserves, such as an input
named `time` or `reset` or a variable named `select`, are renamed with an
`MCSIM109` warning: inputs become `mcsim_input_<name>` and other variables
`mcsim_<name>`. Calls such as `exp(...)` keep their function names.

### Jacobian handling

Model-file `Jacobian` blocks are omitted with a source-located `MCSIM108` warning;
the solver computes numerical Jacobians. This includes callback bodies containing
raw C. `Integrate(Lsodes, ..., 2)` also reports that the requested user Jacobian
is replaced by numerical differentiation. Callback code is not executed, so any
side effects beyond computing derivatives are not preserved. Raw `Inline` code
in other model sections remains unsupported.

The bundled `perc.lsodes.in`, `perc.cvodes.in`, `perc.ndoses.in`, and `perc.vect.ndoses.in`
trajectories are compared with their captured MCSim outputs, and a decay model
checks the fallback against the analytic solution.

### Validation scope

The translated-example validation audit in `tests/mcsim_comparison/README.md`
distinguishes output comparisons, conditional density replay, distribution
checks, and unresolved end-to-end fits. In particular, the original ACAT input
reports an undefined absorption ratio at time zero; MCSim prints NaN and Kinedym
rejects it. Probit's densities match captured MCSim rows, and its random-walk
initializer now searches up to 1,024 population-prior draws for a finite
likelihood before MAP optimization when the default center is invalid. This
uses the separate initialization random stream and leaves the target unchanged.
An impossible likelihood stops with a clear error. Probit starts reproducibly,
but a short four-chain run still mixes poorly; initialization success is not
posterior convergence. These cases are not claimed as fully validated GUI fits.

### Truncation compatibility

`TruncLogNormal(gm, gsd, lower, upper)` maps to
`trunclognormal(gm =, gsd =, lower =, upper =)`. The `_v` form converts log-space
variance to `sdlog = sqrt(...)`. Population priors and hierarchical conditionals
retain the bounds and their parameter-dependent normalization, including sampled
mean, variance, and bound references. Forward Monte Carlo uses the same exact
mapping. Truncated Normal also retains its bounds.

To reproduce the earlier importer behavior explicitly:

```bash
uv run kinedym import-mcsim model.model simulation.in --allow-truncation-approximation
```

Or pass `allow_truncation_approximation=True` to `import_mcsim`. This option
replaces truncated lognormal nodes with unbounded lognormal distributions.
Every affected clone receives an `MCSIM107` warning identifying its source
location, full instance path, and dropped bounds (including resolved sampled
bound references). It does not enable other unsupported constructs. Omit this
option to obtain exact truncated distributions. Keeping the option explicitly
requests the historical approximation, not the exact source target.

The bundled linear inference inputs now fold their fixed zero-spread
`NormalRandom` calls to deterministic means. Their original Normal hierarchies
therefore translate without editing the structural model.

Sparse per-parameter layouts, mixed simulation depths, branch-specific
conditional distributions, and fixed sampled sites use the explicit source-site
lowering below. A single observed output must still use one residual family
(Normal or lognormal) across simulations; its scale may vary. Entirely missing
simulation groups and sampled instances with no simulation descendants remain
rejected so their density terms cannot disappear during CSV loading. See the
[language reference](../language/structured_block_syntax.md).

## External MCMC observations

The third MCMC argument may name an external observation file. Relative paths
resolve beside the MCSim input file. GNU MCSim 6.2.0 skips the first header line
unconditionally, then reads whitespace-separated numbers in source simulation
order, print-output order, and each output's report-time order. Line boundaries
in the numeric stream are irrelevant. This is not a CSV format.

The importer follows that ordering, including multiple outputs, unequal report
schedules, `-1` missing observations, and external values taking precedence over
inline `Data` statements. Legacy `Distrib(output, ...)` declarations become
likelihoods. A copy of the raw external file is emitted alongside the generated
observation CSVs. Missing/unreadable files, nonnumeric/nonfinite values and
incorrect value counts produce explicit diagnostics. The importer also rejects
extra trailing values, which native MCSim would leave unread.

## Restart parameter initialization

The second MCMC argument may name a restart file, resolved beside the input.
Like native `ReadRestart`, the importer skips the header, ignores each row's
first field, reads parameter values in depth-first source-site declaration
order, ignores trailing fields, and retains the last row. Header names do not
control binding. Missing files, empty traces, short rows, and nonnumeric or
nonfinite parameter values receive explicit diagnostics.

Each source site gets an explicit singleton conditional with a natural-scale
`initial` value, mapped in `*_mcsim_sites.json`. Positive values are transformed
to log coordinates by the runtime. The raw restart file is copied into the
generated files. Conditioned sites retain their fixed value without a sampling
coordinate; a conflicting restart value is rejected explicitly. Initial values
outside prior/conditional support fail when constructing the sampling target.

Generated samplers set `initialize_from_map = false`, so the first sampling
position is the imported vector. `MCSIM110` explains that this starts a new
Kinedym run: source iteration numbers, adaptation/covariance history, kernel
files, and random state are not restored. Mode 2 (vector MCMC) and
tempered/optimization modes remain unsupported. The original
`linear.H.MCMC3.in` translates with restart initialization.

## Prediction-only MCMC mode 1

Mode 1 reads the last restart row and emits one fixed-parameter model and
forward `scenario` per source simulation. It performs no MCMC sampling,
MAP optimization, likelihood evaluation, or observation-noise draws. The
generated scenarios carry the report grids, translated solver settings, and
point metrics for all source report times, including asynchronous outputs.
Run the named scenario in the CLI or Workbench for both the trajectory and
metrics. Use `run_scenario_task(model, task)` for the metric results in Python.
`MCSIM112` identifies this forward execution path.

Resolved source bindings preserve shared ancestors, shadowing, fixed overrides,
simulation inputs and the supported `Initialize` semantics. Native restart
bounds are checked without evaluating prior densities; inclusive endpoints
(including zero) remain valid. Fixed assignments take precedence over the
read-in value when the source simulation runs, as in native `PrintExpt`.
Unlike sampling initialization, mode 1 can therefore retain a different raw
restart value for a fixed site and still apply the fixed structural value.

`*_prediction_observations.csv` retains source level, simulation, output, time,
and matching Data values. Missing Data fields remain blank; `-1` values are
retained. Native mode 1 matches Data names to printed output names, so a printed
Binomial probability `P` does not gain the count `R` as its Data column.
`*_mcsim_predictions.json` additionally preserves every Data vector, including
unprinted Binomial counts/trials, source-site restart values, and each
simulation's bindings. External observation files follow the same existing
source ordering and precedence rules. A restart file is required.

Fresh MCSim 6.2.0 captures validate all 11 predictions from `binomial.fit.in`,
all 180 from the twelve `perc.fit.in` simulations, and twelve authored staged
initialization/forcing values. These comparisons use `rtol=1e-5, atol=1e-8`,
allowing native printed precision and solver differences. They validate
forward predictions at the saved vector, not posterior convergence. Current
original-input conversion coverage is 49/60.

## Conditioned parameters and sparse source hierarchies

A sampled source parameter overridden by a fixed assignment retains its source
density, evaluated at the fixed value. It creates no sampling coordinate and
has no coordinate-transform Jacobian. Parent distributions and downstream
conditional densities therefore remain part of the same joint target. A deeper
structural override does not fix an ancestor sampling site unless MCSim itself
marks that site fixed.

The DSL expresses a fixed conditional value with, for example,
`joint ~ normal(mean = at(mu, joint), sd = 2, conditioned = 1.5)`.
`conditioned` accepts a finite constant expression, with units converted into
the parameter's units. It cannot reference a sampled parameter. Conditioned
terms currently require Kinedym's random-walk sampler; compiled likelihood
targets and native gradient samplers reject them explicitly.

Where the dense hierarchy cannot express the source layout, the importer emits
one uniquely named parameter per actual MCSim instance on a shared singleton
factor. An additional simulation factor and selector bind each model parameter
to its applicable sampled or fixed value. Missing source nodes retain model
defaults rather than gaining invented latent variables or priors. Shared
ancestors remain shared, and mixed depths and different conditional families,
arguments or observation scales can coexist in one target.

`*_mcsim_sites.json` maps each generated parameter back to its original MCSim
column (such as `B(1.1)`) and records fixed values. These translations are more
verbose and have less local prediction-cache reuse than dense translations.
They select the random-walk sampler. Likelihood scales bind to their exact
source site, including a fixed site or an ancestor shadowed by a deeper sample;
the generated model computes per-simulation variances for those bindings.

The original `linear.MCMC3.in`, `linear.H.MCMC2.in`, and `err_in_var.in` now
translate. Fresh native reference traces compare their prior and likelihood
densities; this does not establish posterior convergence for those models.

## Units

MCSim has no dimensional metadata. The importer writes a bracketed model clock
such as `time_unit = [h]` and marks each `state` as `[unitless]`. Parameters
and algebraic expressions use `param` and `let`, with units inferred where
the source provides enough information. The importer emits `units = none`
to opt out of dimensional checking, including `CHECK117` warnings on
unannotated parameters. Every successful import emits `MCSIM101`. To enable
dimensional validation, add scientifically correct units and remove `units = none`.

## Prediction-dependent observation scales

Normal and lognormal likelihoods can use `Prediction(scale_output)` for their
scale argument. The importer emits `prediction(scale_output)` in the per-output
noise binding, with the same `sqrt` and `log` conversions listed for sampled
scales above. Scale outputs may depend on current fitted parameters, states,
forcing inputs, and other derived values. They are evaluated at each observation
row using that row's simulation inputs and group parameters. A scale need not
also be an observed outcome. Nonpositive or nonfinite scales reject a proposal
without changing the accepted prediction cache.

These bindings use the Kinedym random-walk sampler. Ordinary, prepared, cached,
and native ODE prediction paths share the same observation densities; compiled
likelihood targets and gradient samplers do not yet support these bindings.
The original `1cpt.MCMC5.in` now translates and runs, including its two
simulation-specific doses and concentration/AUC scale outputs.

## Random model output functions

`NormalRandom(mean, sd)` and `UniformRandom(lower, upper)` are supported in
`CalcOutputs`. The generated DSL uses `normal_random` and `uniform_random`.
Normal SDs are translated with `abs`, preserving MCSim's distribution even when
a computed SD is negative. Uniform bounds must be finite and ordered.

Forward execution draws once per requested output row, using a run-local NumPy
PCG64 stream. `evaluate_outputs(..., seed=...)` selects the stream; the default
seed is zero. GUI direct simulations use that reproducible default and record
it in the run snapshot. Monte Carlo runs derive independent output streams per
member from the task seed, separately from parameter sampling. Ensemble rows
use their row index as seed. Dependent outputs share each row's drawn values.
Point metrics are supported; curve summaries of random outputs are rejected
because adaptive grid refinement would change the sampling process.

Self-references inside random function arguments use the previous output row,
initially zero, through `previous_output(name)`. This preserves the lagged noise
scale in the bundled noisy one-compartment example. Draws therefore depend on
the requested report grid, but never on internal ODE step counts. Different
engines, dependency ordering, and skipped zero-spread draws give different
individual variates; agreement is statistical, not stream-for-stream.

Fixed zero-spread calls are folded before inference. Sampled parameters and
Monte Carlo/SetPoints parameters are excluded from this proof, so an initial
zero value does not remove sampled noise. Active random outputs in MCMC are
rejected: structural randomness is not an observation likelihood. Random
functions cannot drive dynamics, initial states, or parameters. Random output
models with events/discrete updates and other MCSim random function families
remain unsupported.

Generated SciPy modules expose `evaluate_outputs(solution, ..., seed=...)` for
batch output evaluation, retaining lag state across rows. A standalone
`outputs(time, values, ..., seed=...)` call starts a fresh stream and lag state.
Stochastic generated modules require Kinedym's small output-runtime module in
addition to their usual NumPy/SciPy dependencies.

## Unsupported Constructs

The importer rejects dynamic/multidimensional arrays, nonzero
`StartTime`, raw `Inline` code outside Jacobian blocks, delays, SBML templates, model-file
roots/events, random-generating functions other than the report-only
`NormalRandom` and `UniformRandom` subset,
persistent discrete-update idioms, optimal design, and unsupported MCMC
distributions/likelihoods for inference, and MCMC modes other than 0 and 1.

Emitted source is always passed through the installed Kinedym lexing, parsing,
checking, and IR construction. The importer therefore supports the current DSL
syntax and emits source that compiles with this Kinedym version. `ok=true` means
the translation compiles under the documented MCSim subset, not that every
MCSim semantic is identical or that the importer generates every DSL feature.

## Validation

Automated tests translate and execute:

- all 1,001 captured oscillator rows;
- discontinuity `NDoses` overrides and report scheduling;
- matched-PBPK forward Monte Carlo with 18 metrics;
- matched-PBPK hierarchical MCMC plus generated CSV;
- multiple-output hierarchical MCMC with mixed Normal/lognormal likelihoods,
  asynchronous observations, and per-output missing data;
- reduced `PerDose`, `PerExp`, `PerTransit`, `NDoses`, and `Spikes` cases.
- the bundled array diffusion/PDE examples and all five transit-input scenarios;
- captured event trajectories, zero/final-time behavior, simultaneous reset order,
  and the 6.2.0 numeric event-input value.
