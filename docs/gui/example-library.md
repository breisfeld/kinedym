# Worked example library

Choose **Open Example Library…** on Home, or **Study → Open Example Library…**.
Select a case, read its description, and choose a new location for your Study.
The application verifies and imports a writable copy, then opens its completed
result view. The packaged original stays available for another copy.
Existing Study directories are never replaced.

The library includes 59 worked Studies: the eighteen original
teaching/reference cases, 37 additional original-input translations, and four
native examples of shared models with `use`. The MCSim-derived cases
cover 48 translated MCSim input files. Open a
Run's results to switch between plots and numerical tables, or open its source
under Working Simulation to edit, validate, and run a new version. The oral PK
case also includes uncertainty and sensitivity results; the regression case
includes synthetic observations and posterior diagnostics. The Binomial case
includes the original count data and a qualified four-chain reference fit.
Large models use labeled plot tabs containing up to twenty series each;
all series remain available in the numerical table and saved report views.

The original eighteen teaching/reference cases are listed below. Additional
original inputs are described under **Original-input translations** and can be
found by filename in the GUI search.

| Case | MCSim example | Contents |
| --- | --- | --- |
| Oral absorption and uncertainty | `1cpt` | Noise-free absorption model, 256 seeded Monte Carlo members, 512 Sobol evaluations |
| Linear regression | `linear` | Algebraic model, synthetic observations, four NUTS chains with 1,000 retained draws each |
| Coupled phase oscillators | `oscillators` | Direct converter output; nonlinear synchronization |
| Add, multiply, and replace events | `events` | Direct converter output; decay and scheduled state changes |
| Infusion on and off | `discontinuity` | Direct converter output; forcing stops at hour 100 |
| Six-stage transit absorption | `test_transit_input` | Explicit transit chain, absorption, elimination, and mass balance |
| One-way transport chain | `diffusion/diffusion_1` | Direct converter output; twenty-one states and mass conservation |
| Bidirectional transport chain | `diffusion/diffusion_2` | Direct converter output; forward/backward exchange and mass conservation |
| Spatial transport by method of lines | `pde1` | Twenty-point centered spatial discretization |
| Perchloroethylene PBPK | `perc` | Deterministic structural subset, inhalation and metabolism, time in minutes |
| Repeated inhalation exposures | `perc/perc.ndoses.in` | Three exposure occurrences and PBPK washout, time in hours |
| Butadiene PBPK | `butadiene` | Deterministic structural subset with tissue partitioning, time in minutes |
| Diffusion across 100 spatial cells | `diffusion/diffusion_c2` | Direct array translation; independent matrix-exponential check |
| Array-based spatial transport | `pde2` | Direct array translation; original twenty-cell centered stencil |
| Base PBPK: adult man | `PBPK_base/pbpk_man` | Full deterministic inhalation model; 0.25-minute exposure, 300-minute trajectory |
| Base PBPK: adult woman | `PBPK_base/pbpk_woman` | Full deterministic inhalation model; 60-minute exposure, 300-minute trajectory |
| Random-distribution catalog | `random_numbers` | Original 25 distributions and ten seeded parameter draws |
| Binomial dose-response inference | `binomial` | Original equation, priors and trial/count data; four random-walk chains with 20,000 retained draws each |

## Relationship to MCSim

The original examples come from [GNU MCSim 6.2.0](https://www.gnu.org/software/mcsim/).
The packaged example sources preserve their original copyright notices and include
the [GNU MCSim license](../../src/kinedym/licenses/GNU-MCSim-COPYING) and
[contributors](../../src/kinedym/licenses/GNU-MCSim-AUTHORS). Eleven of the
original eighteen library cases are generated through `import_mcsim`, including array expansion,
state resets, Monte Carlo distributions, and Binomial likelihoods. Ten use the
converter output verbatim. The Binomial reference source changes only sampler
settings: four chains, 5,000 tuning iterations, and 20,000 retained draws per
chain replace the original single-chain 500-iteration configuration. Its
unmodified translation is retained as `binomial.mcsim.kdym`.
`src/kinedym/gui/example_cases/conversion.json` records the source digests,
converter compatibility version, and warnings. MCSim lacks physical unit
metadata, so the converted quantities remain unannotated or dimensionless;
hours are attached to abstract time values except for the two base PBPK cases,
which retain the original minute clock. The LSODES discontinuity input
uses SciPy LSODA, as stated by the converter's approximation warning.

Other cases use annotated Kinedym adaptations designed as compact teaching
examples. The library also includes direct translations of original inputs. Embedded C and some other native
constructs remain unsupported; conversion coverage alone does not establish
successful execution.
These cases are not presented as automatic or complete translations. PBPK
statistical hierarchies are omitted; oral variability assumptions, regression
observations/priors, and transit parameter values are teaching additions. The
regression intercept is set to two and the slope to one. Oral plots cover twelve
hours so absorption and washout are visible.

The original centered PDE discretization can produce numerical dispersion and
negative undershoots. It illustrates that method's behavior and should not be
interpreted as a positivity-preserving transport scheme. The 100-cell diffusion
example also retains the original boundary stencil's small mass drift (about
0.019% by time 10); it matches the independent matrix-exponential solution.

The two base PBPK cases are complete deterministic translations, distinct from
the earlier `perc` and butadiene structural subsets. All reported quantities
are compared against both the original output tables and fresh GNU MCSim 6.2.0
runs with `Lsodes` tolerances of `1e-10`/`1e-12`. The latter references and their
input/source hashes are shipped alongside the library. The older adult-man
output differs by approximately 0.25% for one small arterial amount at minute
two; the tighter reference agrees with Kinedym within output-rounding accuracy.

The distribution catalog retains MCSim's intentionally zero dummy output.
Its Monte Carlo Run contains the useful parameter-sample table. Ten draws
illustrate the declarations; they are not distribution-convergence evidence.
Random streams differ between MCSim and Kinedym.

## Shared models with `use`

Search for **Use:** in the GUI library. Each example imports a shared decay
model using a relative path and gives it the local alias `Decay`.

```text
use "models/decay.kdym" as Decay
```

| GUI example | Readable source | Analysis |
| --- | --- | --- |
| Use: shared decay model | `examples/dsl/use/scenario.kdym` | Trajectory checked against `100 exp(-0.2 t)` |
| Use: uncertainty with a shared model | `examples/dsl/use/montecarlo.kdym` | 64 seeded Monte Carlo members varying the elimination rate |
| Use: Morris screening with a shared model | `examples/dsl/use/morris.kdym` | 24 retained Morris evaluations varying rate and initial amount |
| Use: sensitivity with a shared model | `examples/dsl/use/sensitivity.kdym` | 512 seeded Sobol evaluations varying rate and initial amount |

All four use `examples/dsl/use/models/decay.kdym`, which declares its parameters,
state, and named output. Keep task blocks in the importing document. The alias
names the model used by `for Decay`. The `Trajectory` scenario requests a
0.1-hour grid through 12 hours. The uncertainty and sensitivity tasks request
the six-hour amount through their point metrics.
Keep the `models` directory alongside these readable documents when opening them
directly. Importing into a Study captures the dependency bytes, so an installed
example can be moved and rerun without the original source directory.

## Original-input translations

Use the search box to find an input filename, model, or topic. Each additional
translated input has its own Study. Every simulation in a multi-simulation
input is retained as a separate editable model, with saved settings and completed
results. This includes prediction-only Binomial and Perc fits, all five transit
schedules, deterministic and stochastic one-compartment examples, linear
hierarchies, SetPoints replay, and additional PBPK inputs.

Deterministic MCSim translations save each simulation as a named trajectory.
Open the trajectory task to inspect its solver settings and overall report grid.
The Perc simulations also retain the distinct grids for their individual
reported quantities.

Original-input inference Studies are **short execution demonstrations**. They
retain the equations, data, likelihoods, and resolved sampling sites, but use
one chain and 32 tuning/32 retained iterations. The large PBPK and sparse error-in-variables cases use one tuning iteration
and two retained draws strictly to check execution.
The estimation task uses the imported observation times. Its captured source
also carries the nominal report grid in a separate trajectory scenario.
These large-model demonstrations initialize from captured native MCSim traces;
the source input, initialization file, unmodified translation, generated data,
and adjusted runnable source are preserved. These Runs show runnable workflows
and diagnostic warnings; they do not demonstrate posterior convergence or
agreement between posterior distributions. Use longer chains and assess their
diagnostics before interpreting estimates. The original qualified Binomial and
teaching regression reference fits remain available separately.

The Monte Carlo and SetPoints Studies publish the sampled analysis Runs. Their
captured model sources also include a named nominal trajectory for a separate
run. The forward Runs record the solver settings used by Workbench. The
converter metadata describes the solver approximations and the different
random streams. Library candidates with nonfinite results are excluded.

## Run or share a case

The [package resources](../../src/kinedym/gui/example_cases) contain readable
sources, and the installed example library also includes verified Study archives.
Opening a case creates a separate writable Study. Run it again to capture
results and provenance from your own environment. Export that Study from
**Study → Export Study Archive…** when you want a portable copy.
