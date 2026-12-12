# Choosing an estimation sampler

An `estimation` task names a sampler with `sampler = ...`. The default is
`nuts()`. Start with NUTS for a supported smooth target. Check the [language
reference](language/structured_block_syntax.md#parameter-estimation) for the
solver and model features supported by each sampler.

| Sampler | How it works | When to consider it |
| --- | --- | --- |
| `nuts` | Mici's No-U-Turn Sampler with native LSODA sensitivities | A first fit for supported flat and hierarchical targets. |
| `hmc` | Hamiltonian sampling with a fixed trajectory length or step count | You have measured how long a useful trajectory takes. |
| `random_hmc` | Hamiltonian sampling with a randomized step count | You want to vary trajectory length while keeping the same gradient target. |
| `demetropolisz` | Differential-evolution Metropolis with whole-vector proposals | A gradient-free fit where proposals can benefit from the chain's sample history. |
| `random_walk` | Component-wise Metropolis | A gradient-free fit with a model outside the native gradient target. |

NUTS, HMC, and randomized HMC need a working native compiler and a model
supported by the native gradient path. Random walk and DEMetropolisZ use the
value path. They can use SciPy or, for supported models, compiled LSODA via
`integration = lsoda(...)`. The gradient-free hierarchy routes report
experimental calibration status. Check the result's diagnostics and use
posterior predictive checks before interpreting a fit.

## Start with a runnable fit

Run the included [flat decay example](../examples/estimation/flat_decay.kdym)
or [hierarchical decay example](../examples/estimation/hierarchical_decay.kdym).
The CLI dry run reports the resolved observation bindings and integration
settings before sampling.

```bash
uv run kinedym run examples/estimation/flat_decay.kdym Fit --dry-run
uv run kinedym run examples/estimation/flat_decay.kdym Fit --workers 2
```

An example NUTS declaration for a longer run is

```text
sampler = nuts(chains = 4, tune = 1000, draws = 500,
               max_draws = 10000, seed = 42)
```

`tune` is the adaptation budget and `draws` is the retained count per chain
in each round. With `max_draws`, supported fits can check precision after each
round and continue to the configured cap. Use `--workers` or Workbench's
**Chain workers** setting to run chains concurrently. Retain the same worker
count when resuming NUTS, random walk, or DEMetropolisZ checkpoints.

## Inspect the fit

Use the effective settings and per-chain diagnostics to confirm a fit executed
as intended. Review rank-normalized R-hat, bulk and tail effective sample sizes,
Monte Carlo standard errors, and divergences where available. Inspect trace and
posterior plots alongside model predictions. For a root-event model, set a
finite `max_step` that resolves the fastest guard variation and inspect which
event regimes the posterior explores.

See the [CLI reference](developer/cli.md#kinedym-run) for health policies,
checkpoint options, and result exports, and the
[backend guide](developer/analysis_backends.md#parameter-estimation) for the
native inference implementation and supported settings.
