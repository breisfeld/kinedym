# Runnable Kinedym examples

Run the commands from the repository root after [installing Kinedym](../README.md#install-from-source).
Use `uv run kinedym run path/to/model.kdym --list` to see the tasks declared in
any file. Use a task name with `--dry-run` to inspect its solver, inputs, and
reporting or analysis settings.

| Model or task | Source | Task name |
| --- | --- | --- |
| One-state exponential decay | [01_exponential_decay.kdym](dsl/01_exponential_decay.kdym) | `Default` |
| Predator–prey dynamics | [03_predator_prey.kdym](dsl/03_predator_prey.kdym) | `Default` |
| Repeated IV bolus events | [07_repeated_iv_bolus.kdym](dsl/07_repeated_iv_bolus.kdym) | `Default` |
| Repeated oral two-compartment dosing | [08_repeated_oral_two_compartment.kdym](dsl/08_repeated_oral_two_compartment.kdym) | `Default` |
| Flow-limited tissue exchange | [13_flow_limited_pbpk.kdym](dsl/13_flow_limited_pbpk.kdym) | `Default` |
| Mixed flow- and diffusion-limited exchange | [15_mixed_pbpk.kdym](dsl/15_mixed_pbpk.kdym) | `Default` |
| Exposure, peak, and half-life metrics | [18_analysis_decay.kdym](dsl/18_analysis_decay.kdym) | `DecayAnalysis` |
| Multi-tissue PBPK with synthetic observations | [21_estimable_complex_pbpk.kdym](dsl/21_estimable_complex_pbpk.kdym) | `Default`, `ComplexFit` |
| Unit-checked thermal relaxation | [22_thermal_relaxation.kdym](dsl/22_thermal_relaxation.kdym) | `CoolingRun` |
| Replay parameter draws from CSV | [forward_tasks/decay.kdym](dsl/forward_tasks/decay.kdym) | `Replay` |
| Monte Carlo with an imported model | [use/montecarlo.kdym](dsl/use/montecarlo.kdym) | `Uncertainty` |
| Morris screening | [use/morris.kdym](dsl/use/morris.kdym) | `Screening` |
| Sobol sensitivity | [use/sensitivity.kdym](dsl/use/sensitivity.kdym) | `Drivers` |
| Fit a decay rate from observations | [flat_decay.kdym](estimation/flat_decay.kdym) | `Fit` |
| Fit a hierarchical model with a covariate | [hierarchical_decay.kdym](estimation/hierarchical_decay.kdym) | `CovariateFit` |
| Fit a model with doses and observations imported separately | [dosed_decay.kdym](estimation/dosed_decay.kdym) | `FitDosedDecay` |

Browse [all model sources](dsl/) for more examples, including model reuse,
separate output schedules, Morris confirmation, and independent Sobol
replications. Preserve the local layout when copying files with `use`,
`parameters = import(...)`, or declared data sources.

The complex PBPK fit uses synthetic blood concentrations generated from
`k = 0.08 1/h` and `ka = 0.8 1/h` with seeded normal observation error
of 0.03 mg/L. Its short sampler settings demonstrate execution. Use the
[sampler guide](../docs/sampler_selection.md) to plan and assess longer fits.

The hierarchical and separate-dose examples use short random-walk runs.
Add `--health-policy advisory` to inspect their output alongside the fit
diagnostics.

For plots, tables, and completed Runs, open a case from the
[Workbench example library](../docs/gui/example-library.md).
