# SciPy Backend

The SciPy backend executes explicit ODE models after semantic IR construction.
It currently provides two paths:

- in-process solving through `solve_model`
- deterministic Python module generation through `generate_project`

## Runtime API

`solve_model(model, times)` evaluates parameters, initial conditions, derived
values, and explicit derivative equations, then calls `scipy.integrate.solve_ivp`.
Continuous ODE solves use this integration path; discrete models apply their
declared synchronous update map instead. State order follows `ModelIR.states`.
If `ModelIR.states`
is empty, integration is skipped and the solution has shape `(len(times), 0)`;
`evaluate_outputs` still evaluates derived values and declared outputs at every time.

`evaluate_outputs(model, solution)` evaluates the model's `output` declarations at
each solver time point and returns NumPy arrays keyed by output label.

## Generated Modules

`generate_project(model)` returns a `GeneratedProject` with one Python file. The
generated module contains:

- `MODEL_NAME`
- `STATE_NAMES`
- `PARAMETERS`
- `initial_conditions`
- `rhs`
- `outputs`
- `solve`

Generated modules use the same zero-state solution contract and do not call
`solve_ivp` for stateless models.

The generated code is intended for snapshot review and downstream packaging.

## Events

See the [event and schedule contract](event_schedule_contract.md) for shared
ordering, boundary observations, units, and capability restrictions. Near-equal
jump times retain source order, and coincident input checkpoints cannot report
an intermediate state before all jumps have run.

A model-level `event` with an `at` trigger applies explicit `add`, `set`, or
`multiply` actions to declared states. A trigger can specify one time,
`every interval from start for count`, or `every interval from start until end`.
Repeating intervals must be positive. The checker rejects invalid constant
intervals with `CHECK012`, and the solver validates parameter-derived values.
Same-time actions keep source order. Time-zero actions run after state
initialization, and an observation at a jump includes all actions at that time.

For irregular doses, declare `at = (time -> value, ...)` and use `event.value`
in the action. Imported time/value rows use `at = import(...)` with a
`col_mapping` block. Inline dose rows and `piecewise(time -> rate, ...)` both
accept `time_unit = [unit]` and `value_unit = [unit]`. Bare numbers inherit their
column unit. Explicit units and compound expressions retain their dimensions.

An infusion is a named rate used in the receiving balance. Use
`pulse(dose / duration, start = start, duration = duration)` for a constant
rate active on `[start, start + duration)`. Use `piecewise` for changing rates.
Each row takes effect at its declared time and holds until the next row.
For first-order absorption, deliver the dose or infusion to a declared depot.
Subtract `ka * depot` from the depot balance and add it to the receiving balance.

Named forcing signals compose shape calls (`pulse`, `step`, `impulse`,
`exponential`, `transit`) with additive schedules (`sequence`, `repeat`).
Direct and generated SciPy evaluate them consistently. `impulse` has zero
integrated width, and `transit` follows MCSim 6.2's Stirling normalization.

The native LSODA backend recognizes `pulse`, `step`, `piecewise`, and the
supported sums and repetitions of forcing shapes. A `repeat` without `count`
continues indefinitely. The native solver installs its boundaries up to the last
requested time. Reinitialize its context before solving past that time.

The solvers stop at scheduled actions and forcing boundaries. At a bolus, the
solver applies the state jump before continuing. At the start or end of a pulse,
it resumes integration with the new rate in the receiving balance. The same
checkpoint rule prevents a large adaptive step from spanning an entire narrow
pulse. Direct SciPy and native LSODA share the schedule resolution for jump
times, target states, and the ordering of simultaneous actions.

Pure `discrete` models evaluate all `next` expressions against the same
previous state at each declared interval. A model-level `event` with a
`condition` uses adaptive root finding and applies its state actions
atomically. Adaptive SciPy and generated SciPy both support condition events
alongside scheduled events. Set a finite `max_step` to resolve the fastest
variation in the condition.

## PBPK Compilation

`build_program_ir` resolves compartment volumes, initial amounts, concentrations,
and rate expressions before solving. Each ODE state has one complete balance.

- Declare static flow rates with `param` and define transfers using `let` or
  a reusable `function`.
- Declare one compartment and amount state per pool. Diffusion-limited tissue
  has separate vascular and tissue pools.
- Use opposite signs for each exchange rate in the connected balances.
  Subtract elimination in the balance of the pool from which it removes amount.
- The compiler sorts derived values, concentrations, and rates by dependency.

`solve_model` uses `scipy.integrate.solve_ivp` with `method="LSODA"`, which
auto-switches between non-stiff and stiff integration — diffusion-limited
tissue submodels are typically stiff (a small vascular sub-volume next to a
much larger tissue sub-volume), and LSODA handles that without the caller
needing to know it in advance.

### Helper expansion and explicit equations

These two complete models describe the same two-pool exchange and loss process.
The first declares a reusable flow-limited rate function and uses its result
in both balances. Loss appears in the blood balance.

<!-- dsl-example: flow-helper-equivalence -->
```text
function flow_limited(flow, source_conc, tissue_conc, partition) {
  return flow * (source_conc - tissue_conc / partition)
}

model CompartmentExchange {
  param source_volume = 2 [L]
  param sink_volume = 3 [L]
  param flow = 1.2 [L/h]
  param partition = 4 [unitless]
  param loss = 0.1 [1/h]
  compartment blood { volume [L] = source_volume }
  compartment tissue { volume [L] = sink_volume }

  state tissue.amount [mg] = 0
  state blood.amount [mg] = 10
  let transfer [mg/h] = flow_limited(flow, blood.conc, tissue.conc, partition)
  d(tissue.amount)/dt = transfer
  d(blood.amount)/dt = -transfer - loss * blood.amount
  output source_amount = blood.amount
  output sink_amount = tissue.amount
}
```

The second calculates the concentrations directly from the amounts and volumes.

<!-- dsl-example: explicit-exchange-equivalence -->
```text
model ExplicitExchange {
  param source_volume = 2 [L]
  param sink_volume = 3 [L]
  param flow = 1.2 [L/h]
  param partition = 4 [unitless]
  param loss = 0.1 [1/h]
  let transfer = flow * (source / source_volume - sink / (sink_volume * partition))
  state source [mg] = 10
  state sink [mg] = 0
  d(source)/dt = -transfer - loss * source
  d(sink)/dt = transfer
  output source_amount = source
  output sink_amount = sink
}
```

The documentation tests compare both forms against an independent matrix
exponential, using direct and generated SciPy execution with parameter overrides.
With `loss = 0`, total amount remains 10 mg. With positive loss, the total changes
at `-loss * source_amount`.

The [helper-equivalence guide](helper_equivalence.md) adds diffusion-limited
exchange with clearance and first-order absorption with repeated administrations.
It includes explicit-equation counterparts and tests for conservation, depot
redirection, unit conversion, and overlapping infusion windows.

### Solver options

`solve_model(model, times, parameters=None, *, solver_options=None)` takes a
`ScipySolverOptions(method, rtol, atol, fixed_step, max_step, first_step, jac,
jac_sparsity, lband, uband)`:

- `method` — any `solve_ivp` method (`LSODA`, `RK45`, `RK23`, `DOP853`,
  `Radau`, `BDF`); default `LSODA`.
- `rtol` / `atol` — default to the shared `SOLVER_RTOL` / `SOLVER_ATOL`.
  `atol` accepts a positive scalar, one value per state in state-vector order,
  or a mapping covering every state name exactly. Use state-specific scales for
  models whose amounts differ greatly in magnitude.
- `max_step` / `first_step` — optional adaptive step limits. An explicit first
  step is capped at each event segment's duration.
- `jac` — a callable or constant state Jacobian for `Radau`/`BDF`; LSODA
  accepts a callable. `jac_sparsity` accepts a matrix for `Radau`/`BDF`, or
  `"auto"` to derive a conservative pattern from event-free equation and
  derived-value dependencies. `jac` and `jac_sparsity` are mutually exclusive.
- `lband` / `uband` — paired nonnegative bandwidths for LSODA.
- `fixed_step` — when set, integrates continuous equations with explicit forward
  Euler at that step size, sub-stepping at event checkpoints. Pure discrete
  models instead use their own `discrete { every = ... }` interval.

The direct, segmented, root-event, prepared-RHS, and generated SciPy paths use
these settings. The generated module's `solve()` accepts the same keyword
controls. The CLI currently exposes the scalar subset as
`kinedym run --method --rtol --atol --fixed-step` (bad values →
`CLI009`).

## Validation Coverage

The backend is tested against exact solutions for:

- exponential decay
- constant infusion with first-order elimination using an ordinary rate parameter
- logistic growth
- repeated IV bolus events against a closed-form superposition of occurrences
- constant-rate pulses against the closed-form zero-order-in/
  first-order-out solution, both during and after the infusion window
- first-order absorption against the classic one-compartment bi-exponential
  solution

Every fixture in `tests/fixtures/dsl/valid/` — including the full
flow-limited + diffusion-limited PBPK example — is also built and solved
directly (not just parsed and checked) in
`tests/test_model_checker_fixtures.py::test_valid_fixture_models_actually_solve`,
to catch invalid runtime references. The [explicit depot comparisons](helper_equivalence.md#repeated-first-order-absorption)
cover paired release expressions and overlapping infusions against independent
solutions.

## Unused Declarations

The checker warns (`CHECK023` for parameters and `CHECK024` for `let` values)
on a declaration that's never referenced. It checks model expressions,
including balances, events, reports, compartment volumes, and tissue properties.
It also checks task references, including scenario schedules and sensitivity
parameters and metrics. An otherwise valid model with an unused declaration
still passes `check_document` (`ok: true`).

## Current Limits

Direct `run` and `describe --generate` require one model per source (`CLI001`). This is a
CLI selection limit, not a compiler or solver limit: the compiler produces
multiple `ModelIR` values and the Python solver accepts one selected value.
`kinedym run path/to/model.kdym TaskName` resolves a scenario or estimation
task's named model within a multi-model source.
