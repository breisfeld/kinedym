# Structured Block Syntax

The first parser supports the Structured Block DSL as a nested block language.
Blocks use braces and statements are separated by newlines.

A newline ends a complete statement, regardless of the next line's indentation.
Continue a statement inside parentheses or after a trailing arithmetic, comparison,
or boolean operator, assignment (`=`), `~`, `->`, or comma. Blank lines
and comments do not interrupt these explicit continuations. A leading operator
on the next line does not extend a complete statement; place it before the newline
or enclose the expression in parentheses. `and`, `or`, and `not` are contextual
expression operators, while `every`, `until`, `at`, and `otherwise` are reserved
in their respective statement/expression positions.

Use `kinedym format model.kdym` to print formatted source, `--check` to verify
formatting, or `--write` to update the file. The formatter uses two-space block
indentation and preserves comments and explicit expression line breaks. See the
[CLI reference](../developer/cli.md#kinedym-format) for its formatting rules.

## Model declarations and named scenarios

A model declares its clock, quantities, and equations. A named scenario picks
the model and specifies what to report and when.

<!-- dsl-example: local-declarations-and-reports -->
```text
model Decay {
  time_unit = [min]
  param k [1/h] = 0.2
  state amount [mg] = 100
  d(amount)/dt = -k * amount
  let fraction = amount / 100 [mg]
  output remaining = fraction
}

scenario Baseline for Decay {
  times = [h](0, 30 [min], 1, 6)
  report remaining
  report amount { times = every 1 [h] until 4 [h] }
}
```

`param` declares an initialized parameter, `state` declares an initial
condition, `let` names an expression, and `output` names a value available
for reporting. Use `output amount` to expose an existing quantity under its
own name, or `output central.conc, peripheral.conc` to expose several
quantities. Use `output name = expression` to name a computed value or alias.
A declaration's unit sets the numeric scale. Use `d(name)/dt` for the balance.
The model clock controls the integration time scale.

Run the example with `kinedym run model.kdym Baseline`. Add `--dry-run` to see
the union of the requested times in minutes and the grid for each output.
`remaining` uses the shared list, and the `report amount` block declares a
separate hourly grid. Declare `times = every interval until end` for a
regular grid or `times = [unit](...)` for selected times. The list can
omit the collection unit to use the model clock. Use a plain `report`
statement for outputs that share the scenario grid. A `times` declaration
inside a report block applies to the outputs named in that report. To run
the same scenario in Python, call `load_model(path="model.kdym").task("Baseline", kind="scenario").run()`.

A scenario with a `times` declaration and no named `report` declarations
samples all model states and declared outputs. An explicit list or an
interval schedule works here as well. Use `times = points count until end`
for an exact count of evenly spaced samples, including zero and the end time.
The count is an integer of at least two, and the end time is positive.

<!-- dsl-example: default-output-schedule -->
```text
model Decay {
  param k [1/h] = 0.2
  state amount [mg] = 100
  d(amount)/dt = -k * amount
  output remaining = amount
}

scenario Simulation for Decay {
  times = points 8 until 1 [h]
}
```

### Time bounds for metrics

In a scenario, Monte Carlo, ensemble, or sensitivity task, use
`metric_times = until 24 [h]` to set the solve bound for curve metrics such as
`auc` and `cmax`. A static model parameter or expression can set the bound.
Repeated tasks resolve it for each draw or input row.

Use `metric_times = [h](0, 6, 24)` to supply specific refinement points, or
`metric_times = every 0.5 [h] until 24 [h]` for a regular grid. A regular grid
includes the exact end time even when the final interval is shorter.
The solve covers the latest declared time or point metric, whichever is later.
Curve metrics require a positive horizon. Point-only metrics use their
requested times, including zero.

Declare a compartment's volume in the model body. The unit on the left sets
the scale of the compartment volume and its parameter overrides. For example,
`volume [L] = blood_fraction * body_volume` expresses the result in liters.
An amount state also makes the calculated concentration available.

<!-- dsl-example: compartment-declaration -->
```text
model OneCompartment {
  param CL [L/h] = 1
  compartment central { volume [L] = 5 }
  state central.amount [mg] = 100
  d(central.amount)/dt = -CL * central.conc
  output concentration = central.conc
}
```

Use `kinedym describe model.kdym --text` or **Model → Inspect Resolved
Model…** in Workbench to see the generated concentration and balance.

## Names

Models, tasks, functions, function arguments, parameters, states, derived
values, compartments, and events follow the same rules:

- Use ASCII letters, digits, and underscores only (`CHECK116`). A name starts
  with a letter or an underscore. Spaces, dashes, and accented letters are not
  allowed; `-` always means subtraction, so `k-x` is `k` minus `x`.
- Names are case-sensitive: `CL` and `cl` are different names.
- A name cannot be a DSL keyword such as `param`, `state`, `events`, or
  `report`, or the name of a function callable in expressions such as `exp`,
  `select`, `pulse`, or `convert` (`CHECK016`). `t`, `time`, `every`, `until`,
  `at`, `and`, `or`, `not`, and `otherwise` are also reserved.

Distribution, sampler, and metric names are valid only inside their task
blocks, so `beta`, `gamma`, or `clearance` remain available as model names.

### Style recommendations

These are conventions, not checks:

- Prefer the symbol your field already uses (`CL`, `Vd`, `ka`, `BW`, `QC`,
  `PC_liver`) over a spelled-out name; otherwise use `snake_case`.
- Keep units out of names; declare them in brackets instead
  (`param BW [kg] = 70`, not `param BW_kg = 70`).
- Give compartments and states physical names (`central`, `liver`, `gut`), and
  let derived values say what they compute (`renal_elimination`).
- Avoid a leading underscore; kinedym uses it for generated names.

## Blocks

The parser preserves each block header and body. Examples:

- `model OneCompartment { ... }`
- `compartment central { ... }`
- `event name { ... }`
- `function michaelis_menten(conc, Vmax, Km) { ... }`
- `sensitivity <name> for <model> { ... }`, with nested `parameters { ... }` and
  `metrics { ... }` blocks
- `scenario <name> for <model> { ... }`, with nested `metrics { ... }`,
  `export { ... }`, and `plots { ... }` blocks

The parser records source spans and block structure for later checking and
compilation. The compiler supports multi-model sources. Direct `run` and
`describe --generate` require one model. A named analysis resolves its
declared model.


## Functions

<!-- dsl-example: function-declaration -->
```text
function michaelis_menten(conc, Vmax, Km) {
  return Vmax * conc / (Km + conc)
}
```

A `function` block is a top-level declaration (a sibling of `model`, not
nested inside one) usable from any expression in the document, in any model.
A call is resolved at build time by substituting the function's parameters
with the (already-resolved) call arguments and splicing the result in place
of the call — there is no separate function-call step at solve time. Calls
support positional and named arguments (`michaelis_menten(conc, Vmax=10,
Km=2)`), but not mixing named arguments before all positional ones are given.
A function calling itself, directly or through another function, is a build
error (`CHECK019`); a wrong argument count is `CHECK020`; a call to a name
that's neither a declared function nor a builtin (see "Math functions"
below) is `CHECK021`.

## Math functions

Expressions may call a fixed set of mathematical builtins in addition to
`convert`, `max`, and `min`. They use ordinary call syntax and
are positional-only (`CHECK052` for a wrong argument count or a named
argument). Each has a dimensional rule the checker enforces:

| Builtin | Argument rule | Result |
| --- | --- | --- |
| `exp`, `log`, `log10`, `log2`, `expm1`, `log1p`, `normal_cdf` | argument must be **dimensionless** (`UNIT006` otherwise) | dimensionless |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh` | argument must be **dimensionless** | dimensionless |
| `sqrt` | any dimension | argument dimension to the ½ power (`sqrt([L^2]) → [L]`) |
| `abs`, `floor`, `ceil` | any dimension | unchanged |
| `atan2(y, x)` | `y`, `x` dimensionally compatible (`UNIT007` otherwise); compatible scales are converted automatically | dimensionless |
| `hypot(a, b)`, `clamp(x, lo, hi)`, `mod(a, b)` | arguments dimensionally compatible; compatible scales are converted automatically | that shared dimension |

`floor` and `ceil` have a zero or undefined derivative almost everywhere;
avoid them on a quantity you differentiate through for parameter estimation.

`normal_random(mean, sd)` and `uniform_random(lower, upper)` draw random
forward outputs. Arguments must have compatible dimensions; the result has
that dimension. Use them in derived output expressions, with a nonnegative
Normal SD or ordered Uniform bounds. They are excluded from estimation and
from dynamics, parameters, and initial values. SciPy output evaluation uses a
reproducible run-local stream (`evaluate_outputs(..., seed=0)` by default),
with one derived-output evaluation per report row. `previous_output(name)`
refers to a derived value in the previous report row, initially zero. Random
outputs currently cannot be combined with events/discrete updates or adaptive
curve metrics. Native compiled and differentiable backends do not implement
these functions.

### `^` with a non-literal exponent

`base ^ exponent` normally requires `exponent` to be a dimensionless numeric
literal when `base` is dimensioned (`UNIT003`). When `base` is itself
**dimensionless**, a non-literal exponent is allowed and the result is
dimensionless — this covers allometric scaling with a fitted exponent:

<!-- dsl-example: dimensionless-power -->
```text
let body_scale = (BW / BW_ref) ^ b_allo
```

### Model time and `t`

Each model may choose its canonical numeric time basis with a single
`time_unit = [unit]` statement; models that omit it default to hours:

<!-- dsl-example: model-time-unit -->
```text
model MinuteModel {
  time_unit = [min]
}
```

`time_unit` must be given at most once and must name a Pint time unit in brackets
(`CHECK089` for a duplicate or a malformed statement; `UNIT001` for a unit name
Pint cannot parse; `UNIT002` for a valid unit that is not a time dimension,
such as `time_unit = [kg]`). It sets the numeric basis of `t`, every derivative,
solver times, events schedules, and report times — so
`solve_model(model, [0, 30, 60])` on a `min` model asks for the first hour,
not the first minute.

Every expression may reference `t`, the current integration time (dimension:
the declared model time unit). It is set on every solver step, so it
cannot be declared as a parameter, derived value, or state name
(`CHECK016`).

<!-- dsl-example: time-dependent-expression -->
```text
let drive = rate_amp * exp(-decay * t) * sin(omega * t)
```

### Units on declarations

Every declaration's unit must be known. A literal-valued parameter or
`let` needs a unit, and `[unitless]` is a valid unit for a pure number. A
declaration whose value is an expression infers its unit from that
expression, so it needs no unit of its own:

<!-- dsl-example: declaration-units -->
```text
model UnitsOnDeclarations {
  param CL = 4 [L/h]          # literal: unit required
  param V = 20 [L]
  param F = 0.8 [unitless]    # pure number: say so
  param ke = CL / V           # expression: unit inferred, [1/h]
  state amount [mg] = 100
  d(amount)/dt = -ke * F * amount
}
```

A literal-valued `param` or `let` requires a declared unit. Use `[unitless]`
for a pure number. `CHECK117` reports a missing unit at the literal. When the
declaration's uses determine the unit, the diagnostic offers an edit. For example,
`d(x)/dt = -k * x` with `x` in `[mg]` requires `k` in `[1/h]`.
`kinedym check model.kdym --fix` writes every such unit into the file, and the
Workbench's **Apply All Fixes** does the same for an open draft. Write the unit
yourself when the declaration's uses leave it ambiguous.

A model with no unit information at all, typically one translated from MCSim,
can opt out of dimensional checking with a model-level setting:

<!-- dsl-example: units-none -->
```text
model Imported {
  time_unit = [h]
  units = none
  param k = 0.2
  state amount [unitless] = 100
  d(amount)/dt = -k * amount
}
```

`units = none` suppresses `CHECK117` and the dimension-mismatch diagnostics
(`UNIT002`, `UNIT003`, `UNIT006`, `UNIT007`, `UNIT008`). Malformed unit text is
still `UNIT001`. `none` is the only accepted value (`CHECK089`).

## Comparisons and booleans

Expressions may use the comparison operators `<`, `<=`, `>`, `>=`, `==`, `!=`
and the keyword connectives `and`, `or`, `not`. `and`/`or`/`not` are
contextual — a plain name spelled `and` still parses as a name, though
declaring one is rejected (`CHECK016`).

- A **comparison** produces a *boolean* — a dimensionless `1.0` (true) or
  `0.0` (false). Its two operands must be dimension-compatible (`UNIT008`
  otherwise); compatible scales are converted automatically.
- Comparisons **do not chain**: `c_lo < conc < c_hi` is a parse error
  (`PARSE_EXPR003`) — write `c_lo < conc and conc < c_hi`.
- `and` / `or` **short-circuit** in the SciPy interpreter and generated
  module (the right operand is not evaluated when the left decides the
  result).
- `and` / `or` / `not` require **boolean** operands. A plain number is not a
  boolean: `k and running` for a numeric `k` is `UNIT009` — write
  `k != 0 and running`.
- A boolean is still a number in arithmetic: it coerces freely to `0`/`1`,
  so `rate * (conc > c_min)` gates a rate with no ceremony. The result of
  the multiplication is an ordinary number, not a boolean.

<!-- dsl-example: boolean-rate-gates -->
```text
state amount [mg] = 10
let conc = amount / V
let infusing = t >= t_on and t < t_off
let eliminating = conc > c_min
d(amount)/dt = rate_in * infusing - k * amount * eliminating
```

## `select` — the conditional expression

`select(...)` is a decision table: rows are `condition -> value`, separated
by commas, and it ends with a required `otherwise -> value`. The first row
whose (boolean) condition holds wins; `otherwise` is the fallback. A
trailing comma before `)` is allowed.

<!-- dsl-example: conditional-expression -->
```text
let k_eff = select(
  conc < c1 -> k_low,
  conc < c2 -> k_mid,
  otherwise -> k_high,
)
```

- The `otherwise` row is mandatory — a `select` always produces a value
  (`PARSE_EXPR004` if it is missing; `PARSE_EXPR005` for a malformed row).
- Every condition must be a **boolean** (a comparison or an `and`/`or`/`not`
  expression) — `UNIT009` otherwise. `select(conc -> ...)` is rejected;
  write `select(conc > 0 [mg/L] -> ...)`.
- All branch values (including `otherwise`) must be dimension-compatible;
  compatible scales are normalized automatically (`UNIT007` on an incompatible
  dimension). When every branch is itself a boolean, the
  `select` is a boolean.
- `select` **short-circuits** in the SciPy interpreter and generated module.
- Internally `select` desugars to a flat builtin call
  (`select(c1, v1, c2, v2, ..., default)`, the SBML `piecewise` shape), so
  it composes with every other operator and nests freely.

## Named Forcing Signals

Use `let` to name continuous and time-varying inputs. Forcing expressions
separate an input's mathematical shape from its schedule. Simulation time is
implicit:

<!-- dsl-example: named-forcing-signals -->
```text
let exposure = repeat(
  pulse(72 [ppm], duration = 4 [h]), every = 24 [h]
)
let washout = repeat(
  exponential(1 [mg/h], rate = 2 [1/h], duration = 24 [h]),
  every = 24 [h]
)
let regimen = sequence(
  pulse(25 [ppm], start = 2 [h], duration = 3 [h]),
  pulse(10 [ppm], start = 8 [h], duration = 1 [h])
)
let markers = sequence(
  marker(1 [unitless], time = 1 [h]),
  marker(1 [unitless], time = 3 [h])
)
```

Shapes are `pulse`, `step`, `marker`, `exponential`, and `transit`. Schedules
are additive `sequence` and `repeat`; `repeat` accepts `every`, optional `start`,
and optional finite `count`. Overlapping events add. `marker` is an exact-time
signal with zero integrated area; use an `event` with `at = (time -> value, ...)` for a
state-changing dose. The deprecated `impulse` spelling remains an alias so imported
MCSim `Spikes` retain their original exact-time forcing behavior. `transit` uses MCSim 6.2's
Stirling normalization. Times and values require compatible dimensions and
compatible scales are normalized automatically.

For a constant-rate infusion, use `pulse(dose / duration, start = start,
duration = duration)` and add the named rate to the receiving balance. The
rate starts at `start` and returns to zero at the end of the interval. Wrap the
pulse in `repeat` for a regular infusion schedule.
Pulse start and duration can use parameters or values derived entirely from
them. The rate expression can use the evolving state.

Use `piecewise` to set a named rate at particular times and include it in
the balance. Row times can reference static parameters. They must be finite
and strictly increasing in the model clock after parameter overrides.
The rate is zero before the first row and holds the last value thereafter.
Use `time_unit = [unit]` and `value_unit = [unit]` inside the row list
to give units to bare numeric entries. Entries with their own units retain
them, and parameters retain their declared dimensions.

<!-- dsl-example: piecewise-rate -->
```text
model Infusion {
  time_unit = [h]
  state amount [mg] = 0
  let infusion [mg/h] = piecewise(
    30 [min] -> 2 [mg/h],
    2 [h] -> 3 [mg/h],
    3 [h] -> 0 [mg/h]
  )
  d(amount)/dt = infusion
  output rate = infusion
}
```

The rate is zero before the first row. Each row applies from its time onward
until the next row, and the last row holds for the rest of the Run. Use finite,
nonnegative literal times in strictly increasing order after unit conversion.
Bare times use the model clock. The solver stops at every transition in the
integration interval, and reporting at a transition uses the new rate.

A declared target controls the result scale; without one, additive expressions
use the left operand's unit:

<!-- dsl-example: declared-result-unit -->
```text
param k1 = 0.1 [kg/s]
param k2 = 1 [lb/hour]
param k3 [g/min] = k1 + k2
```

`k3` is approximately `6007.559873 g/min`. A unit on the left-hand side
declares the result's scale. A unit immediately after a numeric literal
annotates that literal, as in `1 [mg]`. Use a standalone bracketed unit as
the target of `convert`. Incompatible dimensions produce an error. Unknown
unit names produce `UNIT001` from Pint.

Declare unscaled proportions with `[unitless]`. The unit algebra treats
`fraction` as an alias for the same dimensionless identity. It disappears from
products and quotients, so a proportion times a flow in `[L/h]` still has
unit `[L/h]`. Scaled units such as `[percent]` retain their conversion.

The literal `0.7 [L/h]` is a dimensional coefficient. To multiply a flow by
a dimensionless factor and express the result in liters per hour, use
`let scaled_flow [L/h] = flow * 0.7`. Use `convert(expr, [unit])` to select a scale
within an expression, as in `convert(flow * 0.7, [L/h])`. The same expression
rules apply in parameters, derived values, and structural properties.

<!-- dsl-example: explicit-unit-conversion -->
```text
let total [g] = amount_mg + other_amount
let forced = convert(amount_mg, [g])
```

## Static And Dynamic Declarations

Parameters are resolved before integration and may depend only on other
parameters. Declare calculated static rates with `param`, as in
`param QC [L/h] = QCC * BW^0.75`. Compartment and tissue structural
properties and state initializers are also evaluated at initialization. They
cannot depend on states, `t`, or dynamic `let` values. A `let` expression can
depend on states and time and is reevaluated during integration and output
evaluation.

Scenarios can override model parameters and select solver settings with
`integration = scipy(...)`. The method defaults to LSODA. Set `rtol` and `atol`
for adaptive solves, or `fixed_step` for explicit Euler. The `min_step`,
`max_step`, and `first_step` options take durations.

<!-- dsl-example: scenario-overrides -->
```text
scenario HighDose for Model {
  times = every 0.1 [h] until 24 [h]
  report amount
  overrides {
    k = 0.3 [1/h]
    dose = 100 [mg]
  }
  integration = scipy(
    method = DOP853,
    rtol = 1e-8,
    atol = 1e-10
  )
  metrics { exposure = auc(amount) }
}
```

The model declares `param dose [mg] = 10` and uses `add amount = dose` in
`event initial_dose`. Changing `dose` in the scenario applies the new amount
at every occurrence of that event. The same pattern works for a rate in a
continuous forcing expression or a value in a schedule row.

Each override expression reads the original static parameter environment.
Everything that uses the parameters during the solve sees their updated values.
The compiler checks parameter names, duplicate overrides, and incompatible units.
It converts compatible units to the model's scale.

The Python metric runner's `dose` argument sets the normalization dose for PK
metrics. Use a scenario override to change the simulated dose.

## Events

### Scheduled actions and root resets

A model-level `event` uses `at` for a scheduled trigger or `condition` for a
continuous root. Use `add`, `set`, and `multiply` for instantaneous state
changes. Add and set actions use the target state's unit, and multiply actions
use dimensionless factors. A timed value list makes `event.value` available
inside that event. Continuous inputs belong in the balance as rates.

For a repeating event, use `at = every interval from start for count` or
`at = every interval from start until end`. Use a positive integer for the
count, including the first occurrence. An end time includes any occurrence
that lands on that boundary.
Interval, start, and end can use static model expressions and compatible time
units.

<!-- dsl-example: model-level-events -->
```text
model ScheduledReset {
  state amount [mg] = 0
  d(amount)/dt = -1 [mg/h]

  event dose {
    at = (0 [h] -> 6 [mg], 1 [h] -> 1 [mg])
    add amount = event.value
  }

  event refill {
    condition = amount - 4 [mg]
    direction = falling
    set amount = 10 [mg]
  }
}

scenario FollowUp for ScheduledReset {
  times = [h](0, 1, 2, 4)
  report amount
  integration = scipy(max_step = 0.1 [h])
}
```

Root scenarios require a finite maximum step. Use the scenario's
`integration = scipy(max_step = …)` assignment or set **Maximum step** in Workbench.

### Imported dose schedules

Use `at = import("doses.csv", time = "TIME", value = "AMT")` with a
`col_mapping { individual = "SUBJID" }` block for a per-individual dose table.
Use `event.value` in the state action to apply the value in each row. The
time column uses the model clock. Add and set actions interpret values in
the target state's unit, and multiply actions use dimensionless factors.
An estimation task binds dose rows to individuals through their column
identifiers. See the [dosed decay example](../../examples/estimation/dosed_decay.kdym).

### Ergonomic Dynamics, Forcing, And Outputs

Every ODE state has **one complete balance equation using `=`**. Include all
inputs, transfers, and losses in `d(x)/dt = term`. A state changed only by
instantaneous events still needs a zero rate, such as `d(x)/dt = 0 [mg/h]`.

Use `state x [unit] = value` for an initial condition and
`d(x)/dt = expression` for a balance. Put each statement on its own line.
An unrecognized statement, such as `d(state)/dtt = expression`, fails validation
at that line.

Put declarations, balances, and `time_unit = [unit]` directly in the model body.
Model-level `parameters`, `derived`, `compartments`, and `dynamics` sections
produce validation errors at their headers. Use `param`, `let`,
`compartment`, `state`, and explicit balances in the model body.
The checker reports unknown event properties and stray scenario assignments at
their source.

Use `let` to name exchange and elimination rates. For example, a flow-limited
liver can use `d(liver.amount)/dt = liver_uptake - liver_elimination`. Include
`-liver_uptake` in the blood balance. To model diffusion limitation, declare
the vascular and tissue pools separately and include each perfusion or
diffusion rate with opposite signs in the connected balances.
[Flow-limited and diffusion-limited examples](../developer/helper_equivalence.md)

Duplicate balances are rejected (`CHECK013`), as are missing balances (`CHECK107`).
The former additive operators, derivative replacement forms, and generated
balance blocks are rejected (`CHECK106`); there is no implicit receiving term.

Use `let` to name a forcing expression, as in
`let input = pulse(1 [mg/h], start = 0 [h], duration = 1 [h])`.
Declare the output in the model and its sampling schedule in a named scenario.

<!-- dsl-example: shared-regular-schedule -->
```text
model CompartmentPreview {
  param k [1/h] = 1
  compartment central { volume [L] = 5 }
  state central.amount [mg] = 100
  d(central.amount)/dt = -k * central.amount
  output amount = central.amount
}

scenario Preview for CompartmentPreview {
  times = every 0.1 [h] until 24 [h]
  report amount
}
```

Initialize a compartment's amount with a qualified state declaration such as
`state central.amount [mg] = 100` in the model body.

### Piecewise rates and timed doses

Use time-to-value rows in `at` for irregular jumps. Inside the event,
`event.value` is the current row's value. Use a named `piecewise` expression
for a rate and include it in the receiving balance. Each rate applies from
its row time until the next row. The last rate holds for the rest of the run,
so a final zero row stops the infusion.

<!-- dsl-example: scheduled-input-events -->
```text
event boluses {
  at = (0 [h] -> 50 [mg], 6 [h] -> 50 [mg], 18 [h] -> 100 [mg])
  add central.amount = event.value
}
let infusion [mg/h] = piecewise(
  0 -> 4, 8 -> 1, 20 -> 0,
  time_unit = [h], value_unit = [mg/h]
)
```

In this model, `d(central.amount)/dt = infusion` applies the rate. For a
constant rate of finite duration, use `pulse`, which is active on the
half-open interval from its start to its end.

Use finite, strictly increasing row times. In `piecewise`, use
`time_unit` and `value_unit` to give bare numbers, including signed
literals, a unit for each column. Explicit annotations and parameter
expressions retain their units, so `30 [min] -> 0.1 [g/h]` can appear in an
hour-based schedule expressed in mg/h.

Scheduled times and values can be literals or static parameter expressions.
A solve resolves its schedule with the effective parameter values and validates
the times and durations.
Use forcing for a time-dependent rate and a condition event when an action
depends on the evolving state.

For first-order absorption, declare the depot as a state and write the release as
`let release = ka * depot`. Direct bolus doses to the depot with `add` actions.
For an infusion, add the forcing rate to the depot balance. Subtract `release`
from the depot balance and add it to the receiving balance. See the
[repeated oral dose and overlapping infusion models](../developer/helper_equivalence.md#repeated-first-order-absorption).

Reports at a scheduled event time include all simultaneous actions, including at
the final report time. Numerically equal times from repeat arithmetic or unit
conversion retain source order. Infusion and forcing boundaries cannot cause an
earlier report within the same event group. Starting reports after zero still
includes the model's earlier evolution and actions. See the
[event and schedule contract](../developer/event_schedule_contract.md) for the
time tolerance, input-rate boundaries, and supported execution routes.

## Discrete Updates

A pure discrete model declares initial values with `state` and uses a
`discrete` block for synchronous updates:

<!-- dsl-example: discrete-updates -->
```text
discrete {
  every = 1 [h]
  next x = x + increment
  next y = x + y
}
```

The first update occurs at `every`, not at time zero. Every right-hand side is
evaluated from the same pre-update state and all targets commit simultaneously.
The interval must be finite and positive, each target must be a state, and a
target may appear only once. Current pure discrete models cannot also declare
events/timed events; hybrid operator ordering is intentionally deferred.

## Root Events

SciPy execution supports state-triggered resets through continuous numeric root
conditions:

<!-- dsl-example: root-refill -->
```text
event refill {
  condition = central.amount - 10 [mg]
  direction = falling
  add central.amount = 100 [mg]
}
```

Directions are `any`, `rising`, or `falling`. Resets are evaluated from the
pre-reset state and committed atomically. Set `terminal = true` to end the
trajectory after that reset. Use the full state name, including a dotted name
such as `central.amount`, for each reset target. Root events require an adaptive
solver and a finite `max_step` in model time units. Choose the bound to resolve
the fastest expected guard variation. Native LSODA supports root and scheduled
events on supported compiled models. Its sensitivity route requires those
events to occur at distinct times. Generated SciPy modules report root
occurrences. Estimation tasks that omit the step bound emit `CHECK111`.

SciPy locates crossings on the integrated trajectory. Solver tolerances can
affect that trajectory. Root coincidence uses the locator's numerical time
resolution independently of the state tolerance. Simultaneous resets execute
in source order before a scheduled action at the same nominal time. In a
root-event solve, observations at the located crossing or authored checkpoint
include its actions. Earlier observation times use the pre-event trajectory.
When a root coincides with a scheduled action, the checkpoint determines the
observation boundary. A terminal root keeps any observation at that boundary
and takes precedence over the scheduled action. Regenerate standalone modules
to pick up changes to event handling.

<!-- dsl-example: mixed-timed-root-events -->
```text
event dose {
  at = 0 [h]
  add central.amount = 100 [mg]
}
event refill {
  condition = central.amount - 10 [mg]
  direction = falling
  add central.amount = 100 [mg]
}
```

## Sensitivity Tasks

A `sensitivity` block is a top-level task (a sibling of `model`, not nested
inside one) that runs a global sensitivity analysis over an already-declared
model:

<!-- dsl-example: sensitivity-task -->
```text
sensitivity DecaySensitivity for ExponentialDecay {
  design sobol {
    base_samples = 256
    seed = 0
  }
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

- `design sobol` takes `base_samples`, optional `scrambles` for replicated
  Sobol, `second_order`, and `seed`.
- `design morris` takes `trajectories` plus optional `levels`,
  `optimal_trajectories`, `local_optimization`, and `seed`. When selecting
  optimized trajectories, `trajectories` is the candidate count.
- The default seed is 0. Declare the design size with `base_samples` for
  Sobol or `trajectories` for Morris.
- Seed literals use the written integer. A forward seed must fit a signed
  64-bit integer and be exactly representable as a model number. An authored
  sampler seed must fit an unsigned 32-bit integer. The compiler reports a
  fraction or an integer whose value would change in conversion.
- `bootstrap_resamples` defaults to 100 and must be an integer of at least two.
  It controls uncertainty estimation, independently of the design sample count.
  Very small valid budgets produce a precision warning.
- `confidence_level` defaults to 0.95 and must be finite and strictly between
  zero and one. Confidence values are **pointwise interval half-widths**, not
  simultaneous coverage across parameters or metrics. Morris supplies a
  half-width for the mean absolute elementary effect; sigma is a point estimate.
- `parameters` declares one or more `parameter = [lower, upper]` intervals;
  each parameter must be a parameter of the target model and both bounds must
  have a compatible dimension. Bounds may carry units, and compatible units
  are converted to the model's canonical scale.
- `metrics` declares one or more `name = <expression> at <time>` entries; the
  expression and time may reference model parameters, derived values, and
  state/concentration names, evaluated at the given time.

For Sobol analysis, `second_order = true` in the design block estimates
pairwise interactions. It defaults to `false`. With `D` independent parameters and
`N = base_samples`, the design evaluates `N * (D + 2)`
rows without interactions or `N * (2 * D + 2)` with them. Sampling and analysis
always use the same flag; counts are disclosed before execution. Sample counts
are not rounded to powers of two.

Pairwise effects have their own interaction table and plots, with pointwise
confidence intervals. Each unordered parameter pair appears once, in column
order. Disabled/legacy interactions are not represented as zeros. Undefined
constant-output indices display as unavailable; finite negative estimates are
retained. A one-parameter task can request interactions and has no pairs.
Enabling interactions adds hybrid rows. SALib centers across the full design,
so finite-sample first-order estimates may also change; omitted and
explicit-default settings retain existing results exactly. See the runnable
shared-model example `examples/dsl/use/sobol_interactions.kdym`.

For experimental uncertainty across independent Sobol scrambles, set
`base_samples = N` and `scrambles = R` in `design sobol`. The base size per
scramble must be a power of two of at least two, and the scramble count must
be an integer of at least two. Leave `bootstrap_resamples` at its default.
`confidence_level` controls approximate pointwise Student-t intervals based
on variation between complete scrambles.

For `G` independent parameters or groups, the total evaluation cost is
`R * N * (G + 2)` without interactions or `R * N * (2 * G + 2)` with them.
Increasing `N` and increasing `R` are separate decisions. These intervals do
not bound finite-base-size bias or provide simultaneous coverage. D1e3 passed
independent confirmation only within its frozen analytic scope; general coverage
remains unqualified and every result retains `coverage_qualified = false`.

Run `examples/dsl/use/replicated_sobol.kdym` with
`kinedym run examples/dsl/use/replicated_sobol.kdym Replicated --dry-run`
to inspect per-scramble and total costs; omit `--dry-run` to execute. Its small
budgets demonstrate the interface and do not claim scientific qualification.
Alternatively, opt an existing Sobol task in with the paired CLI flags
`--sobol-base-samples 128 --sobol-replicates 16`. Partial pairs and conflicts with
declared replicated budgets fail before execution. Workbench source authoring
uses the same DSL, and tracked Runs retain exact frozen replay. Reopened result
tables, interaction plots and HTML/PDF reports identify the interval method and
preserve unavailable indices and negative estimates. Replicate designs and raw
metrics retain a separate scramble axis in the versioned result artifact.

Set `--workers 2` from the CLI, select **Scramble workers** in the
Workbench analysis settings, or pass `workers=2` to the sensitivity task's `run()` in Python.
Use a positive integer. Execution defaults to one worker and caps the effective
count at the number of scrambles. Streams are assigned before dispatch, so the
qualified environment reproduces the same result across worker counts. Tracked
Runs capture the requested and effective counts for replay. Failure or
cancellation aborts the analysis without publishing partial scrambles. Linux
source lifecycle tests pass. Frozen and other-platform release qualification
remains separate.

For Morris screening, `trajectories` is the number of candidates.
The following settings belong in `design morris`.

- `levels` is an even integer of at least two, default 4. Sampling and
  elementary-effect analysis use the same value.
- `optimal_trajectories` optionally retains an integer number of trajectories
  between two and `trajectories`, inclusive. Omit it to evaluate all candidates.
  A count equal to `trajectories` retains all candidates without
  running selection.
- `local_optimization` is `true` by default. With a smaller retained count,
  `true` uses local selection and `false` uses brute-force selection. With all
  candidates retained, no optimization runs; the requested flag is still
  captured. Local selection is a heuristic, not a guarantee of a global optimum.
  SALib 1.5.2 limits brute-force selection to at most ten retained trajectories;
  its combination-count limit is checked before generating candidates.

For `D` independent parameters, retaining `R` trajectories evaluates
`R * (D + 1)` model rows, even when many more candidates were generated.
The normalized elementary-effect step is `levels / (2 * (levels - 1))`.
The returned effects use unscaled Morris units: a linear output coefficient is multiplied by that parameter's interval
width. The task preserves every retained row and fails the whole Run if a model
row fails. Candidate generation and optimization can be expensive even when
few model rows are retained.

The runnable `examples/dsl/use/morris.kdym` imports the shared decay model,
generates 24 candidate trajectories on six levels and retains eight, giving
24 evaluation rows for two parameters. `kinedym run <source> <task> --dry-run`
reports the resolved Morris counts and numeric array size estimates. Workbench
analysis summaries show estimates for the saved task; Run captures the matching
open source editor, including unsaved changes.

The older `vary { parameter ~ uniform(...) }` spelling is accepted for
migration, but interval declarations are the canonical sensitivity syntax.

Independent Morris population confirmation is an experimental opt-in. Add both
budgets to a Morris task:

<!-- dsl-example: morris-confirmation-budgets -->
```kdym
confirmation_trajectories = 8
confirmation_batches = 32
```

`confirmation_trajectories` is the number of unselected random trajectories per
independent batch (at least one); `confirmation_batches` is the number of batches
(at least two). Both are exact unitless integer literals. Omission preserves
legacy screening and bootstrap behavior. Sobol controls and nondefault
`bootstrap_resamples` conflict with confirmation.

The observed screen retains its original design and mean absolute effect `s`.
Separate random batches estimate the finite-grid population effect `z`, with a
pointwise between-batch Student-t interval `[L,U]`. The reported error of this
observed screen is `s-z`, with interval `[s-U,s-L]`. This describes sensitivity
estimation uncertainty conditional on the model, input intervals, grid and solver
settings. It does not describe parameter or prediction uncertainty, expected
optimizer bias, ranking uncertainty or simultaneous coverage. General coverage
qualification remains false; the bounded D1e8 research study does not qualify
arbitrary models or budgets.

For `G` groups (or parameters), `K` retained screening trajectories, `C` random
trajectories per batch and `B` batches, evaluation cost is
`(K + B*C) * (G + 1)`. Generating screening candidates is separate from these
model solves. The runnable `examples/dsl/use/morris_confirmation.kdym` evaluates
12 screening rows and 768 confirmation rows:

```sh
kinedym run examples/dsl/use/morris_confirmation.kdym Drivers --dry-run
kinedym run examples/dsl/use/morris_confirmation.kdym Drivers --bundle confirmation.zip
kinedym bundle replay confirmation.zip
```

The CLI can also opt a legacy Morris task into confirmation using the paired
`--morris-confirmation-trajectories` and `--morris-confirmation-batches` flags.
An incomplete pair fails before evaluation. When the DSL already declares the
budgets, flags must match both values. JSON and the bundle's
`results/tables/morris-confirmation.npz` retain complete raw evidence; replay
validates their agreement before executing the model.

Workbench supports declared confirmation and an explicit per-run opt-in on
Morris analysis tabs. Both extra budgets are required. Declared/saved budgets
are read-only in the controls; edit the model source or saved configuration to
change them. The Run dialog previews the cost resolved from the current editor,
including unsaved changes. Separate plots show the screen, independent population
and conditional observed-screen error; tables and saved HTML/PDF reports retain
the same meanings. Scientific coverage remains bounded and general coverage is
unqualified. Platform acceptance stays on hold.

See `docs/developer/analysis_backends.md` for how a checked sensitivity task
is executed against the SciPy backend.

Sobol and Morris tasks can group independent varied inputs with a complete
partition. Group order determines effect and hybrid-block order; retained
matrix columns still identify the physical parameters. Each varied parameter
must appear exactly once, and group labels must be unique. An omitted block
preserves ungrouped results. For example:

<!-- dsl-example: sensitivity-groups -->
```text
  groups {
    kinetics = [clearance, volume]
    dose = [initial]
  }
```

Results label these as group effects. Groups do not introduce input correlations.
Morris sigma is unavailable for groups containing multiple parameters. See the
[group contract](../developer/analysis_backends.md#explicit-parameter-groups)
and runnable `examples/dsl/use/sensitivity_groups.kdym`.


## Monte Carlo Tasks

A `montecarlo` block is a top-level task that propagates parameter
uncertainty forward: it samples each varied parameter and evaluates the model's
metrics independently for each draw. Curve summaries may require several solves
as the metric grid is refined.

<!-- dsl-example: monte-carlo-task -->
```text
montecarlo DecayUncertainty for ExponentialDecay {
  metric_times = until 24 [h]
  samples = 2000
  seed = 20260905

  vary {
    k ~ lognormal(meanlog = -1.6, sdlog = 0.25)
    V ~ uniform(lower = 4 [L], upper = 6 [L])
  }

  metrics {
    conc_12h   = conc at 12 [h]     # point evaluation
    exposure   = auc(conc)          # PK-library function
  }
}
```

- `samples` (required, `> 0` — `CHECK054`) is the number of draws; `seed`
  is optional and defaults to a fixed value so runs are reproducible.
- `vary` entries are `parameter ~ distribution(...)`, where `parameter` is a
  model parameter (`CHECK005` otherwise) and the distribution is one of
  (`CHECK056` otherwise):
  - `uniform(lower =, upper =)`, `loguniform(lower =, upper =)` use named
    bounds in the parameter's units; positional bounds are rejected (`CHECK064`);
  - `normal(mean =, sd =)` uses the parameter's dimension for both arguments;
    `lognormal` takes one location keyword — `meanlog` (dimensionless log-scale
    mean) or `gm` (geometric mean, in the parameter's units) — and one scale
    keyword — `sdlog` (dimensionless log-scale SD) or `gsd` (dimensionless
    geometric SD `> 1`). The legacy `lognormal(mean =, sd =)` spelling is
    rejected (`CHECK064`);
  - `truncnormal(mean =, sd =, lower =, upper =)`; omit `upper` for a
    normal conditioned to lie above `lower`;
  - `trunclognormal` takes the same location/scale keywords as `lognormal`,
    plus required `lower` and optional `upper` in natural parameter units;
    `lower = 0` leaves the positive lower tail untruncated;
  - `folded_student_t(df =, loc =, scale =)` draws `abs(StudentT(df, loc, scale))`;
  - `beta(alpha =, beta =)` draws on the standard unit interval, as in priors
    and conditional distributions. `scaled_beta(alpha =, beta =, lower =, upper =)`
    draws on an explicit interval in forward sampling. Bounds on `beta` are
    rejected (`CHECK064`). The unit interval uses the parameter's model units;
    scaled bounds may carry compatible units. `scaled_beta` is available only
    for forward sampling;
  - `gamma(shape =, rate =)`, `invgamma(shape =, scale =)`,
    `exponential(rate =)`, `halfnormal(sd =)`, `halfcauchy(scale =)`,
    `poisson(rate =)`, and `binomial(probability =, trials =)`.
- Distribution locations, scales, and bounds must be dimensionally compatible
  with the varied parameter; a compatible different scale (e.g. `[1/min]` for a
  `[1/h]` parameter) is converted automatically.
  Shape/count/probability arguments are dimensionless; gamma/exponential rates
  have the reciprocal parameter dimension. Count-family targets are unitless.
- Distribution arguments must evaluate to finite numbers before drawing samples.
  Scales and shapes must be positive, and bounds must be ordered. Forward
  sampling permits deterministic `normal(sd = 0)` and equal bounds for `uniform`
  and `loguniform`; loguniform bounds must still be positive. Poisson permits
  rate zero; binomial permits zero trials and probabilities zero or one.
  Continuous inference distributions require nonzero spread and interval width.
- Distribution arguments can reference model parameters. If a formula depends on
  a varied parameter, it is evaluated using the value sampled for that draw. Each
  `vary` entry replaces its target's default formula. Cycles through distributions
  and active formulas are rejected (`CHECK006`).
- Affine unit offsets apply to locations and bounds, never to SDs or scales.
  For a parameter in kelvin, `normal(mean = 20 [degC], sd = 2 [degC])` has mean
  293.15 and SD 2. This convention also applies to priors and conditionals.
- `metrics` uses the shared metric grammar (see [Metrics](#metrics) below):
  a PK-library function (`exposure = auc(conc)`) or a point evaluation
  (`conc_12h = conc at 12 [h]`). `plots { }` and `export { }` are the same
  shared readout blocks a `scenario` uses (`monte_carlo_interval(conc)` for
  the prediction band).
- `kinedym.run_monte_carlo(model, task)` returns per-draw
  `parameter_samples` and `metric_values` plus a mean / std / 5-50-95
  percentile `metric_summary` for each metric. NumPy draws the parameters.
  Supported continuous models use native LSODA by default. Discrete and
  stateless models and stochastic point readouts use SciPy. Metric-grid
  refinement can require multiple trajectory evaluations for curve summaries. See
  `docs/developer/analysis_backends.md` for details.

## Ensemble Tasks

An `ensemble` block is `montecarlo` with the parameter sets **supplied**
in an external file: it evaluates model metrics for each row, using the same
metric-grid refinement as Monte Carlo. An optional `vary` block can sample
additional values or replace selected file values before evaluating each row.

<!-- dsl-example: ensemble-task -->
```text
ensemble PosteriorPredictive for ExponentialDecay {
  parameters = import("posterior_draws.csv") {
    param k = "rate_per_min" [1/min]
    param V = "volume_ml" [mL]
  }
  metric_times = until 24 [h]

  metrics {
    conc_12h = conc at 12 [h]
    exposure = auc(conc)
  }
  plots  { conc_band = monte_carlo_interval(conc) }
  export { formats = csv }
}
```

- `parameters = import("<file>.csv")` (required — `CHECK069`). By default,
  the headings must match model parameter names and values use model units.
  Add named column bindings to use different headings or units. Only the
  selected columns enter the parameter table, and the preflight records the
  bindings and the source file hash.
- `metrics` (required — `CHECK070`), `plots`, `export` are the same shared
  readout blocks as `scenario` / `montecarlo`.
- Optional `vary { parameter ~ distribution(...) }` uses the forward
  distributions available to Monte Carlo. Updates run in declaration order for
  each row and can reference the row's values and earlier updates. Parameter
  formulas use those current values, and imported or updated parameters supply
  values in place of their formulas. A self-reference reads the current imported
  value or evaluates the current formula. Targets must be unique.
  `seed = <nonnegative integer>` selects the PCG64 stream; the default is
  `20260905`. Both the final sampled table and seed are retained in results.
- `load_model(path=...).task("PosteriorPredictive", kind="ensemble").run()` returns an
  `EnsembleResult`: the final `parameter_table`, per-row `metric_values`,
  and a mean / std / 5-50-95 `metric_summary` for each metric. One SciPy
  evaluation per row, with extra solves when metric-grid refinement requires
  them. Use it for posterior predictive checks, replaying an external sampler,
  or a hand-built what-if grid.

## Parameter Estimation

Estimation declarations keep the data mapping, prior model, and sampler
configuration in the DSL. Backend-specific options are passed as named
arguments and are preserved in the IR for the selected execution backend:

<!-- dsl-example: flat-estimation -->
```text
model FittedDecay {
  param k [1/h] = 0.2
  state signal [unitless] = 1
  d(signal)/dt = -k * signal
  output signal = signal
}

estimation DecayFit for FittedDecay {
  data {
    source "data/decay.csv" {
      time = "time_h" [h]
      observe signal = "signal" [unitless]
    }
  }
  priors {
    k ~ lognormal(gm = 0.2 [1/h], sdlog = 0.5)
  }
  likelihood {
    error = normal
    noise = 0.02
  }
  integration = lsoda(rtol = 1e-9, atol = 1e-12)
  sampler = nuts(chains = 4, draws = 2000,
                 tune = 1000, seed = 42)
}
```

This is a flat (fully pooled) fit. The file must contain the named time and signal
columns. A grouped source can add `id individual = "subject"` and other
declared levels in its `source` block. Use
`kinedym run model.kdym DecayFit --dry-run` to check file and column bindings,
units, and the numerical route before sampling. Checked DSL tasks require a
`sampler` assignment. The lower-level Python `estimate_hierarchical_parameters` API has
its own sampler default. Kinedym NUTS uses compiled native LSODA sensitivities. Choose another native Hamiltonian sampler by
changing the task's `sampler` declaration.

<!-- dsl-example: hmc-sampler -->
```text
  sampler = hmc(chains = 4, draws = 2000,
                 tune = 1000, seed = 42, num_steps = 8)
```

<!-- dsl-example: random-hmc-sampler -->
```text
  sampler = random_hmc(chains = 4, draws = 2000,
                 tune = 1000, seed = 42, min_steps = 2, max_steps = 16)
```

Omit `num_steps` to give static HMC a trajectory of length `2π`. Omit
`min_steps` and `max_steps` together to draw randomized HMC's leapfrog count
from 1 through `round(2π / step_size)` after warmup. These draw counts specify
a run, not a guarantee of convergence. For grouped
data, declare group-column mappings and a hierarchy as described under
[Nested hierarchies](#nested-hierarchies).

Write the CSV column's units after the time and observation bindings. For
example, `time = "t_min" [min]` converts to the model clock, and
`observe amount = "mass_g" [g]` converts to the model's amount unit before
constructing the likelihood. When a binding omits its unit, Kinedym uses the
model's clock or output unit. Each source can name its own columns and units.

Natural-scale prior arguments may likewise carry compatible units. They are
converted once to the fitted parameter's model unit; log-scale arguments and
shape parameters remain unitless, while gamma/exponential rates use the
reciprocal parameter unit. Unannotated values are interpreted in model units.

Prior arguments accept arithmetic (`+`, `-`, `*`, `/`, `^`), `sqrt`, `log`,
`exp`, `abs`, `convert(value, [unit])`, and fixed model parameters. The task
evaluates these arguments once before sampling.
Population priors (including latent spread priors), noise priors, and fixed noise
use this rule.
Compatible units are converted during evaluation. Logarithms and exponentials
require dimensionless inputs; a variance has squared parameter units.

The task's `likelihood` block sets the shared error family and noise. Inside it,
`output liver.conc { noise = 0.05 [mg/L] }` gives that observed output a fixed
scale of its own. The output inherits settings its clause omits. An output
clause without `from` applies wherever a source observes that output. Use
`output positives from "lab_a.csv" { error = binomial(trials = "tested") }`
to bind a source-specific trial column. The file name must match a declared
source, and each observation can match at most one output clause. Provide a
binomial trial column for every source that observes that output, either with
its own clause or with the shared binomial default.

An explicit hierarchical distribution may add `conditioned = <constant>` to
retain its density at a fixed group value, for example
`individual ~ normal(mean = population(mu), sd = 2, conditioned = 1.5)`.
This removes the node's sampling coordinates while retaining its density and
its role as a parent of other nodes. No transform Jacobian applies to the fixed
value. The constant may carry units compatible with the parameter and applies
to every group at that declared level. Use separate source nodes when fixed
values differ by group. Conditioned distributions currently require
`random_walk()`.

An explicit conditional can instead declare `initial = <constant>` in the
parameter's natural units. This sets its initial value for every group at that
level and keeps its sampling coordinates and density unchanged. `initial`
cannot reference sampled parameters or coexist with `conditioned`. Use
`initialize_from_map = false` in a native `random_walk` or `demetropolisz`
sampler to start directly from declared values; otherwise MAP initialization
can replace them. Invalid initial support fails during target construction.

A per-output Normal or lognormal likelihood can also reuse an existing fitted
model parameter with `noise = sampled(sd_parameter)`. The parameter must have a
prior or an explicit hierarchy; group-specific values follow the observation's
group. This creates no additional noise sampling site and preserves sharing
between outputs and model equations. The supported variance/geometric-SD
conversions are `sqrt(sampled(variance_parameter))` and
`log(sampled(geometric_sd_parameter))`. Units are converted before applying the
conversion. Invalid scales reject the proposal. This form currently requires
`random_walk()` and belongs in an `output` clause inside `likelihood`.

A scale can instead be computed by the model: `noise = prediction(sd_output)`,
`sqrt(prediction(variance_output))`, or `log(prediction(geometric_sd_output))`.
The named state/derived output is recomputed at each observation time using
the current parameters and group inputs, even if it is not itself observed.
Units are converted before the transform. This binding has the same per-output
placement, random-walk sampler restriction, and invalid-scale rejection as
`sampled(...)`.

<!-- dsl-example: prior-expressions -->
```text
model PriorExpressions {
  param baseline = 2 [g]
  param variance = 0.25 [g^2]
  param x = 2 [g]
  let value = x
  output value
}
estimation Fit for PriorExpressions {
  data {
    source "observations.csv" {
      time = "time_h" [h]
      observe value = "mass_g" [g]
    }
  }
  priors { x ~ normal(mean = baseline, sd = sqrt(variance)) }
  likelihood {
    noise ~ halfnormal(sd = sqrt(variance) / 2)
  }
  sampler = random_walk()
}
```

Here the prior mean and SD resolve to 2 g and 0.5 g; the noise prior's SD is
0.25 g. Only `x` is fitted. A prior cannot reference any fitted parameter,
including itself, or a data-bound covariate. Indirect references through other
parameters are also rejected. States, derived values, time, scope functions,
and user-defined functions are unavailable in this static context. Use an
explicit conditional distribution for dependencies on sampled values.

When preparing task IR through the Python API, pass the matching model to
`random_effects_from_task(task, model)` and `noise_spec_from_task(task, model)`
so fixed parameter names and target units can be resolved.

Each `data` block contains one or more `source "path"` blocks. Each source binds
its time column with `time = "column" [unit]` and its observed outputs with
`observe output = "column" [unit]`. Rows are flattened onto the
union time grid and one model solve supplies every output. The current task-wide
likelihood supplies defaults to all mapped outputs, with optional per-output
overrides. Sampler and integration choices are independent declarations with a
checked compatibility matrix. Set the backend and its options in a task-level
integration assignment.

<!-- dsl-example: integration-assignment -->
```text
integration = lsoda(
  rtol = 1e-9,
  atol = 1e-12,
  sensitivity_rtol = 1e-7,
  sensitivity_atol = 1e-9
)
```

Omit the integration assignment to use the sampler's default solver. Use
`integration = auto(rtol = 1e-9)` to set a tolerance while keeping automatic
solver selection. Replay uses the solver recorded by the Run for this form.
The `method` and `fixed_step` options select SciPy when using `auto`. Use
`integration = scipy(method = LSODA, rtol = 1e-9, atol = 1e-12)` to select
SciPy LSODA explicitly for a gradient-free fit.

Native LSODA estimation also accepts ordered vectors and complete named
tolerance rows. For a model with integrated states `central.amount` and `trace`
and one selected physical sensitivity parameter `k`, write:

<!-- dsl-example: native-component-tolerances -->
```text
integration = lsoda(
  atol = tolerances(central.amount -> 1e-15 [g], trace -> 1e-15),
  sensitivity_atol = tolerances(
    tangent(central.amount, k) -> 1e-12 [g*h],
    tangent(trace, k) -> 1e-17
  )
)
```

`atol = vector(1e-12, 1e-15)` follows integrated state order. A sensitivity
vector follows **parameter-major, state-minor** order: every state for the first
selected physical parameter, then every state for the next. Named rows must
include every state or `(state, parameter)` pair, including any extra algebraic
parameter columns selected by the native target. Duplicate rows, unknown names,
wrong lengths and nonpositive/nonfinite values are rejected before execution.

Entries may be numeric literals in each state's native unit, or in native
`state unit / parameter unit` for sensitivities. Quantity literals are converted
to those coordinates before execution. For states in `mg` and `k` in `1/h`,
`1e-15 [g]` resolves to `1e-12 [mg]`, and a tangent weight `1e-12 [g*h]`
resolves to `1e-9 [mg*h]`. Scalars, vectors and named rows may contain quantities;
scalar quantities broadcast physically, so their native numerical weights can
differ between states with different unit scales. Numeric and quantity entries
may be mixed. Quantity conversion requires recorded native units. Incompatible,
unknown and nonlinear units, or conversions producing zero or nonfinite weights,
are rejected. Affine temperature units represent differences: a tolerance of
`1 [degC]` is `1 [K]`, without a temperature offset. Tangents use difference
units for both state and parameter. Relative tolerances remain scalar. Value-only
random walk and DEMetropolisZ accept state tolerances and reject sensitivity options. `vector`, `tolerances` and `tangent`
are integration data constructors rather than executable model functions.

Workbench shows effective values and units, with authored quantities visible in
the native component tolerance readout. **Edit scientific settings…** can
propose edits to integration options and sampler budgets. Review the diff and
apply it to the model draft, or edit the declaration in the model editor. A Run
captures the matching open source, resolved coordinates, tolerance settings, and
checkpoint round size. Frozen reruns use that round size to reproduce sampler
randomness.

| sampler | integration | scope |
| --- | --- | --- |
| `nuts(...)` | `lsoda(...)` | supported flat and hierarchical native gradient targets |
| `hmc(...)` | `lsoda(...)` | supported flat and hierarchical native gradient targets |
| `random_hmc(...)` | `lsoda(...)` | supported flat and hierarchical native gradient targets |
| `random_walk(...)` | `scipy(...)` | flat and hierarchical |
| `random_walk(...)` | `lsoda(...)` | native value-only ODE target, flat and hierarchical |
| `demetropolisz(...)` | `scipy(...)` | flat and hierarchical |
| `demetropolisz(...)` | `lsoda(...)` | native value-only ODE target, flat and hierarchical |

Kinedym does not choose among these kernels. Omit `sampler` and the run uses
NUTS. For which name to use on a given model, see
[Choosing an estimation sampler](../sampler_selection.md).

DEMetropolisZ is a gradient-free alternative to component-wise random walk.
It proposes a difference between two past chain states plus Gaussian noise,
then accepts or rejects the whole parameter vector. Each chain keeps its own
history and random stream. It supports `draws`, `tune`, `chains`,
`seed`, `profile`, `max_draws`, and the same convergence and health thresholds
as random walk. Its Gaussian-noise scale is tuned during warmup and frozen for
retained draws. Random-walk controls such as `proposal_scale`,
`adaptation_rate`, and `target_accept_prob` do not apply.

<!-- dsl-example: demetropolisz-native-sampler -->
```text
integration = lsoda(rtol = 1e-9, atol = 1e-12)
sampler = demetropolisz(chains = 4,
                       tune = 2000, draws = 2000, seed = 42)
```

Omitting `integration` selects native LSODA shared-state sensitivities for
Kinedym NUTS, static HMC, and randomized HMC, and SciPy/LSODA for random
walk and DEMetropolisZ. Both use state
`rtol=1e-9`, `atol=1e-12` defaults; native gradient estimation also uses
`sensitivity_rtol=1e-7`, `sensitivity_atol=1e-9`. Explicit SciPy methods are
`LSODA`, `RK45`, `RK23`, `DOP853`, `Radau`, and `BDF`. Root-event estimation
requires `max_step` in model time units for both solvers: use
`integration = scipy(max_step = 0.02)` for random walk or DEMetropolisZ, or
`integration = lsoda(max_step = 0.02)` for any native sampler. Choose a bound
that resolves the fastest expected guard variation. The value-only native
LSODA route for random walk and DEMetropolisZ requires a C compiler and a
supported native model; it rejects sensitivity options because those samplers
do not use gradients.

NUTS accepts `max_tree_depth`; HMC accepts either `trajectory_length` or
`num_steps`. Randomized HMC (`random_hmc`) accepts `min_steps` and `max_steps`
together, or neither. When both are omitted, warmup adapts the step size and
then draws the leapfrog count from 1 through `round(2π / step_size)`. These
Hamiltonian samplers accept `step_size`, `target_accept_prob`, and `dense_mass`.
`chains` sets the number of independent chains for all samplers. Native
gradient estimation accepts `chain_method = sequential`.
Native Mici NUTS, static HMC, randomized HMC, random walk, and DEMetropolisZ
use one chain worker by default. Choose **Chain workers** in the Workbench
analysis settings, pass `--workers 2` to a named estimation task on the CLI, or
pass `workers=2` to the estimation task's `run()` in Python. The number of workers cannot
exceed the number of chains. Each worker constructs its own target in memory.
Native Mici NUTS accepts experimental
`joint_adaptation = true` to learn one step size and mass matrix across chains.
The default `false` adapts each chain separately. This option requires at least
two chains and freezes adaptation after warmup, including when `max_draws`
continues retained draws in rounds. Native NUTS with independent or joint
adaptation, static/randomized HMC, random walk, and DEMetropolisZ support
parallel `max_draws` rounds.
Static and randomized HMC use independent adaptation. Their trusted checkpoints
may resume with a different worker count while keeping the same chain count,
seed, kernel geometry, solver settings and retained-round size. Execution history
records worker counts and draw ranges; the default remains one worker.
Adaptive stopping evaluates every unconstrained coordinate's R-hat, bulk ESS,
tail ESS, and MCSE/SD after each `draws`-sized retained round. Set
`max_draws` to the per-chain cap, for example `draws = 250, max_draws = 10000`.
The thresholds are `convergence_rhat_max` (default 1.01),
`convergence_ess_min` (default 400), `convergence_tail_ess_min` (defaults to
`convergence_ess_min`), and `convergence_mcse_sd_max` (default 0.05). Two
consecutive passing checks allow a run to stop before the cap. Estimation
results record each precision check and the final stop reason. A sampler with
`draws = 10000` cannot stop before 10,000 retained
draws because that is its first convergence check. Parallel native NUTS and HMC reconstruct
each chain target in a fresh process at every round while carrying its Mici
chain state, adapted metric, step size, and RNG forward. More frequent checks
increase process and target setup cost; choose a round size large enough for
the model's per-draw cost to dominate that setup.
With `joint_adaptation = true` and `workers > 1`, Mici advances warmup chains
in parallel and combines their step-size and metric adaptation at each stage
boundary. It then samples retained chains in parallel using the shared adapted
metric and step size. Concurrent chain targets use more memory.
Native NUTS also accepts experimental `auto_mass = true` as an alternative to
an explicit `dense_mass` setting. It runs a separate, discarded diagonal-mass
pilot with 75 to 133 warmup iterations (capped by `tune`) and 16 to 32
retained iterations per chain. It requires at least two chains and at most
64 unconstrained coordinates, and selects
dense mass when pooled within-chain absolute correlation reaches 0.9 or at
least three pilot draws (and 2% of them) complete the configured maximum-depth
tree. If pilot
warmup is shorter than `max(50, 2 * coordinates)`, it keeps diagonal mass
and records that the evidence was insufficient. The selection, pilot and
production seeds, and pilot cost appear in result provenance; production
starts with a fresh warmup and never retains pilot draws. `joint_adaptation`
is still selected explicitly by the user.
Random walk accepts `proposal_scale`, `adaptation_rate`, and
`target_accept_prob` (default 0.44); adaptation freezes before retained draws.
It is a continuous component-wise Metropolis analog of MCSim, not pathwise
sampler parity. Tempering is not yet executable.

The `smoke` and `release` inference profiles are named configurations for
sampling budgets and diagnostics, not convergence guarantees. The resolved
profile and its expanded settings are written into the estimation result bundle
so a replay does not depend on later changes to profile defaults.

The typed declaration is available as `ProgramIR.estimation_tasks`;
`kinedym.hierarchical.estimate_task_parameters` validates every combination and
raises rather than silently selecting another backend. See
[Analysis Backends](../developer/analysis_backends.md#hierarchical-and-flat-estimation-execution)
for the execution bridge, and note that every prior above (`normal` included)
is on the *natural* scale of the parameter it constrains, never its log.

`evaluate_posterior_predictions(model, parameter_draws, times, outputs=...)`
evaluates latent (noise-free) outputs for supplied posterior draws at an
explicit time vector. Parameter arrays may be shaped `[draw]` or
`[chain, draw]`; the returned arrays preserve those sample axes and append the
time axis. Set `include_observation_noise=True` and provide the fitted `noise`
(plus `noise_proportional` for `combined`, or `trials` for `binomial`) to draw
from the same observation family used by estimation. Multi-output fits may map
each output name to its scalar or posterior-array `noise` and
`noise_proportional` scale. The seeded simulation supports every declared error
model and rejects latent values outside that family's support.

Prior families: `normal`, `lognormal`, `trunclognormal`, `halfnormal`, `halfcauchy`, `uniform`, `loguniform`,
`truncnormal`, `student_t`, `folded_student_t`, `beta`, `gamma`, `invgamma`,
`exponential` (`CHECK044` otherwise). Bounds belong to `truncnormal`; `normal`
always describes an untruncated normal. `truncnormal` requires `lower`; omitting
`upper` means no upper bound, consistently in forward calls, priors, and conditionals.

`loguniform(lower = 0.1, upper = 10)` is uniform in log space, with density
`1 / (x * log(upper/lower))` on its finite, strictly positive interval. The
median is `sqrt(lower * upper)`. Explicit hierarchy rows can use sampled bounds.
The importer-only compatibility family `mcsim_loguniform` retains MCSim 6.2.0's
`1 / (x * (upper-lower))` factor instead; it is available in priors and explicit
conditionals so imported targets retain their original bound-dependent weights.

`trunclognormal(gm = 1, gsd = 1.5, lower = 0.1, upper = 5)` conditions the
underlying lognormal on those natural-scale bounds. `gm` and `gsd` describe the
**untruncated** base distribution; `gm` need not lie within the bounds and is not
generally the truncated distribution's median. The `meanlog`/`sdlog` alternatives
have the same meaning as for `lognormal`. `lower` must be finite and nonnegative;
`upper`, when supplied in the DSL, must be finite and exceed `lower`. Omitting
`upper` leaves the upper tail unbounded. Values remain strictly positive, even
with `lower = 0`, and `support = real` is rejected.

The normalized density and parameter-dependent truncation normalizer are used in
native estimation. Hierarchical rows may use sampled expressions
for means, scales, and bounds; invalid bounds reject a proposal. Bounds and `gm`
use the fitted parameter's units; `meanlog`, `sdlog`, and `gsd` are dimensionless.

`invgamma(shape = a, scale = b)` uses the same shape/scale convention in forward
sampling, population priors, and explicit conditionals. Both arguments must be
finite and positive: `shape` is dimensionless and `scale` has the parameter's
units. For example, `invgamma(shape = 3, scale = 10 [L])` describes a positive
volume with mean 5 L. Unit annotations are supported in forward calls, priors,
and explicit conditionals. The mean is `b / (a - 1)` when
`a > 1`; it is undefined for `a <= 1`. Native initialization uses the finite mode
`b / (a + 1)`. MCSim `InvGamma` imports preserve this parameterization.

An unbounded `normal` or `student_t` parameter has real support and uses an
identity transform, so its posterior may be negative. Intrinsically positive
families and nonnegative bounds use positive support. Use
`truncnormal(mean = 1, sd = 0.5, lower = 0)` for a normal conditioned to be
positive. Use `folded_student_t(df = 5, loc = 1, scale = 0.5)` for the absolute
value of a Student-t draw. Folding adds the densities at `x` and `-x`; truncation
conditions on the stated interval and renormalizes. These differ for a nonzero
location. The Student-t `df` is dimensionless; `loc` and `scale` use the target's
units. `normal(..., support = positive)` and `student_t(..., support = positive)`
are rejected; support metadata cannot change a family's density.
Observation-noise priors require positive support. A hierarchy's child family
specifies its own support independently of the population prior: `normal` permits
signed children, while `lognormal` gives positive children. Declare a separate
latent spread with a positive prior when estimating a conditional SD or scale;
nonpositive sampled scales reject that proposal.

`uniform(lower = ..., upper = ...)` and `truncnormal(...)` accept finite negative
bounds, including intervals entirely below zero. When the lower bound is negative
after conversion to the parameter's units, the prior uses natural-scale inference
coordinates. Its density remains zero outside
the declared interval. Nonnegative intervals retain positive coordinates by
default. `support = positive` with a negative lower bound is rejected; it does
not silently clip the interval. Use `truncnormal` for a normal prior with signed
bounds.

`lognormal` uses one parameterization everywhere — estimation priors,
hierarchy children, `noise ~ ...`, and `montecarlo` `vary`. It takes one
location keyword and one scale keyword, and each keyword names its own scale:

- location: `meanlog` — mean of the underlying normal (log scale); or `gm` —
  geometric mean, i.e. the median, on the natural scale;
- scale: `sdlog` — SD of the underlying normal (log scale); or `gsd` —
  geometric SD, a dimensionless multiplicative spread `> 1`.

So `lognormal(meanlog = μ, sdlog = σ)` is `LogNormal(μ, σ)`, and
`lognormal(gm = g, gsd = G)` lowers to `LogNormal(log(g), log(G))`; the mixed
forms `lognormal(gm =, sdlog =)` and `lognormal(meanlog =, gsd =)` are also
allowed. None of these is the arithmetic mean / SD of the random variable.

The older bare `lognormal(mean =, sd =)` is rejected (`CHECK044` in a prior,
`CHECK064` in a `vary` entry): it silently meant log-scale in Monte Carlo but
natural-scale in a prior. It maps to `lognormal(meanlog = a, sdlog = b)` in a
`vary` entry and `lognormal(gm = a, sdlog = b)` in a prior, with the same numbers.

### Error model

By default the observation likelihood is additive Gaussian
(`y ~ Normal(prediction, sigma)`). Put the error family and its scales in a
`likelihood { ... }` block:

<!-- dsl-example: likelihood-block -->
```text
likelihood {
  error = combined
  noise ~ halfnormal(sd = 0.3)
  noise_proportional = 0.05
}
```

`error = <family>` picks another likelihood:

| `error =` | likelihood | scale |
| --- | --- | --- |
| `normal` (default) | `Normal(pred, sigma)` | `noise` → sigma |
| `lognormal` | `LogNormal(log(pred), sigma)` — multiplicative | `noise` → sigma (log-scale SD) |
| `proportional` | `Normal(pred, sigma * abs(pred))` | `noise` → sigma (fractional CV) |
| `combined` | `Normal(pred, sigma_add + sigma_prop * abs(pred))` | `noise` → sigma_add, `noise_proportional` → sigma_prop |
| `binomial(trials = "col")` | `Binomial(trials, pred)` — `pred` is a probability | none |
| `bernoulli` | `Bernoulli(pred)` | none |
| `poisson` | `Poisson(pred)` — `pred` is a rate/count | none |

`binomial` needs `trials = "<column>"` (`CHECK060`); `bernoulli`/`poisson`/
`binomial` take no `noise` (`CHECK060`); `noise_proportional` requires
`error = combined` (`CHECK060`); an unknown family is `CHECK059`. For
`lognormal`/`proportional`/`combined`, `noise ~ ...` / `noise = <value>`
still tunes or fixes the scale as for `normal`.

Proportional noise requires a finite nonzero prediction and a finite positive
scale. Its reference is zero in the modeled output unit. Multiplicative unit
changes preserve likelihood ratios. For temperature, use an absolute unit such
as kelvin when the fraction refers to absolute temperature. Use `combined`
with a positive additive scale when the model can predict
zero. A task-wide proportional likelihood with no `noise` declaration uses a
half-normal prior with dimensionless SD 1. A mixed likelihood with implicit
noise uses this same prior and scales each absolute component in its own
output units. An output that switches between proportional and absolute
noise needs its own `noise` declaration when the task declares a shared
scale. Fits under
`kinedym.proportional-gaussian/v2` use the stated fractional
scale in the declared measurement units. Previously saved fits used a
`1e-9` additive floor in those units. Keep the earlier fit artifacts with their
original settings and start a new fit to use the current likelihood. Earlier
proportional checkpoints cannot resume under the current likelihood.

Every declared prior's population parameter is fit whether or not a
`hierarchical { }` block is present — omitting the hierarchical spec runs a
flat, fully-pooled fit instead of a nested one. The following fragment is
**invalid** and is rejected with `CHECK096`; it does not enable partial pooling:

<!-- dsl-example: rejected-hierarchical-over -->
```text
hierarchical over subject_id
```

Use a `hierarchical { }` block and group-column mappings, as below, to fit
between-group variability.

### Nested hierarchies

A hierarchy row `level ~ distribution(...)` gives the distribution of that
level's parameter value. Declare sampled spreads as typed latents with their own
priors. The spine can be any depth; `nested` shares it across parameter blocks.
For example, this model samples log-space SDs for each varying level:

<!-- dsl-example: nested-hierarchy -->
```text
latent {
  omega_k_species [unitless]
  omega_k_study [unitless]
  omega_k_individual [unitless]
  omega_v_study [unitless]
}
priors {
  k ~ lognormal(gm = 0.2, sdlog = 0.5)
  V ~ lognormal(gm = 1, sdlog = 0.2)
  omega_k_species ~ halfnormal(sd = 0.5)
  omega_k_study ~ halfnormal(sd = 0.3)
  omega_k_individual ~ halfnormal(sd = 0.2)
  omega_v_study ~ halfnormal(sd = 0.2)
}
hierarchical {
  nested species -> study -> individual
  k {
    species ~ lognormal(gm = parent(k), sdlog = population(omega_k_species))
    study ~ lognormal(gm = parent(k), sdlog = population(omega_k_study))
    individual ~ lognormal(gm = parent(k), sdlog = population(omega_k_individual))
  }
  V { study ~ lognormal(gm = population(V), sdlog = population(omega_v_study)) }
}
```

For one level, write `nested individual`. A bare parameter block uses the
levels it names in its rows, ordered by the shared `nested` declaration.
To give a parameter an explicit chain, declare `nested volume_groups = study`
and write `V in volume_groups { ... }`. Named chains can use one or more
levels. Each parameter's chain follows the same data containment order.
Bind the hierarchy levels with `id` entries in each data source. Kinedym
checks actual containment when it loads the data.

The child's distribution determines its support and link, independently of the
population prior. A hierarchy `halfnormal(...)` row therefore samples a positive
child value directly. It never declares a prior on a hidden SD. Fixed spreads can
be written directly, without a separate latent:

<!-- dsl-example: conditional-hierarchy -->
```text
hierarchical {
  nested study -> individual
  k {
    study ~ lognormal(gm = population(k), sdlog = 0.3)
    individual ~ lognormal(gm = parent(k), sdlog = 0.2)
  }
}
```

Explicit scalar continuous conditionals support multiple families, arithmetic,
and scoped dependencies. `population(p)` selects the population value;
`parent(p)` selects the nearest strict ancestor value, falling back to population;
`at(p, level)` requires a value at that exact level. A parameter with explicit
conditionals at every declared level can omit its population prior. Population
references and parent fallbacks then fail if no population exists. Argument expressions accept
compatible unit literals and carry referenced parameter units through arithmetic.
SDs have target units, variances have squared units, rates have reciprocal units,
and shape/log-space arguments are dimensionless. Bare numbers use model units.
For a dimensional logarithm, specify a reference such as `log(p / 1 [mg])`;
lognormal `gm` converts to the child model unit before taking its log. See the
[conditional hierarchy contract](../developer/conditional_hierarchical_parameters.md#explicit-conditional-families-2026-09-16)
for supported families, dependency validation, sampler restrictions, and unit limits.
For variance inputs, see the
[`normal_v` and `lognormal_v` equivalents](../developer/conditional_hierarchical_parameters.md#specifying-variance-equivalents-of-normal_v-and-lognormal_v),
including log-space variance and the current population-prior restrictions.

### Hierarchy sampling coordinates

A `coordinates { }` block chooses how the sampler represents each hierarchy
level. It never changes the statistical model or the reported posterior; group
values are always reported on their natural scale.

- `centered` (the default) samples each group's value directly: the value
  for `normal`/`student_t`, the log value for positive families.
- `noncentered` samples a standardized offset `z` and sets the group's
  (log) value to `location + scale * z`. It applies only to `normal`,
  `lognormal` (on the log scale) and `student_t` rows, which have an exact
  affine standardization.

<!-- dsl-example: hierarchy-coordinates -->
```text
latent {
  omega_k_study [unitless]
  omega_k_individual [unitless]
}
priors {
  k ~ lognormal(gm = 0.2, sdlog = 0.5)
  omega_k_study ~ halfnormal(sd = 0.2)
  omega_k_individual ~ halfnormal(sd = 0.2)
}
hierarchical {
  nested study -> individual
  k {
    study ~ lognormal(gm = parent(k), sdlog = population(omega_k_study))
    individual ~ lognormal(gm = parent(k), sdlog = population(omega_k_individual))
  }
}
coordinates {
  k.study = noncentered
}
```

Each entry is `selector = centered|noncentered`. `parameter.level` selects one
level; `parameter` (or `parameter.*`) all levels of a parameter; `*.level` one
level of every parameter; and `*` every level. The most specific entry decides:
`parameter.level` over `parameter` or `*.level`, over `*`. Equally specific
entries that disagree, duplicate selectors, and unknown parameters or levels are
errors (`CHECK113`). An exact `parameter.level` entry must name a supported row;
broader entries make only supported rows non-centered and must match at least
one. Other families, conditioned rows, or a block without `hierarchical { }`
are rejected:

<!-- dsl-example: rejected-noncentered-family -->
```text
hierarchical {
  nested study
  k { study ~ gamma(shape = 2, rate = 10) }
}
coordinates { k.study = noncentered }
```

Prefer non-centered coordinates for a level whose spread is weakly informed,
typically one with few groups or little data per group. There the centered
posterior forms a funnel as the spread approaches zero, which samplers
under-explore. Keep centered coordinates where the data inform each group well;
non-centering then creates the opposite geometry. In the bounded
hierarchy example
(two studies, four subjects, three precise observations per subject),
non-centering only the study level recovered the reference posterior for
static HMC, randomized HMC and NUTS. Non-centering the subjects as well left
static and randomized HMC unable to mix the population volume. `kinedym describe --text`
lists the resolved coordinate of every level, and results record each site's
coordinate as `standardized_offset`, `log_value` or `value`. Compiled
random-walk targets fall back to the equivalent Python target for
non-centered levels.

### Inference-only parameters

Declare scalar continuous statistical quantities inside an estimation task's
`latent` block, using `name [unit]` with no default value. Put their distributions
in `priors` or in explicit group conditionals. Units are mandatory, including
`[unitless]` when appropriate.
Names must be unique and cannot shadow model quantities. Unknown names do not
implicitly create latent parameters.

<!-- dsl-example: latent-spread -->
```text
model Decay {
  param k = 0.4 [1/h]
  state amount [mg] = 1
  d(amount)/dt = -k * amount
  output amount
}
estimation Fit for Decay {
  latent { spread [1/h] }
  data {
    source "data.csv" {
      time = "time" [h]
      observe amount = "value" [mg]
      id individual = "id"
    }
  }
  priors {
    k ~ normal(mean = 0.4, sd = 0.2)
    spread ~ halfnormal(sd = 0.2 [1/h])
  }
  hierarchical {
    nested individual
    k {
      individual ~ normal(mean = population(k), sd = population(spread))
    }
  }
  likelihood {
    noise = 0.05
  }
  sampler = random_walk()
}
```

Here `spread` controls the conditional SD of `k` and is sampled and reported,
but it is absent from the physical model and is never sent to the ODE solver as
a parameter override. It can also have its own hierarchical levels and be used
through `parent(spread)` or `at(spread, level)`. A latent remains local to its task
and cannot be a model observation, covariate, or ODE reference. Each latent
requires a population prior or explicit group distributions. Prior arguments
cannot depend on sampled latents.

### Parameters with only group distributions

A physical parameter or declared latent can exist only at group levels. Omit its
population prior and give every declared level an explicit distribution. If all
fitted parameters use group distributions, the `priors` block can be absent or
empty. For example, each individual's rate and spread can be sampled directly:

<!-- dsl-example: group-only-spread -->
```text
model Decay {
  param k = 0.4 [1/h]
  state amount [mg] = 1
  d(amount)/dt = -k * amount
  output amount
}
estimation Fit for Decay {
  latent { spread [1/h] }
  data {
    source "data.csv" {
      time = "time" [h]
      observe amount = "value" [mg]
      id individual = "id"
    }
  }
  hierarchical {
    nested individual
    k {
      individual ~ normal(mean = 0.4, sd = at(spread, individual))
    }
    spread {
      individual ~ halfnormal(sd = 0.2 [1/h])
    }
  }
  likelihood {
    noise = 0.05
  }
  sampler = random_walk()
}
```

This task samples and reports group values for `k` and `spread`, with no population
sites or population summaries. The model default for `k` remains a simulation
default; it does not supply a missing population value. `at(spread, individual)`
resolves the same individual's spread. `population(spread)` is invalid, and
`parent(spread)` requires a declared spread at a strict ancestor level because
there is no population fallback. The removed `distributed_as` and
`conditional_on ... using ...` spellings are rejected. For a variance parameter,
use `sd = sqrt(population(v))` or
`sdlog = sqrt(population(v))` while retaining its prior on variance.

### Per-group covariates

`covariates { }` binds a model parameter that is **not** being fitted to a
value that varies by group — kinedym's column-oriented analog of MCSim's
`Experiment { }` locals:

<!-- dsl-example: group-covariates -->
```text
covariates {
  BW    = "weight_kg"        # one value per finest group, read from the data
  Q_pul = "pulm_flow"        #   (must be constant within that group)

  Season {                    # or a literal table keyed by finest-group label
    "winter_cohort" = 0
    "summer_cohort" = 1
  }
}
```

Each group's ODE solve (and its derived outputs) then uses that group's
value in place of the model default. A covariate parameter must be a
declared model parameter (`CHECK005`) and must not also appear in
`priors { }` / `hierarchical { }` (`CHECK062`); a malformed entry is
`CHECK063`. A literal-table value may carry a unit, converted to the
parameter's declared unit. The column form also works for a flat (non-
hierarchical) task, where the whole column must be constant.

## Scenario Tasks

A `scenario` block is a top-level task that evaluates one model configuration
and its metrics, export, and plot intent. Model-based metric evaluation refines
the time grid as needed:

<!-- dsl-example: scenario-task -->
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
    formats = json, csv, xlsx
  }

  plots {
    amount_time = time_series(amount)
    amount_facets = facet_time_series(amount)
  }
}
```

Supported export formats are `json`, `csv`, and `xlsx`. Use `uv sync --extra xlsx`
to install `openpyxl` for Excel workbook export. Supported plot intents are
`time_series`, `facet_time_series`, `monte_carlo_interval`, `trace`, and
`posterior`. Plotting helpers live in `kinedym.visualization` and import
`matplotlib`/`arviz` only when a plot function is called.

Task metrics and plots can refer to a deterministic named model output. For
example, `output remaining = amount / initial_amount` makes `remaining`
available to `report remaining`, `auc(remaining)`, and
`time_series(remaining)`. Give computed outputs distinct names when they
differ from an existing model symbol. Use named reports for outputs that use
random draws or depend on previous report rows.

Use the scenario's name to execute it. A scenario can declare
`metric_times = until end` to bound its curve calculations. Its `times`
and named `report` schedules control the trajectory independently.

```bash
kinedym run model.kdym DecayAnalysis
```

Pass [`--output-stem`](../developer/cli.md#scenario-metrics-and-exports) to the
named run to render its declared metric tables and plots. Use `--metrics-only`
to omit a scenario's trajectory from the result.

### Metrics

A `metrics { }` block — in a `scenario`, `montecarlo`, `sensitivity`, or
`ensemble` task — holds `name = <metric>` entries in one of two forms:

- **PK-library function** — `exposure = auc(conc)`. The function name must be
  a key of `kinedym.pk_metrics.METRIC_FUNCTIONS` (`CHECK030` otherwise):
  `cmax`, `tmax`, `auc`, `auc_last`, `auc_infinity`, `elimination_rate_constant`, `half_life`,
  `clearance`, `clearance_infinity`. Each takes exactly one model expression. `clearance` and
  `clearance_infinity` need a dose supplied by the runtime; without one their value is `null`. The library
  is extensible: a new metric (`cmin`, `mrt`, `cavg`, …) is a single
  `METRIC_FUNCTIONS` entry.
- **Point evaluation** — `conc_12h = conc at 12 [h]`. The expression's value
  at `<time>`, linearly interpolated between sampled points. `<time>` must be
  non-negative (`CHECK065`).

Either form may carry a **result-unit target**: `exposure [mg*h/L] = auc(conc)`
or `conc_12h [ug/mL] = conc at 12 [h]`. The unit must be dimensionally
compatible with the metric's natural result unit — `value` for `cmax` and a
point evaluation, the model `time_unit` for `tmax` / `half_life`, `value ×
time_unit` for `auc*`, reciprocal `time_unit` for
`elimination_rate_constant` — and the value is converted into it. `UNIT001`
for an unparseable unit, `UNIT002` for an incompatible dimension, `CHECK090`
for `clearance` / `clearance_infinity` (their unit depends on the runtime
dose). Without an annotation the value is reported in the metric's natural
unit; either way the result object records the unit
(`AnalysisMetricResult.unit`, `MonteCarloResult.metric_units`).

Monte Carlo, sensitivity, and ensemble tasks resolve their declared metric
bounds for each parameter vector. A curve calculation requires a positive
bound from `metric_times` or a point metric with a positive evaluation time.

### Plots and export

`plots { }` (`name = <kind>(expr, …)` — `time_series`, `facet_time_series`,
`monte_carlo_interval`; `CHECK031`/`CHECK032`) and `export { formats = … }`
(`json` / `csv` / `xlsx`; `CHECK033`/`CHECK034`) are the same shared readout
blocks in a `scenario`, `montecarlo`, or `sensitivity` task. They are
checked the same way everywhere; which plot kinds are meaningful still
depends on the task (`monte_carlo_interval` for an ensemble band).

## Forward integration and metric refinement

Scenarios, Monte Carlo, ensemble, and sensitivity tasks share `integration`
and `metric_grid` declarations. Use
`integration = lsoda(rtol = 1e-8, max_step = 6 [min])`
for native LSODA. Use `integration = scipy(method = RK45, rtol = 1e-8)` to choose
a SciPy integrator. Both routes accept a scalar `atol`, `vector(…)` in state
order, or named state magnitudes such as `tolerances(amount -> 1e-10)`.
SciPy also accepts `min_step`, `first_step`, `fixed_step`, `vectorized`, `lband`,
and `uband` where supported by the selected method.

Scenarios and forward sweeps share the declaration
`metric_grid = adaptive(rtol = 2e-5, initial_intervals = 100)` for convergence
of curve metrics. The call also accepts `atol`, `max_refinements`,
`max_points`, and `max_step`. Step lengths in either declaration can include a
time unit and are evaluated in the model clock. Omitted options use the engine
defaults. The task's `metric_times` still sets the metric bounds.

Curve metrics for root-event models use the located reset times. The peak can
occur on either side of a reset, and area integrates each continuous interval
up to its pre-reset endpoint. Point metrics at a reset report the post-reset
value. SciPy retains interpolation steps internally for these curves, with
`max_points` also bounding the retained steps when no dense capture limit is
provided.

Workbench, the CLI, and Python use these declarations when preparing a task.
A named scenario's `--metric-*` flags override individual fields for that
execution. The frozen Study Run captures the effective values and model source.

## Output schedules

Declare a shared grid with `times` and list the outputs that use it with
`report`. A named report block supplies its own grid. Both forms accept
`every … until …`, `points … until …`, and an explicit list. For example,
this scenario samples central concentration every
0.1 hours and requests four specific times for the gut amount.

<!-- dsl-example: report-schedules -->
```text
scenario Sampling for ReportSchedules {
  times = every 0.1 [h] until 24 [h]
  report central.conc
  report gut.amount { times = [h](0.5, 1, 4, 24) }
}
```

Kinedym solves on the sorted union of all requested times and includes zero
for initial conditions. The preflight records each report's requested grid,
and scenario plots use the merged grid. Run the named scenario to use those
schedules. For a direct CLI trajectory, pass `run --until` and use `--points`
to set the sample count including zero. In Python, pass `until` with optional
`every`, or give the explicit `times` to `simulate()`.

Use `times = points 25 until 6 [h]` without named reports to sample all model
states and outputs together. Adding `metric_times = until 24 [h]` lets curve
metrics use a 24-hour horizon while the trajectory reports 25 samples through
hour six. Curve metrics can use the report bounds when `metric_times` is
omitted.

### Shared time lists in a scenario

Named outputs can share an explicit time list. Declare the collection unit
once. Kinedym converts entries with their own compatible time units. This
example runs in minutes and declares the shared time list in hours.

<!-- dsl-example: shared-output-times -->
```text
model CoolingAtSelectedTimes {
  time_unit = [min]
  param cooling_rate [1/h] = 0.5

  state temperature_excess [K] = 10

  d(temperature_excess)/dt = -cooling_rate * temperature_excess

  output temperature = temperature_excess
  output squared = temperature_excess^2
}

scenario Default for CoolingAtSelectedTimes {
  times = [h](0, 30 [min], 1, 90 [min])
  report temperature, squared
}
```

Run `kinedym run examples/dsl/23_shared_output_times.kdym Default`. The
effective times are 0, 30, 60, and 90 minutes. A collection without a unit
prefix, such as `times = (0, 30, 60)`, uses the model clock. Both named
outputs receive the same schedule. A report block can specify its own
`times` declaration.

Only bare numeric literals, optionally signed or parenthesized, inherit the
collection unit. Parameters, functions, and compound expressions must already
have a known time dimension. Thus `times = [h](0, delay, 2 * delay)` works when
`delay` has time units; a mass-valued `delay`, an explicit `[unitless]` entry, or
an unannotated expression such as `1 + 1` is rejected. Write `2` for an inherited
literal or `1 [h] + 1 [h]` for that expression. This prevents a declaration unit
from concealing an incompatible or unknown expression dimension.

Time lists can reference static parameters. They must resolve to finite,
nonnegative times. Kinedym converts compatible units before sorting and merging
duplicates, and includes zero. Use `run --dry-run` with the scenario name to
inspect the resolved grid. An adaptive integrator chooses its own internal steps.

Lists must be nonempty. Multiline lists and a trailing comma are supported.
An incomplete regular schedule or a malformed time list produces a diagnostic.

## Statements

Statements retain their source spans for diagnostics. Put model quantities,
balances, and output declarations in the model body. Select outputs and
specify their sampling grid in a named scenario.

<!-- dsl-example: statement-placement -->
```text
model StatementPlacement {
  param CL = 1 [L/h]
  compartment central { volume [L] = 5 }
  state central.amount [mg] = 100
  d(central.amount)/dt = -CL * central.conc
  output central.conc
}

scenario Preview for StatementPlacement {
  times = every 0.1 [h] until 24 [h]
  report central.conc
}
```

The model clock uses `time_unit = [unit]` in the model body. See
[Model time and `t`](#model-time-and-t).

## Diagnostics

The lexer and parser return structured diagnostics. Early diagnostics include:

- unexpected characters
- unterminated strings
- unterminated unit annotations
- unexpected closing braces
- missing closing braces
- an unclosed parenthesis at its opening token

The checker warns when a parameter or derived value is never referenced by the
model or its analyses. It reports `CHECK023` for parameters and `CHECK024`
for derived values. [Unused declarations](../developer/scipy_backend.md#unused-declarations)

Naming errors (`CHECK016`, `CHECK116`) follow the rules in [Names](#names).
Naming style is a recommendation, and kinedym does not warn about it.
