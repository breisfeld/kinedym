# Diagnostic Codes

Every diagnostic the lexer, parser, formatter, checker, compiler, and CLI produce carries
a stable `code`, a `severity` (`error` or `warning`), a human-readable
`message`, and (where applicable) a source `span`. This page is the
authoritative list of codes currently in use.

A diagnostic may carry `suggested_fixes`. Each has a `message` and, when it is a
concrete edit, a `replacement` for its `span`. Its `applicability` is
`machine_applicable` when the edit is certainly what the source means, so
`kinedym check --fix`, the Workbench's **Apply All Fixes**, and the VS Code
preferred quick fix may apply it unreviewed; it is `maybe_incorrect` for a
plausible guess (such as a closest-name suggestion) that needs a person's
choice.

Unless noted otherwise, a code's severity is `error`.

## Lexer (`LEX0xx`)

| Code | Meaning |
| --- | --- |
| `LEX001` | An unexpected character was encountered outside any recognized token shape. |
| `LEX002` | A string literal was never closed with a matching `"` before end of line/file. |
| `LEX003` | A `[unit]` annotation was never closed with a matching `]` before end of line/file. |

## Parser (`PARSE0xx`, `PARSE_EXPR0xx`)

| Code | Meaning |
| --- | --- |
| `PARSE001` | A `}` appeared with no matching open block. |
| `PARSE002` | A block's opening `{` was never closed with a matching `}`. |
| `PARSE003` | A block's `{` had no header tokens before it (e.g. a bare `{`). |
| `PARSE004` | A `(` inside a statement was never closed with a matching `)`. |
| `PARSE005` | Input exceeds the parser nesting limit. Reduce nested blocks or expressions. |
| `PARSE_EXPR001` | A general expression-syntax error: an unexpected token, an invalid numeric literal, a missing `)`, or a dotted function-call target (only a plain identifier is allowed as a call target). |
| `PARSE_EXPR002` | An expression ended unexpectedly (e.g. `expected expression` or a missing `)` for a call, encountered at end of input). |
| `PARSE_EXPR003` | Comparison operators were chained (`a < b < c`); write `a < b and b < c`. |
| `PARSE_EXPR004` | A `select(...)` expression has no final `otherwise -> ...` row. |
| `PARSE_EXPR005` | A `select(...)` row is malformed — expected `condition -> value`. |

## Formatter (`FORMAT0xx`)

| Code | Meaning |
| --- | --- |
| `FORMAT001` | Formatting would change tokens or block/statement boundaries. No formatted output is returned and `--write` leaves the source untouched. |

## Units (`UNIT00x`)

| Code | Meaning |
| --- | --- |
| `UNIT001` | A `[unit]` annotation, model `time_unit`, or `convert(..., [unit])` target is unknown to Pint or malformed. |
| `UNIT002` | Two operands of an additive expression (or a `convert(...)`/`max`/`min` call) have incompatible dimensions; also raised when a model `time_unit` names a valid unit that is not a time dimension (e.g. `time_unit = [kg]`). |
| `UNIT003` | A `^` exponent must be a dimensionless numeric literal *unless the base is dimensionless* (a non-literal exponent on a dimensioned base has no single result dimension). |
| `UNIT004` | `convert(...)` requires a value and a bracketed target unit as in `convert(value, [unit])`. |
| `UNIT005` | Reserved legacy code; compatible scales are converted automatically. |
| `UNIT006` | A transcendental math builtin (`exp`, `log`, `sin`, ...) was given a dimensioned argument; its argument must be dimensionless. |
| `UNIT007` | A multi-argument math builtin (`atan2`, `hypot`, `clamp`, `mod`) or `select(...)` has dimensionally incompatible arguments. |
| `UNIT008` | A comparison (`<`, `<=`, `>`, `>=`, `==`, `!=`) has dimensionally incompatible operands. |
| `UNIT009` | An operand of `and`/`or`/`not`, or a `select(...)` condition, is not a boolean (a comparison or another `and`/`or`/`not`); write `x != 0` to test a numeric value. |

## Checker (`CHECK0xx`)

Two codes are intentionally reused across multiple call sites because they
denote one error *class* rather than one specific check: `CHECK004`
(duplicate declaration, raised for any tier — parameter/derived/flow/state/
function/compartment/tissue/event/sensitivity- or analysis-block name) and
`CHECK005` (reference to an undeclared name, raised for any expression
context). The message text always states the specific context.

| Code | Meaning |
| --- | --- |
| `CHECK001` | A scheduled action refers to an undeclared target. Use the name of a declared state. |
| `CHECK002` | Internal repeat-bound check. In source, an unbounded repeating event receives `CHECK114`. Use `for count` or `until end`. |
| `CHECK004` | Duplicate declaration of a name within its tier/namespace. |
| `CHECK005` | An expression references a name that isn't declared anywhere reachable. |
| `CHECK006` | A dependency cycle exists among parameters or derived values. |
| `CHECK007` | A `sensitivity` block's header doesn't match `sensitivity <name> for <model>`, or `<model>` isn't a declared model. |
| `CHECK008` | A sensitivity task-level setting is unsupported. Put method-specific settings inside `design sobol` or `design morris`. |
| `CHECK009` | A sensitivity task has no `parameters` block. |
| `CHECK010` | A sensitivity task has no `metrics` block. |
| `CHECK011` | A sensitivity parameter declaration must use `parameter = [lower, upper]`. A machine-applicable fix is available for `uniform(a, b)` with names or numeric bounds and optional units. |
| `CHECK012` | A constant repeated event interval is nonpositive, nonfinite, or cannot evaluate to a real number (for example, division by zero). |
| `CHECK013` | Duplicate derivative balance; each state requires one complete equation using `=`. |
| `CHECK014`, `CHECK015` | Retired tissue-declaration diagnostics. Authored `tissues` blocks now receive `CHECK114`. |
| `CHECK016` | A declared name is reserved. Examples include `t` and `time` for simulation time, boolean operators, declaration keywords such as `param` and `event`, and callable names such as `exp`, `select`, and `pulse`. |
| `CHECK017` | A sensitivity design option or confirmation budget is invalid. Follow the value or execution requirement in the message. |
| `CHECK018` | A sensitivity parameter's interval bounds are inverted (lower ≥ upper, after reconciling unit scale). |
| `CHECK019` | A cycle exists among user-declared function calls. |
| `CHECK020` | A call to a user-declared function has the wrong number of arguments. |
| `CHECK021` | A call references a function name that isn't declared and isn't a recognized builtin. |
| `CHECK052` | A math builtin (`exp`, `sqrt`, `clamp`, ...) was called with the wrong number of arguments, or with a named argument (math builtins are positional-only). |
| `CHECK023` | *(warning)* A parameter is declared but never used. |
| `CHECK024` | *(warning)* A `let` value is declared but never used. |
| `CHECK026` | Reserved diagnostic code; omitted sensitivity sample counts now use the default of 256 base samples. |
| `CHECK027` | A `scenario` block's header doesn't match `scenario <name> for <model>`, or `<model>` isn't a declared model. |
| `CHECK028` | A `scenario` task needs a time grid, scheduled reports, or a `metrics` block. |
| `CHECK029` | A `metrics { }` entry (any task) isn't `name = <function>(expression)` with one positional argument, nor `name = expression at <time>`. |
| `CHECK030` | A `metrics { }` function name isn't a key of `kinedym.pk_metrics.METRIC_FUNCTIONS` (`cmax`, `tmax`, `auc`, `elimination_rate_constant`, `clearance`, `half_life`). |
| `CHECK031` | A `scenario` plot isn't of the form `name = plot(expression, ...)` with at least one positional argument. |
| `CHECK032` | A `scenario` plot kind isn't one of `time_series`, `facet_time_series`, `monte_carlo_interval`, `trace`, `posterior`. |
| `CHECK033` | A `scenario` task's `export` block has no `formats = ...` statement, or it names no formats. |
| `CHECK034` | A `scenario` export format isn't one of `json`, `csv`, `xlsx`. |
| `CHECK035` | A state's `<compartment>.<field>` prefix names a compartment that isn't declared. |
| `CHECK036` | Retired tissue-name collision diagnostic. Duplicate compartment declarations receive `CHECK004`. |
| `CHECK039` | An estimation task needs a `sampler = …` assignment. |
| `CHECK040` | The estimation sampler must be a supported sampler call, such as `nuts(...)` or `random_walk(...)`. |
| `CHECK042` | An estimation task needs a `priors` block unless it declares explicit group distributions. |
| `CHECK043` | A prior or hierarchical distribution needs `name ~ distribution(...)`. |
| `CHECK044` | A prior distribution or its arguments are invalid. The message identifies the required arguments or constraints. |
| `CHECK045` | An estimation `data` block or a source entry is malformed. Put `time`, `observe`, and optional `id` mappings inside `source "path" { … }`. |
| `CHECK046` | A hierarchy chain or parameter header is malformed. Declare a shared or named `nested` chain and select the named chain with `parameter in name`. |
| `CHECK047` | A hierarchical distribution refers to a level outside its declared `nested` chain. |
| `CHECK048` | A hierarchical parameter or level is duplicated, or its conditional distribution is invalid. |
| `CHECK049` | The estimation dataset's declared time unit must have time dimension. |
| `CHECK050` | An estimation noise declaration or distribution is invalid. Shared additive noise requires the same model unit for each observed output. |
| `CHECK051` | A fixed or sampled noise binding is invalid. Fixed noise must be positive. |
| `CHECK053` | A `montecarlo` task's header isn't `montecarlo <name> for <model>`, or `<model>` isn't a declared model. |
| `CHECK054` | A `montecarlo` task has no `samples = <count>`, or the count isn't a bare positive integer literal (a dimensioned, fractional, signed, or compound value is rejected rather than silently truncated or dropped). |
| `CHECK055` | A `montecarlo` task has no `vary` block or no `metrics` block. |
| `CHECK056` | A Monte Carlo `vary` entry is malformed or uses an unsupported distribution, a sensitivity design is missing or invalid, or a sensitivity parameter entry is malformed. |
| `CHECK057` | A timed dose or piecewise rate schedule has missing or malformed rows. Use finite and strictly increasing row times. |
| `CHECK058` | Internal schedule-conflict check. Authored timed-value lists require `event.value` in the action and receive `CHECK114` for a separate value. |
| `CHECK059` | An estimation task's `error = <family>` names an unknown likelihood family. |
| `CHECK060` | An estimation task's `error` / `noise` / `noise_proportional` configuration is inconsistent — `binomial` without `trials =`, `trials =` on a non-`binomial` family, a discrete family (`binomial`/`bernoulli`/`poisson`) with `noise`, or `noise_proportional` without `error = combined`. |
| `CHECK061` | A timed dose or piecewise rate row has incompatible dimensions. Compatible time and value units are converted automatically. This code also covers incompatible dimensions in event timing or scenario report times. |
| `CHECK062` | A `covariates { }` entry names a parameter that is also fitted in `priors { }` / `hierarchical { }` — a parameter can be fixed per group or estimated, not both. |
| `CHECK063` | A `covariates { }` entry is malformed — it must be `param = "column"` or `param { "label" = <value> }`. |
| `CHECK064` | A `montecarlo` `vary` distribution call has positional arguments, lacks a required named argument, or supplies an unexpected one (e.g. `uniform(4 [L], 6 [L])` instead of `uniform(lower = 4 [L], upper = 6 [L])`, `lognormal(sd = ...)` without a matching `meanlog`/`gm`, or the legacy `lognormal(mean =, sd =)` spelling). Distribution dimension mismatches emit `UNIT002`. |
| `CHECK065` | A metric time (`<name> = <expr> at <time>`) is a negative literal; time must be non-negative (time zero is the initial state). |
| `CHECK066` | An `estimation` task's header isn't `estimation <name> for <model>`, or `<model>` isn't a declared model. |
| `CHECK067` | An `estimation` task declares neither a `data { ... }` block nor the required source import inside it; the removed scalar `data = import(...)` form also emits this diagnostic. |
| `CHECK068` | An `ensemble` task's header isn't `ensemble <name> for <model>`, or `<model>` isn't a declared model. |
| `CHECK069` | An `ensemble` task has no `parameters = import("file.csv")` declaration. |
| `CHECK070` | An `ensemble` task has no `metrics` block. |
| `CHECK080` | A scheduled event does not resolve to an action on a state. Declare the receiving state and target it in the action. |
| `CHECK082` | An integer setting, such as a seed or repeat count, is invalid. The message gives the minimum. |
| `CHECK083` | A `convert(...)` call remains after unit resolution. `convert` needs a known source unit and a compatible target; the compiler emits this when those cannot be established. |
| `CHECK084` | Internal state-unit check. A source `state` that omits its declared unit receives `CHECK114`. |
| `CHECK085` | An estimation sampler option or scheduled state action is invalid for the selected sampler or event schedule. |
| `CHECK086` | An estimation data binding or execution option is invalid. The message identifies the affected mapping, sampler, or integration setting. |
| `CHECK087` | A discrete model needs a finite positive `every` interval and valid `next` state updates. The message also identifies unsupported combinations with event schedules. |
| `CHECK088` | A condition-triggered event has an invalid condition, direction, terminal setting, or state action. |
| `CHECK089` | A model declares `time_unit` or `units` more than once, or the assignment is malformed. The canonical forms are `time_unit = [unit]` and `units = none`. An unparseable unit name emits `UNIT001`; a valid non-time unit emits `UNIT002`. |
| `CHECK090` | A `name [unit] = <metric>` result-unit target was given for `clearance` / `clearance_infinity`, whose unit depends on the runtime dose. (An unparseable target unit is `UNIT001`; an incompatible dimension is `UNIT002`.) |
| `CHECK091` | A block name is not recognized in the DSL grammar. For top-level blocks, valid names are `model`, `function`, `sensitivity`, `montecarlo`, `scenario`, `ensemble`, and `estimation`. For blocks inside a model, valid names include `compartment`, `event`, and `discrete`. The diagnostic suggests the closest valid block name via edit distance. |
| `CHECK092` | Retired tissue-property diagnostic. Use compartment volumes and named rates in explicit balances. |
| `CHECK093` | A required block is present but empty. The `vary` and `metrics` blocks must contain at least one entry; `priors` must also be nonempty unless the task declares explicit group distributions. An empty `plots` block emits a warning since it silently produces no output. |
| `CHECK094` | *(warning)* A block name is not lowercase. Block keywords use lowercase. The diagnostic suggests the lowercase form. |
| `CHECK095` | *(retired)* Formerly a snake_case naming warning. Naming style is now a documented recommendation; see the language reference's Names section. |
| `CHECK096` | `hierarchical over <column>` is not executable syntax. Use `nested` inside an explicit `hierarchical { }` block instead. |
| `CHECK099` | A flat estimation task declares multiple data sources. Use one source or add a `hierarchical { }` block. |
| `CHECK100` | A static declaration uses a dynamic or unavailable name. Structural properties and initializers may depend only on static parameters. |
| `CHECK101` | A declared latent has neither a population prior nor a group distribution, or a legacy Python/IR hierarchy lacks its required population prior. |
| `CHECK114` | A model declaration or block is malformed or uses retired syntax. Replace a `tissues` block with explicit compartments, states, and transfer balances. Use model-level `event` blocks with `at` or `condition` and explicit state actions. Put continuous input rates in the state balance and deliver doses that need absorption to an explicit depot. Declare outputs with `output` in the model and specify sampling with `times` and `report` in a scenario. |
| `CHECK115` | A report or metric schedule is malformed. Use `times = every interval until end` or `times = [unit](...)` for a regular grid or explicit list. A metric task can also use `metric_times = until end` for a horizon. A shared report grid needs a report that uses it. |
| `CHECK103` | A latent declaration is malformed, duplicates a physical or latent name, uses a reserved name, or has an invalid/missing unit. Use `latent { name [unit] }` and declare the prior separately. |
| `CHECK105` | Retired continuous-event diagnostic. Use a named forcing rate in each affected balance. |
| `CHECK106` | Removed additive/replacement/generated-balance syntax; write complete equations using `=` and named rates. |
| `CHECK107` | An ODE state lacks a complete balance, or a tissue exchange source lacks an explicit initial amount and balance. |
| `CHECK108` | Scenario overrides accept model parameter assignments. Bind a dose, event value, or action factor to a model parameter and set it in `overrides { parameter = ... }`. |
| `CHECK109` | Invalid input-schedule column option; use `time_unit = [unit]` or `value_unit = [unit]`. |
| `CHECK110` | An imported timed event is missing its path, `time=` or `value=` columns, or the `col_mapping { individual = "..." }` block. Declare the schedule with `at = import(...)` and use `event.value` in its action. |
| `CHECK112` | Sensitivity `groups` are malformed or assign model parameters incorrectly. |
| `CHECK113` | A hierarchy sampling coordinate declaration is misplaced, malformed, or references a nonexistent parameter or level. |
| `CHECK116` | A declared name contains characters other than ASCII letters, digits, and underscores, or does not start with a letter or underscore. |
| `CHECK117` | A literal-valued `param` or `let` needs a unit. The fix offers the unit its uses require when they determine one. Write `[unitless]` for a pure number, or declare `units = none` on a model without unit information. |
| `CHECK118` | A forward task declares an invalid `metric_grid = …` option or a repeated forward task declares an invalid `integration = …` option. The message identifies the unsupported option or value. |
| `CHECK120` | An expression refers to a named output that needs random draws or prior report rows. Select that output in a named report to evaluate it on the report schedule. |
| `CHECK111` | *(warning)* An estimation task with a condition-triggered event requires a finite integration step bound. Use `integration = scipy(max_step = ...)` or `lsoda(max_step = ...)`. CLI forward solves use `--max-step` and `CLI014`. |

`CHECK005` also identifies a `covariates { }` parameter that is absent from
the model.

## Execution entry points (`CLI...`)

The CLI and scenario preflight report these diagnostics for invalid execution
requests, missing inputs, or failures during a solve.

| Code | Meaning |
| --- | --- |
| `CLI001` | Direct simulation or generated project inspection requires exactly one model in the source file. |
| `CLI002` | The `run` command's `--points` must be at least 2. |
| `CLI003` | Scenario preflight could not resolve the declared report grid or explicit output times. |
| `CLI004` | `run --metrics` requires exactly one scenario in the selected model when no name is supplied. |
| `CLI005` | Writing scenario export tables failed (e.g. a missing optional dependency, or an I/O error) — the underlying error message is passed through as-is. |
| `CLI006` | Reading the source file failed, including operating-system errors and invalid text encoding. |
| `CLI007` | `describe --generate` could not generate a SciPy project for the checked model. |
| `CLI008` | `run` could not complete an execution, for example because integration failed or a trajectory became non-finite. |
| `CLI009` | The solver settings are invalid or unsupported for the model or installed engine. |
| `CLI014` | A root-event model requires a finite maximum integration step. |
| `CLI015` | The sampling requests conflict. Select the named report grid, an end time with optional points, or an explicit list of output times. |
| `CLI016` | A direct simulation requires explicit output times or a finite, positive end time (`--until`, Python `until=`, Workbench **End time**). |

## MCSim Import (`MCSIM...`)

| Code | Severity | Meaning |
| --- | --- | --- |
| `MCSIM001` | error | A model/input source could not be read or decoded. |
| `MCSIM002` | error | The MCSim subset parser found malformed or incomplete syntax. |
| `MCSIM003` | error | A valid MCSim construct has no safe mapping in the supported importer subset. |
| `MCSIM005` | error | Emitted source failed Kinedym lexing, checking, or IR construction. |
| `MCSIM006` | error | Requested translated output files could not be written. |
| `MCSIM101` | warning | MCSim has no unit metadata; translated quantities require unit review. |
| `MCSIM102` | warning | An MCSim integrator was mapped to an analogous SciPy method. |
| `MCSIM103` | warning | Hierarchical MCMC semantics were approximated and are not posterior-identical. |
| `MCSIM104` | warning | A forcing transition coincides with final time, where MCSim/Kinedym endpoint behavior differs. |
| `MCSIM105` | warning | A Simulation override suppressed a global Monte Carlo distribution. |
| `MCSIM106` | warning | Monte Carlo or SetPoints solver settings require explicit runtime propagation from run metadata. |
