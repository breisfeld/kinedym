# Event and schedule contract

This reference records how state actions, forcing boundaries, and observations
are ordered during supported solves.

## Actions and schedules

| Declaration | Action | Schedule and units |
| --- | --- | --- |
| `event` with a scalar or repeating `at` trigger | Apply `add`, `set`, or `multiply` to a state | One time or bounded repetition. Add and set use state units. Multiply is unitless. |
| `event` with `at = (time -> value, ...)` or `at = import(...)` | Use `event.value` in the state action | Strictly increasing row times. The action determines the value dimension. |
| `pulse(rate, start = ..., duration = ...)` | Supply a named rate to an explicit balance | Active on `[start, start + duration)` |
| `piecewise(time -> rate, ...)` | Supply a named rate to an explicit balance | Static parameter expressions for row times, evaluated in model time units; the last rate holds |
| Explicit absorption depot | Deliver a dose or forcing rate to a declared state | The depot and receiving balances use the same release expression with opposite signs |
| Forcing expressions | Supply a time-dependent algebraic value | Discontinuities are integration checkpoints; an `impulse` signal has zero integrated width and is not a state jump |
| Pure `discrete` model | Commit synchronous `next` assignments | First tick is at `every`; all expressions read the same previous state |
| `event` with `condition` | Locate a crossing and apply `add`, `set`, or `multiply` actions | The actions of one event read the same pre-event state. Adaptive solvers require a finite maximum step. |

Scheduled values and times are resolved from the solve's static parameter
environment. To change a dose in a named scenario, bind it to a model parameter.
The effective value applies to every occurrence that reads that parameter.

## Boundaries and observations

1. State initialization occurs at model time zero. Time-zero scheduled actions
   run afterward, exactly once. Starting reports later still evolves the model
   from zero and includes earlier scheduled actions.
2. Same-time scheduled actions execute in source order, including actions from
different event declarations. `add`, `multiply`, and `set` do not commute;
   changing their source order can intentionally change the model.
3. Event times use the existing numerical time comparison: relative and absolute
   tolerances of `1e-15`, after conversion to model time units. Repeated arithmetic
   such as `3 * 0.1` must not reorder an event written at `0.3`.
4. Equal-time jump groups use their earliest numerical time and retain original
   action order. Groups are anchored to that time, not extended transitively
   through chains of nearby times. Distinct times outside the tolerance remain
   separate integration boundaries.
5. Infusion and forcing checkpoints that compare equal to a jump boundary use
   that jump boundary. A checkpoint with no state action cannot consume an output
   row before the simultaneous state actions run.
6. Observations at an event time, including the final requested time, contain the
   state after all actions in that group. There is currently no configurable
   pre-event observation mode for scheduled actions.
7. Root-event times are numerical approximations. A root time is aligned to an
   observation, and simultaneous roots are grouped, using the solver's relative
   tolerance; authored scheduled-event times continue to use the `1e-15`
   schedule comparison. A root at the final requested time is applied before
   that final observation, including for terminal roots.
8. Named input-rate reports use the regime beginning at the observation time:
   an infusion rate is zero at its end, and a piecewise rate changes at its row
   time. SciPy, generated SciPy, and native LSODA apply the schedule comparison
   to both pulse edges, capped at one millionth of the window width. For
   repeated pulses the comparison uses each occurrence's absolute times.
   At a piecewise transition, the three routes select the new row within the
   same tolerance, capped at one millionth of the preceding row's width.
   An input boundary alone leaves states continuous. Overlapping rates add.
9. A repeated `until` boundary includes an occurrence at the endpoint; `for N`
   counts the first occurrence. Schedule rows must remain finite and strictly
   increasing after unit conversion and parameter substitution. Parameter-derived
   invalid times or durations fail at execution if they cannot be rejected earlier.

Adaptive SciPy, generated SciPy, and native LSODA support selected models
with both scheduled and condition-triggered events. At a shared boundary the
condition events run before the scheduled actions. A terminal condition event
stops the solve at that boundary. Fixed-step Euler supports the scheduled
actions, and native sensitivities have additional restrictions on coincident
events.

## Schedule units

Shared output schedules already support a unit declared once, such as
`times = [h](0, 0.5, 1)`. Event row collections use column declarations, such as
`at = (0 -> 50, 6 -> 50, time_unit = [h], value_unit = [mg])`. Both use the same
literal-inheritance implementation: bare signed numbers inherit their column's
unit; explicit units, references, and compound expressions keep their dimensions.
Rows normalize directly to consumer units, while metadata retains the declarations.
Report intervals are independent of event boundaries and internal solver steps.

Timed event values, row entries, and pulse timing must be static. A pulse rate
can depend on the evolving state. Parameter overrides still require runtime
validation of the schedule.

## Validation

`tests/test_event_schedule_contract.py` checks repeated/literal and mixed-unit
coincident events, both source orders, positive first observation times, final
observations, infusion/forcing checkpoints, and nearby distinct events against
exact state sequences across all four execution routes. Rate reports also check
numerically equal infusion endpoints. `tests/test_forcing_inputs.py` probes
adjacent floating-point times and compares rates for short, overlapping, and
repeated pulses across both solver implementations and standalone code. Existing state-event,
forcing, root, discrete, and runtime balance tests cover their respective action
semantics and unsupported combinations.

See the native integration contracts for the supported event sensitivities
and the diagnostics for unsupported event combinations.
