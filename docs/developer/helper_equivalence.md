# PBPK rate functions and explicit equations

These examples compare ways to express exchange rates and depot release in
explicit balances. The documentation tests compare the solved states against
independent matrix-exponential solutions, including parameter overrides.
[Flow-limited pair](scipy_backend.md#helper-expansion-and-explicit-equations)

The flow-limited example defines
`flow_limited(flow, source_conc, tissue_conc, partition)` as
`flow * (source_conc - tissue_conc / partition)`. Use the returned rate with
opposite signs in the source and tissue balances. Subtract clearance separately
from the tissue balance. [Flow-limited model](../../examples/dsl/13_flow_limited_pbpk.kdym)

The diffusion-limited example declares separate vascular and tissue compartments.
Perfusion moves amount from blood into the vascular compartment. Diffusion moves
amount from the vascular compartment into the tissue, and each transfer appears
in both connected balances. The mixed example uses both exchange patterns in one
model. [Diffusion-limited model](../../examples/dsl/14_diffusion_limited_pbpk.kdym) · [Mixed model](../../examples/dsl/15_mixed_pbpk.kdym)

## Diffusion-limited exchange and clearance

Declare vascular and tissue pools as separate compartments. Flow transfers
material between blood and the vascular pool. Permeability drives transfer
between vascular and tissue pools, and clearance removes amount from the tissue.

<!-- dsl-example: diffusion-helper-equivalence -->
```text
model CompartmentDiffusion {
  param source_volume = 2 [L]
  param vascular_volume = 0.2 [L]
  param tissue_volume = 3 [L]
  param flow = 1.2 [L/h]
  param permeability = 0.4 [L/h]
  param partition = 4 [unitless]
  param clearance = 0.3 [L/h]
  compartment blood { volume [L] = source_volume }
  compartment vascular { volume [L] = vascular_volume }
  compartment tissue { volume [L] = tissue_volume }

  state vascular.amount [mg] = 0
  state tissue.amount [mg] = 0
  state blood.amount [mg] = 10
  let perfusion [mg/h] = flow * (blood.conc - vascular.conc)
  let diffusion [mg/h] = permeability * (vascular.conc - tissue.conc / partition)
  let removal [mg/h] = clearance * tissue.conc
  d(vascular.amount)/dt = perfusion - diffusion
  d(tissue.amount)/dt = diffusion - removal
  d(blood.amount)/dt = -perfusion
  output source_amount = blood.amount
  output vascular_amount = vascular.amount
  output tissue_amount = tissue.amount
}
```

The amount-based counterpart calculates the concentrations directly. In both
forms the internal transfers cancel when the derivatives are added, leaving
only the clearance loss.

<!-- dsl-example: explicit-diffusion-equivalence -->
```text
model ExplicitDiffusion {
  param source_volume = 2 [L]
  param vascular_volume = 0.2 [L]
  param tissue_volume = 3 [L]
  param flow = 1.2 [L/h]
  param permeability = 0.4 [L/h]
  param partition = 4 [unitless]
  param clearance = 0.3 [L/h]
  let circulation = flow * (source / source_volume - vascular / vascular_volume)
  let diffusion = permeability * (vascular / vascular_volume - stored / (tissue_volume * partition))
  let removal = clearance * stored / tissue_volume
  state source [mg] = 10
  state vascular [mg] = 0
  state stored [mg] = 0
  d(source)/dt = -circulation
  d(vascular)/dt = circulation - diffusion
  d(stored)/dt = diffusion - removal
  output source_amount = source
  output vascular_amount = vascular
  output tissue_amount = stored
}
```

With `clearance = 0`, total amount remains 10 mg. With positive clearance, total
amount decreases at `-clearance * tissue_amount / tissue_volume`. The reference
checks include a smaller vascular volume and altered permeability/partition to
exercise different exchange timescales.

## Repeated first-order absorption

Each administration adds the dose to the reservoir. Its balance subtracts the
named release rate. The receiving balance adds that rate and subtracts loss.

<!-- dsl-example: named-absorption-equivalence -->
```text
model NamedAbsorption {
  param transfer_rate = 1.5 [1/h]
  param loss = 0.2 [1/h]
  param dose = 100 [mg]
  param interval = 4 [h]
  state received [mg] = 0
  state reservoir [mg] = 0
  let release = transfer_rate * reservoir
  d(reservoir)/dt = -release
  d(received)/dt = release - loss * received
  event administration {
    at = every interval from 0 [h] for 3
    add reservoir = dose
  }
  output received_amount = received
}
```

You can also write the release expression directly in both balances. The
receiving amount is continuous at each event, and the reservoir receives the
jump.

<!-- dsl-example: explicit-absorption-equivalence -->
```text
model ExplicitAbsorption {
  param transfer_rate = 1.5 [1/h]
  param loss = 0.2 [1/h]
  param dose = 100 [mg]
  param interval = 4 [h]
  state reservoir [mg] = 0
  state received [mg] = 0
  d(reservoir)/dt = -transfer_rate * reservoir
  d(received)/dt = transfer_rate * reservoir - loss * received
  event administration {
    at = every interval from 0 [h] for 3
    add reservoir = dose
  }
  output received_amount = received
}
```

The numerical checks inspect both the reservoir and the receiver, including
post-event rows, changed dose intervals, equal transfer/loss rates, and zero loss.
The equal-rate case uses the matrix exponential rather than a formula dividing
by the difference of rates. With zero loss, total amount equals the cumulative
administered amount. A variant declares model time in minutes and the dose in
grams while retaining state amounts in milligrams, checking conversion at both
boundaries.

To deliver the dose over a finite interval, use
`repeat(pulse(dose / duration, duration = duration), every = interval, count = 3)`
in place of the administration event and add the resulting rate to the
reservoir balance. The regression variants cover one-hour infusions and
overlapping five-hour infusions on the four-hour recurrence. Their reference
integrates constant input with an augmented matrix exponential and checks
cumulative delivery when loss is zero.

Direct and generated SciPy run all the variants described here.

These comparisons cover the documented exchange and absorption models.
