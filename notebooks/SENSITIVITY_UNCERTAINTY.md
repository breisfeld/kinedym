# Sensitivity uncertainty in practical applications

These notebooks demonstrate uncertainty in **estimated sensitivity measures**,
conditional on a model, independent input distributions, a finite design and
numerical settings. They include reproducible calculations, sortable/downloadable
tables, figures, raw numerical evidence and measured computational work.

| Notebook | Application and purpose |
| --- | --- |
| [Replicated Sobol](replicated_sobol_uncertainty.py) | Identify drivers of peak concentration, exposure and pre-dose concentration in a repeated-dose oral PK model; distinguish base-size effects from between-scramble variation. |
| [Morris confirmation](morris_confirmation_uncertainty.py) | Compare random and optimized PK screens with independent confirmation; separate the observed screen, population effect and error of that screen. |
| [Building thermal management](building_sensitivity_uncertainty.py) | Analyze overheating, delivered cooling energy and comfort exceedance under uncertain construction and equipment properties; compare unshaded and shaded scenarios using either method. |

These are application workflows with physical units, multiple decision-relevant
endpoints and scenario controls. Their parameter ranges are illustrative
assumptions. Neither application is calibrated to a particular drug, patient,
building or climate. Replace the ranges, validate the model and establish
adequate budgets before using the results for an application decision.

## Run and export

From the checkout root, run the notebooks with the optional notebook dependencies.

```bash
uv run --locked --extra notebooks marimo run notebooks/replicated_sobol_uncertainty.py
uv run --locked --extra notebooks marimo run notebooks/morris_confirmation_uncertainty.py
uv run --locked --extra notebooks marimo run notebooks/building_sensitivity_uncertainty.py
```

The notebooks first display parameter assumptions, nominal trajectories and
planned model rows. Press **Run** to execute all listed budget cases. Changing
controls requires another Run. Larger designs can take several minutes, and the
dosed PK model is more expensive than the prepared building model. Tables after
execution report actual ODE calls, integration segments and elapsed time; peak
refinement adds solves beyond the design's row count.

To save an executed HTML report with figures and download buttons, use a local output directory.

```bash
mkdir -p out
uv run --locked --extra notebooks marimo export html notebooks/replicated_sobol_uncertainty.py \
  -o out/pk-sobol.html -- --execute true
uv run --locked --extra notebooks marimo export html notebooks/morris_confirmation_uncertainty.py \
  -o out/pk-morris.html -- --execute true
uv run --locked --extra notebooks marimo export html notebooks/building_sensitivity_uncertainty.py \
  -o out/building-sobol.html -- --execute true
uv run --locked --extra notebooks marimo export html notebooks/building_sensitivity_uncertainty.py \
  -o out/building-morris.html -- --execute true --method morris
```

Omit `--execute true` to export the preview without the expensive comparisons.
The checkout ignores generated reports and numeric evidence saved under `out/`. Summary CSV downloads contain full-precision values. The JSON
download retains the effective model (including the selected scenario), each
effective task, numerical grid options, seeds, streams, raw designs/responses,
uncertainty summaries, runtime provenance and measured work. An HTML export may
be large because it embeds figures and complete downloadable evidence.

## Oral PK model

The reusable [model](../examples/dsl/use/models/oral_pk.kdym) has an oral depot,
central and peripheral amounts, and an integrated exposure state. Let `G`, `Ac`
and `Ap` denote amounts, with concentrations `Cc=Ac/Vc` and `Cp=Ap/Vp`:

```text
CL = renal_fraction * CL_renal + CL_hepatic
dG/dt  = -ka*G
dAc/dt = F*ka*G - CL*Cc - Q*(Cc-Cp)
dAp/dt = Q*(Cc-Cp)
dAUC/dt = Cc
```

Four depot boluses of 250 mg occur at 0, 12, 24 and 36 hours. The final endpoint
at 48 hours precedes the next hypothetical dose; there is no dose at 48 hours.
Plasma concentration is continuous across a depot bolus. This transient course
does not assume steady state. The seven independent uniform inputs are:

| Input | Nominal | Range | Unit |
| --- | ---: | ---: | --- |
| Renal clearance | 4 | 2–6 | L/h |
| Hepatic clearance | 2 | 1–4 | L/h |
| Central volume | 20 | 15–30 | L |
| Peripheral volume | 40 | 25–70 | L |
| Intercompartmental clearance | 8 | 4–15 | L/h |
| Absorption rate | 1.2 | 0.5–2.5 | 1/h |
| Bioavailability | 0.8 | 0.6–0.95 | unitless |

The renal scenario multiplier is fixed at 1 or 0.3 while the seven input bounds
remain fixed. This isolates one clearance mechanism. It is not a comprehensive
model of kidney disease, which may also alter binding, absorption or distribution.
The endpoints are maximum central concentration over 48 hours, AUC over 48
hours and central concentration at 48 hours. Peak and pre-dose concentration may
prioritize different measurements from AUC. All decisions remain conditional on
the stated distributions; changing ranges changes the sensitivity question.

The context plot overlays the ODE trajectories with an independent matrix
exponential solution, summing the response to each depot bolus. Tests also check
the bioavailable mass balance:

```text
F*G + Ac + Ap + CL*AUC = F * cumulative administered dose
```

These checks validate forward calculations. They do not provide true global
sensitivity indices or establish sensitivity-interval coverage.

The runnable DSL tasks are [oral PK Sobol](../examples/dsl/use/oral_pk_sobol.kdym)
and [oral PK Morris](../examples/dsl/use/oral_pk_morris.kdym). Notebook controls
apply explicit overrides without modifying these source files.
The tasks declare `metric_times = until 48 [h]`. Run `Default` from the Sobol source
to see the nominal trajectory.

## Building thermal management

The [thermal model](../examples/dsl/use/models/building_thermal.kdym) uses a fast
occupied-space node and a slower fabric node. Effective capacities include
construction and furnishings. In hours, kW and kWh:

```text
Cfast*dTair/dt = Henvelope*(Tout-Tair) + Hairwall*(Twall-Tair)
                + Qsolar + Qinternal - Qcool
Cwall*dTwall/dt = Hairwall*(Tair-Twall) + Hwallout*(Tout-Twall)
Qcool = clamp(controller_gain*(Tair-setpoint), 0, cooling_capacity)
dEnergy/dt = Qcool
dDiscomfort/dt = max(Tair-comfort_limit, 0)
```

The cooling law and positive-part solar/comfort functions use equivalent explicit
`select` branches in the DSL. Outdoor temperature follows a 25–35 C daily cycle;
solar gains occur during the day. The initial indoor and fabric temperatures are
24 C, the setpoint is 24 C and the comfort threshold is 26 C. The 72-hour window
includes initialization and is not an asserted periodic steady state.

| Input | Nominal | Range | Unit |
| --- | ---: | ---: | --- |
| Fast effective capacity | 2 | 1–3 | kWh/K |
| Fabric capacity | 10 | 6–18 | kWh/K |
| Envelope/ventilation conductance | 0.15 | 0.08–0.25 | kW/K |
| Space–fabric conductance | 0.5 | 0.3–1 | kW/K |
| Fabric–outside conductance | 0.1 | 0.05–0.15 | kW/K |
| Unshaded peak solar gain | 2 | 1–4 | kW |
| Cooling capacity | 3 | 2–4 | kW |

The shading control multiplies solar gains by 1 or 0.5 without changing these
uncertainty ranges. Endpoints are peak temperature excess over 26 C, delivered
cooling energy, and degree-hours above 26 C. Thermal cooling energy is not
electrical energy: electricity and cost require an equipment-efficiency model.
A negative peak excess means the threshold was never reached. If an endpoint
has zero sampled variation, its Sobol index may be unavailable; it should not be
replaced with an invented zero.

The workflows use [building Sobol](../examples/dsl/use/building_sobol.kdym) or
[building Morris](../examples/dsl/use/building_morris.kdym). Both tasks declare
`metric_times = until 72 [h]`. The Sobol source also declares a `Default` trajectory.
Test comparisons use
a separately implemented heat balance with an independent integrator and direct
clamping controller. The event-free building enables Kinedym's explicit prepared
numeric RHS option; the PK model uses the standard scheduled-event solve path.
The controller has kinks at zero/full cooling, so time and solver convergence
remain necessary even with a compiled RHS.

## Choose plots that answer a question

| Figure | Interpretation |
| --- | --- |
| First-/total-order Sobol interval plot | Compare direct and interaction-inclusive importance for each endpoint; retain out-of-range estimates and intervals rather than clipping them. |
| Individual scrambles | Inspect the data behind the aggregate mean and SE. Scatter among scrambles is not a confidence interval for the mean. |
| Precision versus model rows | Change base size at fixed replicate count separately from replicate count at fixed base size. Narrower intervals alone do not resolve finite-base bias. |
| Morris screen/population comparison | Show the observed screen `s` as a cross, and independent population estimate `z` with its interval as a distinct point/bar. |
| Conditional screen-error intervals | Show `s-z` with `[s-U,s-L]` against a zero line. This concerns this observed screen, not expected optimizer selection bias. |
| Individual confirmation batches | Inspect batch means used in the population SE; these are distinct from individual elementary effects. |
| Directional follow-up trajectories | Vary the largest estimated drivers at their bounds, holding other inputs nominal. Explain direction/timing without claiming a qualified ranking or a replacement for global analysis. |

Morris random and optimized screens solve eight trajectories each. Optimization
selects eight of sixteen generated candidates. Separate confirmation batches
estimate the same finite-grid population. Both screen types intentionally share
confirmation streams, so their population estimates and intervals coincide at
equal budgets. Different budgets also share prefixes. This controlled comparison
does not create independent repeats for estimating coverage.

Classic Morris **mu-star versus sigma** is useful for screening effect magnitude
against elementary-effect variation. Sigma is not the SE of the population mean.
These new confirmation plots focus on the separate population and conditional
error quantities and do not reinterpret the legacy bootstrap as a population
interval for an optimized screen. See the primary
[SALib Morris definitions](https://salib.readthedocs.io/en/stable/api/SALib.analyze.html#module-SALib.analyze.morris)
and [Sobol definitions](https://salib.readthedocs.io/en/stable/api/SALib.analyze.html#module-SALib.analyze.sobol)
for the underlying sensitivity measures.

## Scientific scope and next investigations

Both modes use approximate 95% **pointwise** Student-t intervals across their
independent scrambles or confirmation batches. They are not simultaneous,
pairwise-difference or ranking intervals. Overlapping bars do not establish
equivalence; ordering point estimates does not qualify a ranking. Finite-base
Sobol ratio bias, solver error and peak-grid error are not covered. Changing
Morris grid levels changes its finite-grid target. Zero observed spread does not
prove exactness or interval coverage.

The default peak grid uses relative tolerance 0.002 and absolute tolerance 1e-8.
Repeat with tighter settings before interpreting small differences. ODE solver
options remain the public engine defaults and are recorded in run provenance.
General interval coverage for these seven-input applications remains unqualified;
bounded qualification evidence from other models does not transfer automatically.
Platform qualification remains held. None of these notebooks closes D1.

Useful follow-up work includes increasing budgets until conclusions are stable,
checking new root seeds, comparing scenario exports at equal settings, validating
the model against observations and justifying the uncertainty ranges. Correlated
input evidence requires an appropriate joint-input analysis; it is not represented
by silently applying the independent-input indices to marginal ranges.
