# Conditional hierarchical parameters

Kinedym supports parameters whose value at a finer grouping level depends on
the value assembled at its parent level. The child distribution specifies this
dependence explicitly. A common lognormal pattern is:

```text
log(parameter_child) = log(parameter_parent) + omega * eta
```

The legacy Python `LevelEffectSpec` API can still express this through
standardized Normal offsets (retained for numerical references and specialized
native kernels):

```python
RandomEffectSpec(
    parameter="CL",
    mu_prior=PriorSpec("lognormal", {"gm": 1.5, "sdlog": 0.2}),
    levels=(
        LevelEffectSpec("study", PriorSpec("halfnormal", {"sd": 0.2})),
        LevelEffectSpec("individual", PriorSpec("halfnormal", {"sd": 0.15})),
    ),
)
```

For MCSim-style named dependencies, set `parent_parameter` and
`variability_parameter` on each level. The latter is interpreted as a
log-scale variance and is square-rooted by the estimator.

The DSL uses one form, `level ~ distribution(...)`, with explicit scope:

<!-- dsl-example: named-parent-hierarchy -->
```text
hierarchical {
  nested study -> individual

  CL {
    study ~ lognormal(gm = population(mu_CL), sdlog = sqrt(population(v_CL)))
    individual ~ lognormal(gm = parent(CL), sdlog = sqrt(population(v_CL)))
  }
}
```

`study`, `individual`, `mu_CL`, and `v_CL` are identifiers selected by the
model author. Use `population(p)` for a population value and `parent(p)` for the
nearest strict ancestor group value (with population fallback).

The individual value is conditional on its study value. `v_CL` has a prior
on log-space variance; `sqrt(population(v_CL))` supplies the SD without changing
that prior. Named statistical quantities can be typed `latent` declarations.
Changing the population prior does not change the explicitly chosen child family.

`conditional_on_parent` is explicit on `LevelEffectSpec` and defaults to
`True`. Setting it to `False` makes that level use the population value as its
reference, independently of earlier level effects. This is useful for testing
alternative model structures, but conditional effects should be preferred when
the scientific model says that child parameters inherit parent values.

For legacy random effects, positive population priors select a multiplicative
log link; real-support population priors select an additive natural-scale link.
The MCSim importer preserves supported cloned top-level branches
as separate Kinedym estimation tasks. Each task retains named population and
variance parameters and emits the corresponding conditional parent
relationships. `MCSIM103` remains appropriate because truncated lognormal
bounds and sampler adaptation details are not identical. Exact posterior
equivalence still requires matching those remaining prior and sampler details.

The shared constructor
`kinedym.hierarchical.assemble_hierarchical_log_values` is the numerical
contract for this behavior. Quantitative tests verify the exact parent-child
construction, named variance conversion, lowering, and the independent
reference option.

## Explicit conditional families (2026-09-16)

`~` specifies the distribution of a group's parameter value. The old
`distributed_as` and `conditional_on ... using ...` spellings are rejected:

<!-- dsl-example: scoped-conditional-families -->
```text
hierarchical {
  nested study -> individual

  spread {
    study ~ gamma(shape = 2, rate = 4)
  }
  rate {
    study ~ lognormal(gm = population(rate), sdlog = 0.3)
    individual ~ student_t(
      df = 5, loc = parent(rate), scale = at(spread, study)
    )
  }
}
```

`rate` and `spread` must be declared model parameters or inference-only `latent`
parameters. A referenced population needs a prior in the `priors` block, while
a parameter with only explicit group distributions can omit its population.
The population prior and each group conditional are
distinct distributions. The Student-t in this example allows negative group
values, irrespective of the population prior's support; choose a positive or
truncated conditional if negative values violate the scientific model.

### Inference-only parameters

An estimation task can declare scalar continuous latent parameters in
`latent { name [unit] }`. Units are required; use `[unitless]` for a log-space
spread. Declare distributions in `priors` or explicit group conditionals. A latent has
no model default and cannot shadow a physical parameter, state, derived value,
or another latent declaration. Undeclared prior targets remain errors.

Latents participate in `population`, `parent`, and `at` references, can have
their own hierarchical levels, and appear in population/node posterior summaries.
They are scoped to their estimation task. They cannot be observed model outputs,
fixed covariates, or references in ODE equations. Population-prior arguments remain
static: dependencies on sampled latents belong in explicit conditional expressions.

Prepared effects record `inference_only = true` and the declaration unit. Both
native and NumPyro prediction paths omit those values from solver overrides while
retaining their statistical dependencies. The
[language reference](../language/structured_block_syntax.md#inference-only-parameters)
has a complete example.

A latent or physical parameter can omit its population prior when every declared
level has an explicit conditional distribution. Such group-only parameters have
no population sampling site, initialization coordinate, or posterior summary.
The Python API represents this as `RandomEffectSpec(mu_prior=None, ...)`; at least
one explicit level is required. A task with only group distributions can omit
`priors` entirely. Every DSL hierarchy row is an explicit child distribution.
Legacy Python SD and parent/variance specifications still require population priors.

### Dependency resolution

- `population(p)` selects the sampled population value of parameter `p`.
  A bare identifier `p` has the same meaning; it never silently selects a group.
  Both require a declared population prior.
- `parent(p)` selects the nearest **strict ancestor level** at which `p` has
  a group value. If no such level exists, it selects `population(p)`, which fails
  if `p` has no population prior.
- `at(p, level)` selects `p` at exactly that level. The level must be the current
  level or an ancestor; a missing node is an error, not a population fallback.
- Same-level dependencies can refer to a parameter declared later in the file.
  The graph is topologically ordered, not evaluated in declaration order.
- References are aligned through the dataset's group-parent maps, including
  skipped levels and unequal numbers of descendants. A child receives its own
  ancestor's value, not an average over ancestors.
- References to absent populations, missing nodes, duplicate nodes, cycles, and
  descendant/sibling-level references are rejected when the graph is prepared,
  before sampling or solving. Distribution syntax and unknown model parameter
  names are also checked by the DSL checker.

Expressions support `+`, `-`, `*`, `/`, `^`, unary signs, and
`exp`, `log`, `sqrt`, `abs`. For example, inside a `location` parameter block
with a `spread` conditional at the ancestor `study` level:

<!-- dsl-example: conditional-variance-expression -->
```text
individual ~ normal(
  mean = parent(location), sd = sqrt(at(spread, study)^2)
)
```

This permits group-specific spread, conditional shape parameters, and
cross-parameter location dependencies. When migrating a removed
`conditional_on p using v` row, a same-parameter `p` becomes `parent(p)`;
a different named parameter becomes `population(p)`. In both cases `v` remains
a sampled variance and the conditional uses `sqrt(population(v))`.

### Sampling coordinates and reported group values

`HierarchicalEstimateResult.hierarchy_coordinates` maps each group sampling site
(such as `k_eta_individual`) to a `HierarchicalCoordinate` description. The same
mapping is serialized in the result JSON, resolved task JSON, and sample archive
metadata. Site names alone do not specify the coordinate system:

| `coordinate` | Meaning of the sampled group coordinate |
| --- | --- |
| `standard_normal` | A legacy standardized Normal offset; reconstruction uses the parent and spread. |
| `standardized_offset` | An explicit node sampled non-centered; reconstruction applies its location and scale. |
| `value` | The group's natural parameter value. |
| `log_value` | The log of the group's numeric value in its declared parameter unit. |

Explicit conditionals with positive support use `log_value`; other explicit
conditionals use `value`. Legacy levels normally use `standard_normal`; the
experimental native centered mode uses `log_value`. The metadata describes group
sites only, not the backend's transforms for population, spread, or noise sites.

Each description records the parameter, factor, `parameter_unit`, inference-only
binding flag, ordered group indices/labels, and each group's `nodes/...` archive
key. `node_sample_scale` is always `natural`: node posterior samples and summaries
contain reconstructed group values in the parameter's units, even when a sampler
uses log values or standardized offsets. Native results also record `native_slice`
as a half-open `[start, stop]` range into proposal coordinates. Prepared tasks and
NumPyro results omit that native layout range. Result metadata reflects the options
actually used for the run, including a centered-mode override.

Older artifacts and manually constructed results can lack this additive metadata;
absence is not evidence that an `_eta_` site means a standardized offset. The
existing result/sample schema identifiers and structural cache keys are unchanged.

`tests/test_hierarchy_migration_contract.py` checks expansion of legacy SD priors
into separate spread parameters and explicit child distributions. Its reference
cases cover additive and log links, nearest-parent and named-population scopes,
skipped levels, and unequal group maps. A variance prior stays on variance, with
`sqrt(v)` used only by the child distribution. Checks compare natural group values,
normalized joint densities, the full coordinate-change Jacobian, and JAX gradients.
The legacy native kernel drops standard Normal normalization constants; the
reference restores those constants when comparing it with explicit conditionals.
The repository notation migration uses these checks as its numerical reference.

### Units in explicit conditional arguments

`~` arguments are dimensionally checked by the DSL checker and
again during task preparation. Each `population(p)`, `parent(p)`, and `at(p, level)`
reference carries the model or latent declaration unit of `p`. Location, SD, and bounds use the child
parameter's unit; rates use its reciprocal; shape parameters and log-space
spreads are dimensionless. Variances used by `sqrt` need squared target units.
Compatible units convert before sampling, including inside arithmetic.

For a child parameter measured in `1/h`, this declaration converts the spread
from `1/min` to `1/h`:

<!-- dsl-example: conditional-unit-variance -->
```text
individual ~ normal(
  mean = parent(location), sd = sqrt(0.000001 [1/min^2])
)
```

Bare numeric expressions retain their argument's model-unit convention. A
parameter declared without units is dimensionless; a reference to it cannot
silently acquire a dimensional SD or location unit. Powers of dimensional
quantities require a constant exponent. `log` and `exp` require dimensionless
operands: write `log(m / 1 [mg])` when a dimensional `m` needs an explicit
reference unit. For `lognormal`, `gm` converts to the child's unit before taking
its logarithm; `meanlog` therefore describes the log of the numeric value relative
to **one child model unit**. `gsd` and `sdlog` are dimensionless. Affine unit
offsets apply to locations and bounds, but not SDs or scales.

The Python `random_effects_from_task(task, model)` path performs the same checks
and conversions. Pass the model when preparing authored unit-bearing expressions.
Low-level `ConditionalDistributionSpec` objects consume already normalized numeric
model-unit expressions; they do not carry a separate unit environment.

### Specifying variance: equivalents of `normal_v` and `lognormal_v`

Use the standard `normal` and `lognormal` families and convert variance to a
standard deviation. The `_v` family names are not Kinedym syntax.

| Variance form | Kinedym equivalent | Meaning of the variance |
| --- | --- | --- |
| `normal_v(mean = m, variance = v)` | `normal(mean = m, sd = sqrt(v))` | Variance of the value itself |
| `lognormal_v(gm = g, variance = v_log)` | `lognormal(gm = g, sdlog = sqrt(v_log))` | Variance of the underlying normal in log space |

For a normal conditional with mean 10 and variance 4, the SD is 2:

<!-- dsl-example: conditional-normal-from-variance -->
```text
individual ~ normal(mean = 10, sd = sqrt(4))
```

For a lognormal conditional with geometric mean (median) 2 and log-space
variance 0.25, the log-space SD is 0.5:

<!-- dsl-example: conditional-lognormal-from-variance -->
```text
individual ~ lognormal(gm = 2, sdlog = sqrt(0.25))
```

Here `gm` is the median, not the arithmetic mean, and `0.25` is **not** the
variance of the natural-scale values. If instead you know their positive
arithmetic mean `m` and natural-scale variance `v`, first compute
`sdlog = sqrt(log(1 + v / m^2))` and
`meanlog = log(m / reference_unit) - sdlog^2 / 2`, where `reference_unit` is one
child model unit, such as `1 [mg]`. Then specify
`lognormal(meanlog = ..., sdlog = ...)`.

These conditional distributions require finite, strictly positive variance. Normal
variance has squared parameter units; log-space variance is dimensionless.
Conditional arguments accept compatible unit literals and sampled expressions.
`sqrt(...)` also works in forward
`vary` calls and population priors. For a fixed variance, write
`normal(mean = 10, sd = sqrt(4))` or `lognormal(gm = 2, sdlog = sqrt(0.25))`.
Prior expressions may reference fixed model parameters and carry units, for
example `normal(mean = baseline, sd = sqrt(variance))` where `variance` has
squared target units. They are evaluated before inference and cannot depend
on fitted parameters or covariates. Dependencies on sampled variances belong
in explicit conditionals as shown above.

Forward MCSim import translates foreign `Normal_v` and `LogNormal_v` declarations
into these standard families, preserving the original variance convention.

### Supported families and parameter meanings

| Family | Named arguments |
| --- | --- |
| `normal` | `mean`, `sd` |
| `student_t` | `df`, `loc`, `scale` |
| `folded_student_t` | `df`, `loc`, `scale`; absolute value of a Student-t draw |
| `lognormal` | `meanlog` or `gm`; `sdlog` or `gsd` |
| `trunclognormal` | Same location/scale pairs as `lognormal`; required natural-scale `lower`, optional `upper` |
| `gamma` | `shape`, `rate` |
| `invgamma` | `shape`, `scale` |
| `beta` | `alpha`, `beta` |
| `exponential` | `rate` |
| `halfnormal` | `sd` |
| `halfcauchy` | `scale` |
| `uniform` | `lower`, `upper` |
| `truncnormal` | `mean`, `sd`, `lower`; optional `upper` (otherwise unbounded above) |

`invgamma` shares its shape/scale convention with forward sampling and population
priors: shape is dimensionless and scale uses the parameter's model units. Both
must be finite and positive. Its mean is `scale / (shape - 1)` only for shape
greater than one; its mode is `scale / (shape + 1)` for every positive shape.

All arguments may be expressions. `normal` and `student_t` retain real support.
`truncnormal` conditions on its explicit bounds; `folded_student_t` takes the
absolute value and adds densities at `x` and `-x`. These meanings also apply in
population priors and, where supported, forward sampling. Uniform and truncated-normal bounds may be negative.
Distribution normalizers are included; parameter-dependent truncation bounds
therefore contribute to the target. Invalid sampled scale/shape parameters or
out-of-support values reject the proposal rather than calling the ODE solver.

`trunclognormal` keeps positive support with finite `lower >= 0`; omitted `upper`
means no upper truncation. Location and scale describe the base lognormal, not
moments of the conditioned distribution. The normalizer is evaluated stably in
log space, including far-tail intervals, and differentiated through sampled
location, scale, and bound references. Group initialization chooses an interior
value in log space; evaluation includes the positive-coordinate Jacobian.

### Sampler and output contract

Native random walk and NumPyro NUTS/HMC evaluate the same conditional graph.
Explicit positive-family nodes use log-value coordinates with their Jacobian;
other explicit nodes use natural-value coordinates. A task's `coordinates { }`
block can instead sample `normal`, `lognormal` and `student_t` nodes as
standardized offsets `z`, with coordinate `location + scale * z` (log value for
lognormal). The offset density is the family at location 0 and scale 1, which
equals the centered density plus the exact log-determinant `sum(log scale)`.
`ConditionalPlan.evaluate` applies the map for value samplers, reconstruction
and initialization; the native gradient target maps offsets to centered
coordinates in dependency order before its unchanged centered density and
pulls the gradient back in reverse order. The choice is stored as
`ConditionalDistributionSpec.coordinate` and omitted from identities while
centered, so existing cache keys and checkpoints are unchanged. Compiled
random-walk targets report a fallback for non-centered nodes. Legacy nodes
retain standard-normal non-centered offsets. Initialization follows dependency order
and picks interior values, including for beta and bounded conditionals.
If population initial values imply invalid conditional parameters,
initialization reports the problem rather than silently changing the model.

NumPyro explicit coordinate sites have zero reference density; a factor supplies
the actual conditional density and Jacobian. They are intended for inference,
not direct prior-predictive sampling with NumPyro's `Predictive` helper.
Native MAP initialization uses finite differences for graphs with explicit
conditionals. Gaussian-only coordinated shifts and the legacy `centered_effects`
switch reject these graphs explicitly. An explicit conditional is already
sampled in centered value coordinates; that switch is not needed.

Group posteriors are reported on the natural parameter scale in `result.nodes`.
There is no invented `omega` posterior for an explicit conditional: any sampled
spread parameter is reported as its own parameter. Internally, existing
`<parameter>_eta_<factor>` site labels are retained, but an explicit node's site
contains its value/log-value coordinate, **not** a standard-normal offset.
The resolved task records the conditional specification, so consumers must not
infer coordinate semantics from the site name alone.

### Current boundaries

This extension supports scalar continuous distributions over the existing
nested grouping structure; it is not an unrestricted probabilistic programming
language. Discrete latent variables, mixtures, multivariate covariance
distributions, crossed factors, user-defined density callbacks, direct
covariate references in conditional expressions are not implemented here. The
MCSim importer emits explicit lognormal children for its supported hierarchical
inputs; it does not import every conditional family. Unit checking applies to
all DSL hierarchy distributions.

Correctness coverage lives in `tests/test_explicit_conditional_hierarchy.py`:
normalized densities against SciPy references, JAX parity and gradients, scoped
and same-level dependencies, invalid graph rejection, complete native/NumPyro
target parity, native sampler callback parity, cache invalidation, initialization,
natural-scale node reporting, and short sampler smoke tests. These do not
establish convergence or production performance for every newly expressible
model; those still require representative validation.
`tests/test_conditional_units.py` additionally checks mixed-unit densities,
scoped conversions and JAX gradients, unit diagnostics, and preparation checks.

Validation on 2026-09-16: 306 passed and 3 skipped in the combined hierarchy,
sampler, DSL, target-replay, execution, and compiler regression selection,
including 37 explicit-conditional tests; a separate core-data-model and bundle
selection passed all 20 tests. Short-chain diagnostic warnings and intentional
overflow negative-control warnings remain in those tests. Ruff formatting/lint
and targeted strict mypy checks pass for the changed Python files and new tests.
