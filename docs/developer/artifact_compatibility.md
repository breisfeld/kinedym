# Generated solver and checkpoint compatibility

## Standalone generated SciPy modules

Generated modules are source snapshots of one checked model. They expose
`GENERATED_MODULE_SCHEMA`, `GENERATED_WITH_KINEDYM`, and
`GENERATED_RUNTIME_SERIES`. Schema `kinedym.scipy-generated/v1` identifies the
module interface emitted by the current generator. A module checks the Python,
NumPy, and SciPy major and minor versions recorded at generation before each
`solve` call. Patch releases within those series are accepted; numerical
results should still be compared with a reference when dependencies change.

The module runs without Kinedym installed. Its generator version is provenance,
not a runtime dependency. Generated source has no in-place migration or
cross-schema compatibility guarantee. Keep the checked `.kdym` source and
regenerate the module with the desired Kinedym release when changing a runtime
version series or generated-module schema. Revalidate numerical outputs after
regeneration, especially event times and sensitivity-relevant trajectories.

## Sampler checkpoint archives

Checkpoint schema `kinedym.sampler-checkpoint/v4` supports resume only when the
schema, sampler kind, target identity, and payload checksum match. Before
deserializing, the loader also requires exact recorded Python patch, Kinedym,
NumPy, SciPy, cloudpickle, and (for native NUTS, HMC, or random HMC) Mici versions. It compares
a SHA-256 fingerprint of the installed Kinedym Python and native source files,
which catches code edits in an editable checkout even if its package version
stays the same. Checkpoint archives contain Python pickle state; load only
trusted files.
Random walk and DEMetropolisZ archives preserve each chain's proposal state,
history where applicable, and random stream. Native NUTS/HMC archives preserve
their adapted metric and continuation state.

Native NUTS checkpoints also require the recorded
`hamiltonian_density = forward_sensitivity` policy. Prepared NUTS target identity
v3 includes this policy; older v1/v2 target identities are rejected. The same
policy is checked in the low-level NUTS checkpoint environment, even when a
caller supplies its own target identity. This prevents continuation from older
NUTS runs that mixed value-only and sensitivity densities through Mici caches.
Start a fresh fit under the current policy; existing result archives remain
readable. The checkpoint envelope remains v4.

There is no automatic migration from schemas v1–v3 or between environments.
To move a fit, resume it under the original software and source tree, export
the completed result, and start a new fit in the new environment if needed.
The checkpoint archive is a continuation artifact, not a portable long-term
result format. Result bundles have their own schema and portability checks.
