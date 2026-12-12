# Headless Study workflow

The Phase 1 Study CLI exercises the same framework-neutral persistence,
snapshot, provenance, publication, recovery, integrity and archive services that
the PySide6 application uses. Commands show terminal summaries and return
nonzero when validation or integrity checks fail. Use `--json` after the
operation for the structured response.

```bash
kinedym study create decay.kstudy --name "Decay study"

kinedym study register decay.kstudy model.kdym \
  --model-name "Exponential decay" \
  --analysis-name "Baseline dose" \
  --model-notes "Reference model"
```

`register` returns one analysis object containing its editable `configuration`
and composite `model`; the model contains its immutable `revision` and
human-authored `metadata`. `study inspect` uses the same composite analysis and
model shapes and rejects incomplete models without metadata. Model and analysis
names are distinct required identities;
model notes are optional. Add repeatable `--dataset observations.csv` options to
create immutable dataset revisions at the same time. Registration validates and
compiles the DSL before copying its exact bytes into the Study.

```bash
kinedym study run decay.kstudy <configuration-uuid> \
  --simulation-name "Reference simulation" \
  --notes "Confirm baseline behavior"
```

The initial runner supports a registered, single-model scenario through the
existing SciPy engine. Solver options are the existing `--method`, `--rtol`,
`--atol`, `--max-step` and `--fixed-step` options. Repeat `--dataset-id <uuid>`
for registered data consumed by the Run. The command captures the resolved
configuration and complete replay environment, executes the model, then hashes
and atomically publishes the JSON result. A new Run UUID is created for every
attempt. Run execution, Run inspection, and whole-Study inspection return the
same self-contained Run object: its immutable `record`, human-authored
`metadata`, and composite `analysis`, which includes its composite model.
Consumers therefore do not need to resolve opaque IDs to display a useful Run
identity. The simulation name is optional at execution time; when omitted it
defaults to the analysis name followed by ` Run`. Notes are optional.
Terminal Run records include `finished_at`; elapsed duration is the difference
between that timestamp and `created_at`. Active records keep `finished_at` null.

```bash
kinedym study rename-analysis decay.kstudy <configuration-uuid> \
  --name "Confirmed baseline"
```

Renaming changes only the reusable analysis's human-readable name. The command
returns the same composite analysis shape used by registration and inspection;
its configuration ID, model, settings, existing Runs, and provenance are
unchanged. Existing Run responses resolve and display the current analysis name.

```bash
kinedym study rename-model decay.kstudy <model-revision-uuid> \
  --name "Validated decay model" --notes "Approved structure"

kinedym study rename-run decay.kstudy <run-uuid> \
  --name "Reviewed simulation" --notes "Accepted result"
```

These commands update only human-authored identity metadata and return the
standard composite model or Run object. Omitting `--notes` clears existing
notes. Model source bytes, analysis settings, Run records, artifacts, hashes,
timestamps, and other provenance remain unchanged.

```bash
kinedym study inspect decay.kstudy
kinedym study inspect decay.kstudy --run <run-uuid>
kinedym study verify decay.kstudy
```

The Run-specific inspection verifies its publication before returning the
artifact and publication manifests. Whole-Study verification checks registered
model/data bytes, every completed Run, input snapshots, environment/config
records, artifact inventories, hashes, unsafe links and orphan directories.

```bash
kinedym study export decay.kstudy decay.kstudy.zip
kinedym study import decay.kstudy.zip moved/decay.kstudy
kinedym study import-result result.kresult.zip extracted-result
```

`study export` writes a verified, deterministic `.kstudy.zip` with a consistent
SQLite snapshot and every owned file. It completes the extension when you pass
a bare name or a name ending in `.kstudy`. `study import` verifies the archive
and publishes the Study in a new `.kstudy` directory. You can omit `.kstudy`
from the destination name. `study import-result` extracts a verified
`.kresult.zip` as a read-only result bundle.

## Archiving, retention and garbage collection

```bash
kinedym study archive decay.kstudy
kinedym study unarchive decay.kstudy
kinedym study gc decay.kstudy --dry-run
kinedym study gc decay.kstudy --quarantine-root ./trash
kinedym study quarantine-run decay.kstudy <run-id> --to ./trash
```

`archive` and `unarchive` toggle a Study's `lifecycle_state` between `active`
and `archived`. Archiving hides the Study from ordinary listings without deleting
any data; unarchiving restores it. `gc --dry-run` lists files and Run directories
that are no longer reachable from protected roots (active Runs, saved
comparisons, bookmarks, analysis versions, pinned executions). `gc` without
`--dry-run` deletes unreachable artifacts and files; with `--quarantine-root`,
it moves unreachable Run directories to that root before deleting smaller
objects. `quarantine-run` moves one specific unreachable/orphaned Run directory
to recoverable trash; it refuses to move a Run that is still reachable from the
database.

## Tags, history and settings comparisons

```bash
kinedym study tag-run decay.kstudy <run-uuid> --tag calibration --tag review --bookmark
kinedym study index-runs decay.kstudy
kinedym study history decay.kstudy --tag bookmarked --order oldest
kinedym study history decay.kstudy --quantity central.conc --seed 20261020 --limit 20
kinedym study history decay.kstudy --kind comparisons --search "solver"
kinedym study compare-settings decay.kstudy --baseline-run <run-a> --variant-run <run-b>
kinedym study compare-settings decay.kstudy --baseline-version <version> --variant-run <run>
```

`tag-run` replaces the Run's tags. Tags are stripped, de-duplicated and at most 64
printable characters without commas; `--bookmark` adds the reserved `bookmarked`
tag. Tags never change Run records.

`index-runs` builds the model, seed and quantity index from each finished Run's
verified files. It lists Runs it could not index, with reasons, and they stay
unknown. The Workbench builds the same index in the background.

`history` returns one bounded page for `--kind runs` (the default),
`analysis-versions` (with `--analysis`), `model-revisions` (with `--model`) or
`comparisons` (optionally `--comparison`). Filters are `--search`, `--state`,
`--analysis`, `--tag`, `--model`, `--seed`, `--quantity`, `--created-from` and
`--created-before`. Model, seed and quantity filters match only indexed Runs, and
`unknown_facts` counts the others. `--order` is `newest`, `oldest` or `name` (Runs
only). Pass a page's `next_cursor` as `--after KEY ID` to continue.

`compare-settings` compares the verified resolved settings of two Runs, in any
state, or named analysis versions, without reading results. It returns every
setting row with its status. Saving and reopening result comparisons is available
in the Workbench.
