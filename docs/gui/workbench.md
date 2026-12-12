# Kinedym Workbench

From the checkout, install and launch Workbench with

```console
uv sync --locked --extra gui
uv run --locked --extra gui kinedym-workbench
```

Home offers **Open Study…**, **Start with a decay model**, and **Open Example
Library…**. **More start options** contains **Start a blank model**, **Open
Model File…**, **Create New Study…**, archive import, and the tutorial. Actions
for the current Study appear on Home when a Study is open.

For a first plot, choose **Start with a decay model** and run it from the
toolbar. Workbench opens a temporary Study, captures the source and its
relative imports, and displays the verified plot. The named scenario supplies
its schedule and the Run uses the new analysis name. Choose **Keep as Study…**
to save the Study with its frozen Runs, notes, and recovery drafts. Canceling
the save chooser returns to the current workspace. **Save as Study…** in a
scratch model editor saves the source before running when needed.

Temporary Studies are available from **Study → Temporary Studies** during the
session. A failed Run leaves its diagnostics and source available for editing
and retry. Closing Workbench discards temporary Studies you leave unkept after
confirmation.

**Open Example Library…** on Home or in the Study menu offers worked
examples with completed Runs, plots, tables, and provenance. Select a case and
save an editable Study copy. The [example library guide](example-library.md)
describes the MCSim sources, adaptations, and validation.
Choose **Study → Export Study Archive…** to save a verified `.kstudy.zip`.
**Import Study Archive…** opens it in a new editable `.kstudy` directory.

New and imported Studies open immediately in the explorer. **Add Model
to Current Study** validates a `.kdym` file, registers its immutable first
revision and a named scenario analysis, then opens it in the model editor.
The labeled main-action toolbar keeps Study creation/open/import, model import,
the active analysis Run action, and report composition visible. Actions that do
not apply to the current Study or workspace tab are disabled.
**Add Data** names and snapshots a selected CSV, TSV, JSON, or other data file
into the Study; the explorer displays the name, snapshot state, and readable
size while retaining its digest for verification. Double-clicking a Data item
opens its verified stored path, size, SHA-256 digest, and a read-only content
preview in the workspace.
**New Analysis…** becomes available once a model exists. Select an
interactive scenario or start a separately named analysis from a declaration.
A Study has one analysis kind. A task of another kind opens a linked Study
with its saved model revision and selected dataset snapshots.
For a task that imports data, choose a dataset revision for each source or use
the **Import…** button beside that source. Import adds a reusable snapshot to
the Study and selects it for that input. The dialog lists the declared files
that share a revision when you select it more than once. Workbench checks
ensemble and estimation bindings before it saves the analysis and keeps the
dialog open if a file needs to be replaced.

Each model lists the tasks declared in its saved source, including scenarios,
ensembles, Monte Carlo, sensitivity, and estimation. Select a **Ready** task
and click **Run task**, or double-click the row. Workbench uses the saved model
revision, creates or reuses a matching analysis, and names the Run after the
task. Open a saved analysis to supply Run notes, use unsaved editor changes,
or adjust execution settings.

Use **Review task inputs** to import missing data or choose between matching
snapshots. Workbench verifies the selected inputs before submitting the Run.
**Run in linked Study** opens or creates a child Study of the required kind.
The linked Study keeps the model and dataset revisions used for the Run and
is available under **Study → Open Related Study…**. Start posterior prediction
from the result of a verified estimation Run and supply its prediction times
and outputs.

The **Study** pane follows **Model → Analysis → Run → Results**. Each model
shows its named analyses and earlier model revisions. The analysis row shows
its kind, such as Scenario or Monte Carlo. Open the analysis to edit the
settings or run it. Named versions appear beneath their analysis and open
the verified, read-only capture of its settings.

When a completed Run matches the analysis inputs, it appears under the
analysis. Expand **Results** to open a plot, table, or diagnostics view.
Switching analyses retains their individual settings, results, and expanded
sections. The selected analysis is marked **Current**. Use
**Analysis → Switch Current Analysis…** to choose another saved analysis.
Search retains ancestors so matches stay in context.

Every Run freezes its model, settings, inputs, outputs, and provenance in
**History**. If the analysis inputs change, its earlier Run and results
remain available in History. Choose **Create analysis from Run…** on a
completed scenario Run to open an editable analysis with its saved model,
settings, and result. The Run prompt records a readable name and optional
notes for comparison.

The Workbench automatically remembers the directory used by its most recent
open or save chooser and starts the next file operation there. Successfully
opened, created, imported, and copied Studies appear newest-first under
**Study → Open Recent**; each entry shows the Study directory and its parent to
disambiguate repeated names. Missing Studies remain visible but disabled so a
moved drive or directory is understandable, and **Clear Recent Studies** removes
the list. At most ten entries are retained.

**Edit → Preferences** (the application Preferences item on macOS) sets an
8–24 point application font and a **System**, **Light**, or **Dark** color theme.
Changes apply immediately and persist across launches. System restores the
palette captured from the platform at startup. These application preferences,
the recent list, the last chooser directory, window geometry, and splitter
positions are presentation/navigation state only; no scientific settings or
Study content are stored there.

`kinedym.gui.study_explorer` contains no Qt imports. It returns frozen typed
view models, while `kinedym.gui.qt_app` is solely responsible for turning those
models into widgets. This boundary keeps persistence, provenance, and future
worker execution independent of the desktop toolkit.

Monte Carlo, ensemble, and sensitivity Runs execute their captured model and data
bytes. Changes to the registered files after capture affect later submissions
only. The same services are available without Qt from `kinedym`:

```python
from kinedym.forward_execution import ForwardAnalysisExecutionService

execution = ForwardAnalysisExecutionService().execute(project_path, analysis_id)
```

API clients can supply `expected_generation` from
`StudyRepository.get_analysis_draft()` to reject a setup changed by another
client. Forward and estimation Runs capture the matching open model editor,
including unsaved task settings. Later editor changes affect subsequent Runs.
The saved analysis and named model versions are preserved.

Estimation also executes its captured model and datasets through the shared
`kinedym.estimation_execution.EstimationAnalysisExecutionService`. It accepts `expected_generation`
and `checkpoint_every` (at least two draws). Successful Runs retain the existing
summary, posterior samples, and sampler checkpoint. If execution raises an
error, its diagnostic and any written checkpoint are retained in Run staging
for inspection and recovery.

A completed estimation shows its execution and inference outcomes in the
status bar and Run summary. For example, **Completed · inference unqualified**
means sampling finished and the retained draws fell short of the diagnostic
requirements. Open **Estimation result → Qualification** for the reasons and
thresholds. HTML reports include both outcomes with each exported posterior
table or diagnostic.

In an estimation analysis, choose **Inspect Inputs…** to check column bindings,
dataset revisions, observation counts, and the numerical route. The check
uses the source in the matching open editor when available, or the saved model
revision otherwise. The completed Run records the plan in `result.preflight`.

Use **Edit scientific settings…** to change the selected estimation task's
integration options or its sampler profile, chain count, draws, warmup, seed, or
maximum draws. Blank fields use the task default. **Review DSL changes** checks
the proposed source and bound data, then shows the exact diff. **Apply to Model
Draft** adds the change to the model editor as one undoable edit. Starting a Run
with **Run Model Draft** captures that source and the Study's data bindings.
Set chain workers under **Show advanced numerical settings**.

To run the edited task from a saved revision, save the model draft and select
the task under that revision in the Explorer. To change the sampler or
integration backend, edit the declaration in the model editor.

Estimation models with `at = import(...)` use a Study dataset revision
for each distinct dose or observation path. Choose a revision or use
**Import…** beside each path in **Create Analysis**. A path used for both
observations and doses needs one binding. **Inspect Inputs…** reports
the selected revisions, the number of dose rows, and the time, amount, and
individual column mappings. Frozen reruns use the files captured by the source
Run.

Try the [dosed decay model](../../examples/estimation/dosed_decay.kdym)
in a Study with its [dose schedule](../../examples/estimation/data/doses.csv)
and [observations](../../examples/estimation/data/dose_observations.csv). The two
synthetic individuals have different numbers of doses. Select `FitDosedDecay`
when creating the analysis.

**Inspect Inputs…** also checks ensemble, Monte Carlo, and sensitivity analyses
against the current numerical settings. An ensemble preview shows the pinned
CSV revision, parameter columns, and row count. Forward Run results capture the
checked settings under `preflight`.

Posterior predictions use `kinedym.posterior_predictive_execution.PosteriorPredictiveExecutionService`, also
with optional `expected_generation`. Each Run captures its model and the
explicitly selected posterior archive, then evaluates those frozen bytes.
Failed attempts retain their posterior source relationship and diagnostic;
successful results keep the existing latent-output interpretation and formats.

Headless forward and estimation callers can also supply `source_text` and
`run_overrides`, a tuple of `ConfigurationValue` settings. Overrides can select
a task or bind a dataset for that Run; they are validated without saving the
analysis. Without these arguments, execution uses the saved inputs. The
Workbench sends captured source over the worker input pipe and rejects stale
analysis tabs; close and reopen a stale tab to inspect the latest saved setup.

Model-only restore is available through the shared API:

```python
from kinedym.model_restore import ModelRestoreService

restore = ModelRestoreService()
preview = restore.preview_run(project_path, historical_run_id, target_revision_id)
print(preview.source_diff)
print(preview.validation)
result = restore.apply(project_path, preview, replace_current=True)
```

Use `preview_revision` with a historical revision ID to restore a saved version.
Apply updates the persisted recovery draft and records its origin; it preserves
the historical source and saved analysis. Existing draft replacement requires
explicit `replace_current=True`. Preview again after an intervening edit.
This API operates on persisted recovery state. To restore into an already open
editor, use the Workbench action described below.

Open the target model editor, select a source model version or completed Run in
the Study Explorer or Run History, then choose **Model → Use Selected
Source as Draft…** or the matching inspector/context-menu action. The preview
shows the source diff and validation diagnostics. With unsaved changes, choose
**Save Current Version** to keep a protective revision before restoring,
**Replace Draft**, or **Cancel**. Historical source with validation errors can
be opened as a draft for correction.

Recovery autosave settles in the background before previewing. The target editor
stays read-only until the flow finishes, and other tabs remain usable during
background work. A peer draft change rejects the restore and preserves both the
peer's recovery state and local editor text. Replacement is one undo step;
subsequent edits and undo continue through normal recovery autosave. Finish or
cancel the flow before closing its target tab or the Workbench.

Restoration preserves the historical model, Run, and saved analysis bindings.
Saving a protective version also preserves those bindings. The restored source
remains a working draft until explicitly saved as a version.

The Study Explorer search field matches case-insensitive words across names,
details, identifiers, and entity kinds. A filtered tree retains every matching
node's ancestors, so a result remains understandable in its Study hierarchy.
Search waits 200 ms after typing before rebuilding the tree. **Ctrl+F** focuses
and selects the search field; clearing it restores the complete immutable
snapshot.

Use **Save views for report** on a verified result to save its selected plots
and tables. Open **Report → Compose Report** to assemble one or more reports
from those views. For example, you can put a distribution plot in one report
and the retained values in another using the same Run. Each report pins the
saved view specifications and can be reopened or exported as HTML or PDF.
Changing the presentation or exporting another format leaves the Run and its
scientific input digest unchanged.

Application shortcuts are defined in one typed, conflict-checked registry:

| Command | Shortcut |
| --- | --- |
| Open Study | Ctrl+O |
| Find in Study | Ctrl+F |
| Run the active analysis or model | Ctrl+R |
| Compare selected Runs | Ctrl+Shift+C |
| Compose report | Ctrl+Shift+R |
| Validate active model | Ctrl+Shift+V |
| Save new model revision | Ctrl+S |

The top-level keyboard order is Study search, Study Explorer, editor/results
tabs, selection inspector and its actions, Run log, Run cancellation, then
model diagnostics.
Each stop has an explicit accessible name. Job controls and decimated plots add
descriptions that convey state or distinguish displayed points from complete
source data.

Use **View → Show Selection Inspector** to reclaim editor or plot space. The
Explorer keeps its selection, and Workbench remembers the inspector visibility.
Choose **Show technical details** from an Explorer item to reopen its inspector.

At larger text sizes, settings and result pages scroll within the Workbench
window. Toggle advanced settings and use Tab to reach controls below the visible
area. The effective settings stack each value and its source below the setting
name in narrow tabs. Result tables size their columns to display values and units
and scroll horizontally when needed. Plot axes name the displayed quantities
and show their captured units where available.

Jobs/Logs and Diagnostics are collapsed by default and can be shown from the
View menu. The activity panel opens automatically for a running job or model
diagnostics, collapses after successful completion, and remains visible when a
Run fails or is interrupted.

Double-click a model revision to open its `.kdym` source. The Model menu
validates unsaved text with the production compiler pipeline, explicitly
formats it, or saves it as a new immutable revision. Validation never changes
the editor text, formatting never runs implicitly, and saving never overwrites
the source bytes of an existing revision. The editor shows source line numbers
and uses the DSL keyword vocabulary for highlighting. The **Edit** menu uses
Qt’s standard Undo, Redo, Cut, Copy, Paste, and Select All commands for the open
source tab. In **Diagnostics**, messages show a model name or import filename
with a line and column. Select a message, related location, or suggestion and
press Enter to select the referenced text.
Workbench uses the open editor when it matches the validated source. Imported
files and older versions of the validated text open in a read-only preview.
A **Fix** entry is an edit that is certainly correct, such as the unit a
parameter's uses require. **Apply Fix** applies the selected one and **Apply
All Fixes** applies every one to the open draft as a single undoable edit, then
validates again. A **Suggestion** (such as a spelling guess) is never applied
automatically. Fixes apply only while the draft still matches the validated
text; save the model afterwards to keep them.
Completions at derivative and event-action targets prompt for locally
declared states. Observation mapping completion reads the model selected by the
estimation task, including captured imports. Place the cursor on an imported
model alias or its name in a task header and choose **Model → Rename imported
model…**. The compiler verifies the change before Workbench updates the alias
and its task references as one undoable edit in the draft.

Choose **Model → Inspect Resolved Model…** to read the equations compiled from
the open editor. The dialog identifies the source as an open draft or a saved
model revision. It shows compartment volumes, generated concentrations and
exchange rates, state balances, and named scenario overrides and report grids.

Unsaved model text is saved for recovery in the background after a short typing
pause, including incomplete or invalid DSL. Recovery autosave keeps the editor's
dirty marker and undo history and does not create saved revisions or Runs. On
reopening a model with recovery text, choose **Yes** to recover it, **Discard**
to open the saved revision, or **Cancel**. Recovering opens the draft against
its original saved base and leaves it marked as unsaved. Closing a dirty editor
still asks before discarding its edits and recovery text.

If another client changes the same draft, autosave stops and reports the conflict
in the status bar; the current text remains editable and the other client's
draft stays intact. Copy or explicitly save the current source before closing
if you need to preserve those edits. Recovery writes are asynchronous, so edits
made just before a crash may not have reached storage. **Ctrl+S** still explicitly
creates a validated immutable revision. A scenario Run captures the matching open
model editor's exact text, including unsaved changes, along with the current
scenario form values. Invalid source or settings block execution.

The model editor suggests keywords, built-in functions, and names from the open
document after two identifier characters. Press **Ctrl+Space** to request
suggestions manually, **Up/Down** to choose, **Tab** or **Enter** to insert, and
**Esc** to dismiss. You can also click a suggestion. With the popup closed,
**Tab** inserts indentation. Suggestions are hidden inside comments, quoted
strings, and unit annotations, and work while the model is incomplete.

Double-click a scenario analysis or one of its variants to open the scenario
form. **Resolved settings** shows the effective solver, numerical options,
output request, and the source of each value. A link in the **Source** column
opens the exact DSL declaration used to resolve the value. If that text differs
from the open editor, Workbench opens a read-only copy. Saved analysis settings
override the model declaration and engine defaults. Variant overrides apply
from parent to child, followed by unsaved changes for this Run. **More → Refresh
preview** resolves the current draft, and **Variant diff** lists changes from
the base analysis. **Show technical details** reveals the canonical JSON.

Open a variant and choose **Save as named scenario…** to author its resolved
branch in DSL. The review shows the ancestry and the exact source diff, with
the current form changes included. A variant of a named task gets a separate
declaration with the original task's reports, metrics, and parameter overrides.
A direct trajectory variant gets its resolved time grid. The resulting analysis
uses its own model revision. Use the original variant tree to continue editing
inherited settings.

Unsupported settings and invalid solver values fail before they can be saved.
For a root-event model, enter a finite **Maximum step** in the model's time
units and set **Fixed step** to **adaptive**. The scenario form highlights these
requirements before enabling Run.

In a named scenario's base analysis, use **Review solver source changes…** to
write the current integrator, tolerances, and step overrides into the scenario's
`integration = scipy(...)` declaration. The review checks the proposed inputs
and shows a diff against the saved model, including any open model draft edits
that will be saved with it. **Save Model and Analysis** creates a model revision
and binds the selected analysis to it in one operation. The settings view links
the moved values to their declarations. Further edits to the form are Run
overrides until saved. Use the same review to move them into the DSL.

Run a named scenario from the Explorer to use its declared schedule. Settings
shows the time range, unit, source, and requested point count for each report.
A scenario with metrics and no reports uses the times required by its metrics.
Rerun uses the selected scenario from the frozen source.

For a direct simulation, enter an **End time** in model time units and use
**Output points** to set the number of evenly spaced samples. For specific
times, enter a comma-separated list in **Output times** in model time units.
The list uses sorted, distinct times and includes zero. Run becomes available
when the sampling and solver settings are valid. **Resolved settings** displays
the effective solver and readiness messages. The technical details include the
machine-readable `preflight` fields. The tracked result records the plan in
`run_metadata.preflight` alongside the actual returned times.

Use **Save as named scenario…** to carry the direct form's sampling grid
and solver settings into a DSL declaration. Review the diff, then save the
new model revision and named analysis together. The new analysis appears
under that revision in the Explorer and runs from the declared schedule.
A counted grid preserves the requested end time and point count. An explicit
grid uses a time list in the model's clock. When dense metrics are enabled,
the new `report` block carries the display grid. The declaration also carries
the metric definitions, bounds, and parameter overrides. If the original
metrics took their bounds from named reports, the new scenario writes the
resolved anchor times in the model's clock. The dense solver route and step
budget are recorded in the named analysis settings and in each frozen Run.

**Show advanced solver settings** expands the tolerance, integrator, and dense
trajectory controls. Maximum and fixed step remain visible in the main form.
Minimum step, vectorized RHS, and dense step budget show requirements for the
selected route in their tooltips and accessible descriptions.

Declared forward, estimation, and prediction analyses show their saved settings
and data bindings before **Show advanced numerical settings**. Estimation lists
the resolved tolerances, sampler, and sampling budget with links to authored
values. After applying a reviewed estimation edit, the settings view shows the
validated draft. Use **Inspect Inputs…** after further model edits and to check
data and pending numerical overrides for this Run.
**Show technical details** includes the resolved JSON and, after inspection,
the preflight details and dataset revision IDs.

For Monte Carlo, ensemble, and sensitivity analyses, enter solver or metric
grid changes under **Show advanced numerical settings**. Choose **Review
forward source changes…** to validate the current inputs and review the DSL
diff. **Save Model and Analysis** writes a model revision and points the
selected analysis at it. The diff also includes any saved numerical overrides
and selected Morris confirmation or saved replicated Sobol budgets. Dataset
bindings and the scramble worker count stay with the analysis or Run. The
settings view links the saved numerical values to their declarations.

In scenario Results, **Export trajectory CSV…** verifies the artifact again
and writes every recorded row in time order. The CSV includes Run and artifact
IDs, units, and separate state and output column labels. **Compare with…** opens
Run history with the current scenario or forward Run retained as the baseline.
Other Results views export retained forward members, posterior draws,
sensitivity indices, or predictive draws. Exports include the Run and source
artifact IDs. Posterior exports include inference qualification, and prediction
exports include the input posterior's Run and artifact IDs.

If another client changes the analysis or one of its variants, saving, preview
refresh and Run submission reject the stale form. Local controls stay intact.
Use **More → Reload saved settings…** to load the current saved settings; the
Workbench asks before replacing unsaved form edits. Saving an explicit model
revision also checks the analysis baseline before rebinding that simulation.

The scenario **Run simulation…** action starts each attempt in an isolated local
worker process and assigns a new Run ID. Before execution, the Workbench asks
for a human-readable simulation name and optional notes. Run history leads with
that name, state, and creation time; the immutable Run ID remains available
under technical details. Selecting a Run exposes **Edit name and notes** for
later corrections without changing provenance. Versioned, sequenced JSON events update
the Jobs / Logs pane while the Qt event loop remains free. Scenario submission
captures unsaved form values and the matching model buffer without saving a
formal version. Later edits cannot change that Run. An exploratory Run appears
in History; it does not replace the current result for a different saved setup.
Other analysis modes retain their existing saved-input workflows. The cancel
action terminates the worker process group; a forced stop,
worker crash, malformed event, sequence gap, or missing terminal event is
reported as `interrupted`, never as a successful or cooperative cancellation.
After a terminal event the Study explorer reloads the persisted Run and its
published artifacts. Pressing Run again is a retry with a distinct Run ID and
does not overwrite the prior attempt.

Double-click a Run to inspect its state, analysis identity, reproducibility
digest, resolved task and engine settings, snapshotted input revisions, and
complete captured environment. The environment view includes OS/platform,
Python and compiler versions, CPU/libc details, relevant environment variables,
installed package versions, numerical build reports, source/capability hashes,
lockfile identity, and Git identity when available. The artifact view exposes
each immutable artifact ID, path, media type, byte count, and SHA-256. Completed
Run content is shown only after the publication manifest, input snapshots, and
artifact hashes verify; missing or modified data is marked corrupt and its
scientific content is withheld.

Verified scenario Runs also expose a virtual result table. Scenario artifacts
use the strict `kinedym.study-scenario-result/v2` schema, which records the time
unit and a unit for every state/output series alongside the numerical values.
The table labels every column with its unit and identifies the exact source Run
and Artifact. Sorting and numeric-text filtering operate on row indices through
`QAbstractTableModel`; Qt widgets are not allocated for individual cells, and a
100,000-row acceptance test exercises this path.

Scenario curves render through Qt Charts from immutable, framework-neutral plot
specifications. Plot tabs name the quantities and group series that share a
value unit. Axes and tables show conventional units such as `mg/L` and `mL`.
Table cells use round-trip precision. A chart subtitle gives the Run name and
its uncertainty meaning. The result view shows the source Run and Artifact IDs.
Posterior-predictive plots get their units from the verified frozen model source.

Production charts use deterministic largest-triangle-three-buckets decimation
above 2,000 points. Endpoints, source ordering, and narrow features are retained;
credible bands select one shared set of indices for lower, median, and upper
curves. Axis limits, virtual tables, saved views, reports, and provenance still
use the complete arrays. Accessible descriptions state how many representative
points are displayed. The reproducible 100,000-row measurements and limitations
depend on the Qt platform and assistive technology in use.

Worker status and logs arrive as a sequenced live event stream, artifact hashing
uses bounded file reads, and result tables allocate cells on demand through Qt's
model/view interface. Strict JSON result readers currently materialize their
verified numerical arrays once in memory; the 100,000-row production benchmark
is the accepted v1 bound. Results materially larger than that need a future
versioned chunked artifact schema rather than an unverified partial JSON parser.

To compare scenarios, select exactly two Run nodes in **History** using
Ctrl/Command-click and choose **Results → Compare Selected Runs**. Both
publications must pass integrity verification. The comparison reports model
revision, dataset, engine, task, time-unit, and time-grid differences before
plotting. Curves match only when their kind, name, and unit agree; missing,
extra, or unit-incompatible series produce explicit warnings instead of being
silently overlaid. Every chart identifies both source Run and Artifact IDs.
Because the view is rebuilt entirely from immutable Study records and verified
artifacts, closing and reopening the Study reconstructs the same comparison.

Failed, interrupted, and canceled Runs can also be inspected through Run
History. **Resolved inputs** and **Environment** show the frozen submission when
its metadata and input bytes verify, even though the Run has no completed
publication. **Resolved inputs** lists captured settings and input files. Use
**Show technical details** for the captured configuration and input manifest.
Named analysis versions also show their captured settings with a technical
details disclosure. The Summary reports input integrity separately from result
integrity. Missing or changed inputs are reported as unavailable; current model
or analysis settings are never substituted for them.

**Artifacts** lists preserved partial files as unverified, and **Diagnostics**
shows bounded previews of JSON, text, and log files. Binary checkpoints are
listed without being loaded. Truncated previews and listings are disclosed.
Partial files do not enable result plots, comparisons, or report export.
Inspection runs in the background and does not change the Run's status or
publish its files. History input labels refer to captured dataset/artifact
identities and remain independent of subsequent analysis edits.

The base scenario settings form now autosaves unsaved controls for recovery.
Reopening offers **Recover**, **Discard**, or **Cancel**. Recovery does not save
settings or create milestones. If another client changed the saved setup,
recovery is preserved and must be explicitly discarded before opening that
changed setup. Invalid settings or values outside the form's exact display
range remain available through the Python API instead of being silently changed.

**Save settings** runs in the background and clears the matching recovery state
in the same transaction as the settings update. The form is temporarily disabled;
wait for completion before closing it, running, or rebinding its model.
Discarding a dirty form keeps the existing confirmation and queues recovery
cleanup after any in-flight write. Recovery errors preserve local controls and
are shown in the status bar and the form's tooltip.

Use **More → Save Named Version…** to keep an explicit settings milestone
without changing saved settings or clearing the form's dirty state. It references
the saved model revision; Run continues to capture an open unsaved model buffer.
Version labels and notes are separate from the immutable settings. Older
versions are available through the paginated picker described below, and through
`AnalysisEditorService.load_version` and `StudyRepository.analysis_versions`.
Declared analyses support
headless milestones of saved task bindings. Variant-form recovery is deferred.

Use **More → Restore Named Version…** to preview settings from one of the latest
50 named versions, or select a completed scenario Run in the explorer and choose
**More → Restore Selected Run Settings…**. The review shows a settings diff and
validation against the open target model buffer, or the saved model if its editor
is closed. The target keeps its model binding. Choose **Save Current Version**
to preserve current settings against the saved model before replacement,
**Replace Draft** to replace the settings recovery, or **Cancel** to keep it.

Restoration runs in the background after pending recovery writes finish. Saved
settings stay unchanged until **Save settings**; **Run** captures the restored
form through the existing submission workflow. The restore records its origin
atomically with recovery. It creates no execution and changes no historical
inputs or results. An invalid model/settings mix remains editable with diagnostics
and must be corrected before execution. Unknown or unrepresentable controls
are refused without changing the form. The component option below restores
model and settings together. Data binding and declared-analysis restore remain
planned.

To restore both scenario components, enable **More → Include model source when
restoring**, then use either restore action. The Workbench opens the target
model editor through the normal recovery workflow and waits for both recovery
writes before showing source and settings diffs in one review. **Replace Draft**
applies both recovery drafts in one transaction. **Cancel** preserves both.
With the option off, the existing actions continue to restore settings only.

For a combined restore, **Save Current Version** preserves the exact current
model source and settings as an immutable pair before replacement; it leaves the
saved analysis binding and both recovery tokens unchanged. Work with errors must
be corrected before it can become a named version, or explicitly replaced as a
draft. If another client changes either component, the whole restore stops.
Newer local edits during background apply are retained. The source change is
one undo step in the existing model editor.

Finish the review before closing either participating tab, changing projects,
saving/rebinding the model, or running. Multiple open revisions of the target
model, or a model recovery based on a different revision, must be resolved first.
Restoration creates no Run and preserves all historical inputs and results.
Data binding restore and declared-analysis restore remain planned.

Select a finished Run in History and use **Rerun Frozen Inputs…** in the
inspector or context menu to create a new execution from its verified capture.
This works for scenario, Monte Carlo, ensemble, sensitivity, estimation, and
posterior-prediction Runs. A posterior-prediction rerun records the same
posterior lineage as the original. If this version of Kinedym would interpret
the captured task differently, for example because a default changed, the rerun
is refused and the review names the differing settings. **Fork from Frozen
Inputs…** remains available for scenario Runs only. Review the captured source, settings, inputs, random seed, and the two
environments. Environment differences must be explicitly accepted. The Run uses
the captured scientific inputs and records the current runtime environment;
identical numerical results are not guaranteed. Missing original files or
changed current settings do not change the rerun. Missing or corrupt captured
inputs stop it. Finished failed/cancelled/interrupted attempts can also be
rerun if their complete captured inputs verify, independently of partial outputs.

**Fork from Frozen Inputs…** instead creates an independent model and editable
scenario analysis with a **Fork origin** settings milestone. Give the fork its
own name, then open it through the normal analysis workflow. The action leaves
current editors, saved settings, and historical Runs unchanged. Editable forks
currently require no dataset bindings and output seed 0 (or deterministic
outputs); use frozen rerun to retain captures outside those form limits.

Verification and fork creation run in the background. Finish or cancel review
before switching Studies or closing the Workbench. Reruns use the Jobs pane's
normal status, logs, and cancellation controls; their results appear in History
and their Run details identify the source Run. These actions are separate from
**Create analysis from Run…**, which opens an editable analysis from a
completed historical scenario Run.

The History tree shows the latest 50 Runs and the total registered count. Use
**Browse all Runs…** below the explorer to open the full history table in the
workspace. Filter by analysis or status, or search names, notes, tags and IDs.
Search words are combined; quotes and wildcard characters are treated literally.
**Previous page** and **Next page** keep one page in memory. **Refresh newest**
returns to the first page with your filters intact. Double-click a row or choose
**Open Run** to use the existing result/provenance inspector. Browsing leaves
open editors and saved settings unchanged. Large histories load output details
when opened rather than expanding every artifact in the recent tree.

For versions older than the recent picker, use **More → Restore Named Version…**
and choose **Browse all named versions…**. This option appears when the picker
contains 50 entries. Search or page through that analysis's named versions, then
choose **Use Version…**. The normal diff review and Save Current Version /
Replace Draft / Cancel choices follow. Merely selecting or cancelling history
does not replace a draft. Run-history status and version labels are metadata;
the inspector and restore preview perform the corresponding integrity checks.

To organize Runs, select one and choose **Tags and bookmark…**, or use **Bookmark
Run** in its context menu. Enter tags separated by commas; each tag can have up to
64 characters and no control characters. Bookmarked Runs show ★ in the explorer
and history. Tags appear at the end of each Run's details, so you can find them
with explorer search. In Run history, choose **★ Bookmarked** or a tag from the
tag filter. Tags and bookmarks never change a Run, its inputs, or its results.

Every history browser can sort newest or oldest first and limit results to the
last day, week, month, or year. Run history can also sort by name, A to Z, and
filter by tag when the Study has tagged Runs. Run history can also filter by model, random seed, or a quantity the
Run reports, such as an output, metric, or estimated parameter. These filters
use an index the Workbench builds in the background from each Run's verified
files. Runs not yet indexed, or whose files do not verify, are excluded from
these three filters, and the page summary says how many. Changing a sort or
filter returns to the first page.

History pages reflect current metadata. Newly registered Runs ahead of your
current page appear after refreshing. Changing a label, tag, or status can change
which rows match. Switching Studies closes history browsers from the prior
Study.

To compare Runs from different pages, select a completed Run and choose **Add to
comparison**. The first retained Run is the baseline; the second is the variant.
Their names and exact IDs stay visible while paging, searching, or filtering.
Choose **Compare retained Runs** to verify both Runs in the background and open
the existing scenario or forward-distribution comparison. Compatibility warnings
and integrity checks still apply. **Clear comparison** removes the pair. This
selection is temporary and is cleared when its browser closes or you switch
Studies. Comparisons of recent tree selections also load in the background.

To see why two Runs differ before or without looking at results, select both in
History and choose **Results → Compare Settings of Selected Runs**, or retain them
in the Run history browser and choose **Compare settings**. This works for failed
and interrupted Runs too, as long as their captured inputs verify. The table lists
changed settings first; select **Show unchanged settings** to see everything.
Values and units are compared exactly as recorded.

Comparison headers show each Run’s frozen model revision, the saved base for a
captured draft, and the verified dataset revisions used by that Run.

Every comparison shows a measures table above its plots. For trajectories it
lists each Run's peak and time of peak, its area under the curve, and, where
points line up, the largest absolute and relative differences. For Monte Carlo
or ensemble Runs it lists the 5th, 50th and 95th percentiles, the change in
median, and the Kolmogorov–Smirnov statistic. Compatible units, such as g and mg
or minutes and hours, are converted into the baseline's units, and each
conversion is listed with the comparison's warnings.

When two trajectory Runs use different time points, differences are not
computed by default. Use the alignment selector to interpolate the variant
onto the baseline's time points, linearly or with PCHIP (shape-preserving).
This opens a separate tab. Interpolation never extends past the variant's time
range, and it never bridges a jump in the variant, such as a dose, an infusion
starting or stopping, or a `step` change. The comparison uses the exact times
the solver stops at, interpolates each smooth stretch separately, and leaves
out baseline points next to or on a jump; the warnings say how many and when.
If a model can jump at times that depend on the solution, such as root events
or a switch on a state value, interpolation is refused and the reasons are
listed. Both Runs' times are put in the baseline's time unit first, so a
minutes Run and an hours Run line up correctly.
Distributions of different kinds, such as
Monte Carlo and ensemble, are shown side by side without difference measures.

To keep a comparison, choose **Save Comparison…** above its plots. Give a new
comparison a name and optional notes, or choose **New revision of …** to add the
current baseline and variant to an existing comparison of the same kind.
Saving verifies both Runs again and records the exact result files, the
comparison method, and the warnings currently shown. Saved revisions cannot be
edited. Saving a pair identical to the latest revision is refused.

Choose **Results → Open Saved Comparison…** to search or page through saved
revisions by comparison name, notes, Run name, or identifier. Rows show whether
a revision is the latest. Opening one re-verifies its Runs and result files
before plotting. If a result was changed or damaged, the comparison does not
open. If the Workbench's compatibility rules now produce different warnings,
the comparison opens with **saved_warnings_changed** listed above the current
warnings.

After you save a comparison, the History tab lists it under **Saved
Comparisons**. Each entry shows whether it compares trajectories or
distributions, its Runs, and how many revisions it has. Open an entry to verify
and view its latest revision. Use **Edit comparison details…** to change its
name and notes; saved revisions and results are not changed. Choose **Browse
comparison revisions…** from its context menu to open an earlier revision.

With a model editor active, choose **Model → Browse Model Versions…** to search
or page through revisions belonging to that model. **Include Run snapshots**
also shows automatically captured source revisions, explicitly labeled **Run
snapshot**. Other rows are labeled **Saved revision**; these labels do not imply
that a version was given a unique milestone name. Choose **Use Version…** to
enter the normal verified diff preview and Save Current / Replace / Cancel flow.
Restoration preserves historical source and existing analysis bindings, and the
editor supports undo. Cancelling the picker leaves the draft untouched.
