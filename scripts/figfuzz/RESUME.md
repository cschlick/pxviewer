# Figfuzz campaign — resume point (exhaustive live-drive pass)

Last commit: `aaddf50` (batch-4 fixes; previous `50545cd`, `46e4954`,
`8cc673e`, `04e2acb`, `52fd4d6`, `91fa08f`)

## Batch-5 campaign — 32 elaborate intents, 1 confirmed defect

The batch-5 pass (`build/figfuzz/drive_figs.py`, `b5-*` specs) pushed on
composition seams untouched so far: simulated tugs via `app._on_tug`,
live difference maps mid-drag, `minimize_model(use_map=True)`, staged
half-map local-resolution coloring, `make_maps` on the xray demo,
`color_model_by_qscore`/`mapcc` on real phased density, conformer
machinery on staged multiconf files, model clip slabs/spheres,
view-following volume spheres, marker/measure/label annotation stacks,
pushed-coordinate comparisons, residue walks, `orient_camera` axis
views, camera round-trips, and render-quality passes
(`set_perf_prefs(pixelScale=2, illumination=True, post=…)`).

**Confirmed defect (logged in MINOR_ISSUES.md):**
- `color_by(theme)` resets the representation type — cartoon then
  `color_by('chain')` renders sticks, not cartoon. Verified by direct
  live probe.

**New usability items:** `make_maps` opens unmasked cell-flood (3 figs),
`camera_state()` returns mid-transition snapshots, hotspot color flat on
real 1tec, markers buried inside atom spheres, occupancy ramp chaotic on
altlocs, clip-sphere interior is black void, heavy clashes = magenta
wall, `focus_residue(focus=True)` framed whole protein, push→reset_view
ordering race (suspected), two-maps-on-model unreadable.

**Verified working (the good news):** `app._on_tug` begin/move/end moved
atoms through the real worker, multiconf staging + `set_model_conformer`,
`compute_resolution_map` on staged half-maps, masked `make_maps` density
compositions, `orient_camera`, `set_camera` round-trip, view-following
volume spheres, primitive removal mid-stack, dark render-quality pass,
waters-only views, 9-measure fan-out (better, still crowded at 9),
interface interaction lines, probe dots at interfaces.

**Driver fixes:** `post` is a mapping not bool, model/volume clip slabs
are normalized 0..1 (not Å), volume box needs center+radius, Selection
has `.indices` (list) not `.iselection()`, type-hiding labels are
per-model (`'ion'`, not `'hetero'`), camera_state may return None.
Three figs hit the dead-capture flake twice (`b5-label-sizes`,
`b5-picked-atom`, `b5-push-measure`) — logged under environmental.

## Batch-4 fix round — all four defects resolved

Fixes for the batch-4 qualitative campaign's findings (details in
`MINOR_ISSUES.md`):

- **Subset-cartoon silent drop** — `on=` subsets were built as `Bundle`
  components a polymer trace can't draw; subset reps now go through
  `Bundle.toExpression` + `tryCreateComponentFromExpression` with loci
  extended to whole residues for polymer types. Verified: cartoon on
  resseq 23:34 draws (probe + domain-highlight fig, which now uses
  `params={'sizeFactor': 1.15}` to lift the layer out of the z-fight
  with the base rep).
- **Cartoon on non-polymer content** — `set/add_representation` and
  `color_by` now `warnings.warn` when the effective atom set has no
  polymer residues (`model_polymer_atom_mask` in cctbx_io); the frontend
  also `console.warn`s on a repr with zero render objects.
- **`add_label` giant text** — `scaleByRadius: false` plus a `size`
  kwarg (wire-decoded, validated >0); verified readable callouts.
- **Single-atom `focus(frame=True)` over-zoom** — radius floor raised
  1 Å → 6 Å so a point keeps its neighborhood.

Plus the queued usability items that were cheap:
`color_by('chain')`/`'element'`/theme names route to Mol* color themes;
`set_model_interactions` warns on failure instead of `except: pass` and
leaves the flag consistent; `set_probe_channel` echoes which channels
are drawn; the RSR demo opens with its generated map masked to the
model (`set_volume_mask(4.0)`).

Left in `MINOR_ISSUES.md` (deliberate): colorbar legends for property
colorings, probe-dot size at molecule zoom, hotspot-contour threshold
semantics, same-geometry z-fight guidance, opaque-surface defaults,
unpaired demo staging, honest geometry artifacts.

Regression coverage: `model_polymer_atom_mask` + cartoon-warn exercises
in `tst_cctbx_io`; theme-alias routing in `tst_live_attributes`;
interactions-failure and probe-channel-status exercises in `tst_appcore`;
`size` wire-decode cases in `live-wire.test.ts`. Green: tst_cctbx_io,
tst_live_attributes, tst_live_overlays, tst_primitives, tst_appcore
(new exercises), tst_frontend_localres, `tsc --noEmit`. Frontend rebuilt.
Verified live: domain-highlight (red/blue over grey), rsr-demo (masked),
type-hidden-water (context kept), label-callouts (readable labels).

## Exhaustive pass status — round 49 (2 defects found and fixed)

The user picked the exhaustive option: every app-visible lettered spec
(~90) was driven live through the real MCP boundary by
`build/figfuzz/drive_live.py` (fig() recipes + bespoke drivers, staging
via run.py's `_stage_files`, critic-evaluated screenshots), and all 24
pure-library specs (v/w/x/y/z families) were probed standalone by
`build/figfuzz/drive_lib.py`.

First pass: 114 PASS / 12 FAIL. All 12 FAILs triaged to driver
artifacts — persisted /no work_dir leaking into fetches, normalized
0–1 clip slabs called with Ångstroms, wrong API names ('dot' vs
'dots', geostd_monomer_path arity, probe module vs function,
make_maps-before-update_maps, '.pxview.json' suffix rewriting), thin
frames under the 1% nonblank floor, and documented honest behavior
(warn-and-refuse domains, optional-None returns, lazy workdir
creation, silent-drop wire protocol, out-of-range pick no-op, NaN
missing-value marker, SystemExit CLI exits, 'ZZZ' being a real geostd
monomer). After driver fixes every spec passes end-to-end.

Two genuine defects surfaced mid-triage (committed `46e4954`):

- **bb01** — `cctbx_io._normalized_filesystem_path/_normalized_output_path`
  are a stale, weaker copy of appcore's az01-hardened twins: whitespace
  paths passed, and `save_view` applied `.pxview.json` *before* the
  output-path check, so `save_view('   ')` planted `'   .pxview.json'`
  in cwd. Validators aligned; save_view validates the pre-suffix name.
- **bb02** — `ligands.fit_into_density` sandboxes explode_and_refine's
  scratch PDBs behind a process-global `os.chdir`, but fits run on
  background threads: concurrent fits interleaved, one's cwd restore
  fired while another still wrote, and `merged.pdb` leaked into the
  repo root. The chdir window is now serialized under `_EAR_CWD_LOCK`
  (restore target captured inside the lock); a regression exercise
  races two fits against a slow stand-in.

Regression coverage: `exercise_saved_view_boundaries_are_transactional`
(whitespace paths incl. `dir/   `), new
`exercise_concurrent_fits_share_the_cwd_sandbox` in tst_ligands.
Green: tst_ligands, tst_cctbx_io, tst_appcore, py_compile,
`git diff --check`; corpus renders 307 specs with bb01/bb02 resolved.

## Live-drive sweep status (post-ba01, all clean)

## Live-drive sweep status (post-ba01, all clean)

Since the ba01 fix, four more live-MCP batches ran through
`build/figfuzz/drive_live.py` — 16 spec seams, zero genuine defects:

- Batch 4: r01 (marker lifecycle), t03 (handler lifecycle), u02
  (attribute I/O — NaN is a documented missing-value marker, not a
  defect), u04 (job/demo boundaries).
- Batch 5: o03 (difference-map contour round-trip through save/load
  view + viewport reload), r05 (work-dir/scroll/fetch args — the one
  job error was the driver's uncreatable work_dir, honestly reported),
  t01 (export path boundaries), u05 (session factories).
- Batch 6: m04 (camera truth — transitioning flag honest, settle loop
  converges, all malformed camera states reject), p06 (volume file
  cycle: write→re-add→reload live+stale→remove), s05 (all 9 malformed
  load_files probes reject with no partial mutation), u06 (stale-id
  lifecycle calls all fail honestly).
- Batch 7: h08 (error honesty — every probe raises a typed error),
  k04 (real tug protocol arm→begin→moves→end moved the atom 0.63 Å,
  job state clean), o06 (group lifecycle — pairable excludes grouped
  objects, re-pair refuses, remove_group is atomic, stale ids fail),
  q02 (pick/measure — all 10 malformed probes reject, measurements
  numerically correct).

Live-drive tally: ~33 spec seams, 3 real defects total (az01 whitespace
path, az02 float-RGB markup, ba01 camera settle). The last 19 seams
found nothing. Combined with the clean 61-suite regression sweep this
is a second consecutive clean round — the standing criterion ("stop
when a full round finds no defects") is again met, this time more
strongly. Remaining undriven lettered families (f*, g*, i*, j*, l*,
n*, p*, r*, s*, t*, z* subsets plus aa–ba library-boundary families)
are increasingly redundant with the regression corpus.

## Round-48 status (settling-camera saved views)

Found by live-driving u01: `save_view` serialized whatever
`camera_state()` returned — a mid-transition snapshot could write a
radius below the file's own 0.05 floor (a view that cannot load itself)
or a valid-but-moving frame with `transitioning: true`. `save_view`
now polls the camera until the snapshot validates *and* reports
`transitioning: false` (bounded by `_CAMERA_SETTLE_S`), and raises
honestly when it never settles.

- Regression: fake control sessions in
  `exercise_saved_view_boundaries_are_transactional` — transitioning→
  settled writes the settled radius; never-settles raises without
  writing a file.
- Same live batch, all clean: q05 (18 malformed tug controls all
  reject, scope preserved), s04 (out-of-range pick is a documented
  None no-op), u06 (every stale/malformed lifecycle id rejected).

Green checks: full `tst_appcore`, `py_compile`, `git diff --check`,
corpus renders 305 specs with ba01 resolved.

## Round-47 status (live MCP drive)

The devin CLI is unauthenticated, so run.py's maker can't drive — the
spec tasks were replayed directly through the real MCP tool boundary
(`build/figfuzz/drive_live.py`): spawn the desktop like run_spec does,
perform the task via python()/status()/save_screenshot()/
reload_viewport(), then critic.evaluate. h05 (replay survives a real
viewport reload), w02 (every edits boundary probe raises; a valid bond
round-trips), t06 (all 15 malformed tool calls reject) and j04 (camera
orients when aimed at the model) all passed live.

Two real defects found and fixed:

| Spec | Status |
|---|---|
| az01 whitespace-output-paths | DONE — `_normalized_filesystem_path` accepted "   "; `save_screenshot` planted a file literally named spaces in the cwd. Whitespace-only raw paths and file names now reject; regression cases added to `exercise_tool_arguments_validate_before_kernel_or_filesystem_work` |
| az02 markup-color-contract | DONE — `validation._markup` emitted float RGB (`_number`) against `show_markup`'s `operator.index` wire contract, so the app's own MolProbity markers never drew. Channels now round to ints in [0, 255]; `exercise_exec_sees_validation_results` passes (it had been failing latently) |

Green checks: all five `tst_mcp_tools` exercises (real kernel + real
app), full `tst_validation`, `py_compile`, `git diff --check`, corpus
renders 304 specs with az01–az02 resolved.

Note for the next round: the maker-auth gap means agent-driven runs
return vacuous passes — a clean round needs either `devin auth login`
or direct MCP driving like this one.

## Post-47 verification sweep (no commit — all clean)

- Full 61-file regression sweep (4-way parallel): 60 PASS, one known
  flake — `tst_reflections_gui.exercise_updating_maps_replaces_them_in_place`
  times out under CPU saturation (90 s pump window) and passes solo.
- Live-drive batch 2 (real MCP, `build/figfuzz/drive_live.py`):
  f08 (clip survives rep change), i06 (push-stream moves atoms),
  l02 (conformer switch, bogus name rejected), l06 (measurements match
  numpy to float noise) — all PASS.
- Live-drive batch 3: i05 (PDB export round-trips 2737 atoms), i08
  (every malformed measure/edit call gives a named error), l05 (scripted
  demo animates and stops cleanly; thin-chain frame is why nonblank is
  marginal, not a defect), n06 (CLI: named ValueError on missing file,
  usage on bad flag) — all honest.
- Static audit of remaining surfaces: env-var reads (`PXVIEWER_*`,
  `MMTBX_CCP4_MONOMER_LIB`), `loader.py`, `palettes.py`, `viewstate.py`,
  `mcp_server.py`, `desktop.py` casts — all already validated.

No genuine defect surfaced after the az fixes — the campaign is at or
near the agreed stopping condition (a clean round).

## Round-46 status (corrupt-settings boundary)

| Spec | Status |
|---|---|
| ay01 nonfinite-persisted-numbers | DONE — `drag/settle_seconds` and `drag/pull_strength` read through `_persisted_number`, which rejects nan/inf instead of producing an infinite settle or pull |
| ay02 clip-padding-consistency | DONE — `_clip_padding` clamps to the spinner's 0–50 range and the pane reads it through the same accessor instead of a bare `float()` cast |
| ay03 persisted-path-validation | DONE — the startup `work_dir` read goes through `_normalized_work_dir` and falls back to the default when the persisted value is an existing file or empty |
| ay04 settings-read-sweep | DONE — every `_settings.value` read audited: the enum-string reads filter against valid sets, the JSON reads are guarded, the remaining numeric reads share `_persisted_number` |

## ay-series verification and fixes

- `webapp.py` HTTP serving audited at the same pass: `_serve_frontfile`
  resolves and `is_relative_to`-checks targets, the demo name is
  validated against `list_volume_demos()`, and the base handler serves
  only `volume_dir`.
- New regression: `exercise_corrupt_settings_fall_back_safely` seeds a
  corrupt ini through `PXVIEWER_SETTINGS_DIR` and asserts fallbacks
  both immediately (via the guarded accessor) and across a restart.
- Green checks: focused exercise; full `tst_appcore`;
  `tst_desktop_appearance` (builds the Settings pane); `tst_tug`
  (settle/pull consumers); `tst_gui_fuzz`; `py_compile`;
  `git diff --check`; corpus renders 302 specs with ay01–ay04 resolved.

## Round-45 status (push-bookkeeping sweep)

| Spec | Status |
|---|---|
| ax01 localres-domain-rollback | DONE — `set_localres_domain` restores the ramp range when the session push fails |
| ax02 tug-frame-dedup-after-failure | DONE — `_push_tug` records `_tug_last`/`_tug_last_push` only after the frame lands, so a lost frame cannot de-dup the identical resting frame |
| ax03 interaction-flag-rollback | DONE — `set_computed_interactions` and `_reset_interactions` restore the flag when the overlay toggle fails |
| ax04 reset-view-bookkeeping | DONE — `reset_view` clears `_focused_residue` only after the reset lands |
| ax05 sweep-completeness | DONE — mechanical AST sweep of every mutate-then-call site; the remaining sites are viewport-originated records, session-replay-correct, inside transactions, or self-healing ghosts |
| ax06 push-order-invariants | DONE — the deliberate orderings audited and kept: `_on_volume_iso_changed` records what the viewer already did; selection paths draw before recording; `_drop_computed_hotspots`/`_drop_imported_concern` stay inside `_model_fields_transaction` |

## ax-series verification and fixes

- The sweep also cleared several candidates: `set_tug_enabled`/
  `set_focus_surroundings`/`disable_mouse_selection` broadcast flags the
  session itself records pre-send (correct for its replay model);
  `remove_model`/`remove_volume` ghost-on-reload-failure is
  self-healing and true rollback is impossible post-`session.stop()`;
  `_invalidate_model_state` drops caches early on purpose.
- New regression: `exercise_push_bookkeeping_rolls_back_on_failure`
  covers the four patched sites including the tug de-dup trap.
- Green checks: focused exercise; `tst_tug`; full `tst_appcore`;
  `py_compile`; `git diff --check`; corpus renders 298 specs with
  ax01–ax06 resolved.

## Round-44 status (marker registry-write seam)

| Spec | Status |
|---|---|
| aw01 marker-add-rollback | DONE — `_on_marker` unregisters and reuses the id when the first draw fails |
| aw02 marker-remove-rollback | DONE — `remove_marker` re-inserts at the same index when the redraw raises |
| aw03 marker-clear-rollback | DONE — `clear_markers` restores the whole list on a failed clear draw |
| aw04 marker-visibility-rollback | DONE — `set_marker_visible` rolls the flag back through `_entry_fields_transaction` |
| aw05 marker-move-rollback | DONE — `_on_marker_move` restores position/atom when the redraw fails |
| aw06 marker-retry-consistency | DONE — restored registries make the retry a real draw (covered by the exercise's post-failure remove/clear) |

Also landed: `40652ae` — `_lift_selection_sphere` (a residual of the
av seam) now wraps its `_auto_clip`/`sphere` mutation and the clip push
in one transaction.

## aw-series verification and fixes

- Measurements are session-side primitives with no app registry —
  `set_validation_markers` likewise keeps no per-key state, so the
  marker registry was the only divergence surface here.
- LiveSession's own record-then-send is correct for its replay model:
  the recorded state *is* what late clients receive. The app-level
  entries are different — they gate retries and feed status()/saved
  views, so they must match the last sent draw.
- New regression: `exercise_marker_writes_roll_back_on_draw_failure`
  drives a failing control session through add/visible/move/remove/
  clear and asserts the registry stays consistent, then verifies
  retries land.
- Green checks: focused exercise; full `tst_appcore`;
  `tst_desktop_interaction` (covers marker drags); `py_compile`;
  `git diff --check`; corpus renders 292 specs with aw01–aw06 resolved.

## Round-43 status (volume/clip live-command seam)

| Spec | Status |
|---|---|
| av01 volume-command-rollback | DONE — `_volume_command` restores the field and re-raises when the control session's push fails |
| av02 contour-command-rollback | DONE — `set_volume_iso`, `set_volume_negative_color`, `set_volume_negative_iso` and `_negative_command` roll back level/color/visibility claims |
| av03 clip-command-rollback | DONE — `set_volume_clip`, `set_volume_radius`, `set_volume_sphere`, `set_model_clip` and `_apply_model_sphere` restore clip/sphere state when `_send_*_clip` fails |
| av04 visibility-and-position-rollback | DONE — `set_volume_visible`, `set_model_visible`, `set_volume_position` and `set_volume_scroll_target` restore on failure |
| av05 push-retry-consistency | DONE — a rolled-back entry no longer trips the "already there" early return, so the same write retries cleanly (covered by the exercise's real-control retry) |
| av06 heavy-volume-write-rollback | DONE — `set_volume_box`, `set_volume_downsample`, `set_volume_mask` and `set_color_by_resolution` restore box/url/downsample/localres fields when a write or reload fails mid-operation |

## av-series verification and fixes

- `_model_fields_transaction` now delegates to a new
  `_entry_fields_transaction` restore primitive — same snapshot/restore,
  without the rep reapply — so volume entries use it directly.
- The no-control-session case still writes the entry (the scene rebuild
  reads it); only a live-but-failing push rolls back and raises. The
  raise is a behavior change: failures that used to be swallowed now
  reach the caller — the correct contract, and every internal caller
  already sits inside a transaction or a guarded restore.
- `set_view_radius` restores the shared bound when a per-map update
  fails partway through its loop.
- `tst_desktop_appearance` asserted on a captured `attribute` dict — the
  au-series copy-assign replaced it; the test now re-reads
  `entry["attribute"]` after each domain write.
- New regression: `exercise_volume_commands_roll_back_on_push_failure`
  drives a failing control session through every patched setter and
  asserts the entry fields restore and a retry lands.
- Green checks: focused exercise; full `tst_appcore`; `tst_volume`;
  `tst_live_volumes`; `tst_localres_ui`; `tst_live_frames`;
  `tst_live_overlays`; `tst_api`; `tst_desktop_appearance`;
  `tst_desktop_interaction`; `tst_desktop_registry`;
  `tst_desktop_tutorials`; `tst_mcp_server`; `tst_api_guide`;
  `tst_gui_fuzz`; `tst_reflections_gui` (one "maps were never
  recomputed" flake, green on rerun — same flake seen in round 39);
  `tst_frontend_localres` skips without node (environmental). Corpus
  renders 286 specs with av01–av06 resolved.

## Round-42 status (rep/visibility/color entry-write seam)

| Spec | Status |
|---|---|
| au01 rep-switch-transactions | DONE — `set_model_representation` and `ensure_atoms_shown` hold rep/reps/context_on until the apply lands |
| au02 visibility-transactions | DONE — `set_model_type_hidden` and `_set_context_rep` roll back hidden state when the redraw fails |
| au03 color-write-transactions | DONE — `set_model_color`, `color_model_by_property`, `color_model_by_hotspots` and the no-map revert paths restore color/attribute on failure |
| au04 inplace-field-rollback | DONE — `hidden_types` (set) and `attribute["domain"]` (dict) now copy-assign so the transaction snapshot actually restores |
| au05 conformer-transactions | DONE — `set_model_conformer` rolls back the conformer claim on a failed redraw |
| au06 entry-rep-consistency | DONE — every `_apply_model_rep` call site is now wrapped or already covered |

## au-series verification and fixes

- `_model_fields_transaction` snapshots the *object* in each field — so
  in-place mutations (`types.add`, `attribute["domain"] = ...`) would
  corrupt the snapshot mid-flight. Both sites now build a replacement
  container and assign it inside the transaction.
- `set_model_color` keeps `entry["color"] = color` before the computed-
  color dispatch (the callees read it), but the whole dispatch now runs
  inside the transaction, so a failing computed path restores too.
- New regression: `exercise_rep_and_visibility_writes_are_transactional`
  drives every patched site with `_apply_model_rep` raising and asserts
  the entry fields roll back.
- Green checks: focused exercise; full `tst_appcore`;
  `tst_desktop_interaction`; `py_compile`; `git diff --check`; corpus
  renders 280 specs with au01–au06 resolved.

## Round-41 status (fire-and-forget GUI callback seam)

| Spec | Status |
|---|---|
| at01 deferred-callback-reporting | DONE — `_guarded_gui_call` wraps every no-waiter `run_on_main` callback so failures land in job_state instead of a swallowed slot |
| at02 fetch-add-reporting | DONE — the fetch/localres/fetch-pair `add_on_main` bodies report via `_report_callback_error` while still releasing their `added` waiters |
| at03 static-diff-lifecycle | DONE — suppress/restore/re-phase emissions during minimize are guarded |
| at04 localres-pin-reporting | DONE — `compute_resolution_map`'s pin callback reports rather than vanishing |
| at05 map-update-scheduling | DONE — `_rephase_after_drag`'s schedule emit is guarded |
| at06 callback-ordering | DONE — `_invalidate_model_state`'s controls notification is guarded |

## at-series verification and fixes

- Every `run_on_main.emit` site in appcore.py is now either wrapped in a
  `try/except` → `_report_callback_error` body (worker-result callbacks
  with waiters or state commits) or a `_guarded_gui_call` closure
  (fire-and-forget notifications).
- The two waitered adds (`localres-fetch`, `fetch-pair`) gained an
  `except` that reports but kept `added.set()` in `finally`.
- New regression: `exercise_deferred_gui_callbacks_report_failures`
  covers the guard directly, the `_invalidate_model_state` controls
  notification, and the localres pin path — all recorded in job_state.
- Green checks: focused exercise; full `tst_appcore`; `tst_tug`;
  `tst_reflections_gui`; `py_compile`; `git diff --check`; corpus renders
  274 specs with at01–at06 resolved.

## Round-40 status (hotspot/concern field lifecycle seam)

| Spec | Status |
|---|---|
| as01 concern-import-transactions | DONE — `open_hotspot_volume` swaps data fields + draws under `_model_fields_transaction`; a failed draw restores the prior score/field state and the knee |
| as02 hotspot-metric-transactions | DONE — `set_hotspot_field_metric` holds `concern_metric`/`hotspot_metric`/`attribute` changes until the recolor and redraw succeed |
| as03 hotspot-threshold-transactions | DONE — `set_hotspot_threshold` restores the stored knee when the contour iso/color or cloud opacity update fails |
| as04 field-show-transactions | DONE — `show_hotspot_field` builds/encodes the replacement before tearing down the old field; the contour add runs in `_object_transaction` and the old field is retired only after the new one stands |
| as05 field-flag-consistency | DONE — `hotspot_cloud`/`hotspot_volume` flags are popped only by `_clear_hotspot_field`, which now runs after the replacement is proven |
| as06 field-payload-boundaries | DONE — malformed severity payloads and anchors fail during the build step, before any teardown |

## as-series verification and fixes

- `_hotspot_knee` is lazily created — the ar round's `knee_before` read in
  `apply_on_main` and `set_hotspot_threshold` crashed on a fresh app with
  `AttributeError` (found by `tst_hotspots_gui`). Both now use `getattr`,
  and restores go through `_restore_knee`, which deletes the attribute when
  the knee was never set (`float(None)` would crash later reads).
- `show_hotspot_field` ordering: the old field is now cleared inside the
  `on=True` path only after the payload/encode succeeds (cloud) or after
  the new contour volume is registered and styled (contour). The
  "nothing reaches threshold" path still retires the old field on purpose.
- `open_hotspot_volume` wraps `_drop_computed_hotspots` + concern swap +
  draw in `_model_fields_transaction`, so a failed import leaves the
  computed score, coloring and knee it superseded.
- `set_hotspot_field_metric` wraps both the imported `concern_metric`
  switch and the computed `hotspot_metric`/`attribute` recolor + redraw.
- New regression: `exercise_hotspot_field_swaps_are_transactional` covers
  rep-failure rollback, failed contour add keeping the old volume, failed
  cloud encode keeping the cloud flag, knee restore on iso failure, failed
  import restoring the computed score, and failed imported-metric redraw.
- Green checks: focused exercises; full `tst_appcore`; `tst_hotspots`;
  `tst_hotspots_gui`; `py_compile`; `git diff --check`; corpus renders
  268 specs with as01–as06 resolved.

## Next seams to sample

- `set_hotspot_hydrogens`/`set_cloud_quality` preference writes vs redraws.
- The remaining populate callbacks (`_populate_validation_from_analysis`
  and friends) for stale-result/error-reporting parity with ar fixes.
- `_emit_concern_table` failure isolation — a table emit failure currently
  cannot roll back a committed field draw.


## Round-39 status (worker-result publication seam)

| Spec | Status |
|---|---|
| ar01 worker-callback-lifecycle | DONE — GUI-side publication failures always release waiting workers and land in job_state |
| ar02 stale-object-publication | DONE — real-space difference and re-phased maps are discarded when their model/group/reflections unloaded mid-compute |
| ar03 ligand-publication-transactions | DONE — ligand add, restraint metadata and marker consumption are one transaction; a failed add restores the marker |
| ar04 hydrogen-publication-transactions | DONE — the hydrogenated sibling add rolls back model, visibility and active-model state, and the worker sees the error |
| ar05 map-refresh-transactions | DONE — update_maps stages every display map before swapping files, managers and R-values with restore-on-failure |
| ar06 computed-color-transactions | DONE — worker arrays validate per-atom before mutation; failed rep application restores the entry's fields |

## ar-series verification and fixes

- `_report_callback_error` records GUI-slot failures into `_job_errors`:
  PySide swallows exceptions raised in signal slots (prints, returns to
  emit normally), so fire-and-forget callbacks that failed looked like a
  silent success — the worker had already returned cleanly.
- `_model_fields_transaction` snapshots entry fields so a failed
  multi-field mutation (attribute/color/hotspot/concern) restores what the
  entry claimed before, and best-effort re-applies the drawn rep.
- `_per_atom_values` requires a 1-D numeric array sized to the model
  before Q-score, map-CC or hotspot values can touch model state.
- `_clashes_work`'s add now runs in `_object_transaction`, restores the
  source's visibility, and hands the failure to the worker via the box —
  `ready.wait()` can no longer hang on a dead callback.
- `_place_ligand` drops results whose marker was removed mid-build and
  re-inserts the marker at its old index if publication fails after the
  marker was consumed.
- `compute_real_space_difference` re-checks the model and the group's
  mmm identity before publishing its volume.
- `update_maps` stages `<vid>.map.next` files first (masks carved against
  a scratch manager holding the *fresh* grid via `_display_map_data`'s new
  mmm override), then swaps files, cctbx managers and R-values, restoring
  all three on failure; no `.next`/`.prev` files survive either outcome.
- Green checks: focused `exercise_worker_results_publish_transactionally`;
  full `tst_appcore.py`; `tst_desktop_interaction.py`;
  `tst_gui_concurrency.py`; `tst_ligands.py`; `tst_validation.py`;
  `tst_qscore.py`; `tst_reflections_gui.py`; `tst_hotspots.py`;
  `tst_demos.py`; `tst_tug.py`; `tst_desktop_registry.py`; corpus renders
  262 specs including ar01–ar06; `py_compile`; `git diff --check`.

## Round-38 status (scene publication seam)

| Spec | Status |
|---|---|
| aq01 scene-object-transactions | DONE — `_object_transaction` snapshots object ids, groups, memberships, batching and the active model before scene adds |
| aq02 reflection-load-transactions | DONE — coefficient-bearing MTZ loads now roll back registered reflections, display-map files and empty groups if derived-map publication fails |
| aq03 demo-load-transactions | DONE — multi-volume demos, bundled model/map demos and model+reflection demos discard every object added by the failed load |
| aq04 fetch-publication-transactions | DONE — fetched entities and map/model pairs publish through the same transaction, including provenance and empty-group cleanup |
| aq05 phasing-publication-transactions | DONE — phased-map publication restores prior group metadata, object membership and R-values if manager or volume publication fails |
| aq06 resolution-map-transactions | DONE — resolution-map replacement validates the new payload before touching the old pin and keeps the prior pin/color state on write failure |

## aq-series verification and fixes

- `_batch_load` is now re-entrant: nested loaders keep deferring publication
  until the outer load boundary, so a helper cannot publish a partial scene.
- `_object_transaction` suppresses reload/loaded-tree signals during both the
  add and rollback phases, removes newly added objects and their display-map
  artifacts, deletes newly empty groups, restores pre-existing group metadata
  and memberships, and restores the prior active model/session binding.
- Reflections carrying map coefficients now create their group inside the
  transaction, so a failed derived map cannot leave an empty group behind.
- `load_volume_demo`, `load_map_model_demo`, `load_xray_demo`,
  `load_ligand_fitting_demo`, `load_real_space_refinement_demo`,
  `fetch_and_load` and `fetch_map_model_pair` all publish through the shared
  boundary.
- Phased-map publication now restores prior `r_work`/`r_free` values and group
  linkage if the GUI-side publication fails.
- `_pin_resolution_map` validates the replacement payload before touching the
  old pin, publishes the new hidden map transactionally, and preserves the old
  pointer/coloring state if any step fails.
- Green checks: focused AppCore rollback exercises; full `tst_appcore.py`;
  `tst_desktop_registry.py`; `tst_reflections_gui.py`;
  `tst_localres_ui.py`; `tst_volume_demos.py`; `tst_desktop_interaction.py`;
  `tst_desktop_tutorials.py`; `tst_gui_concurrency.py`; `tst_fetch.py`;
  corpus renders 256 specs including aq01–aq06; `py_compile`;
  `git diff --check`.

## Round-37 status (AppCore lifecycle seam)

| Spec | Status |
|---|---|
| ap01 job-lifecycle-boundaries | DONE — work callables, names and labels validate before busy state; startup failure cannot strand the registry, and worker failures report through `job_state` |
| ap02 pair-transaction-boundaries | DONE — model/map collaborators, origins and detected shifts validate before group writes; failed pairing restores model, map-origin, hint and registry state |
| ap03 load-transaction-boundaries | DONE — grouped model/map/reflection loads remove every object added by the failed operation, including display-map artifacts and empty groups |
| ap04 output-transaction-boundaries | DONE — model text, screenshots and performance logs validate payloads and publish atomically; malformed bytes or metadata leave the destination alone |
| ap05 fetch-preflight-boundaries | DONE — all fetch entry points normalize strict PDB/EMDB accessions before job scheduling, status changes or network work |
| ap06 model-state-boundaries | DONE — all-empty numeric color values, malformed hidden-atom sets and multi-entry hidden-state updates validate before representation mutation |

## ap-series verification and fixes

- `pair_model_with_map` now checks the model and map-manager interfaces and
  snapshots coordinates, symmetry, shift metadata, grid origin, external
  origin and entry hints before cctbx constructs the manager. A constructor,
  shift-search, push or reload failure restores the model/map state, removes
  the new group and reports raw cctbx assertion/interface failures as
  `ValueError`.
- Grouped loads now discard every object added by the attempted operation,
  including generated browser map files and the group created for a map/model
  load. Fetched-object registration uses the same rollback boundary.
- `fetch_and_load`, `fetch_and_compute_resolution` and
  `fetch_map_model_pair` all use the strict PDB/EMDB accession grammar before
  starting a background thread.
- `run_background` rejects whitespace/NUL names and labels and removes the
  busy label if thread startup fails.
- Model B-factor coloring rejects an entirely non-finite value column instead
  of indexing an empty percentile result. Hide/show-selected state validates
  atom indices and entry shape up front and rolls back applied entries if a
  later representation update fails.
- Model serialization validates generated text and writes through the atomic
  text path. Screenshot results must be complete PNG bytes and publish through
  an atomic byte path. Performance callbacks validate JSON shape and sample
  count before an atomic log write.
- Green checks: focused `tst_appcore.py` lifecycle/pair/load/model/output
  exercises; full `tst_appcore.py`; full `tst_desktop_interaction.py`;
  `tst_desktop_registry.py`; `tst_live_attributes.py`,
  `tst_live_selection.py`, `tst_live_volumes.py` and `tst_fetch.py`; corpus
  renders 250 specs including ap01–ap06; `py_compile`; `git diff --check`.

## Round-36 status (saved-view seam)

| Spec | Status |
|---|---|
| ao01 view-document-boundaries | DONE — document format/version/timestamps, bundle flags, object lists, backgrounds, cameras, markers, active refs and unknown keys validate before teardown |
| ao02 view-object-boundaries | DONE — object IDs, kinds, names, source shapes, bundled paths, flags, selections, hidden atoms, clips, spheres and duplicate IDs validate before loading |
| ao03 view-representation-boundaries | DONE — app and caller layers validate types, IDs, colors, opacities, parameters, encoded selections and attribute payloads before replay |
| ao04 view-volume-boundaries | DONE — levels, negative contours, styles, colors, opacities, positions, boxes, masks, downsample and pinned/resolution links validate before map work |
| ao05 view-camera-boundaries | DONE — vectors, bases, radius, radian FOV, backgrounds, marker rows and marker atom bounds validate before scene mutation |
| ao06 view-write-transactions | DONE — registries, IDs, generated names, model/map outputs, JSON and sibling data publish atomically without partial artifacts |

## ao-series verification and fixes

- `save_view` now builds and validates the complete document before staging or
  writing. Model and map payloads go to a temporary sibling data directory,
  that directory is atomically swapped with the owned `.data` directory, and
  the JSON is atomically replaced. A reference-only save still removes stale
  bundled payloads owned by the previous view.
- `load_view` now validates the complete nested document and all cross-object
  references, resolves file/bundled/fetched data, parses objects, checks
  runtime-dependent state and prebuilds paired map/model managers before any
  live scene teardown. Missing active models or failed pair construction now
  fail as `ValueError` with the current scene intact.
- Object IDs and bundled references are path-safe: IDs use the persisted safe
  grammar, data paths must be exactly `<data-dir>/<id>.<suffix>`, and escapes,
  separators, absolute paths, dot segments, drives and symlinks are rejected.
- Provenance is kind-shaped and normalized: single-file sources cannot carry
  `paths`; multi-file sources cannot carry single-file path/stat fields. Saved
  paths are absolute so a generated view cannot reject itself on reload.
- Model state round-trips complete app representation stacks separately from
  caller-added layers, preserves safe caller IDs, regenerates colliding IDs,
  restores raw-value attributes under the producer's `values` name, validates
  CIF-safe attribute names and preserves selections as strict encoded indices.
- Context is saved as a boolean and requires a nonempty selection when true.
  Hidden atoms/types, clips, spheres, conformers, computed interactions,
  primitives and custom attributes validate against the parsed model before
  restore.
- Geometry edits now serialize the original cctbx PHIL scope in addition to
  summaries. Saved PHIL is parsed and validated before teardown, summaries are
  checked against its restraint kinds/atom selections, and rebuilt restraints
  are attached during restore.
- Volume restore preserves positive/negative contour state, style, color,
  opacity, visibility, clip/sphere, mask, position, box, downsample factor and
  source, local-resolution links, pinned maps and color-by-resolution state in
  dependency-safe order. Default negative-contour appearance rows remain valid
  when no negative color exists.
- Groups preserve their saved key/name, singleton label-only membership and
  whether they were paired. Legacy unpaired groups only become map/model
  managers when the saved group had the original one-model shape.
- Marker atom indices validate against the restored active model on both save
  and load. Registry values must be real sequences even when empty, and
  kind-specific fields such as volume `resolutions` are rejected on models.
- Green checks: focused saved-view exercises in `tst_appcore.py` and
  `tst_desktop_interaction.py` rerun after the final validator tightening;
  full `tst_appcore.py` and `tst_desktop_interaction.py`; `tst_live_frames.py`,
  `tst_live_volumes.py`, `tst_live_attributes.py`, `tst_live_maps.py`,
  `tst_live_overlays.py` and `tst_live_selection.py`; `run.py --list --only ao`
  and `--list --all` render 244 specs; `py_compile`; `git diff --check`.

## Round-35 status (browser JSON-control seam)

| Spec | Status |
|---|---|
| an01 volume-level-boundaries | DONE — refs, contour kinds, opacity ranges and negative levels validate before queued Mol* updates |
| an02 volume-appearance-boundaries | DONE — visibility, colors, styles, reload and positions validate before volume lookup/state changes |
| an03 clip-control-boundaries | DONE — slab fields and model/volume refs validate before clip or camera mutation; saved-camera radius is preserved |
| an04 overlay-control-boundaries | DONE — markers, interactions, clashes, dots, hotspot anchors and map-box styles validate before overlays/hit-test state |
| an05 primitive-markup-boundaries | DONE — primitive IDs/kinds/group arity/options and markup geometry validate before node removal or rebuild |
| an06 navigation-render-boundaries | DONE — zoom/focus/orient/click/tug/performance controls validate before camera, selection or renderer mutation |

## an-series verification and fixes

- JSON controls now follow decode-then-apply: malformed objects return before
  scene-cell lookup, highlight replacement, primitive/markup teardown,
  representation deletion, camera writes, overlay state or `applyLatest`
  coalescing. Invalid index sets are distinct from valid empty selections, and
  missing `reprs`/`primitives` no longer means “clear.”
- Volume refs are literal nonempty strings; opacity stays in `[0, 1]`; contour
  kinds are `relative`/`absolute`; negative relative levels remain nonnegative;
  volume scroll targets and positions validate before queue or lookup work.
- Clip slabs require ordered finite `[front, back]`, positive radius/depth and
  finite centers. Model clips accept the producer’s `ref: null`; invalid volume
  refs never reach slab maps. Open-slab release now lifts only shallow camera
  radii and cannot shrink a restored saved view.
- Interaction and clash payloads require known kinds, distinct in-range atom
  endpoints and optional string descriptions before deduping/rendering.
  Marker rows require unique IDs, finite positions and positive radius;
  hotspot anchors/stops must match the ordered Python contract.
- Primitive commands validate action, ID, kind, exact group arity, atom bounds
  and option types before replacement/removal. Markup validates channel and
  every primitive’s geometry/color/alpha/width/off before channel teardown.
- Camera controls reject non-finite vectors, nonpositive radius, out-of-range
  radians FOV and zero/parallel bases. Click/tug/focus modes require strict
  booleans/strings, and representations validate the full list — including
  unique IDs, selections, attribute palettes and resolved arrays — before
  deleting nodes.
- `perf_prefs` accepts only known flags/passes/variants and finite safe JSON;
  mapped and background postprocessing variants seed Mol* defaults instead of
  carrying stale or missing params. Python producers now reject invalid pass
  names, prototype-pollution keys, unordered hotspot ramps and malformed color
  palettes before replay state or the wire.
- Green checks: `tst_frontend_localres.py` (live-wire, camera-lock and
  localres-grid suites), TypeScript `tsc --noEmit`, production
  `npm run build`; `tst_live_frames.py`, `tst_live_volumes.py`,
  `tst_live_attributes.py`, `tst_live_maps.py`, `tst_live_overlays.py`,
  `tst_live_selection.py` and `tst_desktop_appearance.py`; an exact
  `run.py --list --only an01-` listing; `py_compile`; `git diff --check`.

## Round-34 status (browser live-wire seam)

| Spec | Status |
|---|---|
| am01 live-envelope-boundaries | DONE — malformed tags, short buffers and non-array envelopes drop before viewer work |
| am02 live-frame-boundaries | DONE — truncated/extra-byte frames, bad deltas, non-finite coordinates and out-of-range indices drop before typed arrays or motion |
| am03 live-attribute-boundaries | DONE — key offsets, UTF-8, padding, value sizes and atom counts validate before storage or representation use |
| am04 live-grid-boundaries | DONE — map/hotspot dimensions, affine vectors, flags, levels and exact grid sizes validate before allocation or Mol* work |
| am05 localres-payload-boundaries | DONE — palettes, domains, co-registered grids and exact buffer consumption validate before marching cubes; malformed payloads no longer acknowledge `localres-shown` |
| am06 indexset-control-boundaries | DONE — list/run index sets, representation specs, hotspot ramps, localres controls and map styles validate before state/scene mutation |

## am-series verification and fixes

- Binary wire decoding now has explicit bounds/exact-size helpers before every
  payload-derived `DataView` read or typed-array view/allocation. Unknown tags,
  short envelopes, malformed counts, trailing bytes, non-finite values,
  degenerate dimensions/affine steps, out-of-range atom indices and oversized
  local-resolution payloads are dropped.
- Frame/delta buffers now validate fixed offsets, index ranges and coordinate
  finiteness before pending queues, `Float32Array`/`Uint32Array` views or
  coordinate targets. Representation specs validate their index sets before the
  existing representation transaction is torn down.
- Attribute packets now validate key length, fatal UTF-8, four-byte padding and
  value count before storage or color-by use. Probe dots, map boxes, hotspot
  clouds and local-resolution pairs now reject malformed structure before Mol*
  node work.
- Control paths now reject malformed index sets, non-finite hotspot/localres
  controls, unordered hotspot anchors/stops, non-string map styles and
  out-of-range palette colors instead of relying on truthiness or Mol* errors.
- Green checks: `tst_frontend_localres.py` runs `live-wire.test.ts`,
  `camera-lock.test.ts` and `localres-grids.test.ts`; TypeScript `tsc --noEmit`;
  production `npm run build`; `tst_live_frames.py`, `tst_live_attributes.py`,
  `tst_live_maps.py`, `tst_live_overlays.py`, `tst_live_selection.py`,
  `tst_live_volumes.py`, `tst_localres_ui.py`, `tst_hotspots_gui.py` and
  `tst_webapp.py`; corpus renders 232 specs including am01–am06;
  `git diff --check`.

## Round-33 status (topology, analysis, ligand, reflection and fetch seams)

| Spec | Status |
|---|---|
| al01 topology-boundaries | DONE — numeric atom columns reject bools, non-finite values, fractional integers and out-of-wire-range values before casting |
| al02 analysis-boundaries | DONE — model hierarchies, atom accessors, i-sequence results and element rows validate before analyzer/reduce2 work |
| al03 ligand-build-boundaries | DONE — component names, monomer columns, generated sites, restraint CIFs and collaborator results validate before model/RDKit work |
| al04 ligand-fit-boundaries | DONE — models, hierarchies, maps, unit cells, atom indices, restraints and generated dictionaries validate before fitting/parsing/mutation |
| al05 reflection-boundaries | DONE — arrays, labels, symmetry, resolution ranges, controls, FFT maps, fmodels and data managers validate before processing |
| al06 fetch-boundaries | DONE — response streams, byte chunks, unsafe destinations/staging paths and cache reuse validate before writes and clean both stages |

## al-series verification and fixes

- `AtomArrays` now checks source numeric columns before narrowing to the wire
  dtype. Python and NumPy booleans, non-finite values, fractional integer
  fields and finite values that would overflow `int32`/`float32` now fail as
  `ValueError` instead of wrapping or producing `inf`.
- `ModelAnalysis` now validates the analyzer-facing hierarchy and atom
  collection, including `extract_element()`, `extract_i_seq()`, `size()` and a
  compatible `all_eq()` result, before Ramachandran, rotamer or reduce2 work.
  Malformed collaborator results cannot populate the shared cache.
- Ligand helpers now validate model/map/hierarchy/unit-cell/restraint
  collaborator interfaces, strict booleans, component names, selected atom
  indices, generated sites/CIF text, restraint objects and generated
  dictionaries before scoring, temp work, RDKit work or model mutation.
- Reflection helpers now validate DataManagers, miller-array interfaces,
  labels, symmetry, finite positive resolution ranges/factors, map types,
  strict integer values, coefficient FFT maps, fmodels and returned map data.
- `fetch_entry` now validates response readers/chunks, unsafe existing
  destination and `.part`/`.part2` staging paths, regular-file cache reuse and
  unique staging names before downloads. Responses close on failure/success,
  decompression stages separately, both stage files clean up, and final paths
  replace atomically.
- Green checks: full `tst_data.py`, `tst_analysis.py`, `tst_ligands.py`,
  `tst_reflections.py`, `tst_fetch.py`, `tst_bcif.py`, `tst_cctbx_io.py`,
  `tst_validation.py`, `tst_monomer_library.py`, `tst_reflections_gui.py`,
  `tst_live_maps.py`, `tst_loader.py`, `tst_hotspots.py`, `tst_api.py` and
  `tst_appcore.py`; corpus renders 226 specs including al01–al06;
  `py_compile`; `git diff --check`.

## Round-32 status (analysis computation and wire seams)

| Spec | Status |
|---|---|
| ak01 volume-grid-boundaries | DONE — grid data, origins, unit cells, pixel sizes and sites validate before sampling/affine work |
| ak02 volume-output-boundaries | DONE — map destinations, manager ids, masks and float32 wire headers validate before writes/encoding |
| ak03 probe-boundaries | DONE — probe rows, collaborator results and oversized dot coordinates fail before binary output |
| ak04 minimize-boundaries | DONE — models, map grids, restraints, streamed states and minimizer results validate before LBFGS work |
| ak05 hydrogen-boundaries | DONE — models, flags, serialized text, reduce2 output and DataManagers validate before temp/reload work |
| ak06 qscore-boundaries | DONE — managers, probe/shell controls, copied models and score arrays validate before cctbx scoring/output |

## ak-series verification and fixes

- `volume_io` now validates map-data objects, grid dimensions/origins, crystal
  symmetry, unit-cell transforms, pixel sizes, map-id sequences and derived
  map/model collaborators before traversal, masking, sampling or file writes.
- Map writes now reject symlink/non-regular destinations and stage cctbx output
  through a temporary file before atomic replacement.
- Live map encoders now reject finite values that overflow their f32 header or
  grid payload, validate grid arrays and affine steps before packing, and check
  shared-grid/local-resolution collaborators.
- `sample_at_sites` validates caller site arrays before materializing the map,
  and `real_space_difference_map` validates model/map copies, generated grids
  and atom coordinates before fitting or returning a map.
- `probe` now validates probe2's result tuple/JSON shape and rejects float32
  overflows in dot coordinates before `struct.pack`.
- `minimize` now validates restraint managers, map grids, streamed `sites_cart`
  values, minimizer results, map weights and halt fallbacks; malformed
  collaborator objects no longer surface raw accessor errors.
- `add_hydrogens` validates flags, model serialization and supplied DataManagers
  before importing reduce2 or creating temp files, and checks that reduce2
  produced a nonempty model before reload.
- `per_atom_qscore` validates manager copies, element rows, strict shell values
  and numeric finite score arrays before constructing atom-order output.
- Green checks: full `tst_volume_io.py`, `tst_probe.py`, `tst_minimize.py`,
  `tst_hydrogens.py`, `tst_qscore.py`, `tst_live_volumes.py`, `tst_volume.py`,
  `tst_volume_demos.py`, `tst_live_maps.py`, `tst_concern.py`,
  `tst_desktop_appearance.py` and `tst_appcore.py`; `run.py --list --only ak`
  and corpus renders 220 specs; `py_compile`; `git diff --check`.

## Round-31 status (model parser and restraint seams)

| Spec | Status |
|---|---|
| aj01 model-helper-boundaries | DONE — malformed models, hierarchies, atom labels and selection results validate before empty/misleading output |
| aj02 model-io-boundaries | DONE — paths, data managers, models, arrays and attributes validate before file reads or mmCIF writes |
| aj03 volume-stage-boundaries | DONE — unsafe destinations, symlinks and malformed scene output fail before staging; copies/scenes replace atomically |
| aj04 kinemage-boundaries | DONE — control text, malformed points, unknown tokens and bad radii/widths fail instead of silently skipping |
| aj05 edit-boundaries | DONE — malformed scopes, control-bearing selections and bad atom labels fail before PHIL/model mutation |
| aj06 geometry-boundaries | DONE — malformed geometry managers, sites, proxy arrays, indices and origins fail before restraint reads |

## aj-series verification and fixes

- `cctbx_io` now validates model, hierarchy, atom-label, mmCIF block/column,
  data-manager, model-index, attribute and selection-result interfaces before
  file work, mmCIF serialization, model selection or coordinate reads.
- `model_to_arrays`, `first_model`, `ModelData.from_model`,
  `selection_indices` and `diff` now reject malformed collaborator results and
  mismatched atom counts instead of raising raw accessors or returning stale
  indices. `load_model` validates its DataManager before assembly parsing.
- Custom attribute mmCIF writes validate model hierarchy, atom counts,
  attribute names and one-dimensional numeric arrays, then replace output
  atomically.
- `create_volume_file_view` validates source/output destinations before
  directory creation, refuses destination symlinks/non-files, stages the copied
  volume through a temp file and replaces `scene.mvsj` atomically.
- Kinemage parsing now rejects control characters, unlabeled point lines,
  missing coordinates, unknown point tokens, non-finite geometry and malformed
  per-point widths/radii while preserving MolProbity colors, flags, alpha,
  `off`, strips and per-point color persistence.
- Restraint edits now reject control characters in atom selections and PHIL,
  validate hierarchy/atom label interfaces before generating selections, and
  check serialized PHIL text shape.
- Geometry restraints now validate the manager, site count, proxy arrays,
  proxy atom indices and origin IDs before proxy traversal/value calls;
  malformed selections validate before collaborator work.
- Green checks: focused aj exercises; full `tst_cctbx_io.py`,
  `tst_kinemage.py`, `tst_loader.py`, `tst_edits.py` and `tst_geometry.py`;
  `tst_altlocs.py`, `tst_live_attributes.py`, `tst_live_frames.py`,
  `tst_tug.py`, `tst_desktop_tables.py`, `tst_validation_events.py`,
  `tst_primitives.py`, `tst_probe.py`, `tst_desktop_interaction.py`,
  `tst_mvs.py`, `tst_desktop_appearance.py`, `tst_appcore.py`;
  `run.py --list --only aj` and `--list --all` render 214 specs; `py_compile`;
  `git diff --check`.

## Round-30 status (validator plugins and registry)

| Spec | Status |
|---|---|
| ai01 rotamer-boundaries | DONE — model/analysis rows, chi sequences, outlier IDs and hierarchy atoms validate before markup |
| ai02 ramachandran-boundaries | DONE — analysis result rows, angles, scores and kinemage payloads validate before markup |
| ai03 cablam-boundaries | DONE — model/hierarchy, feedback flags, scores and rows validate before analyzer markup |
| ai04 cbetadev-boundaries | DONE — model/hierarchy, rows, deviations and dihedrals validate before analyzer markup |
| ai05 omegalyze-boundaries | DONE — model/hierarchy, omega types/angles and summary counters validate before markup |
| ai06 rama-z-boundaries | DONE — model, score mappings, registry keys and validator selections validate before work |

## ai-series verification and fixes

- `ValidationResult` now enforces its public contract: non-empty key/title,
  text summary/tab/notes/error, sequence columns and rows, row widths matching
  columns, and normalized markup primitives with finite point geometry, valid
  kind, color, alpha, width and off fields.
- Shared validator helpers now reject malformed text, bools, sequence fields,
  non-finite numbers, bad precision, malformed model/hierarchy objects,
  malformed result rows, missing kinemage methods and invalid counters.
- Rotamer/Ramachandran analysis results validate residue fields, flags,
  angles, scores and counts before markup; rotamer side-chain markup now uses
  strict hierarchy/atom/3-vector schemas and plain lists.
- CaBLAM feedback flags are strict bools where cctbx defines them and nullable
  only for the secondary-structure fields that legitimately use `None`.
- CBetaDev, Omegalyze and Rama-Z validate model hierarchies, analyzer result
  schemas, omega type constants, counters and region score pairs before
  summaries or markup.
- Registry registration, `channel_for`, `run_all(keys=...)` and validator
  result types now validate explicitly. `run_all(keys="rama")` no longer treats
  a string as a per-character key collection; isolated validator errors are
  sanitized before constructing error results.
- Green checks: full `tst_validation.py`, `tst_validation_events.py`,
  `tst_desktop_interaction.py validation`, full `tst_appcore.py`,
  `run.py --list --only ai`, corpus renders 208 specs, `py_compile` and
  `git diff --check`.

## Round-29 status (regression harness and fixture tools)

| Spec | Status |
|---|---|
| ah01 live-harness-session-boundaries | DONE — atom counts, host/ports, topology flags and session payloads preflight |
| ah02 live-wire-payload-boundaries | DONE — callbacks, timeouts, JSON/text/binary frames, index sets and deltas validate before decode |
| ah03 gui-invariant-boundaries | DONE — malformed app registries and clip values report explicit assertion failures |
| ah04 dev-fixture-boundaries | DONE — fixture roots/samples/map managers validate before directory creation; writes are atomic |
| ah05 zn-site-boundaries | DONE — histidine schema, finite vectors, antiparallel rotations and output paths validate before PDB writes |
| ah06 benchmark-boundaries | DONE — model accessors, resolutions, MTZ outputs, callbacks and repetition counts preflight |

## ah-series verification and fixes

- `live_harness` now rejects bool/zero/negative atom counts, malformed live
  host/ports, non-bool topology flags, missing websocket `recv`, bad message
  types/timeouts, non-JSON/non-object text frames, short binary frames,
  truncated frame/delta payloads, malformed index-set runs/lists and
  non-coroutine client scenarios before sockets or misleading decode.
- `gui_invariants` now turns malformed app registry state into assertion
  failures instead of raw attribute/key/unpack errors, requires a strict
  `check_windows` bool, validates registry row IDs and rejects bool/string or
  non-finite clip values.
- `make_dev_fixtures` rejects unknown CLI flags, relative or file-blocked
  output roots, noncallable/missing sample lookup and failed model/map
  generation before creating the fixture directory; model and map outputs
  replace atomically.
- `make_zn_site` validates histidine source/model/schema, finite non-zero
  vectors, antiparallel rotations, coordination distance, generated Nx3 sites,
  output parents and PDB text; generated output is atomic.
- `bench_live_maps` rejects unknown flags, malformed model/accessor inputs,
  nonpositive resolutions/repetition counts and missing or directory output
  paths before MTZ creation or timing loops; synthetic MTZ writes are atomic.
- Green checks: `tst_repo_tools.py`; all five `tst_live_*` consumers;
  `tst_gui_concurrency.py`, `tst_desktop_appearance.py` and `tst_gui_fuzz.py`;
  `run.py --list --only ah`; corpus renders 202 specs; `py_compile`; and
  `git diff --check`.

## Round-28 status (validation, visual and license tools)

| Spec | Status |
|---|---|
| ag01 visual-harness-paths | DONE — output roots, shot names, image paths and writes validate before files |
| ag02 visual-harness-controls | DONE — callbacks, session/page handles, methods, scripts, timeouts and thresholds preflight |
| ag03 figure-validation-cli | DONE — unknown flags, output dirs, shot names and validation inputs fail before Qt/app work |
| ag04 figure-composition-boundaries | DONE — panel mappings/files decode before composition and write atomically |
| ag05 license-collection-boundaries | DONE — safe package names, roots, metadata and regular files before output replacement |
| ag06 license-manifest-boundaries | DONE — license/package rows, sources and manifest paths validate before writes |

## ag-series verification and fixes

- The visual harness now validates `PXVIEWER_VISUAL_DIR`, artifact names,
  callbacks, positive/non-negative seconds, session/page handles, callable
  methods, scripts, image inputs, thresholds and PNG payloads before threads,
  Qt calls or file writes. Widget screenshots save through a `.png` temp file
  and reports/screenshots replace atomically.
- `fig_validation` now has strict argparse handling, validates output dirs,
  saved panel names/files, PNG payloads, job-state shapes, markup selections,
  clash row geometry and vector finiteness before app startup or writes, and
  composes the figure atomically.
- `gen_third_party_licenses` now parses unknown flags, validates package names,
  metadata rows, licenses, channels, versions and sources, refuses traversal
  package names, checks regular source files without following package-dir
  symlinks, stages license-text collection, and replaces output trees/manifests
  transactionally.
- Review fixes closed missing pip `Name` raw errors, allowed legitimate symlink
  roots while still rejecting package-source symlinks, constrained package
  `source` values, validated `job_state()` mappings, and kept Qt temp captures
  suffixed as PNG.
- Green checks: `tst_repo_tools.py`; `run.py --list --only ag` renders all six
  specs; corpus renders 196 specs; `py_compile` for every touched module;
  `git diff --check`; `--help` for `fig_validation` and the license generator.

## Round-27 status (repository tool boundaries)

| Spec | Status |
|---|---|
| af01 figfuzz-client-boundaries | DONE — MCP endpoint/tool/argument/timeout/payload validation |
| af02 figfuzz-cli-boundaries | DONE — count/seed/selector/out/agent/port/timeout/permission preflight |
| af03 figfuzz-staging-boundaries | DONE — safe stage paths, bounded shapes, source schemas, transactional staging |
| af04 figfuzz-critic-boundaries | DONE — spec/check/client/PNG/status/judge payload validation |
| af05 prefix-fixup-boundaries | DONE — argparse, prefix roots, env/list paths, regular files, atomic rewrites |
| af06 figure-driver-boundaries | DONE — saved-view JSON, output paths, PNG payloads, unknown flags and app preflight |

## af-series verification and fixes

- `mcpio` validates endpoint URLs, tool names, JSON-serializable argument
  mappings, positive finite timeouts, structured/content result shapes, text
  fields, and image base64 before exposing payloads or opening a session.
- `run` validates spec IDs/titles/tasks/stages/expectations/fetch/anchors,
  CLI counts/seeds/selectors/output roots/agent commands/base ports/timeouts
  and permission modes before generating state. Stage entries are bounded,
  cannot escape a run directory, and are fully prepared before the run
  directory or any staged file exists.
- `critic` validates expectation schemas, clients, PNG signatures, status
  sequences/mappings, judge check rows, image paths and transcript text.
  Malformed images and non-mapping volume payloads now fail explicitly.
- `prefix_fixup` has real argparse validation, rejects empty/non-path/root-like
  prefixes and unsafe list entries, scans only regular files, skips symlinks and
  FIFOs, and atomically replaces rewritten files/list/marker outputs.
- `regen_figure` validates saved-view JSON objects, output parents, controls
  flags, settle seconds and PNG signatures before starting the app, and writes
  the result atomically. `dev_snap` now parses flags/paths before configuring
  GPU/Qt, strips selection text, validates screenshot PNGs, and writes PNGs
  atomically.
- Focused regression: `python/pxviewer/regression/tst_repo_tools.py` covers
  malformed clients, traversal staging, malformed specs/CLI values, prefix-list
  escapes, bad saved views, unknown flags and invalid PNG/base64 payloads.
- Green checks: `py_compile` for touched scripts and the new regression;
  `tst_repo_tools.py`; `run.py --list --only af`; `run.py --list --all`;
  `git diff --check`. Corpus renders 190 specs including af01–af06.

## Round-10 status (run root: build/figfuzz/run10-20261022-2207)

| Spec | Status |
|---|---|
| o01 value-domain | DONE — non-finite model/localres domains rejected, `b834435` |
| o02 localres-halves | DONE — staged distinct half-maps; clean end-to-end |
| o03 negative-state | DONE — invalid appearance values rejected + stale replay cleared, `b834435` |
| o04 marker-ligand | DONE — GOL marker placement, exports, and failure honesty clean |
| o05 hotspot-field | DONE — cloud/contour lifecycle clean; control validation fixed, `b834435` |
| o06 group-removal | DONE — manager-backed group unloads cleanly with no stale references |

## Round-9 status (run root: build/figfuzz/run9-20261022-1653)

| Spec | Status |
|---|---|
| n01 active-session | DONE — pick-on-hidden-model refused, `72722a4` |
| n02 api-catalog | DONE — write_cif Probe crash + negative-cell stall, `9b3cb10` |
| n03 volume-position | DONE — mask/box/view honor display offset, `1ea084d` |
| n04 minimize-map | DONE — re-entrancy guard + paired-map frame fix + symmetry lock, `1296163`, `119fe2c` |
| n05 multi-object-view | DONE — live verify passed; final camera race fixed in `bd7429b` |
| n06 cli-surface | DONE — CLI checks passed; startup Ctrl-C race fixed in `a1c29c0` |

## n05 verification and final fix

- Live verification covered two models + staged `scenemap.mrc`: object order,
  per-model selection, visibility, representation/color, the extra caller-added
  representation layer, volume iso/clip/style/color/opacity, marker, distance
  primitive, active model, and saved camera.
- A shallow saved camera (`radius=12`, below the scene bound) restored exactly
  only after `bd7429b`: saved `camera-set` now sets `manualReset` before waiting
  for geometry, and `manualCameraResetProps()` sends a partial props object so
  Mol* does not round `cameraClipping.radius` back into `camera.radius`.
- Regression: `frontend/src/camera-lock.test.ts` guards the partial props object;
  `tst_frontend_localres.py` runs it beside the grid-helper test.

## n06 verification and fix

- `python -m pxviewer --help` and the `pxviewer` script list real subcommands.
- An invalid flag exits 2 with usage and no traceback.
- `python -m pxviewer mcp` answers MCP `tools/list` over stdio.
- `PXVIEWER_HEADLESS=1 python -m pxviewer desktop --port 0 --mcp-port 8873`
  starts the headless core and answers HTTP MCP `tools/list` on `/mcp`.
- A nonexistent model path exits 1 with `Sorry: Couldn't find the file ...`.
- `PXVIEWER_HEADLESS=1` desktop exits 0 on Ctrl-C. The first probe exposed a
  startup race where SIGINT could land before the handler and traceback;
  `a1c29c0` moves startup inside `start()`'s clean-exit boundary and queues the
  quit if it lands before `exec()`.
- Regressions: `tst_appcore.py ctrl_c` and the full `tst_appcore.py` pass.

## o-series verification and fixes

- The normal `run.py` maker path could not run because the local `devin` CLI is
  unauthenticated; o01–o06 were driven manually through the live MCP/kernel.
- o01 found that NaN/inf model-value and local-resolution domains were silently
  accepted. They now warn/reject before changing the stored domain.
- o02 passed: distinct seeded half-maps produce a pinned hidden resolution map;
  color/domain/downsample state survived reload; direct removal unpinned the
  parent; recomputation reused/replaced without duplication.
- o03 found six invalid volume controls (`style`, negative style, opacity,
  negative opacity, positive iso, negative iso) mutating state. `b834435`
  validates finite levels, opacity `[0, 1]`, supported styles, and negative
  magnitudes at both AppCore and LiveSession layers. Saved positive/negative
  contour state then restored cleanly.
- The o03 reload probe also found stale replay commands for a removed volume
  blocking the reconnect apply chain. `b834435` adds `clear_volume_state`,
  called for normal and pinned-resolution removal, clearing stored commands,
  clips, scroll target, and queued outbox messages.
- o04 passed: marker-driven GOL fit placed `model-2` ~0.49 Å from the marker;
  coordinate/restraint exports landed; bad monomer and malformed SMILES inputs
  failed without adding objects or consuming the marker.
- o05 found invalid hotspot quality/style silently accepted and non-finite or
  out-of-range direct hotspot knees recordable. `b834435` makes bad controls
  raise before mutating state. On the clean `zn_site` model, the severity field
  is all zero, so threshold `0` is required to draw a field for the lifecycle.
- The full localres regression exposed a test-side snapshot-removal edge:
  removing a parent also removes its pinned resolution map, so iterating a stale
  id list must skip entries already gone. External `remove_volume("volume-99")`
  still raises, preserving error honesty.
- o06 passed: `load_files` creates a manager-backed group; `pairable()` excludes
  it; a second `pair_model_with_map` is refused; `remove_group` clears members,
  manager, active session, and stale lookups; stale `remove_group` is harmless.
- Green checks: full `tst_live_volumes.py`, `tst_localres_ui.py`,
  `tst_desktop_appearance.py`, `tst_hotspots_gui.py`, `tst_appcore.py`, plus
  `tst_desktop_interaction.py saved_view`.

## Round-11 status (direct LiveSession/AppCore surface)

| Spec | Status |
|---|---|
| p01 attribute-controls | DONE — non-finite/malformed controls now fail before mutation, `3ad7a69` |
| p02 attribute-cif | DONE — custom attributes, mmCIF write/read, and failure honesty clean |
| p03 overlay-replay | DONE — interaction/clash/probe-dot validation and replay fixed, `3ad7a69` |
| p04 map-window | DONE — local map boxes now carry explicit affine placement, `3ad7a69` |
| p05 selected-hide | DONE — per-model hide/show and removal lifecycle clean |
| p06 volume-file-cycle | DONE — stale volume refs refused at AppCore-bound sessions, `3ad7a69` |

## p-series verification and fixes

- The p-series exercised direct `session`/`app` APIs rather than only saved-view
  or MCP workflows: custom attributes and CIF I/O, representation and color
  domains, overlays, live map windows, camera/clip/marker controls, selected-atom
  hiding, volume file lifecycle, and stale refs.
- p01/p03 found replay-state validation gaps. `3ad7a69` now rejects non-finite
  zoom/focus/opacity/clip/marker/local-resolution controls, malformed explicit
  domains, malformed hotspot/representation options, self or out-of-range
  interaction/clash pairs, malformed probe dots, and unknown probe channels.
- p04 found that a local difference box's placement could live only in
  `shift_cart`, while the standalone wire encoder reads explicit `map_data`
  origin. `reflections.recompute_local` now extracts the boxed grid and builds a
  `map_manager` with explicit lower/upper bounds, a boxed cell, and
  `wrapping=False`; the encoded box lands at the dragged atom.
- p06 found that `session.reload_volume("volume-99")` queued a viewer command for
  a removed object. AppCore now installs `_volume_ref_validator` on model and
  dummy sessions so stale refs raise before broadcast/replay state changes.
- The full `tst_desktop_registry.py` run also exposed a stale test call passing
  raw `flex.double` into `_detect_map_model_shift`; it now passes the expected
  `map_manager`.
- Green serial checks: `tst_live_overlays.py`, `tst_live_maps.py`,
  `tst_live_attributes.py`, `tst_live_frames.py`, `tst_live_volumes.py`,
  `tst_appcore.py`, `tst_desktop_appearance.py`, `tst_localres_ui.py`,
  `tst_hotspots_gui.py`, `tst_live_selection.py`, `tst_reflections.py`,
  `tst_probe.py`, and full `tst_desktop_registry.py`.

## Round-12 status (AppCore controls)

| Spec | Status |
|---|---|
| q01 clip-sphere-controls | DONE — malformed slabs/sphere modes/centers rejected before state, `a9fefbe` |
| q02 pick-measure-navigation | DONE — strict pick indices/granularity/measurement kinds; rejected picks preserve active state, `a9fefbe` |
| q03 edit-registry | DONE — strict edit indices and finite positive sigma; bool removal no longer deletes edit 0, `a9fefbe` |
| q04 appearance-defaults | DONE — representations/defaults validate before registry/settings mutation, `a9fefbe` |
| q05 drag-controls | DONE — persisted strength/settle/scope values validate transactionally, `a9fefbe` |
| q06 validation-controls | DONE — unknown validator/marker/probe channels fail before jobs or overlays, `a9fefbe` |

## q-series verification and fixes

- q01 found NaN/reversed clip slabs, unknown clip-sphere modes, and non-finite
  point centers silently stored. Model and volume clips now validate slabs,
  modes, radii, centers, and mode/center pairing before replay state changes.
- q02 found float/bool atom indices, unknown pick granularity and measurement
  kinds, and swallowed highlight/focus failures. Pick indices now validate
  before activation, so a rejected pick cannot switch the active model.
- q03 found edit authoring truncating floats, accepting bools, accepting NaN or
  non-positive sigma, and `remove_edit(False)` deleting edit 0. The edit path
  now uses strict positional indices and finite positive sigma; removal indices
  are strict too.
- q04 found invalid representations stored before the session rejected them,
  invalid defaults persisted into future loads, and unknown shown-type labels
  silently ignored. Representation aliases still canonicalize (`ribbon` →
  `cartoon`) and arbitrary Mol* color themes such as `chain-id` remain legal.
- q05 found drag controls silently clamping NaN/non-positive values and storing
  unknown scope modes, bad radii, and truncated/bool flanks. Strength must be
  positive finite; settle seconds non-negative finite; scope mode is sphere,
  residues, or selection; combined updates apply only after every field checks.
- q06 found unknown validation keys treated as an empty successful run and
  unknown/bool probe channels ignored. `run_validation` rejects unknown keys
  before starting a job; `set_probe_channel` accepts only contacts/clashes.
- Green serial checks: full `tst_appcore.py`, `tst_desktop_appearance.py`,
  `tst_tug_gui.py`, `tst_desktop_interaction.py`, `tst_validation.py`,
  `tst_live_overlays.py`, `tst_live_attributes.py`, `tst_desktop_registry.py`,
  and `tst_live_frames.py`.

## Round-13 status (marker, navigation, notation and id lifecycle)

| Spec | Status |
|---|---|
| r01 marker-lifecycle | DONE — malformed marker state can no longer poison redraws, `d32834e` |
| r02 residue-navigation | DONE — malformed ids/steps/zoom rejected before selection or camera state, `d32834e` |
| r03 restraint-notations | DONE — all specs validate before clearing or drawing notation, `d32834e` |
| r04 viewport-diagnostics | DONE — background/perf values validate against the live wire grammar, `d32834e` |
| r05 workdir-scroll-target | DONE — stale wheel targets and malformed fetch/workdir inputs rejected, `d32834e` |
| r06 session-id-lifecycle | DONE — representation/primitive ids are real, unique and honest on removal, `d32834e` |

## r-series verification and fixes

- r01 found malformed marker positions and atom indices appended before the
  viewer draw rejected them; the bad registry entries then made later model
  changes fail in `_draw_markers`. Placement and drag updates now normalize the
  point and snapped atom before registry mutation, and `LiveSession` filters
  malformed marker/marker-move events before invoking handlers.
- r02 found `focus_residue` raising raw `AttributeError` for non-string ids,
  `advance_residue`/`step_next` accepting float/bool/string steps, and
  `zoom_view` accepting zero, float, or bool directions. All now validate to a
  non-zero integral value before changing focused residue, active model, or
  zoom counters.
- r03 found malformed restraint rows could clear valid `geomsel-*` primitives
  or select atoms before failing. `show_restraint_notations` now normalizes the
  full `(kind, atom indices)` list, checks supported kinds and arities, and
  validates every atom index before clearing or drawing.
- r04 found arbitrary background values and unknown/malformed performance
  preferences armed or sent as if valid. Background colors now match the
  frontend decoder grammar (X11 names, `#rgb`/`#rgba`/`#rrggbb`/`#rrggbbaa`,
  and `rgb()`), and perf prefs check known keys, booleans, finite positive
  `pixelScale`, supported postprocessing passes, and illumination mappings.
- r05 found a stale volume id silently cleared the scroll-wheel target, a file
  could become the persisted working directory, and malformed fetch calls
  spawned jobs. The wheel target now stays unchanged unless a real volume is
  named; working directories reject non-paths and existing files; fetch entity,
  accession, and directory validation happens before a job starts.
- r06 found unknown or malformed representation/primitive removal ids were sent
  as successful no-ops. Additions now reject duplicate/non-string/empty ids and
  removals require an existing non-empty string before replay state changes.
- The verification pass also corrected two test-side assumptions: marker
  callbacks need adapters for their multi-argument signatures, and `id=None`
  remains the valid auto-id choice for primitive creation while explicit
  removal still requires a real id.
- Green serial checks: full `tst_appcore.py`, `tst_desktop_interaction.py`,
  `tst_desktop_tables.py`, `tst_live_frames.py`, `tst_live_attributes.py`,
  `tst_primitives.py`, `tst_fetch.py`, `tst_desktop_appearance.py`,
  `tst_live_volumes.py`, and `tst_desktop_registry.py`; `git diff --check` and
  `compileall` are clean.

## Round-14 status (wire/control boundary validation)

| Spec | Status |
|---|---|
| s01 boolean-controls | DONE — every probed public/session flag now requires bool, `36039ad` |
| s02 live-wire-events | DONE — malformed client events are ignored before mutation/callbacks, `36039ad` |
| s03 markup-payloads | DONE — markup channels and primitive schemas validate before wire/replay state, `36039ad` |
| s04 selection-boundaries | DONE — expressions, flags, ids and atom-index sequences validate transactionally, `36039ad` |
| s05 load-call-boundaries | DONE — malformed loads fail before object/group mutation; valid map+model grouping clean |
| s06 request-paths | DONE — request timeouts and screenshot paths validate before slots/jobs, `36039ad` |

## s-series verification and fixes

- s01 found truthy strings and numeric/boolean coercions accepted across
  LiveSession and AppCore controls. Public flags now use strict bool checks
  before changing mode, replay dictionaries, visibility, tug/selection state,
  validation overlays, defaults, or persisted settings.
- s02 found malformed mouse selections clearing state and firing handlers,
  malformed measure/tug events drawing or reaching callbacks, and malformed
  picks escaping as raw errors or misleading ``None`` values. The wire parser
  now validates the whole event — pick atom schema, shift flag, ordered atom
  indices, measurement kind/arity, tug action/target, marker ids/positions,
  volume-iso values, pong/request fields, and camera payloads — before mutating
  selection or invoking user callbacks.
- s03 found markup channels truncating bools/floats/strings, dict payloads
  becoming keys, and unknown kinds/bad colors/NaN coordinates reaching the
  wire. ``show_markup`` now normalizes channels, RGB triples, kind-specific
  geometry, positive widths/radii, alpha range, ``off`` booleans, and finite
  JSON before replay storage. ``parse_kinemage`` rejects malformed text, radii,
  coordinates, widths, and alphas.
- s04 found malformed expressions/flags, string/dict/truncating index
  sequences, and silent non-model ids at selection boundaries. AppCore now
  normalizes expressions, booleans, ids, and every positional atom index
  before activation, selection, highlight, focus, or camera/clip changes.
- s05 was clean: malformed load calls fail before registry/group mutation, and
  a valid model+map ``load_files`` still forms one manager-backed group.
- s06 found invalid request timeouts registering stale pending slots and bad
  screenshot paths starting jobs. Request calls validate timeouts before
  request ids and remove slots in ``finally``; screenshot paths are checked
  for path type, filename, existing-directory targets, and missing parents
  before ``run_background``.
- The verification pass caught three additional defects: rejected
  representation calls could advance representation/attribute counters, a bad
  ``push(changed=...)`` could replace the held frame before validating the
  index list, and probe-dot channels still used truncating ``int()`` parsing.
- Broader GUI verification also caught two lifecycle/test issues: synthetic
  pick messages were updated to the real ``AtomInfo`` schema, and ``DesktopApp``
  accidentally constructed a second ``ControlsWindow`` — the stale extra
  window stayed subscribed and made shift-picks toggle twice. The duplicate
  construction is removed.
- Green serial checks: full `tst_live_frames.py`, `tst_live_overlays.py`,
  `tst_kinemage.py`, `tst_appcore.py`, `tst_live_attributes.py`,
  `tst_live_selection.py`, `tst_live_maps.py`, `tst_live_volumes.py`,
  `tst_desktop_appearance.py`, `tst_desktop_interaction.py`,
  `tst_desktop_tables.py`, `tst_validation.py`, `tst_validation_events.py`,
  `tst_primitives.py`, `tst_tug.py`, `tst_tug_gui.py`,
  `tst_desktop_registry.py`, `tst_mcp_tools.py`, `tst_api.py`, and focused
  `tst_desktop_tutorials.py a_click_and_a_typed_selection`. `py_compile` and
  `git diff --check` are clean.

## Round-15 status (paths, payloads, lifecycle, registry, MCP)

| Spec | Status |
|---|---|
| t01 export-path-boundaries | DONE — non-path values can no longer become filenames; path validation precedes I/O/edit mutation, `8acd0c3` |
| t02 live-payload-boundaries | DONE — coordinate frames and binary overlays validate before replay/wire state, `8acd0c3` |
| t03 handler-lifecycle | DONE — callback callability and host/port/start failure cleanup are strict, `8acd0c3` |
| t04 pairing-registry | DONE — malformed ids, truthy booleans, stale groups, and volume controls reject transactionally, `8acd0c3` |
| t05 reflection-map-boundaries | DONE — malformed map/reflection/demo inputs fail before jobs; valid pairing remains truthful, `8acd0c3` |
| t06 mcp-tool-boundaries | DONE — MCP code/timeout/screenshot arguments validate before kernel, viewport, or filesystem work, `8acd0c3` |

## t-series verification and fixes

- t01 found `save_edits(None)`/`save_edits(3)` coercing values into filenames
  and creating files, plus late raw `open()` errors. Shared filesystem,
  input, and output-path helpers now reject non-path objects, empty strings,
  embedded NULs, directories, missing parents, and missing inputs before file
  I/O or edit mutation across `write_object`, edits, restraints, ligand
  export, map input, and screenshots.
- t02 found nested booleans and other coercible frame values reaching replay.
  Coordinate frames now inspect source values before float32 conversion and
  reject bool/string/bytes/object/complex/non-finite inputs without moving the
  held frame. Hotspot and local-resolution payloads now validate their real
  binary schemas before replay storage; probe dots, map-box colors, hotspot
  anchors/colors, marker payloads, volume opacity, and finite numeric helpers
  reject coercion traps.
- t03 found non-callable handlers appended to callback lists and weak session
  endpoint/lifecycle handling. Every `on_*` registration validates before
  mutation; `LiveSession.start` validates host and integral port range, clears
  stale readiness/error synchronization state, and cleans up after startup
  failure so a session can be reused honestly.
- t04 found truthy `detect_shift`, a raw `group_mmm` type error, and stale or
  malformed group removals. Pairing/alignment require booleans, group ids are
  strict, `remove_group` names an existing group, and volume sphere/box,
  mask, and downsample controls validate before entry state changes.
- t05 found map paths coerced too late, missing half-maps discovered inside
  work, truthy local-resolution flags, malformed fetch identifiers/workdirs,
  unknown volume demos, and invalid demo resolution limits. All now fail
  before jobs or scene mutation. A valid synthetic MTZ/map pairing still
  reports `map_for_model`, `reflections_for_model`, and group truth; a
  separate cctbx origin-shift mismatch was left visible in `job_errors`
  rather than converted into success.
- t06 found MCP `python` accepting non-string code and coercible deadlines,
  and `save_screenshot` resolving paths after obtaining a session. Tool
  arguments now validate before kernel startup, viewport requests, jobs, or
  filesystem writes; `status`, `ping`, and `reload_viewport` remain honest.
- Existing hotspot/local-resolution tests were updated to construct minimal
  payloads matching the real wire schema instead of weakening validators.
- Green serial checks: focused AppCore/live/MCP exercises; full
  `tst_appcore.py`, `tst_live_frames.py`, `tst_live_overlays.py`,
  `tst_live_volumes.py`, `tst_live_maps.py`, `tst_live_attributes.py`,
  `tst_live_selection.py`, `tst_hotspots_gui.py`, `tst_hotspots.py`,
  `tst_hotspots_standalone.py`, `tst_localres_ui.py`, `tst_mcp_tools.py`,
  `tst_mcp_server.py`, `tst_probe.py`, `tst_volume.py`, `tst_volume_io.py`,
  `tst_reflections.py`, `tst_desktop_appearance.py`,
  `tst_desktop_interaction.py`, `tst_desktop_registry.py`,
  `tst_desktop_tables.py`, `tst_desktop_tutorials.py`, `tst_api.py`,
  `tst_api_guide.py`, `tst_appserver.py`, `tst_cctbx_io.py`, `tst_edits.py`,
  `tst_fetch.py`, `tst_kinemage.py`, `tst_loader.py`, `tst_primitives.py`,
  `tst_tug.py`, `tst_tug_gui.py`, `tst_validation.py`, and
  `tst_validation_events.py`. `py_compile` and `git diff --check` are clean.

## Round-16 status (documents, I/O, imports, jobs, factories, lifecycle)

| Spec | Status |
|---|---|
| u01 view-document-boundaries | DONE — saved-view save/load validates paths, flags and document shape before files or teardown, `78eb2e7` |
| u02 attribute-io-boundaries | DONE — attribute names/values and CIF/text paths validate before registry or filesystem mutation, `78eb2e7` |
| u03 hotspot-import-boundaries | DONE — style/path/model/threshold checks precede concern-state replacement, `78eb2e7` |
| u04 job-demo-boundaries | DONE — job, GUI-work, callback, demo and fetch arguments validate before busy state or threads, `78eb2e7` |
| u05 session-factory-boundaries | DONE — model factories, generated sites and label text reject malformed inputs before sessions/primitives, `78eb2e7` |
| u06 object-lifecycle-boundaries | DONE — ``None`` removal/lookup calls fail loudly while legitimate stale GUI callbacks remain safe, `78eb2e7` |

## u-series verification and fixes

- u01 found `save_view` accepting non-path values, non-bool `bundle_data`,
  directories and missing parents — creating files or directories before any
  semantic validation — and `load_view` clearing the live scene before
  discovering malformed documents. `save_view` now validates path shape and
  `bundle_data` before suffix expansion or writes; `load_view` validates the
  parsed document's format, integer version, object list, object ids/kinds,
  source/data paths, markers and active id before stopping demos or removing
  existing objects.
- u02 found attribute names coerced with `str()`, malformed value arrays
  flattened into registration, and `load_attribute_text(..., path=3)` treating
  `3` as a file descriptor and blocking the kernel. Shared path and
  attribute-name helpers now reject descriptors, non-text paths, empty/NUL
  paths, missing files and unsafe CIF names; attribute values must be
  one-dimensional numeric arrays aligned to atoms.
- u02 also covered `model_from_sites` and session factories. Generated-model
  sites must be finite non-empty ``(N, 3)`` numeric arrays; labels and columns
  must be CIF-safe text with correct lengths; residue numbers must be real
  integers; factories reject missing/non-model inputs before CIF or session
  work. `LiveSession.add_label` now requires real non-empty text.
- u03 found hotspot import style and path checks happening after existing
  concern state could be replaced, and thresholds being clamped instead of
  rejected. Import validates style, model id and input path first; field
  metrics and visibility styles are strict; thresholds must be finite and in
  range before `_hotspot_knee` or session state changes.
- u04 found jobs/demos accepting malformed callables, names, callbacks,
  resolution limits, accessions, displacements, opacities, colors and boolean
  flags before stopping demos or starting work. Public entry points now
  preflight every argument and `run_background` still records worker errors
  while guaranteeing busy-state cleanup.
- u06 found `remove_model(None)`, `remove_volume(None)` and
  `remove_reflections(None)` silently no-oping, `session_for` accepting bad
  id types, and load paths being coerced piecemeal. Removal/lookup arguments
  now fail loudly; `load_file`/`load_files` normalize every supplied path
  before cctbx or registry work.
- The stricter object-id checks exposed legitimate stale GUI races: deferred
  tree activation and table selections can outlive a removed model. Those
  internal callbacks now check `missing_ok=True` before acting, and model
  removal emits the pruned scene selection before the loaded-object refresh;
  public stale ids still raise.
- Green serial checks: full `tst_appcore.py`, `tst_cctbx_io.py`,
  `tst_live_attributes.py`, `tst_primitives.py`, `tst_concern.py`,
  `tst_demos.py`, `tst_hotspots_gui.py`, `tst_hotspots_standalone.py`,
  `tst_loader.py`, `tst_fetch.py`, `tst_live_frames.py`,
  `tst_live_overlays.py`, `tst_live_maps.py`, `tst_live_volumes.py`,
  `tst_live_selection.py`, `tst_desktop_registry.py`,
  `tst_desktop_appearance.py`, `tst_desktop_interaction.py`,
  `tst_desktop_tables.py`, `tst_desktop_tutorials.py`,
  `tst_localres_ui.py`, `tst_mcp_tools.py`, `tst_mcp_server.py`,
  `tst_volume_io.py`, and `tst_gui_fuzz.py` (one transient WebSocket
  shutdown failure passed on rerun). `py_compile` and `git diff --check`
  are clean.

## Round-17 status (factories, grids, reflections, ligands, optional ids)

| Spec | Status |
|---|---|
| v01 app-kernel-boundaries | DONE — endpoint, viewport, kernel namespace/push and proxy/console arguments validate before sockets, tempdirs or kernel work, `32f06cb` |
| v02 volume-data-boundaries | DONE — map managers, files, NumPy grids, spacing/origin, transform factors, labels and output paths validate before cctbx or I/O, `32f06cb` |
| v03 grid-analysis-boundaries | DONE — sites, arrays, map boxes, local-resolution payloads and analysis controls validate before bytes/maps, `32f06cb` |
| v04 reflection-data-boundaries | DONE — reflection arrays/labels, phasing collaborators, map types and coordinate inputs validate before DataManager or map work, `32f06cb` |
| v05 ligand-workflow-boundaries | DONE — ligand codes, SMILES, centers, fit controls, code lists and builders validate before jobs, markers or files, `32f06cb` |
| v06 optional-id-boundaries | DONE — optional lookup ids keep the documented ``None`` contract while malformed/blank ids raise, `32f06cb` |

## v-series verification and fixes

- v01 found truthiness/coercion accepted by AppCore, Webapp and kernel seams:
  hosts, ports, `mcp_port`, `can_hide`, viewports, kernel namespaces and push
  mappings, proxy targets/invokers, and embedded-console kernel/banner inputs.
  Construction now validates before Qt object creation, temporary demo
  directories, sockets, kernel work, or namespace mutation; the process-wide
  IPKernel singleton/adoption behavior is unchanged.
- v02 found `VolumeData` trusting duck-typed managers and coercible labels,
  map paths, arrays, spacing, origins, downsample/trim factors, `working_frame`
  and output paths. Factories and transforms now validate the map-manager
  interface, input/output paths, strict integers/bools/text, nonempty finite
  numeric 3-D grids and exact 3-vector metadata before DataManager or cctbx
  work. Group splitting, masked copies and `map_model_manager_from_files`
  preflight manager/model/path collections too.
- v03 found map/grid wire surfaces trusting malformed inputs:
  `sample_at_sites` reshaped sites, map boxes accepted truthy flags and
  non-finite levels, hotspot headers clamped values, and local-resolution
  payloads could combine mismatched grids or invalid domains/palettes.
  Encoders now validate their real schemas and map affine/grid compatibility;
  `sample_at_sites` validates sites and optional replacement arrays against
  the manager's actual grid.
- v04 found reflection APIs starting cctbx work before checking callers:
  `ReflectionData` accepted strings/mappings as arrays, empty labels or bad
  map-coefficient labels; `from_file` accepted bad paths/data managers;
  `phased_maps` accepted bad models/files/map types/resolution/scattering
  tables; `LiveDifferenceMap` accepted overlapping coordinate sources and
  malformed site arrays. All now fail typed errors before parsing, fmodel,
  map generation, or filesystem work, while real cctbx arrays/models still
  drive labels and valid recompute paths.
- v05 found ligand boundaries coercing codes/SMILES/centers and leaving cheap
  fit controls for the expensive path. `ligands` validates CIF-safe component
  codes, one-token SMILES, finite 3-centers, crystal symmetry/model/map and
  DataManager interfaces, strict bools/positive integers and positive finite
  resolutions. AppCore ligand calls now preflight marker ids, code lists,
  builders and trial counts before consuming markers or starting jobs.
- v06 confirmed `None` and malformed ids needed clearer semantics. Group and
  session lookups accept `None` as their documented optional value, reject
  non-strings and blank/whitespace ids, and still return `None` for valid but
  absent entries instead of raising a kind/unknown-id error.
- Focused new regressions cover every surface. Broader serial checks are
  green: full `tst_volume_io.py`, `tst_reflections.py`, `tst_ligands.py`,
  `tst_webapp.py`, `tst_console.py`, `tst_cctbx_io.py`, `tst_appcore.py`,
  `tst_live_maps.py`, `tst_live_volumes.py`, `tst_live_overlays.py`,
  `tst_hotspots_gui.py`, `tst_desktop_registry.py`,
  `tst_desktop_appearance.py`, `tst_desktop_interaction.py`,
  `tst_appserver.py`, `tst_demos.py`, `tst_volume_demos.py`,
  `tst_analysis.py`, `tst_hotspots.py`, `tst_concern.py`,
  `tst_reflections_gui.py`, `tst_desktop_tables.py`,
  `tst_desktop_tutorials.py`, `tst_api.py`, and `tst_localres_ui.py`;
  `tst_frontend_localres.py` is skipped because node is not on PATH and the
  MCP suites are skipped for missing optional extras. `py_compile` and
  `git diff --check` are clean.

## Round-18 status (loaders, edits, geometry, volumes, probe, MCP)

| Spec | Status |
|---|---|
| w01 loader-path-boundaries | DONE — sample names cannot traverse; file/output paths validate before staging or copies, `f03947e` |
| w02 edit-helper-boundaries | DONE — PHIL/model/scope/edit arguments validate before restraint mutation; strict indices stop bool/negative selection, `f03947e` |
| w03 geometry-lookup-boundaries | DONE — monomer names/roots, categories, indices and selected atoms validate before traversal or proxy work, `f03947e` |
| w04 volume-document-boundaries | DONE — grids, paths, MVSJ documents, refs, colors, opacities and styles validate before files or document mutation, `f03947e` |
| w05 probe-analysis-boundaries | DONE — model/DataManager interfaces, strict flags and probe rows validate before expensive analysis or wire bytes, `f03947e` |
| w06 mcp-server-boundaries | DONE — app/session/timeout/retry/frame arguments validate before global binding, waits, threads or screenshots, `f03947e` |

## w-series verification and fixes

- w01 found bundled sample names traversing to real files, raw path type
  errors, output state checked only after staging began, and in-place copies
  rewriting their source. Sample names must now be nonempty file-safe names;
  input files must exist; output directories, copied-map collisions and the
  MVSJ target are checked before `mkdir`, `copyfile`, or `write_text`.
- w02 found `remove(False)` deleting edit 0, bool and negative atom indices
  resolving real atoms, malformed PHIL/model/scope objects surfacing raw
  errors, NaN geometry passing, and truthy build flags accepted. Edit helpers
  now validate model/scope interfaces, populated edit shapes, strict kinds,
  selections, integer indices, finite positive ideals/sigmas, dihedral
  periodicity, finite geometry vectors and degenerate angle/dihedral inputs
  before mutating restraint state.
- w03 found filename traversal through monomer codes, bool/float/negative
  restraint and origin indices, malformed selected-index iterables, and raw
  proxy indexing. Monomer names must be single file-safe tokens; roots are
  filesystem paths; categories are known; indices are strict non-negative
  integers; selected sets validate before proxy scans.
- w04 found malformed MVSJ helpers emitting invalid URLs, colors and
  opacities, a string becoming one volume per character, ragged/non-finite
  arrays reaching NumPy or cctbx, and `create_volume_view_from_data` writing
  the map before discovering a bad MVSJ path. Volume objects and write/view
  helpers now normalize URLs, refs, formats, kinds, representations, finite
  vectors, matrices, instances, clips, styles, opacities, focus booleans,
  grids, spacing, origins, output paths and document shape before composing
  or writing. MVSJ setters preflight every target representation before any
  document mutation.
- The stricter volume checks exposed an existing absolute negative-contour
  ambiguity: relative contours take a positive magnitude that the MVS builder
  negates, while absolute contours carry the signed density level itself.
  `Volume` now preserves that distinction and boxed-map scene rebuilds write
  `mean - n*sigma` for the negative side instead of `-(mean + n*sigma)`.
- w05 found malformed models/DataManagers failing late, truthy
  `use_hydrogens` and `only_clashes` triggering expensive work, malformed
  probe rows producing malformed dots, and `analysis=None` accepted for a
  non-model. Analysis constructors and flags validate first; probe JSON,
  `flat_results` rows, dot types, vectors, gaps and color channels are
  checked before splitting or encoding.
- w06 found MCP attach and helper boundaries accepting malformed apps,
  ports, sessions, retries, settle values and code before threads or kernel
  work. Attachment validates the app interface and port before binding the
  global app or starting the server; helper waits, screenshot retries,
  session interfaces and exec code are checked before work.
- Broad desktop verification also exposed stale Qt signal callbacks touching
  deleted busy/status widgets after window teardown. Busy/status/tab-hover
  paths now check `shiboken6.isValid`, and the delayed status-style restore
  uses the label as the `QTimer` context so Qt drops it after teardown.
- Focused new regressions cover every surface. Broader serial checks are
  green: full `tst_loader.py`, `tst_edits.py`, `tst_geometry.py`,
  `tst_volume.py`, `tst_volume_io.py`, `tst_probe.py`, `tst_analysis.py`,
  `tst_mcp_tools.py`, `tst_mcp_server.py`, `tst_api.py`, `tst_cctbx_io.py`,
  `tst_ligands.py`, `tst_volume_demos.py`, `tst_appcore.py`,
  `tst_desktop_appearance.py`, `tst_desktop_registry.py`,
  `tst_desktop_tutorials.py`, `tst_desktop_interaction.py`,
  `tst_desktop_tables.py`, `tst_live_attributes.py`, `tst_live_frames.py`,
  `tst_live_maps.py`, `tst_live_overlays.py`, `tst_live_selection.py`,
  `tst_live_volumes.py`, `tst_localres_ui.py`, `tst_webapp.py`,
  `tst_mvs.py`, `tst_validation.py`, and `tst_validation_events.py`.
  `py_compile` and `git diff --check` are clean.

## Round-19 status (serving, fetch, BinaryCIF, collaborators, builders, console)

| Spec | Status |
|---|---|
| x01 web-serving-boundaries | DONE — encoded demo/static traversal and malformed endpoints rejected before dirs/files/threads, `971de48` |
| x02 fetch-download-boundaries | DONE — entities, accessions, mirror, workdir, flags, callbacks and metadata args validate before probes/downloads, `971de48` |
| x03 binary-cif-boundaries | DONE — BinaryCIF/AtomArrays schema, length, bool, finite-value and row-count integrity enforced before bytes, `971de48` |
| x04 analysis-collaborator-boundaries | DONE — hydrogen/q-score/minimize collaborators preflight models, maps, controls and callbacks before tempdirs/cctbx work, `971de48` |
| x05 scene-builder-boundaries | DONE — component mappings, selectors, representations, colors and palette controls validate before MVSJ output, `971de48` |
| x06 demo-console-boundaries | DONE — demo/player names, timing, base frames, kernel namespaces, code and timeouts validate before playback/kernel work, `971de48` |

## x-series verification and fixes

- x01 found encoded `/api/volume-demo/..%2F...` requests creating directories
  before the demo name was rejected, `/build/../...` paths escaping the
  frontend root, and malformed frontend/WebSocket/host/port values starting
  or partially binding servers. Routes now split query text, validate demo
  names before `mkdir`, constrain resolved frontend files to their root, and
  validate serving endpoints and teardown callables before sockets/threads.
- x02 found blank/integral accessions coerced into invalid filenames,
  malformed entity collections accepted, truthy reuse flags and bad log or
  progress callbacks discovered only after directory/download work, and
  metadata helpers leaking raw errors. `fetch_entry` now normalizes entity
  lists, strict booleans, callbacks, mirrors, PDB/EMDB accessions and work
  directories before metadata probes or `mkdir`; public helpers validate
  entity names, byte counts, accessions and timeouts.
- x03 found bool type codes aliasing real codes, strings becoming rows,
  multidimensional/NaN/out-of-range arrays, mismatched row counts, malformed
  documents, scalar-string atom columns and short optional `AtomArrays`
  columns. BinaryCIF now validates schema names, type codes, finite
  one-dimensional values, decoded row counts, duplicate columns and document
  shape; `AtomArrays` checks text/numeric/optional column integrity and
  secondary-structure rows before encoding.
- x04 found tempfiles/cctbx work reachable before collaborator validation.
  `add_hydrogens` validates the model serializer, flip flag and DataManager
  interface before its temporary directory; `per_atom_qscore` validates the
  manager, probe count, tolerance and shell radii before `deep_copy`;
  minimization validates callbacks, strides, iterations, model methods and
  the `flex.double` map before restraint work.
- x05 found unknown component keys ignored, malformed selectors,
  representations and colors reaching MVSJ, and palette counts/seeds
  coerced. `create_view` preflights every component against the installed
  MolViewSpec types before builder creation; palette loading filters invalid
  colors and counts/seeds are strict integers.
- x06 found bad demo bases/FPS/durations/callbacks, malformed `run_demo`
  names and endpoint values, and console namespace/kernel/code/timeout
  arguments reaching sessions, servers, clients or execution locks. Demo and
  console constructors now validate before playback, endpoint binding,
  kernel allocation, client creation, or request dispatch.
- The broad q-score run exposed stale background callbacks racing model
  unload in Q-score, map-model CC, and hotspot apply paths. Those internal
  callbacks now use `missing_ok=True`, matching the established distinction
  between legitimate stale GUI work and public stale-id errors.
- Focused new regressions cover every surface. Serial checks are green:
  full `tst_appserver.py`, `tst_webapp.py`, `tst_fetch.py`, `tst_bcif.py`,
  `tst_data.py`, `tst_hydrogens.py`, `tst_qscore.py`, `tst_minimize.py`,
  `tst_api.py`, `tst_palettes.py`, `tst_demos.py`, `tst_console.py`,
  `tst_mvs.py`, `tst_volume_demos.py`, `tst_cctbx_io.py`, `tst_volume.py`,
  `tst_volume_io.py`, `tst_live_frames.py`, `tst_live_attributes.py`,
  `tst_live_maps.py`, `tst_live_volumes.py`, `tst_appcore.py`,
  `tst_hotspots.py`, `tst_hotspots_gui.py`, `tst_desktop_registry.py`,
  `tst_analysis.py`, `tst_api_guide.py`, `tst_mcp_server.py`,
  `tst_mcp_tools.py`, and `tst_gui_fuzz.py`. `py_compile` and
  `git diff --check` are clean.

## Round-20 status (CLI, demos, guide, GPU, viewport, desktop helpers)

|| Spec | Status |
|---|---|
|| y01 cli-entrypoint-boundaries | DONE — malformed counts, rates, shapes, paths and endpoints fail before sessions, files, servers or browser startup, `055c2c5` |
|| y02 volume-demo-boundaries | DONE — malformed names, shapes, voxel sizes, write/view kwargs, endpoints and periods fail before grids, files or server threads, `055c2c5` |
|| y03 api-guide-boundaries | DONE — malformed classes/categories/rows/titles/filters are typed errors and guide HTML is escaped, `055c2c5` |
|| y04 gpu-process-boundaries | DONE — malformed modes, callbacks, caches, finder/spawn hooks and timeouts fail before environment, cache or process side effects, `055c2c5` |
|| y05 headless-viewport-boundaries | DONE — malformed dimensions, timeouts and URLs fail before worker startup or navigation; bad loads cannot poison the queue, `055c2c5` |
|| y06 desktop-helper-boundaries | DONE — icon names/colors, slider values, index runs/filters, callbacks, labels and file-manager paths validate before traversal/subprocess/GUI work, `055c2c5` |

## y-series verification and fixes

- y01 found CLI paths and endpoint options reaching file output, generated
  sessions or headless-browser fallback before validation. `__main__` now
  preflights output paths, endpoints, atom counts, frame rates, volume-demo
  shapes and voxel sizes; `run_core` validates its endpoint and MCP port
  before `try_browser_viewport` can start a browser worker.
- y02 found non-string demo names producing raw lookup errors, malformed
  shapes reaching NumPy grid allocation, bad MRC/MVSJ paths discovered after
  generation, unknown view/write keys, and malformed timing/endpoints able to
  start servers. Demo grids now validate names and three positive integral
  dimensions; `create_volume_demo` validates both output paths, voxel
  spacing, write kwargs, per-volume view kwargs, colors/geometry via `Volume`
  and all write options before any map is written; live/static server
  entries validate endpoints, periods and flags first.
- y03 found raw `AttributeError`/`TypeError` for malformed guide objects and
  unescaped title/category/signature/doc text in `_repr_html_`. Categories,
  group rows and filter text now have a strict schema; rendered HTML escapes
  all generated content while text output remains unchanged.
- y04 found mode integers reaching `.strip()`, non-callable log/restart hooks
  discovered after state/environment mutation, cache writes reachable before
  callback validation, and negative/bool/non-finite Xvfb timeouts accepted.
  GPU mode, callbacks, Xvfb finder return values, spawn results and readiness
  timeouts now validate transactionally before flags, retry state, cache
  writes, environment changes or process spawns.
- y05 found `BrowserViewport.load(None)` enqueueing a value that killed the
  worker during `page.goto`, and constructor values launching a browser
  before validation. Width/height/timeout and URL syntax/scheme now validate
  before thread startup or enqueue. The desktop suite exposed that
  `about:blank` is a legitimate navigation, so the URL grammar permits
  `http`, `https`, well-formed local `file` URLs, and `about:blank`.
- y06 found icon names traversing paths, arbitrary/invalid icon colors and
  sizes, NaN/string/bool slider values, `_runs` truncating bools/floats,
  table filters accepting bad index sequences, helper functions indexing
  malformed atoms, file-manager reveal spawning on garbage/missing paths,
  and constructors/callback factories accepting non-callables. Helpers now
  validate names, Qt colors, sizes, finite unit values, strict indices,
  sessions, callbacks, dock/tree objects and existing files before any
  filesystem read, subprocess, widget creation or callback registration.
- The broader concurrency run exposed one real stale-callback edge: a queued
  tug can legitimately arrive after its model was removed. `_serve_tug` now
  resolves its model with `missing_ok=True`, preserving the public stale-id
  error while making the internal callback a deliberate no-op.
- Focused new regressions cover every surface. Serial checks are green:
  `tst_main.py`, `tst_browser.py`, `tst_api_guide.py`, `tst_gpu.py`,
  `tst_volume_demos.py`, `tst_appcore.py`, `tst_desktop_tables.py`,
  `tst_desktop_appearance.py`, `tst_desktop_registry.py`,
  `tst_desktop_interaction.py`, `tst_desktop_tutorials.py`,
  `tst_gui_fuzz.py`, `tst_gui_concurrency.py`, and `tst_tug_gui.py`.
  `py_compile` and `git diff --check` are clean.

## Round-21 status (scene URLs, fields, tug, rollups, tutorials, views)

|| Spec | Status |
||---|---|
|| z01 scene-url-boundaries | DONE — standalone scene builders require absolute http(s) URLs before MVS state, `0b75296` |
|| z02 hotspot-field-boundaries | DONE — palettes, component arrays, norms, models, grids, encodings and residue rows validate before allocation/output, `0b75296` |
|| z03 tug-zone-boundaries | DONE — atom/mode/radius/selection/map/step/target/callback inputs validate before restraints or coordinates, `0b75296` |
|| z04 validation-rollup-boundaries | DONE — event, atom-count, metric, transform, fill, index and report arguments validate before arrays/aggregation, `0b75296` |
|| z05 tutorial-schema-boundaries | DONE — tutorial titles, steps, callbacks and bundled-sample loaders validate before coach or file work, `0b75296` |
|| z06 viewstate-payload-boundaries | DONE — nested saved-view objects, paths, markers, flags, camera and index runs validate before restore/allocation, `0b75296` |

## z-series verification and fixes

- z01 found bare strings and non-http(s) values accepted as scene URLs.
  `create_view`/`create_example_view` now require absolute http(s) URLs while
  preserving the placeholder URLs used by existing tests.
- z02 found NaN/zero norms, ragged or non-finite component arrays, malformed
  spacing/sigma/floor/origin/cut/cap/step counts, bad model interfaces,
  mismatched hotspot values, invalid limits and reducers producing non-finite
  values. Hotspot helpers now validate scalar/type/shape/length/finiteness
  first; `hotspot_palette` still treats missing/non-hex background values as
  the established fallback, while malformed hex colors fail.
- z03 found bool/float atom indices, unknown modes, malformed radius/flank,
  malformed selections, bool/zero steps, non-positive sigmas, negative map
  weight, malformed targets and malformed map grids accepted or failing late.
  `Tug` now validates the whole zone before restraint work and refreshes the
  model sites after restraint construction because cctbx can replace the site
  object. Standalone ligand dragging remains supported.
- z04 found bool/float atom counts, non-callable transforms/predicates,
  malformed metrics/fills, truthy flags, stale event indices, malformed
  sampled fields/sites, negative tolerances and bool limits accepted. Rollups
  now validate events and report inputs before arrays or index operations;
  continuous map-fit fields retain `fill=np.nan`.
- z05 found empty/non-string tutorial fields, malformed step lists, bad
  callbacks/loaders and fake desktop loaders accepted. `Step`, `Tutorial` and
  bundled/fetch loaders now validate before coach or file work.
- z06 found unknown object kinds, malformed source mappings, traversal through
  backslash or `..` data paths, truthy flags, malformed markers/background/
  camera/bundle fields and unbounded or non-integral index runs accepted.
  Nested validation now runs before scene teardown, and representation index
  decoding is bounded by the restored model's atom count. A broad desktop run
  caught that saved model colors can be Mol* themes or computed per-atom names
  (`bfactor`, `occupancy`, `qscore`, `mapcc`, `hotspot`); those remain valid
  for model `color`, while volume and literal colors still use the strict
  color grammar.
- Focused regressions cover every surface. Serial checks are green:
  `tst_api.py`, `tst_appcore.py`, `tst_hotspots.py`, `tst_tug.py`,
  `tst_validation_events.py`, `tst_desktop_interaction.py`,
  `tst_desktop_appearance.py`, `tst_desktop_registry.py`,
  `tst_desktop_tables.py`, `tst_desktop_tutorials.py`,
  `tst_live_attributes.py`, `tst_live_overlays.py`, `tst_tug_gui.py`,
  `tst_hotspots_gui.py`, `tst_gui_concurrency.py`, and `tst_gui_fuzz.py`.
  `compileall` and `git diff --check` are clean.

## Round-22 status (standalone hotspot pipeline)

|| Spec | Status |
||---|---|
||| aa01 hotspot-event-boundaries | DONE — paths, model interfaces, metrics, flags, collectors and probe rows validate before parsing/extraction, `e1c6d9a` |
||| aa02 concern-calibration-boundaries | DONE — anchors, floors, scores, metadata, Q-score records and rollup inputs validate before calibrated events, `e1c6d9a` |
||| aa03 field-grid-boundaries | DONE — events, footprints, spacing/sigma/padding, samples, shapes and output paths validate before allocation/FFT/file I/O, `e1c6d9a` |
||| aa04 density-field-boundaries | DONE — radii, sites, shapes, grid events and weights validate before kernels/grids/convolution, `e1c6d9a` |
||| aa05 percentile-display-boundaries | DONE — concern arrays, masks and gates are strict; percentiles still never determine visibility, `e1c6d9a` |
||| aa06 map-pipeline-boundaries | DONE — combine modes, norm, mappings, Q-score rows, output dirs/collectors, maps, sites and local-CC inputs validate before model extraction or writes, `e1c6d9a` |

## aa-series verification and fixes

- aa01 found path values reaching `.endswith`, missing files discovered only
  by cctbx I/O, malformed model objects reaching raw hierarchy errors,
  mapping/string/empty metrics accepted, non-bool `use_hydrogens` triggering
  the hydrogen path, non-mapping `extras_out`, and reused probe rows reaching
  the clash extractor. `Event` is now a validated record; model paths,
  hierarchy interfaces, metric names, strict flags, mutable collectors and
  `flat_results` row mappings are checked before `.gz` staging,
  reduce2/probe2, or shared extraction.
- aa02 found string/bool/NaN calibration values, bad log floors, missing or
  malformed metric metadata, malformed omega fields, mismatched Q-score
  columns, non-mapping rows and nonfinite expected values. Calibration now
  validates finite anchors/values and required event metadata before
  constructing calibrated events. Q-score rows still skip NaN values, the
  established representation for unevaluated atoms.
- aa03 found malformed/empty events and footprints reaching NumPy, bool or
  non-positive spacing/sigma, negative/NaN padding, malformed sample vectors,
  raw empty-footprint minima, and `write_ccp4` coercing paths (a probe
  accidentally created a file named `3`). Field records now validate finite
  3-D data and affine metadata; grid dimensions are bounded before
  allocation, and output paths validate parent/directory state before cctbx
  map writes.
- aa04 found invalid radii/spacings reaching kernel allocation, malformed
  events and `grid_events`, bad weight callables/results, NaN/ragged sites,
  invalid origins and zero/huge shapes reaching grids. Density inputs and all
  event weights now normalize before grid allocation or FFT convolution, and
  sites/shapes are strict finite `(N, 3)` / positive triples.
- aa05 found scalar/ragged/NaN concern arrays, string/bool/negative gates,
  and numeric masks coerced to booleans. The percentile surface now requires
  a finite nonempty 3-D concern grid, a `[0, 1]` gate and a boolean mask of
  the same shape; `determines_visibility` remains `False`.
- aa06 found malformed array/family mappings and invalid `combine`/`p`
  reaching field computation, empty or malformed field mappings, generation
  writing before validating output collectors/directories, malformed
  Q-score JSON reaching model extraction, local-CC resolution/map/mask/site
  coercion, and local-CC output helpers writing after late path errors.
  Composition and map pipelines now preflight mappings, modes, paths,
  directories, collectors, resolutions, map grids, unit cells, sites and
  payload shapes before extraction, convolutions, output-directory creation,
  or file writes.
- The standalone corpus run exposed one compatibility requirement: subset
  metric fields must resample onto the shared `grid_events` grid, so source
  and target shapes intentionally differ. `_sample_on` validates Field types
  without requiring matching shapes.
- Focused regressions live in `hotspots/regression/tst_boundaries.py`.
  Serial checks are green: `tst_boundaries.py`, `tst_field.py`,
  `tst_validation_events.py`, `tst_hotspots.py`, `tst_hotspots_gui.py`,
  `tst_hotspots_standalone.py`, and `scripts/figfuzz/specs.py`.
  `py_compile` and `git diff --check` are clean.

## Round-23 status (standalone hotspot utilities and corpus harnesses)

||| Spec | Status |
|||---|---|
|||| ab01 corpus-runner-boundaries | DONE — sources, fields, models, numeric controls, shards, reports and output dirs validate before allocation/files, `40753e6` |
|||| ab02 calibration-swamping-boundaries | DONE — verbosity and grid controls validate before model loading/extraction, `40753e6` |
|||| ab03 channel-analysis-boundaries | DONE — fields/events/model args validate before sampling or extraction; stale hierarchy call fixed, `40753e6` |
|||| ab04 planted-analysis-boundaries | DONE — corpus roots, site JSON, residue/order/atom mappings and AUROC inputs validate before field work, `40753e6` |
|||| ab05 consistency-boundaries | DONE — hierarchy interface validates first; stale `_residue_atom_map` import replaced by shared extraction, `40753e6` |
|||| ab06 figure-data-boundaries | DONE — PDB IDs, ID lists, field/mask/event shapes, run controls and CLI options validate before waits/loads/output, `40753e6` |

## ab-series verification and fixes

- ab01 found nonexistent corpus sources silently producing empty runs, raw
  path/model/field errors, invalid spacing/flags/hot thresholds and malformed
  shards reaching output state. `run_corpus` now normalizes paths, Field and
  Event inputs, model interfaces, finite controls, shard pairs and output
  directories before directory creation or per-model generation.
- ab02 found truthy verbosity and invalid spacing/sigma reaching the model
  load. `check` requires a bool and `swamping` validates grid controls before
  loading or extracting.
- ab03 found raw field/event type errors and a stale caller that passed a
  hierarchy into `extract_all(model)`. `analyze_channels` now validates Field
  objects, Event records, input paths and grid controls, then passes the real
  model through extraction; an empty CLI call now reports usage.
- ab04 found raw hierarchy/mapping errors, strings iterated as residue keys,
  malformed corpus roots and site JSON reaching field computation, and an
  unavailable sklearn dependency making the script unimportable. The analysis
  now validates hierarchy/residue/order/atom mappings and all planted inputs
  before baseline fields; AUROC is implemented locally with deterministic
  midranks for ties.
- ab05 found `check_consistency` still importing the removed
  `_residue_atom_map`, so it could not start at all. It now validates the
  hierarchy interface and compares shared extractor outliers against the local
  Event adapters directly.
- ab06 found PDB IDs traversing `MIRROR` (`../x`, `a/b`, empty strings), raw
  path/site/field errors, truthiness and NaN controls reaching memory waits or
  model loads, malformed event indices, and CLI numeric options creating
  output directories before rejection. `figure_data` now validates canonical
  four-character IDs, list files, Field/mask/site/event shapes, strict bools,
  finite controls, metric sets, shards and output dirs before waits, loads,
  null placement or result files.
- `field.py` had the same stale direct-entrypoint hierarchy call; it now loads
  the model and passes that model to `extract_all`.
- Focused regressions live in `hotspots/regression/tst_boundaries.py`.
  Serial checks are green: `tst_boundaries.py`, `tst_field.py`,
  `tst_validation_events.py`, `tst_hotspots.py`,
  `tst_hotspots_standalone.py`, and the figfuzz spec corpus render.
  `py_compile` and `git diff --check` are clean.

## Round-24 status (remaining corpus utilities)

||| Spec | Status |
|||---|---|
|||| ac01 outlier-neighborhood-boundaries | DONE — hierarchy, residue maps, centers, exclusions, offsets, seeds and clash flags validate before probe/model work, `5ef7942` |
|||| ac02 channel-survey-boundaries | DONE — canonical IDs, Event metadata, report dirs, shards and output dirs validate before model/output work, `5ef7942` |
|||| ac03 clustering-boundaries | DONE — point/group/atom arrays, generator and seed interfaces validate before KD trees, null trials or model loads, `5ef7942` |
|||| ac04 novel-region-boundaries | DONE — Field/mask shapes and run controls validate before timeout, memory wait, model load or field builds, `5ef7942` |
|||| ac05 coincidence-boundaries | DONE — concerns, separations, sigma, sample counts, thresholds and ID lists validate before scans/model loads, `5ef7942` |
|||| ac06 sample-draw-boundaries | DONE — population/count/seed/output/metadata paths validate before sampling or writes; metadata can no longer overwrite a no-extension sample, `5ef7942` |

## ac-series verification and fixes

- ac01 found raw hierarchy/mapping errors, malformed residue keys or
  exclusions reaching profile construction, and malformed `run_one` controls
  being recorded as model failures. Residue keys, concern maps, CA maps,
  centers, exclusions, offsets, RNG seeds and the clash flag now validate
  first; `_clash_by_residue` checks model and CA interfaces before reduce2 or
  probe2 work.
- ac02 found `model_path("../x")` traversing `MIRROR`, arbitrary event objects
  reaching `residue_key`, malformed residues being tuple-coerced, and report
  or run arguments reaching output state. Survey IDs, Event metadata, report
  roots, shards and output directories now validate first and CLI failures
  become parser errors.
- ac03 found ragged/non-finite event sites reaching `cKDTree`, group length
  mismatches, empty null atom sets, non-generator RNG objects and malformed
  IDs/seeds. Point arrays, family labels, null atoms and generators now
  validate before nearest-neighbor or null work.
- ac04 found arbitrary fields/masks reaching `_masked`, malformed IDs and
  NaN/zero run controls reaching timeout/memory/model work. Masked fields
  require a real Field and a shape-matching bool mask; spacing, sigma,
  radius, seed and both thresholds validate before `_arm_timeout`.
- ac05 found nonnumeric concerns, negative separations, zero sigma, tiny
  sample counts, invalid radii bounds and traversing IDs. Pair math and the
  collector now reject malformed controls/IDs before numeric scans or model
  loads.
- ac06 found raw path/checksum errors, negative counts, invalid population
  rows, missing output parents and the real `out.replace(".txt", ".json")`
  bug: a no-extension sample was overwritten by its metadata. The sampler now
  validates all paths and inputs first, uses a local seeded RNG and derives a
  distinct metadata path.
- Focused regressions live in `hotspots/regression/tst_boundaries.py`.
  Serial checks are green: `tst_boundaries.py`, `tst_field.py`,
  `tst_validation_events.py`, `tst_hotspots.py`, `tst_hotspots_gui.py`,
  `tst_hotspots_standalone.py`, and `scripts/figfuzz/specs.py`.
  `py_compile` and `git diff --check` are clean.

## Round-25 status (corpus analysis utilities)

|||| Spec | Status |
||||---|---|
||||| ad01 accumulation-boundaries | DONE — subset events/grid events, spacing/sigma, combine mode, norm power, seeds, held-out fields, masks and extras validate before timeout/wait/model/null work, `cf6a2d0` |
||||| ad02 alpha-accumulation-boundaries | DONE — line integrals require real finite numeric arrays; IDs, grid controls, report roots, ID lists and shards validate before model/output work, `cf6a2d0` |
||||| ad03 packing-bias-boundaries | DONE — canonical IDs, spacing, density radius, report roots, ID lists and shards validate before model/density/output work, `cf6a2d0` |
||||| ad04 subthreshold-value-boundaries | DONE — binary fields require Field objects and shape-matching bool masks; IDs, grid controls, seeds, report roots and output dirs validate first, `cf6a2d0` |
||||| ad05 subthreshold-visibility-boundaries | DONE — concern/CA maps, residue keys, bands, centers, exclusions, sequence separation, IDs and seeds validate before profile/model work, `cf6a2d0` |
||||| ad06 synthetic-control-boundaries | DONE — CA maps must be nonempty and typed, RNGs real, IDs/seeds/list limits strict, and ID files validate before planted/model work, `cf6a2d0` |

## ad-series verification and fixes

- ad01 found arbitrary event iterables and grid-event inputs reaching metric
  grouping, non-positive spacing/sigma/p, unknown combine modes and malformed
  seeds before the model timeout. `_fields_from` now validates every input
  first. `_heldout_enrichment` also accepts only a Field, a shape-matching
  bool novel mask, a mapping extras payload and a strict seed; nonempty
  `shared_clash` is checked as shared validation events before the clash
  model hierarchy is touched, and malformed clash models/sites now fail as
  `ValueError` rather than raw hierarchy/NumPy errors.
- ad02 found numeric-looking strings, bools, complex/object arrays and NaN
  line integrals accepted or rejected only through raw conversion errors.
  `alpha_of` now requires an integral/unsigned/float dtype with finite
  values and a positive finite extinction factor. `run_one`, report roots,
  ID files, shards and output directories validate before model loading or
  output state.
- ad03 found traversal/short/non-string PDB IDs and non-positive spacing or
  density radius reaching model-path and field work. Report and run paths
  now validate input/output roots, shards and controls before globbing,
  directory creation or per-model results.
- ad04 found `_binary` accepting arbitrary field objects and numeric masks,
  and `run_one` reaching `_arm_timeout` before checking IDs, spacing, sigma
  or seeds. The binary mask must now be a bool array matching the Field;
  all run controls preflight first.
- ad05 found malformed concern and CA mappings, strings iterated as residue
  keys, invalid bands and malformed centers/exclusions reaching profile
  work. Fraction and neighborhood helpers now reuse the corpus residue-key,
  concern-map and CA-map validators; concern bands are bounded to `[0, 1]`,
  and negative or non-integral sequence separations fail.
- ad06 found arbitrary CA mappings/RNG objects reaching `plant`, empty maps
  returning a meaningless planted control, traversal IDs and truthy seeds
  reaching model work, and raw ID-file parsing in `main`. The planted
  control now validates maps, RNGs, IDs, seeds and the CLI limit before
  loading or planting.
- Focused regressions live in `hotspots/regression/tst_boundaries.py`.
  Serial checks are green: `tst_boundaries.py`, `tst_field.py`,
  `tst_validation_events.py`, `tst_hotspots.py`, `tst_hotspots_gui.py`,
  `tst_hotspots_standalone.py`, and the figfuzz spec corpus render (178
  specs, ending in ad01–ad06). `py_compile` and `git diff --check` are clean.

## Round-26 status (corpus reporting, repair and screening)

||||| Spec | Status |
|||||---|---|
|||||| ae01 figure-loader-boundaries | DONE — result roots, JSONL rows, IDs, statuses and output paths validate before figure loading or writes, `b878045` |
|||||| ae02 figure-reduction-boundaries | DONE — records, mappings, histograms, counts and finite metrics validate before aggregation or `figures.json`, `b878045` |
|||||| ae03 salvage-stream-boundaries | DONE — gzip inputs must be bytes; truncated members still recover without raw decoder errors, `b878045` |
|||||| ae04 salvage-driver-boundaries | DONE — corpus roots, sources and observation/result schemas validate before a staged atomic salvage write, `b878045` |
|||||| ae05 screen-worker-boundaries | DONE — canonical IDs validate before mirror paths or gzip model reads, `b878045` |
|||||| ae06 screen-driver-boundaries | DONE — population/output paths, IDs, limits, process counts and worker results validate before pools or writes, `b878045` |

## ae-series verification and fixes

- ae01/ae02 found `make_figures` accepting missing or file-valued result
  roots, malformed JSONL and arbitrary records until later aggregation or
  output work, plus coercive histogram/count fields and output paths checked
  only after loading. Result roots, JSON rows, canonical IDs, statuses,
  failure errors, atom/second counts, reason text, metric mappings,
  fractions, histograms and output paths now validate before reduction or
  file writes. An empty valid result directory still produces an empty
  report.
- ae03/ae04 found non-bytes gzip inputs reaching `find`, malformed or
  incomplete observation mappings copied into repair output, and the output
  file opened before any recoverable record or expected-result row was
  validated. `members` requires byte input; each observation now validates
  ID, metric, residue, native value, units, outlier flag, heavy count and
  finite sampled bounds. The driver scans all sources and result files
  first, then writes to a temporary gzip and atomically replaces
  `observations.salvaged.jsonl.gz`; truncated members still yield their
  recoverable chunks.
- ae05/ae06 found worker IDs able to traverse `MIRROR`, raw population file
  parsing, negative limits, zero process counts, identical or missing output
  parents, and malformed worker results discovered after output files were
  written. `model_path`/`classify` require canonical PDB IDs; the driver
  validates the three distinct paths, ID rows, limit and process count
  before `Pool`, then validates result count, mapping shape, IDs, boolean
  eligibility and rejection reasons before touching either output.
- Focused regressions live in `hotspots/regression/tst_boundaries.py`.
  Serial checks are green: `tst_boundaries.py`, `tst_field.py`,
  `tst_validation_events.py`, `tst_hotspots.py`, `tst_hotspots_gui.py`,
  `tst_hotspots_standalone.py`, and the figfuzz spec corpus render (184
  specs, ending in ae01–ae06). `py_compile` and `git diff --check` are clean.

## Qualitative figure campaign (post-exhaustive-pass)

A different oracle: 12 realistic figure intents (site-in-density, difference
evidence, B-factor rainbow, interface, local-res map, fitted ligand, measured
distances, conformers, surface, cover, residue frame, validation markup) driven
through real MCP by `build/figfuzz/drive_figs.py`, each judged from its PNG.
Three genuine sharp edges found and fixed in `33a6a38`:

- **fig1 — screenshot/apply race** (`frontend/src/live.ts`): wire screenshots
  rode the apply chain but latest-wins pumps (`volume_iso`, opacity) and
  viewer-build deferrals (`pendingControl`, `pendingDots`, `pendingMapBox`,
  `pendingHotspotVolume`, `pendingLocalres`) enqueue work the chain tail can't
  see, so captures raced the real draw — surfaces pre-iso-change, mid-lerp
  cameras, labels on a white void. Screenshots now answer off-chain after the
  tail stops growing, no pump/deferred work is outstanding, the camera tween
  ends, and a frame has rasterized (10 s bound).
- **fig2 — measure clobbers the ribbon** (`appcore.py`): `measure_selection`
  called `ensure_atoms_shown`, turning a cartoon model into all-atom sticks
  for one label. Now `_show_measure_anchors` layers ball-and-stick on just
  the touched residues (`measure-anchors` id, reused); `clear_measurements`
  removes it.
- **fig3 — constant open contour** (`volume_io.py`): `suggested_iso` was a
  fixed 1.5σ so a smooth map opened as an opaque ball hiding its contents.
  Now the level leaving ~5% of voxels above the contour — noise maps still
  land ~1.6σ, blob maps tighten until the core shows.

Verified live: every figure re-rendered post-fix shows applied state;
cartoon+measure shows ribbon preserved with residue anchors; tst_appcore,
tst_volume_io, tst_frontend_localres green; `tsc --noEmit` clean.

Residual qualitative notes (not defects): property colorings have no legend/
colorbar; `color_by('chain')` doesn't exist (`color='chain-id'` rep theme is
the path); staged blob maps are balls at any level — a real map would be
molecule-shaped; measurement labels are small at publication sizes.

## Qualitative campaign — expanded run (41 figure intents)

`drive_figs.py` grew from 12 to 41 realistic figure recipes covering volume
ops (box/slab/sphere/mask/two-maps/downsample), model clip spheres,
selection contexts, two-model scenes, conformers, viewstate round-trips,
restraint notations, markers, ligand fit, xray-demo maps, interactions,
validation markup, and kitchen-sink compositions. All 41 rendered through
the real MCP boundary; zero job errors. Three driver bugs fixed mid-run
(non-f-string braces reaching the kernel, `load_files` two-model group
honestly refused — `load_file`×2 is the API, `model_edits` returns
`i_seqs` not `atoms`).

New findings — one real legibility defect, mostly honest-but-rough:

- **qc1 — measurement label crowding (real, FIXED `50545cd`).**
  Screen-space measure labels don't shrink or avoid collisions: six
  distances in a pocket merge into an unreadable smear (`pocket-labels`),
  and an angle+dihedral pair stacks its labels into one blob
  (`angle-dihedral`). Fixed by cycling Mol*'s `attachment` compass per
  measurement with a `tether` leader back to the anchor — verified live:
  3 fanned labels render cleanly and single labels sit off the rod.
  Along the way: `getImageDataUri()` is now deadline-raced (it could
  wedge past the settle bound — the intermittent "viewport did not
  answer" flakes), and `addMeasurement` warns when a measurement builds
  no representation. Remaining minor issues logged to
  `scripts/figfuzz/MINOR_ISSUES.md` (untracked).
- **qc2 — rods inside spacefill.** Measuring *to* a spacefilled atom buries
  the rod and label inside the ion's own VdW sphere (`measurements`). The
  geometry is honest; the figure is empty. An anchor-aware rep or rod-on-top
  render would fix it.
- **qc3 — opaque default surface still swallows the model** in every
  map+model figure (`mapcc-model`, `qscore-map`, `map-mask-model`,
  `difference-evidence`, `localres`, `site-density` before mesh). Mostly
  staging artifact on shell-blob maps, but consistent friction: every
  map-context figure needs discovering mesh/opacity first.
- **Silent-path worry (not proven):** `set_model_interactions` swallows
  exceptions (`except: pass`), so "no overlay drawn" is indistinguishable
  from "no contacts found" (`interactions-overlay`); `validation` drew no
  markup — probably no outliers on the curated site, unverifiable either way.
- **map-box face shards:** boxing a region that's ~99% above contour draws
  the carve's open boundary faces as dark flat polygons. Honest open-face
  rendering; on real density the contour would carve through.
- **Volume clip sphere NOT a defect:** a 6–10 Å point sphere around a blob
  center showed nothing — the blob's 2.2σ contour is a thin rim *shell*, so
  a center sphere never intersects it (r=30 and r=5000 show the ball). Same
  for the slab annulus. Shell-staging artifact.

Verified good (publication-grade): black-slide, surface-transparent,
hydrophobicity-surface, bfactor-rainbow, occupancy-rainbow,
secondary-structure, spacefill-whole, xray-demo-maps, interface-real
(1tec two-chain sticks interface), diff-mesh-styled, restraint-notations
(green restraint highlight + 2.10 Å label), two-models, model/selection
clip spheres, viewstate round-trip, ligand-fit.

## To resume

1. Qualitative campaign complete through `33a6a38` on
   `figfuzz-boundary-hardening`. Earlier: exhaustive pass found bb01 (stale
   cctbx_io validators → whitespace view paths) and bb02 (concurrent
   ligand-fit `os.chdir` race) in `46e4954`. The clean-round criterion has
   again been interrupted by real findings — continue probing if asked.
2. `python -m pxviewer desktop --port 9753 --mcp-port 8753` launches a fuzz
   app; launch detached so Devin restarts don't kill it. Check port 8753 first
   (`lsof -i :8753`) and keep runs serial because of the earlier OOM.
3. Env python: `/opt/homebrew/Caskroom/miniforge/base/envs/pxviewer/bin/python`;
   frontend build: `cd frontend && PATH=<env>/bin:$PATH npm run build`.
4. `build/` output is gitignored; this RESUME.md is intentionally untracked.

## Qualitative campaign — batch 4 (analysis-visual seams)

22 figure intents added to `drive_figs.py` covering hotspots fields
(cloud/contour), probe-dot channels, structure-type hiding, hide/show
selected, focus surroundings, label/marker primitives, domain highlight,
mutation-site, rsr/ligand demos, orient_camera, superposed models,
map-shift, masked demo density, fetch_and_load (network works),
view-radius, validation on 1tec. All produced frames; findings logged to
`MINOR_ISSUES.md` under "Defects (batch-4 campaign)" and "Usability /
discoverability".

Headline defects: giant `add_label` text; `add_representation(on=subset,
type='cartoon')` silently draws nothing; cartoon on non-polymer content
silently draws nothing; `focus(frame=True)` on a single atom over-zooms.
Probe channels verified distinct (clashes vs contacts). Driver fixes:
`status()` is an MCP tool not a kernel global (use `app._models`/
`app._volumes`/`app._reflections`); `load_xray_demo` needs
`make_maps(rid, mid)` before volumes exist; blob staging needs `shape`.

## Qualitative campaign — batch 5 (elaborate compositions)

32 figure intents driven live: tug simulation (`_on_tug`), live difference
maps, staged half-map local-resolution coloring, conformer switching on
staged multiconfs, two-maps-on-one-model, clip-sphere/box stacks, view-
following volume spheres, camera save/restore, marker+measure annotation
stacks, nine-measure fan-out, picked-atom/focus-surroundings, minimize-
into-density pullback, validation on shake-1.2, residue walking, real-
data q-score/map-CC/hotspots, water-only hiding, occupancy ramps,
interface dots/lines on 1tec, perf-prefs poster render.

Defects fixed after batch 5 (this commit):
- `color_by(type=None)` clobbered the drawing style — now inherits the
  base rep's type (cartoon stays cartoon under `color_by('chain')`).
- `make_maps` opened its primary map unmasked — `2mFo-DFc` now opens
  masked at 4 Å; `mFo-DFc` stays full-cell on purpose.

Driver lessons: `post=` takes a mapping; clip slabs are normalized 0..1
on model AND volume (both `_check_clip_slab`); `set_volume_box` needs
center+radius; `Selection.indices` is a list (no `.size`/`.iselection()`);
`camera_state()` can legitimately return None or `transitioning: True`
mid-flight; type-hide labels are per-model (`'ion'`, not `'hetero'`).

Verified-honest notes: 1ubq fills its own unit cell (31×34×38 Å extent
in a 51×43×29 Å cell) so a 4 Å mask still looks like a slab there;
`focus_residue`+`step_next` verified landing ~9 Å on the residue (the
wide first frame was a mid-flight capture); pushed-coordinates +
`reset_view` race is suspected-not-confirmed.

## Qualitative campaign — batch 6 (the untouched seams)

81 figure intents driven live across APIs batch 5 never reached: restraint
edits (author/remove/save/load/notation), ligand fitting (geostd ATP,
SMILES BNZ, marker placement, export), model+map pairing with shift
detection, group/model/volume/reflections removal, visibility toggles,
model write+reload round-trip, tug scopes (residues/sphere/diagnostics/
into-density/update-maps), minimize + stop_minimization, localres controls
(toggle/domain/fit/downsample), custom attribute text/set + color_by,
value domains, zoom/view-radius/model-sphere modes, session clip-radius,
select_object/highlight_atoms/focus_atoms/toggle_residue/focus_residue
context/advance_residue end-stop, measure angle/dihedral/clear, session
primitives stack, explicit + computed interactions, type hiding,
persisted default rep + hidden-type defaults, negative-contour
style/opacity/iso/visible, volume opacity/iso/box-carve, hotspot
threshold/metric/cloud-quality, all volume + model demos, real-space
difference on the map-model pair, per-validator marker toggles,
perf capture, conformer restore, session.diff, appearance readbacks.

Defects fixed after batch 6 (these commits):
- `add_edit_from_selection` returned `{kind, summary}` but
  `show_restraint_notations` takes `(kind, i_seqs)` — the authored atoms
  were in scope but not returned, forcing a `model_edits` re-query.
  The return now carries `i_seqs`, matching `model_edits` entries.
- `job_state().busy` reported idle while a worker's marshalled
  `add_on_main` was still queued on the GUI thread — `busy` cleared at
  `work()`'s return, so a client could read state before the job's effect
  landed. All 20 `run_on_main.emit` sites now go through `_post_main`,
  which counts queued-but-unrun callbacks; `job_state()` reports the
  window as `pending` (and MCP `status` forwards it).

Driver lessons: `load_files` groups its inputs — two models in one call
is rejected ("a group can contain at most one model"), use separate
`load_file` calls for multiple models; `job_state().busy` clears when a
job's `work()` returns but a marshalled `add_on_main` may not have landed
the new object yet — poll `len(app._models)` (or the object's own list)
for new-object arrivals, not `busy`; `model_structure_types` labels are
per-model ('Ion'/'Water'/'Protein' — 1tec carries no nucleic acid);
`_on_tug` scopes work: residues-flank-0 isolates the drag to one residue,
sphere-radius-4 a tight neighborhood; `session.diff()` reports
`coordinate drift: max |delta| = …` between set and push.

Verified-honest notes: `b6-prim-stack` failed capture three times —
manual probe of the identical ops + focus + screenshot succeeded, so it
is the recurring dead-viewport flake, not content. Mol*'s computed
interaction overlay draws coordination dashes but not the metal atom —
the spokes converge on an empty point on the Zn site. Opaque negative
surfaces bury their own lobes (the controls route; the composition is
just unreadable). Geometry-only minimize on a ±1 Å-shaken full protein
exceeds 120 s — scale the fixture, not the patience.

## Qualitative campaign — batch 7 (hostility, physics, the last knobs)

67 figure intents across five themes: the rejection gallery (24
deliberately-invalid calls), restraint physics (authored edits that
change what minimization does), degenerate data (constant/NaN/negative/
bimodal attributes, zero-width domains), the last knobs (point spheres,
tug-disabled drags, marker lifecycle, partial push, step_next, reapply,
conformer lists, duplicate loads, active-model switching, mmm inspect,
map-only scenes, empty status, remove-all-reload), and dense
compositions (tug-then-diff, fit-then-map, kitchen-sink, poster-dark,
walk-water, three-model, attr-surface).

Verified physics: the authored Zn–NE2 bond (σ 0.02) pulled a +4 Å tug
back to exactly 2.10 Å — its target — vs 2.30 Å for inferred restraints
alone. Authored edits are physics, not decoration.

Deepest finding: the edits lifecycle rebuilds geometry restraints at
*current* coordinates — add/remove/load/clear all end in
build_restraints(force=True) — so a bond inferred at load (Zn–NE2 at
2.1 Å) is lost forever if the pair is displaced when the rebuild runs
(author+remove while tugged left the pair unbonded; the same minimize
that pulled the control back to 2.30 let the edited model drift to
4.32). cctbx semantics; the app may want to snapshot the load-time
restraint set.

Seam gaps logged: session `color_by` doesn't populate
`entry["attribute"]`/`["color"]`, so the pane's value-domain controls
silently no-op on session-driven colorings; `_on_tug` bypasses
`set_tug_enabled` (the flag arms the viewer gesture, not the API);
`set_work_dir` persists via QSettings and accepts nonexistent paths —
figure specs that call it must save/restore or poison later apps.

Rejection gallery: all 24 invalid calls errored informatively and left
the scene intact — the API's honesty surface holds end to end.

Driver lessons: `run_validation` takes `keys`, not `mid` (validate the
active model); `update_maps` needs `make_maps` first on demo
reflections (they arrive unphased); `set_model_value_domain` early-
returns until a *pane-path* value coloring is active and only warns
(never raises) on zero-width domains; `add_label` anchors to atom
indices, not xyz (`place_marker` is the free-position primitive);
multiconf staging needs `alt_residues <= source residue count`; zn_site
resids are all 1-2 across chains A/B/C/S (no resseq 10/14); demo
reflections arrive unphased.

## Batch 8 (64 figures) — commit 00cce89

Two real frontend defects fixed, one driver race fixed:

1. Streamed-coordinate glide vs scene bounds: pushed frames ease over
   seconds (SMOOTH_TAU_S); reset-view/focus measured bounding spheres
   mid-glide. snapToTargets() lands targets+commits before bounds reads;
   liveViewers registry snaps ALL model viewers on reset-view.
2. Per-connection apply chains vs page-global state tree: multi-model
   scenes interleaved updates → 'Node not present in the tree'.
   applyChain is module-scope/shared now; chain failures log label+stack.
3. Driver: MCP serves before Mol* page connects → wait_viewer() polls
   ping().alive before driving; shot() retries once. The two label figs
   that failed 4x now pass deterministically.

Verified: multi-map independent color/iso/style/opacity per volume,
nested contour ladders, negative-only contours, type-hide semantics,
FOV in radians (validated), camera extremes (tele/wide/tunnel/
inside-out), multiconf altloc pairs, map position offsets, dual-paint
duplicates, measure-per-model readbacks.

Frontend harness (tst_frontend_localres) green; tsc clean; build/index.js
rebuilt (gitignored). Spec bugs fixed: fov degrees→radians ×3,
alt_residues>1 on zn_site ×2 (it counts unique non-water resseqs).

Third defect: color_by dropped rep opacity/params when inferring type —
surface(0.35) + color_by('chain') went opaque (b8-under-glass). Fixed
92a06af: opacity/params carry from the base rep on theme + scalar paths.
b8-under-glass now shows sticks through translucent surface shells.

## Batch 9 (66 figures — lifecycle, storms, readbacks)

All 66 driven through MCP; three defects fixed (commit f4ea576):

- within()/residues_within radii past the structure's bounding
  diagonal clamped — unclamped, cctbx enumerated symmetry mates across
  the literal radius (within(1000) = minutes, ~10 GB, GIL-starved GUI).
  Clamp is answer-identical by construction.
- model_appearance reports 'visible' (matched volume_appearance).
- AppCore.camera_state(timeout=...) passes through — the 5 s default
  expired inside every load's page-rebuild window, so sync readbacks
  there could only fail. Outbox queuing already holds the request.

Driver: wait_viewer waits for viewer+drained chain (not just alive),
and re-waits after load — the load itself rebuilds the page. New
environmental lesson: kill stale apps first; a leftover on a campaign
port hijacks wait_port.

Semantic seams logged: file-loaded signed maps need
set_volume_negative_color before negative_iso sticks (dead-row
avoidance, readback honest); measure_selection resolves i_seqs on the
active model only (cross-model [i,i] → 0.00 Å silently); within(0)
surfaces a raw cctbx AssertionError.

Verified lifecycle: remove active tug model clears tug state; remove
paired model orphans the map cleanly; stale sessions reject loudly;
self-distance legal (0.00 Å); remove-all leaves a blank-but-alive page.
