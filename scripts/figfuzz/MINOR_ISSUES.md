# pxviewer minor issues — ongoing log

Qualitative/usability findings that are honest behavior, discoverability
gaps, or low-severity sharp edges. Not blockers; each entry records what
was seen, where, and a candidate fix if one is obvious. Add new findings
at the bottom of their section; mark fixed items resolved rather than
deleting them.

## Defects (batch-4 campaign)

*(All four fixed — see Resolved.)*

- ~~**`add_label` primitives render at a giant fixed size.**~~ → Resolved.
- ~~**`add_representation(on=subset, type='cartoon')` silently draws
  nothing.**~~ → Resolved; see the remaining z-fight note in Usability.
- ~~**Polymer reps on non-polymer content silently produce an empty
  scene.**~~ → Resolved (Python-side warning).
- ~~**`focus(sel, frame=True)` on a single-atom selection over-zooms.**~~
  → Resolved.

## Defects (batch-5 campaign)

- ~~**`color_by(theme)` resets the representation type.**~~ → Resolved:
  `type=None` now inherits the base rep's type (`cartoon` stays cartoon);
  documented replace semantics otherwise unchanged.

## Usability / discoverability

- ~~**`make_maps` opens its maps unmasked.**~~ → Resolved: the primary
  2mFo-DFc opens masked at 4 Å; the difference map stays full-cell on
  purpose. *Caveat, verified:* on 1ubq (model extent 31×34×38 Å in a
  51×43×29 Å cell) the protein fills its own cell, so the masked map
  still *looks* like a slab — the mask is applied and correct
  (`mask_radius == 4.0` asserted in the pairing exercise) but can't
  visually shrink a protein that fills its cell.
- **`camera_state()` can return a mid-transition snapshot.** The saved
  state during a focus animation came back `{'transitioning': True,
  'target': [0,0,0], …}` — restoring it lands mid-flight, not on the
  settled framing the user thought they captured. A `camera_state`
  consumer can't tell a settled snapshot from an in-flight one except
  by the `transitioning` flag being present in the payload.
- **Hotspot coloring is uniform on real protein too.** 1tec went flat
  yellow under `color_model_by_hotspots` + `show_hotspot_field('cloud')` —
  the same "everything mildly warm" flatness first seen on zn_site, now
  confirmed on a two-chain biological assembly. The cloud field added
  nothing visible at this zoom.
- **Markers placed at atom positions are buried inside the atom.** A
  `place_marker` at a spacefilled atom's center is invisible inside the
  VdW sphere — the marker on Zn shows only a grey cap at best. Same
  occlusion class as measure-rods-inside-spacefill. Candidate: markers
  draw slightly proud, or on top.
- **Occupancy ramp on an altloc model is chaotic.** On the staged
  multiconf file, `color_by('occupancy')` produced dark-red bulk +
  teal altloc copies + *black* chain segments + rainbow water spheres —
  a near-binary attribute scatters across a continuous ramp and
  out-of-domain values apparently render dark. The figure answers the
  question but can't be read without knowing the trick.
- **Model clip-sphere interior renders as black void.** `set_model_sphere
  ('point')` on surface+cartoon shows the surface correctly windowed,
  but looking through the window the interior is flat black — reads as
  a hole, not a cut. Honest (unlit interior), visually misleading.
- **Heavy clash markup is a magenta wall.** `run_validation(clashes=True)`
  on the shake-1.2 model rendered dozens of large magenta clash blobs —
  correct, and it buries the structure it is annotating. A "top-N by
  severity" cap or opacity scaling would keep the figure legible.
- **Multi-step async updates can be captured mid-flight.** The first
  residue-walk shot framed the whole protein; a re-run of the identical
  spec framed the clipped residue fragment correctly, and a live probe
  showed `focus_residue`+`step_next` landing at ~9 Å on the residue.
  Same class as the mid-transition `camera_state` snapshot and the
  suspected push→`reset_view` race: an ops string that issues several
  scene updates back-to-back (select → orient → clip-sphere → shot) can
  be captured between landings. The screenshot's settle wait covers
  camera transitions, not the full apply chain.
- **Pushed coordinates vs `reset_view` ordering.** `b5-drifted-copies`
  ran `push → color_by → reset_view` back-to-back and showed one copy;
  a probe with a call between them shows both. `reset_view` likely
  framed the scene's pre-push bounds — the moved model sat outside the
  clip. Suspected, not confirmed — same async-landing class as the
  residue-walk entry above.
- **Two full-cell meshes on one model is unreadable** (`b5-model-two-maps`
  — green + orange wire everywhere). Expected once two maps are up, but
  nothing nudges toward masking/mesh-thinning the second map. Also
  worth noting: one blob file + one diff file → **three** volume entries
  (the diff registers extra), so `volumes[-1]` addressing is fragile.

- **Probe-channel state after `run_validation(clashes=True)` is
  undiscoverable.** Asking for "clashes only" via
  `set_probe_channel(1, True)` still showed the contact field — the
  contacts channel was already drawn by the validation run. Channels do
  work correctly when toggled explicitly (clashes=sparse red spikes,
  contacts=dense dot field). *Partially addressed:* `set_probe_channel`
  now echoes which channels are actually drawn after every toggle; the
  underlying "validation leaves contacts on" behavior is unchanged.
- **Probe dots are nearly illegible at whole-molecule zoom.** Contacts
  render as ~1-px specks; clash spikes are small too. Fine at site zoom,
  invisible in a structure-overview figure.
- **`hotspot-contour` shells blanket a clean structure.** On 1ubq the
  threshold contour covered ~half the protein — "everything is mildly
  concerning" reads as noise. The cloud style localizes much better.
  Candidate: the contour threshold should be reachable/reportable, or
  default higher.
- ~~**RSR demo opens flooded.**~~ → Resolved: the demo now opens with the
  generated map masked to the model footprint (`set_volume_mask(4.0)`),
  verified visually — shaken model readable inside its density.
- **`ligand-demo` shows a bare cartoon** — no map or ligand visible on
  open (its volumes list was empty at draw time; probably the same
  unpaired model+reflections staging as `load_xray_demo`, which needs
  `make_maps` before volume APIs exist — that two-step is
  undiscoverable from the API names alone).
- **Identical models z-fight invisibly.** Two copies of 1ubq loaded at
  the same coordinates: the later draw wins every pixel, so the red
  model is wholly invisible under the blue one. Expected render
  semantics, but a "compare two models" figure needs an offset or
  transparency and nothing tells you so. The same applies to *layers*:
  an `on=` subset rep draws exactly the geometry the base rep already
  draws for those residues, so a colored cartoon layer over a same-type
  base z-loses everywhere. Verified workaround: give the highlight
  layer `params={'sizeFactor': 1.15}` so it stands proud of the base
  (the domain-highlight figure does exactly this).
- **Demo staging is unpaired by design** — `load_xray_demo` loads
  model + reflections with no volumes; `app._volumes` stays empty until
  `make_maps(rid, mid)`. Working as documented, but a script that
  assumes volumes exist after "load_xray_demo" gets a bare model with no
  error.
- **Property colorings have no legend.** `color_model_by_property`
  (bfactor, hydrophobicity, occupancy) renders a beautiful ramp but the
  frame carries no colorbar or min/max annotation — a figure can't say
  what red means. Candidate: a small colorbar chip in a corner listing
  the property name and range.
- ~~**`color_by('chain')` is a dead end.**~~ → Resolved: theme names
  (`'chain'`/`'chain-id'`, `'element'`/`'element-symbol'`, plus
  `'secondary-structure'`, `'residue-name'`, `'sequence-id'`,
  `'hydrophobicity'`) route to the Mol* color theme rather than the
  scalar-attribute path.
- **Opaque surface default swallows the model** in every map+model
  composition (`mapcc-model`, `qscore-map`, `map-mask-model`, staged
  difference/localres figs). With a sane contour the surface is honest
  on real density, but "colored model + map context" requires discovering
  mesh style or opacity first. Candidate: when a model is paired with a
  map, hint mesh/opacity in the pane, or default opacity < 1.
- **Measuring to a spacefilled atom hides the rod** — a distance measured
  to an ion rendered spacefill buries the rod and label inside the ion's
  own VdW sphere (`measurements` fig: giant Zn ball, measures invisible).
  Candidate: measurement rods draw on top (disable depth test), or the
  measure-anchors layer prefers ball_and_stick over spacefill.

## Intermittent / environmental

- **Dead screenshot captures (flake).** Occasionally `save_screenshot`
  never answers: the page is alive per `ping()` but `getImageDataUri()`
  never resolves — seen ~3x in a session spawning dozens of headless
  QtWebEngine apps; earlier logs show Chromium GPU mailbox crashes, so
  probably the software-GL renderer dying under repeated spawns, not a
  deterministic code path. Mitigations in place: the screenshot handler
  bounds the settle wait at 10 s and now races `getImageDataUri()`
  against the same deadline (a wedged capture replies with an error
  instead of silence). If the page's JS is fully dead,
  `reload_viewport()` is the documented recovery.
  *Batch-5 note:* recurred on the same three figures
  (`b5-label-sizes`, `b5-picked-atom`, `b5-push-measure`) across two
  runs — 6/6 failures on those ports while neighbors passed — so there
  may be a content correlation (labels/measures + focus) on top of the
  environmental flake, not just randomness.

## Honest-but-rough (verified, won't fix)

- **map-box face shards** — boxing a region ~99% above the contour renders
  the carve's open boundary faces as dark flat polygons. Correct geometry;
  on real density the contour carves through instead of capping at faces.
- **Volume clip sphere "empty" on shell-maps** — a small point-sphere at a
  blob's center never intersects the rim-shell contour, so nothing draws.
  Honest clip semantics (verified r=30/r=5000 restore the ball).
- **Thin-slab slivers** — a 10% clip slab through a cartoon/map shows
  honest cut slivers/annuli; ugly on synthetic blobs, right on real data.
- **Silent paths worth knowing:** validation markup drew nothing on the
  curated zn_site — probably no outliers, but unverifiable from the frame
  alone. (`set_model_interactions` no longer belongs here — it now warns
  on failure; see Resolved.)
- **`hotspot-model-color` is all-or-nothing honest.** On clean zn_site
  the severity coloring rendered uniform near-white — a clean structure
  looks identical to a failed coloring (no legend to disambiguate).

## Resolved

- **qc1 — measurement label crowding** *(fixed)*: labels stacked into an
  unreadable smear at close zoom (six distances in a pocket, angle+dihedral
  pairs). Now labels cycle Mol*'s `attachment` compass positions with a
  `tether` leader back to the anchor — verified live on pocket-labels and
  angle-dihedral figures. Also fixed along the way: `getImageDataUri()` in
  the screenshot path is now deadline-raced, and `addMeasurement` warns
  when a measurement builds no representation.
- **`add_label` giant text** *(fixed)*: Mol*'s label primitive scaled its
  text by the anchor's bounding radius (`scaleByRadius`), so a single-atom
  anchor ballooned the label. Now `scaleByRadius: false` with a
  `size` kwarg on `add_label` for overrides — verified: both callouts
  render readable with tethers.
- **Subset-cartoon silent drop** *(fixed)*: `on=` subsets were built as
  `Bundle` components, which a polymer trace can't draw. Subset reps now
  go through `Bundle.toExpression` + `tryCreateComponentFromExpression`
  (Mol*'s own selection pipeline), with loci extended to whole residues
  for polymer-grained types — verified: cartoon on resseq 23:34 draws.
  Remaining caveat: a subset layer identical to the base's geometry
  z-fights; lift it with `params={'sizeFactor': …}` (see Usability).
- **Cartoon on non-polymer content silent** *(fixed)*: `set/add_representation`
  and `color_by` now `warnings.warn` when a cartoon's effective atom set
  has no polymer residues (per-chain ≥2 rule via `model_polymer_atom_mask`).
  The frontend also `console.warn`s when a built repr carries zero
  render objects.
- **Single-atom `focus(frame=True)` over-zoom** *(fixed)*: the focus
  radius floor is now 6 Å (was 1 Å) so a point selection keeps its
  neighborhood in frame.
- **`color_by('chain')`** *(fixed)*: theme aliases route to
  `set_representation(color=theme)` — see Usability entry.
- **`set_model_interactions` swallowed errors** *(fixed)*: a failed send
  now `warnings.warn`s and leaves the entry flag matching what drew.
- **Probe-channel discoverability** *(partial)*: `set_probe_channel`
  reports `channels on: …` after every toggle.
- **RSR demo opening state** *(fixed)*: opens masked to the model — see
  Usability entry.
- **`color_by` default type clobbered the drawing style** *(fixed)*:
  `color_by` with no `type` replaced the stack with `ball_and_stick`
  whatever was drawn — `set_representation('cartoon'); color_by('chain')`
  on 1tec rendered sticks. `type=None` now inherits the base rep's type
  (first spec in the stack), explicit `type=` unchanged; internal callers
  all pass `type=` so only the interactive default moved. Regression:
  `exercise_color_by_inherits_the_current_representation_type`.
- **`make_maps` primary density unmasked** *(fixed)*: `2mFo-DFc` opens
  with `set_volume_mask(vid, 4.0)` inside the pairing transaction — a
  mask failure degrades to unmasked rather than rolling the maps back.
  `mFo-DFc` deliberately stays unmasked. Regression asserts
  `mask_radius` 4.0/None on the pair.

## Batch 6 (the untouched seams)

- **`job_state().busy` cleared before a marshalled add landed** *(fixed)*:
  `fit_ligand_at_marker`/`fit_ligand_from_smiles_at_marker` run `work()` on a
  background thread and marshal `add_on_main` to the GUI thread — `busy`
  reported False once `work` returned, but `_models` did not contain the
  ligand until `add_on_main` ran (the export figure read `_models[-1]` as
  the protein and got "no restraints to export"). All 20
  `run_on_main.emit` sites now go through `_post_main`, which counts
  queued-but-unrun callbacks; `job_state()` reports them as `pending`
  alongside `busy` — settled means both empty. The MCP `status` tool
  forwards `pending`. Regression: the worker-posted callback in
  `exercise_lifecycle_jobs_validate_and_fail_atomic`. Same class as
  mid-transition `camera_state()` and the `push → reset_view` ordering
  race: asynchronous state reads.
- **Multi-model `load_files` rejected** *(honest)*: `_load_group` raises
  "a group can contain at most one model" — groups are the map+model
  pairing unit, so two PDBs must be loaded via separate `load_file`
  calls. The error is correct and self-explanatory; just note that
  `load_files([a.pdb, b.pdb])` is not "open both" but "open as a group".
- **`add_edit_from_selection` return incomplete** *(fixed)*: it returned
  `{kind, summary}` while `show_restraint_notations` needs
  `(kind, i_seqs)` — the authored atoms were in scope but not returned,
  so every caller had to re-query `model_edits` to draw what it just
  made. The return now carries `i_seqs`, matching `model_edits` entries.
  Regression: `exercise_measure_and_edit_take_explicit_atoms`.
- **Mol* computed interactions: metal dashes float** *(visual)*:
  `set_computed_interactions(True)` on the Zn site draws dashed lines
  between the coordinating residues but the Zn atom itself is not part
  of the overlay — the coordination spokes converge on an empty point.
  Honest Mol* behaviour (the overlay is protein-centric), worth knowing
  before showing it as a coordination figure.
- **Opaque positive surface buries its own negative lobes** *(visual)*:
  `set_volume_negative_style(vid, 'surface')` on a staged diff map
  renders the positive surface solid over everything — the negative
  lobes and the model inside are invisible until opacity drops or the
  style goes mesh. Same occlusion class as the model-inside-surface
  cases already logged; `b6-neg-asym`/`b6-neg-off` show the controls
  themselves work.
- **`b6-prim-stack` capture flake** *(environmental)*: three consecutive
  "viewport did not answer" failures on the distance+angle+dihedral+label
  stack — but a manual probe ran the identical ops and screenshotted
  fine (all four primitives render, 2.10 Å / 69.82° / −179.9° / label
  all correct). Logged as the recurring dead-viewport flake, not a
  content defect.
- **Geometry-only minimize on a shaken full protein is slow**
  *(scale note)*: `minimize_model()` on 1ubq shaken ±1 Å ran past the
  driver's 120 s exec cap; zn_site at ±0.6 Å finishes well inside it.
  Not a defect — the protein just has more degrees of freedom to relax.
- **`export_ligand` verified**: with the model-count poll it writes
  `fitted_atp.cif` + `fitted_atp_restraints.cif` — the geostd CIF
  carried on the model at build time exports verbatim.
- **`session.diff()` works**: reports `coordinate drift: max |delta| =
  2.0000 A` between `set_sites_cart` and `push`, None after push —
  the stale-coordinate sentinel catches the gap it is meant to.
- **`model_appearance`/`volume_appearance` readbacks are complete**:
  clip tuples, sphere mode/radius/center, style/color/opacity/iso and
  every negative-contour field report back honestly.
- **Selection/navigation verified**: `select_object` returns the atom
  count, `toggle_picked_residue` returns the resolved expression
  (`chain A and resid 1`), `focus_residue(context=True)` dresses the
  neighborhood, `advance_residue(50)` stops at the chain end rather
  than wrapping.
- **Negative-contour controls verified**: `b6-neg-asym` shows the
  positive surface alone once negative iso exceeds the lobe ceiling;
  `b6-neg-off` hides negatives cleanly; styles/opacity route through.
- **Volume/model lifecycle verified**: `remove_group` empties the
  scene (`models: [] volumes: []`), `remove_reflections` leaves the
  phased maps (`['2mFo-DFc', 'mFo-DFc']` survive), `remove_model`/
  `remove_volume` drop just their target, `set_model_visible`/
  `set_volume_visible` toggle without removing, `write_object` +
  `load_file` round-trips a model into a second coincident copy.
- **Pairing verified**: `pair_model_with_map(detect_shift=True)`
  relocates an origin-anchored map onto the model's frame (the blob
  visibly covers the site); `detect_shift=False` keeps both in their
  own frames. `align_paired_model_with_map` reports `(0.0,0.0,0.0)`
  residual on an anchored pair.
- **Demos verified**: `load_volume_demo('shell'/'lattice')` render
  clean primitives, `load_model_demo('morph'/'clashes')` narrate their
  script (`Extended chain → Folding into a helix`, `clusters well
  apart → driving them together`) and stream frames through the shot.
- **Type hiding + persisted defaults verified**: `model_structure_types`
  lists `Protein/Ion/Water` on 1tec (no nucleic acid — spec moved to
  hiding 'Ion'), `set_default_model_representation('spacefill')` and
  `set_default_model_show('Water', False)` apply to the *next* load
  and restore cleanly.
- **`advance_residue` walks into solvent** *(semantic note)*: the chain
  order is every residue group — protein, waters, ions — so
  `advance_residue(50)` from VAL 70 lands on `HOH 120`, and under a
  selection clip-sphere the frame reads as a blank canvas (one isolated
  water at 4 Å). Stops at the chain's last residue as documented; whether
  the walk should skip non-polymer groups is a product call.

## Batch 7 (hostility, physics, the last knobs)

- **Restraint rebuild at displaced coordinates loses inferred bonds**
  *(FIXED — edits.py baseline union)*: every
  edits lifecycle call — `add_edit_from_selection`, `remove_edit`,
  `load_edits`, `clear_edits` — ends in `build_restraints(force=True)`,
  which re-infers bonds from *current* positions. Control: tug Zn 4.83 Å
  from its His and geometry-minimize pulls it back to 2.30 Å (the
  load-time inferred Zn–NE2 bond survives the drag). But author+remove a
  bond edit *while the Zn sits tugged* and the rebuild no longer infers
  that pair — the same minimize lets it drift to 4.32 Å. Net effect:
  touching the edits table on a displaced model can permanently drop
  distance-inferred restraints. cctbx semantics (bonds infer
  positionally); whether the app should snapshot the load-time restraint
  set is a design call.
- **Authored restraints demonstrably shape the minimizer** *(verified)*:
  the authored Zn–NE2 bond (σ 0.02) pulled a +4 Å tug back to exactly
  2.10 Å — its authored target — vs 2.30 Å for inferred restraints alone.
  Edits are physics, not decoration.
- **Session `color_by` doesn't register the coloring with the app**
  *(seam gap)*: `s.color_by('bfactor')` paints correctly but leaves
  `entry["attribute"]`/`entry["color"]` unset — only the pane path
  (`color_model_by_property`) populates them. Consequence:
  `set_model_value_domain`/`fit`/`reset` silently no-op on
  session-colored models, and the next `_apply_model_rep` would repaint
  the *recorded* color over the session's. Two control surfaces for one
  visual feature disagree.
- **`_on_tug` ignores `set_tug_enabled(False)`** *(semantic)*: the flag
  arms the viewer's drag gestures (`set_tug_mode`); the server-side
  `_serve_tug` doesn't gate on it — a direct `_on_tug` moves atoms with
  tugging off (Zn drifted 0 → -0.27 Å). The flag guards the UI, not the
  API.
- **`set_work_dir` persists via QSettings and accepts nonexistent dirs**
  *(by design)*: "persisted across runs" — verified: a fresh app
  inherited a stale figs rundir from a previous campaign. Nonexistent
  paths pass validation because the dir is created lazily at download
  time. The batch's two workdir specs persisted junk paths; restored to
  the `~/pxviewer-data` default. Cross-run contamination is real for any
  figure that calls `set_work_dir` — specs should save/restore.
- **`focus_residue` returns None on a miss, not an error** *(honest)*:
  `focus_residue('Z','999')` silently no-ops — callers must check the
  return (the equivalent expression or None). Consistent with its
  table-driven contract but easy to miss.
- **Multi-model selections accumulate** *(semantic note)*: after
  `focus_residue` on model-2, `selection_description()` still reports
  model-1's residue — scene selection is per-object and doesn't clear
  siblings on a new pick. Probably intentional for cross-model work.
- **Rejection gallery: all clean** *(verified)* — 24 deliberately-invalid
  calls each produced an informative error and left the scene intact:
  rep types enumerate valid names, unknown attributes suggest
  `set_attribute()`, bad selection syntax points at the offending word,
  clip slabs state the constraint, sphere modes list options, pairing
  errors name the next call, bogus reflection ids name the real id
  format, corrupt/missing files refuse cleanly, measure/edit arities
  count atoms, `set_camera` lists missing keys, `model_conformers`
  names the real conformers, structure-type labels echo the model's
  actual types, `select_by_expression` with no model says load one
  first. This is the API's honesty surface and it holds.
- **Degenerate attributes handled**: all-constant values color without
  crashing (`lo==hi` widens to +1); NaN atoms render in the theme's
  missing color (grey patches); negative/bimodal ramps fine.
- **`b7-map-only` works**: a lone volume scenes, frames, and takes
  iso/sphere/radius controls with no model present.
- **`add_label` needs atom indices, not xyz** *(API contract)*:
  `s.add_label((x,y,z), 'text')` fails "selection index is not an atom
  index" — labels anchor to atoms/groups only. `place_marker` is the
  free-position primitive.
- **Restraint notation on authored angle**: `109.5°` wedge over
  `A/1 NE2 – S/1 ZN – B/1 NE2` renders; sigma values echo in summaries
  (σ 0.01 vs σ 5.0).
- **`b7-kitchen-sink` verified**: masked mesh ball + element site +
  angle wedge + distance rod + label + validation highlights all
  composite correctly in one frame.
- **`b7-poster-dark` verified**: `set_background('black')` +
  `set_perf_prefs(pixelScale=2, illumination, post)` produce a
  publication-grade frame.
- **Multiconf needs `alt_residues <= source residues`** *(staging)*:
  zn_site is too small for the default; `"alt_residues": 6` on 1ubq works.
- **`run_validation(keys=None,...)` has no `mid` arg** *(contract)*:
  validate the *active* model — `set_active_model` first.
- **`update_maps` needs `make_maps` first on demo reflections**:
  demo reflections arrive unphased (no `r_work`); `make_maps(rid, mid)`
  must run before `update_maps` — the error message says exactly this.

## Batch 8 — exotic compositions (64 figures: multi-model, multi-map,
## hide/show choreography, camera extremes)

**FIXED — `b8-diptych` reset-frames mid-glide coordinates** *(frontend,
commit 00cce89)*: `s2.push(+55 Å)` streams a frame the viewer *eases*
toward over ~seconds (`SMOOTH_TAU_S=0.12`); `app.reset_view()` ran on
the apply chain while the glide was still in flight and measured the
bounding sphere where the atoms USED to be — model-2 framed half out of
view. `two-thermos` passed only because its extra chain work gave the
glide time. `LiveViewer.snapToTargets()` now lands pending targets and
commits before `reset-view` measures (and before `focus` bounds its
loci — it reads `cx/cy/cz` directly). Verified live: chain+bfactor
diptych frames both copies, deterministically.

**FIXED — cross-connection state-tree interleave** *(same commit)*:
every model session opens its own ws and ran its own apply chain, but
the Mol* state tree is page-global — model-1's update deleted nodes
model-2's in-flight update still referenced: `Node 'N-…' is not
present in the tree` (b8-hide-choreo, b8-trio-zn, b5-drifted-copies).
`applyChain` is module-scope now — all connections serialize onto one
promise. Chain-failure logging also names the queued item + stack.

**FIXED — cold-start screenshot race** *(driver)*: MCP serves before
the Mol* page connects; zn_site-sized ops finish in ~2 s, so the shot
fired while the page still booted — queued updates behind the 60 s
`_shot_frame` deadline. `b8-label-garden`/`b8-label-scale` failed 4×
deterministically; identical manual ops pass once the page is warm.
Driver now `wait_viewer()` (polls `ping().alive`) before driving and
retries a missed shot once. Both label figures pass.

- **`set_camera` FOV is radians** *(driver lesson)*: `fov` validated in
  `(0, π)` — degree values reject cleanly. Fixed three specs
  (15°→0.26, 70°→1.22, 18°→0.31).
- **Multiconf counts unique non-water resseqs** *(staging)*: zn_site
  has ONE (all chains are resseq 1-2); `alt_residues` must be 1 there.
- **Multi-map independence verified**: three displaced volumes hold
  separate color/style/iso/opacity each (b8-three-maps, b8-wire-glass,
  b8-map-ladder nested shells at 0.6/1.5/3.0σ); `volume_appearance`
  reads negative-only state back correctly (iso=99 suppress, neg 1.5σ
  mesh).
- **Type-hide leaves solvent behind** *(semantic)*: hiding `Protein`
  on a displaced copy leaves its waters/ions as the tell-tale speckle
  cloud — correct, just easy to misread as residue.
- **`focus-surroundings`/type-hide + multi-model = previously racy**:
  the shared chain now covers every session's updates, not just the
  receiving connection's.

**FIXED — `color_by` stripped rep opacity/params** *(live.py,
commit 92a06af)*: `b8-under-glass` set a `surface` at `opacity=0.35`
then `color_by('chain')` — the recolor rebuilt the spec with color
only and the surface went opaque, burying the sticks inside. Same
class as f19c358's lost drawing type: an inferred type means "the
same drawing style", so `opacity`/`params` now carry from the base
rep on BOTH paths (theme alias → set_representation, and the scalar
spec build). Color fields deliberately do NOT carry — that is the
recolor. Regression extended in `exercise_color_by_inherits_...`.

**`b8-dark-evidence` white frame = cold-start** *(environmental)*:
`set_background('black')` armed before the page connected in the
pre-`wait_viewer` run; identical ops on a warm page produce the
poster. `background_color()` readback confirms the state.

## Batch 9 — lifecycle, storms, readbacks (66 figures)

**FIXED — `within()` radius explosion starves the app** *(cctbx_io.py,
commit f4ea576)*: `select_by('within(1000, resseq 38)')` on 1ubq sent
cctbx's `fast_pair_generator` enumerating symmetry mates across the
literal 1000 Å radius — minutes of CPU, ~10 GB allocated, GIL held the
whole time so the GUI thread starved on `take_gil` and every MCP call
wedged. `selection_indices` now clamps `within`/`residues_within`
radii to the model's bounding diagonal — no model atom can lie farther,
so the clamp can never change the answer. Same semantic pattern as the
iso > max_sigma readback: the meaningful range is bounded by the data.

**FIXED — `model_appearance` hid model visibility** *(appcore.py,
commit f4ea576)*: `set_model_visible(m1, False)` then
`model_appearance` read back `{'clip', 'sphere'}` only — a hidden
model indistinguishable from a shown one. `visible` is now reported,
matching `volume_appearance`.

**FIXED — `camera_state()` couldn't survive the reload window**
*(appcore.py, commit f4ea576)*: every `load_file` rebuilds the Mol*
page; the live socket drops and reconnects. Outbox queuing already
holds requests sent in the gap for the returning page — but
`camera_state`'s 5 s deadline expired inside it, so the readback could
only fail (b9-camera-roundtrip hit `dict(None)`). `AppCore.
camera_state(timeout=...)` now passes through; 30 s spans a rebuild.

**Driver — two more cold/warm races closed**: `wait_viewer` now
requires `viewer=True && pending==0 && !busy` (the pong already
reports them; `alive` alone meant the page answered ping while the
apply chain still chewed its boot backlog, starving chain-joined
readbacks past their timeouts). `drive()` also re-waits after the
load step — the load itself triggers the page rebuild, reopening the
no-viewer window mid-figure.

- **File-loaded signed maps get no negative contour** *(semantic)*:
  `negative_color` is set only by `is_difference_map(label)` on
  phased reflections or by an explicit `set_volume_negative_color`.
  On a plain `.map` file `set_volume_negative_iso` deliberately
  no-ops (a dead row under every 2Fo-Fc map) — `volume_appearance`
  honestly reports `negative_iso: None`. Callers must create the
  contour first.
- **`measure_selection` is active-model-only** *(semantic)*: i_seqs
  are positional in the ACTIVE model's atom list — cross-model
  indices silently resolve on the wrong model ([30,30] → 0.00 Å on
  itself). There is no model-qualified measurement API.
- **`within(0, ...)` raises a raw cctbx `AssertionError`** *(semantic)*:
  honest rejection, ugly type — the pair generator asserts radius>0.
- **Port collision hazard** *(environmental)*: a leftover app still
  serving on a campaign port makes `wait_port` attach the driver to
  the stale instance — figured's ops then run against the wrong app.
  Kill stale `pxviewer desktop` processes before a rerun.
- **Removing the active tug model clears tug state** *(verified)*:
  `tug_model: None, tug: None` after `remove_model` mid-drag-setup.
- **Self-distance is legal** *(verified)*: `add_distance(a, a)`
  draws a 0.00 Å degenerate primitive — no wedge, no stall.
- **Removing the paired model orphans the map** *(verified)*:
  `remove_model` leaves `volume-1` loaded with pairing cleared.
- **Stale sessions reject loudly** *(verified)*: post-removal session
  sends raise "this LiveSession is stopped — its model was removed".
- **`b9-everything-displaced` opaque-shell fill** *(semantic)*:
  focusing a selection inside an opaque displaced surface renders the
  inside faces as a solid frame — honest; `set_volume_opacity(0.25)`
  makes the notation inside reviewable.
- **Boxed map draws boundary-shell shards when interior is uniformly above
  iso** *(render seam)*: set_volume_box inside a flat-topped blob leaves
  ~all voxels above the contour; the isosurface degenerates to the carved
  cube's own faces, drawn as dark unlit wedges at the box corners — reads
  as "density missing" to a user. Capping the marching-cubes boundary or
  dropping fully-enclosed faces would make boxed regions read as density.
- **FIXED — baseline-union restraint rebuild** *(edits.py)*: the first
  ``build_restraints`` on a model snapshots its inferred bond pairs
  (i_seq pair -> ideal/weight/slack/limit) plus per-i_seq atom labels.
  Every later ``force=True`` rebuild diffs the fresh set against that
  baseline and re-adds missing pairs via
  ``add_new_bond_restraints_in_place`` — unless an authored edit
  explicitly deleted the pair (``action = delete``) or the hierarchy
  shifted the i_seq onto a different atom. ASU cutoff sized to the
  restored pairs' actual displacement (default 5.1 A was too small for a
  tugged site). ``_pxviewer_restored_bonds`` records the count; the
  edits path surfaces it as a status line.
