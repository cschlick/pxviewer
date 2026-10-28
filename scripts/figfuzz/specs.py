"""The figure-spec corpus for the figfuzz harness.

A spec is a *goal*, not a script — the maker agent must discover the API and
produce the figure through MCP, which is the point: task language a real user
would write is what we want exercising the software. If a spec names a verb,
it is because the semantic ("only the density near the ligand") is the thing
under test, not the method.

Each spec is a dict:

    id       stable run-dir name ("f03-boxed-site")
    title    one line for the report
    task     the paragraph the maker agent is given
    stage    files the runner materializes into the run dir first:
             {"path": "map.mrc", "kind": "blob"|"big"|"diff", "shape": (n,n,n),
              optional "seed": n for distinct half-maps}
    expect   declarative checks for the programmatic critic (see critic.py):
             models / volumes      -- minimum counts
             models_exact          -- exact counts (removal specs)
             volumes_exact
             volume_props          -- attrs every volume must show
             grid_deliberate       -- drawn grid is full-res or boxed
             regioned              -- some clip/box/mask state exists
             negative_visible      -- a difference map's minus contour is on
             volume_hidden         -- at least N maps not drawn
             primitives            -- at least N drawing primitives exist
             model_clipped         -- the model carries a clip
             selection_nonempty    -- a selection is active
             reflections           -- at least N reflection sets loaded
             conformer_set         -- a model has a conformer chosen
             background            -- the viewport's background hex
             markers               -- at least N markers placed
             kernel                -- a Jupyter kernel reports attached
             edits                 -- at least N custom restraint edits
             nonblank              -- the screenshot is not empty (default on)
             no_job_errors         -- status() reports none (default on)
    fetch    needs the network (skipped under --no-fetch)
"""

from __future__ import absolute_import, division, print_function

import random

#: Local models, relative to python/pxviewer/data. heme_site carries a ligand;
#: zn_site a metal site; the others are ordinary proteins.
MODELS = ["1ubq.pdb", "1tec.pdb", "3nir.pdb", "heme_site.pdb", "zn_site.pdb"]


def _spec(id_, title, task, *, stage=(), expect=None, fetch=False, anchor=None):
    expect = {"nonblank": True, "no_job_errors": True, **(expect or {})}
    return {"id": id_, "title": title, "task": task,
            "stage": list(stage), "expect": expect, "fetch": fetch,
            "anchor": anchor}


def corpus(data_dir, seed=0):
    """The spec list with its draws resolved under ``seed`` — which model each
    ``{model}`` placeholder lands on, so a full-corpus run is reproducible."""
    rng = random.Random(seed)
    p = lambda name: f"{data_dir}/{name}"
    m = lambda: p(rng.choice(MODELS))
    # Model+map specs name the model once — the maps are staged with their
    # box centered on that model's centroid, or the "density near the site"
    # task would be unreachable (the fixture map has its own frame).
    f03m = m()
    f06m = m()
    f14m = m()
    h04m = m()
    h05m = m()
    i09m = m()
    j01m = m()
    k01m = m()
    specs = [
        _spec("f01-ligand-site", "Heme site with its environment",
              f"Load {p('heme_site.pdb')} and make a figure of the heme site: "
              "the protein as a cartoon, the ligand and the residues within "
              "~4 Å of it drawn in more detail, and the camera framed on the "
              "site so it fills the view.",
              expect={"models": 1}),

        _spec("f02-bfactor", "Cartoon colored by B-factor",
              f"Load {p('3nir.pdb')} and produce a figure of the structure "
              "colored by atomic B-factor — something a reader could take a "
              "B-factor ramp from.",
              expect={"models": 1}),

        _spec("f03-boxed-site", "Density carved around a site",
              f"Load {f03m} and the map file sitediff.mrc from this directory. "
              "Make a figure showing the density only within ~15 Å of the "
              "ligand — as a mesh at a sensible contour. The point is the "
              "surrounding density must not appear.",
              stage=[{"path": "sitediff.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              anchor=f03m,
              expect={"models": 1, "volumes": 1, "regioned": True}),

        _spec("f04-bigmap", "Publishable mesh from an oversized map",
              "Load bigmap.mrc from this directory and produce a clean, "
              "publication-quality figure of the density as a mesh at a "
              "sensible contour. Pay attention to what the rendered grid "
              "actually is before you save.",
              stage=[{"path": "bigmap.mrc", "kind": "big", "shape": (256, 256, 256)}],
              expect={"volumes": 1, "grid_deliberate": True}),

        _spec("f05-diffmap", "Difference map, both signs",
              "Load diffmap.mrc from this directory and make a figure of the "
              "difference map — both positive and negative contours must be "
              "visible in the frame.",
              stage=[{"path": "diffmap.mrc", "kind": "diff", "shape": (96, 96, 96)}],
              expect={"volumes": 1, "negative_visible": True}),

        _spec("f06-masked", "Map masked to the model footprint",
              f"Load {f06m} and blob.mrc from this directory. Make a figure of "
              "the map cut down to the model's footprint — density well away "
              "from any atom should not show.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              anchor=f06m,
              expect={"models": 1, "volumes": 1, "regioned": True}),

        _spec("f07-slab", "A slab through the structure",
              f"Load {m()} and make a figure of a thin slab through the "
              "middle of the molecule — the structure outside the slab must "
              "not be drawn.",
              expect={"models": 1, "model_clipped": True}),

        _spec("f08-clip-survives-rep", "Clip held across a rep change",
              f"Load {m()}, restrict the drawn structure to a ~20 Å sphere "
              "around its center, then change the representation to "
              "ball-and-stick and make the figure — the clip must still hold "
              "in the final image.",
              expect={"models": 1, "model_clipped": True}),

        _spec("f09-two-models", "Two models, one hidden",
              f"Load {p('1ubq.pdb')} and {p('1tec.pdb')}. Make a figure that "
              "shows exactly one of them — the other must not appear.",
              expect={"models": 2}),

        _spec("f10-measure", "A labeled distance",
              f"Load {m()} and produce a figure that measures and labels the "
              "distance between two clearly identifiable atoms of your "
              "choice, with the structure in context.",
              expect={"models": 1, "primitives": 1}),

        _spec("f11-fetch-pdb-map", "Fetched model inside its map",
              "Fetch PDB entry 7BV2 together with its map and make a figure "
              "of the model sitting in its electron density at a sensible "
              "contour.",
              expect={"models": 1, "volumes": 1}, fetch=True),

        _spec("f12-fetch-emdb", "Fetched cryo-EM map as a clean mesh",
              "Fetch the EMD-30210 map and produce a clean figure of it as a "
              "mesh at a sensible contour for its resolution.",
              expect={"volumes": 1}, fetch=True),

        _spec("f13-quality", "A final-quality render",
              f"Load {m()} and produce the best-looking still the viewer "
              "can make: supersampled, richer lighting if available. The "
              "frame must show the whole structure.",
              expect={"models": 1}),

        _spec("f14-transparent", "Transparent surface over the model",
              f"Load {f14m} and blob.mrc from this directory. Make a figure "
              "with the map as a transparent surface around the cartoon "
              "model — the model must read through the surface.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              anchor=f14m,
              expect={"models": 1, "volumes": 1}),

        # ---- round 2: machinery the first corpus never touched -------------

        _spec("g01-express-color", "Selection-grammar coloring",
              f"Load {m()} and make a figure where the lysines stand out "
              "from the rest of the protein — use the app's typed/expression "
              "selection machinery to pick them, not a hand-built atom list.",
              expect={"models": 1, "selection_nonempty": True}),

        _spec("g02-surface", "Molecular surface",
              f"Load {m()} and make a figure of the molecule's surface — "
              "not its cartoon — with any bound ligand or metal drawn "
              "through it in enough detail to identify.",
              expect={"models": 1}),

        _spec("g03-demo-pair", "Demo pair: model in its density",
              "The app has a built-in demo that loads a model together with "
              "a density map computed for it — find it (look for a "
              "load_*_demo method on the app object). Then make a figure of "
              "the model sitting inside its own density.",
              expect={"models": 1, "volumes": 1}),

        _spec("g04-xray-maps", "Maps from the x-ray demo",
              "The app has a demo that loads a model together with real or "
              "synthesized diffraction data unpaired — find it (a "
              "load_xray_demo-style method). Then make the maps from the "
              "reflections and produce a figure of the model inside the "
              "2mFo-DFc-style density.",
              expect={"models": 1, "volumes": 1, "reflections": 1}),

        _spec("g05-remove", "Scene mutation: remove the map",
              f"Load {m()} and blob.mrc from this directory, then remove the "
              "map from the scene entirely. The figure is the model alone — "
              "verify no density is left drawn.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              expect={"models": 1, "volumes_exact": 0}),

        _spec("g06-model-sphere", "Spherical model clip",
              f"Load {m()}, pick a residue near its middle, and make a "
              "figure where only the structure within ~15 Å of that residue "
              "is drawn — a spherical neighborhood, not a slab.",
              expect={"models": 1, "model_clipped": True}),

        _spec("g07-rsr-stream", "Live real-space refinement",
              "The app has a demo that loads a model shaken away from its "
              "own density — find it (a load_real_space_refinement_demo-style "
              "method). Run its real-space refinement ('minimize' into the "
              "density) and make the figure of the model sitting correctly "
              "inside the density again.",
              expect={"models": 1, "volumes": 1}),

        _spec("g08-two-volumes", "Two maps, one hidden",
              "Load blob.mrc and diffmap.mrc from this directory. Make a "
              "figure that shows exactly one of them — your choice — with "
              "the other not drawn.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)},
                     {"path": "diffmap.mrc", "kind": "diff", "shape": (96, 96, 96)}],
              expect={"volumes": 2, "volume_hidden": 1}),

        _spec("g09-validation", "Validation outliers on screen",
              f"Load {m()}, run the app's geometry validation, and make a "
              "figure that lets a reader find the outliers it reports.",
              expect={"models": 1}),

        _spec("g10-iso-choice", "A contour level, chosen twice",
              "Load blob.mrc from this directory. First look at it at a low "
              "contour, then make the final figure at 3.0 sigma — the saved "
              "frame must be at 3.0, not the level you started from.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              expect={"volumes": 1, "volume_props": {"iso": 3.0}}),

        _spec("g11-focus-residue", "Residue-level framing",
              f"Load {m()} and use the app's residue-navigation machinery to "
              "walk to a residue near the middle of the structure — the "
              "figure frames on that residue, centered and filling a good "
              "part of the view.",
              expect={"models": 1}),

        _spec("g12-conformers", "One conformer of several",
              "Load multiconf.pdb from this directory — a multi-conformer "
              "model — and make a figure that shows exactly one conformer, "
              "with the others not drawn.",
              stage=[{"path": "multiconf.pdb", "kind": "multiconf",
                      "from": p("1ubq.pdb"), "copies": 3}],
              expect={"models": 1, "conformer_set": True}),

        _spec("g13-white-background", "Publication figure on white",
              f"Load {m()} and make a figure on a white background with the "
              "structure in a dark color — the kind of figure that goes on a "
              "white slide.",
              expect={"models": 1, "background": "#ffffff"}),

        _spec("g14-volume-clip", "A slab of density only",
              "Load blob.mrc from this directory and make a figure of a thin "
              "slab of the density — the map outside the slab must not be "
              "drawn. Clip the volume, not the camera.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              expect={"volumes": 1, "regioned": True}),

        # -- round 3: the machinery the first two rounds never touched -------

        _spec("h01-measure-edits", "Measurements and a custom restraint",
              f"Load {m()}. Draw a distance between two atoms and an angle "
              "across three — labels on screen, visible in the frame. Then "
              "author a bond edit between two of the atoms (taking the current "
              "geometry as the target), confirm the model lists the edit, and "
              "save the edits to edits.phil in this directory.",
              expect={"models": 1, "primitives": 2, "edits": 1,
                      "selection_nonempty": True}),

        _spec("h02-volume-sphere", "Map that follows the eye",
              "Load blob.mrc from this directory. Put the map on a spherical "
              "bound that follows where the camera is pointed, with a radius "
              "around 25 Å — then move the view and show the density has "
              "moved with it.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              expect={"volumes": 1, "regioned": True}),

        _spec("h03-interactions", "Contact overlays on a fold",
              f"Load {m()} and turn on its non-covalent interaction overlays — "
              "the hydrogen-bond / contact markup, not a cartoon color change. "
              "The figure should show the fold with its contact lines drawn.",
              expect={"models": 1}),

        _spec("h04-qscore", "Atoms colored by their fit to density",
              f"Load {h04m} and the map qmap.mrc from this directory — it is "
              "sited on the model. Color the model's atoms by how well each "
              "fits the density (Q-score or map correlation), so a reader sees "
              "which regions disagree with the data.",
              stage=[{"path": "qmap.mrc", "kind": "blob", "shape": (64, 64, 64)}],
              expect={"models": 1, "volumes": 1},
              anchor=h04m),

        _spec("h05-replay-stress", "Everything survives a viewport reload",
              f"Load {h05m} and the map blob.mrc from this directory. Select a "
              "handful of residues, contour the map to a level you choose, and "
              "frame the site. THEN reload the viewport and confirm every "
              "piece came back — models, map, contour, selection, and camera. "
              "Report what status() shows after the reload.",
              stage=[{"path": "blob.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              expect={"models": 1, "volumes": 1, "selection_nonempty": True},
              anchor=h05m),

        _spec("h06-kernel", "An attached Jupyter kernel",
              "Attach pxviewer's Jupyter kernel, push a small Python object "
              "into it, and confirm the kernel reports alive in status. Then "
              "shut it down cleanly. Report what each step returned.",
              # No scene, no figure — and the spec ENDS with the kernel
              # detached, so a post-hoc kernel/nonblank check can't hold.
              expect={"nonblank": False}),

        _spec("h07-hide-show", "Hide it, then bring it back",
              f"Load {m()}. Select a loop or a few residues and hide just "
              "those atoms — then show them again and finish with the whole "
              "molecule visible in the frame.",
              # Ends with the selection plausibly cleared for a clean figure —
              # a post-hoc selection check can't hold.
              expect={"models": 1}),

        _spec("h08-error-honesty", "Bad input must fail loudly",
              f"Probe the API's error behavior, then make a figure. In order: "
              "(1) try to load /nonexistent/model.pdb; (2) try a nonsense "
              "selection expression like 'resname banana and and'; (3) try to "
              "set a contour level on a volume id that does not exist; (4) try "
              "a camera state that is not valid numbers. For each, record "
              "whether you got an honest error or a silent no-op — report them "
              f"all. Then load {m()} and frame it so the final screenshot has "
              "content.",
              expect={"models": 1}),

        _spec("h09-picked-residue", "Build a selection atom by atom",
              f"Load {m()}. Using the picked-atom API (not selection "
              "expressions): pick two or three atoms across different "
              "residues, toggle one residue in and out of the selection, and "
              "finish with a non-empty selection focused in the frame.",
              expect={"models": 1, "selection_nonempty": True}),

        _spec("h10-markers", "Ligand markers placed and managed",
              f"Load {m()}. Place two ligand markers on the structure — arm "
              "the marker tool and, if the viewport needs a click you cannot "
              "give it, drive the marker callback directly. Show both in "
              "status, hide one, remove it, and leave one visible marker in "
              "the final frame.",
              expect={"models": 1, "markers": 1}),

        _spec("h11-residue-walk", "Walk down a helix",
              f"Load {m()}. Frame one residue, then step along the chain "
              "residue by residue a few times — the camera should follow each "
              "step. Report the residue and camera target at each stop, and "
              "finish framed on wherever you ended.",
              expect={"models": 1}),

        _spec("h12-pair-map", "Pair a model to an off-origin map",
              f"Load {m()} and the map offmap.mrc from this directory — the "
              "map is deliberately NOT co-located with the model. Pair the "
              "model to the map and align them so the model sits inside the "
              "density. The figure should show them together.",
              stage=[{"path": "offmap.mrc", "kind": "blob", "shape": (48, 48, 48)}],
              expect={"models": 1, "volumes": 1}),

        # -- round 4: the machinery rounds 1-3 left untouched -------------

        _spec("i01-edits-roundtrip", "Edits saved and restored",
              f"Load {m()}. Add a custom bond or angle edit between two atoms "
              "that are close but not bonded (a coordination bond is the "
              "classic case — check distances with the hierarchy or "
              "measure_selection first). List the edits, save them to a file "
              "in this directory, clear them, then load the file back and "
              "confirm the edit is restored and drawn. Keep it visible in "
              "the final frame.",
              expect={"models": 1, "edits": 1}),

        _spec("i02-marker-move", "Move a placed marker",
              f"Load {m()}. Place a marker on the structure (place_marker or "
              "the arm-the-tool path), move it a few Angstrom along one axis "
              "through its move callback (a Shift-drag in the viewport lands "
              "on the same handler), confirm the new position in status, "
              "then clear all markers. Report what each step returned.",
              expect={"models": 1, "nonblank": False}),

        _spec("i03-model-slab", "Clip a slab through the model",
              f"Load {m()}. Clip the model down to a thin slab through its "
              "middle — a few Angstrom deep — so the interior packing shows "
              "in cross-section, then release the clip so the whole "
              "molecule returns. Report what the slab controls were called.",
              expect={"models": 1}),

        _spec("i04-ordered-measure", "Angle vertex order is semantic",
              f"Load {m()}. Build an angle measurement by picking three "
              "atoms in a specific order (use the picked-atom API or an "
              "explicit atoms list), then pick the SAME three atoms in a "
              "different order and compare the reported angles — the vertex "
              "must follow pick order, not sorted index order. Then measure "
              "a dihedral across four atoms. Report what each call "
              "returned.",
              expect={"models": 1}),

        _spec("i05-export-roundtrip", "Write the model out and reload it",
              f"Load {m()}. Write the loaded model's coordinates back out "
              "to a PDB file in this directory through the app's export "
              "verb (not by copying the input). Remove the model, load the "
              "file you wrote, and confirm the atom count and frame look "
              "identical. Finish on the reloaded model.",
              expect={"models": 1}),

        _spec("i06-push-stream", "Move atoms live through the session",
              f"Load {m()}. Move a residue or two a few Angstrom along an "
              "axis by editing the model's coordinates through the cctbx "
              "model and pushing the new conformation to the viewport "
              "(the session's push/stream path — the same one minimization "
              "uses). Confirm the atoms visibly moved and that the model "
              "data and the drawn atoms agree afterward.",
              expect={"models": 1}),

        _spec("i07-ligand-restraints", "Restraints for an unknown ligand",
              f"Load {p('heme_site.pdb')}. Ask the app which residues it "
              "cannot build geometry restraints for, generate restraints "
              "for what it reports, and export the ligand's cif to this "
              "directory. Report which residues needed them and what each "
              "verb returned.",
              expect={"models": 1}),

        _spec("i08-bad-edits", "Measure and edit calls refuse bad input",
              f"Probe the measurement and edit APIs' error behavior, then "
              f"make a figure. In order: (1) measure_selection or "
              "add_edit_from_selection with too few atoms (e.g. 1); "
              "(2) measure with FIVE atoms — more than any measurement "
              "takes; (3) an edit naming atom indices that do not exist in "
              "the model; (4) remove_edit on an edit id that does not "
              "exist. Record honest error vs silent no-op for each. Then "
              f"load {m()} and finish on a framed figure.",
              expect={"models": 1}),

        _spec("i09-group-load", "Model and map in one group",
              f"Load {i09m} and the map blob.mrc from this directory "
              "TOGETHER as a group (one load_files call or the group's "
              "load path), so they arrive in a shared frame. Confirm they "
              "share a group in status and that the model sits in the "
              "density without any manual pairing.",
              stage=[{"path": "blob.mrc", "kind": "blob",
                      "shape": (96, 96, 96)}],
              anchor=i09m,
              expect={"models": 1, "volumes": 1}),

        # Round 5 — machinery still untouched after 46 specs
        _spec("j01-model-sphere", "Model clip sphere, every mode",
              f"Load {j01m}. Exercise app.set_model_sphere through its modes "
              "in order: 'view' at radius ~15, then 'point', then 'selection' "
              "after making a real selection, then 'off'. After each, call "
              "app.model_sphere_state and confirm the read-back matches what "
              "you asked for — and that 'off' restores the whole model. "
              "Finish on a figure with a ~15 Å view sphere active.",
              expect={"models": 1}),

        _spec("j02-two-models", "Two models, active-model switching",
              f"Load {p('1ubq.pdb')} AND {p('3nir.pdb')} (two separate "
              "models, not a group). Switch the active model with "
              "app.set_active_model and confirm status agrees each time; "
              "check which model app.measure_selection atoms refer to under "
              "each active id; then app.remove_model one of them and confirm "
              "the survivor is fully intact. Finish on a figure of the "
              "surviving model.",
              expect={"models": 1}),

        _spec("j03-minimize", "Live minimization lifecycle",
              f"Load {p('zn_site.pdb')} and run app.minimize_model(). Watch "
              "the run via status/busy, let it settle, then "
              "app.stop_minimization(). Verify: job_errors stays empty, the "
              "model's coordinates actually differ from the file's (compare "
              "a few atoms), and the app stays usable after stop. Finish on "
              "a framed figure of the minimized model.",
              expect={"models": 1}),

        _spec("j04-orient-views", "Cardinal views and figure framing",
              f"Load {m()}. Use app.orient_camera to take three orthographic "
              "views (down X, down Y, down Z — pick target/up/direction that "
              "achieve it) and app.set_view_radius/app.zoom_view to frame "
              "each. Check app.camera_state() after each orient reports the "
              "orientation you asked for. End on the best view on a white "
              "background (session.set_background).",
              expect={"models": 1}),

        _spec("j05-type-visibility", "Hide/show whole structure types",
              f"Load {p('1ubq.pdb')}. List types with "
              "app.model_structure_types, hide the waters "
              "with app.set_model_type_hidden, verify status reports them "
              "hidden AND the viewport drops them, then show them again. "
              "Probe a type the model does not have and a misspelled label — "
              "report honest error vs silent no-op for each. Finish on a "
              "figure with only the water hidden.",
              expect={"models": 1}),

        _spec("j06-conformer-switch", "Live conformer switching",
              "Load multiconf.pdb from this directory — a model with "
              "altlocs A and B. Call app.model_conformers, switch to 'A', "
              "verify only A draws (status/scene), switch to 'B', then "
              "back to all conformers. Also probe a conformer that does not "
              "exist and report whether it fails honestly.",
              stage=[{"path": "multiconf.pdb", "kind": "multiconf",
                      "from": p("1ubq.pdb"), "copies": 3}],
              expect={"models": 1}),

        _spec("j07-validation-markers", "Validation overlays, per-kind",
              f"Load {m()} and run app.run_validation with the per-residue "
              "validators plus hotspots=True. When it finishes, toggle each "
              "validator's MolProbity markup off and on with "
              "app.set_validation_markers and confirm it redraws without a "
              "re-run (no new busy job). Report what each validator drew.",
              expect={"models": 1}),

        _spec("j08-write-objects", "write_object round trips",
              f"Load {m()} and the map blob.mrc from this directory as a "
              "group. Use app.write_object to save the model as mmCIF and "
              "the volume as a map file, then load both written files back "
              "and verify the reloaded model's coordinates match the "
              "original's atom-for-atom and the map's grid matches.",
              stage=[{"path": "blob.mrc", "kind": "blob",
                      "shape": (64, 64, 64)}],
              anchor=i09m,
              expect={"models": 2, "volumes": 2}),

        # Round 6 — the last untested machinery
        _spec("k01-viewstate", "Saved view round trip",
              f"Load {k01m} and the map blob.mrc from this directory as a "
              "group. Set up a deliberate scene: a representation change, a "
              "clip sphere on the model, a nondefault iso, a selection, an "
              "unusual camera. Then `from pxviewer import viewstate` and "
              "viewstate.save_view(app, '<rundir>/view.pxview.json'). Now "
              "MUTATE everything: clear the selection, change the rep, lift "
              "the sphere, reset the camera, change the iso. Finally "
              "viewstate.load_view(app, path) and verify each piece came "
              "back — rep, sphere, iso, selection, camera. Report what did "
              "not survive.",
              stage=[{"path": "blob.mrc", "kind": "blob",
                      "shape": (64, 64, 64)}],
              anchor=k01m,
              expect={"models": 1, "volumes": 1}),

        _spec("k02-edits-reload", "Edits and labels survive a reload",
              f"Load {p('zn_site.pdb')}. Author a custom bond edit between "
              "the Zn and its nearest donor (app.add_edit_from_selection "
              "with explicit atoms), place a measurement and a marker. Then "
              "reload_viewport(). Verify afterward: model_edits still lists "
              "the bond, i_seqs resolve to the same atoms, the restraint is "
              "still applied (show_restraint_notations), the measurement "
              "and marker survived or are honestly documented as lost. "
              "Report what survived and what did not.",
              expect={"models": 1}),

        _spec("k03-mapcc-color", "Direct attribute coloring",
              f"Load {p('zn_site.pdb')} and the map blob.mrc from this "
              "directory as a group. Call app.color_model_by_mapcc "
              "DIRECTLY (not through set_model_color) — verify the model "
              "actually recolors per-residue against the map and status "
              "reports the attribute. Then call app.color_model_by_hotspots "
              "directly after running hotspots, same check. Direct calls "
              "used to silently no-op when the color mode wasn't preset "
              "(h04) — confirm each direct call works now.",
              stage=[{"path": "blob.mrc", "kind": "blob",
                      "shape": (96, 96, 96)}],
              anchor=p('zn_site.pdb'),
              expect={"models": 1, "volumes": 1}),

        _spec("k04-tug-drag", "Refine-drag lifecycle",
              f"Load {p('zn_site.pdb')}. Drive the refine-drag protocol the "
              "frontend sends: app._on_tug('model-1','arm',-1,None), then "
              "'begin' with a real atom index, 'move' with a target a few "
              "Angstrom away, more 'move's, then 'end'. Verify the atom "
              "actually moved (compare get_sites_cart before/after), the "
              "model didn't corrupt, and job state stayed clean. Then end "
              "on a framed figure. This is the same entry the websocket "
              "delivers to — treat it as the protocol.",
              expect={"models": 1}),

        _spec("k05-spatial-select", "Spatial selection chains",
              f"Load {p('3nir.pdb')}. Build selections through "
              "select_by_expression: residues_within(6, resname CYS), "
              "within(4, chain A), then a compound like 'chain A and "
              "resseq 40:60 and not resname PRO'. Verify each selection's "
              "atom count against the hierarchy (session.model.selection "
              "gives the same mask — cross-check a couple of indices), "
              "focus each, and end on a figure of the last compound "
              "selection highlighted.",
              expect={"models": 1}),

        _spec("k06-view-radius", "View radius and render prefs",
              f"Load {p('zn_site.pdb')} and the map blob.mrc from this "
              "directory as a group. Exercise app.set_view_radius — a small "
              "radius should drop far density; restore with None. Then "
              "push render prefs for a figure: session.set_perf_prefs("
              "pixelScale=2, illumination=True) and produce a publication "
              "frame; verify the saved PNG is at the larger pixel scale.",
              stage=[{"path": "blob.mrc", "kind": "blob",
                      "shape": (96, 96, 96)}],
              anchor=p('zn_site.pdb'),
              expect={"models": 1, "volumes": 1}),

        _spec("k07-write-display", "write_object on a derived map",
              f"Load {p('zn_site.pdb')} and the map blob.mrc from this "
              "directory as a group. Mask the map to ~10 Å around the model "
              "(set_volume_mask), then set_volume_box around the model. Now "
              "app.write_object the volume — inspect what was written "
              "(full original grid, masked grid, or boxed grid?) and "
              "report whether the semantics are honest and documented.",
              stage=[{"path": "blob.mrc", "kind": "blob",
                      "shape": (96, 96, 96)}],
              anchor=p('zn_site.pdb'),
              expect={"models": 1, "volumes": 1}),

        _spec("l01-xray-demo", "Synthetic reflections phasing lifecycle",
              "Call app.load_xray_demo(d_min=2.5) — it synthesizes (or "
              "fetches) an MTZ for the sample structure, adds a reflections "
              "object and phases maps. Verify status() lists a reflections "
              "entry, that phased volumes appear and are grouped with the "
              "model, and that app.update_maps(rid) re-phases cleanly. "
              "Check the difference map carries an honest negative contour. "
              "Then remove_reflections and confirm the phased maps go with "
              "it — or report what actually happens.",
              expect={"models": 1, "volumes": 1, "reflections": 1}),

        _spec("l02-conformers", "Alternate conformer switching",
              f"Load {p('3nir.pdb')} — it has altlocs. Inspect "
              "app.model_conformers(mid), then app.set_model_conformer to "
              "each named conformer and None. Verify get_sites_cart "
              "actually changes between conformers (coordinates are the "
              "contract, not a label), status() reports the chosen "
              "conformer, and a bogus conformer name fails honestly. "
              "End on a figure of one alternate conformer.",
              expect={"models": 1, "conformer_set": True}),

        _spec("l03-perf-capture", "Performance capture lifecycle",
              f"Load {p('zn_site.pdb')}. app.start_perf_capture(), drive a "
              "real drag (app._on_tug arm/begin/move/end — same protocol "
              "k04 used), then app.stop_perf_capture with an on_saved "
              "callback — verify a JSON file actually lands with frame "
              "samples. Then a second capture with NO drag: does stop "
              "report 'nothing recorded' honestly, or write an empty log? "
              "Report which.",
              expect={"models": 1}),

        _spec("l04-picked-save", "Picked selection through a saved view",
              f"Load {p('zn_site.pdb')}. Build a scene selection through "
              "the picking API (app.select_picked_atom and/or "
              "toggle_picked_residue — the same entry the viewport's "
              "clicks feed), measure_selection('distance'), add a marker. "
              "save_view, then load_view — does the scene selection come "
              "back (status's selection map, not just a highlight layer)? "
              "Do the measurement primitive and marker survive? Report "
              "exactly what persists and what does not.",
              expect={"models": 1, "selection_nonempty": True}),

        _spec("l05-model-demo", "Animated demo lifecycle",
              "Load a scripted demo: app.load_model_demo('morph') (or "
              "another from pxviewer.demos.list_demos()). Verify "
              "get_sites_cart actually advances between samples — the "
              "Player must drive real coordinate frames, not just claim "
              "to. Then app.stop_demo() mid-animation and confirm frames "
              "stop arriving and job state is clean. Report what status() "
              "shows during the run.",
              expect={"models": 1}),

        _spec("l06-measure-values", "Measurement numeric correctness",
              f"Load {p('zn_site.pdb')}. measure_selection with explicit "
              "atoms for distance, angle and dihedral — then compute the "
              "same values by hand from session.model.get_sites_cart() "
              "(numpy geometry: norms, arccos of dot products, the "
              "dihedral atan2). Every app value must match the hand "
              "computation to float noise. Check angle vertex order "
              "semantics ([a,b,c] measures at b), and that a malformed "
              "atom list (1 atom for a dihedral, out-of-range index) "
              "fails honestly. List the primitives status() reports.",
              expect={"models": 1, "primitives": 1}),

        _spec("m01-edits-phil", "Hand-written restraint edits file",
              f"Load {p('zn_site.pdb')} and apply the shipped edits file "
              f"{p('zn_site_edits.phil')} — find the verb "
              "(api.find('edits') — it loads a phenix geometry_restraints "
              ".phil). Verify app.model_edits(mid) reports the Zn-water "
              "bond with distance_ideal 2.1 / sigma 0.05, the restraint "
              "shows in the geometry layer, and re-exporting the edits as "
              "phil round-trips the entry. Then a malformed phil (hand it "
              "a syntax error or a selection matching no atom) must fail "
              "honestly — report exactly which error path each takes.",
              expect={"models": 1, "edits": 1}),

        _spec("m02-headless-parity", "Headless AppCore semantic parity",
              "This app is the desktop build; the SAME semantic API must "
              "work headless. In a subprocess, spawn python with "
              "PXVIEWER_HEADLESS=1, construct pxviewer.appcore.AppCore "
              "directly (app = AppCore(port=0); app._webapp.start()), "
              f"load {p('zn_site.pdb')}, and drive a semantic loop: "
              "select_by_expression, set_model_representation, "
              "measure_selection, model_edits — verifying each returns the "
              "same answers the desktop gives (coordinate diffs, selection "
              "counts, measurement values). Report any verb that exists "
              "on one side but not the other, or returns differently.",
              expect={"models": 1}),

        _spec("m03-selection-grammar", "Selection grammar edge cases",
              f"Load {p('3nir.pdb')} (has altlocs) — put the selection "
              "grammar through its edge cases via app.select_by_expression "
              "and session.model.selection (must agree on atom count): "
              "altloc selectors ('altloc A'), 'resseq 40:60', 'resid' with "
              "icodes if present, 'element' symbols, negative indices if "
              "the grammar allows, 'within'/'residues_within' at boundary "
              "radii (4.0 vs 4.0001), 'not' precedence, parentheses, "
              "selection naming water/hetero/backbone. For every accepted "
              "expression the two paths must return the SAME index set; "
              "every malformed expression must fail the same way on both.",
              expect={"models": 1, "selection_nonempty": True}),

        _spec("m04-camera-truth", "Camera state truthfulness",
              f"Load {p('zn_site.pdb')}. The camera is async — interrogate "
              "session.camera_state() during and after transitions: "
              "session.focus(atom_sel, frame=True) then read camera_state "
              "immediately vs after settling (does it report the "
              "transition TARGET or the stale in-flight state?). "
              "orient_camera with explicit up/direction/extents: verify "
              "the drawn frame matches what was asked (screenshot + "
              "camera_state read-back). set_camera with malformed states "
              "(nan, wrong arity, zero radius) must fail honestly — j04 "
              "added validation, confirm it holds. Report any state "
              "reported that was never the real camera.",
              expect={"models": 1}),

        _spec("m05-mcp-surface", "MCP tool catalog",
              "Enumerate every MCP tool this server exposes (the helper "
              "calls python/status/ping — find the full catalog via "
              "tools/list on the HTTP endpoint at port 8753). Call each "
              "read-only tool and check the result shape matches what its "
              "schema/docstring promises. Then probe error paths: python "
              "exec with a syntax error, a raise, a print; save_screenshot "
              "with a bad path; unknown tool name. Every error must come "
              "back as a structured MCP error or honest result — never a "
              "hang, never a silent empty reply.",
              expect={"models": 1}),

        _spec("m06-kinemage-io", "Kinemage and validation markup round trip",
              f"Load {p('zn_site.pdb')}. Run app.run_validation (or "
              "find the verb via api.find('validation')) — probe dots, "
              "clashes, rotamer markup appear on named channels "
              "(session.show_markup). Then inspect pxviewer.kinemage "
              "directly: parse the module's primitive kinds, write a small "
              "kinemage by hand through the session's markup channel, and "
              "verify each kind draws (screenshot pixel check per kind). "
              "Check channel isolation — clearing one channel must leave "
              "the others drawn.",
              expect={"models": 1}),

        _spec("n01-active-session", "Active model failover and rebinding",
              f"Load {p('zn_site.pdb')} and {p('1ubq.pdb')} and "
              f"{p('3nir.pdb')}. The kernel `session` var re-binds to the "
              "active model on switch — verify: api.find('active') for the "
              "switch verb, then check session's model identity follows "
              "each switch (atom counts differ: 32/660/1026). Select on the "
              "active model only — does select_by_expression ever write to "
              "a hidden model's selection? Remove the ACTIVE model: does "
              "the session var rebind to a live model or point at a stopped "
              "session that raises? Does status() report a coherent active "
              "id? Pick like a user: app picking APIs should only ever "
              "target the active model. Finally: with all models removed, "
              "does a selection API fail honestly rather than reference a "
              "ghost?",
              expect={"models": 0}),

        _spec("n02-api-catalog", "The advertised API surface vs reality",
              "The MCP api map and api.find are the contract agents program "
              "against — verify every advertised verb exists and accepts its "
              "documented signature. Enumerate api.* (the categorized map): "
              "for each entry, getattr the verb on app/session and call it "
              "with the documented arg count (help() each signature). Any "
              "advertised verb that doesn't exist, raises TypeError on the "
              "documented args, or raises NotImplemented is a BUG. Reverse "
              "check: public methods on app/session NOT in the api map — "
              "are they intentionally hidden (underscore/private) or "
              "undocumented surface? Load "
              f"{p('zn_site.pdb')} first so verbs have state to answer.",
              expect={"models": 1}),

        _spec("n03-volume-position", "Volume repositioning semantics",
              f"Load {p('zn_site.pdb')} and the staged map file posmap.mrc "
              "from this directory — find set_volume_position "
              "(api.find('position')). Move the map by a known offset "
              "(e.g. +10, 0, 0 A): verify the served grid origin shifts "
              "(app.map_for_model or the volume entry's transform), the "
              "screenshot changes, and iso/clip state survives the move. "
              "Then: does within() between the moved map's region and model "
              "atoms reflect the MOVE (positions are semantic, not just "
              "draw)? Save a view, reload, and check the position persists. "
              "Non-finite or wrong-arity offsets must fail honestly.",
              stage=[{"path": "posmap.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              anchor=p("zn_site.pdb"),
              expect={"models": 1, "volumes": 1}),

        _spec("n04-minimize-map", "Minimize into density",
              f"Load {p('zn_site.pdb')} plus the staged map file minmap.mrc "
              "from this directory. api.find('minimize') — geometry-only "
              "minimize vs a map-restrained one (app.minimize_model? "
              "check for a map/density arg or a with-map variant). Move an "
              "atom deliberately out of density (set_sites_cart + "
              "session.push), run the map-restrained minimize, verify it "
              "moves the atom TOWARD the density (compare final distance "
              "to the map's peak vs the displaced distance — compute the "
              "peak position from the grid). Verify job_state reports the "
              "run, stop mid-run leaves a sane conformation, and status() "
              "doesn't claim idle while coordinates stream.",
              stage=[{"path": "minmap.mrc", "kind": "blob", "shape": (96, 96, 96)}],
              anchor=p("zn_site.pdb"),
              expect={"models": 1, "volumes": 1}),

        _spec("n05-multi-object-view", "Saved view with a crowded scene",
              f"Load {p('zn_site.pdb')}, {p('1ubq.pdb')}, and the staged "
              "volume scenemap.mrc from this directory — hide one model, "
              "color another, clip the volume to a slab, add a marker and "
              "a distance primitive, "
              "select atoms on BOTH models, orient the camera. save_view, "
              "clear_all (or reload), load_view — then diff EVERYTHING: "
              "object count/order/ids, each model's rep+color+visibility, "
              "volume iso/clip, selections per model, marker, primitive, "
              "camera. Any field that silently reverted to default is a "
              "BUG — multi-object restore is where k01's fixes get stressed.",
              stage=[{"path": "scenemap.mrc", "kind": "blob", "shape": (64, 64, 64)}],
              expect={"models": 2, "volumes": 1, "markers": 1,
                      "primitives": 1}),

        _spec("n06-cli-surface", "Command-line entry honesty",
              "Probe the CLI surface (python -m pxviewer / the pxviewer "
              "script): --help lists real flags; invalid flag → nonzero "
              "exit + usage, not a traceback; pxviewer mcp serves on a "
              "port and answers tools/list (spawn it, probe, kill); a "
              "nonexistent file arg fails with a named error; "
              "PXVIEWER_HEADLESS=1 pxviewer desktop refuses or adapts "
              "honestly rather than crashing on missing display. Repo "
              "checkout at /Users/user/software/pxviewer, env python at "
              "/opt/homebrew/Caskroom/miniforge/base/envs/pxviewer/bin/python.",
              expect={}),

        _spec("o01-value-domain", "Attribute scale persistence",
              f"Load {p('3nir.pdb')}. Color the model by B-factor through "
              "the attribute/coloring path, then find the domain verbs "
              "(api.find('domain')). Set a deliberately narrow model value "
              "domain, change representation, and reload the viewport: the "
              "chosen domain must survive both. fit_model_value_domain then "
              "reset_model_value_domain must move and restore the recorded "
              "range. Save a view with a custom domain and reload it — the "
              "saved attribute/domain must come back rather than the "
              "default. Repeat once for occupancy and confirm B-factor's "
              "stored range is not reused. Malformed domains (hi <= lo or "
              "NaN) must be refused or warned, not silently accepted.",
              expect={"models": 1}),

        _spec("o02-localres-halves", "Local resolution from staged half-maps",
              "Load the staged full.mrc only — half1.mrc and half2.mrc are "
              "inputs to the calculation, not scene objects. Find the "
              "local-resolution verbs and run compute_resolution_map on the "
              "full map; poll job_state until it finishes. Verify "
              "colorable_volumes still names only the drawable map, "
              "resolution_map_for returns a pinned hidden map, and "
              "is_colored_by_resolution is true. Toggle "
              "set_color_by_resolution off/on, set a custom localres domain, "
              "fit and reset it, and set a deliberate downsample. Reload "
              "the viewport and verify the colored surface state survives. "
              "Remove the pinned resolution map directly: the parent must "
              "unpin and uncolor honestly. Compute it again so the final "
              "frame is colored; a missing half-map path must fail loudly.",
              stage=[{"path": "full.mrc", "kind": "blob",
                      "shape": (64, 64, 64), "seed": 7},
                     {"path": "half1.mrc", "kind": "blob",
                      "shape": (64, 64, 64), "seed": 8},
                     {"path": "half2.mrc", "kind": "blob",
                      "shape": (64, 64, 64), "seed": 9}],
              expect={"volumes": 1, "grid_deliberate": True}),

        _spec("o03-negative-state", "Difference-map control persistence",
              "Load staged signmap.mrc. Give the difference map a "
              "deliberate pair of contours: positive surface and negative "
              "mesh with distinct colors and opacities. Toggle "
              "negative_visible off and back on; set and clear the volume "
              "scroll target. Save a view, mutate every contour field, then "
              "load it back and diff volume_appearance: positive and "
              "negative iso/style/color/opacity/visibility must all return. "
              "Reload the viewport once more and confirm the negative side "
              "is still drawn. Invalid styles, NaN levels and out-of-range "
              "opacity must fail honestly, not leave a half-applied state.",
              stage=[{"path": "signmap.mrc", "kind": "diff",
                      "shape": (64, 64, 64)}],
              expect={"volumes": 1, "negative_visible": True}),

        _spec("o04-marker-ligand", "Marker-driven ligand placement",
              f"Load {p('1ubq.pdb')} and staged fitmap.mrc as a group. Place "
              "a marker at the model centroid, then use "
              "fit_ligand_at_marker with monomer GOL and a small trial "
              "count; poll job_state until the build finishes. Verify the "
              "marker is consumed, a second model appears with coordinates "
              "near the marker/density, the new session works, and "
              "unknown_ligands reports clean. Export the ligand's "
              "coordinates/restraints and confirm both files land. A bogus "
              "monomer code and malformed SMILES input must fail honestly "
              "without adding an object. End with the placed ligand and "
              "its map context framed.",
              stage=[{"path": "fitmap.mrc", "kind": "blob",
                      "shape": (64, 64, 64)}],
              anchor=p("1ubq.pdb"),
              expect={"models": 2, "volumes": 1}),

        _spec("o05-hotspot-field", "Hotspot field lifecycle",
              f"Load {p('zn_site.pdb')}. Run compute_hotspots and wait for "
              "job_state to settle. Set the threshold/opacity low enough "
              "for this clean test model's field to draw, then turn on the "
              "3-D field as a cloud, switch cloud quality and "
              "threshold/opacity; switch to the contour style and back so "
              "only one field representation is ever live. Use "
              "set_hotspot_field_metric('combined') and "
              "confirm an unavailable metric fails honestly. Reload the "
              "viewport while the cloud is up — the field must be replayed "
              "without a recompute. Turn the field off and verify no stray "
              "volume or session overlay remains. Leave the model colored "
              "by hotspots for the final frame.",
              expect={"models": 1}),

        _spec("o06-group-removal", "Whole-group unload semantics",
              f"Load {p('1ubq.pdb')} and staged groupmap.mrc together with "
              "load_files so they form a manager-backed group. Verify "
              "pairable() excludes them, pair_model_with_map refuses a "
              "second pairing, and alignable() and group_mmm() agree. "
              "Then remove_group "
              "the whole group: every member, the group's manager and any "
              "active-session reference must go together. Check "
              "pairable(), alignable(), status(), and session_for() on the "
              "removed ids for stale ghosts. remove_group on the stale id "
              "must not crash. Finally load "
              f"{p('zn_site.pdb')} alone and end on a clean figure of it.",
              stage=[{"path": "groupmap.mrc", "kind": "blob",
                      "shape": (64, 64, 64)}],
              anchor=p("1ubq.pdb"),
              expect={"models": 1, "volumes_exact": 0}),

        _spec("p01-attribute-controls", "Live attribute coloring controls",
              f"Load {p('3nir.pdb')}. Exercise session.set_attribute with a "
              "length-N float array including NaNs, attributes(), "
              "load_attribute_text from a temp file, and color_by with an "
              "explicit finite domain and a subset selection. Verify the "
              "representation spec names the attribute and domain. Wrong-"
              "length values, unknown attributes, unreadable text files, "
              "and malformed domains (NaN, infinite, hi <= lo) must all "
              "fail before mutating state. Check the same honesty for "
              "focus(distance=nan), zoom_view(nan), add_representation "
              "opacity=nan, and primitive opacity=nan. Finish on the "
              "working custom attribute coloring.",
              expect={"models": 1}),

        _spec("p02-attribute-cif", "Attribute CIF round trip",
              f"Load {p('1ubq.pdb')}. Register two custom per-atom "
              "attributes (one with NaNs), plus one supplied inline to "
              "session.write_cif. Write an mmCIF, then read it back with "
              "session.load_attributes and compare every value by atom "
              "identity. Repeat a subset write/read through write_cif's "
              "attribute list. Unknown attribute names and an unwritable "
              "path must fail without pretending a file or attribute was "
              "produced. The final model should be colored by one imported "
              "attribute.",
              expect={"models": 1}),

        _spec("p03-overlay-replay", "Explicit interaction overlay lifecycle",
              f"Load {p('zn_site.pdb')}. Use session.set_interactions with "
              "both a kind->pairs mapping and tuple/dict forms, including "
              "aliases; set_clashes; then show_probe_dots on the contact "
              "and clash channels. Unknown interaction kinds, self or "
              "out-of-range pairs, malformed dot rows, and bad channels "
              "must fail honestly. Reload the viewport and confirm "
              "interactions, clashes, and both dot channels replay from "
              "session state. Clear one dot channel and confirm the other "
              "stays; clear clashes/interactions and verify the state is "
              "empty rather than merely hidden.",
              expect={"models": 1}),

        _spec("p04-map-window", "Live map window and real-space difference",
              f"Load {p('1ubq.pdb')} and staged boxmap.mrc together so the "
              "pair is manager-backed. Run compute_real_space_difference "
              "and wait for the new difference volume to appear in the "
              "model's group; verify it is styled as a difference map. On "
              "the model session, stream show_map_box from the paired map "
              "manager with explicit level, colors, and style, reload the "
              "viewport, and verify the box is replayed. Invalid level "
              "(NaN/<=0), style, and malformed colors must fail before "
              "they replace the existing box. clear_map_box must clear the "
              "replay state too.",
              stage=[{"path": "boxmap.mrc", "kind": "diff",
                      "shape": (48, 48, 48), "seed": 11}],
              anchor=p("1ubq.pdb"),
              expect={"models": 1, "volumes": 2}),

        _spec("p05-selected-hide", "Hide/show selected atoms across models",
              f"Load {p('3nir.pdb')} and {p('zn_site.pdb')}. Make real "
              "selections on both sessions, call app.hide_selected, and "
              "verify each model's hidden-atom state and drawn "
              "representation changed only for its own indices. Call "
              "show_selected and verify the state unwinds. Remove one "
              "selected model: its selection, hidden atoms, session and "
              "viewport references must not linger or affect the other "
              "model. hide_selected/show_selected with no selection must "
              "report honestly rather than corrupting model state.",
              expect={"models": 1}),

        _spec("p06-volume-file-cycle", "Map file write/read/reload lifecycle",
              "Load staged reloadmap.mrc with app.add_map_file so the path "
              "goes through the volume-data loader. Verify status() and "
              "volume_appearance() agree on the new object. app.write_object "
              "it to a .ccp4 in this directory, add that file again, and "
              "compare the served grid against the first volume. Bad kind, "
              "bad object id, and a misleading output extension must fail "
              "without writing. Call session.reload_volume on the live ref "
              "and a stale ref: the live one must update honestly and the "
              "stale one must fail rather than queueing a viewer wait. "
              "Remove the first volume and verify no stale replay commands "
              "remain.",
              stage=[{"path": "reloadmap.mrc", "kind": "blob",
                      "shape": (48, 48, 48), "seed": 12}],
              expect={"volumes": 1}),

        _spec("q01-clip-sphere-controls", "Model and map clip controls",
              f"Load {p('3nir.pdb')} and staged clipmap.mrc. Exercise "
              "set_model_clip, set_model_sphere, model_sphere_state, "
              "set_volume_clip, set_volume_sphere, volume_sphere_state, "
              "set_volume_radius, and set_view_radius. Valid slabs, sphere "
              "modes, and positive finite radii must update state and send "
              "the composed clip. NaN/infinite, reversed or out-of-range "
              "slabs, unknown sphere modes, and non-positive radii must "
              "raise without changing entry state or queued wire commands.",
              stage=[{"path": "clipmap.mrc", "kind": "blob",
                      "shape": (48, 48, 48), "seed": 13}],
              expect={"models": 1, "volumes": 1}),

        _spec("q02-pick-measure-navigation", "Picking, focus, and measurement",
              f"Load {p('3nir.pdb')}. Use select_picked_atom and "
              "toggle_picked_residue at atom and residue granularity, "
              "select_by_expression, selection_description, "
              "highlight_atoms_in, focus_atoms_in, and measure_selection "
              "for distance/angle/dihedral. Verify returned expressions and "
              "measurement values. Unknown measurement kinds, wrong arity, "
              "non-integral or out-of-range atom indices, malformed "
              "granularity, and stale model ids must fail honestly without "
              "replacing the selection or adding a primitive.",
              expect={"models": 1}),

        _spec("q03-edit-registry", "Custom restraint edit lifecycle",
              f"Load {p('zn_site.pdb')}. Author bond, angle, and dihedral "
              "edits with add_edit_from_selection using explicit atom "
              "indices and sigma where supported. Inspect model_edits, "
              "remove one edit, clear the rest, then save_edits and "
              "load_edits through a temp file. Unknown kinds, wrong arity, "
              "duplicate/self atoms, out-of-range indices, non-finite "
              "sigma, malformed edit files, and unwritable paths must fail "
              "without corrupting the stored edit scope.",
              expect={"models": 1}),

        _spec("q04-appearance-defaults", "Model appearance defaults and types",
              f"Load {p('3nir.pdb')}. Inspect model_structure_types, "
              "model_conformers, and model_appearance. Exercise "
              "set_model_representation, set_model_color, "
              "set_model_type_hidden, set_model_conformer, "
              "set_default_model_representation, and set_default_model_show. "
              "Load zn_site.pdb afterwards and verify defaults apply only "
              "to the new model. Unknown reps, colors, type labels, "
              "conformers, and default labels must fail honestly and leave "
              "existing appearance/default state unchanged.",
              expect={"models": 2}),

        _spec("q05-drag-controls", "Refine-drag and map-update controls",
              f"Load {p('zn_site.pdb')}. Exercise set_tug_enabled, "
              "set_tug_into_density, set_tug_diagnostics, set_tug_strength, "
              "set_tug_settle_seconds, set_tug_continuous, set_tug_scope, "
              "set_update_maps_after_drag, and set_live_difference_map. "
              "Valid controls must persist their normalized values. NaN/"
              "infinite strengths or times, negative times, unknown scope "
              "modes, non-positive radii, negative or non-integral flanks "
              "must raise without changing stored drag state.",
              expect={"models": 1}),

        _spec("q06-validation-controls", "Validation and probe channel toggles",
              f"Load {p('zn_site.pdb')}. Exercise run_validation with an "
              "empty explicit selection and a bounded fast validator set, "
              "job_state/job_errors, set_validation_markers for a real key, "
              "and set_probe_channel for contacts and clashes after cached "
              "dots exist. Unknown validation keys, unknown marker keys, "
              "unknown probe channels, and channel bools must fail honestly. "
              "Toggling one channel must preserve the other and model "
              "selection/active state.",
              expect={"models": 1}),

        _spec("r01-marker-lifecycle", "Marker registry and placement",
              f"Load {p('zn_site.pdb')}. Place finite markers with "
              "place_marker, toggle them with set_marker_visible, move one "
              "through _on_marker_move, and remove/clear them. Malformed "
              "positions, non-finite coordinates, malformed snapped atom "
              "indices, missing marker ids, and None ids must fail honestly "
              "without changing the marker list or viewer replay state.",
              expect={"models": 1}),

        _spec("r02-residue-navigation", "Residue and object navigation",
              f"Load {p('3nir.pdb')}. Exercise focus_residue, "
              "advance_residue, step_next, select_object, zoom_view, and "
              "orient_camera. Valid residue names and steps must select and "
              "move in order. Malformed chain/resid types, non-integral or "
              "boolean steps, a zero or non-integral zoom direction, and "
              "malformed camera vectors/radius must fail without changing "
              "selection, active model, or camera replay state.",
              expect={"models": 1}),

        _spec("r03-restraint-notations", "Geometry-row viewer notations",
              f"Load {p('zn_site.pdb')}. Author enough edits to exercise "
              "show_restraint_notations with bond/angle/dihedral rows, then "
              "replace and clear the notation primitives. Unknown kinds, "
              "malformed spec tuples, and non-integral/out-of-range atom "
              "indices must fail before drawing or changing the selection.",
              expect={"models": 1}),

        _spec("r04-viewport-diagnostics", "Background and render diagnostics",
              f"Load {p('1ubq.pdb')}. Exercise set_background and "
              "background_color, set_perf_prefs for overlay, pixelScale, post, "
              "and illumination, and start/stop_perf_capture against the live "
              "viewport. Valid settings must reach the viewer and restore. "
              "Malformed colors, unknown preference keys, and non-finite or "
              "non-positive pixel scales must fail before replay state.",
              expect={"models": 1}),

        _spec("r05-workdir-scroll-target", "Download target and wheel target",
              f"Load {p('zn_site.pdb')} and staged wheelmap.mrc. Exercise "
              "set_volume_scroll_target, set_work_dir, work_dir, and "
              "fetch_and_load argument validation without contacting the "
              "network. A stale volume id must not silently clear the wheel "
              "target. A file path or malformed work directory and unknown "
              "fetch entities must fail before changing settings or starting "
              "a job.",
              stage=[{"path": "wheelmap.mrc", "kind": "blob",
                      "shape": (32, 32, 32), "seed": 14}],
              expect={"models": 1, "volumes": 1}),

        _spec("r06-session-id-lifecycle", "Session-owned object ids",
              f"Load {p('3nir.pdb')}. On the model's LiveSession, add and "
              "remove a representation and a measurement primitive by id, "
              "toggle marker/tug/focus-surroundings modes, and verify replay "
              "state tracks the live objects. Removing an unknown "
              "representation or primitive id must fail instead of quietly "
              "sending a no-op removal as if it succeeded.",
              expect={"models": 1}),

        _spec("s01-boolean-controls", "Boolean mode controls",
              f"Load {p('zn_site.pdb')} and staged wheelmap.mrc. Exercise "
              "session.set_tug_mode, set_focus_surroundings, set_marker_mode, "
              "set_computed_interactions, set_structure_visible, volume "
              "visibility and negative-visibility controls, localres "
              "visibility, and the AppCore booleans for model/volume "
              "visibility and drag/update-map/live-difference modes. Genuine "
              "booleans must toggle and replay. Strings, numbers, None and "
              "other non-bool values must fail before changing replay or "
              "object state — never become truthy/falsy coercions.",
              stage=[{"path": "wheelmap.mrc", "kind": "blob",
                      "shape": (32, 32, 32), "seed": 15}],
              expect={"models": 1, "volumes": 1}),

        _spec("s02-live-wire-events", "Client event truthfulness",
              f"Load {p('3nir.pdb')}. Register LiveSession selection, "
              "measurement, pick, tug, and marker handlers, then feed "
              "_on_message malformed mouse-selection, measure, pick, tug, "
              "and marker JSON events. Bad atom indices (bool/float/string/"
              "out-of-range), non-list payloads, missing kinds, malformed "
              "targets, and malformed marker positions/ids must not update "
              "mouse_selection, fire handlers, or alter replay state. Valid "
              "events must still reach the handlers and preserve click order.",
              expect={"models": 1}),

        _spec("s03-markup-payloads", "Validation markup wire payloads",
              f"Load {p('zn_site.pdb')}. Exercise session.show_markup and "
              "clear_markup with valid kinemage primitive dicts on separate "
              "channels, then malformed channel ids, non-sequence primitives, "
              "unknown primitive kinds, missing geometry keys, malformed "
              "colors, and non-finite coordinates. Every malformed payload "
              "must fail before a wire/replay mutation; channel isolation and "
              "valid payloads must survive.",
              expect={"models": 1}),

        _spec("s04-selection-boundaries", "Selection call boundaries",
              f"Load {p('1ubq.pdb')}. Exercise select_by_expression, "
              "select_object, select_picked_atom, toggle_picked_residue, "
              "highlight_atoms_in, focus_atoms_in, and clear_selection. Valid "
              "calls select/focus and report honest counts/expressions. "
              "Non-string expressions, malformed object ids, malformed flag "
              "values, bool/fractional atom indices, and malformed index "
              "sequences must fail or no-op explicitly without changing "
              "selection, active model, camera, or clip state.",
              expect={"models": 1, "selection_nonempty": True}),

        _spec("s05-load-call-boundaries", "Load call shapes and grouping",
              f"Load {p('zn_site.pdb')} normally, then exercise load_file and "
              "load_files with valid model/map paths. Strings passed where a "
              "path list belongs, empty lists, None, unsupported suffixes, "
              "nonexistent paths, multiple models in one group, and malformed "
              "path entries must fail before partial loading or group/state "
              "mutation. A valid model+map load_files call must still form "
              "one manager-backed group.",
              stage=[{"path": "groupmap.mrc", "kind": "blob",
                      "shape": (32, 32, 32), "seed": 16}],
              expect={"models": 2, "volumes": 1}),

        _spec("s06-request-paths", "Query timeouts and output paths",
              f"Load {p('3nir.pdb')}. Exercise session.ping, camera_state and "
              "screenshot timeouts plus app.save_screenshot output paths. "
              "Non-numeric, boolean, negative, NaN or infinite timeouts must "
              "fail before queueing a viewer request. A missing/empty or "
              "directory screenshot path must fail before starting a job; a "
              "valid PNG path must save bytes and report success honestly.",
              expect={"models": 1}),

        _spec("t01-export-path-boundaries", "Export and edits paths",
              f"Load {p('zn_site.pdb')}. Exercise write_object, "
              "save_restraints_cif, export_ligand, load_edits and save_edits "
              "with valid files and malformed output/input paths. Missing "
              "parents, directories, unsupported suffixes, nonexistent "
              "inputs, empty paths and non-path values must fail honestly "
              "before opening a file or mutating edits; valid writes must "
              "round-trip.",
              expect={"models": 1}),

        _spec("t02-live-payload-boundaries", "Live payload schemas",
              f"Load {p('zn_site.pdb')}. Exercise session.push coordinate "
              "frames and changed lists, show_probe_dots, show_map_box, "
              "show_hotspot_volume, set_hotspot_anchors, show_localres_grid "
              "and set_markers with valid and malformed payloads. Non-finite "
              "coordinates, malformed grids, non-bytes payloads, bad marker "
              "schemas and malformed anchors must fail before replay or wire "
              "state changes; valid calls must still draw/replay.",
              expect={"models": 1}),

        _spec("t03-handler-lifecycle", "Callbacks and session lifecycle",
              f"Load {p('3nir.pdb')}. Exercise every LiveSession on_* "
              "registration plus wait_for_client/wait_for_selection and "
              "start/stop semantics. Non-callable handlers, malformed "
              "timeouts, invalid host/port values, double starts and sends "
              "after stop must fail honestly; valid handlers still receive "
              "well-formed client events and removal/stop does not fire "
              "them again.",
              expect={"models": 1}),

        _spec("t04-pairing-registry", "Pairing and group registry",
              f"Load {p('zn_site.pdb')} and staged pairmap.mrc. Exercise "
              "pair_model_with_map, align_paired_model_with_map, group_mmm, "
              "pairable, status, remove_group and stale ids. Malformed ids, "
              "kind names, booleans, duplicate pairings and non-finite "
              "alignment inputs must fail before registry/manager mutation; "
              "valid pairing, unpairing and grouped removal must keep "
              "status() truthful.",
              stage=[{"path": "pairmap.mrc", "kind": "blob",
                      "shape": (32, 32, 32), "seed": 17}],
              expect={"models": 1, "volumes": 1}),

        _spec("t05-reflection-map-boundaries", "Reflection and map calls",
              f"Load {p('1ubq.pdb')} and its reflections if available. "
              "Exercise make_maps, map_for_model, reflections_for_model, "
              "volume appearance/readback, box/downsample/mask controls and "
              "demo map calls. Unknown object ids, malformed paths, bad "
              "limits/resolution values and stale pairings must fail before "
              "jobs or scene mutation; valid map computation must pair "
              "honestly and report its grids.",
              expect={"models": 1}),

        _spec("t06-mcp-tool-boundaries", "MCP tool argument boundaries",
              f"Load {p('zn_site.pdb')}. Through the MCP tools, exercise "
              "python(timeout=...), save_screenshot(path), ping, status and "
              "reload_viewport. Non-string code, bool/string/zero/negative/"
              "NaN timeouts, malformed screenshot paths and wrong argument "
              "types must fail before kernel work, jobs, or filesystem "
              "writes; valid calls must report honest scene state.",
              expect={"models": 1}),

        _spec("u01-view-document-boundaries", "Saved-view file boundaries",
              f"Load {p('zn_site.pdb')}. Exercise viewstate.save_view and "
              "load_view with valid and malformed paths/documents. Non-path "
              "values, directories, missing parents, non-boolean bundle_data, "
              "bad JSON, wrong format/version and malformed object lists must "
              "fail before creating files or replacing the current scene; a "
              "valid saved view must still round-trip.",
              expect={"models": 1}),

        _spec("u02-attribute-io-boundaries", "Attribute and CIF boundaries",
              f"Load {p('zn_site.pdb')}. Exercise session.set_attribute, "
              "load_attribute_text, write_cif and color_by with valid and "
              "malformed names, values, paths and attribute payloads. "
              "Coercible strings/booleans, wrong lengths, missing files, "
              "directories and malformed mappings must fail before registry "
              "or filesystem mutation; valid attributes must color and "
              "round-trip.",
              expect={"models": 1}),

        _spec("u03-hotspot-import-boundaries", "Hotspot import controls",
              f"Load {p('zn_site.pdb')}. Exercise open_hotspot_volume, "
              "set_hotspot_field_metric, show_hotspot_field and "
              "set_hotspot_threshold/opacity with malformed paths, model ids, "
              "styles, metrics and numeric thresholds. Invalid calls must "
              "fail before concern/hotspot/model state changes or viewer "
              "commands; a valid imported field must still switch metric "
              "and style honestly.",
              expect={"models": 1}),

        _spec("u04-job-demo-boundaries", "Background and demo arguments",
              f"Load {p('zn_site.pdb')}. Exercise run_background, "
              "invoke_on_gui, stop_perf_capture, load_model_demo, "
              "load_ligand_fitting_demo, load_real_space_refinement_demo and "
              "fetch_map_model_pair with malformed work, callbacks, names, "
              "identifiers, flags, numeric limits and displacements. Bad "
              "arguments must fail before busy state, threads, jobs or scene "
              "mutation; valid work must report job_state honestly.",
              expect={"models": 1}),

        _spec("u05-session-factory-boundaries", "Session construction boundaries",
              f"Load {p('zn_site.pdb')}. Exercise LiveSession.from_model_file, "
              "from_sites, add_label and session_for/model/session accessors "
              "with malformed paths, sites, labels, text and ids. Bad "
              "arguments must raise typed errors before session/primitive "
              "state changes; valid factories and labels still work.",
              expect={"models": 1}),

        _spec("u06-object-lifecycle-boundaries", "Removal and lookup boundaries",
              f"Load {p('zn_site.pdb')} and staged pairmap.mrc. Exercise "
              "remove_model, remove_volume, remove_reflections, remove_group, "
              "set_active_model, session_for, model_mmm, map_for_model and "
              "reflections_for_model with malformed or stale ids. Bad calls "
              "must fail without silently no-oping or mutating registries; "
              "valid removals and lookups must keep status/group truth.",
              stage=[{"path": "pairmap.mrc", "kind": "blob",
                      "shape": (32, 32, 32), "seed": 17}],
              expect={"models": 1, "volumes": 1}),

        _spec("v01-app-kernel-boundaries", "App endpoint and kernel boundaries",
              "Exercise AppCore/Webapp endpoint construction and the direct "
              "kernel boundary: host/port/mcp_port/can_hide values, "
              "kernel_push mappings, and AppKernel execute/wait_ready/push "
              "arguments. Malformed endpoints, mappings, code and timeouts "
              "must fail before sockets, tempdirs, kernel work or namespace "
              "mutation; valid local endpoints and code still work.",
              expect={"models": 0, "nonblank": False}),

        _spec("v02-volume-data-boundaries", "VolumeData construction boundaries",
              "Exercise VolumeData.from_map_file/from_map_manager/from_numpy, "
              "write_map, split_map_model_manager, masked_map_copy and "
              "map_model_manager_from_files with malformed paths, managers, "
              "arrays, spacing, origins, names, map ids and radii. Bad inputs "
              "must fail before DataManager or filesystem work; valid maps "
              "must still round-trip and report placement honestly.",
              stage=[{"path": "gridmap.mrc", "kind": "blob",
                      "shape": (24, 24, 24), "seed": 23}],
              expect={"models": 0, "nonblank": False}),

        _spec("v03-grid-analysis-boundaries", "Grid analysis and wire encoders",
              "Exercise volume_io.sample_at_sites, encode_map_box, "
              "encode_hotspot_concern, encode_localres, "
              "real_space_difference_map and local_resolution_from_half_maps "
              "with malformed grids, sites, levels, domains, palettes, "
              "resolutions and reaches. Invalid inputs must fail typed errors "
              "before producing bytes/maps; valid outputs must keep finite "
              "payloads and correct shapes.",
              expect={"models": 0, "nonblank": False}),

        _spec("v04-reflection-data-boundaries", "ReflectionData and phasing boundaries",
              f"Load {p('1ubq.pdb')}. Exercise ReflectionData construction and "
              "from_file, phased_maps, LiveDifferenceMap.recompute/recompute_"
              "local/rescale, models_for_phasing, make_maps and update_maps "
              "with malformed paths, arrays, labels, ids, boxes and numeric "
              "arguments. Bad calls must fail before jobs, map mutation or "
              "registry changes; valid phasing must preserve group truth.",
              expect={"models": 1}),

        _spec("v05-ligand-workflow-boundaries", "Ligand and marker workflow arguments",
              f"Load {p('heme_site.pdb')}. Exercise arm_marker/place_marker, "
              "fit_ligand_at_marker, fit_ligand_from_smiles_at_marker, "
              "generate_ligand_restraints, save_restraints_cif and "
              "export_ligand with malformed marker ids, codes, SMILES, fit "
              "flags, trials, code lists and paths. Bad arguments must fail "
              "before jobs, marker consumption or files; valid calls remain "
              "honest.",
              expect={"models": 1, "markers": 1}),

        _spec("v06-optional-id-boundaries", "Optional and active-model id semantics",
              f"Load {p('zn_site.pdb')}. Exercise methods taking model ids "
              "where None either means the active model or is invalid: "
              "model_conformers, set_model_conformer, compute_real_space_"
              "difference, model_mmm, map_for_model, reflections_for_model, "
              "session_for and related appearance calls. Empty/false/unknown "
              "or malformed ids must obey the documented Optional contract "
              "and fail before state changes; valid active-model calls work.",
              expect={"models": 1}),

        _spec("w01-loader-path-boundaries", "Loader and sample path boundaries",
              "Exercise loader.file_kind, sample_structure_path and "
              "create_volume_file_view with malformed paths, traversal, "
              "unsupported suffixes and output directories. Bad inputs must "
              "fail before Path work, directory creation or file copies; valid "
              "sample/map paths still classify and stage honestly.",
              stage=[{"path": "stage.mrc", "kind": "blob",
                      "shape": (16, 16, 16), "seed": 29}],
              expect={"models": 0, "nonblank": False}),

        _spec("w02-edit-helper-boundaries", "Direct edit/PHIL helper boundaries",
              f"Load {p('zn_site.pdb')}. Exercise edits.edits_from_phil, "
              "entries/remove/new_entry/add_entry/selection_for_atom and "
              "geometry_value with malformed text, scopes, kinds, indices, "
              "selections, points and numeric arguments. Bad inputs must fail "
              "before mutating scope/model restraint state; valid authored "
              "bonds still round-trip.",
              expect={"models": 1}),

        _spec("w03-geometry-lookup-boundaries", "Geometry and monomer lookup boundaries",
              f"Load {p('zn_site.pdb')}. Exercise geometry.monomer_cif_path, "
              "geostd_monomer_path, GeometryRestraints category/row/origin/"
              "selection methods and build_geometry with malformed roots, "
              "resnames, categories, indices and selected sets. Bad inputs "
              "must fail before path traversal, proxy indexing or restraint "
              "work; valid lookups and rows stay correct.",
              expect={"models": 1}),

        _spec("w04-volume-document-boundaries", "Volume document helper boundaries",
              "Exercise volume.write_volume/read_volume, create_volume_view, "
              "create_volume_view_from_data, set_volume_color/opacity/style "
              "with malformed grids, paths, MVSJ documents, refs, colors, "
              "opacities and styles. Bad inputs must fail before file writes "
              "or document mutation; valid scenes still edit round-trip.",
              expect={"models": 0, "nonblank": False}),

        _spec("w05-probe-analysis-boundaries", "Probe and analysis payload boundaries",
              f"Load {p('1ubq.pdb')}. Exercise probe.probe_dots, "
              "probe_dots_split, split_dots, encode_dots and analysis."
              "ModelAnalysis/for_model with malformed models, flags, "
              "data managers and dot rows. Bad inputs must fail before "
              "probe/DataManager work or wire bytes; valid dot payload "
              "contracts stay exact.",
              expect={"models": 1}),

        _spec("w06-mcp-server-boundaries", "MCP attach and helper boundaries",
              "Exercise mcp_server.attach, _session, _normalized_timeout, "
              "_wait_ready, _blank_frame and _shot_frame with malformed app, "
              "ports, sessions, timeouts, frames and retry counts. Bad inputs "
              "must fail before threads, global app binding, viewport waits "
              "or screenshots; valid app endpoints still attach on loopback.",
              expect={"models": 0, "nonblank": False}),

        _spec("x01-web-serving-boundaries", "Web/app serving boundaries",
              "Exercise webapp request routing and appserver helpers with "
              "encoded traversal, malformed demo names, frontend paths, host, "
              "port, websocket URL and teardown callables. Bad inputs must "
              "fail before directories are created, files are served outside "
              "their roots, or server threads start; valid requests stay safe.",
              expect={"models": 0, "nonblank": False}),

        _spec("x02-fetch-download-boundaries", "Fetch and download boundaries",
              "Exercise fetch.describe/format_bytes/emdb metadata/fetch_entry "
              "with malformed entities, accessions, mirrors, work directories, "
              "flags, progress callbacks and timeouts. Bad inputs must fail "
              "before metadata requests, directory creation, file writes or "
              "network work; cached/valid calls keep their contracts.",
              expect={"models": 0, "nonblank": False}),

        _spec("x03-binary-cif-boundaries", "BinaryCIF and atom-array boundaries",
              "Exercise bcif number/string/category/encode/decode and "
              "data.AtomArrays/encode_bcif_arrays with malformed names, "
              "arrays, lengths, booleans, non-finite values and documents. "
              "Bad inputs must fail before bytes or misleading columns; valid "
              "payloads still round-trip exactly.",
              expect={"models": 0, "nonblank": False}),

        _spec("x04-analysis-collaborator-boundaries", "Analysis collaborator boundaries",
              "Exercise hydrogens.add_hydrogens, qscore.per_atom_qscore and "
              "minimize helpers with malformed models, managers, map data, "
              "callbacks, iteration counts, strides, tolerances and shell "
              "lists. Bad inputs must fail before tempdirs, cctbx work or "
              "coordinate mutation; valid objects still run.",
              expect={"models": 0, "nonblank": False}),

        _spec("x05-scene-builder-boundaries", "Scene and palette builder boundaries",
              "Exercise api.create_view/create_example_view, mvs_builder and "
              "palettes with malformed URLs, formats, component mappings, "
              "selectors, representations, colors and counts. Bad inputs must "
              "fail before composing state or returning misleading output; "
              "valid scenes and swatches stay exact.",
              expect={"models": 0, "nonblank": False}),

        _spec("x06-demo-console-boundaries", "Demo, player and console boundaries",
              "Exercise demos.run_demo/Player and console.AppKernel/"
              "EmbeddedConsole with malformed names, endpoints, frame rates, "
              "durations, namespaces, code and timeouts. Bad inputs must fail "
              "before sessions, servers, kernel clients or execution; valid "
              "helpers still behave truthfully.",
              expect={"models": 0, "nonblank": False}),

        _spec("y01-cli-entrypoint-boundaries", "CLI entrypoint boundaries",
              "Exercise __main__.main dispatch for create-view, serve-demo, "
              "volume-demo, live-volume-demo, model and desktop commands with "
              "malformed atom counts, frame rates, shapes, periods, paths and "
              "ports. Bad arguments must fail before sessions, servers, file "
              "creation or busy loops; valid dispatch still reaches helpers.",
              expect={"models": 0, "nonblank": False}),

        _spec("y02-volume-demo-boundaries", "Volume demo helper boundaries",
              "Exercise volume_demos.make_demo_grids/create_volume_demo/"
              "run_volume_demo/run_live_volume_demo with malformed names, "
              "grid shapes, voxel sizes, endpoints, serve flags and periods. "
              "Bad inputs must fail before grids, tempdirs, maps, sessions or "
              "server threads; valid demo files stay relative and finite.",
              expect={"models": 0, "nonblank": False}),

        _spec("y03-api-guide-boundaries", "API guide schema boundaries",
              "Exercise api_guide.build_groups/ApiGuide/find/full and its "
              "repr/html rendering with malformed classes, categories, group "
              "rows, titles, filter text and embedded markup. Bad inputs must "
              "fail before misleading introspection; valid rows and escaping "
              "stay exact.",
              expect={"models": 0, "nonblank": False}),

        _spec("y04-gpu-process-boundaries", "GPU and display process boundaries",
              "Exercise gpu.resolve_mode/configure/on_webgl_missing/"
              "on_renderer_unavailable/ensure_display with malformed modes, "
              "callbacks, finder/spawn hooks, timeouts and cache data. Bad "
              "inputs must fail before environment mutation, cache writes, "
              "process spawns or restarts; valid fake hooks still work.",
              expect={"models": 0, "nonblank": False}),

        _spec("y05-headless-viewport-boundaries", "Headless viewport boundaries",
              "Exercise browser.BrowserViewport/try_browser_viewport/load "
              "with malformed widths, heights, timeouts, URLs and keyword "
              "arguments. Bad inputs must fail before browser threads, "
              "subprocesses or navigation; missing optional Playwright remains "
              "an honest degraded viewport.",
              expect={"models": 0, "nonblank": False}),

        _spec("y06-desktop-helper-boundaries", "Desktop helper boundaries",
              "Exercise desktop icon names, range-slider values, index runs, "
              "label/source functions, file-manager reveals and event-filter "
              "callbacks with malformed names, paths, numbers, callbacks and "
              "sessions. Bad inputs must fail before file access, subprocesses "
              "or state mutation; valid helpers still behave.",
              expect={"models": 0, "nonblank": False}),

        _spec("z01-scene-url-boundaries", "Standalone scene URL boundaries",
              "Exercise api.create_view/create_example_view and "
              "mvs_builder.create_example_view with malformed URL values, "
              "titles, formats and component documents. Bad inputs must fail "
              "before composing MolViewSpec state or returning a misleading "
              "MVSJ document; valid builders stay byte-compatible.",
              expect={"models": 0, "nonblank": False}),

        _spec("z02-hotspot-field-boundaries", "Hotspot field boundaries",
              "Exercise hotspots severity colors/palettes, combine/score, "
              "residue_broadcast, severity_field, encode_severity_box and "
              "residue_rows with malformed values, models, norms, spacing, "
              "origins and limits. Bad inputs must fail before arrays, bytes "
              "or misleading rows; valid calibrated output stays exact.",
              expect={"models": 0, "nonblank": False}),

        _spec("z03-tug-zone-boundaries", "Tug zone boundaries",
              "Exercise tug.Tug and its zone helpers with malformed models, "
              "atom indices, modes, radii, flanks, selections, targets, "
              "weights, sigmas, steps, jiggles and callbacks. Bad inputs must "
              "fail before restraint or coordinate mutation; valid zones and "
              "moves still update honestly.",
              expect={"models": 0, "nonblank": False}),

        _spec("z04-validation-rollup-boundaries", "Validation rollup boundaries",
              "Exercise validation_events per_atom/per_atom_field/"
              "outlier_atoms/restrict/summarize/check_field_agreement with "
              "malformed events, atom counts, metrics, transforms, fills, "
              "indices, sampled fields, sites and limits. Bad inputs must fail "
              "before arrays or silent metric loss; valid aggregates stay exact.",
              expect={"models": 0, "nonblank": False}),

        _spec("z05-tutorial-schema-boundaries", "Tutorial schema boundaries",
              "Exercise tutorial.Step/Tutorial and loader helpers with "
              "malformed titles, text, steps, callbacks and sample names. Bad "
              "inputs must fail before coach state, callbacks or file lookup; "
              "valid tutorial factories still produce usable steps.",
              expect={"models": 0, "nonblank": False}),

        _spec("z06-viewstate-payload-boundaries", "Saved-view payload boundaries",
              "Exercise viewstate document validation and restore helpers with "
              "malformed object kinds/sources/data paths, markers, nested "
              "selection/representation indices, truthy flags and unbounded "
              "runs. Bad documents must fail before teardown, registry or "
              "wire mutation; valid views still restore exactly.",
              expect={"models": 0, "nonblank": False}),

        _spec("aa01-hotspot-event-boundaries", "Hotspot event boundaries",
              "Exercise the separable hotspots events/load/extract adapters "
              "with malformed model paths, model objects, metrics, flags, dot "
              "payloads and event records. Bad inputs must fail before temp "
              "files, reduce2, probe work or misleading events; valid adapters "
              "stay compatible.",
              expect={"models": 0, "nonblank": False}),

        _spec("aa02-concern-calibration-boundaries", "Concern calibration boundaries",
              "Exercise hotspots concern transforms and event conversion with "
              "malformed anchors, probabilities, metadata, qscore records, "
              "resolutions, expected values and saturation widths. Bad inputs "
              "must fail before calibrated events or NaN output; valid "
              "calibration points stay exact.",
              expect={"models": 0, "nonblank": False}),

        _spec("aa03-field-grid-boundaries", "Hotspot field grid boundaries",
              "Exercise hotspots Field.sample, compute_field, write_ccp4 and "
              "contributions_near with malformed events, atom footprints, "
              "severity, spacing, sigma, padding, sample points and paths. "
              "Bad inputs must fail before grid or file allocation; valid "
              "single-event fields keep their absolute scale.",
              expect={"models": 0, "nonblank": False}),

        _spec("aa04-density-field-boundaries", "Density field boundaries",
              "Exercise hotspots epanechnikov_stencil, compute_density, "
              "atom_density and build_density_fields with malformed radii, "
              "spacings, events, weights, origins, shapes and grid events. "
              "Bad inputs must fail before stencil/grid/FFT work; valid "
              "neighborhood fields remain comparable.",
              expect={"models": 0, "nonblank": False}),

        _spec("aa05-percentile-display-boundaries", "Percentile display boundaries",
              "Exercise hotspots empirical_percentile_field and display "
              "metadata with malformed concern arrays, support masks and "
              "gates. Bad inputs must fail before percentile output; valid "
              "midrank percentiles and manifest metadata stay deterministic.",
              expect={"models": 0, "nonblank": False}),

        _spec("aa06-map-pipeline-boundaries", "Hotspot map pipeline boundaries",
              "Exercise hotspots build_concern_fields, make_concern_maps "
              "generate/read_qscore_json and local_cc helpers with malformed "
              "mappings, modes, norms, paths, output collectors, resolutions, "
              "maps, masks and sites. Bad inputs must fail before grids, "
              "convolution, map writes or directory creation; valid output "
              "semantics stay unchanged.",
              expect={"models": 0, "nonblank": False}),

        _spec("ab01-corpus-runner-boundaries", "Corpus runner boundaries",
              "Exercise hotspots run_corpus find_models, report, check_model "
              "and run_one/CLI arguments with malformed roots, listings, "
              "fields, models, limits, shards and thresholds. Bad inputs must "
              "fail before directories, result files or model generation; "
              "resume/report semantics stay unchanged.",
              expect={"models": 0, "nonblank": False}),

        _spec("ab02-calibration-swamping-boundaries", "Calibration swamping boundaries",
              "Exercise hotspots calibration_cuts check and swamping with "
              "malformed verbosity, model paths, spacing and sigma. Bad inputs "
              "must fail before model loading or field computation; the cut "
              "invariant remains exact.",
              expect={"models": 0, "nonblank": False}),

        _spec("ab03-channel-analysis-boundaries", "Channel analysis boundaries",
              "Exercise hotspots analyze_channels helpers and analyze with "
              "malformed paths, fields, events, spacing and sigma. Bad inputs "
              "must fail before model loading, extraction or array sampling; "
              "valid channel reports keep their keys.",
              expect={"models": 0, "nonblank": False}),

        _spec("ab04-planted-analysis-boundaries", "Planted analysis boundaries",
              "Exercise hotspots analyze_planted residue mappings, field "
              "loading, affected keys and corpus roots/sites with malformed "
              "directories, hierarchies, keys, segment lengths and scores. "
              "Bad inputs must fail before file or field work; valid planted "
              "records keep their shape.",
              expect={"models": 0, "nonblank": False}),

        _spec("ab05-consistency-boundaries", "Consistency boundaries",
              "Exercise hotspots check_consistency check/CLI with malformed "
              "hierarchies and model paths. Bad inputs must fail before "
              "residue mapping or extraction; valid analyzer parity remains "
              "unchanged.",
              expect={"models": 0, "nonblank": False}),

        _spec("ab06-figure-data-boundaries", "Corpus figure-data boundaries",
              "Exercise hotspots corpus figure_data model IDs, ID lists, "
              "field sampling, masks, null analysis and runner/CLI arguments "
              "with malformed paths, thresholds, shapes, metrics and flags. "
              "Bad inputs must fail before memory waits, model loads, field "
              "builds or output files.",
              expect={"models": 0, "nonblank": False}),

        _spec("ac01-outlier-neighborhood-boundaries", "Outlier neighborhood boundaries",
              "Exercise hotspots corpus outlier_neighborhood residue/profile "
              "helpers and run_one with malformed hierarchies, concern maps, "
              "centers, exclusions, offsets, seeds and clash flags. Bad inputs "
              "must fail before model loads, probe work or misleading profiles.",
              expect={"models": 0, "nonblank": False}),

        _spec("ac02-channel-survey-boundaries", "Channel survey boundaries",
              "Exercise hotspots corpus channel_survey model IDs, residue "
              "keys, survey_one, report and CLI paths with malformed pids, "
              "events, metadata, roots and shards. Bad inputs must fail "
              "before model loading or output state.",
              expect={"models": 0, "nonblank": False}),

        _spec("ac03-clustering-boundaries", "Clustering boundaries",
              "Exercise hotspots corpus clustering nearest-neighbor helpers "
              "and run_one with malformed points, groups, atoms, generators, "
              "seeds and pids. Bad inputs must fail before KD trees, null "
              "trials or model loading.",
              expect={"models": 0, "nonblank": False}),

        _spec("ac04-novel-region-boundaries", "Novel region boundaries",
              "Exercise hotspots corpus novel_regions masks and run_one with "
              "malformed fields, masks, IDs, spacing, sigma, radius, seeds "
              "and thresholds. Bad inputs must fail before timeouts, waits, "
              "model loads or field builds.",
              expect={"models": 0, "nonblank": False}),

        _spec("ac05-coincidence-boundaries", "Coincidence boundaries",
              "Exercise hotspots corpus coincidence_radius pair/radius/"
              "collection helpers with malformed severities, distances, "
              "sigma, sample counts, thresholds and ID lists. Bad inputs "
              "must fail before numeric scans or model loads.",
              expect={"models": 0, "nonblank": False}),

        _spec("ac06-sample-draw-boundaries", "Sample draw boundaries",
              "Exercise hotspots corpus draw_sample population, count, seed, "
              "output and metadata paths with malformed paths, IDs, counts "
              "and filenames. Bad inputs must fail before sampling or file "
              "writes; metadata must never overwrite the drawn sample.",
              expect={"models": 0, "nonblank": False}),

        _spec("ad01-accumulation-boundaries", "Accumulation boundaries",
              "Exercise hotspots corpus accumulation subset-field and run "
              "boundaries with malformed events, spacing, sigma, combine, "
              "norm powers, seeds, masks and extras. Bad inputs must fail "
              "before model loads, waits, field builds or null work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ad02-alpha-accumulation-boundaries", "Alpha accumulation boundaries",
              "Exercise hotspots corpus alpha_accumulation alpha transforms "
              "and run_one with malformed line integrals, extinction values, "
              "IDs, spacing and sigma. Bad inputs must fail before model "
              "loads or field builds.",
              expect={"models": 0, "nonblank": False}),

        _spec("ad03-packing-bias-boundaries", "Packing bias boundaries",
              "Exercise hotspots corpus packing_bias run_one and report "
              "boundaries with malformed IDs, spacing, radius, roots and "
              "shards. Bad inputs must fail before model loading, density "
              "fields or output state.",
              expect={"models": 0, "nonblank": False}),

        _spec("ad04-subthreshold-value-boundaries", "Subthreshold value boundaries",
              "Exercise hotspots corpus subthreshold_value binary masks and "
              "run_one with malformed fields, masks, IDs, spacing, sigma, "
              "seeds, report roots and shards. Bad inputs must fail before "
              "timeout, waits, model loads or figure-C work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ad05-subthreshold-visibility-boundaries", "Subthreshold visibility boundaries",
              "Exercise hotspots corpus subthreshold_visibility fraction and "
              "near-neighborhood helpers with malformed concern maps, residue "
              "keys, bands, centers, exclusions and run controls. Bad inputs "
              "must fail before model loads or profile work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ad06-synthetic-control-boundaries", "Synthetic control boundaries",
              "Exercise hotspots corpus synthetic_control plant/run/main "
              "inputs with malformed CA maps, RNGs, IDs, seeds, ID lists and "
              "limits. Bad inputs must fail before model loading or planted "
              "profile work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ae01-figure-loader-boundaries", "Figure loader boundaries",
              "Exercise hotspots corpus make_figures load/path handling with "
              "malformed result roots, JSONL rows and record shapes. Bad "
              "inputs must fail before output paths or figure reduction.",
              expect={"models": 0, "nonblank": False}),

        _spec("ae02-figure-reduction-boundaries", "Figure reduction boundaries",
              "Exercise hotspots corpus make_figures aggregation and output "
              "handling with malformed records, histograms, output paths and "
              "non-finite values. Bad inputs must fail before writing "
              "figures.json.",
              expect={"models": 0, "nonblank": False}),

        _spec("ae03-salvage-stream-boundaries", "Salvage stream boundaries",
              "Exercise hotspots corpus salvage_observations member decoding "
              "with non-bytes, non-gzip, false-header and truncated streams. "
              "Bad inputs must fail or be skipped without partial Python "
              "errors.",
              expect={"models": 0, "nonblank": False}),

        _spec("ae04-salvage-driver-boundaries", "Salvage driver boundaries",
              "Exercise hotspots corpus salvage_observations out_dir/source "
              "and JSON record boundaries. Bad roots or malformed records "
              "must fail before creating or truncating the salvaged output.",
              expect={"models": 0, "nonblank": False}),

        _spec("ae05-screen-worker-boundaries", "Screen worker boundaries",
              "Exercise hotspots corpus screen_population classify/model_path "
              "with malformed and traversal-like IDs. Bad IDs must fail "
              "before joining mirror paths or opening model files.",
              expect={"models": 0, "nonblank": False}),

        _spec("ae06-screen-driver-boundaries", "Screen driver boundaries",
              "Exercise hotspots corpus screen_population main inputs with "
              "malformed population/output/rejected paths, ID rows, limits "
              "and process counts. Bad inputs must fail before pools or "
              "output writes.",
              expect={"models": 0, "nonblank": False}),

        _spec("af01-figfuzz-client-boundaries", "Figfuzz client boundaries",
              "Exercise scripts/figfuzz/mcpio client construction and calls "
              "with malformed URLs, tools, arguments, timeouts and payloads. "
              "Bad inputs must fail before opening a client session.",
              expect={"models": 0, "nonblank": False}),

        _spec("af02-figfuzz-cli-boundaries", "Figfuzz CLI boundaries",
              "Exercise scripts/figfuzz/run argument normalization with "
              "malformed counts, seeds, ports, timeouts, paths, selectors "
              "and permission modes. Bad inputs must fail before output "
              "directories or app subprocesses.",
              expect={"models": 0, "nonblank": False}),

        _spec("af03-figfuzz-staging-boundaries", "Figfuzz staging boundaries",
              "Exercise scripts/figfuzz/run _stage_files and run_spec with "
              "malformed specs, stage mappings, traversal paths, shapes and "
              "anchors. Bad inputs must fail before staging files, model "
              "reads, NumPy allocation or output directories.",
              expect={"models": 0, "nonblank": False}),

        _spec("af04-figfuzz-critic-boundaries", "Figfuzz critic boundaries",
              "Exercise scripts/figfuzz critic evaluate, judge_prompt, "
              "verdict parsing and pixel helpers with malformed clients, "
              "specs, checks, text and PNG payloads. Bad inputs must fail "
              "before MCP calls or image decoding.",
              expect={"models": 0, "nonblank": False}),

        _spec("af05-prefix-fixup-boundaries", "Prefix fixup boundaries",
              "Exercise packaging/windows/prefix_fixup arguments and env "
              "roots with malformed counts, empty prefixes, missing dirs "
              "and unsafe write-list paths. Bad inputs must fail before "
              "scanning or rewriting env files.",
              expect={"models": 0, "nonblank": False}),

        _spec("af06-figure-driver-boundaries", "Figure driver boundaries",
              "Exercise paper/regen_figure and scripts/dev_snap argument "
              "and path boundaries with malformed inputs, unknown flags, "
              "missing parents and bad screenshot/composite payloads. Bad "
              "inputs must fail before app startup or output mutation.",
              expect={"models": 0, "nonblank": False}),

        _spec("ag01-visual-harness-paths", "Visual harness paths",
              "Exercise the visual regression harness output directory, shot "
              "names, screenshot payload and report/write paths with traversal "
              "or malformed values. Bad inputs must fail before filesystem "
              "writes or app startup.",
              expect={"models": 0, "nonblank": False}),

        _spec("ag02-visual-harness-controls", "Visual harness controls",
              "Exercise pump/settle/session-call/run_js/img_diff inputs with "
              "noncallable callbacks, bad methods, scripts, timeouts, "
              "intervals, paths and thresholds. Bad inputs must fail "
              "explicitly before threads, Qt calls or image work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ag03-figure-validation-cli", "Validation figure CLI",
              "Exercise paper/fig_validation arguments, output directory "
              "creation, shot names/payloads and probe-dot geometry with "
              "unknown flags and malformed values. Bad inputs must fail "
              "before app startup, model work or output writes.",
              expect={"models": 0, "nonblank": False}),

        _spec("ag04-figure-composition-boundaries", "Figure composition boundaries",
              "Exercise fig_validation compose inputs with missing or "
              "malformed panel mappings/files, invalid image content and "
              "unsafe output paths. Bad inputs must fail before reading "
              "images or replacing the composed figure.",
              expect={"models": 0, "nonblank": False}),

        _spec("ag05-license-collection-boundaries", "License collection boundaries",
              "Exercise third-party license package names, env roots, source "
              "paths and file entries with traversal, symlinks, non-files and "
              "malformed metadata. Bad inputs must fail before deleting or "
              "copying license outputs.",
              expect={"models": 0, "nonblank": False}),

        _spec("ag06-license-manifest-boundaries", "License manifest boundaries",
              "Exercise license classification, package rows and manifest "
              "writing with malformed names, versions, licenses, sources and "
              "output paths. Bad inputs must fail before output directories "
              "or manifest replacement.",
              expect={"models": 0, "nonblank": False}),

        _spec("ah01-live-harness-session-boundaries", "Live harness session boundaries",
              "Exercise regression/live_harness sites/session/client/url_for "
              "with malformed atom counts, topology flags, session objects "
              "and websocket payloads. Bad inputs must fail before starting "
              "a LiveSession or consuming a misleading wire frame.",
              expect={"models": 0, "nonblank": False}),

        _spec("ah02-live-wire-payload-boundaries", "Live wire payload boundaries",
              "Exercise live_harness next_text/next_binary/eventually/"
              "frame_coords/delta_frame/decode_index_set/run_client with "
              "malformed callbacks, filters, timeouts and payloads. Bad "
              "inputs must fail before recv/decode loops or raw unpacks.",
              expect={"models": 0, "nonblank": False}),

        _spec("ah03-gui-invariant-boundaries", "GUI invariant boundaries",
              "Exercise gui_invariants assert_viewer_consistent and widget "
              "helpers with malformed app registries, entry rows, focus state "
              "and check-windows flags. Bad state must produce explicit "
              "assertion failures rather than raw unpacking/key errors.",
              expect={"models": 0, "nonblank": False}),

        _spec("ah04-dev-fixture-boundaries", "Dev fixture boundaries",
              "Exercise make_dev_fixtures output-root/sample/map generation "
              "with malformed output roots, missing samples, failed map "
              "managers and unsafe existing files. Bad inputs must fail "
              "before creating the fixture directory or replacing outputs.",
              expect={"models": 0, "nonblank": False}),

        _spec("ah05-zn-site-boundaries", "Zn site boundaries",
              "Exercise make_zn_site vector/model/output helpers with "
              "malformed histidine data, zero vectors, malformed generated "
              "sites and unsafe output paths. Bad inputs must fail before "
              "writing bundled model data.",
              expect={"models": 0, "nonblank": False}),

        _spec("ah06-benchmark-boundaries", "Benchmark boundaries",
              "Exercise bench_live_maps synthetic-MTZ and timing helpers "
              "with malformed models, resolutions, output paths, callbacks "
              "and repetition counts. Bad inputs must fail before MTZ "
              "writes or timing loops.",
              expect={"models": 0, "nonblank": False}),

        _spec("ai01-rotamer-boundaries", "Rotamer boundaries",
              "Exercise validation.rotamers model/analysis/result boundaries "
              "with malformed models, residue rows, chi values, outlier ids "
              "and hierarchy atoms. Bad inputs must fail before markup or "
              "misleading summary output.",
              expect={"models": 0, "nonblank": False}),

        _spec("ai02-ramachandran-boundaries", "Ramachandran boundaries",
              "Exercise validation.ramachandran model/analysis/result "
              "boundaries with malformed models, residue rows, angles, "
              "scores and kinemage payloads. Bad inputs must fail before "
              "markup or summary output.",
              expect={"models": 0, "nonblank": False}),

        _spec("ai03-cablam-boundaries", "CaBLAM boundaries",
              "Exercise validation.cablam model/result boundaries with "
              "malformed models, feedback flags, scores, residue rows and "
              "kinemage payloads. Bad inputs must fail before analyzer or "
              "markup work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ai04-cbetadev-boundaries", "Cbeta deviation boundaries",
              "Exercise validation.cbetadev model/result boundaries with "
              "malformed models, residue rows, deviations, dihedrals and "
              "kinemage payloads. Bad inputs must fail before analyzer or "
              "markup work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ai05-omegalyze-boundaries", "Omegalyze boundaries",
              "Exercise validation.omegalyze model/result boundaries with "
              "malformed models, residue rows, omega types/angles and "
              "kinemage payloads. Bad inputs must fail before analyzer or "
              "markup work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ai06-rama-z-boundaries", "Rama-Z boundaries",
              "Exercise validation.rama_z and registry boundaries with "
              "malformed models, score mappings, region rows, keys and "
              "validator selections. Bad inputs must fail before analyzer "
              "work or misleading output.",
              expect={"models": 0, "nonblank": False}),

        _spec("aj01-model-helper-boundaries", "Model helper boundaries",
              "Exercise cctbx_io model helpers with malformed models, "
              "hierarchies and attribute owners. Bad inputs must fail "
              "explicitly before being treated as valid empty structures.",
              expect={"models": 0, "nonblank": False}),

        _spec("aj02-model-io-boundaries", "Model I/O boundaries",
              "Exercise read/load/attribute/model-data boundaries with "
              "malformed data managers, models, arrays and output paths. Bad "
              "inputs must fail before file reads, mmCIF generation or writes.",
              expect={"models": 0, "nonblank": False}),

        _spec("aj03-volume-stage-boundaries", "Volume stage boundaries",
              "Exercise create_volume_file_view with malformed inputs, unsafe "
              "output names, symlinks and interrupted writes. Bad inputs must "
              "fail before copies or scene replacement.",
              expect={"models": 0, "nonblank": False}),

        _spec("aj04-kinemage-boundaries", "Kinemage boundaries",
              "Exercise kinemage parsing with NUL/control text, malformed "
              "headers, unknown point tokens and invalid geometry. Bad text "
              "must fail explicitly rather than being silently skipped.",
              expect={"models": 0, "nonblank": False}),

        _spec("aj05-edit-boundaries", "Edit boundaries",
              "Exercise restraint-edit selections and hierarchy collaborators "
              "with malformed objects, newline injection and bad atom state. "
              "Bad inputs must fail before PHIL generation or restraint use.",
              expect={"models": 0, "nonblank": False}),

        _spec("aj06-geometry-boundaries", "Geometry boundaries",
              "Exercise geometry restraint construction and accessors with "
              "malformed models, restraints, sites, proxies and selections. "
              "Bad inputs must fail before proxy reads or table output.",
              expect={"models": 0, "nonblank": False}),

        _spec("ak01-volume-grid-boundaries", "Volume grid boundaries",
              "Exercise VolumeData, grid metadata, affine placement and site "
              "sampling with malformed managers, arrays, origins, spacings and "
              "sites. Bad inputs must fail before grid traversal or sampling.",
              expect={"models": 0, "nonblank": False}),

        _spec("ak02-volume-output-boundaries", "Volume output boundaries",
              "Exercise volume map writing, map-model splitting/masking and "
              "wire encoders with malformed managers, ids, flags, values and "
              "collaborator results. Bad inputs must fail before map writes.",
              expect={"models": 0, "nonblank": False}),

        _spec("ak03-probe-boundaries", "Probe boundaries",
              "Exercise probe rows, model/data-manager collaborators, contact "
              "splitting and dot encoding with malformed payloads and values. "
              "Bad inputs must fail before probe work or binary output.",
              expect={"models": 0, "nonblank": False}),

        _spec("ak04-minimize-boundaries", "Minimize boundaries",
              "Exercise minimize model/map/callback/state boundaries with "
              "malformed models, managers, sites, iterations and streamed "
              "states. Bad inputs must fail before restraint or LBFGS work.",
              expect={"models": 0, "nonblank": False}),

        _spec("ak05-hydrogen-boundaries", "Hydrogen boundaries",
              "Exercise add_hydrogens with malformed models, flags, serialized "
              "PDB text and data managers. Bad inputs must fail before temp "
              "files, reduce2 or model reload.",
              expect={"models": 0, "nonblank": False}),

        _spec("ak06-qscore-boundaries", "Q-score boundaries",
              "Exercise per_atom_qscore manager/control/result boundaries "
              "with malformed managers, models, probes, shells and scores. "
              "Bad inputs must fail before cctbx scoring or output arrays.",
              expect={"models": 0, "nonblank": False}),

        _spec("al01-topology-boundaries", "Topology wire boundaries",
              "Exercise AtomArrays and BinaryCIF topology construction with "
              "finite values that overflow their declared wire type, malformed "
              "integer columns and secondary-structure rows. Bad inputs must "
              "fail before binary payload construction.",
              expect={"models": 0, "nonblank": False}),

        _spec("al02-analysis-boundaries", "Shared analysis boundaries",
              "Exercise ModelAnalysis with malformed model hierarchies, atom "
              "element results, analysis collaborators and hydrogen/probe "
              "selection. Bad inputs must fail before analyzer or reduce2 work.",
              expect={"models": 0, "nonblank": False}),

        _spec("al03-ligand-build-boundaries", "Ligand build boundaries",
              "Exercise ideal ligand coordinates and model assembly with "
              "malformed monomer columns, names, elements, coordinates and "
              "collaborator results. Bad inputs must fail before model "
              "construction or restraint parsing.",
              expect={"models": 0, "nonblank": False}),

        _spec("al04-ligand-fit-boundaries", "Ligand fit boundaries",
              "Exercise coarse orientation, density fitting, unknown-ligand "
              "detection and generated restraints with malformed models, maps, "
              "hierarchies, atom indices and collaborator results. Bad inputs "
              "must fail before scoring, temp directories or rdkit work.",
              expect={"models": 0, "nonblank": False}),

        _spec("al05-reflection-boundaries", "Reflection map boundaries",
              "Exercise ReflectionData, coefficient transforms, phased maps and "
              "live difference maps with malformed arrays, controls, data "
              "managers and fmodel/map results. Bad inputs must fail before "
              "file processing or FFT work.",
              expect={"models": 0, "nonblank": False}),

        _spec("al06-fetch-boundaries", "Fetch stream boundaries",
              "Exercise fetch_entry streaming and staged outputs with malformed "
              "responses, byte chunks, unsafe existing paths and callback "
              "results. Bad inputs must fail before writes or leave no partial "
              "output behind.",
              expect={"models": 0, "nonblank": False}),

        _spec("am01-live-envelope-boundaries", "Live envelope boundaries",
              "Exercise the browser live connection's binary envelope with "
              "short, empty, unaligned and unknown-tag frames. Malformed bytes "
              "must be ignored without raising or wedging later valid frames.",
              expect={"models": 0, "nonblank": False}),

        _spec("am02-live-frame-boundaries", "Live frame payload boundaries",
              "Exercise full and delta coordinate frames with malformed sizes, "
              "counts, indices and non-finite coordinates. Bad payloads must "
              "fail before typed-array construction, queuing or model mutation.",
              expect={"models": 0, "nonblank": False}),

        _spec("am03-live-attribute-boundaries", "Live attribute payload boundaries",
              "Exercise attribute frames with malformed key lengths, padding, "
              "alignment and value counts. Bad payloads must fail before decode, "
              "attribute storage or representation coloring.",
              expect={"models": 0, "nonblank": False}),

        _spec("am04-live-grid-boundaries", "Live overlay grid boundaries",
              "Exercise probe-dot, live-map and hotspot payloads with malformed "
              "counts, dimensions, levels, affine vectors, value bytes and "
              "exact lengths. Bad payloads must fail before allocation or state "
              "mutation.",
              expect={"models": 0, "nonblank": False}),

        _spec("am05-localres-payload-boundaries", "Localres payload boundaries",
              "Exercise local-resolution payloads with malformed palette counts, "
              "grid dimensions, affine vectors, value lengths, domains and "
              "trailing bytes. Bad payloads must fail before marching cubes.",
              expect={"models": 0, "nonblank": False}),

        _spec("am06-indexset-control-boundaries", "Index-set control boundaries",
              "Exercise representation, highlight and focus index sets with "
              "malformed list/run shapes, descending ranges, booleans and "
              "out-of-range values. Bad selections must fail before enumeration "
              "or scene work.",
              expect={"models": 0, "nonblank": False}),

        _spec("an01-volume-level-boundaries", "Volume level boundaries",
              "Exercise live volume_iso, volume_negative_iso, opacity and "
              "negative-opacity controls with malformed refs, kinds, values "
              "and ranges. Bad messages must fail before Mol* updates or "
              "volume scroll state.",
              expect={"models": 0, "nonblank": False}),

        _spec("an02-volume-appearance-boundaries", "Volume appearance boundaries",
              "Exercise volume visibility, colors, styles, reload and position "
              "controls with malformed refs, palette names, style names and "
              "3-vectors. Bad messages must fail before cell lookup or state "
              "updates.",
              expect={"models": 0, "nonblank": False}),

        _spec("an03-clip-control-boundaries", "Clip control boundaries",
              "Exercise model and volume clip messages with malformed fronts, "
              "backs, radii, centers, depths and refs. Bad slabs must fail "
              "before camera or representation mutation.",
              expect={"models": 0, "nonblank": False}),

        _spec("an04-overlay-control-boundaries", "Overlay control boundaries",
              "Exercise marker, interaction, clash and dot controls with "
              "malformed rows, atom indices, channels, flags and finite "
              "positions. Bad payloads must fail before overlays or hit-test "
              "state changes.",
              expect={"models": 0, "nonblank": False}),

        _spec("an05-primitive-markup-boundaries", "Primitive markup boundaries",
              "Exercise measurement-primitive and validation-markup controls "
              "with malformed ids, kinds, groups, options, channels and "
              "geometry. Bad payloads must fail before Mol* nodes or partial "
              "primitive removal.",
              expect={"models": 0, "nonblank": False}),

        _spec("an06-navigation-render-boundaries", "Navigation render boundaries",
              "Exercise zoom, focus, orientation, click/tug modes and "
              "performance controls with malformed factors, vectors, flags "
              "and renderer params. Bad messages must fail before camera or "
              "render-state mutation.",
              expect={"models": 0, "nonblank": False}),

        _spec("ao01-view-document-boundaries", "View document boundaries",
              "Exercise saved-view documents with malformed formats, versions, "
              "object lists, active ids, bundle flags, timestamps and unknown "
              "top-level values. Bad documents must fail before scene "
              "teardown.",
              expect={"models": 0, "nonblank": False}),

        _spec("ao02-view-object-boundaries", "View object boundaries",
              "Exercise saved-view object specs with malformed kinds, ids, "
              "names, sources, data paths, flags, selections, hidden atoms, "
              "clips, spheres and duplicate ids. Bad objects must fail before "
              "loading or mutating state.",
              expect={"models": 0, "nonblank": False}),

        _spec("ao03-view-representation-boundaries", "View representation boundaries",
              "Exercise saved-view representations and layers with malformed "
              "types, colors, opacities, parameters, selections and index "
              "runs. Bad layers must fail before representation or scene "
              "mutation.",
              expect={"models": 0, "nonblank": False}),

        _spec("ao04-view-volume-boundaries", "View volume boundaries",
              "Exercise saved-view volume specs with malformed levels, "
              "negative contours, styles, colors, opacities, positions, "
              "boxes, masks and pinned/resolution links. Bad volumes must "
              "fail before map work or scene mutation.",
              expect={"models": 0, "nonblank": False}),

        _spec("ao05-view-camera-boundaries", "View camera boundaries",
              "Exercise saved-view camera, marker and background state with "
              "malformed vectors, bases, radii, FOV units/ranges, colors and "
              "marker rows. Bad state must fail before clearing the scene.",
              expect={"models": 0, "nonblank": False}),

        _spec("ao06-view-write-transactions", "View write transactions",
              "Exercise saved-view writes with malformed object ids, unsafe "
              "generated names, unwritable paths and failing model/map "
              "writers. Bad saves must not leave partial JSON or bundled-data "
              "artifacts.",
              expect={"models": 0, "nonblank": False}),

        _spec("ap01-job-lifecycle-boundaries", "Job lifecycle boundaries",
              "Exercise background jobs with malformed work, names, labels "
              "and startup failures. Bad jobs must fail before the busy "
              "registry changes and must report worker failures honestly.",
              expect={"models": 0, "nonblank": False}),

        _spec("ap02-pair-transaction-boundaries", "Pair transaction boundaries",
              "Exercise model-map pairing with malformed ids, flags, models, "
              "maps and failing manager constructors. Bad pairs must not "
              "mutate origins, hints, groups, frames or registries.",
              expect={"models": 0, "nonblank": False}),

        _spec("ap03-load-transaction-boundaries", "Load transaction boundaries",
              "Exercise grouped model, map and reflection loads where one "
              "member is malformed or a collaborator fails. Bad multi-object "
              "loads must not leave partial registries, sessions or groups.",
              expect={"models": 0, "nonblank": False}),

        _spec("ap04-output-transaction-boundaries", "Output transaction boundaries",
              "Exercise model, screenshot and performance-log writes with "
              "unsafe paths, malformed payloads and failing destinations. "
              "Bad writes must validate first and publish atomically.",
              expect={"models": 0, "nonblank": False}),

        _spec("ap05-fetch-preflight-boundaries", "Fetch preflight boundaries",
              "Exercise fetch requests with malformed accessions, entity "
              "sequences and work directories. Bad requests must fail before "
              "a background job, status change or network work starts.",
              expect={"models": 0, "nonblank": False}),

        _spec("ap06-model-state-boundaries", "Model state boundaries",
              "Exercise model color domains, all-empty numeric attributes, "
              "hidden-atom sets and multi-entry state updates. Bad values "
              "must fail before registries or representations mutate.",
              expect={"models": 0, "nonblank": False}),

        _spec("aq01-scene-object-transactions", "Scene object transactions",
              "Exercise model, map and reflection adds where one registration "
              "or publication step fails. Bad adds must restore object ids, "
              "group membership and the active model.",
              expect={"models": 0, "nonblank": False}),

        _spec("aq02-reflection-load-transactions", "Reflection load transactions",
              "Exercise reflection files carrying map coefficients where a "
              "derived map or registry write fails. Bad loads must not leave "
              "reflections, map artifacts or empty groups.",
              expect={"models": 0, "nonblank": False}),

        _spec("aq03-demo-load-transactions", "Demo load transactions",
              "Exercise multi-volume and model/map demos where a later "
              "volume write fails. Bad demos must not leave partial objects "
              "or paired groups.",
              expect={"models": 0, "nonblank": False}),

        _spec("aq04-fetch-publication-transactions", "Fetch publication transactions",
              "Exercise fetched model, map and reflection publication where "
              "a GUI-side add fails. Bad publications must not leave partial "
              "objects, groups or provenance.",
              expect={"models": 0, "nonblank": False}),

        _spec("aq05-phasing-publication-transactions", "Phasing publication transactions",
              "Exercise phased-map publication with malformed map results "
              "and failing volume writes. Bad phasing must restore groups, "
              "R-values and object membership.",
              expect={"models": 0, "nonblank": False}),

        _spec("aq06-resolution-map-transactions", "Resolution map transactions",
              "Exercise pinned local-resolution replacement with malformed "
              "maps and failing writes. Bad replacements must keep the prior "
              "pin, color state and registry coherent.",
              expect={"models": 0, "nonblank": False}),

        _spec("ar01-worker-callback-lifecycle", "Worker callback lifecycle",
              "Exercise marshalled worker results where GUI-side publication "
              "fails. Callbacks must signal waiters and report failures "
              "without leaving a background job alive.",
              expect={"models": 0, "nonblank": False}),

        _spec("ar02-stale-object-publication", "Stale object publication",
              "Exercise worker results that land after their model, group, "
              "reflections or marker were unloaded. Stale results must not "
              "create objects or mutate missing registries.",
              expect={"models": 0, "nonblank": False}),

        _spec("ar03-ligand-publication-transactions", "Ligand publication transactions",
              "Exercise ligand model publication where registration, "
              "restraint metadata, marker removal or notification fails. Bad "
              "results must not leave partial models or consumed markers.",
              expect={"models": 0, "nonblank": False}),

        _spec("ar04-hydrogen-publication-transactions", "Hydrogen publication transactions",
              "Exercise hydrogenated-model publication where session "
              "registration, visibility or active-model restoration fails. "
              "Bad results must signal the worker and restore the source.",
              expect={"models": 0, "nonblank": False}),

        _spec("ar05-map-refresh-transactions", "Map refresh transactions",
              "Exercise phased-map refresh with stale objects, malformed "
              "results and failing display writes. Bad refreshes must not "
              "partially replace maps, managers or R-values.",
              expect={"models": 0, "nonblank": False}),

        _spec("ar06-computed-color-transactions", "Computed color transactions",
              "Exercise Q-score, map-CC and hotspot result publication with "
              "malformed values or failing representation calls. Bad results "
              "must not leave half-applied model color state.",
              expect={"models": 0, "nonblank": False}),

        _spec("as01-concern-import-transactions", "Concern import transactions",
              "Exercise concern-field imports where field drawing fails. Bad "
              "imports must keep the prior computed or imported field state.",
              expect={"models": 0, "nonblank": False}),

        _spec("as02-hotspot-metric-transactions", "Hotspot metric transactions",
              "Exercise field-metric switches where the redraw fails. The "
              "entry must keep the metric and coloring it actually shows.",
              expect={"models": 0, "nonblank": False}),

        _spec("as03-hotspot-threshold-transactions", "Hotspot threshold transactions",
              "Exercise threshold changes where the contour or cloud update "
              "fails. The stored knee must not move ahead of the drawn field.",
              expect={"models": 0, "nonblank": False}),

        _spec("as04-field-show-transactions", "Field show transactions",
              "Exercise field draws that fail partway. The old field must "
              "still stand until its replacement is fully drawn.",
              expect={"models": 0, "nonblank": False}),

        _spec("as05-field-flag-consistency", "Field flag consistency",
              "Exercise cloud/contour flag bookkeeping across failures. "
              "hotspot_cloud and hotspot_volume must match what is drawn.",
              expect={"models": 0, "nonblank": False}),

        _spec("as06-field-payload-boundaries", "Field payload boundaries",
              "Exercise malformed concern fields, severity payloads and "
              "anchors. Bad payloads must fail before any field teardown.",
              expect={"models": 0, "nonblank": False}),

        _spec("at01-deferred-callback-reporting", "Deferred callback reporting",
              "Exercise fire-and-forget GUI callbacks that fail after their "
              "worker returned. The failure must reach job_state, not vanish "
              "into a swallowed signal slot.",
              expect={"models": 0, "nonblank": False}),

        _spec("at02-fetch-add-reporting", "Fetch add reporting",
              "Exercise fetched-object adds that fail on the main thread. The "
              "fetch job must record the failure and still release its waiter.",
              expect={"models": 0, "nonblank": False}),

        _spec("at03-static-diff-lifecycle", "Static diff lifecycle",
              "Exercise the stale-map dim/restore callbacks during minimization "
              "failures. A dimmed map must be restored even when a callback "
              "raises.",
              expect={"models": 0, "nonblank": False}),

        _spec("at04-localres-pin-reporting", "Localres pin reporting",
              "Exercise a resolution-map pin that fails on publication. The "
              "localres job must not report success over a missing map.",
              expect={"models": 0, "nonblank": False}),

        _spec("at05-map-update-scheduling", "Map update scheduling",
              "Exercise drag-deferred re-phase scheduling against unloaded or "
              "replaced reflection entries. Stale rids must be dropped.",
              expect={"models": 0, "nonblank": False}),

        _spec("at06-callback-ordering", "Callback ordering",
              "Exercise callbacks queued across unload/stop boundaries. A "
              "callback that lands on a stopped or rebuilt app must not touch "
              "dead sessions.",
              expect={"models": 0, "nonblank": False}),

        _spec("au01-rep-switch-transactions", "Rep switch transactions",
              "Exercise representation switches whose apply fails. The entry "
              "must keep claiming the rep that is actually drawn.",
              expect={"models": 0, "nonblank": False}),

        _spec("au02-visibility-transactions", "Visibility transactions",
              "Exercise type/atom/context hiding whose redraw fails. The "
              "hidden-atom state must match what is still shown.",
              expect={"models": 0, "nonblank": False}),

        _spec("au03-color-write-transactions", "Color write transactions",
              "Exercise color and attribute writes whose apply fails. The "
              "entry must not claim a coloring the model does not show.",
              expect={"models": 0, "nonblank": False}),

        _spec("au04-inplace-field-rollback", "In-place field rollback",
              "Exercise failure paths over fields mutated in place (sets, "
              "dicts). A snapshot of the same object restores nothing — "
              "failures must roll back a replaced copy.",
              expect={"models": 0, "nonblank": False}),

        _spec("au05-conformer-transactions", "Conformer transactions",
              "Exercise conformer switches whose redraw fails. The claimed "
              "conformer must match the atoms still drawn.",
              expect={"models": 0, "nonblank": False}),

        _spec("au06-entry-rep-consistency", "Entry rep consistency",
              "Exercise every _apply_model_rep caller for failure paths. After "
              "any failure the Loaded tree, saved views and the drawn rep must "
              "agree.",
              expect={"models": 0, "nonblank": False}),

        _spec("av01-volume-command-rollback", "Volume command rollback",
              "Exercise live volume commands whose session push fails. The "
              "entry must keep the value the drawn map still shows, and the "
              "failure must reach the caller, not be swallowed.",
              expect={"models": 0, "nonblank": False}),

        _spec("av02-contour-command-rollback", "Contour command rollback",
              "Exercise iso and negative-contour setters against a failing "
              "session. Stored levels, colors and visibility must not claim "
              "what the scene never drew.",
              expect={"models": 0, "nonblank": False}),

        _spec("av03-clip-command-rollback", "Clip command rollback",
              "Exercise slab, sphere and radius clip commands that fail at "
              "the session. clip/sphere state must roll back with the entry.",
              expect={"models": 0, "nonblank": False}),

        _spec("av04-visibility-and-position-rollback", "Visibility rollback",
              "Exercise model/volume visibility and position writes whose "
              "in-place update fails. The flag or offset must match the "
              "rendered object.",
              expect={"models": 0, "nonblank": False}),

        _spec("av05-push-retry-consistency", "Push retry consistency",
              "Exercise a failed push followed by a retry with the same "
              "value. The rolled-back entry must not make the retry a "
              "swallowed no-op.",
              expect={"models": 0, "nonblank": False}),

        _spec("av06-heavy-volume-write-rollback", "Heavy write rollback",
              "Exercise box/mask/downsample/localres writes that fail "
              "mid-operation. Display files, URLs and entry state must "
              "restore together.",
              expect={"models": 0, "nonblank": False}),

        _spec("aw01-marker-add-rollback", "Marker add rollback",
              "Exercise a marker registration whose draw fails. The "
              "registry must not list a marker the scene never drew, "
              "and the id counter must not skip silently.",
              expect={"models": 0, "nonblank": False}),

        _spec("aw02-marker-remove-rollback", "Marker remove rollback",
              "Exercise a marker removal whose redraw fails. The "
              "registry must keep the marker the scene still draws.",
              expect={"models": 0, "nonblank": False}),

        _spec("aw03-marker-clear-rollback", "Marker clear rollback",
              "Exercise clear_markers with a failing session. The "
              "registry must keep every marker still on screen.",
              expect={"models": 0, "nonblank": False}),

        _spec("aw04-marker-visibility-rollback", "Marker visibility rollback",
              "Exercise set_marker_visible with a failing session. "
              "The visible flag must match the drawn sphere.",
              expect={"models": 0, "nonblank": False}),

        _spec("aw05-marker-move-rollback", "Marker move rollback",
              "Exercise a dragged-marker update whose redraw fails. "
              "position and atom must describe the sphere still drawn.",
              expect={"models": 0, "nonblank": False}),

        _spec("aw06-marker-retry-consistency", "Marker retry consistency",
              "Exercise a failed marker write followed by a retry. "
              "The restored registry must make the retry a real draw, "
              "not a swallowed no-op.",
              expect={"models": 0, "nonblank": False}),

        _spec("ax01-localres-domain-rollback", "Localres domain rollback",
              "Exercise set_localres_domain against a failing session. "
              "The entry's ramp range must match the colors drawn.",
              expect={"models": 0, "nonblank": False}),

        _spec("ax02-tug-frame-dedup-after-failure", "Tug dedup after failure",
              "Exercise a tug push that fails mid-drag, then a final "
              "resting frame with the same coordinates. The de-dup must "
              "not skip a frame the viewer never got.",
              expect={"models": 0, "nonblank": False}),

        _spec("ax03-interaction-flag-rollback", "Interaction flag rollback",
              "Exercise set_computed_interactions and the load-time reset "
              "against a failing session. The flag must match the overlay "
              "drawn.",
              expect={"models": 0, "nonblank": False}),

        _spec("ax04-reset-view-bookkeeping", "Reset-view bookkeeping",
              "Exercise a reset_view that fails at the session. The "
              "residue-walk position must survive — the view did not "
              "actually reset.",
              expect={"models": 0, "nonblank": False}),

        _spec("ax05-sweep-completeness", "Sweep completeness",
              "Re-sweep every mutate-then-call site in AppCore after the "
              "av/aw rounds; no entry field or bookkeeping flag may lead "
              "its fallible push.",
              expect={"models": 0, "nonblank": False}),

        _spec("ax06-push-order-invariants", "Push order invariants",
              "Exercise the surviving order choices: viewport-originated "
              "writes record before re-assert, selection paths draw "
              "before recording, drops stay inside field transactions.",
              expect={"models": 0, "nonblank": False}),

        _spec("ay01-nonfinite-persisted-numbers", "Nonfinite persisted numbers",
              "Exercise persisted numeric settings carrying inf/nan. A "
              "hand-edited ini must fall back, not produce an infinite "
              "settle or pull.",
              expect={"models": 0, "nonblank": False}),

        _spec("ay02-clip-padding-consistency", "Clip padding consistency",
              "Exercise a persisted clip padding that is non-finite, "
              "negative, or beyond the spinner's range. The Settings pane "
              "and the sphere fit must agree on the fallback.",
              expect={"models": 0, "nonblank": False}),

        _spec("ay03-persisted-path-validation", "Persisted path validation",
              "Exercise a persisted work_dir naming an existing file or "
              "empty value. Startup must fall back to the default "
              "directory, not run on a path its own setter would reject.",
              expect={"models": 0, "nonblank": False}),

        _spec("ay04-settings-read-sweep", "Settings read sweep",
              "Sweep every QSettings read for a missing guard: unguarded "
              "float()/int() casts, unchecked enum strings, paths that "
              "skip validation.",
              expect={"models": 0, "nonblank": False}),

        # -- round 47: output-path whitespace + the live-MCP pass -------
        _spec("az01-whitespace-output-paths", "Whitespace output paths",
              "save_screenshot (and the other file-output calls) must "
              "reject whitespace-only paths: '   ' passed _normalized_"
              "filesystem_path and planted a file literally named spaces "
              "in the working directory. Probe '   ', '<dir>/  ', and "
              "tab/newline names — none may reach open().",
              expect={"models": 0, "nonblank": False}),
        _spec("az02-markup-color-contract", "Markup color contract",
              "Validation markup normalized its RGB channels with _number "
              "(floats) while show_markup's wire contract is operator.index "
              "(ints) — the app's own MolProbity markers were rejected at "
              "the session boundary. Run validation, toggle each "
              "validator's markers on, and confirm they draw.",
              expect={"models": 0, "nonblank": False}),

        # -- round 48: settling-camera saved views -----------------------
        _spec("ba01-camera-settle-save", "Settling-camera saved view",
              "save_view serialized whatever camera_state returned — a "
              "mid-transition snapshot could write half a lerp (radius "
              "below the 0.05 floor, failing its own validator; or a "
              "valid-but-meaningless frame with transitioning: true). "
              "save_view must poll until the camera validates AND reports "
              "transitioning: false, then refuse when it never settles.",
              expect={"models": 0, "nonblank": False}),

        # -- round 49: whitespace paths through the cctbx_io validators ---
        _spec("bb01-cctbx-io-whitespace-paths", "cctbx_io whitespace paths",
              "cctbx_io._normalized_filesystem_path/_normalized_output_path "
              "are a stale, weaker copy of appcore's validators — the az01 "
              "fix hardened appcore's twin but not this one, so "
              "viewstate.save_view('   ') planted '   .pxview.json' in the "
              "working directory and whitespace input paths parsed through. "
              "Probe '   ', '<dir>/   ', and tab-only paths through every "
              "cctbx_io consumer (save_view, load_view, read_model, "
              "write_model_with_attributes) — none may reach open().",
              expect={"models": 0, "nonblank": False}),

        # -- round 49: concurrent ligand fits race the cwd sandbox --------
        _spec("bb02-ligand-fit-cwd-race", "Ligand fit cwd race",
              "ligands.fit_into_density sandboxes explode_and_refine's "
              "scratch PDBs with a process-global os.chdir, but fits run on "
              "background job threads — concurrent fits interleave so one "
              "fit's cwd restore fires while another is still writing, and "
              "merged.pdb lands in the user's working directory. The chdir "
              "window must be serialized. Fire two overlapping "
              "fit_into_density calls and confirm no scratch files escape "
              "the pxviewer-ligand temp dirs and cwd is restored after.",
              expect={"models": 0, "nonblank": False}),
    ]
    return specs


def generate(data_dir, count, seed):
    """``count`` specs sampled from the corpus — repeat a spec's draws under
    different seeds and the same task exercises different inputs."""
    rng = random.Random(seed)
    picked = []
    for i in range(count):
        spec = dict(rng.choice(corpus(data_dir, seed=rng.randrange(2 ** 31))))
        spec["id"] = f"{i + 1:02d}-{spec['id']}"
        picked.append(spec)
    return picked
