"""The guided tutorials and the bundled examples they run on.

The coach is non-modal and advances itself when each step's task is *actually done* --
a model really loaded, atoms really selected, validation really cached -- rather than on
a button press. So each exercise here drives the app the way a user would and then asks
the coach whether it noticed, which means the tutorials cannot drift away from the app
they narrate.

These are the slowest exercises in the suite: phasing, ligand fitting and real-space
refinement all run for real.
"""

from __future__ import absolute_import, division, print_function

import contextlib
import math
import sys
import time

from pxviewer.regression.tst_utils import (closing_modals, data_path,
    dispose, _exercise_selected, have, process_events, qt_application,
    shipped_defaults, skip)

if not have("PySide6.QtWebEngineWidgets", "websockets", "iotbx.data_manager"):
    skip("PySide6 QtWebEngine / websockets / iotbx.data_manager not available")

qt_application()

from PySide6.QtWidgets import (                    # noqa: E402
    QApplication, QLabel, QPushButton, QTabWidget, QWidgetAction)

from pxviewer import tutorial                      # noqa: E402
from pxviewer.desktop import DesktopApp            # noqa: E402
from pxviewer.loader import sample_structure_path  # noqa: E402

LOAD_TIMEOUT_S = 30
PHASE_TIMEOUT_S = 120
REFINE_TIMEOUT_S = 90
FIT_TIMEOUT_S = 150

#: The tutorials, in the order the Get menu offers them: looking, judging, changing.
TUTORIAL_TITLES = [
    "Open a model",
    "A model with its map",
    "Alternate conformations",
    "Validate a structure",
    "Hotspots",
    "Fit a ligand into density",
    "Real-space refine into cryo-EM density",
    "Look at local resolution",
    "X-ray: refine with a live difference map",
    "Restraint edits",
]


@contextlib.contextmanager
def desktop():
    app = DesktopApp(port=0)
    app._webapp.start()
    with closing_modals():
        try:
            yield app
        finally:
            dispose(app)


def pump_until(predicate, what, timeout=LOAD_TIMEOUT_S):
    deadline = time.time() + timeout
    while time.time() < deadline and not predicate():
        process_events()
        time.sleep(0.02)
    process_events()
    assert predicate(), what


def pump_while(predicate, timeout):
    """Run the loop while ``predicate`` holds. Used where timing out is acceptable --
    letting a minimization settle, for instance, which has no definite end."""
    deadline = time.time() + timeout
    while time.time() < deadline and predicate():
        process_events()
        time.sleep(0.05)
    process_events()


def stop_minimizing(app):
    app.stop_minimization()
    pump_until(lambda: app._minimize_idle.is_set(), "minimization never went idle",
               timeout=10)


def monomer_library():
    from pxviewer.geometry import monomer_library_available

    return monomer_library_available()


def progress(app):
    return app._viewport.coach_progress.text()


def done_and_next(controls):
    """The poll acknowledges a satisfied step (Skip -> Next) but never moves the
    coach — the advance is always the user's click. This is that pair."""
    controls._poll_tutorial_done()
    assert controls._desktop._viewport.coach_next.text() in ("Next", "Finish"), (
        "the step was not acknowledged — its predicate is not satisfied")
    controls._tutorial_next()


# -- the coach itself ---------------------------------------------------------


def exercise_the_coach_marks_steps_done_but_only_advances_on_next():
    """Hidden until started; the poll acknowledges a genuinely-done step — Skip
    becomes Next, the status flashes — but the move itself is always the user's
    click, never the poll's.

    "Show me where" is the other half: it points at a control and never acts, so a user
    who presses it has not accidentally completed the step it is explaining.
    """
    if not have("rdkit", "mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: rdkit / pdb_interpretation not available)")
        return

    with desktop() as app:
        controls, coach = app._controls, app._viewport
        assert coach.coach_bar.isHidden()             # not shown until one starts

        controls._start_tutorial(tutorial.restraint_edits_tutorial())
        assert not coach.coach_bar.isHidden()
        assert progress(app) == "Step 1 / 6"

        # Starting it loaded its own example, so the tutorial opens on a step about a
        # structure it knows is there rather than asking for one.
        assert [m["name"] for m in app._models] == ["zn_site.pdb"]

        # That first step is orientation: nothing to do but read it, so it offers Next
        # rather than a control to be shown.
        assert coach.coach_next.text() == "Next"
        controls._poll_tutorial_done()
        assert progress(app) == "Step 1 / 6"          # the poll never advances
        controls._tutorial_next()
        assert progress(app) == "Step 2 / 6"

        # Step 2: loading the shared edits file -- drive the same call the Load
        # button makes rather than the file dialog. The poll acknowledges it —
        # Skip becomes Next — but the coach is still standing on step 2.
        mid = app._active_model_id
        assert coach.coach_next.text() == "Skip"
        app.load_edits(mid, str(sample_structure_path("zn_site_edits.phil")))
        controls._poll_tutorial_done()
        assert progress(app) == "Step 2 / 6"          # done != advanced
        assert coach.coach_next.text() == "Next"
        controls._tutorial_next()
        assert progress(app) == "Step 3 / 6"

        # Step 3: removing the loaded edit so the same restraint can be authored.
        app.remove_edit(mid, 0)
        done_and_next(controls)
        assert progress(app) == "Step 4 / 6"

        # Step 4: selecting two atoms.
        app._scene_selection[mid] = [0, 1]
        done_and_next(controls)
        assert progress(app) == "Step 5 / 6"

        # Step 5: authoring an edit between two atoms in different residues.
        atoms = app._model_entry(mid)["session"].model.get_hierarchy().atoms()
        resseqs = [a.parent().parent().resseq for a in atoms]
        other = next(k for k in range(len(atoms)) if resseqs[k] != resseqs[0])
        app._scene_selection[mid] = [0, other]
        app.add_edit_from_selection(mid, "bond")
        done_and_next(controls)
        assert progress(app) == "Step 6 / 6"
        assert coach.coach_next.text() == "Finish"

        controls._tutorial_next()
        assert coach.coach_bar.isHidden()
        assert controls._tutorial is None


def exercise_the_back_button_isnt_flung_forward_by_a_satisfied_step():
    """Back onto a step whose task is still done must stay there — and keep
    saying Next, because the latch seeds itself with the predicate's present
    value rather than demanding the task again. The poll itself never advances
    the coach: a satisfied step only gets its Skip->Next acknowledgement."""
    with desktop() as app:
        controls, coach = app._controls, app._viewport
        controls._start_tutorial(tutorial.open_model_tutorial())
        assert progress(app) == "Step 1 / 9"
        controls._tutorial_back()
        assert progress(app) == "Step 1 / 9"        # already at the top: a no-op
        controls._tutorial_next()
        assert progress(app) == "Step 2 / 9"
        assert coach.coach_next.text() == "Skip"    # a doable step not yet done

        # Do the step's task (the representation step asks for ball-and-stick);
        # the poll acknowledges — Skip becomes Next — but the coach does not move.
        pump_until(lambda: app._active_model_id is not None, "no model loaded")
        app.set_model_representation(app._active_model_id, "ball-and-stick")
        controls._poll_tutorial_done()
        assert progress(app) == "Step 2 / 9"
        assert coach.coach_next.text() == "Next"

        # Forward over the satisfied step, then Back: it stays put however often
        # the poll runs, and keeps offering Next rather than re-demanding the task.
        controls._tutorial_next()
        assert progress(app) == "Step 3 / 9"
        controls._tutorial_back()
        assert progress(app) == "Step 2 / 9"
        assert coach.coach_next.text() == "Next"
        for _ in range(3):
            controls._poll_tutorial_done()
        assert progress(app) == "Step 2 / 9", "a satisfied step re-flung the user"


def exercise_the_zoom_clip_zoom_step_wants_the_whole_gesture():
    """One page asks for a sequence: zoom out, lift the clip sphere and put it
    back, zoom in. The predicate baselines the press counters on first poll, then
    wants each leg in turn — a zoom-in squeezed in early is not 'zoom back in',
    and the clip legs watch the Clip sphere row's mode, not a checkbox."""
    with desktop() as app:
        controls = app._controls
        app.load_file(data_path("1ubq.pdb"))
        process_events()
        mid = app._active_model_id
        tut = tutorial.open_model_tutorial()
        done = next(s.done for s in tut.steps if "zoom back in" in s.text)
        app.zoom_view(1)                       # zoomed out before the step shows
        assert done(controls) is False         # first poll seeds the baselines
        app.zoom_view(-1)
        assert done(controls) is False         # in before out: not the gesture
        app.zoom_view(1)                       # leg 1: zoom out
        assert done(controls) is False         # still wants the toggle
        app.set_model_sphere(mid, "off")
        assert done(controls) is False         # leg 2a: lifted, not restored
        app.zoom_view(-1)
        assert done(controls) is False         # zoom-in too early does not count
        app.set_model_sphere(mid, "selection")
        assert done(controls) is False         # leg 2 done; leg 3 wants a press
        app.zoom_view(-1)
        assert done(controls) is True


def exercise_starting_a_tutorial_loads_its_own_example():
    """Every tutorial brings its data with it, so no step has to say "go and open this".

    The step that did could not tell whether it had happened: its predicate asked "is a
    model loaded?", which is already true for anyone with their own work open, so the
    tutorial skipped its own setup and opened on a step describing a structure that was
    not on screen.
    """
    with desktop() as app:
        for build in tutorial.all_tutorials():
            assert build.loader is not None, build.title
        assert not app._models


def exercise_a_tutorial_asks_before_disturbing_loaded_work():
    """Only when there is something to lose. The dialog offers to clear or to add
    alongside, and canceling leaves both the scene and the coach untouched.

    ``closing_modals`` rejects the dialog, which is the Cancel path -- so this also pins
    that a refused dialog aborts rather than loading anything.
    """
    with desktop() as app:
        controls = app._controls
        app.load_file(data_path("1ubq.pdb"))
        process_events()
        assert [m["name"] for m in app._models] == ["1ubq.pdb"]

        controls._start_tutorial(tutorial.validation_tutorial())
        process_events()

        assert [m["name"] for m in app._models] == ["1ubq.pdb"]   # untouched
        assert controls._tutorial is None                          # and not started


def exercise_every_tutorial_step_points_at_a_control_that_exists():
    """A dead target flashes nothing, which reads as a broken tutorial rather than a
    broken pointer. Checked across every tutorial, not just the one being walked."""
    with desktop() as app:
        controls = app._controls
        for build in tutorial.all_tutorials():
            for i, step in enumerate(build.steps):
                if step.target is not None:
                    assert step.target(controls) is not None, (build.title, i)


def exercise_the_coach_pane_keeps_one_height_for_the_whole_tutorial():
    """The tallest step's height is reserved at start, so Next never resizes the pane
    (which jiggled the viewer above it on every step)."""
    with desktop() as app:
        controls = app._controls
        vp = app._viewport
        controls._start_tutorial(tutorial.altlocs_tutorial())
        process_events()

        label = vp.coach_text
        reserved = label.minimumHeight()
        width = max(vp.coach_bar.parentWidget().width() - 28, 200)
        doc = label.document()
        # Every step fits inside the reserve: stepping cannot grow the label.
        # (QTextBrowser has no heightForWidth — measure the document at the width.)
        heights = []
        for i in range(len(tutorial.altlocs_tutorial().steps)):
            controls._tutorial_step = i
            controls._show_tutorial_step()
            process_events()
            doc.setTextWidth(width)
            needed = int(math.ceil(doc.size().height()))
            assert needed <= reserved, (
                "step %d needs %d but only %d is reserved"
                % (i, needed, reserved))
            heights.append(vp.coach_bar.height())
        assert len(set(heights)) == 1, "the pane changed height across steps: %r" % heights

        controls._tutorial_exit()
        assert label.minimumHeight() == 0, "the reserve outlived the tutorial"


def exercise_the_altlocs_tutorial_follows_the_users_hands():
    """Five doing steps, each waiting for the actual state change -- and the route
    passes through Representation and the Selection box before the conformer
    machinery, so two general tools are taught on the way. The very first message
    already asks for the Ball & stick switch (a leading page-turn step felt
    sluggish), so there is no unconditional Next anywhere before the work."""
    with desktop() as app:
        controls = app._controls
        controls._start_tutorial(tutorial.altlocs_tutorial())
        process_events()
        assert [m["name"] for m in app._models] == ["3nir.pdb"]
        assert progress(app) == "Step 1 / 6"
        controls._poll_tutorial_done()
        assert progress(app) == "Step 1 / 6", "acknowledged without the user doing anything"

        mid = app._active_model_id
        app.set_model_representation(mid, "ball-and-stick")
        done_and_next(controls)
        assert progress(app) == "Step 2 / 6"
        # The selection step points at a control that exists from startup.
        assert tutorial.altlocs_tutorial().steps[1].target(controls) is not None
        # Focus-on-selection is the pane's default, which is what the step relies on.
        assert controls._focus_on_select.isChecked()

        # A selection elsewhere is not enough: the predicate wants the example residue.
        app.select_by_expression("resseq 5")
        controls._poll_tutorial_done()
        assert progress(app) == "Step 2 / 6", "any selection satisfied the residue step"
        assert controls._desktop._viewport.coach_next.text() == "Skip"

        count = app.select_by_expression("resseq 29")
        assert count > 0, "the example residue selected nothing"
        done_and_next(controls)
        assert progress(app) == "Step 3 / 6"

        app.set_model_conformer(mid, "A")
        done_and_next(controls)
        assert progress(app) == "Step 4 / 6"

        app.set_model_conformer(mid, None)
        done_and_next(controls)
        assert progress(app) == "Step 5 / 6"

        app.set_model_color(mid, "occupancy")
        done_and_next(controls)
        assert progress(app) == "Step 6 / 6"


def exercise_double_clicking_a_model_row_selects_the_whole_model():
    """One double-click gesture on a model's name selects the whole model — also on a
    NON-active row, where the first click activates the model and REBUILDS the tree
    mid-gesture. Real mouse events on purpose: the rebuild makes Qt swallow its own
    item signals for the rest of the gesture (mouseDoubleClickEvent requires its
    remembered pressed index to still match), which is why the double-click is caught
    by a raw viewport event filter — a handler-level test would pass with the broken
    signal route. Never on the eye column: clicks there stay visibility toggles."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    with desktop() as app:
        app.load_file(data_path("3nir.pdb"))
        process_events()
        first = app._active_model_id
        app.load_file(data_path("1ubq.pdb"))
        process_events()
        second = app._active_model_id
        assert second != first                        # the second load is active
        controls = app._controls
        tree = controls._loaded_tree

        # The gesture is an OBJECT select: Mol*'s own framing, never the oriented one.
        orients = []
        for mid in (first, second):
            app.session_for(mid).orient_camera = \
                lambda *a, **k: orients.append(1)

        def rect_center(mid, col=1):
            for i in range(tree.topLevelItemCount()):
                node = tree.topLevelItem(i)
                if node.data(0, Qt.ItemDataRole.UserRole) == ("model", mid):
                    return tree.visualRect(tree.indexFromItem(node, col)).center()
            raise AssertionError("no row for %s" % mid)

        # The plain case: a double-click gesture on the row that is already active.
        pos = rect_center(second)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        QTest.mouseDClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        process_events()
        assert controls._select_expr.text() == "all"
        n = app.session_for(second).model.get_hierarchy().atoms_size()
        assert len(app._scene_selection.get(second, [])) == n

        # One gesture on the non-active model, the tree rebuilding between the clicks.
        app.select_by_expression("")
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton,
                         pos=rect_center(first))
        process_events()                              # deferred activation + rebuild
        QTest.mouseDClick(tree.viewport(), Qt.MouseButton.LeftButton,
                          pos=rect_center(first))    # re-found: the rebuild moved it
        process_events()
        assert app._active_model_id == first
        assert controls._select_expr.text() == "all"
        n = app.session_for(first).model.get_hierarchy().atoms_size()
        assert len(app._scene_selection.get(first, [])) == n, (
            "the whole model should be selected in one gesture")
        assert not orients, "an object select must not use the oriented framing"

        # The eye column never selects: a double-click there is two toggles.
        app.select_by_expression("")
        pos = rect_center(first, col=0)
        QTest.mouseClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        QTest.mouseDClick(tree.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        process_events()
        assert not app._scene_selection.get(first), (
            "an eye-column double-click must not select")
        assert app._model_entry(first)["visible"], "the two toggles should cancel out"


def exercise_removing_a_model_clears_its_selection_text():
    """The selection box describes one model's selection. Removing that model (the
    trash can) clears the text — a leftover expression about a gone model reads as a
    live selection of nothing. Removing an unrelated model leaves it alone."""
    with desktop() as app:
        app.load_file(data_path("3nir.pdb"))
        process_events()
        first = app._active_model_id
        app.load_file(data_path("1ubq.pdb"))
        process_events()
        second = app._active_model_id
        controls = app._controls

        controls._run_selection("resseq 29")          # applies to the active model
        assert controls._select_expr.text() == "resseq 29"

        app.remove_model(first)                       # unrelated model: text stays
        process_events()
        assert controls._select_expr.text() == "resseq 29"

        app.remove_model(second)                      # the model the text described
        process_events()
        assert controls._select_expr.text() == ""
        assert controls._selection_label.text() == "None"


def exercise_a_click_and_a_typed_selection_are_one_pipeline():
    """The unification: with no click mode armed, a viewport atom click selects
    through exactly the pipeline a typed selection takes — oriented framing,
    isolation clip, neighborhood context — and the selection box shows the
    equivalent expression. The residue unit is exercised here (the granularity
    control's two settings and its table-following are covered in
    tst_desktop_interaction). A tool that owns clicks (Pick mode) keeps them: the
    panel follows the model, nothing else changes."""
    import json

    with desktop() as app:
        app.load_file(data_path("3nir.pdb"))
        process_events()
        first = app._active_model_id
        app.load_file(data_path("1ubq.pdb"))
        process_events()
        second = app._active_model_id
        controls = app._controls
        controls._pick_granularity.setCurrentIndex(
            controls._pick_granularity.findData("residue"))  # the residue unit
        session = app.session_for(first)
        calls = []
        session.orient_camera = lambda *a, **k: calls.append("orient")
        session.set_clip = lambda *a, **k: calls.append("clip")

        # "Click" a CA of residue 29 in the NON-active model, through the session's
        # real message path, exactly as the viewer reports it.
        atoms = session.model.get_hierarchy().atoms()
        def picked_atom(index):
            return {"id": index, "name": "C", "resname": "UNL",
                    "resseq": 1, "chain": "A", "altloc": "",
                    "index": index, "repr": "ball-and-stick"}
        idx = next(i for i, a in enumerate(atoms)
                   if a.parent().parent().resseq_as_int() == 29
                   and a.name.strip() == "CA")
        session._on_message(json.dumps(
            {"type": "pick", "empty": False, "atom": picked_atom(idx)}))
        process_events()

        assert app._active_model_id == first             # the panel followed
        expected = sorted(a.i_seq for a in atoms[idx].parent().parent().atoms())
        assert sorted(app._scene_selection.get(first, [])) == expected, (
            "the click should select the clicked residue, whole")
        assert "resid 29" in controls._select_expr.text(), controls._select_expr.text()
        assert "orient" in calls, "a click gets the same oriented framing as typing"

        # The neighborhood context covers the residue plus neighbors, and clears
        # with the selection.
        entry = app._model_entry(first)
        context = entry.get("context_on")
        assert context and set(expected) <= set(context)
        assert len(context) > len(expected), "context should reach neighboring residues"

        # The Mol* focus look: the ribbon steps aside in the context region — the
        # main layer is restricted away from the context atoms, and the extra
        # ball-and-stick layer carries them alone.
        reps = list(session._representations.values())
        assert len(reps) == 2, (
            [(r.get("id"), r.get("type"), "on" in r) for r in reps],
            entry.get("reps"), app._default_model_reps)
        cartoon = next(r for r in reps if "cartoon" in r["type"])
        stick = next(r for r in reps if r is not cartoon)
        assert "ball" in stick["type"] and "on" in stick
        assert "on" in cartoon, "the ribbon must step aside in the context region"

        # SHIFT-click grows the selection by another residue WITHOUT moving the
        # camera — re-framing would fight the accumulating gesture — while the clip
        # sphere and the context re-fit the union so the addition is visible. The box
        # shows the union expression.
        calls.clear()
        idx2 = next(i for i, a in enumerate(atoms)
                    if a.parent().parent().resseq_as_int() == 5
                    and a.name.strip() == "CA")
        session._on_message(json.dumps(
            {"type": "pick", "empty": False, "atom": picked_atom(idx2),
             "shift": True}))
        process_events()
        both = sorted(set(expected)
                      | {a.i_seq for a in atoms[idx2].parent().parent().atoms()})
        assert sorted(app._scene_selection.get(first, [])) == both
        assert "orient" not in calls, "shift-grow must not move the camera"
        assert "clip" in calls, "the sphere must re-fit the grown selection"
        text = controls._select_expr.text()
        assert "resid 29" in text and "resid 5" in text and " or " in text, text
        assert set(both) <= set(entry.get("context_on") or [])

        # Shift-clicking a residue already selected removes it; emptying the
        # selection this way clears everything, like an empty expression.
        session._on_message(json.dumps(
            {"type": "pick", "empty": False, "atom": picked_atom(idx2),
             "shift": True}))
        process_events()
        assert sorted(app._scene_selection.get(first, [])) == expected
        session._on_message(json.dumps(
            {"type": "pick", "empty": False, "atom": picked_atom(idx),
             "shift": True}))
        process_events()
        assert not app._scene_selection.get(first)
        assert controls._select_expr.text() == ""
        assert entry.get("context_on") is None

        app.select_by_expression("")
        assert entry.get("context_on") is None
        reps = list(session._representations.values())
        assert len(reps) == 1 and "on" not in reps[0], (
            "clearing the selection must restore the unrestricted main layer")

        # Pick mode owns its clicks: the same pick only points the panel.
        app.enable_mouse_selection()
        app.session_for(second)._on_message(json.dumps(
            {"type": "pick", "empty": False, "atom": picked_atom(0)}))
        process_events()
        assert app._active_model_id == second
        assert not app._scene_selection.get(second), (
            "in Pick mode the pick must not replace the selection")


def exercise_a_single_residue_selection_gets_the_oriented_framing():
    """Typing one residue frames it the standard way -- N left, C right, side chain up
    -- via the same orientation the space-bar navigation uses. Anything that is not
    exactly one amino acid falls back to the plain center-and-frame focus."""
    import numpy as np

    with desktop() as app:
        app.load_file(data_path("3nir.pdb"))
        process_events()
        entry = app._model_entry(app._active_model_id)
        session = entry["session"]

        calls = []
        session.orient_camera = lambda *a, **k: calls.append(("orient", a, k))
        session.focus = lambda atoms: calls.append(("focus", list(atoms)))
        session.set_clip = lambda front, back, radius=None, center=None, ref=None: \
            calls.append(("clip", front, back, radius, center))

        # The selection behavior switches, routed: Focus is the pane checkbox; the
        # clip side is the object's Clip sphere mode, defaulting to "selection".
        # A mode-Off selection frames and orients identically but asks the viewer
        # to leave the scene unclipped -- and applies no isolation sphere either.
        controls = app._controls
        assert controls._focus_on_select.isChecked()
        assert app._sphere_state(entry)["mode"] == "selection"
        app.set_model_sphere(mid := app._active_model_id, "off")
        calls.clear()                     # the mode switch itself sent the lift
        controls._run_selection("resseq 29")
        unclipped = [c for c in calls if c[0] == "orient"]
        assert unclipped and unclipped[-1][2].get("clip") is False, (
            "the Clip sphere mode did not route")
        assert not [c for c in calls if c[0] == "clip"], (
            "a clip-off selection must not apply the isolation sphere")
        app.set_model_sphere(mid, "selection")
        calls.clear()

        app.select_by_expression("resseq 29")
        orients = [c for c in calls if c[0] == "orient"]
        assert orients, [c[0] for c in calls]
        assert orients[-1][2].get("clip", True) is True, "default apply should clip"
        target, up, direction, radius, extents = orients[-1][1]
        assert all(e >= 2.0 for e in extents), extents
        # The vectors are a real frame: unit, orthogonal, aimed at the residue.
        assert abs(np.linalg.norm(up) - 1.0) < 1e-6
        assert abs(np.linalg.norm(direction) - 1.0) < 1e-6
        assert abs(np.dot(up, direction)) < 1e-6
        assert radius > 0
        atoms = session.model.get_hierarchy().atoms()
        # Centered on the selection's mass, not on CA: with the side chain as "up", CA
        # sits at the bottom of the picture, and a CA-centered view rides high by half a
        # side chain. The camera target must be the middle of what is shown.
        sel_xyz = np.array([a.xyz for a in atoms
                            if a.parent().parent().resseq_as_int() == 29])
        assert np.linalg.norm(np.array(target) - sel_xyz.mean(axis=0)) < 1e-6, (
            "not centered on the selection's center of mass")

        # Everything else frames by its principal axes: a residue range reads with the
        # chain running left-to-right (first selected atom leftward of the last)...
        app.select_by_expression("resseq 5:14")
        orients = [c for c in calls if c[0] == "orient"]
        assert len(orients) >= 2, "a multi-residue selection was not framed"
        target, up, direction, radius, extents = orients[-1][1]
        assert abs(np.dot(up, direction)) < 1e-6
        # Ten residues of chain run mostly along the long (right) axis: the width the
        # camera must frame dwarfs the slab depth, which is the number pair a single
        # bounding radius could not express.
        assert extents[0] > extents[2], extents
        span_atoms = [np.array(a.xyz) for a in atoms
                      if 5 <= a.parent().parent().resseq_as_int() <= 14]
        right = np.cross(np.asarray(direction), np.asarray(up))
        right = right / np.linalg.norm(right)
        chain_span = span_atoms[-1] - span_atoms[0]
        assert np.dot(right, chain_span) > 0, "the chain does not run left-to-right"

        # Every clipped, focused selection gets the isolation sphere: sized to the
        # selection plus context, and centered ON the selection, never on the camera
        # target -- the clip lands mid-flight, and a camera-centered sphere sat on the
        # old view and blanked the viewport (worst with several models loaded).
        clips = [c for c in calls if c[0] == "clip"]
        assert clips and clips[-1][3] is not None and clips[-1][3] > 4.0, clips[-1:]
        assert (clips[-1][1], clips[-1][2]) == (0.0, 1.0), "the slab handles moved"
        assert clips[-1][4] is not None and (
            np.linalg.norm(np.asarray(clips[-1][4], dtype=float)
                           - np.asarray(target, dtype=float)) < 1e-6), (
            "the sphere is not centered on the framed selection")

        # ...while a shape with no frame at all keeps the plain center-and-frame focus.
        app.select_by_expression("resseq 5 and name CA")
        focus_calls = [c for c in calls if c[0] == "focus"]
        assert focus_calls, "a lone atom cannot be oriented"
        assert calls[-1][0] == "clip" and calls[-1][3] >= 4.0 \
            and calls[-1][4] is not None, (
            "even a plain focus should isolate the neighborhood, centered on it")

        app.select_by_expression("")
        assert calls[-1] == ("clip", 0.0, 1.0, None, None), (
            "clearing the selection must lift the isolation sphere")

        # A clip-off selection after a clipped one lifts the standing sphere --
        # otherwise the old sphere keeps cutting the new view.
        app.select_by_expression("resseq 29")
        assert calls[-1][0] == "clip" and calls[-1][3] is not None
        app.select_by_expression("resseq 30", clip=False)
        assert calls[-1] == ("clip", 0.0, 1.0, None, None), (
            "a clip-off selection must lift the sphere a clipped one left")

        # An OBJECT select (the row double-click) is deliberately not a fragment
        # selection: every atom selected, Mol*'s own whole-object framing, no
        # principal-axes orientation, no isolation sphere -- and it lifts a sphere a
        # fragment selection left, since the object view must show all of it.
        app.select_by_expression("resseq 29")            # leaves a sphere
        calls.clear()
        n = app.select_object(app._active_model_id)
        assert n == session.model.get_hierarchy().atoms_size()
        assert len(app._scene_selection.get(app._active_model_id, [])) == n
        assert not [c for c in calls if c[0] == "orient"], (
            "an object select must not use the oriented framing")
        assert ("clip", 0.0, 1.0, None, None) in calls, (
            "an object select must lift a standing isolation sphere")
        assert [c for c in calls if c[0] == "focus"], (
            "an object select frames with Mol*'s own focus")


def exercise_the_validation_tutorial_advances_when_validation_runs():
    """Load the demo, run validation, read the results."""
    with desktop() as app:
        controls = app._controls
        controls._start_tutorial(tutorial.validation_tutorial())
        process_events()
        assert progress(app) == "Step 1 / 3"
        # The step-2 target is the play button that runs the ticked checks.
        assert controls._validate_btn.toolTip().startswith("Run the ticked checks")

        # 1TEC arrives with the tutorial: the structure the steps talk about is the one
        # on screen, which is the whole reason the loader exists.
        assert [m["name"] for m in app._models] == ["1tec.pdb"]
        controls._tutorial_next()                     # orientation step
        assert progress(app) == "Step 2 / 3"

        # Step 2 advances once validation has cached results. Stood in for rather than
        # run: a real MolProbity pass is exercised by tst_validation.py, and repeating it
        # here would add a minute to say nothing new about the coach.
        mid = app._active_model_id
        assert not app._model_entry(mid).get("validation")
        app._model_entry(mid)["validation"] = {"rotalyze": object()}
        done_and_next(controls)
        assert progress(app) == "Step 3 / 3"
        assert app._viewport.coach_next.text() == "Finish"

        controls._tutorial_next()
        assert app._viewport.coach_bar.isHidden()


def exercise_the_hotspots_tutorial_advances_when_the_score_and_field_appear():
    """Load the demo, find hotspots, show the 3-D field, read the wrap-up."""
    with desktop() as app:
        controls = app._controls
        controls._start_tutorial(tutorial.hotspots_tutorial())
        process_events()
        assert progress(app) == "Step 1 / 5"
        assert [m["name"] for m in app._models] == ["1tec.pdb"]

        controls._tutorial_next()                     # orientation step
        assert progress(app) == "Step 2 / 5"

        # Step 2 advances once a score is cached. Stood in for rather than run: a real
        # scoring pass is exercised by tst_hotspots.py, and repeating it here would say
        # nothing new about the coach.
        mid = app._active_model_id
        assert app._model_entry(mid).get("hotspots") is None
        app._model_entry(mid)["hotspots"] = object()
        done_and_next(controls)
        assert progress(app) == "Step 3 / 5"

        controls._tutorial_next()                     # reading the worklist
        assert progress(app) == "Step 4 / 5"

        # Step 4 describes the 3-D field rather than asking for it: the field is on by
        # default, so a step whose predicate was "is the box ticked?" would tick itself
        # off the moment it was reached and teach nothing.
        assert controls._hotspot_show3d.isChecked(), "the 3-D field is not on by default"
        controls._poll_tutorial_done()
        assert progress(app) == "Step 4 / 5", "a describing step moved on its own"
        controls._tutorial_next()
        assert progress(app) == "Step 5 / 5"
        assert app._viewport.coach_next.text() == "Finish"

        controls._tutorial_next()
        assert app._viewport.coach_bar.isHidden()


def exercise_the_cryo_em_tutorial_refines_a_shaken_model_into_its_density():
    """A model sitting *off* its density, paired as one group; real-space refinement
    settles it back in and the map-model correlation climbs -- the claim the tutorial
    exists to make.

    The real tutorial fetches deposited data (7BV2 / EMD-30210) and rigidly displaces
    one helix; the suite must run offline, so the coach is exercised over the synthetic
    fixture instead -- the same shape (a paired model off its density) driving the same
    steps and predicates."""
    if not have("mmtbx.monomer_library.pdb_interpretation", "iotbx.map_model_manager"):
        print("    (skipped: pdb_interpretation / map_model_manager not available)")
        return

    with desktop() as app:
        controls = app._controls
        build = tutorial.cryo_em_refinement_tutorial()
        build.loader = lambda d: d.load_real_space_refinement_demo()
        controls._start_tutorial(build)
        process_events()
        assert progress(app) == "Step 1 / 3"

        assert len(app._models) == 1
        assert len(app._volumes) == 1
        gid = app._models[0]["group"]
        mmm = app.group_mmm(gid)
        assert gid is not None and mmm is not None
        assert app.map_for_model() is not None
        done_and_next(controls)   # step 1 waits on the pair; it is on screen
        assert progress(app) == "Step 2 / 3"

        mmm.set_resolution(3.0)
        cc_before = float(mmm.map_model_cc())

        statuses = []
        app.bridge.status_changed.connect(statuses.append)
        app.minimize_model(use_map=True)
        pump_until(lambda: not app._minimize_idle.is_set(),
                   "minimization never started", timeout=REFINE_TIMEOUT_S)
        done_and_next(controls)
        assert progress(app) == "Step 3 / 3"

        # Let it settle into the density before reading the correlation back.
        pump_while(
            lambda: not any("holding" in s or "rmsd" in s for s in statuses),
            timeout=REFINE_TIMEOUT_S)
        stop_minimizing(app)

        assert float(mmm.map_model_cc()) > cc_before


def exercise_the_xray_tutorial_walks_the_difference_map_loop():
    """Load model and reflections, phase them, arm the live difference map, see one, then
    minimize into the density. Every step's predicate ticks off against real app state."""
    if not have("mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: pdb_interpretation not available)")
        return

    with desktop() as app:
        controls = app._controls
        controls._start_tutorial(tutorial.xray_refinement_tutorial())
        process_events()
        assert progress(app) == "Step 1 / 6"

        # The model and its amplitudes come with the tutorial.
        assert len(app._models) == 1
        assert len(app._reflections) == 1
        assert app.map_for_model() is None                  # not phased yet
        controls._tutorial_next()                           # orientation step
        assert progress(app) == "Step 2 / 6"

        mid, rid = app._models[0]["id"], app._reflections[0]["id"]
        app.make_maps(rid, mid)
        pump_until(lambda: app.map_for_model(mid) is not None,
                   "phasing never produced a map", timeout=PHASE_TIMEOUT_S)
        assert any("mFo-DFc" in v["name"] for v in app._volumes)
        done_and_next(controls)
        assert progress(app) == "Step 3 / 6"

        assert not app._live_diff
        app.set_live_difference_map(True)
        assert app._live_diff
        done_and_next(controls)
        assert progress(app) == "Step 4 / 6"

        # Step 4 waits for a live difference window to reach the viewport. Driving a real
        # refine drag needs the viewer, so the count is bumped directly -- the point is
        # that the step keys off _diff_boxes, which only _diff_worker raises and nothing
        # ever resets.
        assert app._diff_boxes == 0
        controls._poll_tutorial_done()
        assert progress(app) == "Step 4 / 6"                # no drag yet, so it waits
        app._diff_boxes += 1
        done_and_next(controls)
        assert progress(app) == "Step 5 / 6"

        app.minimize_model(use_map=True)
        pump_until(lambda: not app._minimize_idle.is_set(),
                   "minimization never started", timeout=REFINE_TIMEOUT_S)
        done_and_next(controls)
        assert progress(app) == "Step 6 / 6"
        stop_minimizing(app)


# -- the bundled examples -----------------------------------------------------


def exercise_the_metal_example_and_its_sample_edits_file():
    """The bundled metal site loads -- Zn, water, histidines -- and the bundled edits file
    applies to it, adding the Zn-water coordination bond cctbx does not restrain on its
    own."""
    if not have("mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: pdb_interpretation not available)")
        return

    site = sample_structure_path("zn_site.pdb")
    edits = sample_structure_path("zn_site_edits.phil")
    assert site is not None and edits is not None

    with desktop() as app:
        app.load_files([str(site)])
        pump_until(lambda: app._models, "the metal site never loaded")

        mid = app._active_model_id
        names = set(a.name.strip() for a in
                    app._model_entry(mid)["session"].model.get_hierarchy().atoms())
        assert {"ZN", "O", "NE2"} <= names   # metal, water, coordinating His nitrogen
        # Isolated histidines are not a polymer, so it draws ball-and-stick rather than
        # an empty cartoon.
        assert app._model_entry(mid)["rep"] == "ball-and-stick"

        assert app.model_edits(mid) == []
        assert app.load_edits(mid, str(edits)) == 1        # the Zn-water bond
        loaded = app.model_edits(mid)
        assert len(loaded) == 1
        assert loaded[0]["kind"] == "bond"


def exercise_the_ligand_fitting_demo_makes_maps_and_fits_atp():
    """A ligand-free model plus reflections that contain ATP. Making maps yields a paired
    2mFo-DFc and a difference map, and ATP fits back into the blob it came from -- the
    Phenix ligand-fitting tutorial, self-contained."""
    if not have("mmtbx.monomer_library.pdb_interpretation", "numpy"):
        print("    (skipped: pdb_interpretation / numpy not available)")
        return
    if not monomer_library():
        print("    (skipped: no monomer library, so no ATP restraints)")
        return
    import numpy as np

    with desktop() as app:
        app.load_ligand_fitting_demo()
        process_events()
        assert len(app._models) == 1
        assert len(app._reflections) == 1
        assert app.map_for_model() is None                 # not phased yet

        labels = [a.text() for a in app._controls._build_get_menu().actions()]
        assert any("ligand" in text.lower() for text in labels)  # its tutorial is offered

        mid, rid = app._models[0]["id"], app._reflections[0]["id"]
        app.make_maps(rid, mid)
        pump_until(lambda: app.map_for_model(mid) is not None,
                   "phasing never produced a map", timeout=PHASE_TIMEOUT_S)
        assert any("mFo-DFc" in v["name"] for v in app._volumes)

        # A marker at the blob, then build and fit ATP into it.
        center = app._LIGAND_FITTING_CENTER
        app._markers.append({"id": "marker-1", "name": "m", "position": list(center),
                             "atom": None, "visible": True})
        before = set(m["id"] for m in app._models)

        app.fit_ligand_at_marker("marker-1", "ATP", fit=True, trials=8)
        pump_until(lambda: set(m["id"] for m in app._models) != before,
                   "the ligand never appeared", timeout=FIT_TIMEOUT_S)

        ligand = next(m for m in app._models if m["id"] not in before)
        fitted = ligand["session"].model.get_sites_cart().as_numpy_array().mean(0)
        assert np.linalg.norm(fitted - np.array(center)) < 4.0     # into the blob


# -- where they are offered ---------------------------------------------------


def heading_text(action):
    """The visible text of a menu section heading, or None if it is not one."""
    if not isinstance(action, QWidgetAction):
        return None
    widget = action.defaultWidget()
    return widget.text() if isinstance(widget, QLabel) else None


def exercise_help_and_the_two_menus():
    """Help is a placeholder; Open holds the ways data gets on screen, Tutorials the
    walkthroughs -- fetching lives with opening, where a reader looks for it."""
    with desktop() as app:
        controls = app._controls
        controls._on_help()
        assert "documentation" in controls._status_label.text().lower()

        open_labels = [a.text() for a in controls._build_open_menu().actions()]
        assert any("Open file" in text for text in open_labels)
        assert any("PDB / EMDB" in text for text in open_labels)

        get_labels = [a.text() for a in controls._build_get_menu().actions()]
        assert not any("PDB / EMDB" in text for text in get_labels), (
            "fetch is still in the tutorials menu")
        assert any("restraint" in text.lower() for text in get_labels)


def exercise_every_menu_item_a_tutorial_names_actually_exists():
    """A tutorial that says "click **X**" must be naming something the menu has.

    Nothing checked this, and it drifted: four steps sent the reader to a **Demos**
    button, which had been renamed **Get** long enough ago that the old name appeared
    nowhere else. A tutorial is the one place in the app where a stale label is not a
    cosmetic problem -- the reader cannot proceed, and assumes they have misunderstood
    rather than that the instruction is wrong.

    Only bolded phrases containing a parenthesis are checked, which is what a menu entry
    looks like here; bolding is also used for emphasis, and this is not a spell-checker.
    """
    import re

    from pxviewer import tutorial

    with desktop() as app:
        labels = {a.text().strip() for a in app._controls._build_get_menu().actions()}
        labels |= {a.text().strip() for a in app._controls._build_open_menu().actions()}
        for tut in tutorial.all_tutorials():
            for index, step in enumerate(tut.steps):
                for phrase in re.findall(r"\*\*([^*]+)\*\*", step.text or ""):
                    if "(" not in phrase:
                        continue
                    assert phrase in labels, (
                        "%s step %d names a menu item that does not exist: %r"
                        % (tut.title, index, phrase))


def exercise_the_get_menu_lists_the_online_examples_and_tutorials():
    """The Tutorials menu is exactly the tutorials, in their settled order -- no
    headings left to explain, since fetching moved under Open and there is no separate
    examples section (every bundled example is a tutorial's opening scene)."""
    with desktop() as app:
        controls = app._controls
        actions = controls._build_get_menu().actions()
        tutorials = [a.text() for a in actions
                     if not a.isSeparator() and a.text().strip()]
        assert [t.lower() for t in tutorials] == [t.lower() for t in TUTORIAL_TITLES]

        # One tutorials button (capped, with the menu) and one Open button whose menu
        # holds both ways of getting data on screen.
        buttons = controls.widget().findChildren(QPushButton)
        tut_buttons = [b for b in buttons if b.toolTip().startswith("Guided tutorials")]
        assert len(tut_buttons) == 1
        assert tut_buttons[0].menu() is not None
        open_buttons = [b for b in buttons if b.toolTip().startswith("Open a structure")]
        assert len(open_buttons) == 1 and open_buttons[0].menu() is not None
        assert not any(b.toolTip().startswith("Fetch an entry") for b in buttons)

        tabs = controls.widget().findChild(QTabWidget)
        # Tabs are icon-only, so the label lives in the tooltip.
        # Hotspots is not among them: it is a view of validation (same checks, same
        # analysis) and lives as a sub-tab there rather than beside Scene and Tools.
        assert [tabs.tabToolTip(i) for i in range(5)] == [
            "Scene", "Geometry", "Validation", "Tools", "Console"]
        assert all(not tabs.tabIcon(i).isNull() for i in range(tabs.count()))


def exercise_tutorial_schema_validates_before_the_coach():
    """A tutorial is UI state: malformed text, steps or callbacks must fail at
    construction, not halfway through a coach step or loader callback."""
    from libtbx.test_utils import raises

    for call in (
        lambda: tutorial.Step(3), lambda: tutorial.Step(""),
        lambda: tutorial.Step("text", done=3),
        lambda: tutorial.Step("text", target="target"),
        lambda: tutorial.Tutorial(3, [tutorial.Step("text")]),
        lambda: tutorial.Tutorial("", [tutorial.Step("text")]),
        lambda: tutorial.Tutorial("title", []),
        lambda: tutorial.Tutorial("title", "steps"),
        lambda: tutorial.Tutorial("title", [3]),
        lambda: tutorial.Tutorial("title", [tutorial.Step("text")], loader=3),
    ):
        with raises(ValueError):
            call()

    class Desktop:
        pass
    with raises(ValueError):
        tutorial._load_bundled(Desktop(), "1ubq.pdb")
    with raises(ValueError):
        tutorial._fetch_local_resolution(Desktop())

    built = tutorial.open_model_tutorial()
    assert built.title and all(isinstance(step, tutorial.Step)
                               for step in built.steps)


def exercise_the_tutorials_are_offered_in_a_settled_order():
    """Loading-first, writing-second. The Get menu and ``all_tutorials`` must agree, or
    the menu offers one thing and the coach starts another."""
    assert [t.title for t in tutorial.all_tutorials()] == TUTORIAL_TITLES


def run():
    # Every exercise here builds a DesktopApp, which reads its defaults from QSettings --
    # so the whole file runs against a fresh install's preferences, not the user's.
    with shipped_defaults():
        for name, fn in sorted(globals().items()):
            if name.startswith("exercise") and _exercise_selected(name):
                print("  %s" % name)
                sys.stdout.flush()
                fn()
    print("OK")


if __name__ == "__main__":
    run()
