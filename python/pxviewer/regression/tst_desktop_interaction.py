"""Driving the desktop: modes, minimization, markers, ligands, and what the panes say.

The through-line is that a control must never lie about what the app is doing. A run that
has converged but is still holding must not look idle; a button that started a job must
come back even when the job raises; the show-all-markers label has to track the individual
boxes rather than its own last click.

**Two exercises write real preference keys**, and every one of them builds a DesktopApp,
which reads those keys at construction. ``run()`` therefore wraps the lot in
``shipped_defaults()`` -- see its docstring for why redirecting QSettings to a temporary
directory does not work on macOS, which is a lesson learned the expensive way.
"""

from __future__ import absolute_import, division, print_function

import contextlib
import sys
import time

from libtbx.test_utils import approx_equal, raises

from pxviewer.regression.tst_utils import (closing_modals, data_path,
    desktop_settings, dispose, _exercise_selected, have, process_events,
    qt_application, shipped_defaults, skip, tmp_dir)

if not have("PySide6.QtWebEngineWidgets", "websockets", "iotbx.data_manager"):
    skip("PySide6 QtWebEngine / websockets / iotbx.data_manager not available")

QAPP = qt_application()

from PySide6.QtCore import QEvent, QPointF, Qt      # noqa: E402
from PySide6.QtGui import QMouseEvent               # noqa: E402
from PySide6.QtTest import QTest                   # noqa: E402
from PySide6.QtWidgets import (                     # noqa: E402
    QApplication, QCheckBox, QComboBox, QTableWidget)

from pxviewer.desktop import DesktopApp, _make_checkable_combo    # noqa: E402
from pxviewer.live import LiveSession               # noqa: E402

MINIMIZE_TIMEOUT_S = 40
BUILD_TIMEOUT_S = 60


class Recording_session(LiveSession):
    """A real session that keeps what it was told to draw.

    Only the marker payload is recorded: it is the one thing the viewer hit-tests
    against, so a drag that is meant to move a marker rather than tug the molecule
    depends on it having been sent.
    """

    def __init__(self, *args, **kwargs):
        super(Recording_session, self).__init__(*args, **kwargs)
        self.marker_updates = []

    def set_markers(self, markers, radius):
        self.marker_updates.append(([dict(m) for m in markers], radius))
        return super(Recording_session, self).set_markers(markers, radius)


@contextlib.contextmanager
def desktop(**kwargs):
    app = DesktopApp(port=0, **kwargs)
    app._webapp.start()
    with closing_modals():
        try:
            yield app
        finally:
            dispose(app)


@contextlib.contextmanager
def bare_desktop(**kwargs):
    """No webapp: enough for the pure control-state exercises, and quicker."""
    app = DesktopApp(port=0, **kwargs)
    with closing_modals():
        try:
            yield app
        finally:
            dispose(app)


def pump_until(predicate, what, timeout=BUILD_TIMEOUT_S):
    deadline = time.time() + timeout
    while time.time() < deadline and not predicate():
        process_events()
        time.sleep(0.02)
    process_events()
    assert predicate(), what


def settle(seconds=1.0):
    """Pump for a fixed spell, for the queued cross-thread signals that have no predicate
    of their own to wait on."""
    end = time.time() + seconds
    while time.time() < end:
        process_events()
        time.sleep(0.01)


def ubiquitin(app, name="1ubq"):
    return app._add_model(LiveSession.from_model_file(data_path("1ubq.pdb")), name)


def place_marker(app, mid="marker-1", position=(0.0, 0.0, 0.0)):
    app._markers.append({"id": mid, "name": "m", "position": list(position),
                         "atom": None, "visible": True})


def build_ligand(app, code="EOH", smiles="CCO", marker="marker-1"):
    """Build a ligand from SMILES at a marker and return its model entry."""
    place_marker(app, marker)
    before = set(m["id"] for m in app._models)
    app.fit_ligand_from_smiles_at_marker(marker, smiles, code, fit=False)
    pump_until(lambda: set(m["id"] for m in app._models) != before,
               "the ligand was never built")
    return next(m for m in app._models if m["id"] not in before)


def monomer_library():
    from pxviewer.geometry import monomer_library_available

    return monomer_library_available()


# -- modes --------------------------------------------------------------------


def accented(button):
    """Whether a button carries the filled accent that marks it as the live one.

    Not ``bool(styleSheet())``: the *inactive* button is given the plain framed look,
    which is also a stylesheet, so emptiness says nothing. The accent is a background
    fill, and that is the difference a glance actually picks up.
    """
    return "background:" in button.styleSheet()


def exercise_minimize_buttons_show_which_state_is_live():
    """A glance at the play/pause pair should say whether a run is going: only the live
    one is enabled and accented."""
    with bare_desktop() as app:
        controls = app._controls
        play, stop = controls._minimize_btn, controls._minimize_stop_btn

        assert play.isEnabled() and not stop.isEnabled()
        assert accented(play) and not accented(stop)

        app.bridge.minimizing_changed.emit(True)
        process_events()
        assert stop.isEnabled() and not play.isEnabled()
        assert accented(stop) and not accented(play)

        app.bridge.minimizing_changed.emit(False)
        process_events()
        assert play.isEnabled() and not stop.isEnabled()
        assert accented(play) and not accented(stop)


def exercise_pick_and_refine_drag_are_mutually_exclusive():
    """Coordinate-changing drag needs its own Tools button and cannot overlap selection --
    a drag would otherwise both move atoms and pick them."""
    with bare_desktop() as app:
        controls = app._controls
        assert not controls._pick_btn.isChecked()
        assert not controls._refine_drag_btn.isChecked()
        assert not app._selection_enabled and not app._tug_enabled

        controls._refine_drag_btn.click()
        assert controls._refine_drag_btn.isChecked()
        assert not controls._pick_btn.isChecked()
        assert app._tug_enabled and not app._selection_enabled

        controls._pick_btn.click()
        assert controls._pick_btn.isChecked()
        assert not controls._refine_drag_btn.isChecked()
        assert app._selection_enabled and not app._tug_enabled


def exercise_the_refine_drag_options_live_with_the_switch_that_arms_them():
    """Every option that shapes a drag sits in the box with the drag's own switch.

    They used to be a "Drag atoms" group on the Settings tab, two tabs from the button
    they described -- so much so that the group's hint label had to open by telling the
    reader where that button was. Folded away while the mode is off, because a setting for
    a mode nobody has armed is not actionable; the summary line carries the state instead.
    """
    with bare_desktop() as app:
        controls = app._controls

        # The Settings tab no longer builds a drag group at all.
        settings = controls._tabs.widget(controls._tab_labels.index("Settings"))
        titles = [b.title() for b in settings.findChildren(type(controls._appearance_box))]
        assert "Drag atoms" not in titles, titles

        # ... and the Tools tab does, around the switch. One box, because minimize and
        # a drag are one engine driven two ways: both drivers and every option that
        # shapes either live inside it.
        tools = controls._tabs.widget(controls._tab_labels.index("Tools"))
        box = next(b for b in tools.findChildren(type(controls._appearance_box))
                   if b.title() == "Refine")
        for w in (controls._refine_drag_btn, controls._tug_density_check,
                  controls._tug_continuous_check, controls._tug_livemap_check,
                  controls._tug_maps_check, controls._minimize_btn,
                  controls._minimize_map_check):
            assert box.isAncestorOf(w), w

        # Folded until armed, and the summary says what a drag would do either way.
        assert not controls._tug_options.isVisible()
        assert controls._tug_summary.text() == "sphere 8 Å", controls._tug_summary.text()
        controls._refine_drag_btn.click()
        assert controls._tug_options.isVisibleTo(box)
        controls._refine_drag_btn.click()
        assert not controls._tug_options.isVisibleTo(box)

        # The summary tracks the options, and reports only what is actually in force:
        # 'maps update' is checked but unavailable with nothing phased, so it stays out.
        assert controls._tug_maps_check.isChecked()
        assert not controls._tug_maps_check.isEnabled()
        controls._tug_continuous_check.setChecked(False)
        assert controls._tug_summary.text() == "sphere 8 Å · step per move"


def exercise_the_density_pull_is_named_once_for_both_drivers():
    """Minimize and a refine drag can each be pulled by the map. It is one idea, and it
    was offered twice -- first under two labels ('Use map' beside Minimize, 'Into the
    density' beside the drag), then under one label twice over, in two boxes forty lines
    apart. Now the idea is named once and the boxes name the two drivers, so the two
    can still differ without reading as unrelated features."""
    from PySide6.QtWidgets import QLabel

    from pxviewer.desktop import _INTO_DENSITY_TIP

    with bare_desktop() as app:
        controls = app._controls
        # The two checkboxes name operations, not the idea...
        assert controls._minimize_map_check.text() == "whole model"
        assert controls._tug_density_check.text() == "drag"
        # ...and the idea is named once, on a label they share a row with.
        box = controls._minimize_map_check.parentWidget()
        assert any(l.text() == "Into the density:" for l in box.findChildren(QLabel))

        # Nothing loaded, so each carries its own note about what to do first.
        assert "pair" in controls._minimize_map_check.toolTip().lower()
        assert "pair" in controls._tug_density_check.toolTip().lower()

        # A map arrives and both say the real thing again, rather than keeping the "no
        # map" note forever -- which is what they did, having only ever overwritten it.
        app.map_for_model = lambda mid=None: object()
        controls._update_minimize_map()
        controls._update_tug_density()
        assert controls._minimize_map_check.toolTip() == _INTO_DENSITY_TIP
        assert controls._tug_density_check.toolTip() == _INTO_DENSITY_TIP


def exercise_the_status_row_names_the_armed_mouse_mode():
    """Pick and Refine drag are armed on a tab and then used in the viewport, with the tab
    switched away from -- so nothing said what a click would now do. The status row is
    visible from every tab, so the armed mode is named there."""
    with bare_desktop() as app:
        controls = app._controls
        assert not controls._mode_chip.isVisible()

        controls._refine_drag_btn.click()
        assert controls._mode_chip.text() == "Refine drag"
        assert controls._mode_chip.isVisibleTo(controls._window)

        controls._pick_btn.click()          # the modes are exclusive; the chip follows
        assert controls._mode_chip.text() == "Pick"

        controls._pick_btn.click()
        assert not controls._mode_chip.isVisibleTo(controls._window)


def exercise_a_settled_drag_re_phases_the_maps_and_a_burst_costs_one():
    """A drag moves the model, so it leaves the maps describing atoms that are no longer
    there -- exactly what a minimization already re-phases for. Debounced, because fitting
    is a burst of pulls and each recompute is two transforms over the whole structure; and
    a drag running when the timer fires means the quiet spell was an illusion."""
    with bare_desktop() as app:
        done = []
        app._update_maps_if_live = done.append

        # Nothing phased against the model: nothing to bring up to date, and no timer.
        app._queue_post_drag_map_update({"id": "no-such-model"})
        process_events()
        assert app._drag_map_timer is None and done == []

        # Phased, and the release queues one -- across the worker/GUI thread hand-off the
        # drag actually uses, not by calling the GUI half directly.
        app.reflections_for_model = lambda mid=None: {"id": "reflections-1"}
        app._queue_post_drag_map_update({"id": "m"})
        process_events()
        assert app._drag_map_timer is not None and app._drag_map_timer.isActive()

        # A burst of releases collapses into one pending re-phase.
        for _ in range(4):
            app._schedule_map_update("reflections-1")
        assert app._drag_map_timer.isActive()
        assert done == []                          # nothing has fired yet

        # Firing while a drag is running waits out another spell rather than recomputing
        # against a model that is moving under the recompute.
        app._tug = object()
        app._fire_map_update()
        assert done == [] and app._drag_map_timer.isActive()

        app._tug = None
        app._fire_map_update()
        assert done == ["reflections-1"]

        # Switched off, a pending re-phase is dropped and no new one is queued.
        app._schedule_map_update("reflections-1")
        app.set_update_maps_after_drag(False)
        assert not app._drag_map_timer.isActive()
        app._queue_post_drag_map_update({"id": "anything"})
        process_events()
        assert done == ["reflections-1"]


def exercise_refine_drag_arm_is_exactly_pause():
    """Arming a drag stops a running minimization -- the same signal and the same status
    the Pause button raises. With nothing running it is a no-op, as Pause is."""
    with bare_desktop() as app:
        status = []
        app.bridge.status_changed.connect(status.append)

        app._on_tug("m", "arm", -1, None)
        process_events()
        assert not app._minimize_stop.is_set()
        assert status == []

        # A run is going, with idle cleared as minimize_model would leave it —
        # and it winds down promptly on the stop request, like a real worker's
        # finally setting the event (stop_minimization now waits on it).
        app._minimize_idle.clear()
        import threading
        threading.Timer(0.05, app._minimize_idle.set).start()
        app._on_tug("m", "arm", -1, None)
        process_events()
        armed = list(status)
        assert app._minimize_stop.is_set()
        assert armed and "stopping" in armed[-1].lower()

        status[:] = []
        app.stop_minimization()
        process_events()
        assert status == [armed[-1]]              # the identical message


def exercise_minimization_runs_continuously_until_stopped():
    """A convergent minimization is over in about a second -- too fast to watch or
    interrupt. So the run stays on after it converges, holding the model at its minimum,
    which gives a steady window to Stop or to hand the model to a drag."""
    if not have("mmtbx.refinement.geometry_minimization"):
        print("    (skipped: geometry_minimization not available)")
        return
    if not monomer_library():
        print("    (skipped: no monomer library)")
        return

    with desktop() as app:
        status = []
        app.bridge.status_changed.connect(status.append)
        app.load_files([data_path("1ubq.pdb")])
        process_events()

        app.minimize_model(use_map=False)
        pump_until(lambda: any("holding" in s for s in status),
                   "never reached the held state", timeout=MINIMIZE_TIMEOUT_S)
        assert not app._minimize_idle.is_set()     # held means still running

        # A second run while held must refuse, not spawn a parallel minimizer
        # racing set_sites_cart on the same model (figfuzz n04).
        try:
            app.minimize_model(use_map=False)
            raise AssertionError("re-entrant minimize accepted")
        except ValueError as exc:
            assert "already minimizing" in str(exc), str(exc)

        app.stop_minimization()
        pump_until(lambda: app._minimize_idle.is_set(),
                   "the run never ended", timeout=5)
        settle(0.3)
        assert any("bond rmsd" in s and "->" in s for s in status), \
            "no improvement summary"


# -- persisted preferences ----------------------------------------------------


def exercise_a_tiny_drag_leaves_the_zone_where_it_was():
    """A 0.1 A nudge must not rearrange the neighborhood. Without the interior hold
    (HOLD_SIGMA) the zone minimizer idealized the whole sphere's geometry the moment a
    drag began — ~100 atoms moved, up to 1.6 A, which exploded the live difference map
    with real-but-unwanted signal and read as a map-level bug. The hold keeps untouched
    atoms essentially where the user left them."""
    if not monomer_library():
        print("    (skipped: monomer library not available)")
        return
    import numpy as np

    from pxviewer.tug import Tug
    from iotbx.data_manager import DataManager

    dm = DataManager()
    dm.process_model_file(data_path("1ubq.pdb"))
    model = dm.get_model()
    model.process(make_restraints=True)
    before = model.get_sites_cart().as_numpy_array().copy()

    tug = Tug(model, 110, mode="sphere", radius=8.0)
    tug.set_target(tuple(before[110] + np.array([0.1, 0.0, 0.0])))
    tug.move_to(tuple(before[110] + np.array([0.1, 0.0, 0.0])))
    now = model.get_sites_cart().as_numpy_array()
    moved = np.linalg.norm(now - before, axis=1)
    assert moved.max() < 0.35, f"a 0.1 A nudge moved an atom {moved.max():.2f} A"
    assert (moved > 0.1).sum() < 40, (
        f"a 0.1 A nudge moved {(moved > 0.1).sum()} atoms more than 0.1 A")

    # The zone survives its drag: a finished Tug rebinds to another atom in the
    # SAME zone (~ms, where a rebuild is the occasional >1 s a grab goes dead for),
    # and refuses an atom outside it.
    tug.finish()
    neighbor = int(tug.indices[len(tug.indices) // 3])
    assert tug.rebind(neighbor), "an in-zone atom must rebind"
    assert tug.atom == neighbor
    far = next(i for i in range(model.get_number_of_atoms() - 1, -1, -1)
               if i not in set(int(x) for x in tug.indices))
    assert not tug.rebind(far), "an out-of-zone atom must force a fresh build"


def exercise_the_settle_wind_down_yields_to_pause_and_pending_drags():
    """The post-release wind-down is a flourish, and a flourish must never be the thing
    the user cannot interrupt. It plays only when nothing is waiting: the Pause button
    skips it, a drag already drained into the worker's batch skips it (the in-playback
    queue check cannot see those, and rapid grab/release bursts serialized into seconds
    of mandatory playback), and either way the resting frame still always shows."""
    import queue

    import numpy as np

    with bare_desktop() as app:
        class FakeTug:
            def settle(self, on_frame=None, max_iterations=200):
                for i in range(40):
                    on_frame(np.full((3, 3), float(i)))

        app._tug = FakeTug()
        pushes = []
        app._push_tug = lambda coords, force=False: pushes.append(float(coords[0][0]))
        app._tug_queue = queue.Queue()

        start = time.time()
        app._settle_tug()
        assert len(pushes) > 5, "the wind-down should play when nothing is waiting"
        assert pushes[-1] == 39.0
        assert time.time() - start >= 0.1          # actually paced, not dumped

        pushes[:] = []
        app._minimize_stop.set()
        start = time.time()
        app._settle_tug()
        assert pushes == [39.0], "Pause must skip straight to the resting frame"
        assert time.time() - start < 0.1
        app._minimize_stop.clear()

        pushes[:] = []
        start = time.time()
        app._settle_tug(animate=False)             # a later drag is already batched
        assert pushes == [39.0]
        assert time.time() - start < 0.1

        # The wind-down length is the user's knob: 0 freezes at once, and a longer
        # setting plays a longer decay.
        pushes[:] = []
        app.set_tug_settle_seconds(0.0)
        app._settle_tug()
        assert pushes == [39.0], "a zero wind-down must freeze immediately"
        app.set_tug_settle_seconds(0.4)
        pushes[:] = []
        start = time.time()
        app._settle_tug()
        assert len(pushes) > 5 and time.time() - start >= 0.2, (
            "a set wind-down should play for about that long")


def exercise_the_native_focus_neighborhood_stays_retired():
    """Mol*'s native click-focus display was replaced by pxviewer's own unified
    selection pipeline (a click and a typed selection get identical treatment; the
    local context is the Selection pane's Neighborhood checkbox). The old stored
    preference must be ignored — even a settings file that says "true" must not
    resurrect the native overlay alongside the unified one."""
    desktop_settings().setValue("defaults/focus_surroundings", "true")

    app = DesktopApp(port=0)
    try:
        assert app._focus_surroundings is False
        assert app._controls._context_on_select.isChecked()  # the replacement, default on
    finally:
        app.stop()


def exercise_new_model_show_and_representation_defaults_persist():
    """The layers and Show choices a new model opens with survive a restart, and are
    applied to the next model loaded."""
    settings = desktop_settings()
    settings.setValue("defaults/model_representations", '["cartoon"]')
    settings.setValue(
        "defaults/shown_structure_types",
        '["Protein", "Nucleic acid", "Sugar", "Ion", "Water", "Ligand / other"]')
    settings.sync()

    first = DesktopApp(port=0)
    try:
        first.set_default_model_representation("ball-and-stick", True)
        first.set_default_model_show("Water", False)
    finally:
        first.stop()

    second = DesktopApp(port=0)
    try:
        assert second._default_model_reps == ["cartoon", "ball-and-stick"]
        assert "Water" not in second._default_shown_types

        mid = ubiquitin(second)
        entry = second._model_entry(mid)
        assert entry["reps"] == ["cartoon", "ball-and-stick"]
        assert len(entry["session"]._representations) == 2
        assert entry["hidden_types"] == {"Water"}
    finally:
        second.stop()


# -- markers and ligands ------------------------------------------------------


def exercise_dragging_a_marker_moves_it_and_never_tugs():
    """A marker is a handle, not an atom. A Shift-drag on one moves the marker, detaching
    it from any snapped atom, and reports its position for the viewer's hit-test -- it
    must not start a molecule tug."""
    with desktop() as app:
        app._add_model(Recording_session.from_sites([[0, 0, 0], [1, 0, 0]]), "A")
        session = app._control_session()
        assert isinstance(session, Recording_session)

        app._on_marker([1.0, 2.0, 3.0], atom=1)        # placed, snapped to atom 1
        mid = app._markers[0]["id"]
        assert app._markers[0]["atom"] == 1
        assert session.marker_updates
        assert session.marker_updates[-1][0][0]["id"] == mid   # the viewer was told

        # An intermediate move updates the position and drops the atom it was snapped to.
        app._on_marker_move(mid, [4.0, 5.0, 6.0], final=False)
        assert app._markers[0]["position"] == [4.0, 5.0, 6.0]
        assert app._markers[0]["atom"] is None
        assert app._tug is None                        # never a molecule tug

        app._on_marker_move(mid, [7.0, 8.0, 9.0], final=True)
        assert app._markers[0]["position"] == [7.0, 8.0, 9.0]
        assert app._tug is None

        # A malformed placement/move must fail before the marker registry changes:
        # otherwise the bad entry keeps poisoning every later _draw_markers call.
        before = [dict(m) for m in app._markers]
        for call in (
            lambda: app._on_marker([1.0, 2.0], None),
            lambda: app._on_marker([0.0, float("nan"), 1.0], None),
            lambda: app._on_marker([0.0, 1.0, 2.0], atom=0.9),
            lambda: app._on_marker([0.0, 1.0, 2.0], atom=True),
            lambda: app._on_marker([0.0, 1.0, 2.0], atom=99),
            lambda: app._on_marker_move(mid, [1.0, 2.0], False),
            lambda: app._on_marker_move(mid, [1.0, float("nan"), 2.0], False),
            lambda: app.set_marker_visible(None, False),
            lambda: app.remove_marker(None),
        ):
            with raises((ValueError, IndexError)):
                call()
        assert [dict(m) for m in app._markers] == before


def exercise_placing_a_ligand_clears_the_input_fields():
    """After a ligand is placed the code and SMILES boxes clear, so the next one cannot
    silently inherit the previous code as its name. A failed build leaves the inputs
    untouched, so a typo can be fixed rather than retyped."""
    if not have("rdkit"):
        print("    (skipped: rdkit not available)")
        return

    with desktop() as app:
        controls = app._controls

        place_marker(app, "marker-1")
        controls._lig_code_edit.setText("EOH")
        controls._lig_smiles_edit.setText("CCO")
        before = len(app._models)
        controls._on_fit_ligand()
        pump_until(lambda: len(app._models) != before, "the ligand was never placed")

        assert controls._lig_code_edit.text() == ""
        assert controls._lig_smiles_edit.text() == ""

        place_marker(app, "marker-2")
        controls._lig_code_edit.setText("ABC")
        controls._lig_smiles_edit.setText("not_a_smiles!!!")
        before = len(app._models)
        controls._on_fit_ligand()
        settle(0.8)

        assert len(app._models) == before              # nothing placed
        assert controls._lig_code_edit.text() == "ABC"
        assert controls._lig_smiles_edit.text() == "not_a_smiles!!!"


def exercise_a_smiles_ligand_carries_and_saves_its_restraints():
    """A ligand built from SMILES carries its restraint CIF, the Loaded tree flags it as
    savable, and export writes the pair a refinement needs: the placed coordinates and
    the monomer dictionary beside them. An ordinary model has nothing to save."""
    if not have("rdkit"):
        print("    (skipped: rdkit not available)")
        return

    with desktop() as app, tmp_dir() as directory:
        import os

        ligand = build_ligand(app)
        assert ligand.get("restraints_cif")
        item = next(it for it in app._loaded_summary()["items"]
                    if it["id"] == ligand["id"])
        assert item["has_restraints_cif"] is True

        out = os.path.join(directory, "EOH.cif")
        app.save_restraints_cif(ligand["id"], out)
        text = open(out).read()
        for expected in ("generated by pxviewer", "SMILES_CANONICAL", "RDKit"):
            assert expected in text, expected

        # A protein model has no restraints of its own to save.
        app.load_files([data_path("1ubq.pdb")])
        process_events()
        protein = next(m for m in app._models if m["name"].endswith(".pdb"))
        protein_item = next(it for it in app._loaded_summary()["items"]
                            if it["id"] == protein["id"])
        assert protein_item["has_restraints_cif"] is False
        with raises(ValueError) as e:
            app.save_restraints_cif(protein["id"], os.path.join(directory, "nope.cif"))
        assert "no restraints" in str(e.value)

        # Export writes both halves in one step.
        coord, restraints = app.export_ligand(
            ligand["id"], os.path.join(directory, "EOH.mmcif"))
        assert os.path.basename(coord) == "EOH.mmcif"
        assert os.path.basename(restraints) == "EOH_restraints.cif"
        assert "_atom_site" in open(coord).read()             # placed coordinates
        assert "SMILES_CANONICAL" in open(restraints).read()  # the dictionary
        with raises(ValueError):
            app.export_ligand(protein["id"], os.path.join(directory, "prot.cif"))


def exercise_writing_a_restrained_model_as_mmcif_needs_no_probe():
    """Writing a model as mmCIF must emit coordinates, not a validation report.

    A ligand -- like any minimized model -- carries a restraints manager, and mmtbx's
    full ``model_as_mmcif`` would compute a clashscore that shells out to the external
    Probe binary, which is not present. The write has to succeed anyway.
    """
    if not have("rdkit"):
        print("    (skipped: rdkit not available)")
        return
    import os

    from iotbx.data_manager import DataManager

    with desktop() as app, tmp_dir() as directory:
        ligand = build_ligand(app)
        assert ligand["session"].model.restraints_manager_available()   # the Probe trigger

        out = os.path.join(directory, "EOH.cif")
        app.write_object("model", ligand["id"], out)      # must not raise
        DataManager().process_model_file(out)             # and it reparses


def exercise_authoring_saving_and_loading_restraint_edits():
    """Author a custom bond from a selection, round-trip it through a PHIL file, and
    confirm the model's restraints carry it. A duplicate -- a bond the library already
    restrains -- is refused and not stored."""
    if not have("rdkit", "mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: rdkit / pdb_interpretation not available)")
        return
    import os

    with desktop() as app, tmp_dir() as directory:
        ligand = build_ligand(app)
        mid = ligand["id"]
        model = ligand["session"].model
        names = [a.name.strip() for a in model.get_hierarchy().atoms()]

        def n_bonds():
            geometry = model.get_restraints_manager().geometry
            return geometry.pair_proxies().bond_proxies.simple.size()

        base = n_bonds()

        # Author a bond between C1 and O1, which are not natively bonded.
        app._scene_selection[mid] = [names.index("C1"), names.index("O1")]
        app.add_edit_from_selection(mid, "bond")
        assert len(app.model_edits(mid)) == 1
        item = next(it for it in app._loaded_summary()["items"] if it["id"] == mid)
        assert len(item["edits"]) == 1
        assert "bond" in item["edits"][0]["summary"]
        assert n_bonds() == base + 1          # the minimizer's restraints carry it

        # A duplicate is refused and the list is unchanged.
        app._scene_selection[mid] = [names.index("C1"), names.index("C2")]
        with raises(ValueError):
            app.add_edit_from_selection(mid, "bond")
        assert len(app.model_edits(mid)) == 1

        phil = os.path.join(directory, "edits.phil")
        app.save_edits(mid, phil)
        assert "geometry_restraints.edits" in open(phil).read()
        app.clear_edits(mid)
        assert app.model_edits(mid) == []
        assert app.load_edits(mid, phil) == 1
        assert len(app.model_edits(mid)) == 1


def exercise_loading_a_hand_written_edits_phil():
    """The user's own file, not one this app wrote.

    The round trip above proves save and load agree with each other, which they would
    even if both were wrong. This starts from the PHIL that ships beside ``zn_site.pdb``
    -- authored by hand, in the format cctbx and phenix read -- so it also pins that the
    format the rest of the world writes is the format this reads.
    """
    if not have("mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: pdb_interpretation not available)")
        return
    from pxviewer.geometry import monomer_library_available

    if not monomer_library_available():
        print("    (skipped: no monomer library)")
        return

    with desktop() as app:
        app.load_file(data_path("zn_site.pdb"))
        mid = app._models[0]["id"]
        model = app._model_entry(mid)["session"].model

        def n_bonds():
            return model.get_restraints_manager().geometry.pair_proxies(
                ).bond_proxies.simple.size()

        app._controls._ensure_restraints()
        before = n_bonds()

        assert app.load_edits(mid, data_path("zn_site_edits.phil")) == 1
        assert len(app.model_edits(mid)) == 1
        assert n_bonds() == before + 1        # the Zn-water bond cctbx does not add itself

        # It survives into the summary the tree and Appearance pane read.
        item = next(it for it in app._loaded_summary()["items"] if it["id"] == mid)
        assert "bond" in item["edits"][0]["summary"]


def exercise_a_phil_with_nothing_in_it_is_refused():
    """A misspelled scope parses to zero edits without complaint (see tst_edits.py), so
    this layer is what tells the user their file did nothing."""
    if not have("mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: pdb_interpretation not available)")
        return
    import os

    with desktop() as app, tmp_dir() as directory:
        app.load_file(data_path("zn_site.pdb"))
        mid = app._models[0]["id"]

        empty = os.path.join(directory, "nothing.phil")
        with open(empty, "w") as fh:
            fh.write("geometry_restraints.edit { bond { distance_ideal = 2.0 } }\n")

        with raises(ValueError) as e:
            app.load_edits(mid, empty)
        assert "no restraint edits" in str(e.value)
        assert app.model_edits(mid) == []


def exercise_a_phil_with_no_sigma_is_refused_and_says_which_edit():
    """Matching cctbx, which will not guess a weight. The message has to name the edit:
    a real edits file can hold a dozen, and "sigma missing" alone does not say where."""
    if not have("mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: pdb_interpretation not available)")
        return
    import os

    with desktop() as app, tmp_dir() as directory:
        app.load_file(data_path("zn_site.pdb"))
        mid = app._models[0]["id"]

        path = os.path.join(directory, "nosigma.phil")
        with open(path, "w") as fh:
            fh.write("""
            geometry_restraints.edits {
              bond {
                atom_selection_1 = "chain S and resseq 1 and name ZN"
                atom_selection_2 = "chain S and resseq 2 and name O"
                distance_ideal = 2.1
              }
            }
            """)

        with raises(ValueError) as e:
            app.load_edits(mid, path)
        assert "sigma" in str(e.value)
        assert "ZN" in str(e.value)           # which edit, not just that one was bad
        assert app.model_edits(mid) == []


def exercise_a_phil_naming_an_atom_that_is_not_there_is_refused():
    """Loading it must leave the model exactly as it was: a half-applied edit list is
    one a later minimize or drag cannot build restraints from."""
    if not have("mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: pdb_interpretation not available)")
        return
    from pxviewer.geometry import monomer_library_available

    if not monomer_library_available():
        print("    (skipped: no monomer library)")
        return
    import os

    with desktop() as app, tmp_dir() as directory:
        app.load_file(data_path("zn_site.pdb"))
        mid = app._models[0]["id"]
        app._controls._ensure_restraints()

        bad = os.path.join(directory, "typo.phil")
        with open(bad, "w") as fh:
            fh.write("""
            geometry_restraints.edits {
              bond {
                atom_selection_1 = "chain S and resseq 1 and name ZN"
                atom_selection_2 = "name NOSUCHATOM"
                distance_ideal = 2.1
                sigma = 0.05
              }
            }
            """)

        with raises(ValueError):
            app.load_edits(mid, bad)
        assert app.model_edits(mid) == []     # reverted, not left half-applied


def _model_with_an_unknown_ligand(directory):
    """Write a PDB whose ligand the monomer library cannot type. Returns its path."""
    from pxviewer import ligands as ligands_mod
    import os

    model = ligands_mod.build_ligand_from_smiles("CC(=O)Oc1ccccc1C(=O)O", "AIN", (0, 0, 0))
    hierarchy = model.get_hierarchy()
    for group in hierarchy.atom_groups():
        group.resname = "L01"
    path = os.path.join(directory, "unknown_ligand.pdb")
    with open(path, "w") as handle:
        handle.write(hierarchy.as_pdb_string(crystal_symmetry=model.crystal_symmetry()))
    return path


def exercise_an_unknown_ligand_can_be_given_restraints():
    """One unrecognized residue costs the whole model its restraints, so the app offers to
    infer a dictionary rather than leaving minimize, drag and the Geometry tab dead."""
    if not have("rdkit", "mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: rdkit / pdb_interpretation not available)")
        return
    if not monomer_library():
        print("    (skipped: no monomer library)")
        return

    with desktop() as app, tmp_dir() as directory:
        app.load_file(_model_with_an_unknown_ligand(directory))
        mid = app._models[0]["id"]

        unknown = app.unknown_ligands(mid)
        assert [u["code"] for u in unknown] == ["L01"]

        made = app.generate_ligand_restraints(mid)
        assert set(made) == {"L01"}
        assert "CC(=O)Oc1ccccc1C(=O)O" in made["L01"] or made["L01"]   # perceived chemistry
        assert app.unknown_ligands(mid) == []

        # The model now builds, which is the thing that was impossible before.
        model = app._model_entry(mid)["session"].model
        model.process(make_restraints=True)
        assert model.get_restraints_manager().geometry.pair_proxies(
            ).bond_proxies.simple.size() > 15


def exercise_declining_the_offer_leaves_the_model_alone():
    """``closing_modals`` rejects the dialog, which is the Cancel path: nothing is
    generated, and the model is left exactly as unbuildable as it was -- an inferred
    dictionary is a guess, and a refused guess must not be applied anyway."""
    if not have("rdkit", "mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: rdkit / pdb_interpretation not available)")
        return
    if not monomer_library():
        print("    (skipped: no monomer library)")
        return

    with desktop() as app, tmp_dir() as directory:
        app.load_file(_model_with_an_unknown_ligand(directory))
        mid = app._models[0]["id"]

        assert app._controls._offer_ligand_restraints(mid) is False
        assert [u["code"] for u in app.unknown_ligands(mid)] == ["L01"]


def exercise_minimize_offers_to_fix_a_ligand_that_blocks_it():
    """Minimize and drag build restraints on worker threads, which cannot ask the user
    anything -- so an unknown ligand made them fail with a line of cctbx text, and the
    offer to do something about it existed only in the Geometry tab.

    The check is free on a healthy model: it acts only when the background pre-warm has
    already failed and recorded why. Working it out at click time would mean a full
    interpretation pass on the GUI thread every time somebody pressed Minimize.
    """
    if not have("rdkit", "mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: rdkit / pdb_interpretation not available)")
        return
    if not monomer_library():
        print("    (skipped: no monomer library)")
        return

    with desktop() as app, tmp_dir() as directory:
        app.load_file(_model_with_an_unknown_ligand(directory))
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)

        # The warm runs on its own thread and records why it could not build.
        pump_until(lambda: "restraints_error" in entry,
                   "the failed pre-warm was never recorded")
        assert "Fatal problems" in entry["restraints_error"]

        # closing_modals rejects the dialog, so this is the decline path: the offer was
        # made, nothing was generated, and the recorded reason stands.
        app._controls._offer_restraints_if_blocked(mid)
        assert [u["code"] for u in app.unknown_ligands(mid)] == ["L01"]
        assert "restraints_error" in entry

        # Accepting it (driven directly here) clears the block.
        assert app.generate_ligand_restraints(mid, ["L01"])
        app._controls._offer_restraints_if_blocked(mid)
        assert entry.get("restraints_error") is None
        assert entry["session"].model.restraints_manager_available()


def exercise_a_healthy_model_is_never_asked_about_ligands():
    """The pre-flight must cost nothing on an ordinary model, or every Minimize would pay
    for an interpretation pass to be told there is no problem."""
    if not monomer_library():
        print("    (skipped: no monomer library)")
        return

    with desktop() as app:
        app.load_file(data_path("zn_site.pdb"))
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)
        pump_until(lambda: entry["session"].model.restraints_manager_available(),
                   "restraints never warmed")
        assert entry.get("restraints_error") is None
        app._controls._offer_restraints_if_blocked(mid)   # a no-op, and must not raise


# -- the live difference map --------------------------------------------------


def exercise_the_live_difference_map_streams_a_box_during_a_drag():
    """With a phased model and the live difference map on, arming a drag and feeding it a
    frame streams an mFo-DFc window to the model's session; disabling clears it.

    The whole wiring: arm, the background recompute worker, and teardown.
    """
    if not have("mmtbx.f_model", "numpy"):
        print("    (skipped: mmtbx.f_model / numpy not available)")
        return
    if not monomer_library():
        print("    (skipped: no monomer library)")
        return
    import os
    import struct

    import numpy as np

    from pxviewer.cctbx_io import read_model

    path = data_path("1ubq.pdb")
    model = read_model(path)

    with desktop() as app, tmp_dir() as directory:
        # A self-contained phased group: the bundled model, and reflections computed
        # from it so the phases have something to be right about.
        f_obs = abs(model.get_xray_structure().structure_factors(d_min=2.0).f_calc())
        f_obs.set_observation_type_xray_amplitude()
        dataset = f_obs.as_mtz_dataset(column_root_label="F")
        dataset.add_miller_array(f_obs.generate_r_free_flags(),
                                 column_root_label="FreeR_flag")
        mtz = os.path.join(directory, "d.mtz")
        dataset.mtz_object().write(mtz)

        app.load_files([path])
        app.load_files([mtz])
        pump_until(lambda: app._models and app._reflections, "nothing loaded")

        mid, rid = app._models[0]["id"], app._reflections[0]["id"]
        app.make_maps(rid, mid)
        pump_until(lambda: app.map_for_model(mid) is not None,
                   "phasing never produced a map", timeout=150)

        session = app._model_entry(mid)["session"]
        app._tug_session = session                 # as a drag 'begin' would set it
        # The window must contour at the difference map's OWN level, not a hardcoded
        # 3.0 — both are sigma-scaled, so the Level slider means one thing.
        diff = next(v for v in app._volumes if v.get("negative_color"))
        app.set_volume_iso(diff["id"], 2.5)
        app.set_live_difference_map(True)
        app._maybe_start_live_diff(mid, atom=model.get_number_of_atoms() // 2)
        assert app._diff_ctx is not None           # armed

        app._queue_live_diff(np.array(model.get_sites_cart(), dtype="float64"))
        pump_until(lambda: session._last_map_box is not None,
                   "no difference window ever arrived", timeout=90)
        assert struct.unpack_from("<I", session._last_map_box, 0)[0] == 4   # _TAG_MAP
        assert struct.unpack_from("<f", session._last_map_box, 8)[0] == 2.5, (
            "the window's contour must follow the difference map's level")

        # While the live window speaks for the difference map, the STATIC one is
        # suppressed — its stale red/green everywhere was a ghost the user had to
        # mentally ignore. A viewer render skip only: the entry's own visibility
        # (the eye) is untouched.
        assert app._diff_suppressed == [diff["ref"]]
        assert session._volume_visibility.get(diff["ref"]) is False
        assert diff["visible"] is True

        # A drag ending stops the stream but KEEPS the window: the object map is stale
        # until the maps are recomputed, and the settled window is the freshest local
        # truth around the tug.
        app._stop_live_diff()
        assert app._diff_ctx is None
        assert session._last_map_box is not None
        assert session._volume_visibility.get(diff["ref"]) is False  # still suppressed

        # Toggling the live map off removes it for real — and the static map returns.
        app.set_live_difference_map(False)
        assert session._last_map_box is None
        assert session._volume_visibility.get(diff["ref"]) is True
        assert app._diff_suppressed == []


# -- what the panes say -------------------------------------------------------


def exercise_the_selection_pane_describes_picked_atoms():
    """One atom is reported by hierarchy identity, coordinates, occupancy and B factor.

    A ribbon pick arrives as every atom in the residue, so it is presented as the residue
    rather than as a dump of those implementation-level atoms.
    """
    from types import SimpleNamespace

    with desktop() as app:
        mid = ubiquitin(app)
        controls = app._controls

        app._on_model_selection(mid, SimpleNamespace(indices=[0]))
        process_events()
        text = controls._selection_label.text()
        assert "1 atom selected" in text
        assert "1ubq · chain A · MET 1 · N (N)" in text
        assert "xyz 27.340, 24.430, 2.614" in text
        assert "occ 1.00 · B 9.67" in text

        model = app._model_entry(mid)["session"].model
        residue = model.get_hierarchy().only_model().chains()[0].residue_groups()[0]
        app._on_model_selection(
            mid, SimpleNamespace(indices=list(range(len(residue.atoms())))))
        process_events()
        text = controls._selection_label.text()
        assert text.startswith("1 residue selected · %d atoms" % len(residue.atoms()))
        assert "1ubq · chain A: MET 1" in text
        assert "Center " in text
        assert "B-factor mean " in text
        assert "· N (N)" not in text            # no per-atom dump

        app.clear_selection()
        process_events()
        assert controls._selection_label.text() == "None"


def exercise_the_clip_sphere_mode_lifts_a_standing_selection_clip():
    """The Appearance pane's Clip sphere mode is the whole selection-clip policy:
    "selection" (the default) fits a sphere to each selection, and switching the
    standing clip to Off lifts it, to On selection puts it back. And because
    stepping a table row or walking residues with Space is just selecting, the
    same mode governs both."""
    with desktop() as app:
        mid = ubiquitin(app)
        controls = app._controls
        entry = app._model_entry(mid)

        app.select_by_expression("resseq 5")        # mode is "selection" by default
        assert entry["_auto_clip"] is True
        assert None in entry["session"]._clips

        app.set_model_sphere(mid, "off")
        assert "_auto_clip" not in entry
        assert None not in entry["session"]._clips

        app.set_model_sphere(mid, "selection")      # symmetric: re-clips what stands
        assert entry["_auto_clip"] is True
        assert None in entry["session"]._clips

        # Stepping a table row is a selection, so it answers to the same mode.
        model, view = controls._component_model, controls._component_view
        app.set_model_sphere(mid, "off")
        view.selectRow(1)
        controls._push_component_selection_to_viewer()   # the debounced slot
        assert "_auto_clip" not in entry                 # off: stays open

        app.set_model_sphere(mid, "selection")
        view.selectRow(2)
        controls._push_component_selection_to_viewer()
        assert entry["_auto_clip"] is True               # armed: rows clip again
        assert None in entry["session"]._clips

        # The atoms table steps the same pipeline, one atom at a time.
        atom_model, atom_view = controls._atom_model, controls._atom_view
        atom_view.selectRow(0)
        controls._push_table_selection_to_viewer()
        assert entry["_auto_clip"] is True
        assert app._scene_selection.get(mid) == [atom_model.row_atom(0)]

        # And the space-bar residue walk honors it too.
        app.set_model_sphere(mid, "off")
        app.advance_residue(1)
        assert "_auto_clip" not in entry
        app.set_model_sphere(mid, "selection")
        app.advance_residue(1)
        assert entry["_auto_clip"] is True

        # A restraint row is a collection of atoms, so it takes the same selection
        # path: the sphere re-centers on the restraint's atoms rather than leaving
        # the residue's standing to hide them. And the fit is to the touched
        # *components* — a two-atom bond clips to the whole residue(s), so the
        # bond never cuts its own residue in half.
        import numpy as np
        app.show_restraint_notations(mid, [("bond", (0, 1))])
        assert entry["_auto_clip"] is True
        assert list(app._scene_selection.get(mid, ())) == [0, 1]
        atoms = entry["session"].model.get_hierarchy().atoms()
        bounds = app._component_bounds(atoms, [0, 1])
        assert len(bounds) > 2            # the residue, not just the bonded pair
        xyz = np.array([atoms[i].xyz for i in bounds], dtype=float)
        center = xyz.mean(axis=0)
        reach = float(np.linalg.norm(xyz - center, axis=1).max())
        sphere = entry["session"]._clips[None]
        assert approx_equal(sphere["radius"], reach + 4.0)
        assert approx_equal(np.linalg.norm(np.asarray(sphere["center"]) - center), 0.0)

        # The sphere's clearance is a setting: pad it and the next selection's
        # sphere is reach + the new padding.
        app._settings.setValue("selection/clip_padding", 7.5)
        app.show_restraint_notations(mid, [("bond", (2, 3))])
        bounds2 = app._component_bounds(atoms, [2, 3])
        xyz2 = np.array([atoms[i].xyz for i in bounds2], dtype=float)
        center2 = xyz2.mean(axis=0)
        reach2 = float(np.linalg.norm(xyz2 - center2, axis=1).max())
        assert approx_equal(entry["session"]._clips[None]["radius"], reach2 + 7.5)
        app._settings.setValue("selection/clip_padding", 4.0)

        # And clip off lifts it again for the same path.
        app.set_model_sphere(mid, "off")
        app.show_restraint_notations(mid, [("bond", (0, 1))])
        assert "_auto_clip" not in entry
        assert None not in entry["session"]._clips


def exercise_the_clip_on_selection_checkbox_aliased_the_sphere_mode():
    """The Selection pane's "Clip on selection" checkbox is a second face of the
    model's Clip sphere mode: toggling it flips the mode exactly like the
    Appearance dropdown's Off/"On selection" picks, the box reads whatever mode
    the active model is in (a dropdown pick to "view" unchecks it), and the
    toggle's choice persists as the selection/clip_on_apply default a later
    session seeds new models from."""
    with desktop() as app:
        mid = ubiquitin(app)
        controls = app._controls
        entry = app._model_entry(mid)
        box = controls._clip_on_select

        assert box.isChecked()                          # "selection" is the default
        assert app._sphere_state(entry)["mode"] == "selection"

        box.setChecked(False)                           # the write path
        assert app._sphere_state(entry)["mode"] == "off"
        assert str(app._settings.value("selection/clip_on_apply")) == "false"

        box.setChecked(True)
        assert app._sphere_state(entry)["mode"] == "selection"
        assert str(app._settings.value("selection/clip_on_apply")) == "true"

        # A mode the checkbox cannot express still reads through it — the
        # sphere change syncs the box without rewriting the stored default.
        app.set_model_sphere(mid, "view", radius=10.0)
        assert app._sphere_state(entry)["mode"] == "view"
        assert not box.isChecked()
        assert str(app._settings.value("selection/clip_on_apply")) == "true"

        # Re-checking re-arms "selection" — and, a selection standing, clips it
        # immediately, the same as the dropdown's own pick.
        app.select_by_expression("resseq 5")
        box.setChecked(True)
        assert app._sphere_state(entry)["mode"] == "selection"
        assert None in entry["session"]._clips

    # "Across restarts" is the same ini a new AppCore opens: written and flushed
    # to disk first, the stored preference seeds a fresh session's first model.
    st = desktop_settings()
    st.setValue("selection/clip_on_apply", "false")
    st.sync()
    try:
        with desktop() as app2:
            mid2 = ubiquitin(app2, "1ubq-again")
            assert app2._sphere_state(app2._model_entry(mid2))["mode"] == "off"
            assert not app2._controls._clip_on_select.isChecked()
    finally:
        st.setValue("selection/clip_on_apply", "true")
        st.sync()


def exercise_a_worker_thread_load_is_marshalled():
    """load()/run_javascript() on the viewport from a non-GUI thread reach the
    webengine on the Qt thread. Before the marshal this was a process-killing
    SIGTRAP inside UpdateWebPreferences — the k01 crash — so the exercise's
    assertion is simply that the queued call lands and the app is still here."""
    import threading

    with desktop() as app:
        landed = []
        app._viewport._do_load = lambda url: landed.append(url)
        t = threading.Thread(target=lambda: app._viewport.load("about:blank"))
        t.start()
        t.join(timeout=10)
        pump_until(lambda: landed, "the off-thread load never reached the view")

        got = []
        t = threading.Thread(
            target=lambda: app._viewport.run_javascript("1+1", got.append))
        t.start()
        t.join(timeout=10)
        pump_until(lambda: got, "the off-thread eval never ran")


def exercise_a_saved_view_round_trips():
    """A view file is the scene, restorable: objects, representations, colors,
    clip slab and sphere, hidden atoms and types, the standing selection and
    its context, the active model and the volume's full appearance surface all
    come back. Bundling is the default; opt-out keeps file references, but
    anything without an external source (a computed map here) still
    materializes — a reference that cannot resolve is not a view."""
    import os

    import numpy as np

    from pxviewer import viewstate
    from pxviewer.volume_io import VolumeData

    # Each desktop context is sequential, never nested: dispose() waits for every
    # pxviewer- thread in the process, so a restore built inside a live app's
    # `with` would wait on that app's own server threads until the timeout.
    with tmp_dir() as tmp:
      with desktop(can_hide=True) as app:
        app.load_file(data_path("1ubq.pdb"))
        mid = app._active_model_id
        entry = app._model_entry(mid)
        # Reach for the whole appearance surface, not the defaults: the point
        # of the save is that nothing reverts.
        app.set_model_representation(mid, "spacefill")
        # A saved app-owned stack can be multi-layer (the defaults pane allows
        # it); caller-added layers below must not swallow or replace it.
        entry["reps"] = ["spacefill", "ball-and-stick"]
        app._apply_model_rep(entry)
        app.set_model_color(mid, "bfactor")          # a value-color path
        app.set_model_value_domain(mid, 5.0, 50.0)
        type_labels = app.model_structure_types(mid)
        if type_labels:
            app.set_model_type_hidden(mid, type_labels[-1], True)
        app.select_by_expression("resseq 29")        # context comes along
        selection = sorted(app._scene_selection.get(mid, ()))
        entry["hidden_atoms"].update({1, 2, 3})
        app._apply_model_rep(entry)
        app.set_model_clip(mid, 0.1, 0.9)
        grid = np.zeros((8, 8, 8), dtype=float)
        grid[3:5, 3:5, 3:5] = 2.0
        vid = app._add_volume(VolumeData.from_numpy(grid, name="fake"),
                              "fake.map")
        app.set_volume_iso(vid, 1.5)
        app.set_volume_style(vid, "mesh")
        app.set_volume_opacity(vid, 0.4)
        app.set_volume_color(vid, "#abcdef")
        app.set_volume_clip(vid, 0.2, 0.8)
        app.set_volume_sphere(vid, "view", 12.0)
        app.set_volume_negative_color(vid, "#ff0000")
        app.set_volume_negative_iso(vid, 2.5)
        app.set_volume_negative_opacity(vid, 0.3)
        app.set_volume_negative_style(vid, "mesh")
        app.set_volume_negative_visible(vid, True)
        app.set_volume_visible(vid, False)
        app.set_model_visible(mid, False)
        # The camera slab a clipped orient parks is entry bookkeeping — it has
        # to come back, or a re-apply would lift the sphere and lose the frame.
        entry["_auto_clip_depth"] = 12.5
        # The annotation layers are scene state too: a figure file that drops
        # a measurement or a marker loses part of the figure (figfuzz l04).
        entry["session"].add_distance(0, 1)
        entry["session"].add_label(2, "site")
        app.place_marker([1.0, 2.0, 3.0])
        # Caller-added representation layers past the app's own stack — the
        # saved view must keep the whole stack, not just layer zero (n05).
        entry["session"].add_representation(
            "ball-and-stick", on=[10, 12, 14], id="caller-id")
        entry["session"].add_representation(
            "spacefill", color="uniform", color_value="#00ff00",
            opacity=0.5, id="repr-3")
        raw_values = np.linspace(0.0, 1.0, entry["session"]._n_atoms)
        raw_values[0] = np.nan
        entry["session"].color_by(
            raw_values, type="cartoon", replace=False, id="raw-values")

        bundled = viewstate.save_view(
            app, f"{tmp}/fig.pxview.json", bundle_data=True)
        spec_m = next(o for o in bundled["objects"] if o["kind"] == "model")
        spec_v = next(o for o in bundled["objects"] if o["kind"] == "volume")
        assert spec_m["data"].endswith(".cif") and (f"{tmp}/{spec_m['data']}")
        assert spec_v["data"].endswith(".map")
        assert os.path.isfile(f"{tmp}/{spec_m['data']}")
        assert os.path.isfile(f"{tmp}/{spec_v['data']}")
        assert spec_m["sphere"]["mode"] == "selection"
        assert spec_m["reps"] == ["spacefill", "ball-and-stick"]
        assert [r["type"] for r in spec_m["reprs"]] == [
            "ball-and-stick", "spacefill", "cartoon"], spec_m["reprs"]
        raw_spec = spec_m["reprs"][2]["attribute"]
        assert raw_spec["name"] == "values" and "key" not in raw_spec
        assert raw_spec["values"][0] is None and raw_spec["values"][1] is not None
        assert spec_m["clip_depth"] == 12.5
        assert spec_m["visible"] is False

        # Opt-out: the file-loaded model keeps its reference (no copy), the
        # source-less volume still materializes. The bfactor view is a saved
        # attribute payload and therefore bundles; an explicit color does not.
        app.set_model_color(mid, "#112233")
        referenced = viewstate.save_view(
            app, f"{tmp}/light.pxview.json", bundle_data=False)
        rm = next(o for o in referenced["objects"] if o["kind"] == "model")
        rv = next(o for o in referenced["objects"] if o["kind"] == "volume")
        assert rm["data"] is None and rm["source"]["path"].endswith("1ubq.pdb")
        assert rv["data"] is not None, "a computed map cannot be a reference"

        expected_color_default = entry["color_default"]

      # The reference-mode file restores from the original paths too — via the
      # bare name: save_view('x') writes 'x.pxview.json', so load_view takes it.
      with desktop() as restored:
        viewstate.load_view(restored, f"{tmp}/light")
        assert len(restored._models) == 1 and len(restored._volumes) == 1

      # A non-active source path that no longer resolves strands its object,
      # not the view: the model drops, the bundled volume still loads.
      import json
      with open(f"{tmp}/light.pxview.json") as fh:
        moved = json.load(fh)
      moved["active"] = None
      for obj in moved["objects"]:
        if obj["kind"] == "model":
            obj["source"]["path"] = f"{tmp}/not-there.pdb"
      with open(f"{tmp}/moved.pxview.json", "w") as fh:
        json.dump(moved, fh)
      with desktop() as restored:
        viewstate.load_view(restored, f"{tmp}/moved.pxview.json")
        assert len(restored._models) == 0 and len(restored._volumes) == 1

      # A view is a whole scene: loading one into a populated scene replaces
      # it, it does not add to it.
      with desktop() as restored:
        restored.load_file(data_path("1ubq.pdb"))
        restored.load_file(data_path("1ubq.pdb"))
        assert len(restored._models) == 2
        restored.place_marker([9.0, 9.0, 9.0])
        viewstate.load_view(restored, f"{tmp}/fig.pxview.json")
        assert len(restored._models) == 1 and len(restored._volumes) == 1
        # A clear-all clears markers too: only the saved marker survives.
        assert [m["position"] for m in restored._markers] == [[1.0, 2.0, 3.0]]

      # And the bundled file restores every appearance field that was set.
      with desktop(can_hide=True) as restored:
        viewstate.load_view(restored, f"{tmp}/fig.pxview.json")
        assert len(restored._models) == 1 and len(restored._volumes) == 1
        nmid = restored._models[0]["id"]
        nentry = restored._model_entry(nmid)
        assert nentry["rep"] == "spacefill"
        assert nentry["reps"] == ["spacefill", "ball-and-stick"]
        assert nentry["color"] == "bfactor"
        assert nentry["attribute"]["name"] == "bfactor"
        assert nentry["attribute"]["domain"] == (5.0, 50.0)
        assert nentry["clip"] == (0.1, 0.9)
        assert nentry["hidden_atoms"] == {1, 2, 3}
        if type_labels:
            assert type_labels[-1] in nentry["hidden_types"]
        assert nentry["color_default"] == expected_color_default
        assert nentry["visible"] is False
        assert nentry["_auto_clip_depth"] == 12.5
        sphere = restored._sphere_state(nentry)
        assert sphere["mode"] == "selection" and sphere["radius"]
        assert sorted(restored._scene_selection.get(nmid, ())) == selection
        assert nentry["context_on"], "the selection's neighborhood restored"
        assert restored._active_model_id == nmid
        nventry = restored._volumes[0]
        assert abs(nventry["iso"] - 1.5) < 1e-6
        assert nventry["style"] == "mesh"
        assert abs(nventry["opacity"] - 0.4) < 1e-6
        assert nventry["color"] == "#abcdef"
        assert nventry["clip"] == (0.2, 0.8)
        vsphere = restored._sphere_state(nventry)
        assert vsphere["mode"] == "view"
        assert abs(vsphere["radius"] - 12.0) < 1e-6
        assert nventry["negative_color"] == "#ff0000"
        assert abs(nventry["negative_iso"] - 2.5) < 1e-6
        assert abs(nventry["negative_opacity"] - 0.3) < 1e-6
        assert nventry["negative_style"] == "mesh"
        assert nventry["negative_visible"] is True
        assert nventry["visible"] is False

        # Annotations round-trip: the wire "add" messages are replayed into the
        # restored session's primitive table, markers back into the app list —
        # and the counters move past the restored ids so a fresh one cannot
        # collide.
        prims = nentry["session"]._primitives
        assert sorted(prims) == ["distance-1", "label-2"], sorted(prims)
        assert prims["distance-1"]["groups"] == [[0], [1]]
        restored_markers = [m["id"] for m in restored._markers]
        assert restored_markers == ["marker-1"], restored_markers
        assert restored._markers[0]["position"] == [1.0, 2.0, 3.0]
        fresh = nentry["session"].add_distance(1, 2)
        assert fresh.id != "distance-1"  # the counter advanced past restore

        # The whole representation stack round-trips — caller-added layers land
        # after the app's own main/context layers, in order (figfuzz n05).
        reps = list(nentry["session"]._representations.values())
        n_app = len(nentry.get("reps") or [nentry["rep"]]) \
            + (1 if nentry.get("context_on") else 0)
        extra_specs = reps[n_app:]
        assert [r["type"] for r in extra_specs] == [
            "ball-and-stick", "spacefill", "cartoon"], [r["type"] for r in reps]
        assert [r["id"] for r in extra_specs] == [
            "caller-id", "repr-3", "raw-values"]
        assert extra_specs[0]["on"]["list"] == [10, 12, 14]
        assert extra_specs[1]["colorValue"] == "#00ff00"
        assert abs(extra_specs[1]["opacity"] - 0.5) < 1e-6
        assert extra_specs[2]["color"] == "attribute"
        assert extra_specs[2]["attribute"]["name"] == "values"
        fresh_rep = nentry["session"].add_representation("cartoon")
        assert fresh_rep != "repr-3"
        assert fresh_rep in nentry["session"]._representations
        assert "repr-3" in nentry["session"]._representations

        # The entry was right even while the render was wrong: a volume's
        # appearance is baked into the scene MVSJ, which was composed at
        # _add_volume time — before the saved appearance landed — and the
        # correcting live command raced a page with no such surface. Batching
        # the restore means one compose, so assert on the artifact the
        # renderer actually reads, not just the entry.
        scene = (restored._webapp.volume_dir / "scene"
                 / str(restored._scene_counter) / "scene.mvsj")
        opacities = []

        def _collect(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == "opacity":
                        opacities.append(value)
                    else:
                        _collect(value)
            elif isinstance(node, list):
                for item in node:
                    _collect(item)

        _collect(json.loads(scene.read_text()))
        assert 0.4 in opacities and 0.3 in opacities

        # And the color path that isn't a computed attribute: an explicit hex
        # restores verbatim, with no attribute riding along.
        restored.set_model_color(nmid, "#112233")
        viewstate.save_view(restored, f"{tmp}/explicit.pxview.json",
                            bundle_data=False)

        # A rep set straight on the session — how automation drives it —
        # serializes too: the saved rep is the live stack's first layer, not
        # the load-time value entry["rep"] still holds.
        nentry["session"].set_representation("cartoon")
        live = viewstate.save_view(restored, f"{tmp}/live.pxview.json",
                                 bundle_data=False)
        assert next(o for o in live["objects"]
                    if o["kind"] == "model")["rep"] == "cartoon"

      with desktop() as restored2:
        viewstate.load_view(restored2, f"{tmp}/explicit.pxview.json")
        n2 = restored2._models[0]
        assert n2["color"] == "#112233"
        assert not (n2.get("attribute") or {}).get("name")

      with desktop() as restored3:
        viewstate.load_view(restored3, f"{tmp}/live.pxview.json")
        n3 = restored3._models[0]
        assert n3["rep"] == "cartoon"


def exercise_a_saved_view_restores_linkage_and_provenance():
    """The relationships between objects round-trip too: a model-map pairing
    (and the mask that needs it), a resolution map's pin under its full map,
    and the color-by-resolution second pass that has to wait for the pin to
    exist. Provenance rules hold — a model whose coordinates moved since its
    file was written materializes even under bundle opt-out — and the file's
    own guards refuse non-views and newer formats."""
    import json
    import os

    import numpy as np

    from pxviewer import viewstate
    from pxviewer.volume_io import VolumeData

    # Sequential desktop contexts, as in the round-trip exercise: a nested one
    # makes dispose() wait on the still-live outer app's server threads.
    with tmp_dir() as tmp:
      with desktop() as app:
        app.load_file(data_path("1ubq.pdb"))
        mid = app._active_model_id
        mentry = app._model_entry(mid)

        grid = np.zeros((8, 8, 8), dtype=float)
        grid[3:5, 3:5, 3:5] = 2.0
        vid = app._add_volume(VolumeData.from_numpy(grid, name="full"),
                              "full.map")
        res_grid = np.full((8, 8, 8), 2.5, dtype=float)
        res_vid = app._add_volume(VolumeData.from_numpy(res_grid, name="res"),
                                  "res.map")
        # A model-map pairing is what masking and joint work mean; the saved
        # group name is how a restore knows to rebuild it.
        app.pair_model_with_map(mid, vid)
        app.set_volume_mask(vid, 4.0)
        # The resolution-map linkage the second pass rebuilds: res is pinned
        # under full, full points back, and color-by-resolution rides on top.
        full_e, res_e = app._volume_entry(vid), app._volume_entry(res_vid)
        res_e["is_resolution"] = True
        res_e["pinned_to"] = vid
        res_e["visible"] = False
        full_e["resolution_map"] = res_vid
        app.set_color_by_resolution(vid, True)
        app.set_localres_domain(vid, 1.25, 3.75)

        viewstate.save_view(app, f"{tmp}/linked.pxview.json")

        # A model whose coordinates moved since its file was written is not a
        # reference candidate — under opt-out it still materializes.
        mentry["_coords_dirty"] = True
        dirty = viewstate.save_view(
            app, f"{tmp}/dirty.pxview.json", bundle_data=False)
        dm = next(o for o in dirty["objects"] if o["kind"] == "model")
        assert dm["data"] is not None and dm["data"].endswith(".cif")
        assert os.path.isfile(f"{tmp}/{dm['data']}")

        # The guards: not-a-view and newer-than-we-understand both refuse.
        with open(f"{tmp}/notaview.pxview.json", "w") as fh:
            json.dump({"format": "something-else"}, fh)
        with open(f"{tmp}/newer.pxview.json", "w") as fh:
            json.dump({"format": "pxviewer-view", "version": 99,
                       "objects": []}, fh)
        for path in (f"{tmp}/notaview.pxview.json",
                     f"{tmp}/newer.pxview.json"):
            try:
                viewstate.load_view(app, path)
                assert False, f"{path} should have been refused"
            except ValueError:
                pass

      with desktop() as restored:
        viewstate.load_view(restored, f"{tmp}/linked.pxview.json")
        assert len(restored._models) == 1 and len(restored._volumes) == 2
        nmid = restored._models[0]["id"]
        ids = {v["name"]: v["id"] for v in restored._volumes}
        nfull, nres = (restored._volume_entry(ids["full.map"]),
                       restored._volume_entry(ids["res.map"]))
        # Pairing came back: one shared group, the mask riding on it.
        nmentry = restored._model_entry(nmid)
        assert nmentry.get("group") is not None
        assert nmentry["group"] == nfull.get("group")
        assert restored.group_mmm(nmentry["group"]) is not None
        assert abs(nfull["mask_radius"] - 4.0) < 1e-6
        # The pin remapped to the new runtime ids — the linkage points the
        # two volumes at each other, not at the saved strings.
        assert nres["is_resolution"] is True
        assert nres["pinned_to"] == nfull["id"]
        assert nfull["resolution_map"] == nres["id"]
        assert nfull["color_by_resolution"] is True
        assert nfull["localres_domain"] == (1.25, 3.75)


def exercise_a_viewport_click_uses_the_engaged_tables_unit():
    """A click selects what the last engaged table is about: a single atom by
    default and under the Atoms and restraint worklists, the whole residue under a
    residue-level one. The Selection pane's granularity control is both the
    readout of which applies and a hand-override — and a click a tool owns never
    becomes a selection at all."""
    with desktop() as app:
        mid = ubiquitin(app)
        controls = app._controls
        atoms = app._model_entry(mid)["session"].model.get_hierarchy().atoms()
        residue = {a.i_seq for a in atoms[0].parent().parent().atoms()}

        # Nothing engaged yet: a click takes exactly the atom it landed on, and
        # the box names it — `name N`, not its residue.
        assert controls._pick_granularity.currentData() == "atom"
        controls._on_atom_picked(mid, 0, False)
        process_events()
        assert set(app._scene_selection.get(mid, ())) == {0}
        assert "name N" in controls._select_expr.text()

        # Engaging a residue-level worklist flips the control — and the next
        # click — to the residue the atom belongs to.
        controls._engage_step_view(controls._component_view)
        assert controls._pick_granularity.currentData() == "residue"
        controls._on_atom_picked(mid, 0, False)
        process_events()
        assert set(app._scene_selection.get(mid, ())) == residue
        assert "resid" in controls._select_expr.text()
        assert "name" not in controls._select_expr.text()

        # Atom-level worklists flip it back: the Atoms table, and a restraint
        # sub-tab too — a restraint row's unit is its participating atoms, and a
        # click should show precisely those.
        controls._engage_step_view(controls._atom_view)
        assert controls._pick_granularity.currentData() == "atom"
        controls._engage_step_view(controls._restraint_tabs["bond"]["view"])
        assert controls._pick_granularity.currentData() == "atom"
        controls._on_atom_picked(mid, 0, False)
        process_events()
        assert set(app._scene_selection.get(mid, ())) == {0}

        # Atom is only aimable where atoms are drawn: a ribbon face resolves to
        # the residue's anchor atom at best, so a cartoon hit promotes to the
        # residue — while a ball-and-stick hit (the neighborhood layer counts)
        # stays atom-precise. An unknown repr keeps the control's setting.
        controls._on_atom_picked(mid, 0, False, "cartoon")
        process_events()
        assert set(app._scene_selection.get(mid, ())) == residue
        controls._on_atom_picked(mid, 0, False, "ball-and-stick")
        process_events()
        assert set(app._scene_selection.get(mid, ())) == {0}
        controls._on_atom_picked(mid, 0, False, "")
        process_events()
        assert set(app._scene_selection.get(mid, ())) == {0}

        # Shift-click toggles the same unit: two atoms of one residue is a partial
        # residue, which no whole-residue expression can honestly name — the box
        # clears rather than lie; toggling the second atom off restores the exact
        # atom echo.
        other = int(min(residue - {0}))
        controls._on_atom_picked(mid, other, True)
        process_events()
        assert set(app._scene_selection.get(mid, ())) == {0, other}
        assert controls._select_expr.text() == ""
        controls._on_atom_picked(mid, other, True)
        process_events()
        assert set(app._scene_selection.get(mid, ())) == {0}
        assert "name N" in controls._select_expr.text()

        # The control is also the override: a hand-set residue choice wins even
        # with the atom-level worklist still engaged — until another table is
        # engaged, which is itself the deliberate signal the combo follows.
        controls._pick_granularity.setCurrentIndex(
            controls._pick_granularity.findData("residue"))
        controls._on_atom_picked(mid, 0, False)
        process_events()
        assert set(app._scene_selection.get(mid, ())) == residue

        # Engaging a residue-level table leaves the control at Residue — the
        # engagement is itself the deliberate signal — and only then does a
        # hand-set Atom hold, until the next engagement after it.
        controls._engage_step_view(controls._component_view)
        assert controls._pick_granularity.currentData() == "residue"
        controls._pick_granularity.setCurrentIndex(
            controls._pick_granularity.findData("atom"))
        controls._on_atom_picked(mid, 0, False)
        process_events()
        assert set(app._scene_selection.get(mid, ())) == {0}

        # A click a tool owns never becomes a selection, whatever the unit.
        app._tug_enabled = True
        controls._on_atom_picked(mid, 5, False)
        process_events()
        app._tug_enabled = False
        assert set(app._scene_selection.get(mid, ())) == {0}

        controls._pick_granularity.setCurrentIndex(0)  # back to the shipped Atom


def exercise_validation_subtabs_and_row_focus():
    """Each result becomes a sub-tab, and selecting a whole row focuses that residue,
    resolved to atom indices on the active model."""
    from pxviewer.validation import ValidationResult

    with desktop() as app:
        mid = ubiquitin(app)

        # A synthetic result drives the UI: no mmtbx run is needed to say what the tabs
        # and the row-to-residue resolution do.
        result = ValidationResult(
            key="ramachandran", title="Ramachandran",
            columns=["chain", "resid", "res"], rows=[["A", "  13 ", "ILE"]],
            markup=[], summary="1 residue")
        app._controls._on_validation_ready((mid, [result]))

        tabs = app._controls._validation_subtabs
        # Validators come first and a run lands on its own results; the permanent pair
        # -- Clashes & contacts, then Hotspots -- sits at the end, out of the way until
        # asked for. A run must rebuild the validator tabs without taking those two
        # with it: they own live widgets (overlay toggles, the whole hotspot panel),
        # and deleteLater on the wrong page leaves the controls dangling.
        assert tabs.count() == 3
        # A result that names no short label falls back to its title (this synthetic
        # one does); the real validators all define one -- see tst_validation.
        assert tabs.tabText(0) == "Ramachandran"
        assert tabs.tabText(1) == "Clashes"
        assert tabs.tabText(2) == "Hot"
        assert tabs.currentIndex() == 0

        table = tabs.widget(0).findChild(QTableWidget)
        assert table.selectionBehavior() == QTableWidget.SelectionBehavior.SelectRows

        table.selectRow(0)
        index = app._model_entry(mid)["_residue_index"]
        assert index[("A", "13")] == [94, 95, 96, 97, 98, 99, 100, 101]   # ILE 13

        # The first row click switches the ribbon model to ball-and-stick -- the
        # atom-precision rule measuring and dragging already follow -- and the
        # selection box shows the equivalent expression. With the whole model in
        # sticks the neighborhood layer has nothing to add, so there is no
        # per-selection context layer to rebuild.
        entry = app._model_entry(mid)
        assert entry["reps"] == ["ball-and-stick"]
        assert not entry.get("context_on")
        assert app._controls._select_expr.text() == "chain A and resid 13"

        # ...which is what makes clicking through a worklist cheap: a later click
        # re-sends no representations at all, just highlight + camera + clip.
        sent = []
        session = entry["session"]
        for name in ("set_representation", "add_representation",
                     "remove_representation"):
            real = getattr(session, name)
            setattr(session, name,
                    (lambda real=real, name=name:
                     lambda *a, **k: (sent.append(name), real(*a, **k))[1])())
        table.clearSelection()
        table.selectRow(0)
        assert sent == [], sent

        # But the courtesy flip happens once per model: a user who deliberately
        # switches back to ribbon has made a choice, and later clicks respect it.
        app.set_model_representation(mid, "cartoon")
        table.clearSelection()
        table.selectRow(0)
        assert entry["reps"] == ["cartoon"]
        assert entry.get("context_on")     # ...and the click drew its neighborhood patch

        # An explicit rep choice clears the standing neighborhood patch -- the user
        # just said what the whole model should look like, and leaving a selection's
        # ball-and-stick on top reads as the switch half failing. The next selection
        # gesture re-applies the Selection pane's checkbox as ever.
        app.set_model_representation(mid, "spacefill")
        assert entry["reps"] == ["spacefill"]
        assert not entry.get("context_on")


def exercise_one_button_shows_and_hides_every_validation_overlay():
    """Each validator draws on its own channel, so clearing the viewport otherwise means
    visiting every sub-tab. One button drives them all, and its label says what the next
    click will do -- tracking the individual boxes so it never lies."""
    from pxviewer.validation import ValidationResult

    def result(key):
        return ValidationResult(key=key, title=key.title(), columns=["chain", "resid"],
                                rows=[["A", "1"]], markup=[{"kind": "dots", "points": []}],
                                summary="s")

    with desktop() as app:
        controls = app._controls
        button = controls._all_markup_btn
        assert not button.isEnabled()          # nothing drawn, so nothing to toggle

        controls._on_validation_ready(
            ("m1", [result("ramachandran"), result("rotamers")], True))
        live = [c for c in controls._marker_checks if c.isEnabled()]
        assert len(live) == 2
        assert all(c.isChecked() for c in live)
        assert button.isEnabled()
        assert button.text() == "Hide all markers"

        button.click()
        assert not any(c.isChecked() for c in live)
        assert button.text() == "Show all markers"

        button.click()
        assert all(c.isChecked() for c in live)
        assert button.text() == "Hide all markers"

        # The label follows the individual boxes, not its own last click.
        live[0].setChecked(False)
        assert button.text() == "Hide all markers"
        live[1].setChecked(False)
        assert button.text() == "Show all markers"

        # A re-run replaces the checkboxes; the button reasons about the new ones only.
        controls._on_validation_ready(("m1", [result("cablam")], True))
        assert len(controls._marker_checks) == 1
        assert button.text() == "Hide all markers"


def exercise_the_play_button_queues_exactly_the_ticked_checks():
    """One play button runs whatever is ticked: the per-residue validators by key,
    Clashes & contacts (reduce2 + probe2) and Hotspot severity (the aggregate over
    those same checks) by flag. Running with nothing ticked reports rather than
    crashing or silently doing everything."""
    with desktop() as app:
        controls = app._controls
        calls = []
        app.run_validation = (lambda keys=None, clashes=False, hotspots=False:
                              calls.append((keys, clashes, hotspots)))

        # Fresh install: every per-residue check ticked, the two heavier ones not.
        controls._on_run_validation()
        keys, clashes, hotspots = calls[-1]
        assert keys == [key for key, _box in controls._check_boxes]
        assert len(keys) >= 4 and not clashes and not hotspots

        # A subset plus both add-ons goes through exactly as ticked.
        for key, box in controls._check_boxes:
            box.setChecked(key == "ramachandran")
        controls._clashes_check.setChecked(True)
        controls._hotspots_check.setChecked(True)
        controls._on_run_validation()
        assert calls[-1] == (["ramachandran"], True, True)

        # Hotspots alone is a legitimate run: it aggregates whatever the analysis holds,
        # so an empty key list with it ticked must not be refused as "nothing ticked".
        for _key, box in controls._check_boxes:
            box.setChecked(False)
        controls._clashes_check.setChecked(False)
        controls._on_run_validation()
        assert calls[-1] == ([], False, True)

        # Nothing at all ticked: the real runner refuses and the handler reports it.
        del app.run_validation                      # back to the class's method
        ubiquitin(app)
        controls._hotspots_check.setChecked(False)
        controls._on_run_validation()               # must not raise
        assert not app._model_entry(app._active_model_id).get("validation")


# -- long operations ----------------------------------------------------------


def exercise_a_long_operation_raises_the_busy_indicator():
    """Some operations run for tens of seconds and the text status alone is easy to miss.

    Driven from one place, ``run_background``, so no operation can forget it -- including
    one that fails, which is exactly the case that would leave it spinning forever.
    """
    import threading

    with desktop() as app:
        bar = app._controls._busy_bar
        assert bar.isHidden()

        # Two overlapping operations: the bar stays up until the *last* finishes, so a
        # background rephasing does not switch it off while a score is still going.
        gate = threading.Event()
        app.run_background(lambda: gate.wait(10), name="t-a", label="A")
        app.run_background(lambda: gate.wait(10), name="t-b", label="B")
        settle()
        assert app._busy_labels == ["A", "B"]
        assert not bar.isHidden()

        gate.set()
        settle()
        assert app._busy_labels == []
        assert bar.isHidden()

        def boom():
            raise RuntimeError("worker failed")

        app.run_background(boom, name="t-boom", label="Failing")
        settle()
        assert app._busy_labels == []
        assert bar.isHidden()


def exercise_a_running_operation_disables_only_its_own_button():
    """A second click would queue a duplicate of work already in flight, so the button
    that started one is disabled until it finishes -- and only that button. It comes back
    even if the worker raises, or it would be dead for the rest of the session."""
    import threading

    with desktop() as app:
        controls = app._controls
        # The validation run is the busy button here: hotspots lost its own (it is queued
        # with the checks it aggregates), the ligand build starts disabled until there is
        # a marker to build at, and Minimize is deliberately never registered -- it drives
        # its own enabled state from minimizing_changed. The picture button stands in for
        # "an unrelated action", being one nothing ever disables.
        run, unrelated = controls._validate_btn, controls._picture_btn
        assert run.isEnabled() and unrelated.isEnabled()

        gate = threading.Event()
        app.run_background(lambda: gate.wait(10), name="t-hs", label="Running validation")
        settle()
        assert not run.isEnabled()         # cannot queue a second one
        assert unrelated.isEnabled()       # an unrelated action is still offered

        gate.set()
        settle()
        assert run.isEnabled()

        def boom():
            raise RuntimeError("worker failed")

        app.run_background(boom, name="t-boom", label="Running validation")
        settle()
        assert run.isEnabled()


# -- atom-precision work ------------------------------------------------------


def exercise_atom_precision_actions_switch_a_ribbon_to_ball_and_stick():
    """A cartoon ribbon cannot show atoms, so atom-precision work would draw markup into
    empty space. Those actions switch the model first; a representation that already
    shows atoms is left as the user chose."""
    if not have("mmtbx.monomer_library.pdb_interpretation"):
        print("    (skipped: pdb_interpretation not available)")
        return
    if not monomer_library():
        print("    (skipped: no monomer library)")
        return
    from pxviewer.geometry import GeometryRestraints

    with desktop() as app:
        mid = ubiquitin(app)
        assert app._model_entry(mid)["rep"] == "cartoon"        # the polymer default

        restraints = GeometryRestraints(app._model_entry(mid)["session"].model)
        i_seqs = tuple(int(i) for i in restraints.row("bond", 0)[0])
        app.show_restraint_notations(mid, [("bond", i_seqs)])
        assert app._model_entry(mid)["rep"] == "ball-and-stick"

        app.set_model_representation(mid, "spacefill")
        app.ensure_atoms_shown(mid)
        assert app._model_entry(mid)["rep"] == "spacefill"      # already shows atoms

        # Measuring deliberately does NOT undress the ribbon — it adds a
        # ball-and-stick anchor layer over just the marked residues instead
        # (_show_measure_anchors; figfuzz fig2). Select and color do nothing
        # either, being unhooked.
        app.set_model_representation(mid, "cartoon")
        app._scene_selection[mid] = [0, 1]
        app.measure_selection("distance")
        assert app._model_entry(mid)["rep"] == "cartoon"
        assert "measure-anchors" in app._model_entry(mid)["session"]._representations

        # Session-level layering puts atoms on screen without touching pane state:
        # the session stack is what is drawn, so the courtesy switch must not fire
        # and clobber the layers with a recolored single rep (fig_metfe: a Bond
        # edit after staged session reps collapsed the stack and tinted the whole
        # model with its palette color).
        app.set_model_representation(mid, "cartoon")
        session = app._model_entry(mid)["session"]
        session.add_representation("ball-and-stick")
        app.ensure_atoms_shown(mid)
        assert app._model_entry(mid)["rep"] == "cartoon"
        assert any(s.get("type") == "ball-and-stick" and s.get("on") is None
                   for s in session._representations.values())
        # A pane-driven rebuild preserves session-authored layers too — only
        # pane-managed ids (and the reserved context/anchor layers) get rebuilt.
        app.set_model_representation(mid, "spacefill")
        assert any(s.get("type") == "ball-and-stick" and s.get("on") is None
                   for s in session._representations.values())


def exercise_residue_orientation_and_space_navigation():
    """Oriented focus frames a residue N->C screen-right with the side chain up, and
    advance_residue steps along the chain for space-bar navigation."""
    if not have("numpy"):
        print("    (skipped: numpy not available)")
        return
    import numpy as np

    with desktop() as app:
        mid = ubiquitin(app)
        model = app._model_entry(mid)["session"].model
        index = app._build_residue_index(model)

        _target, up, direction, _radius, extents = app._residue_orientation(
            model, index[("A", "13")])
        assert len(extents) == 3 and all(e > 0 for e in extents)
        assert approx_equal(float(np.linalg.norm(up)), 1.0, eps=1e-6)
        assert approx_equal(float(np.linalg.norm(direction)), 1.0, eps=1e-6)
        assert abs(float(np.dot(up, direction))) < 1e-6         # orthonormal

        atoms = model.get_hierarchy().atoms()
        named = dict((atoms[i].name.strip(), np.array(atoms[i].xyz))
                     for i in index[("A", "13")])
        n_to_c = named["C"] - named["N"]
        n_to_c /= np.linalg.norm(n_to_c)
        screen_right = np.cross(direction, up)                  # Mol*'s right = view x up
        assert float(np.dot(screen_right, n_to_c)) > 0.99
        assert float(np.dot(up, named["CB"] - named["CA"])) > 0  # side chain up

        app._focused_residue = ("A", "13")
        app.advance_residue(1)
        assert app._focused_residue == ("A", "14")
        app.advance_residue(-1)
        assert app._focused_residue == ("A", "13")

        # With nothing table-shaped focused and no table engaged yet, the key still
        # walks the chain -- step_next is what the shortcut is actually wired to.
        # (_step_view is the "once you have touched a table it keeps the key" state;
        # reset it so the pre-engagement default is what is on trial here.)
        app._step_view = None
        app.step_next(1)
        assert app._focused_residue == ("A", "14")
        app.step_next(-1)
        assert app._focused_residue == ("A", "13")


def exercise_the_navigation_keys_are_registered_once_per_window():
    """Two QShortcuts on one sequence in one window are AMBIGUOUS: Qt emits
    activatedAmbiguously and fires neither handler.

    They used to be created per pane -- viewport and controls -- which was fine while
    those were separate windows. The controls became a dock inside the main window, both
    panes started reporting the same window(), and every one of these keys went silently
    dead: space, shift+space and Ctrl+R. Nothing failed, nothing logged; the keys just
    stopped doing anything. Counting them is the cheap guard, because the failure is a
    duplicate registration rather than a broken handler.
    """
    from PySide6.QtGui import QShortcut

    with desktop() as app:
        panes = (app._viewport.widget(), app._controls.widget())
        windows = {id(w.window()) for w in panes}
        for window_id in windows:
            window = next(w.window() for w in panes if id(w.window()) == window_id)
            keys = [sc.key().toString() for sc in window.findChildren(QShortcut)]
            for sequence in ("Space", "Shift+Space", "Ctrl+R"):
                assert keys.count(sequence) == 1, (
                    "%s is registered %d times in one window; duplicates are ambiguous "
                    "and fire nothing" % (sequence, keys.count(sequence)))


def exercise_the_space_key_itself_steps_the_focused_table():
    """Driving the key, not the handler.

    The handler test below calls step_next directly, which says nothing about whether
    the key reaches it -- and for a while it did not (see the exercise above). This one
    presses space.
    """
    from pxviewer.validation import ValidationResult

    with desktop() as app:
        mid = ubiquitin(app)
        app._controls._on_validation_ready((mid, [ValidationResult(
            key="ramachandran", title="Ramachandran",
            columns=["chain", "resid", "res"],
            rows=[["A", "  13 ", "ILE"], ["A", "  14 ", "THR"], ["A", "  15 ", "GLU"]],
            markup=[], summary="3 residues")]))
        app._main.show()
        process_events()
        app._app.setActiveWindow(app._main)
        table = app._controls._validation_subtabs.widget(0).findChild(QTableWidget)
        table.setFocus()
        table.selectRow(0)
        process_events()
        assert app._app.focusWidget() is table

        QTest.keyClick(table, Qt.Key.Key_Space)
        process_events()
        assert table.currentRow() == 1, "the space key never reached step_next"
        QTest.keyClick(table, Qt.Key.Key_Space, Qt.KeyboardModifier.ShiftModifier)
        process_events()
        assert table.currentRow() == 0

        # And where a space means a space, it still types one: the shortcut must not
        # eat text entry. (Qt offers the focus widget a ShortcutOverride first, and a
        # line edit claims printable keys -- but that is a claim worth checking.)
        box = app._controls._select_expr
        box.clear()
        box.setFocus()
        process_events()
        QTest.keyClicks(box, "chain A")
        process_events()
        assert box.text() == "chain A", repr(box.text())


def exercise_space_steps_the_focused_table_a_row_at_a_time():
    """Space means "the next one", and what counts as one is whatever has focus.

    Walking a worklist -- outliers, restraints, atoms -- is the common thing to do with
    these tables, and every one of them acts on its selection, so moving the selection
    is the whole gesture. The residue walk used to win unconditionally: the shortcut is
    window-wide, so it fired over a focused table too and stepping a list of outliers
    moved the model instead of the list.
    """
    from pxviewer.validation import ValidationResult

    with desktop() as app:
        mid = ubiquitin(app)
        rows = [["A", "  13 ", "ILE"], ["A", "  14 ", "THR"], ["A", "  15 ", "GLU"]]
        app._controls._on_validation_ready((mid, [ValidationResult(
            key="ramachandran", title="Ramachandran",
            columns=["chain", "resid", "res"], rows=rows, markup=[],
            summary="3 residues")]))
        table = app._controls._validation_subtabs.widget(0).findChild(QTableWidget)
        # Focus is a window property, so the window has to be up for the table to hold it.
        app._main.show()
        process_events()
        app._app.setActiveWindow(app._main)
        table.setFocus()
        process_events()
        assert app._app.focusWidget() is table, "the table never took focus"

        # Qt gives a freshly focused table a current row without selecting it, so the
        # first press lands on the row the user can see highlighted rather than
        # stepping straight past it.
        assert not table.selectionModel().hasSelection()
        app.step_next(1)
        assert table.currentRow() == 0
        # ...and the row's own handler ran, so the viewport followed the selection.
        assert app._controls._select_expr.text() == "chain A and resid 13"

        app.step_next(1)
        assert table.currentRow() == 1
        assert app._controls._select_expr.text() == "chain A and resid 14"
        app.step_next(-1)
        assert table.currentRow() == 0

        # Engaging a table makes it Space's target until another table takes over:
        # focus leaving for a plain pane (or the viewport) must not demote the
        # worklist to the residue walk.
        app._controls._focus_on_select.setFocus()
        process_events()
        assert app._app.focusWidget() is not table
        app.step_next(1)
        assert table.currentRow() == 1, (
            "focus moved off the table and space walked the chain instead")
        table.setFocus()
        process_events()
        app.step_next(-1)
        assert table.currentRow() == 0

        # It stops at the ends rather than wrapping or falling through to the residue
        # walk -- running off a worklist should be visible, and the model jumping at
        # that moment would read as a bug.
        app.step_next(-1)
        assert table.currentRow() == 0
        focused = app._focused_residue
        for _ in range(5):
            app.step_next(1)
        assert table.currentRow() == len(rows) - 1
        app.step_next(1)
        assert table.currentRow() == len(rows) - 1
        assert app._focused_residue == focused or app._focused_residue == ("A", "15"), (
            "running off the end of the table walked the chain instead")


# -- showing and hiding parts of a model --------------------------------------


def exercise_hide_and_show_selected_atoms():
    """Hide-selected drops the selection from the drawn atoms -- a partial
    representation, the same mechanism as the structure-type toggles."""
    with desktop() as app:
        mid = app._add_model(
            LiveSession.from_sites([[i, 0, 0] for i in range(6)]), "M")
        entry = app._model_entry(mid)
        assert entry["hidden_atoms"] == set()
        assert app._shown_indices(entry) is None            # all shown

        controls = app._controls
        assert not controls._hide_sel_btn.isEnabled()       # nothing selected yet

        app._scene_selection = {mid: [1, 2, 3]}
        controls._on_scene_selection_changed(app._scene_selection)
        assert controls._hide_sel_btn.isEnabled()
        assert controls._show_sel_btn.isEnabled()

        app.hide_selected()
        assert entry["hidden_atoms"] == {1, 2, 3}
        assert app._shown_indices(entry) == [0, 4, 5]       # the rest still drawn

        app.show_selected()
        assert entry["hidden_atoms"] == set()
        assert app._shown_indices(entry) is None


def exercise_hide_structure_types():
    """Show and hide cctbx structure classes by restricting the representation."""
    def shown(on):
        if "runs" in on:
            return sum(end - start + 1 for start, end in on["runs"])
        return len(on.get("list", []))

    with desktop() as app:
        captured = {}
        app.bridge.loaded_changed.connect(lambda s: captured.update(s))

        mid = ubiquitin(app)
        entry = app._model_entry(mid)
        session = entry["session"]

        assert app.model_structure_types(mid) == ["Protein", "Water"]
        assert entry["hidden_types"] == set()
        assert all("on" not in r for r in session._representations.values())
        item = next(it for it in captured["items"] if it["id"] == mid)
        assert item["types"] == ["Protein", "Water"]
        assert item["hidden_types"] == []

        app.set_model_type_hidden(mid, "Water", True)
        assert entry["hidden_types"] == {"Water"}
        reps = list(session._representations.values())
        assert len(reps) == 1
        assert shown(reps[0]["on"]) == 602                  # the protein atoms

        app.set_model_representation(mid, "spacefill")
        assert "on" in next(iter(session._representations.values()))   # still restricted

        app.set_model_type_hidden(mid, "Protein", True)
        assert shown(next(iter(session._representations.values()))["on"]) == 0

        app.set_model_type_hidden(mid, "Water", False)
        assert shown(next(iter(session._representations.values()))["on"]) == 58

        app.set_model_type_hidden(mid, "Protein", False)
        assert entry["hidden_types"] == set()
        assert all("on" not in r for r in session._representations.values())

        # The pane exposes a structure-type checklist once there is more than one type.
        controls = app._controls
        controls._update_appearance("model", mid)
        checkable = [c for c in controls._appearance_box.findChildren(QComboBox)
                     if c.model().rowCount() and c.model().item(0).isCheckable()]
        assert checkable, "expected a checkable structure-type combo"
        labels = [checkable[0].model().item(i).text()
                  for i in range(checkable[0].model().rowCount())]
        assert "Mol* interactions" not in labels
        assert not any(box.text() == "Computed interactions"
                       for box in controls._appearance_box.findChildren(QCheckBox))

        # Tree row layout: visibility eye in column 0, name in 1, restraints state
        # in 2. No widgets in the row.
        tree = controls._loaded_tree
        first = tree.topLevelItem(0)
        assert tree.columnCount() == 3
        assert not first.icon(0).isNull()               # the eye
        assert tree.itemWidget(first, 1) is None
        assert first.text(0) == ""
        assert "1ubq" in first.text(1)


def exercise_a_checkable_combo_requires_a_click_inside_the_popup():
    """The click that *opens* the dropdown must not toggle the item under the cursor.

    The popup is really shown and the events are aimed at the first item's own rectangle,
    rather than forcing ``indexAt`` to answer with it: the hit-test is half of what is
    being checked, so replacing it would leave only the other half.
    """
    combo = _make_checkable_combo()
    combo.add_checkable("Protein", True, "Protein")
    combo.add_checkable("Water", True, "Water")
    fired = []
    combo.on_change = lambda data, checked: fired.append((data, checked))

    combo.showPopup()
    process_events()
    view = combo.view()
    viewport = view.viewport()
    first = combo.model().index(0, 0)
    point = QPointF(view.visualRect(first).center())
    assert view.indexAt(view.visualRect(first).center()) == first, \
        "the popup did not lay out, so the events would not land on an item"

    def send(kind):
        event = QMouseEvent(kind, point, Qt.MouseButton.LeftButton,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        combo.eventFilter(viewport, event)

    # The opening gesture: a release with no press in the popup before it.
    send(QEvent.Type.MouseButtonRelease)
    assert combo.model().item(0).checkState() == Qt.CheckState.Checked
    assert fired == []

    # A real click inside the popup -- press, then release -- toggles the item.
    send(QEvent.Type.MouseButtonPress)
    send(QEvent.Type.MouseButtonRelease)
    assert combo.model().item(0).checkState() == Qt.CheckState.Unchecked
    assert fired == [("Protein", False)]

    combo.hidePopup()


def exercise_the_settings_tab_carries_image_quality_controls():
    """The figure-quality render passes live in a Settings "Image quality" group:
    supersampling, the shadow/outline/bloom passes, and the illumination renderer —
    and each control drives set_perf_prefs."""
    from PySide6.QtWidgets import QCheckBox, QComboBox, QGroupBox

    with bare_desktop() as app:
        controls = app._controls
        settings = controls._tabs.widget(controls._tab_labels.index("Settings"))
        box = next((b for b in settings.findChildren(QGroupBox)
                    if b.title() == "Image quality"), None)
        assert box is not None

        sent = []
        app.set_perf_prefs = lambda **kw: sent.append(kw)
        scale = box.findChild(QComboBox)
        scale.setCurrentIndex(2)                    # 2x supersampling
        illum = next(c for c in box.findChildren(QCheckBox)
                     if "illumination" in c.text().lower())
        illum.setChecked(True)
        outline = next(c for c in box.findChildren(QCheckBox)
                       if c.text() == "Outlines")
        outline.setChecked(True)
        process_events()

        assert {"pixelScale": 2.0} in sent, sent
        assert {"illumination": True} in sent, sent
        assert {"post": {"outline": "on"}} in sent, sent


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
