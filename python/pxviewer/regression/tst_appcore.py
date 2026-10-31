"""The GUI-agnostic AppCore: semantics without widgets or a display.

This is the architecture test for the desktop/headless split — the whole
point of ``AppCore`` is that importing it, constructing it and exercising its
semantic surface never touches QtWidgets or a windowing system. A regression
here means GUI code has crept back into the core.
"""

from __future__ import absolute_import, division, print_function

import os
import sys

from pxviewer.regression.tst_utils import _exercise_selected, data_path, have, skip

if not have("PySide6"):
    skip("PySide6 not available")


def exercise_importing_the_core_never_touches_widgets():
    """``pxviewer.appcore`` must be importable with only QtCore — the module
    where the core lives cannot know widgets exist."""
    import pxviewer.appcore  # noqa: F401

    # sys.modules is the ledger: importing the core may pull QtCore (bridge
    # signals need it) but never QtWidgets/QtWebEngine.
    for forbidden in ("PySide6.QtWidgets", "PySide6.QtWebEngineWidgets",
                      "PySide6.QtWebEngineCore"):
        assert forbidden not in sys.modules, forbidden


def exercise_constructor_arguments_validate_before_qt():
    """A bad endpoint or flag must fail before AppCore creates even a
    QCoreApplication; construction is not a place for truthiness."""
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore

    for call in (
        lambda: AppCore(host=None), lambda: AppCore(host=3),
        lambda: AppCore(host=""), lambda: AppCore(host="not a host"),
        lambda: AppCore(port=None), lambda: AppCore(port=True),
        lambda: AppCore(port="5173"), lambda: AppCore(port=-1),
        lambda: AppCore(port=65536), lambda: AppCore(can_hide="yes"),
        lambda: AppCore(viewport=3), lambda: AppCore(mcp_port=True),
        lambda: AppCore(mcp_port="8753"), lambda: AppCore(mcp_port=0),
        lambda: AppCore(mcp_port=-1), lambda: AppCore(mcp_port=65536),
    ):
        with raises(ValueError):
            call()


def exercise_run_core_validates_before_the_headless_browser():
    """The optional Chromium fallback is a process spawn; it cannot be the
    way an invalid endpoint is discovered."""
    from libtbx.test_utils import raises

    import pxviewer.browser as browser
    from pxviewer.appcore import run_core

    calls = []
    saved = browser.try_browser_viewport
    browser.try_browser_viewport = lambda *a, **k: calls.append((a, k))
    try:
        for call in (
                lambda: run_core(host=3, port=0),
                lambda: run_core(port=-1),
                lambda: run_core(mcp_port=True),
                lambda: run_core(mcp_port=0)):
            with raises(ValueError):
                call()
        assert calls == []
    finally:
        browser.try_browser_viewport = saved


def exercise_core_constructs_on_a_bare_qcoreapplication():
    """No QApplication, no platform plugin: the core needs only the QObject
    machinery (bridge signals, the app-thread invoker)."""
    from PySide6.QtCore import QCoreApplication

    assert QCoreApplication.instance() is None, (
        "a QApplication already exists — this exercise must run before any "
        "widget test in the same process")
    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        assert app._app is not None  # the core made its own QCoreApplication
        # …and it is NOT a QApplication — no widgets anywhere in the core.
        assert type(app._app).__name__ == "QCoreApplication"
        assert type(app._viewport).__name__ == "_NullViewport"
        assert type(app._controls).__name__ == "_NullControls"
        assert app._headless is True
    finally:
        app.stop()


def exercise_ctrl_c_during_startup_is_a_clean_exit():
    """Ctrl-C is legal before the event loop too: startup work and the signal
    handoff are inside start()'s clean-exit boundary, not just exec() itself."""
    from pxviewer.appcore import AppCore

    for mode in ("interrupt", "handled-before-exec"):
        app = AppCore(port=0)
        try:
            app._webapp.start = lambda: None
            app._start_services = lambda: None
            if mode == "interrupt":
                def install():
                    raise KeyboardInterrupt
            else:
                def install():
                    app._sigint_requested = True
            app._install_sigint_handler = install
            assert app.start() == 0, mode
        finally:
            app.stop()


def exercise_stub_viewports_and_controls_are_honest_noops():
    """The few semantic call sites that notify the GUI must no-op cleanly —
    a headless run has nobody to notify but must not raise."""
    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        app._viewport.load("http://127.0.0.1:1/index.html?ws=x")  # nowhere
        app._viewport.close()
        app._controls._update_appearance("model", "model-1")
        app._controls._coordinates_moved("model-1")
        assert app._controls._focused is None  # matches no (kind, id) pair
    finally:
        app.stop()


def exercise_load_select_describe_without_a_viewer():
    """The semantic loop an agent drives: load, select, describe — the page
    never connects and nothing is missing."""
    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        assert len(app._models) == 1
        n = app.select_by_expression("chain A and resseq 1:5",
                                   focus=False, clip=False)
        description = app.selection_description()
        assert "5 residues" in description or "43 atoms" in description, description
        assert app.job_state() == {"busy": [], "pending": 0, "errors": []}
    finally:
        app.stop()


def exercise_residue_navigation_validates_before_selecting():
    """A malformed navigation control fails before it moves the residue walk,
    activates a model, or records a zoom press."""
    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        mid = app._models[0]["id"]
        assert app.focus_residue("A", "1") == "chain A and resid 1"
        app.advance_residue(1)
        assert app._focused_residue == ("A", "2")
        before = (app._focused_residue, app._active_model_id,
                  app._zoom_in_presses, app._zoom_out_presses)
        for call in (
            lambda: app.focus_residue(None, "1"),
            lambda: app.focus_residue("A", 1),
            lambda: app.advance_residue(1.5),
            lambda: app.advance_residue(True),
            lambda: app.advance_residue(0),
            lambda: app.step_next(1.5),
            lambda: app.step_next(True),
            lambda: app.step_next(0),
            lambda: app.zoom_view(0),
            lambda: app.zoom_view(1.5),
            lambda: app.zoom_view(True),
        ):
            try:
                call()
                raise AssertionError("malformed navigation input was accepted")
            except ValueError:
                pass
        assert (app._focused_residue, app._active_model_id,
                app._zoom_in_presses, app._zoom_out_presses) == before
        assert app.select_object(mid) == app._model_entry(mid)["session"].model \
            .get_sites_cart().size()
    finally:
        app.stop()


def exercise_fetch_controls_validate_before_starting_a_job():
    """A malformed fetch request fails at the call boundary; it must not become a
    background job whose only output is a later network-ish failure."""
    from pathlib import Path
    import tempfile

    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            file_path = directory / "not-a-directory"
            file_path.write_text("x")
            app.set_work_dir(directory)
            assert app.work_dir() == directory
            before = app.job_state()
            for call in (
                lambda: app.set_work_dir(None),
                lambda: app.set_work_dir(1),
                lambda: app.set_work_dir(b"map"),
                lambda: app.set_work_dir(""),
                lambda: app.set_work_dir(file_path),
                lambda: app.fetch_and_load(pdb_id="1ubq", entities="model"),
                lambda: app.fetch_and_load(pdb_id="1ubq", entities=None),
                lambda: app.fetch_and_load(pdb_id="1ubq", entities=[]),
                lambda: app.fetch_and_load(pdb_id="1ubq", entities=["nonsense"]),
                lambda: app.fetch_and_load(entities=["model"]),
                lambda: app.fetch_and_load(entities=["map"]),
                lambda: app.fetch_and_load(pdb_id=1, entities=["model"]),
                lambda: app.fetch_and_load(emdb_number=True, entities=["map"]),
                lambda: app.fetch_and_load(pdb_id="1ubq", entities=["model"],
                                           work_dir=file_path),
            ):
                try:
                    call()
                    raise AssertionError("malformed fetch input was accepted")
                except (ValueError, TypeError):
                    pass
            assert app.work_dir() == directory
            assert app.job_state() == before
        for call in (
            lambda: app.fetch_and_load(pdb_id="0ubq", entities=["model"]),
            lambda: app.fetch_and_load(pdb_id="1ub\nq", entities=["model"]),
            lambda: app.fetch_and_load(emdb_number="EMD-12x",
                                       entities=["map"]),
            lambda: app.fetch_and_compute_resolution(pdb_id="0ubq"),
            lambda: app.fetch_and_compute_resolution(emdb_number="bad id"),
        ):
            try:
                call()
                raise AssertionError("malformed accession was accepted")
            except ValueError:
                pass
        assert app.job_state() == before
    finally:
        app.stop()


def exercise_lifecycle_jobs_validate_and_fail_atomic():
    """A job cannot enter the busy registry before its thread actually starts,
    and a worker failure lands in job_state instead of dying silently."""
    import threading
    import time

    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        before = app.job_state()
        for call in (
            lambda: app.run_background(lambda: None, name=" ", label="x"),
            lambda: app.run_background(lambda: None, name="x", label=" "),
            lambda: app.run_background(lambda: None, name="x\0y", label="x"),
            lambda: app.run_background(lambda: None, name="x", label="x\0y"),
        ):
            with raises(ValueError):
                call()
        assert app.job_state() == before

        done = threading.Event()
        def bad_work():
            done.set()
            raise RuntimeError("worker exploded")
        app.run_background(bad_work, name="bad", label="Bad work")
        assert done.wait(5.0)
        deadline = time.time() + 5.0
        while app.job_state()["busy"] and time.time() < deadline:
            time.sleep(0.01)
        state = app.job_state()
        assert state["busy"] == []
        assert state["errors"][-1]["name"] == "bad"
        assert "worker exploded" in state["errors"][-1]["error"]

        # A callback queued on the GUI thread counts in job_state until it
        # actually runs — busy alone can read idle while a marshalled
        # add_on_main is still in flight (figfuzz b6).
        from PySide6.QtCore import QCoreApplication

        posted = threading.Event()
        ran = threading.Event()
        def post_from_worker():
            posted.wait(5.0)
            app._post_main(ran.set)
        t = threading.Thread(target=post_from_worker, daemon=True)
        t.start()
        posted.set()
        t.join(5.0)
        assert app.job_state()["pending"] == 1
        QCoreApplication.processEvents()
        assert app.job_state()["pending"] == 0
        assert ran.is_set()
    finally:
        app.stop()


def exercise_measure_and_edit_take_explicit_atoms():
    """atoms=[...] bypasses the scene selection — an agent can name vertices
    deterministically, and the draw-only session.select() confusion surfaces
    as a hint in the error instead of a bare arity complaint (figfuzz h01)."""
    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        mid = app._models[0]["id"]
        # nothing selected: the error names the draw-vs-select distinction
        try:
            app.measure_selection("distance")
            raise AssertionError("should have raised")
        except ValueError as exc:
            assert "session.select" in str(exc), str(exc)
        # explicit atoms work without any scene selection — and the value
        # comes back in the result, not just in the viewport's label
        measured = app.measure_selection("distance", atoms=[0, 1])
        assert measured["kind"] == "distance"
        assert measured["unit"] == "Å" and isinstance(measured["value"], float)
        # A measurement on a cartoon model shows just the anchors it marks —
        # a ball-and-stick layer on the touched residues — not an all-atom
        # takeover of the ribbon (figfuzz fig2).
        app.set_model_representation(mid, "cartoon")
        entry = app._model_entry(mid)
        session = entry["session"]
        app.measure_selection("distance", atoms=[0, 1])
        assert entry["rep"] == "cartoon", entry["rep"]
        assert "measure-anchors" in session._representations
        anchors = entry["_measure_anchor_iseqs"]
        assert {0, 1} <= anchors
        assert len(anchors) < session.model.get_sites_cart().size()
        # a second measure reuses the one layer rather than stacking
        app.measure_selection("angle", atoms=[0, 1, 2])
        assert sum(1 for r in session._representations
                   if r == "measure-anchors") == 1
        app.clear_measurements()
        assert "measure-anchors" not in session._representations
        assert "_measure_anchor_iseqs" not in entry
        # vertex order is semantic: the same three atoms in two orders give
        # the angles at DIFFERENT vertices, not the sorted-index answer twice
        a = app.measure_selection("angle", atoms=[0, 1, 2])["value"]
        b = app.measure_selection("angle", atoms=[1, 0, 2])["value"]
        assert abs(a - b) > 1e-6, (a, b)
        # a custom bond must be near but not already bonded — a metal
        # coordination is the classic case (the library has no such bond)
        app.load_file(str(data_path("zn_site.pdb")))
        zmid = app._models[-1]["id"]
        model = app._models[-1]["session"].model
        atoms = model.get_hierarchy().atoms()
        zn = next(i for i, a in enumerate(atoms) if a.element.strip() == "ZN")
        import numpy as np
        zz = np.asarray(atoms[zn].xyz)
        donor = min(
            (i for i, a in enumerate(atoms)
             if a.element.strip() in ("N", "O", "S") and i != zn),
            key=lambda i: float(np.linalg.norm(np.asarray(atoms[i].xyz) - zz)))
        edit = app.add_edit_from_selection(zmid, "bond", atoms=[zn, donor])
        assert edit["kind"] == "bond"
        # The return carries the authored atoms so it feeds show_restraint_notations
        # directly — same shape model_edits returns (figfuzz b6).
        assert edit["i_seqs"] == [zn, donor]
        assert len(app.model_edits(zmid)) == 1
        assert app.model_edits(zmid)[0]["i_seqs"] == [zn, donor]
        # bad input fails loudly (figfuzz i08): an atom index that does not
        # exist names itself, and removing a nonexistent edit must not no-op —
        # a removal the caller *thinks* happened is worse than an error
        for call in (
                lambda: app.add_edit_from_selection(
                    zmid, "bond", atoms=[zn, donor], sigma=float("nan")),
                lambda: app.add_edit_from_selection(
                    zmid, "bond", atoms=[zn, donor], sigma=0.0),
                lambda: app.add_edit_from_selection(
                    zmid, "bond", atoms=[zn, donor + 0.5]),
                lambda: app.add_edit_from_selection(
                    zmid, "bond", atoms=[zn, True])):
            try:
                call()
            except (ValueError, IndexError):
                pass
            else:
                raise AssertionError("a malformed restraint edit was accepted")
        assert len(app.model_edits(zmid)) == 1
        try:
            app.add_edit_from_selection(zmid, "bond", atoms=[zn, 99999])
            raise AssertionError("should have raised")
        except IndexError as exc:
            assert "99999" in str(exc), str(exc)
        for bad_index in (0.9, False):
            try:
                app.remove_edit(zmid, bad_index)
                raise AssertionError("should have raised")
            except ValueError:
                pass
        try:
            app.remove_edit(zmid, 99)
            raise AssertionError("should have raised")
        except IndexError:
            pass
        assert len(app.model_edits(zmid)) == 1
        app.remove_edit(zmid, 0)
        assert len(app.model_edits(zmid)) == 0
    finally:
        app.stop()


def exercise_picks_and_measurements_validate_indices_and_modes():
    """A picked atom's index is positional identity. Truncating a float or turning
    True into atom 1 selects a different atom with no complaint."""
    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        app.load_file(data_path("zn_site.pdb"))
        mid, other = app._models[0]["id"], app._models[1]["id"]
        app.set_active_model(mid)

        app.select_by_expression("chain A and resseq 2", focus=False, clip=False)
        selected = dict(app._scene_selection)
        calls = [
            lambda: app.select_picked_atom(
                mid, 0.9, focus=False, clip=False, context=False),
            lambda: app.select_picked_atom(
                mid, True, focus=False, clip=False, context=False),
            lambda: app.select_picked_atom(
                mid, 0, focus=False, clip=False, context=False,
                granularity="chain"),
            lambda: app.toggle_picked_residue(
                mid, 0.9, clip=False, context=False),
            lambda: app.toggle_picked_residue(
                mid, 0, clip=False, context=False, granularity="chain"),
            lambda: app.measure_selection("nonsense", atoms=[0, 1]),
            lambda: app.measure_selection("distance", atoms=[0, 1.9]),
            lambda: app.measure_selection("distance", atoms=[0, True]),
            lambda: app.highlight_atoms_in(mid, [0.9]),
            lambda: app.focus_atoms_in(mid, [999999]),
            lambda: app.select_picked_atom(
                other, 0.9, focus=False, clip=False, context=False),
            lambda: app.toggle_picked_residue(
                other, True, clip=False, context=False),
        ]
        for call in calls:
            try:
                call()
            except (ValueError, IndexError):
                pass
            else:
                raise AssertionError("a malformed pick or measurement was accepted")
        assert app._scene_selection == selected
        assert app._active_model_id == mid
        assert app.select_picked_atom(
            other, 999999, focus=False, clip=False, context=False) is None
        assert app._active_model_id == mid
    finally:
        app.stop()


def exercise_selection_and_control_boundaries_are_strict():
    """Truthiness is not input validation: a string 'false' is a malformed flag,
    not a request to hide anything; a malformed expression/index sequence fails
    before selection state or persisted controls move."""
    import tempfile
    from pathlib import Path

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        mid = app._models[0]["id"]
        app.set_active_model(mid)
        app.select_by_expression("chain A and resseq 1", focus=False,
                                 clip=False, context=False)
        before = (
            app._active_model_id, dict(app._scene_selection),
            app._computed_interactions_visible, app._focus_surroundings,
            app._tug_enabled, app._tug_into_density, app._tug_diagnostics,
            app._tug_continuous, app._maps_after_drag, app._live_diff,
            getattr(app, "_hotspot_hydrogens", False),
            app._default_model_interactions,
            list(app._default_model_reps), set(app._default_shown_types))
        jobs_before = app.job_state()
        calls = [
            lambda: app.set_model_visible(mid, "false"),
            lambda: app.set_model_interactions(mid, "yes"),
            lambda: app.set_computed_interactions("yes"),
            lambda: app.set_focus_surroundings("yes"),
            lambda: app.set_tug_enabled("yes"),
            lambda: app.set_tug_into_density("yes"),
            lambda: app.set_tug_diagnostics("yes"),
            lambda: app.set_tug_continuous("yes"),
            lambda: app.set_update_maps_after_drag("yes"),
            lambda: app.set_live_difference_map("yes"),
            lambda: app.set_hotspot_hydrogens("yes"),
            lambda: app.set_validation_markers("rama", "yes"),
            lambda: app.set_marker_visible("marker-1", "yes"),
            lambda: app.set_volume_visible("volume-1", "no"),
            lambda: app.set_volume_negative_visible("volume-1", "no"),
            lambda: app.set_default_model_representation("cartoon", "yes"),
            lambda: app.set_default_model_show("Protein", "no"),
            lambda: app.set_model_type_hidden(mid, "Protein", "no"),
            lambda: app.show_hotspot_field(mid, on="yes"),
            lambda: app.set_probe_channel(0, "yes"),
            lambda: app.fit_ligand_at_marker("marker-1", "GOL", fit="yes"),
            lambda: app.fit_ligand_from_smiles_at_marker(
                "marker-1", "CCO", "LIG", fit="yes"),
            lambda: app.set_color_by_resolution("volume-1", "yes"),
            lambda: app.run_validation(clashes="yes"),
            lambda: app.minimize_model(use_map="yes"),
            lambda: app.select_by_expression(None),
            lambda: app.select_by_expression(1),
            lambda: app.select_by_expression(
                "chain A and resseq 1", focus="yes"),
            lambda: app.select_picked_atom(mid, 0, focus="yes"),
            lambda: app.toggle_picked_residue(mid, 0, clip="yes"),
            lambda: app.focus_residue("A", "1", context="yes"),
            lambda: app.measure_selection("distance", atoms="12"),
            lambda: app.highlight_atoms_in("model", [0]),
            lambda: app.highlight_atoms_in("model-99", [0]),
            lambda: app.highlight_atoms_in(mid, None),
            lambda: app.highlight_atoms_in(mid, [0.9]),
            lambda: app.focus_atoms_in(mid, "01"),
            lambda: app.focus_atoms_in(mid, [True]),
        ]
        for call in calls:
            try:
                call()
            except (ValueError, TypeError, IndexError):
                pass
            else:
                raise AssertionError("a malformed selection/control was accepted")
        assert (
            app._active_model_id, dict(app._scene_selection),
            app._computed_interactions_visible, app._focus_surroundings,
            app._tug_enabled, app._tug_into_density, app._tug_diagnostics,
            app._tug_continuous, app._maps_after_drag, app._live_diff,
            getattr(app, "_hotspot_hydrogens", False),
            app._default_model_interactions,
            list(app._default_model_reps), set(app._default_shown_types)) == before
        assert app.job_state() == jobs_before

        # An empty string is still the explicit clear operation — but only a
        # string may request it.
        assert app.select_by_expression(
            "", focus=False, clip=False, context=False) == 0
        assert app._scene_selection.get(mid) is None
        app.highlight_atoms_in(mid, [0])
        app.focus_atoms_in(mid, [0])

        jobs = app.job_state()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for path in (None, "", b"shot.png", "shot\0.png", directory,
                         directory / "missing" / "shot.png"):
                try:
                    app.save_screenshot(path)
                except ValueError:
                    pass
                else:
                    raise AssertionError("a bad screenshot path started a job")
        assert app.job_state() == jobs
    finally:
        app.stop()


def exercise_an_interactions_failure_is_reported_not_swallowed():
    """'No overlay drawn' must not look like 'no contacts found' — a failed send
    warns, and the recorded flag keeps matching what actually drew."""
    import warnings

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)

        def fail(visible):
            raise RuntimeError("boom")

        entry["session"].set_computed_interactions = fail
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            app.set_model_interactions(mid, True)
        assert any("interactions" in str(w.message) for w in seen), \
            [str(w.message) for w in seen]
        assert not entry.get("interactions", False)
    finally:
        app.stop()


def exercise_probe_channel_toggle_reports_the_drawn_channels():
    """'Clashes shown' while contacts were already drawn must not read as
    'clashes only' — the status names every channel actually on."""
    from pxviewer.appcore import AppCore
    from pxviewer.live import PROBE_CLASHES, PROBE_CONTACTS
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        entry = app._model_entry(app._models[0]["id"])
        status = []
        app._status = status.append
        dots = [((0, 0, 0), (0, 0, 0), (0, 255, 0))]
        entry["probe_dots"] = {PROBE_CONTACTS: dots, PROBE_CLASHES: dots}
        entry["session"].show_probe_dots(dots, channel=PROBE_CONTACTS)

        app.set_probe_channel(PROBE_CLASHES, True)
        assert "clashes" in status[-1] and "contacts" in status[-1], status
        app.set_probe_channel(PROBE_CLASHES, False)
        assert "hidden" in status[-1] and "contacts" in status[-1], status
    finally:
        app.stop()


def _scene_text(app):
    return (app._webapp.volume_dir
            / app._write_volume_scene().lstrip("/")).read_text()


def exercise_oversized_maps_open_decimated():
    """A grid too heavy for marching cubes opens already decimated — the
    quality knob's automatic position — and ``set_volume_downsample`` moves
    it by hand. A rewritten display map must regenerate the decimation:
    drawing a stale pre-mask decimated copy is exactly the divergence the
    cache invalidation exists to prevent."""
    if not have("iotbx.map_manager"):
        return  # no cctbx: nothing to decimate anyway
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app._DOWNSAMPLE_VOXEL_CAP = 10_000          # a 24^3 grid counts as huge
        data = VolumeData.from_numpy(np.zeros((24, 24, 24), dtype=np.float32),
                                     name="big")
        vid = app._add_volume(data, "big")
        entry = app._volume_entry(vid)
        assert entry["localres_downsample"] == 2, entry.get("localres_downsample")
        vols = app._webapp.volume_dir / "vols"
        dec = vols / f"{vid}.d2.map"
        assert dec.is_file(), "no decimated display copy written"
        assert f"{vid}.d2.map" in _scene_text(app), \
            "the scene still draws the full grid"

        small = VolumeData.from_numpy(np.zeros((10, 10, 10), dtype=np.float32),
                                      name="small")
        vid2 = app._add_volume(small, "small")
        assert int(app._volume_entry(vid2).get("localres_downsample") or 1) == 1

        # The display map rewritten (mask, frame shift): the coarse copy must be
        # re-derived, not left drawing the pre-rewrite density.
        data2 = VolumeData.from_numpy(np.ones((24, 24, 24), dtype=np.float32),
                                      name="big")
        app._write_display_map(vid, data2)
        coarse = VolumeData.from_map_file(str(dec))
        assert float(coarse.array.mean()) > 0.9, "decimated copy kept stale density"

        # The knob moves by hand, under the canonical name.
        app.set_volume_downsample(vid, 3)
        assert (vols / f"{vid}.d3.map").is_file()
        assert f"{vid}.d3.map" in _scene_text(app)
        app.set_volume_downsample(vid, 1)
        scene = _scene_text(app)
        assert ".d3.map" not in scene and f"{vid}.map" in scene
    finally:
        app.stop()


def exercise_volume_box_carves_the_grid_and_keeps_sigma_honest():
    """``set_volume_box`` is clip-before-extraction: the scene draws the carved
    grid (marching cubes never sees the outside), and because the box's own
    sigma is not the map's, the level is handed over as the absolute value the
    sigma means on the full map. Clearing returns the full grid."""
    if not have("iotbx.map_manager"):
        return
    import json

    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        grid = np.arange(24 ** 3, dtype=np.float32).reshape(24, 24, 24)
        vid = app._add_volume(VolumeData.from_numpy(grid, name="big"), "big")
        app.set_volume_iso(vid, 2.0)
        vols = app._webapp.volume_dir / "vols"

        app.set_volume_box(vid, [12.0, 12.0, 12.0], 6.0)
        entry = app._volume_entry(vid)
        assert entry.get("box"), "box did not stick"
        boxed = vols / f"{vid}.box.map"
        assert boxed.is_file(), "no boxed display copy written"
        coarse = VolumeData.from_map_file(str(boxed))
        # radius 6 + 1 voxel margin -> 15^3 around the grid center, on-lattice.
        assert coarse.grid == (15, 15, 15), coarse.grid
        assert coarse.origin == (5, 5, 5), coarse.origin

        scene = json.loads(_scene_text(app))
        params = {}

        def walk(node):
            params.update(node.get("params") or {})
            for child in node.get("children") or []:
                walk(child)
        walk(scene["root"])
        assert "absolute_isovalue" in params, params
        mean, std = app._display_map_stats(entry)
        assert abs(params["absolute_isovalue"] - (mean + 2.0 * std)) < 1e-3, (
            params["absolute_isovalue"], mean + 2.0 * std)
        assert ".box.map" in _scene_text(app)

        # Composition: the decimation is carved off the box now, not the full map.
        app.set_volume_downsample(vid, 2)
        assert (vols / f"{vid}.box.d2.map").is_file()
        assert ".box.d2.map" in _scene_text(app)

        # The draw state reports both: a figure caller must be able to see the
        # decimation and the carve it inherited, not just the level it set.
        look = app.volume_appearance(vid)
        assert look["downsample"] == 2, look
        assert look["box"]["radius"] == 6.0, look

        # A display-map rewrite re-carves the box rather than leaving stale density.
        data2 = VolumeData.from_numpy(np.ones((24, 24, 24), dtype=np.float32),
                                      name="big")
        app._write_display_map(vid, data2)
        reboxed = VolumeData.from_map_file(str(boxed))
        assert float(reboxed.array.mean()) > 0.9, "box kept stale density"

        # Clearing returns the (decimated) full grid; off puts the full file back.
        app.set_volume_box(vid)
        assert ".box" not in _scene_text(app)
        assert ".d2.map" in _scene_text(app)
        app.set_volume_downsample(vid, 1)
        scene = _scene_text(app)
        assert ".box" not in scene and ".d" not in scene and f"{vid}.map" in scene
    finally:
        app.stop()


def exercise_volume_display_position_offsets_mask_box_and_view():
    """``position`` is a display transform: it moves what the viewer draws, not
    the data. The two operations that carve in display space — mask-around-model
    and the served box — must work through the offset: masked density is what
    *displays* near the model (atoms shifted back by the offset in data space),
    and a box center is named where the user sees it. Saved views carry the
    transform so a restored scene lands where the saved one did (figfuzz n03)."""
    if not have("iotbx.map_manager"):
        return
    import tempfile

    import numpy as np

    from pxviewer import viewstate
    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(data_path("zn_site.pdb")))
        mid = app._models[0]["id"]
        # A generated grid (spacing 1, origin -20) with flat density everywhere —
        # then the mask itself is the kept region and its centroid is the
        # atom-cloud's centroid.
        vid = app._add_volume(
            VolumeData.from_numpy(np.ones((48, 48, 48), dtype=np.float32),
                                  origin=(-20, -20, -20), name="flat"), "flat")
        app.pair_model_with_map(mid, vid)
        entry = app._volume_entry(vid)
        sites = np.asarray(app.group_mmm(entry["group"]).model()
                           .get_sites_cart().as_numpy_array())
        mean = sites.mean(axis=0)

        def kept_centroid():
            data = app._display_map_data(entry)
            idx = np.nonzero(np.abs(np.asarray(data.array)) > 1e-6)
            assert idx[0].size, "mask kept no density"
            return np.array([i.mean() + o for i, o in zip(idx, data.origin)])

        # Unshifted: the mask keeps the density at the model — and keeps doing
        # it on a repeat call (a stale mask on the shared manager emptied the
        # second build; figfuzz n03).
        app.set_volume_mask(vid, 4.0)
        first = kept_centroid()
        assert np.linalg.norm(first - mean) < 1.5, (first, mean)
        again = kept_centroid()
        assert np.linalg.norm(again - first) < 0.5, (first, again)

        # Shifted display: the kept density moves `position` back in data space —
        # the blob that draws *under* the model is what must survive the mask.
        app.set_volume_position(vid, [8, 0, 0])
        app.set_volume_mask(vid, 4.0)
        moved = kept_centroid()
        want = mean - np.array([8.0, 0.0, 0.0])
        assert np.linalg.norm(moved - want) < 1.5, (moved, want)

        # The box center is display space: carved `position` back on the grid.
        app.set_volume_mask(vid, None)
        app.set_volume_box(vid, center=mean.tolist(), radius=6.0)
        boxed = VolumeData.from_map_file(
            str(app._webapp.volume_dir / "vols" / f"{vid}.box.map"))
        idx = np.nonzero(np.abs(boxed.array) > 1e-6)
        cbox = np.array([i.mean() + o for i, o in zip(idx, boxed.origin)])
        assert np.linalg.norm(cbox - want) < 1.5, (cbox, want)

        # Position input is a finite 3-vector, not anything indexable
        # ('123' once became [1, 2, 3] through string iteration).
        for bad in ("123", [True, False, True], [1, 2], [1, 2, float("nan")]):
            try:
                app.set_volume_position(vid, bad)
                raise AssertionError(f"accepted {bad!r}")
            except (TypeError, ValueError):
                pass

        # Placement reads in the data frame the app draws in — a paired map's
        # working frame, not its file coordinates. ``grid_affine`` used to
        # subtract shift_cart and report the file frame, so every display-space
        # consumer (sphere centers, box payloads, sample_at_sites) landed
        # ~shift away (figfuzz n04).
        from pxviewer.volume_io import grid_affine, sample_at_sites
        mm = app.group_mmm(entry["group"]).map_manager()
        origin, _steps = grid_affine(mm)
        assert np.linalg.norm(origin) < 1e-6, origin   # re-gridded to (0,0,0)
        sampled = sample_at_sites(mm, sites)
        assert np.count_nonzero(np.abs(sampled) > 0.5) == len(sites), \
            "model sites do not sample the density they are drawn inside"

        # The transform is view state: it serializes and lands on restore
        # before the mask/box that depend on it.
        target = tempfile.mktemp(prefix="pxview-")
        doc = viewstate.save_view(app, target)
        saved = [o for o in doc["objects"] if o.get("kind") == "volume"][0]
        assert saved["position"] == [8.0, 0.0, 0.0], saved["position"]

        app2 = AppCore(port=0)
        try:
            app2._webapp.start()
            viewstate.load_view(app2, str(target) + ".pxview.json")
            restored = app2._volumes[0]
            assert restored.get("position") == [8.0, 0.0, 0.0], restored
        finally:
            app2.stop()
    finally:
        app.stop()


def exercise_volume_load_detects_a_difference_map():
    """A map file declares no map type, so content decides: a grid with a real
    negative lobe is a difference map and must draw both lobes (green/red at
    the difference-map's +-3 sigma), not sit there with half its data undrawn.
    A positive-only grid keeps the ordinary map look."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        vols_dir = app._webapp.volume_dir / "vols"
        vols_dir.mkdir(parents=True, exist_ok=True)

        grid = np.zeros((16, 16, 16), dtype=np.float32)
        grid[2:5, 2:5, 2:5] = 8.0
        grid[10:13, 10:13, 10:13] = -6.0
        diff = vols_dir / "diff.map"
        VolumeData.from_numpy(grid, name="diff").write_map(str(diff))
        assert app.load_file(str(diff)) == "volume"
        entry = app._volumes[-1]
        assert entry.get("negative_color") == "red", entry.get("negative_color")
        assert entry.get("color") == "green", entry.get("color")

        positive = np.zeros((16, 16, 16), dtype=np.float32)
        positive[4:8, 4:8, 4:8] = 5.0
        reg = vols_dir / "reg.map"
        VolumeData.from_numpy(positive, name="reg").write_map(str(reg))
        app.load_file(str(reg))
        entry = app._volumes[-1]
        assert not entry.get("negative_color"), entry.get("negative_color")
    finally:
        app.stop()


def exercise_volume_appearance_sees_session_writes():
    """``session.set_volume_*`` records the wire value on the session; the app
    entry is untouched. An appearance read-back that only looked at the entry
    reported the load-time value — the lie behind the stale-status bug."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        data = VolumeData.from_numpy(np.zeros((10, 10, 10), dtype=np.float32),
                                     name="small")
        vid = app._add_volume(data, "small")
        session = app._control_session()
        assert session is not None
        session.set_volume_iso(str(vid), 2.5)
        session.set_volume_opacity(str(vid), 0.5)
        look = app.volume_appearance(vid)
        assert look["iso"] == 2.5, look
        assert look["opacity"] == 0.5, look
        assert "visible" in look  # the field the hide check reads
    finally:
        app.stop()


def exercise_volume_boxed_iso_reads_back_in_sigma():
    """A boxed map's live contour is sent as an absolute level (the box's sigma
    is not the map's). ``volume_appearance`` must invert that record — reading
    it raw reported ``3.59`` for a ``set_volume_iso(4.5)`` call (figfuzz h05)."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        rng = np.random.RandomState(0)
        data = VolumeData.from_numpy(
            rng.rand(16, 16, 16).astype(np.float32), name="grad")
        vid = app._add_volume(data, "grad")
        app.set_volume_box(vid, center=(8.0, 8.0, 8.0), radius=4.0)
        entry = app._volumes[-1]
        assert entry.get("box"), "the box did not take"
        app.set_volume_iso(vid, 4.5)
        # A level belongs to a contour — the map gets one first (the color is
        # what creates it), then the level reads back through the same wire.
        app.set_volume_negative_color(vid, "red")
        app.set_volume_negative_iso(vid, 3.0)
        rec = app._control_session()._volume_iso[str(vid)]
        assert rec.get("kind") == "absolute" and abs(rec["value"] - 4.5) > 0.01, \
            rec            # the wire really does carry the absolute level
        look = app.volume_appearance(vid)
        assert look["iso"] == 4.5, look
        assert look["negative_iso"] == 3.0, look   # the magnitude, not a level

        # The boxed scene carries absolute levels: the negative side is
        # mean - n*sigma, not -(mean + n*sigma). Recompose once so the scene
        # includes the detached level rather than the contour linked at 4.5σ.
        app._reload_viewport()
        import json

        scene = max((app._webapp.volume_dir / "scene").glob("*/scene.mvsj"),
                    key=lambda path: int(path.parent.name))
        found = []

        def walk(node):
            found.append(node)
            for child in node.get("children") or []:
                walk(child)

        walk(json.loads(scene.read_text())["root"])
        levels = [node["params"]["absolute_isovalue"] for node in found
                  if node["kind"] == "volume_representation"]
        mean, std = app._display_map_stats(entry)
        expected = mean - 3.0 * std
        assert abs(levels[1] - expected) < 1e-5, (levels, expected)
    finally:
        app.stop()


def exercise_type_hiding_rejects_labels_the_model_lacks():
    """set_model_type_hidden stored ANY string in hidden_types — status then
    claimed atoms hidden that do not exist (figfuzz j05). Labels resolve
    against the types the model actually has, case-insensitively."""
    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(data_path("1ubq.pdb")))
        mid = app._models[0]["id"]
        types = app.model_structure_types(mid)
        assert "Water" in types and "Protein" in types, types
        app.set_model_type_hidden(mid, "water", True)     # case-insensitive
        assert app._models[0]["hidden_types"] == {"Water"}
        for label in ("bogus-type", "Ligand / other"):    # absent and junk
            try:
                app.set_model_type_hidden(mid, label, True)
                raise AssertionError(f"{label!r} was silently accepted")
            except ValueError as exc:
                assert "Water" in str(exc), exc  # the error names what IS there
        assert app._models[0]["hidden_types"] == {"Water"}
        app.set_model_type_hidden(mid, "WATER", False)
        assert app._models[0]["hidden_types"] == set()
    finally:
        app.stop()


def exercise_model_appearance_controls_validate_before_mutating():
    """A bad representation/default is persisted state, not just a failed draw.
    Validate first so the existing appearance survives the refused change."""
    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(data_path("1ubq.pdb")))
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)

        app.set_model_representation(mid, "ribbon")   # alias normalizes to cartoon
        assert entry["rep"] == "cartoon"
        before = (entry["rep"], list(entry["reps"]), entry["color"],
                  list(app._default_model_reps), set(app._default_shown_types))
        calls = [
            lambda: app.set_model_representation(mid, "nonsense"),
            lambda: app.set_model_color(mid, object()),
            lambda: app.set_model_color(mid, ""),
            lambda: app.set_default_model_representation("nonsense", True),
            lambda: app.set_default_model_show("nonsense", False),
        ]
        for call in calls:
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError("a malformed appearance control was accepted")
        after = (entry["rep"], list(entry["reps"]), entry["color"],
                 list(app._default_model_reps), set(app._default_shown_types))
        assert after == before

        # volume_appearance reports drawn/not-drawn; model_appearance did not —
        # a hidden model read back indistinguishable from a shown one (figfuzz
        # b9-hidden-appearance). Whatever the entry holds is what it reports.
        assert app.model_appearance(mid)["visible"] == entry["visible"]
        app.set_model_visible(mid, not entry["visible"])
        assert app.model_appearance(mid)["visible"] == entry["visible"]
    finally:
        app.stop()


def exercise_unknown_object_ids_fail_loudly():
    """``set_volume_iso('volume-99')`` used to return None on nothing — the
    figfuzz error probe found the silent no-op. Registry lookups now raise on
    any unknown non-None id; genuinely-optional lookups opt out."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        data = VolumeData.from_numpy(np.zeros((8, 8, 8), dtype=np.float32),
                                     name="m")
        vid = app._add_volume(data, "m")
        app._ensure_dummy_ws()
        control = app._dummy
        ref = app._volume_entry(vid)["ref"]
        control.reload_volume(ref)
        try:
            control.reload_volume("volume-99")
        except ValueError:
            pass
        else:
            raise AssertionError("a stale volume ref was silently queued")
        for call in (lambda: app.set_volume_iso("volume-99", 3.0),
                     lambda: app.set_volume_iso("volume", 3.0),
                     lambda: app.remove_volume("volume-99")):
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError("bad id was silently accepted")
        # The opt-outs stay tolerant: Optional-returning probes and the
        # write_object kind dispatch keep their own domain errors.
        assert app.session_for("model-99") is None
        try:
            app.write_object("volume", "volume-99", "/tmp/x.map")
        except ValueError as exc:
            assert "no such volume" in str(exc), exc
    finally:
        app.stop()


def exercise_point_sphere_freezes_the_standing_sphere():
    """Switching a view sphere to 'point' freezes what stood — spot AND radius.
    It used to snap to radius=10 and the object middle (figfuzz j01): 'point'
    is documented as freezing the current sphere, and a radius the caller
    never asked to change is not theirs to reset."""
    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        mid = app._models[0]["id"]
        app.set_model_sphere(mid, "view", 15.0)
        assert app.model_sphere_state(mid)["mode"] == "view"
        app.set_model_sphere(mid, "point")
        state = app.model_sphere_state(mid)
        assert state["mode"] == "point", state
        assert state["radius"] == 15.0, state      # the standing radius, not 10
        assert state["center"] is not None
        app.set_model_sphere(mid, "point", 6.0)
        assert app.model_sphere_state(mid)["radius"] == 6.0
        # A non-positive radius must be refused, not stored: the viewer ignores
        # it, so a stored one reports a clip nothing is drawing (figfuzz k06).
        # set_model_sphere swallows internal exceptions, so the check must land
        # before that try — assert the raise, not just an unchanged state.
        for bad in (0.0, -5.0, float("nan"), float("inf")):
            for call in (lambda b=bad: app.set_model_sphere(mid, "point", b),
                         lambda b=bad: app.set_view_radius(b)):
                try:
                    call()
                    raise AssertionError(f"radius {bad} accepted")
                except ValueError:
                    pass
        assert app.model_sphere_state(mid)["radius"] == 6.0
        assert app.view_radius is None
    finally:
        app.stop()


def exercise_model_clip_controls_validate_before_mutating_state():
    """Clip state is replayed to every later viewport. An invalid AppCore control
    must fail before the object records a clip the page could never draw."""
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        app._add_volume(VolumeData.from_numpy(
            np.zeros((8, 8, 8), dtype=np.float32), name="clip"), "clip")
        mid, vid = app._models[0]["id"], app._volumes[0]["id"]

        app.set_model_clip(mid, 0.2, 0.8)
        app.set_model_sphere(mid, "point", 6.0)
        app.set_volume_clip(vid, 0.25, 0.75)
        app.set_volume_sphere(vid, "view", 12.0)
        before = (app._model_entry(mid).get("clip"), app.model_sphere_state(mid),
                  app._volume_entry(vid).get("clip"), app.volume_sphere_state(vid))

        calls = [
            lambda: app.set_model_clip(mid, float("nan"), 0.8),
            lambda: app.set_model_clip(mid, 0.9, 0.1),
            lambda: app.set_model_sphere(mid, "nonsense", 6.0),
            lambda: app.set_model_sphere(mid, "point", float("nan")),
            lambda: app.set_volume_clip(vid, float("nan"), 0.8),
            lambda: app.set_volume_clip(vid, 0.9, 0.1),
            lambda: app.set_volume_sphere(vid, "nonsense", 5.0),
            lambda: app.set_volume_sphere(vid, "point", 5.0,
                                          center=[0.0, 0.0, float("nan")]),
            lambda: app.set_volume_sphere(vid, "view", 5.0,
                                          center=[0.0, 0.0, 0.0]),
        ]
        for call in calls:
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError("a malformed clip control was accepted")
        after = (app._model_entry(mid).get("clip"), app.model_sphere_state(mid),
                 app._volume_entry(vid).get("clip"), app.volume_sphere_state(vid))
        assert after == before
    finally:
        app.stop()


def exercise_drag_controls_validate_before_mutating_state():
    """Drag controls are persisted settings and feed the next minimizer build.
    Clamping a malformed value silently would leave the app reporting a control
    the user never asked for (figfuzz q05)."""
    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    original = (app._tug_strength, app._tug_settle_seconds,
                dict(app._tug_scope))
    try:
        app.set_tug_strength(2.0)
        app.set_tug_settle_seconds(0.5)
        app.set_tug_scope(mode="residues", radius=6.0, flank=2)
        before = (app._tug_strength, app._tug_settle_seconds,
                  dict(app._tug_scope))

        calls = [
            lambda: app.set_tug_strength(float("nan")),
            lambda: app.set_tug_strength(float("inf")),
            lambda: app.set_tug_strength(0.0),
            lambda: app.set_tug_settle_seconds(float("nan")),
            lambda: app.set_tug_settle_seconds(float("inf")),
            lambda: app.set_tug_settle_seconds(-0.1),
            lambda: app.set_tug_scope(mode="nonsense"),
            lambda: app.set_tug_scope(radius=float("nan")),
            lambda: app.set_tug_scope(radius=0.0),
            lambda: app.set_tug_scope(radius=-1.0),
            lambda: app.set_tug_scope(flank=-1),
            lambda: app.set_tug_scope(flank=1.9),
            lambda: app.set_tug_scope(flank=True),
            lambda: app.set_tug_scope(mode="sphere", radius=0.0),
            lambda: app.set_tug_scope(mode="sphere", flank=-1),
        ]
        for call in calls:
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError("a malformed drag control was accepted")
        after = (app._tug_strength, app._tug_settle_seconds,
                 dict(app._tug_scope))
        assert after == before
    finally:
        app._tug_scope.update(original[2])
        if original[0] > 0:
            app.set_tug_strength(original[0])
        if original[1] >= 0:
            app.set_tug_settle_seconds(original[1])
        app.stop()


def exercise_validation_controls_reject_unknown_channels():
    """Validation control names are capability names, not filters: an unknown
    validator, marker, or probe channel must fail before a job starts or state
    changes (figfuzz q06)."""
    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        jobs_before = app.job_state()
        for call in (
            lambda: app.run_validation(keys="ramachandran"),
            lambda: app.run_validation(keys=["nonsense"]),
            lambda: app.run_validation(keys=[42]),
            lambda: app.set_validation_markers("nonsense", True),
            lambda: app.set_probe_channel(99, True),
            lambda: app.set_probe_channel(True, False),
        ):
            try:
                call()
            except ValueError:
                pass
            else:
                raise AssertionError("an unknown validation control was accepted")
        assert app.job_state() == jobs_before
    finally:
        app.stop()


def exercise_set_camera_rejects_malformed_states():
    """``set_camera`` validates before the wire — a 2-vector target or a
    string radius used to pass the checks and die silently in the page."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app._add_volume(VolumeData.from_numpy(
            np.zeros((8, 8, 8), dtype=np.float32), name="m"), "m")
        session = app._control_session()
        assert session is not None
        good = {"target": [0, 0, 0], "position": [0, 0, 50], "up": [0, 1, 0],
                "radius": 40.0, "fov": 0.5}
        bad = [
            (TypeError, "nonsense"),
            (TypeError, 42),
            (ValueError, {**good, "target": [0, 0]}),
            (ValueError, {**good, "position": ["x", 0, 10]}),
            (ValueError, {**good, "radius": "big"}),
            (ValueError, {**good, "radius": float("nan")}),
            (ValueError, {k: v for k, v in good.items() if k != "up"}),
        ]
        for exc_type, state in bad:
            try:
                session.set_camera(state)
            except exc_type:
                pass
            else:
                raise AssertionError(f"set_camera accepted {state!r}")
        session.set_camera(good)   # a valid snapshot still sends
    finally:
        app.stop()


def exercise_volume_reload_marks_sessions():
    """``_reload_viewport`` calls ``begin_reload`` on every session feeding the
    page — the flag that diverts sends to the outbox while the old websocket is
    still nominally open."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        data = VolumeData.from_numpy(np.zeros((10, 10, 10), dtype=np.float32),
                                     name="small")
        app._add_volume(data, "small")
        session = app._control_session()
        app._reload_viewport()
        assert session._awaiting_reload, "the reload did not mark its session"
    finally:
        app.stop()


def exercise_invoke_on_gui_marshals_onto_the_app_thread():
    """The dispatcher the kernel/MCP marshal through is the same one the
    desktop uses — it must deliver a callable on this thread and return it."""
    import threading

    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        me = threading.current_thread()

        def probe():
            return threading.current_thread() is me, 21 * 2

        # Emitted on the object's own thread: auto-connection calls through
        # directly even with no event loop, so this answers.
        fut = app.invoke_on_gui(probe)
        same_thread, answer = fut.result(timeout=10)
        assert same_thread and answer == 42
    finally:
        app.stop()


def exercise_z_transparency_guards_oversized_grids():
    """Transparency lowers the same geometry ceiling the mesh deaths hit — a
    transparent isosurface on an oversized grid gets the auto-decimate before
    the alpha lands. A boxed map is already small, a caller's factor stands,
    and opaque values touch nothing."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app._DOWNSAMPLE_VOXEL_CAP = 10_000          # a 24^3 grid counts as huge
        data = VolumeData.from_numpy(np.zeros((24, 24, 24), dtype=np.float32),
                                     name="big")
        vid = app._add_volume(data, "big")
        app.set_volume_downsample(vid, 1)           # back to full-res, as a caller may
        entry = app._volume_entry(vid)

        app.set_volume_opacity(vid, 1.0)            # opaque: nothing to guard
        assert int(entry.get("localres_downsample") or 1) == 1

        app.set_volume_opacity(vid, 0.5)            # alpha on the oversized grid
        assert int(entry.get("localres_downsample") or 1) == 2

        app.set_volume_downsample(vid, 3)           # a caller's factor is not clobbered
        app.set_volume_opacity(vid, 0.3)
        assert int(entry.get("localres_downsample") or 1) == 3

        app.set_volume_downsample(vid, 1)           # a boxed map is already small
        app.set_volume_box(vid, [0, 0, 0], 10.0)
        app.set_volume_opacity(vid, 0.4)
        assert int(entry.get("localres_downsample") or 1) == 1
    finally:
        app.stop()


def exercise_stopped_session_fails_loudly():
    """A session kept past ``remove_model`` is dead, not silent: its verbs
    raise instead of reporting success on sends that go nowhere (figfuzz
    k05 — ``focus`` on the removed model's session used to return a live
    Selection while doing nothing). And a minimization running on the
    removed model is drained first: a held run would otherwise spin its
    hold loop forever over a dead session and stay in ``busy`` for good.
    """
    import threading

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        mid = app._models[0]["id"]
        session = app._models[0]["session"]

        # A held run on this model — simulated like the real worker's
        # wind-down, which clears idle at its last step boundary.
        app._minimize_mid = mid
        app._minimize_idle.clear()
        threading.Timer(0.1, app._minimize_idle.set).start()
        app.remove_model(mid)
        assert app._minimize_stop.is_set(), "the run was never told to stop"
        assert session._stopped
        for verb in (lambda: session.focus([0]),
                     lambda: session.push(
                         [[0.0, 0.0, 0.0]] * session._n_atoms),
                     lambda: session.zoom_view(1.1)):
            try:
                verb()
                raise AssertionError("a stopped session accepted a verb")
            except RuntimeError as exc:
                assert "stopped" in str(exc), str(exc)
    finally:
        app.stop()


def exercise_export_and_edit_paths_validate_before_io():
    """A path API cannot turn ``None`` or ``3`` into a filename, and it must
    reject directories, missing parents and NULs before opening or changing
    the model's edit state."""
    import tempfile
    from pathlib import Path

    import numpy as np
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(data_path("zn_site.pdb")))
        mid = app._models[0]["id"]
        atoms = app._models[0]["session"].model.get_hierarchy().atoms()
        zn = next(i for i, a in enumerate(atoms) if a.element.strip() == "ZN")
        zz = np.asarray(atoms[zn].xyz)
        donor = min(
            (i for i, a in enumerate(atoms)
             if a.element.strip() in ("N", "O", "S") and i != zn),
            key=lambda i: float(np.linalg.norm(np.asarray(atoms[i].xyz) - zz)))
        edit = app.add_edit_from_selection(mid, "bond", atoms=[zn, donor])
        assert edit["kind"] == "bond"

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            edits_path = root / "edits.phil"
            app.save_edits(mid, edits_path)
            assert edits_path.is_file() and edits_path.stat().st_size > 0
            model_path = root / "model.pdb"
            app.write_object("model", mid, model_path)
            assert model_path.is_file() and model_path.stat().st_size > 0

            app.clear_edits(mid)
            assert app.load_edits(mid, edits_path) > 0

            bad_paths = [
                None, 3, "", str(root), str(root / "missing" / "x.phil"),
                str(root / "has\0nul.phil"), object(),
            ]
            before = app._model_entry(mid).get("edits")
            for path in bad_paths:
                with raises(ValueError):
                    app.save_edits(mid, path)
                with raises(ValueError):
                    app.load_edits(mid, path)
                with raises(ValueError):
                    app.write_object("model", mid, path)
                with raises(ValueError):
                    app.save_screenshot(path)
            assert app._model_entry(mid).get("edits") == before
            assert app.job_state()["busy"] == []
    finally:
        app.stop()


def exercise_restraint_rebuild_keeps_load_time_inferred_bonds():
    """A displaced model's inferred bonds survive an edits-table rebuild.

    force=True rebuilds infer bonds at *current* positions, so a pair tugged
    past the inference distance used to silently leave the restraint set
    (figfuzz: tug Zn + clear_edits -> minimize drifted to 4.32 A instead of
    2.30 A). The first build's pairs now union back in."""
    import numpy as np
    from scitbx.array_family import flex

    from pxviewer.appcore import AppCore
    from pxviewer import edits as edits_mod

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(data_path("zn_site.pdb")))
        mid = app._models[0]["id"]
        model = app._models[0]["session"].model
        atoms = model.get_hierarchy().atoms()
        zn = next(i for i, a in enumerate(atoms) if a.element.strip() == "ZN")

        def zn_pairs():
            proxies = model.get_restraints_manager().geometry.pair_proxies(
                sites_cart=model.get_sites_cart()).bond_proxies.simple
            return {(min(p.i_seqs), max(p.i_seqs))
                    for p in proxies if zn in tuple(p.i_seqs)}

        edits_mod.build_restraints(model)  # deterministic baseline snapshot
        baseline = zn_pairs()
        assert baseline, "zn_site should load with inferred Zn bonds"
        sites = model.get_sites_cart().as_numpy_array()
        sites[zn] += (4.8, 0.0, 0.0)
        model.set_sites_cart(flex.vec3_double(sites))
        app.clear_edits(mid)  # unrelated edits touch -> force rebuild
        assert zn_pairs() == baseline, \
            f"inferred Zn bonds dropped on displaced rebuild: {zn_pairs()}"
        assert getattr(model, "_pxviewer_restored_bonds", 0) == len(baseline)
    finally:
        app.stop()


def exercise_pairing_and_volume_controls_validate_before_mutation():
    """Registry and volume controls are transactional too: a malformed group id,
    truthy boolean, half-box, bad sphere radius or downsample factor cannot
    become stored state."""
    import numpy as np
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        vid = app._add_volume(
            VolumeData.from_numpy(np.ones((8, 8, 8), dtype=np.float32)), "map")

        for call in (
            lambda: app.group_mmm({}),
            lambda: app.group_mmm(True),
            lambda: app.group_mmm(" "),
            lambda: app.remove_group(None),
            lambda: app.remove_group({}),
            lambda: app.remove_group("group-99"),
            lambda: app.pair_model_with_map(mid, vid, detect_shift="yes"),
            lambda: app.align_paired_model_with_map(mid, vid, detect_shift="yes"),
        ):
            with raises((TypeError, ValueError)):
                call()

        entry = app._volume_entry(vid)
        before = (dict(entry), app._volume_scroll_target,
                  len(app._volumes), app.job_state())
        for call in (
            lambda: app.set_volume_box(vid, [0, 0, 0], None),
            lambda: app.set_volume_box(vid, None, 2.0),
            lambda: app.set_volume_box(vid, [0, 0, float("nan")], 2.0),
            lambda: app.set_volume_box(vid, [0, 0, 0], True),
            lambda: app.set_volume_downsample(vid, 0),
            lambda: app.set_volume_downsample(vid, True),
            lambda: app.set_volume_downsample(vid, 1.5),
            lambda: app.set_volume_downsample(vid, 1, _source="bogus"),
            lambda: app.set_volume_mask(vid, True),
            lambda: app.set_volume_mask(vid, float("nan")),
            lambda: app.set_volume_sphere(vid, "point", radius=True),
            lambda: app.set_volume_sphere(vid, "point", center=[0, 0, "0"]),
            lambda: app.add_map_file(None),
            lambda: app.add_map_file(3),
            lambda: app.add_map_file(""),
            lambda: app.compute_resolution_map(
                vid, "missing-half-1.map", "missing-half-2.map"),
            lambda: app.compute_resolution_map(
                vid, data_path("zn_site.pdb"), data_path("zn_site.pdb"),
                color="no"),
            lambda: app.fetch_and_compute_resolution(color="no"),
            lambda: app.fetch_and_compute_resolution(reuse_existing="yes"),
            lambda: app.fetch_and_compute_resolution(with_model="yes"),
            lambda: app.fetch_and_compute_resolution(pdb_id=3),
            lambda: app.fetch_and_compute_resolution(emdb_number=True),
            lambda: app.fetch_and_compute_resolution(),
            lambda: app.fetch_and_compute_resolution(
                emdb_number="1234", work_dir=data_path("zn_site.pdb")),
            lambda: app.load_volume_demo(None),
            lambda: app.load_volume_demo("nonsense"),
            lambda: app.load_map_model_demo(d_min=0),
            lambda: app.load_map_model_demo(d_min="3"),
            lambda: app.load_xray_demo(d_min=float("nan")),
        ):
            with raises(ValueError):
                call()
        after = dict(entry)
        assert after == before[0]
        assert app._volume_scroll_target == before[1]
        assert len(app._volumes) == before[2]
        assert app.job_state() == before[3]
    finally:
        app.stop()


def exercise_picks_on_a_hidden_model_are_refused():
    """A pick on an invisible model is impossible — the page only reports
    clicks on drawn atoms. Before n01, select_picked_atom on a hidden mid
    activated the invisible object and wrote a selection onto nothing
    drawn."""
    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(sample_structure_path())
        app.load_file(data_path("zn_site.pdb"))
        m1, m2 = app._models[0]["id"], app._models[1]["id"]
        app.set_active_model(m2)
        app.set_model_visible(m1, False)

        assert app.select_picked_atom(m1, 5) is None
        assert app.toggle_picked_residue(m1, 5) is None
        assert app._active_model_id == m2, "the hidden model was activated"
        assert app._scene_selection.get(m1) is None, "a ghost selection was written"

        app.set_model_visible(m1, True)
        assert app.select_picked_atom(m1, 5) is not None
    finally:
        app.stop()


def exercise_saved_view_boundaries_are_transactional():
    """A view is a document, not a loose JSON value: malformed top-level shape,
    object entries, markers or paths fail before the current scene is torn down."""
    import json
    import tempfile
    from pathlib import Path

    from libtbx.test_utils import raises

    from pxviewer import viewstate
    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(data_path("zn_site.pdb")))
        before = ([m["id"] for m in app._models], len(app._volumes),
                  app._active_model_id)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for bundle_data in ("yes", 1, 0, None):
                with raises(ValueError):
                    viewstate.save_view(app, root / "bad", bundle_data=bundle_data)
            for path in (None, 3, True, "", "   ", root,
                         root / "missing" / "view", str(root / "has\0nul"),
                         root / "   "):
                with raises(ValueError):
                    viewstate.save_view(app, path)
            assert not (root / "missing").exists()
            assert not Path("   .pxview.json").exists()

            good = root / "scene"
            doc = viewstate.save_view(app, good, bundle_data=False)
            assert doc["bundle_data"] is False
            good = root / "scene.pxview.json"
            assert good.is_file()

            entry = app._models[0]

            # A settling camera is not serializable: save_view must wait the
            # transition out and write the settled frame — and must fail
            # honestly, not write a mid-lerp radius, when it never settles.
            settled = {"target": [0, 0, 0], "position": [0, 0, 10],
                       "up": [0, 1, 0], "radius": 12.0, "fov": 0.6,
                       "transitioning": False}
            class SettleControl:
                def __init__(self, calls):
                    self.calls = calls
                def camera_state(self):
                    if self.calls:
                        call = self.calls.pop(0)
                        return call
                    return dict(settled)
                def background_color(self):
                    return None
            app._control_session = lambda: SettleControl(
                [dict(settled, transitioning=True, radius=0.0),
                 dict(settled, transitioning=True)])
            try:
                waited = viewstate.save_view(
                    app, root / "settled", bundle_data=False)
                assert waited["camera"]["radius"] == 12.0
                assert waited["camera"]["transitioning"] is False
            finally:
                app._control_session = lambda: None

            class StuckControl:
                def camera_state(self):
                    return dict(settled, transitioning=True, radius=0.0)
                def background_color(self):
                    return None
            app._control_session = lambda: StuckControl()
            real_settle = viewstate._CAMERA_SETTLE_S
            viewstate._CAMERA_SETTLE_S = 0.15
            try:
                with raises(ValueError):
                    viewstate.save_view(
                        app, root / "stuck", bundle_data=False)
                assert not (root / "stuck.pxview.json").exists()
            finally:
                viewstate._CAMERA_SETTLE_S = real_settle
                app._control_session = lambda: None

            saved_id = entry["id"]
            try:
                entry["id"] = "model-../escape"
                with raises(ValueError):
                    viewstate.save_view(app, root / "unsafe")
                assert not (root / "unsafe.pxview.json").exists()
                assert not (root / "unsafe.pxview.data").exists()
            finally:
                entry["id"] = saved_id

            session = entry["session"]
            saved_attribute = entry.get("attribute")
            saved_registered = dict(session._attributes)
            try:
                import numpy as np
                values = np.arange(session._n_atoms, dtype=float)
                session.set_attribute("bfactor", values)
                entry["attribute"] = {
                    "name": "bfactor", "values": values,
                    "domain": (0.0, float(session._n_atoms)),
                    "default_domain": (0.0, float(session._n_atoms)),
                    "palette": "turbo",
                }
                reference = viewstate.save_view(
                    app, root / "attribute", bundle_data=False)
                assert reference["objects"][0]["data"] is not None
            finally:
                entry["attribute"] = saved_attribute
                session._attributes.clear()
                session._attributes.update(saved_registered)

            bundled = viewstate.save_view(app, root / "existing")
            bundled_path = root / "existing.pxview.json"
            bundled_dir = root / "existing.pxview.data"
            bundled_text = bundled_path.read_text()
            bundled_files = {p.name: p.read_bytes()
                             for p in bundled_dir.iterdir()}
            assert Path(bundled["objects"][0]["data"]).name in bundled_files

            class FailingMap:
                def write_map(self, *args, **kwargs):
                    raise OSError("writer failed")

            fake_volume = {
                "id": "volume-x", "name": "failing", "source": None,
                "data": FailingMap(), "visible": True, "group": None,
                "clip": (0.0, 1.0), "sphere": dict(app._SPHERE_OFF),
                "position": None, "localres_downsample": 1,
            }
            app._volumes.append(fake_volume)
            try:
                with raises(OSError):
                    viewstate.save_view(app, root / "existing")
                assert bundled_path.read_text() == bundled_text
                assert {p.name: p.read_bytes()
                        for p in bundled_dir.iterdir()} == bundled_files
            finally:
                app._volumes.remove(fake_volume)

            reference = viewstate.save_view(
                app, root / "existing", bundle_data=False)
            assert reference["objects"][0]["data"] is None
            assert not bundled_dir.exists(), "reference save kept stale bundle data"

            def write_doc(name, value):
                target = root / name
                target.write_text(json.dumps(value))
                return target

            malformed = [
                None, [], "oops", {"format": "other", "version": 1, "objects": []},
                {"format": "pxviewer-view", "version": "1", "objects": []},
                {"format": "pxviewer-view", "version": 1, "objects": "oops"},
                {"format": "pxviewer-view", "version": 1, "objects": {"id": "m"}},
                {"format": "pxviewer-view", "version": 1, "objects": ["oops"]},
                {"format": "pxviewer-view", "version": 1,
                 "objects": [{"id": "m"}]},
                {"format": "pxviewer-view", "version": 1,
                 "objects": [{"id": "m", "kind": "model", "data": "../x.cif"}]},
                {"format": "pxviewer-view", "version": 1, "objects": [],
                 "markers": ["oops"]},
                {"format": "pxviewer-view", "version": 1, "objects": [],
                 "active": 3},
                {"format": "pxviewer-view", "version": 1, "objects": [],
                 "camera": {"target": [0, 0, 0], "position": [0, 0, 10],
                            "up": [0, 1, 0], "radius": 10, "fov": 30}},
                {"format": "pxviewer-view", "version": 1,
                 "objects": [{"kind": "model", "id": "m", "name": "m",
                              "source": {"kind": "file", "path": "missing.pdb"},
                              "edits": [{"kind": "bond", "summary": "bond"}]}]},
                {"format": "pxviewer-view", "version": 1,
                 "objects": [{"kind": "model", "id": "m", "name": "m",
                              "source": {"kind": "file", "path": "missing.pdb"}},
                             {"kind": "model", "id": "m", "name": "m2",
                              "source": {"kind": "file", "path": "missing2.pdb"}}]},
            ]
            for i, value in enumerate(malformed):
                with raises(ValueError):
                    viewstate.load_view(app, write_doc(f"bad-{i}.json", value))
                state = ([m["id"] for m in app._models], len(app._volumes),
                         app._active_model_id)
                assert state == before

            missing_active = json.loads(json.dumps(reference))
            missing_active["objects"][0]["source"]["path"] = str(
                root / "missing-model.cif")
            missing_active["objects"][0]["source"].pop("size", None)
            missing_active["objects"][0]["source"].pop("mtime", None)
            with raises(ValueError):
                viewstate.load_view(
                    app, write_doc("missing-active.json", missing_active))
            assert ([m["id"] for m in app._models], len(app._volumes),
                    app._active_model_id) == before

            snapped = json.loads(json.dumps(reference))
            snapped["markers"] = [{
                "id": "marker-1", "name": "Ligand marker 1",
                "position": [0.0, 0.0, 0.0],
                "atom": app._models[0]["session"]._n_atoms,
                "visible": True}]
            with raises(ValueError):
                viewstate.load_view(app, write_doc("bad-marker.json", snapped))
            assert ([m["id"] for m in app._models], len(app._volumes),
                    app._active_model_id) == before

            for path in (None, 3, True, "", root, root / "missing.json",
                         str(root / "has\0nul")):
                with raises(ValueError):
                    viewstate.load_view(app, path)
            assert ([m["id"] for m in app._models], len(app._volumes),
                    app._active_model_id) == before

            # Restraint edits are scene semantics too: the summary alone would
            # restore moved coordinates but lose the restraint a later minimize
            # needs. The PHIL scope must round-trip with the bundled model.
            mid = app._models[0]["id"]
            atoms = app._models[0]["session"].model.get_hierarchy().atoms()
            zn = next(i for i, atom in enumerate(atoms)
                      if atom.element.strip() == "ZN")
            import numpy as np
            zz = np.asarray(atoms[zn].xyz)
            donor = min(
                (i for i, atom in enumerate(atoms)
                 if atom.element.strip() in ("N", "O", "S") and i != zn),
                key=lambda i: float(np.linalg.norm(
                    np.asarray(atoms[i].xyz) - zz)))
            app.add_edit_from_selection(mid, "bond", atoms=[zn, donor])
            summaries = app.model_edits(mid)
            assert len(summaries) == 1
            edited = viewstate.save_view(app, root / "edited")
            assert edited["objects"][0]["edits_phil"]
            id_map = viewstate.load_view(app, root / "edited.pxview.json")
            assert app.model_edits(id_map[mid]) == summaries
    finally:
        app.stop()


def exercise_job_and_demo_calls_validate_before_starting_work():
    """A malformed job or demo request cannot stop an existing demo, enter busy
    state, enqueue GUI work, or add an error record."""
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore

    app = AppCore(port=0)
    try:
        jobs = app.job_state()
        objects = (len(app._models), len(app._volumes), len(app._reflections))
        for call in (
            lambda: app.run_background(None, name="x", label="x"),
            lambda: app.run_background(lambda: None, name="", label="x"),
            lambda: app.run_background(lambda: None, name="x", label=None),
            lambda: app.invoke_on_gui(3),
            lambda: app.stop_perf_capture(3),
            lambda: app.load_model_demo(None),
            lambda: app.load_model_demo("wave", fps=0),
            lambda: app.load_model_demo("wave", fps=float("nan")),
            lambda: app.load_ligand_fitting_demo(d_min=0),
            lambda: app.load_ligand_fitting_demo(d_min="2"),
            lambda: app.load_real_space_refinement_demo(d_min=float("inf")),
            lambda: app.load_real_space_refinement_demo(shake=-1),
            lambda: app.fetch_map_model_pair(pdb_id=None),
            lambda: app.fetch_map_model_pair(pdb_id=""),
            lambda: app.fetch_map_model_pair(pdb_id="0ubq"),
            lambda: app.fetch_map_model_pair(pdb_id="1ubq", emdb_number=3),
            lambda: app.fetch_map_model_pair(pdb_id="1ubq", emdb_number="bad id"),
            lambda: app.fetch_map_model_pair(
                pdb_id="1ubq", displace=("resseq 1", [0, 0, float("nan")])),
            lambda: app.fetch_map_model_pair(
                pdb_id="1ubq", displace=("resseq 1", [0, 0])),
            lambda: app.fetch_map_model_pair(pdb_id="1ubq", map_opacity="half"),
            lambda: app.fetch_map_model_pair(pdb_id="1ubq", map_color="not a color"),
            lambda: app.fetch_map_model_pair(pdb_id="1ubq", reuse_existing="yes"),
        ):
            with raises(ValueError):
                call()
        assert app.job_state() == jobs
        assert (len(app._models), len(app._volumes),
                len(app._reflections)) == objects
    finally:
        app.stop()


def exercise_ligand_calls_validate_before_starting_work():
    """Marker, code, SMILES, fit and trial arguments all preflight: a bad
    ligand request cannot leave a background job or consume the marker."""
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        marker = app.place_marker([0.0, 0.0, 0.0])
        before = (len(app._markers), app.job_state())
        calls = (
            lambda: app.fit_ligand_at_marker(None, "GOL"),
            lambda: app.fit_ligand_at_marker(marker, None),
            lambda: app.fit_ligand_at_marker(marker, 3),
            lambda: app.fit_ligand_at_marker(marker, ""),
            lambda: app.fit_ligand_at_marker(marker, "bad code"),
            lambda: app.fit_ligand_at_marker(marker, "NOTACODE"),
            lambda: app.fit_ligand_at_marker(marker, "GOL", fit="yes"),
            lambda: app.fit_ligand_at_marker(marker, "GOL", trials=None),
            lambda: app.fit_ligand_at_marker(marker, "GOL", trials=True),
            lambda: app.fit_ligand_at_marker(marker, "GOL", trials=0),
            lambda: app.fit_ligand_at_marker(marker, "GOL", trials=1.5),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, None, "LIG"),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, 3, "LIG"),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, "", "LIG"),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, "not a smiles", "LIG"),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, "CCO", "TOOLONG"),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, "CCO", 3),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, "CCO", "LIG", fit=1),
            lambda: app.fit_ligand_from_smiles_at_marker(
                marker, "CCO", "LIG", trials="20"),
            lambda: app._place_ligand(marker, "GOL", None),
            lambda: app._place_ligand(marker, "GOL", lambda p, cs: None,
                                      trials=False),
        )
        for call in calls:
            with raises(ValueError):
                call()
        assert (len(app._markers), app.job_state()) == before

        mid = app._models[0]["id"]
        for call in (
            lambda: app.generate_ligand_restraints(mid, codes="GOL"),
            lambda: app.generate_ligand_restraints(mid, codes=[]),
            lambda: app.generate_ligand_restraints(mid, codes=[None]),
            lambda: app.generate_ligand_restraints(mid, codes=["bad code"]),
        ):
            with raises(ValueError):
                call()
        assert app.job_state() == before[1]
    finally:
        app.stop()


def exercise_load_and_remove_calls_validate_their_objects_first():
    """``None`` is not a remove-all, and a path collection is not a string,
    integer or coercion-by-``str`` bag. Every member is checked before cctbx
    or the scene sees the call."""
    import tempfile
    from pathlib import Path

    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        sample = str(sample_structure_path())
        app.load_file(sample)
        before = (len(app._models), len(app._volumes), len(app._reflections),
                  app._active_model_id, app.job_state())
        with tempfile.TemporaryDirectory() as work:
            bad_loads = [
                lambda: app.load_file(None), lambda: app.load_file(3),
                lambda: app.load_file(True), lambda: app.load_file(""),
                lambda: app.load_file(str(Path(work) / "missing.pdb")),
                lambda: app.load_file(work),
                lambda: app.load_file("has\0nul.pdb"),
                lambda: app.load_files(None), lambda: app.load_files(3),
                lambda: app.load_files(True), lambda: app.load_files(sample),
                lambda: app.load_files([]),
                lambda: app.load_files([None]),
                lambda: app.load_files([sample, None]),
                lambda: app.load_files([sample, str(Path(work) / "missing.pdb")]),
            ]
            for call in bad_loads:
                with raises(ValueError):
                    call()
        for call in (
            lambda: app.remove_model(None), lambda: app.remove_volume(None),
            lambda: app.remove_reflections(None), lambda: app.session_for(3),
            lambda: app.session_for(True), lambda: app.session_for(""),
            lambda: app.session_for(" "),
        ):
            with raises(ValueError):
                call()
        state = (len(app._models), len(app._volumes), len(app._reflections),
                 app._active_model_id, app.job_state())
        assert state == before
        assert app.session_for("model-99") is None
    finally:
        app.stop()


def exercise_failed_group_load_rolls_back_new_objects():
    """A multi-file open is a transaction: when a later member cannot parse,
    the model or maps that did parse cannot remain half-loaded."""
    import tempfile
    from pathlib import Path

    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        baseline = (app._object_ids(), dict(app._groups), app._active_model_id)
        with tempfile.TemporaryDirectory() as work:
            bad = Path(work) / "bad.mtz"
            bad.write_text("not a reflection file")
            with raises(Exception):
                app.load_files([str(sample_structure_path()), str(bad)])
        assert app._object_ids() == baseline[0]
        assert dict(app._groups) == baseline[1]
        assert app._active_model_id == baseline[2]
    finally:
        app.stop()


def exercise_failed_scene_publication_rolls_back_objects():
    """A failed derived map or demo write must remove every object the load
    already registered — including its group and active-model change."""
    import tempfile
    from pathlib import Path

    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.cctbx_io import read_model
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        baseline = (app._object_ids(), dict(app._groups), app._active_model_id)
        write_map = app._write_display_map

        def fail_write(vid, data):
            raise RuntimeError("map write failed")

        try:
            app._write_display_map = fail_write
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "refine_maps.mtz"
                f_calc = read_model(str(sample_structure_path())) \
                    .get_xray_structure().structure_factors(d_min=3.0).f_calc()
                dataset = f_calc.as_mtz_dataset(column_root_label="2FOFCWT")
                dataset.mtz_object().write(str(path))
                with raises(RuntimeError):
                    app.load_files([str(sample_structure_path()), str(path)])
            assert app._object_ids() == baseline[0]
            assert dict(app._groups) == baseline[1]
            assert app._active_model_id == baseline[2]

            with raises(RuntimeError):
                app.load_map_model_demo()
            assert app._object_ids() == baseline[0]
            assert dict(app._groups) == baseline[1]
            assert app._active_model_id == baseline[2]
        finally:
            app._write_display_map = write_map

        calls = []

        def fail_second_write(vid, data):
            calls.append(vid)
            if len(calls) == 2:
                raise RuntimeError("second map write failed")
            return write_map(vid, data)

        try:
            app._write_display_map = fail_second_write
            with raises(RuntimeError):
                app.load_volume_demo("multi_volume")
            assert app._object_ids() == baseline[0]
            assert dict(app._groups) == baseline[1]
            assert app._active_model_id == baseline[2]
        finally:
            app._write_display_map = write_map
    finally:
        app.stop()


def exercise_failed_resolution_replacement_keeps_existing_pin():
    """A malformed or unwriteable replacement cannot remove the resolution
    map a full map still points at."""
    import numpy as np
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    app = AppCore(port=0)
    try:
        app._webapp.start()
        full = VolumeData.from_numpy(np.ones((4, 4, 4)), name="full")
        full_vid = app._add_volume(full, "full")
        app._pin_resolution_map(
            full_vid, VolumeData.from_numpy(np.ones((4, 4, 4)), name="res"),
            color=False)
        entry = app._volume_entry(full_vid)
        old_vid = entry["resolution_map"]
        baseline = (app._object_ids(), dict(app._groups), old_vid)

        with raises(ValueError):
            app._pin_resolution_map(full_vid, object(), color=False)
        assert app._volume_entry(full_vid)["resolution_map"] == old_vid
        assert app._volume_entry(old_vid) is not None

        write_map = app._write_display_map

        def fail_write(vid, data):
            raise RuntimeError("replacement write failed")

        try:
            app._write_display_map = fail_write
            with raises(RuntimeError):
                app._pin_resolution_map(
                    full_vid,
                    VolumeData.from_numpy(np.ones((4, 4, 4)), name="new-res"),
                    color=False)
        finally:
            app._write_display_map = write_map
        assert app._object_ids() == baseline[0]
        assert dict(app._groups) == baseline[1]
        assert app._volume_entry(full_vid)["resolution_map"] == baseline[2]
        assert app._volume_entry(old_vid) is not None
    finally:
        app.stop()


def exercise_failed_pairing_restores_origin_and_registry_state():
    """A map_model_manager failure is not allowed to consume a map's external
    origin, its grid origin, a saved hint, or either object's group state."""
    import numpy as np
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path
    from pxviewer.volume_io import VolumeData

    class BadMap:
        origin_shift_grid_units = (1, 2, 3)
        external_origin = (1.0, 2.0, 3.0)
        def map_data(self):
            return None
        def crystal_symmetry(self):
            return None

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        volume = VolumeData.from_numpy(np.ones((8, 8, 8)), name="bad-map")
        vid = app._add_volume(volume, "bad-map")
        fake = BadMap()
        app._volume_entry(vid)["data"].map_manager = fake
        app._volume_entry(vid)["external_origin_hint"] = (1.0, 2.0, 3.0)
        sites_before = np.asarray(
            app._model_entry(mid)["session"].model.get_sites_cart().as_numpy_array())
        state_before = (dict(app._model_entry(mid)), dict(app._volume_entry(vid)),
                        dict(app._groups))
        with raises(ValueError):
            app.pair_model_with_map(mid, vid)
        assert fake.origin_shift_grid_units == (1, 2, 3)
        assert fake.external_origin == (1.0, 2.0, 3.0)
        assert app._model_entry(mid) == state_before[0]
        assert app._volume_entry(vid) == state_before[1]
        assert app._groups == state_before[2]
        np.testing.assert_allclose(
            app._model_entry(mid)["session"].model.get_sites_cart().as_numpy_array(),
            sites_before)
    finally:
        app.stop()


def exercise_worker_results_publish_transactionally():
    """Worker results are not trusted just because they computed: a callback
    that fails must roll back and still release its waiter, and a result that
    lands after its object was unloaded must be dropped, not published."""
    import numpy as np
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.cctbx_io import read_model
    from pxviewer.loader import sample_structure_path
    from pxviewer.volume_io import VolumeData
    import pxviewer.volume_io as volume_io
    import pxviewer.reflections as reflections_mod

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        baseline = app._object_ids()
        run_background = app.run_background
        # Run workers inline: the bridge then dispatches run_on_main directly,
        # so the test sees exactly what the GUI-thread callback does.
        app.run_background = lambda work, name, label: work()
        try:
            class _Analysis:
                def __init__(self, model):
                    self._model = model
                def hydrogenated(self):
                    return self._model
                def probe_dots_split(self):
                    return ([], [])

            model = app._model_entry(mid)["session"].model
            add_model = app._add_model

            def fail_add(*args, **kwargs):
                raise RuntimeError("model add failed")

            # A GUI-side failure inside the hydrogenated add must reach the
            # waiting worker (raise, not hang on ready.wait()) and must not
            # hide or deactivate the source model.
            try:
                app._add_model = fail_add
                with raises(RuntimeError):
                    app._clashes_work("x", mid, _Analysis(model))
            finally:
                app._add_model = add_model
            assert app._object_ids() == baseline
            assert app._model_entry(mid)["visible"] is True
            assert app._active_model_id == mid

            # A source model unloaded while reduce2 ran means drop the result —
            # no orphan "+ H" sibling may be registered.
            class _UnloadingAnalysis(_Analysis):
                def hydrogenated(self):
                    app.remove_model(mid)
                    return self._model

            app._clashes_work("x", mid, _UnloadingAnalysis(model))
            assert all("+ H" not in m["name"] for m in app._models)
            app.load_file(str(sample_structure_path()))
            mid = app._models[-1]["id"]
            baseline = app._object_ids()

            # A ligand add that fails must not consume the marker or leave a
            # partial model — and the failure is recorded, not swallowed by the
            # signal slot (PySide drops slot exceptions; job_state reports them).
            marker = app.place_marker([0.0, 0.0, 0.0])
            markers_before = [m["id"] for m in app._markers]
            errors_before = len(app.job_state()["errors"])

            def builder(position, cs):
                return read_model(str(sample_structure_path()))

            try:
                app._add_model = fail_add
                app._place_ligand(marker, "GOL", builder, fit=False)
            finally:
                app._add_model = add_model
            errors = app.job_state()["errors"]
            assert len(errors) == errors_before + 1
            assert errors[-1]["name"] == "pxviewer-ligand"
            assert "model add failed" in errors[-1]["error"]
            assert [m["id"] for m in app._markers] == markers_before
            assert app._object_ids() == baseline

            # A marker removed while the ligand built means the request is gone:
            # no model may appear for a marker that no longer exists.
            stale_marker = app.place_marker([1.0, 1.0, 1.0])

            def unload_builder(position, cs):
                app.remove_marker(stale_marker)
                return read_model(str(sample_structure_path()))

            app._place_ligand(stale_marker, "GOL", unload_builder, fit=False)
            assert app._object_ids() == baseline
            assert all(m["id"] != stale_marker for m in app._markers)
            app.clear_markers()

            # A real-space difference whose model/map pair vanished while it
            # computed must not publish a volume into a dead group.
            volume = VolumeData.from_numpy(np.ones((8, 8, 8)), name="map")
            vid = app._add_volume(volume, "map")
            app.pair_model_with_map(mid, vid)

            real_rsd = volume_io.real_space_difference_map

            def stale_rsd(data, model, d_min=3.0):
                app.remove_model(mid)
                return data

            try:
                volume_io.real_space_difference_map = stale_rsd
                app.compute_real_space_difference(mid)
            finally:
                volume_io.real_space_difference_map = real_rsd
            assert [v["id"] for v in app._volumes] == [vid]

            app.load_file(str(sample_structure_path()))
            mid = app._models[-1]["id"]
            app.pair_model_with_map(mid, vid)
            baseline = app._object_ids()

            add_volume = app._add_volume
            errors_before = len(app.job_state()["errors"])
            try:
                app._add_volume = fail_add
                real_rsd = volume_io.real_space_difference_map

                def fail_rsd(data, model, d_min=3.0):
                    return data

                volume_io.real_space_difference_map = fail_rsd
                app.compute_real_space_difference(mid)
            finally:
                app._add_volume = add_volume
                volume_io.real_space_difference_map = real_rsd
            errors = app.job_state()["errors"]
            assert len(errors) == errors_before + 1
            assert errors[-1]["name"] == "pxviewer-rs-difference"
            assert app._object_ids() == baseline

            # A re-phased refresh that loses its objects mid-flight — or fails
            # partway through staging — cannot leave half-written display maps
            # or half-updated registries.
            class _Reflections:
                path = "fake.mtz"
                has_map_coefficients = False
                labels = ()

                def summary(self):
                    return "fake reflections"

            ventry = app._volume_entry(vid)
            ventry["data"].map_id = "2mFo-DFc"
            data_before = ventry["data"]
            rid = app._add_reflections(_Reflections(), "fake")
            rentry = app._reflection_entry(rid)
            rentry["group"] = ventry["group"]
            rentry["r_work"] = 0.2
            rentry["r_free"] = 0.25
            live = app._webapp.volume_dir / "vols" / f"{vid}.map"
            live_bytes = live.read_bytes()
            real_phased = reflections_mod.phased_maps
            fresh_mm = ventry["data"].map_manager

            def stale_phased(model, path, **kwargs):
                app.remove_reflections(rid)
                return {"maps": {"2mFo-DFc": fresh_mm},
                        "r_work": 0.3, "r_free": 0.3}

            try:
                reflections_mod.phased_maps = stale_phased
                app.update_maps(rid)
            finally:
                reflections_mod.phased_maps = real_phased
            assert live.read_bytes() == live_bytes
            assert not (live.parent / f"{vid}.map.next").exists()
            assert app._volume_entry(vid)["data"] is data_before

            rid = app._add_reflections(_Reflections(), "fake2")
            rentry = app._reflection_entry(rid)
            rentry["group"] = ventry["group"]
            rentry["r_work"] = 0.2
            rentry["r_free"] = 0.25

            def fake_phased(model, path, **kwargs):
                return {"maps": {"2mFo-DFc": fresh_mm},
                        "r_work": 0.3, "r_free": 0.3}

            real_write = VolumeData.write_map

            def fail_write_map(self, path, **kwargs):
                raise RuntimeError("stage write failed")

            errors_before = len(app.job_state()["errors"])
            try:
                reflections_mod.phased_maps = fake_phased
                VolumeData.write_map = fail_write_map
                app.update_maps(rid)
            finally:
                reflections_mod.phased_maps = real_phased
                VolumeData.write_map = real_write
            errors = app.job_state()["errors"]
            assert len(errors) == errors_before + 1
            assert errors[-1]["name"] == "pxviewer-rephasing"
            assert live.read_bytes() == live_bytes
            assert not (live.parent / f"{vid}.map.next").exists()
            assert not (live.parent / f"{vid}.map.prev").exists()
            assert rentry["r_work"] == 0.2 and rentry["r_free"] == 0.25
            assert app._volume_entry(vid)["data"] is data_before

            # A successful refresh updates the R-values and leaves no staging
            # files behind.
            try:
                reflections_mod.phased_maps = fake_phased
                app.update_maps(rid)
            finally:
                reflections_mod.phased_maps = real_phased
            assert rentry["r_work"] == 0.3 and rentry["r_free"] == 0.3
            assert not (live.parent / f"{vid}.map.next").exists()
            assert not (live.parent / f"{vid}.map.prev").exists()
        finally:
            app.run_background = run_background

        # Worker results are validated before they can touch model state, and a
        # failed multi-field update restores the entry it started mutating.
        entry = app._model_entry(mid)
        with raises(ValueError):
            app._per_atom_values(np.zeros((3, 3)), entry, "score")
        with raises(ValueError):
            app._per_atom_values("bad", entry, "score")
        with raises(ValueError):
            app._per_atom_values(np.zeros(2), entry, "score")
        old_attribute = entry.get("attribute")

        def fail_rep(e):
            raise RuntimeError("rep failed")

        rep = app._apply_model_rep
        try:
            app._apply_model_rep = fail_rep
            try:
                with app._model_fields_transaction(entry, ("attribute",)):
                    entry["attribute"] = {"name": "x"}
                    raise RuntimeError("late failure")
            except RuntimeError:
                pass
        finally:
            app._apply_model_rep = rep
        assert entry.get("attribute") == old_attribute
    finally:
        app.stop()


def exercise_hotspot_field_swaps_are_transactional():
    """The hotspot/concern field lifecycle cannot strand a model: a failed
    import keeps the prior field state, a failed metric switch keeps the old
    metric, a failed contour add leaves the old field standing, and a failed
    threshold write leaves the stored knee matching the drawn field."""
    import numpy as np
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore, _HOTSPOT_COLOR
    from pxviewer.loader import sample_structure_path
    import pxviewer.concern as concern_mod

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)
        n_atoms = len(entry["session"].model.get_sites_cart())

        class _Result:
            def __init__(self, values):
                self.values = values
                self.components = {"clash": np.zeros(n_atoms)}

        result = _Result(np.ones(n_atoms))
        entry["hotspots"] = result
        entry["color"] = _HOTSPOT_COLOR
        old_attribute = dict(entry.get("attribute") or {})
        entry["attribute"] = dict(old_attribute)
        app._hotspot_knee = 0.1

        # A metric switch whose recolor fails restores the metric and the
        # attribute it had started rewriting.
        rep = app._apply_model_rep

        def fail_rep(e):
            raise RuntimeError("rep failed")

        try:
            app._apply_model_rep = fail_rep
            with raises(RuntimeError):
                app.set_hotspot_field_metric("clash", mid)
        finally:
            app._apply_model_rep = rep
        assert entry.get("hotspot_metric") is None
        assert entry.get("attribute") == old_attribute

        # A contour whose opacity step fails rolls the new volume back and
        # leaves the old field registered and pointed at.
        from pxviewer.volume_io import VolumeData

        old_field = app._add_volume(
            VolumeData.from_numpy(np.ones((8, 8, 8)), name="old field"),
            "old field")
        entry["hotspot_volume"] = old_field
        opacity = app.set_volume_opacity

        def fail_opacity(vid, o):
            raise RuntimeError("opacity failed")

        baseline = app._object_ids()
        try:
            app.set_volume_opacity = fail_opacity
            with raises(RuntimeError):
                app.show_hotspot_field(mid, on=True, style="contour")
        finally:
            app.set_volume_opacity = opacity
        assert entry["hotspot_volume"] == old_field
        assert app._volume_entry(old_field) is not None
        assert app._object_ids() == baseline

        # A cloud payload that cannot be built leaves the drawn cloud flagged —
        # the failure happens before any teardown.
        entry.pop("hotspot_volume", None)
        entry["hotspot_cloud"] = True
        import pxviewer.hotspots as hotspots_mod

        real_encode = hotspots_mod.encode_severity_box

        def fail_encode(*args, **kwargs):
            raise RuntimeError("encode failed")

        try:
            hotspots_mod.encode_severity_box = fail_encode
            with raises(RuntimeError):
                app.show_hotspot_field(mid, on=True, style="cloud")
        finally:
            hotspots_mod.encode_severity_box = real_encode
        assert entry["hotspot_cloud"] is True

        # A threshold write whose contour update fails restores the knee.
        entry.pop("hotspot_cloud", None)
        vid = entry.get("hotspot_volume")
        if vid is None:
            vid = app._add_volume(
                VolumeData.from_numpy(np.ones((8, 8, 8)), name="field"),
                "field")
            entry["hotspot_volume"] = vid
        app._hotspot_knee = 0.3
        iso = app.set_volume_iso

        def fail_iso(v, level):
            raise RuntimeError("iso failed")

        try:
            app.set_volume_iso = fail_iso
            with raises(RuntimeError):
                app.set_hotspot_threshold(mid, 0.6)
        finally:
            app.set_volume_iso = iso
        assert app._hotspot_knee == 0.3

        # An import whose draw fails restores the computed score it superseded
        # and the knee it moved — the entry must not claim the new field.
        class _ConcernMap:
            pixel_sizes = (1.0, 1.0, 1.0)
            origin = (0, 0, 0)
            map_manager = None

        class _Field:
            values = np.full((4, 4, 4), 0.9)
            concern = _ConcernMap()

        class _Source:
            name = "fake_hotspots.json"

        class _Import:
            fields = {"combined": _Field()}
            anchors = {"yellow": 0.5, "orange": 0.7, "red": 0.9}
            source = _Source()
            omitted_metrics = []
            omission_reason = ""

            @property
            def primary(self):
                return "combined"

        real_read = concern_mod.read_fields
        add_volume = app._add_volume

        def fail_add_volume(*args, **kwargs):
            raise RuntimeError("volume add failed")

        try:
            concern_mod.read_fields = lambda path, cls: _Import()
            app._add_volume = fail_add_volume
            with raises(RuntimeError):
                app.open_hotspot_volume("fake_hotspots.json", mid,
                                        style="contour")
        finally:
            concern_mod.read_fields = real_read
            app._add_volume = add_volume
        assert entry["hotspots"] is result
        assert entry.get("concern") is None
        assert entry.get("concern_metric") is None
        assert entry["hotspot_volume"] == vid
        assert app._hotspot_knee == 0.3

        # A metric switch on an imported field whose redraw fails keeps the
        # metric the field still shows.
        entry["concern"] = _Import()
        entry["concern_metric"] = "combined"
        show = app.show_hotspot_field

        def fail_show(*args, **kwargs):
            raise RuntimeError("redraw failed")

        try:
            app.show_hotspot_field = fail_show
            with raises(RuntimeError):
                app.set_hotspot_field_metric("combined", mid)
        finally:
            app.show_hotspot_field = show
        assert entry["concern_metric"] == "combined"
        entry.pop("concern", None)
        entry.pop("concern_metric", None)
    finally:
        app.stop()


def exercise_deferred_gui_callbacks_report_failures():
    """Fire-and-forget main-thread callbacks have no worker still waiting on
    them: a failure must land in job_state, not vanish into a signal slot
    PySide swallowed."""
    import numpy as np

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path
    from pxviewer.volume_io import VolumeData
    import pxviewer.volume_io as volume_io

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)
        errors_before = len(app.job_state()["errors"])

        def boom():
            raise RuntimeError("callback exploded")

        app._guarded_gui_call("pxviewer-test", "Testing", boom)()
        errors = app.job_state()["errors"]
        assert len(errors) == errors_before + 1
        assert errors[-1]["name"] == "pxviewer-test"
        assert "callback exploded" in errors[-1]["error"]

        # A real deferred site: the controls notification after atoms moved.
        moved = app._controls._coordinates_moved

        def fail_moved(m):
            raise RuntimeError("controls failed")

        try:
            app._controls._coordinates_moved = fail_moved
            app._invalidate_model_state(entry)
        finally:
            app._controls._coordinates_moved = moved
        errors = app.job_state()["errors"]
        assert len(errors) == errors_before + 2
        assert errors[-1]["name"] == "pxviewer-controls"

        # The localres publication path: a pin that fails on the main thread
        # records on the job rather than reporting success over a missing map.
        vid = app._add_volume(
            VolumeData.from_numpy(np.ones((8, 8, 8)), name="full"), "full")
        live = app._webapp.volume_dir / "vols" / f"{vid}.map"
        run_background = app.run_background
        pin = app._pin_resolution_map
        real_localres = volume_io.local_resolution_from_half_maps

        def fail_pin(*args, **kwargs):
            raise RuntimeError("pin failed")

        errors_before = len(app.job_state()["errors"])
        try:
            app.run_background = lambda work, name, label: work()
            volume_io.local_resolution_from_half_maps = (
                lambda h1, h2, full, d_min=None:
                VolumeData.from_numpy(np.ones((4, 4, 4)), name="res"))
            app._pin_resolution_map = fail_pin
            app.compute_resolution_map(vid, str(live), str(live))
        finally:
            app.run_background = run_background
            volume_io.local_resolution_from_half_maps = real_localres
            app._pin_resolution_map = pin
        errors = app.job_state()["errors"]
        assert len(errors) == errors_before + 1
        assert errors[-1]["name"] == "pxviewer-localres"
        assert "pin failed" in errors[-1]["error"]
        assert app._volume_entry(vid).get("resolution_map") is None

        # A callback that lands after teardown is dropped, not run against dead
        # sessions — and not reported, since shutdown is not a failure.
        ran = []
        app._stopped = True
        try:
            app._guarded_gui_call("pxviewer-test", "Testing",
                                  lambda: ran.append(1))()
        finally:
            app._stopped = False
        assert not ran
        assert len(app.job_state()["errors"]) == errors_before + 1
    finally:
        app.stop()


def exercise_rep_and_visibility_writes_are_transactional():
    """Every ``_apply_model_rep`` caller mutates entry fields first; when the
    apply fails the entry must still describe the rep that is actually drawn —
    the Loaded tree and saved views read those fields."""
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)
        rep = app._apply_model_rep

        def fail_rep(e):
            raise RuntimeError("rep apply failed")

        try:
            app._apply_model_rep = fail_rep

            # Rep switch: rep/reps/context_on all roll back together.
            entry["rep"] = "cartoon"
            entry["reps"] = ["cartoon"]
            entry["context_on"] = [0, 1]
            with raises(RuntimeError):
                app.set_model_representation(mid, "ball-and-stick")
            assert entry["rep"] == "cartoon"
            assert entry["reps"] == ["cartoon"]
            assert entry["context_on"] == [0, 1]

            # ensure_atoms_shown flips cartoon -> ball-and-stick; a failed
            # apply must leave the cartoon claim in place.
            with raises(RuntimeError):
                app.ensure_atoms_shown(mid)
            assert entry["rep"] == "cartoon"

            # Conformer switch: the claim tracks the drawn atoms.
            entry["conformers"] = ["A", "B"]   # cache, so no altloc data needed
            with raises(RuntimeError):
                app.set_model_conformer(mid, "A")
            assert entry.get("conformer") is None

            # Type hiding: the in-place set mutation is replaced by a
            # copy-assign, or the transaction's snapshot restores nothing.
            label = list(app._type_groups(entry))[0]
            before = set(entry.get("hidden_types") or set())
            with raises(RuntimeError):
                app.set_model_type_hidden(mid, label, True)
            assert set(entry.get("hidden_types") or set()) == before

            # Plain color: color + dropped attribute restore together.
            entry["attribute"] = {"name": "bfactor", "domain": (0.0, 1.0),
                                  "default_domain": (0.0, 1.0)}
            with raises(RuntimeError):
                app.set_model_color(mid, "white")
            assert entry.get("color") is None
            assert entry["attribute"]["name"] == "bfactor"

            # Value-domain writes copy the attribute dict — an in-place
            # mutation would have already corrupted the snapshot.
            with raises(RuntimeError):
                app.set_model_value_domain(mid, 1.0, 5.0)
            assert entry["attribute"]["domain"] == (0.0, 1.0)

            # The selection-context rep: context_on rolls back too.
            with raises(RuntimeError):
                app._set_context_rep(entry, [0])
            assert entry.get("context_on") == [0, 1]
        finally:
            app._apply_model_rep = rep
    finally:
        app.stop()


def exercise_volume_commands_roll_back_on_push_failure():
    """Every live volume/model appearance command writes its entry field and then
    pushes to a session. When the push fails the field must still describe what
    is drawn — otherwise an "already there" early return makes the retry a
    silent no-op and the entry claims a state the browser never saw."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path
    from pxviewer.volume_io import VolumeData

    class FailingControl:
        def __getattr__(self, name):
            def send(*args, **kwargs):
                raise RuntimeError(f"push {name} failed")
            return send

    app = AppCore(port=0)
    try:
        app._webapp.start()
        vid = app._add_volume(VolumeData.from_numpy(
            np.zeros((10, 10, 10), dtype=np.float32), name="big"), "big")
        entry = app._volume_entry(vid)
        real_control = app._control_session

        def use_failing():
            app._control_session = lambda: FailingControl()

        def use_real():
            app._control_session = real_control

        try:
            use_failing()

            # The funnel setters: write, push, roll back on push failure.
            for setter, key, after in (
                    (app.set_volume_opacity, "opacity", 0.4),
                    (app.set_volume_style, "style", "mesh"),
                    (app.set_volume_color, "color", "cyan"),
                    (app.set_volume_iso, "iso", 2.0),
                    (app.set_volume_position, "position", (1.0, 2.0, 3.0))):
                before = entry.get(key)
                with raises(RuntimeError):
                    setter(vid, after)
                assert entry.get(key) == before, (key, entry.get(key))

            # Negative-contour setters, behind a live negative_color.
            use_real()
            app.set_volume_negative_color(vid, "blue")
            use_failing()
            with raises(RuntimeError):
                app.set_volume_negative_iso(vid, 1.5)
            assert entry.get("negative_iso") is None
            with raises(RuntimeError):
                app.set_volume_negative_visible(vid, False)
            assert entry.get("negative_visible", True) is True
            with raises(RuntimeError):
                app.set_volume_negative_color(vid, "red")
            assert entry["negative_color"] == "blue"

            # Clip/sphere pushes through _send_volume_clip.
            clip_before = entry.get("clip")
            with raises(RuntimeError):
                app.set_volume_clip(vid, 0.2, 0.8)
            assert entry.get("clip") == clip_before
            with raises(RuntimeError):
                app.set_volume_radius(vid, 8.0)
            assert app._sphere_state(entry)["mode"] == "off"
            with raises(RuntimeError):
                app.set_volume_sphere(vid, "view", 9.0)
            assert app._sphere_state(entry)["mode"] == "off"

            # Visibility and the scroll target.
            with raises(RuntimeError):
                app.set_volume_visible(vid, False)
            assert entry["visible"] is True
            app._volume_scroll_target = None
            with raises(RuntimeError):
                app.set_volume_scroll_target(vid)
            assert app._volume_scroll_target is None

            # Downsample: factor and source roll back with the failed push.
            entry["localres_downsample"] = 1
            entry["downsample_source"] = "user"
            with raises(RuntimeError):
                app.set_volume_downsample(vid, 2)
            assert int(entry.get("localres_downsample") or 1) == 1

            # The working control then accepts the retried write — no
            # swallowed "already there" no-op.
            use_real()
            app.set_volume_opacity(vid, 0.4)
            assert entry["opacity"] == 0.4
            app.set_volume_clip(vid, 0.2, 0.8)
            assert entry["clip"] == (0.2, 0.8)
        finally:
            use_real()

        # Heavy writes: a failed file write or reload restores the entry too.
        write_boxed = app._write_boxed_display_map
        app._write_boxed_display_map = lambda e: (_ for _ in ()).throw(
            RuntimeError("box write failed"))
        try:
            with raises(RuntimeError):
                app.set_volume_box(vid, [5.0, 5.0, 5.0], 4.0)
            assert entry.get("box") is None
        finally:
            app._write_boxed_display_map = write_boxed

        # The clear path: a failed reload restores the carved box and its URL.
        app.set_volume_box(vid, [5.0, 5.0, 5.0], 4.0)
        assert entry.get("box") and entry.get("box_url")
        reload_viewport = app._reload_viewport
        app._reload_viewport = lambda: (_ for _ in ()).throw(
            RuntimeError("reload failed"))
        try:
            with raises(RuntimeError):
                app.set_volume_box(vid)
            assert entry.get("box") == {"center": [5.0, 5.0, 5.0],
                                        "radius": 4.0}
            assert entry.get("box_url")
        finally:
            app._reload_viewport = reload_viewport
        app.set_volume_box(vid)
        assert entry.get("box") is None

        # Local-resolution coloring: the flag must not outlive the failed push.
        entry["resolution_map"] = "res-1"
        push = app._push_localres
        app._push_localres = lambda e: (_ for _ in ()).throw(
            RuntimeError("localres push failed"))
        try:
            with raises(RuntimeError):
                app.set_color_by_resolution(vid, True)
            assert entry.get("color_by_resolution") is not True
        finally:
            app._push_localres = push
        entry.pop("resolution_map", None)

        # The model side: visibility and clip pushes go through the entry's
        # own session, not the volume control session.
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        ment = app._model_entry(mid)
        real_session = ment["session"]
        ment["session"] = FailingControl()
        try:
            with raises(RuntimeError):
                app.set_model_visible(mid, False)
            assert ment["visible"] is True
            clip_before = ment.get("clip")
            with raises(RuntimeError):
                app.set_model_clip(mid, 0.1, 0.9)
            assert ment.get("clip") == clip_before
            sphere_before = ment.get("sphere")
            with raises(RuntimeError):
                app.set_model_sphere(mid, "view", 8.0)
            assert ment.get("sphere") == sphere_before
        finally:
            ment["session"] = real_session
    finally:
        app.stop()


def exercise_marker_writes_roll_back_on_draw_failure():
    """Every marker write mutates the registry and then redraws the whole set.
    When the draw fails the registry must still describe the spheres the scene
    shows — a removed-but-still-drawn marker could never be removed again."""
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    class FailingControl:
        def __getattr__(self, name):
            def send(*args, **kwargs):
                raise RuntimeError(f"push {name} failed")
            return send

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        real_control = app._control_session

        try:
            app._control_session = lambda: FailingControl()

            # Add: the id counter and the registry roll back together.
            counter = app._marker_counter
            with raises(RuntimeError):
                app.place_marker((1.0, 2.0, 3.0))
            assert app._markers == []
            assert app._marker_counter == counter

            # Seed a real marker, then fail every write against it.
            app._control_session = real_control
            mid = app.place_marker((1.0, 2.0, 3.0))
            entry = app._markers[-1]
            app._control_session = lambda: FailingControl()

            # Visibility: the flag follows the drawn sphere.
            with raises(RuntimeError):
                app.set_marker_visible(mid, False)
            assert entry["visible"] is True

            # Move: position/atom follow the drawn sphere.
            entry["atom"] = 3
            with raises(RuntimeError):
                app._on_marker_move(mid, (9.0, 9.0, 9.0), False)
            assert list(entry["position"]) == [1.0, 2.0, 3.0]
            assert entry["atom"] == 3

            # Remove: a still-drawn marker stays registered, in place.
            with raises(RuntimeError):
                app.remove_marker(mid)
            assert app._markers == [entry]

            # Clear: the whole set stays registered.
            with raises(RuntimeError):
                app.clear_markers()
            assert app._markers == [entry]
        finally:
            app._control_session = real_control

        # The retry path lands for real: remove then clear actually draw.
        app.remove_marker(mid)
        assert app._markers == []
        app.place_marker((4.0, 5.0, 6.0))
        app.clear_markers()
        assert app._markers == []
    finally:
        app.stop()


def exercise_push_bookkeeping_rolls_back_on_failure():
    """Bookkeeping that leads its fallible push is the same defect as an entry
    write ahead of its send: a failed push must not leave the dedup, flag or
    walk state claiming a draw that never happened."""
    if not have("iotbx.map_manager"):
        return
    import numpy as np

    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.volume_io import VolumeData

    class FailingControl:
        def __getattr__(self, name):
            def send(*args, **kwargs):
                raise RuntimeError(f"push {name} failed")
            return send

    app = AppCore(port=0)
    try:
        app._webapp.start()
        vid = app._add_volume(VolumeData.from_numpy(
            np.zeros((10, 10, 10), dtype=np.float32), name="big"), "big")
        entry = app._volume_entry(vid)
        real_control = app._control_session

        # The localres color ramp: the domain follows the colors drawn.
        entry["localres_domain"] = (2.0, 8.0)
        try:
            app._control_session = lambda: FailingControl()
            with raises(RuntimeError):
                app.set_localres_domain(vid, 1.0, 4.0)
            assert entry["localres_domain"] == (2.0, 8.0)
        finally:
            app._control_session = real_control
        app.set_localres_domain(vid, 1.0, 4.0)
        assert entry["localres_domain"] == (1.0, 4.0)

        # A tug frame the viewer never got must not de-dup the retry — least of
        # all the identical resting frame a settle would send.
        app._tug = None
        app._tug_session = FailingControl()
        app._tug_begin_walltime = None
        coords = np.zeros((3, 3))
        with raises(RuntimeError):
            app._push_tug(coords)
        assert app._tug_last is None          # nothing drawn: nothing to skip
        sent = []

        class TugSession:
            def push(self, c, changed=None):
                sent.append((c, changed))
        app._tug_session = TugSession()
        app._push_tug(coords, force=True)      # the resting frame still lands
        assert sent == [(coords, None)]
        assert app._tug_last is coords
        app._tug_session = None

        # reset_view: the residue walk only restarts when the view really did.
        app._focused_residue = ("A", 29)
        try:
            app._control_session = lambda: FailingControl()
            with raises(RuntimeError):
                app.reset_view()
            assert app._focused_residue == ("A", 29)
        finally:
            app._control_session = real_control
        app.reset_view()
        assert app._focused_residue is None

        # The computed-interactions flag follows the overlay drawn — both the
        # toggle and the load-time reset.
        app._session = FailingControl()
        app._computed_interactions_visible = False
        with raises(RuntimeError):
            app.set_computed_interactions(True)
        assert app._computed_interactions_visible is False
        app._computed_interactions_visible = True
        with raises(RuntimeError):
            app._reset_interactions()
        assert app._computed_interactions_visible is True
        app._session = None
        app._computed_interactions_visible = False
    finally:
        app.stop()


def exercise_corrupt_settings_fall_back_safely():
    """A hand-edited pxviewer.ini is an input boundary: persisted numbers can
    carry text, nan or inf, and the persisted work_dir can name an existing
    file. Every read must fall back to the same default the setter would
    write — the pane and the computation must agree on it."""
    import os
    import tempfile
    from pathlib import Path

    from pxviewer.appcore import AppCore, _TUG_SETTLE_DURATION
    from pxviewer import fetch as _fetch

    with tempfile.TemporaryDirectory() as tmp:
        old = os.environ.get("PXVIEWER_SETTINGS_DIR")
        os.environ["PXVIEWER_SETTINGS_DIR"] = tmp
        try:
            # Seed corrupt persisted values through a first instance.
            app = AppCore(port=0)
            try:
                existing_file = os.path.join(tmp, "not_a_dir")
                with open(existing_file, "w") as f:
                    f.write("x")
                app._settings.setValue("work_dir", existing_file)
                app._settings.setValue("drag/settle_seconds", "inf")
                app._settings.setValue("drag/pull_strength", float("nan"))
                app._settings.setValue("selection/clip_padding", "abc")
                app._settings.sync()

                # The guarded read answers immediately, in range.
                assert app._clip_padding() == 4.0
                app._settings.setValue("selection/clip_padding", 999.0)
                assert app._clip_padding() == 50.0   # the spinner's max
                app._settings.setValue("selection/clip_padding", -3.0)
                assert app._clip_padding() == 0.0
            finally:
                app.stop()

            # A fresh instance on the same ini falls back instead of
            # trusting values its own setters would reject.
            app2 = AppCore(port=0)
            try:
                assert app2.work_dir() == Path(_fetch.default_work_dir())
                assert app2._tug_settle_seconds == _TUG_SETTLE_DURATION
                assert app2._tug_strength == 1.0
                assert app2._clip_padding() == 0.0   # -3 clamped, persisted
            finally:
                app2.stop()
        finally:
            if old is None:
                os.environ.pop("PXVIEWER_SETTINGS_DIR", None)
            else:
                os.environ["PXVIEWER_SETTINGS_DIR"] = old


def exercise_model_state_updates_validate_before_mutating():
    """Empty numeric color ranges and malformed hidden-atom state fail before
    an entry's representation metadata is replaced."""
    import numpy as np
    from libtbx.test_utils import raises

    from pxviewer.appcore import AppCore
    from pxviewer.loader import sample_structure_path

    app = AppCore(port=0)
    try:
        app._webapp.start()
        app.load_file(str(sample_structure_path()))
        mid = app._models[0]["id"]
        entry = app._model_entry(mid)
        atoms = entry["session"].model.get_hierarchy().atoms()
        for atom in atoms:
            atom.b = float("nan")
        attribute_before = entry.get("attribute")
        with raises(ValueError):
            app.color_model_by_property(mid, "bfactor")
        assert entry.get("attribute") == attribute_before

        entry["hidden_atoms"] = "not-a-set"
        app._scene_selection[mid] = [0]
        with raises(ValueError):
            app.hide_selected()
        assert entry["hidden_atoms"] == "not-a-set"
        entry["hidden_atoms"] = set()
        app._scene_selection[mid] = [entry["session"]._n_atoms]
        with raises(IndexError):
            app.hide_selected()
        assert entry["hidden_atoms"] == set()
    finally:
        app.stop()


def exercise_output_payloads_validate_and_publish_atomically():
    """Screenshots and performance logs are complete payloads on disk only:
    malformed bytes are refused, and a successful write replaces atomically."""
    import json
    import tempfile
    from pathlib import Path

    import pxviewer.appcore as appcore
    from pxviewer.appcore import AppCore

    class BadShot:
        def screenshot(self):
            return b"not a png"

    class GoodShot:
        def screenshot(self):
            return appcore._PNG_SIGNATURE + appcore._PNG_END

    class PerfViewport:
        def __init__(self, result):
            self.result = result
        def run_javascript(self, script, callback=None):
            if callback is not None:
                callback(self.result)
        def close(self):
            pass

    app = AppCore(port=0)
    try:
        app._webapp.start()
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "shot.png"
            app._dummy = BadShot()
            app.run_background = lambda work, *, name, label: work()
            statuses = []
            app._status = statuses.append
            app.save_screenshot(target)
            assert not target.exists()
            app._dummy = GoodShot()
            app.save_screenshot(target)
            assert target.read_bytes() == appcore._PNG_SIGNATURE + appcore._PNG_END

            calls = []
            app._viewport = PerfViewport("[]")
            app.stop_perf_capture(on_saved=calls.append)
            assert calls == []
            app._viewport = PerfViewport(json.dumps({"meta": {"samples": 2}, "rows": []}))
            app.stop_perf_capture(on_saved=calls.append)
            assert len(calls) == 1 and Path(calls[0]).is_file()
            saved = json.loads(Path(calls[0]).read_text())
            assert saved["meta"]["samples"] == 2
            Path(calls[0]).unlink()
    finally:
        app.stop()


def exercise_saved_view_payloads_validate_before_restore():
    """The shallow document checks are not enough: a malformed kind, marker,
    flag or unbounded representation run must fail before a restore can clear
    the scene or allocate the decoded index list."""
    from pathlib import Path
    from libtbx.test_utils import raises
    from pxviewer import viewstate

    base = {"format": viewstate.VIEW_FORMAT,
            "version": viewstate.VIEW_VERSION,
            "objects": []}
    bad_docs = [
        {**base, "objects": [{"kind": "wat", "id": "m1"}]},
        {**base, "objects": [{"kind": "model", "id": "m1",
                              "source": {"kind": "file"}}]},
        {**base, "objects": [{"kind": "model", "id": "m1",
                              "source": {"kind": "file", "path": 3}}]},
        {**base, "objects": [{"kind": "model", "id": "m1",
                              "data": "..\\evil.cif"}]},
        {**base, "objects": [{"kind": "model", "id": "m1",
                              "visible": "yes"}]},
        {**base, "objects": [{"kind": "model", "id": "m1",
                              "reprs": [{"on": {"runs": [["0", "2"]]}}]}]},
        {**base, "objects": [{"kind": "model", "id": "m1",
                              "selection": {"indices": [True]}}]},
        {**base, "objects": [{"kind": "model", "id": "m1", "name": "m",
                              "source": {"kind": "file", "path": "/tmp/m.cif"}}]},
        {**base, "objects": [{"kind": "model", "id": "m1", "name": "m",
                              "source": {"kind": "file", "path": "/tmp/m.cif"},
                              "rep": "cartoon",
                              "reps": ["spacefill"]}]},
        {**base, "objects": [{"kind": "model", "id": "m1", "name": "m",
                              "source": {"kind": "file", "path": "/tmp/m.cif"},
                              "rep": "cartoon",
                              "primitives": [{"type": "primitive", "action": "add",
                                              "kind": "label", "id": "label-1",
                                              "groups": [[0]]}]}]},
        {**base, "objects": [{"kind": "model", "id": "m1", "name": "m",
                              "source": {"kind": "file", "path": "/tmp/m.cif"},
                              "rep": "cartoon", "context": True,
                              "selection": {"indices": []}}]},
        {**base, "objects": [{"kind": "volume", "id": "v1",
                              "negative_visible": 1}]},
        {**base, "objects": [{"kind": "volume", "id": "v1",
                              "position": [0, 0, float("nan")]}]},
        {**base, "objects": [{"kind": "volume", "id": "v1", "name": "v",
                              "source": {"kind": "file", "path": "/tmp/v.map"},
                              "negative_iso": -1.0}]},
        {**base, "objects": [
            {"kind": "model", "id": "m1", "name": "m", "rep": "cartoon",
             "source": {"kind": "file", "path": "/tmp/m.cif"}},
            {"kind": "volume", "id": "v1", "name": "v", "mask_radius": 4.0,
             "source": {"kind": "file", "path": "/tmp/v.map"}}]},
        {**base, "objects": [
            {"kind": "volume", "id": "full", "name": "full",
             "source": {"kind": "file", "path": "/tmp/full.map"}},
            {"kind": "volume", "id": "res1", "name": "res1",
             "source": {"kind": "file", "path": "/tmp/res1.map"},
             "is_resolution": True, "pinned_to": "full", "visible": False},
            {"kind": "volume", "id": "res2", "name": "res2",
             "source": {"kind": "file", "path": "/tmp/res2.map"},
             "is_resolution": True, "pinned_to": "res1", "visible": False}]},
        {**base, "markers": [{"id": 3, "name": "m", "position": [0, 0, 0],
                              "visible": True}]},
        {**base, "markers": [{"id": "m", "name": "m",
                              "position": [0, 0, "x"], "visible": True}]},
        {**base, "markers": [{"id": "m", "name": "m", "position": [0, 0, 0],
                              "visible": "yes"}]},
        {**base, "background": 3},
        {**base, "camera": 3},
        {**base, "camera": {"target": [0, 0, 0], "position": [0, 0, 1],
                             "up": [0, 1, 0], "radius": 10,
                             "fov": float("nan")}},
        {**base, "camera": {"target": [0, 0, 0], "position": [0, 0, 1],
                             "up": [0, 1, 0], "radius": 10,
                             "fov": 30}},
        {**base, "objects": [{"kind": "volume", "id": "v1",
                              "source": {"kind": "file", "path": "map.ccp4"},
                              "localres_domain": [2.0, 1.0]}]},
        {**base, "objects": [{"kind": "model", "id": "m1", "name": "m",
                              "source": {"kind": "file", "path": "/tmp/m.cif",
                                         "paths": ["/tmp/m.cif"]},
                              "rep": "cartoon"}]},
        {**base, "objects": [{"kind": "model", "id": "m1", "name": "m",
                              "source": {"kind": "files",
                                         "paths": ["/tmp/m.cif"],
                                         "path": "/tmp/m.cif"},
                              "rep": "cartoon"}]},
        {**base, "objects": [{"kind": "model", "id": "m1", "name": "m",
                              "source": {"kind": "file", "path": "/tmp/m.cif"},
                              "rep": "cartoon",
                              "attribute": {"name": "bad name"}}]},
        {**base, "objects": [{"kind": "volume", "id": "v1",
                              "data": "x.data/v1.map",
                              "negative_opacity": 0.5}]},
        {**base, "unknown": "surprise"},
        {**base, "bundle_data": "yes"},
    ]
    for doc in bad_docs:
        with raises(ValueError):
            viewstate._validated_view_document(doc, Path("view.pxview.json"))

    valid = dict(base)
    valid["markers"] = [{"id": "marker-1", "name": "Ligand marker 1",
                         "position": [1.0, 2.0, 3.0], "atom": None,
                         "visible": True}]
    valid["camera"] = {"target": [0, 0, 0], "position": [0, 0, 10],
                       "up": [0, 1, 0], "radius": 10, "fov": 0.5235987755982988}
    valid["background"] = "#11223344"
    assert viewstate._validated_view_document(
        valid, Path("view.pxview.json"))["markers"]

    for encoded in ({"runs": [[True, 2]]}, {"runs": [["0", "2"]]},
                    {"runs": [[3, 2]]}, {"runs": [[0, 10]]},
                    {"runs": [[1, 2], [2, 3]]}, {"list": ["0", True]},
                    {"list": [2, 1]}, {"runs": [[0, 1]], "list": [9]}):
        with raises(ValueError):
            viewstate._decode_index_set(encoded, 4)
    assert viewstate._decode_index_set({"runs": [[0, 1]]}, 4) == [0, 1]
    assert viewstate._decode_index_set({"list": [3]}, 4) == [3]


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
