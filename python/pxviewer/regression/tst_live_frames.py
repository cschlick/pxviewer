"""The live session's coordinate stream: topology, frames, and deltas.

A client connects, is sent the topology once, and then receives conformations. The part
worth pinning is what happens at the edges of that: a delta is only meaningful to someone
who already holds a conformation to patch, so a client joining mid-drag must be sent a
whole frame, and a delta covering most of the model is not worth sending at all.
"""

from __future__ import absolute_import, division, print_function

import json
import sys

from libtbx.test_utils import approx_equal, raises

from pxviewer.regression.tst_utils import _exercise_selected, have, skip

if not have("websockets", "numpy"):
    skip("websockets / numpy not available")

import numpy as np                                   # noqa: E402

from pxviewer.regression.live_harness import (       # noqa: E402
    TAG_FRAME, TAG_FRAME_DELTA, client, delta_frame, eventually, frame_coords,
    run_client, session)

#: Enough atoms that a small change is worth sending as a delta -- see ``LiveSession.push``,
#: which falls back to a whole frame when the index list would cost more than it saves.
BIG = 20


def grid(n=BIG):
    return np.array([[i, i, i] for i in range(n)], dtype=float)


def exercise_a_client_receives_the_topology_then_a_frame():
    with session() as live:
        async def scenario():
            async with client(live) as ws:      # the topology is consumed on connect
                live.push(np.array([[0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 4, 0]],
                                   dtype=float))
                frame = await ws.recv()
                import struct
                tag, index = struct.unpack_from("<II", frame, 0)
                assert tag == TAG_FRAME
                assert index == 0                # frames are numbered from zero
                coords = frame_coords(frame)
                assert coords.shape == (4, 3)
                assert approx_equal(coords[1].tolist(), [1.0, 2.0, 0.0])

        run_client(scenario)


def exercise_push_sends_only_the_atoms_that_changed():
    """``changed`` sends a delta: just those atoms, at their absolute positions.

    A drag moves a fixed zone whatever the structure's size, so a whole-conformation frame
    spends O(model) to say O(zone) of news.
    """
    with session(BIG) as live:
        async def scenario():
            async with client(live) as ws:
                full = grid()
                live.push(full)
                await ws.recv()                  # the whole frame

                moved = full.copy()
                moved[[1, 3]] += 5.0
                live.push(moved, changed=[1, 3])
                frame = await ws.recv()

                import struct
                assert struct.unpack_from("<I", frame, 0)[0] == TAG_FRAME_DELTA
                indices, coords = delta_frame(frame)
                assert indices.tolist() == [1, 3]
                # Absolute positions rather than offsets, so applying only the newest
                # delta is right even if an earlier one was missed.
                assert approx_equal(coords[0].tolist(), [6.0, 6.0, 6.0])
                assert approx_equal(coords[1].tolist(), [8.0, 8.0, 8.0])
                assert len(frame) < 8 + full.size * 4        # smaller than what it replaces

        run_client(scenario)


def exercise_push_falls_back_to_a_whole_frame_when_most_of_it_changed():
    """A delta covering most of the model is the same bytes plus an index per atom."""
    import struct

    with session(BIG) as live:
        async def scenario():
            async with client(live) as ws:
                live.push(grid(), changed=list(range(BIG)))       # every atom
                frame = await ws.recv()
                assert struct.unpack_from("<I", frame, 0)[0] == TAG_FRAME

        run_client(scenario)


def exercise_a_client_joining_mid_drag_gets_a_whole_frame():
    """A delta is meaningless without a conformation to patch, so replay stays whole."""
    import struct

    with session(BIG) as live:
        coords = grid()
        live.push(coords, changed=[1])           # a delta, broadcast before anyone connects

        async def scenario():
            async with client(live) as ws:
                frame = await ws.recv()
                assert struct.unpack_from("<I", frame, 0)[0] == TAG_FRAME
                assert approx_equal(frame_coords(frame), coords)

        run_client(scenario)


def exercise_a_late_client_gets_the_last_frame():
    with session() as live:
        live.push([[9, 9, 9], [8, 8, 8], [7, 7, 7], [6, 6, 6]])

        async def scenario():
            async with client(live) as ws:
                import struct
                frame = await ws.recv()
                assert struct.unpack_from("<I", frame, 0)[0] == TAG_FRAME
                assert approx_equal(frame_coords(frame)[0].tolist(), [9.0, 9.0, 9.0])

        run_client(scenario)


def exercise_a_frame_of_the_wrong_length_is_rejected():
    """Silently padding or truncating would draw a structure that is not the model."""
    with session() as live:
        with raises(ValueError):
            live.push([[0, 0, 0], [1, 1, 1]])    # 2 atoms; the topology has 4
        original = live._data.coords.copy()
        for changed in ("1", 1, [True], [0.9], [-1], [live._n_atoms]):
            with raises(ValueError):
                live.push(grid(4), changed=changed)
        assert live._frame_index == 0 and live._last_frame is None
        assert np.array_equal(live._data.coords, original)


def exercise_nonfinite_view_controls_do_not_reach_replay_state():
    """The wire is strict JSON: NaN/Infinity would serialize as invalid literals and
    either poison the viewer or make the control disappear with no error."""
    with session() as live:
        clips = dict(live._clips)
        positions = dict(live._volume_position)
        localres = live._last_localres
        with raises(ValueError):
            live.zoom_view(float("nan"))
        with raises(ValueError):
            live.focus(0, distance=float("nan"))
        with raises(ValueError):
            live.focus(0, distance=0.0)
        with raises(ValueError):
            live.set_clip(float("nan"), 1.0)
        with raises(ValueError):
            live.set_clip(0.8, 0.2)
        with raises(ValueError):
            live.set_clip(0.0, 1.0, radius=float("nan"))
        for markers in (
            None,
            "m",
            [{"id": "m"}],
            [{"id": None, "position": [0, 0, 0]}],
            [{"id": 1, "position": [0, 0, 0]}],
            [{"id": "m", "position": "123"}],
            [{"id": "m", "position": [0, 0, float("nan")]}],
            [{"id": "m", "position": [0, 0, 0]},
             {"id": "m", "position": [1, 0, 0]}],
        ):
            with raises(ValueError):
                live.set_markers(markers, 1.0)
        with raises(ValueError):
            live.set_volume_position("volume-9", [0, 0, float("nan")])
        with raises(ValueError):
            live.set_localres_iso(float("nan"))
        with raises(ValueError):
            live.set_localres_domain(2.0, 1.0)
        armed = list(live._once_on_ready)
        with raises(ValueError):
            live.set_background(None)
        with raises(ValueError):
            live.set_background("")
        with raises(ValueError):
            live.set_background("nonsense")
        with raises(ValueError):
            live.set_background("#12")
        with raises(ValueError):
            live.set_perf_prefs(nonsense=True)
        with raises(ValueError):
            live.set_perf_prefs(pixelScale=float("nan"))
        with raises(ValueError):
            live.set_perf_prefs(pixelScale=0)
        with raises(ValueError):
            live.set_perf_prefs(pixelScale=True)
        with raises(ValueError):
            live.set_perf_prefs(overlay=1)
        with raises(ValueError):
            live.set_perf_prefs(post=["outline"])
        with raises(ValueError):
            live.set_perf_prefs(post={"nonsense": "on"})
        with raises(ValueError):
            live.set_perf_prefs(post={"outline": {"name": 1}})
        with raises(ValueError):
            live.set_perf_prefs(post={"occlusion": "smaa"})
        with raises(ValueError):
            live.set_perf_prefs(post={"antialiasing": "on"})
        with raises(ValueError):
            live.set_perf_prefs(post={"outline": {"name": "bogus"}})
        with raises(ValueError):
            live.set_perf_prefs(post={"outline": {"params": []}})
        with raises(ValueError):
            live.set_perf_prefs(post={"background": "bogus"})
        with raises(ValueError):
            live.set_perf_prefs(post={"outline": {"params": {"__proto__": {}}}})
        with raises(ValueError):
            live.set_perf_prefs(illumination={"__proto__": {}})
        with raises(ValueError):
            live.set_perf_prefs(illumination="yes")
        live.set_background("rgb(1, 2, 3)")
        live.set_perf_prefs(overlay=True, occlusionOff=True, pixelScale=1.0,
                            post={"outline": "on", "background": "off"},
                            illumination={"enabled": False})
        assert live._once_on_ready[:-1] == armed
        assert live._once_on_ready[-1]["color"] == "rgb(1, 2, 3)"
        assert live._clips == clips
        assert live._volume_position == positions
        assert live._last_localres is localres


def exercise_coordinate_frames_reject_nonnumeric_values_before_replay():
    """A frame is replayed verbatim to every future client, so bool/string/NaN
    coordinates must fail before ``_last_frame`` or the current conformation moves."""
    with session() as live:
        original = live._data.coords.copy()
        before = (live._frame_index, live._last_frame)
        for coords in (
            [[[True, 0, 0]] * live._n_atoms],
            [[["0", 0, 0]] * live._n_atoms],
            [[[float("nan"), 0, 0]] * live._n_atoms],
            [[[complex(1, 2), 0, 0]] * live._n_atoms],
            "not a coordinate frame",
        ):
            with raises(ValueError):
                live.push(coords)
        assert (live._frame_index, live._last_frame) == before
        assert np.array_equal(live._data.coords, original)


def exercise_handler_registration_and_start_validate_their_arguments():
    """A bad callback or endpoint must fail before joining a callback list or
    leaving a half-started session behind."""
    from pxviewer import LiveSession

    live = LiveSession.from_sites([[0.0, 0.0, 0.0]])
    try:
        for register in (
            live.on_pick, live.on_chain_stall, live.on_tug, live.on_marker,
            live.on_marker_move, live.on_volume_iso, live.on_localres_shown,
            live.on_selection, live.on_measurement,
        ):
            with raises(ValueError):
                register("not callable")
        for call in (
            lambda: live.start(host=None, port=0),
            lambda: live.start(host="", port=0),
            lambda: live.start(host=" ", port=0),
            lambda: live.start(port=None),
            lambda: live.start(port=True),
            lambda: live.start(port=1.5),
            lambda: live.start(port="9753"),
            lambda: live.start(port=-1),
            lambda: live.start(port=65536),
        ):
            with raises(ValueError):
                call()
        assert live._thread is None and not live._ready.is_set()

        live.start(port=0)
        assert live.port != 0
        with raises(RuntimeError):
            live.start(port=0)
        live.stop()
        with raises(RuntimeError):
            live.push([[0.0, 0.0, 0.0]])
        live.stop()                       # idempotent teardown
    finally:
        live.stop()


def exercise_malformed_marker_events_do_not_reach_handlers():
    """The browser event parser is the last boundary before AppCore's registry:
    a NaN or bool must not become a marker just because JSON carried it."""
    with session() as live:
        placed, moved = [], []
        live.on_marker(lambda pos, atom: placed.append((pos, atom)))
        live.on_marker_move(
            lambda mid, pos, final: moved.append((mid, pos, final)))
        for event in (
            {"type": "marker", "position": [0, 1], "atom": None},
            {"type": "marker", "position": [0, 1, float("nan")], "atom": None},
            {"type": "marker", "position": "123", "atom": None},
            {"type": "marker", "position": [0, 1, 2], "atom": True},
            {"type": "marker", "position": [0, 1, 2], "atom": 99},
            {"type": "marker-move", "id": "", "position": [0, 1, 2],
             "final": True},
            {"type": "marker-move", "id": "m", "position": [0, 1],
             "final": True},
            {"type": "marker-move", "id": "m", "position": [0, 1, 2],
             "final": "yes"},
        ):
            live._on_message(json.dumps(event))
        assert placed == [] and moved == []
        live._on_message(json.dumps(
            {"type": "marker", "position": [0, 1, 2], "atom": 1}))
        live._on_message(json.dumps(
            {"type": "marker-move", "id": "m", "position": [3, 4, 5],
             "final": True}))
        assert placed == [([0.0, 1.0, 2.0], 1)]
        assert moved == [("m", [3.0, 4.0, 5.0], True)]


def exercise_a_pick_reaches_its_handler():
    """The browser reports what was clicked; what it means is decided in Python."""
    with session() as live:
        received = []
        live.on_pick(received.append)

        async def scenario():
            async with client(live) as ws:
                # ``altloc`` rides along with the rest: on a structure with alternate
                # conformations the other five fields are identical for both conformers
                # of an atom, so without it a pick does not say which one was clicked.
                atom = {"id": 2, "name": "C", "resname": "UNL",
                        "resseq": 1, "chain": "A", "altloc": "B",
                        "index": 2, "repr": "ball-and-stick"}
                await ws.send(json.dumps(
                    {"type": "pick", "empty": False, "atom": atom}))
                # The handler runs on the session's own loop, so it is not ordered
                # against anything readable from here.
                assert await eventually(lambda: received)

        run_client(scenario)
        assert received[0]["id"] == 2
        assert received[0]["altloc"] == "B"


def exercise_malformed_client_events_do_not_mutate_or_fire():
    """The socket's event schema is a boundary, not a suggestion: a malformed
    client message must not clear a selection, draw a primitive, tug an atom, or
    reach a callback as a misleading ``None``."""
    with session() as live:
        picked, selected, measured, tugged = [], [], [], []
        live.on_pick(picked.append)
        live.on_selection(selected.append)
        live.on_measurement(measured.append)
        live.on_tug(lambda action, atom, target: tugged.append(
            (action, atom, target)))
        live._on_message(json.dumps(
            {"type": "mouse-selection", "indices": [1, 0, 1]}))
        assert live._mouse_selection_indices == [0, 1]
        assert selected[-1].order == [1, 0]

        valid_atom = {"id": 1, "name": "C", "resname": "UNL", "resseq": 1,
                      "chain": "A", "altloc": "", "index": 1,
                      "repr": "ball-and-stick"}
        malformed = [
            ["not", "an", "event"],
            {"type": "pick", "empty": "no", "atom": valid_atom},
            {"type": "pick", "empty": False, "shift": "yes", "atom": valid_atom},
            {"type": "pick", "empty": False, "atom": None},
            {"type": "pick", "empty": False, "atom": "atom"},
            {"type": "pick", "empty": False,
             "atom": dict(valid_atom, index=True)},
            {"type": "pick", "empty": False,
             "atom": dict(valid_atom, index=1.9)},
            {"type": "pick", "empty": False,
             "atom": dict(valid_atom, index=99)},
            {"type": "pick", "empty": False,
             "atom": {k: v for k, v in valid_atom.items() if k != "repr"}},
            {"type": "mouse-selection", "indices": "01"},
            {"type": "mouse-selection", "indices": None},
            {"type": "mouse-selection", "indices": [0, "x"]},
            {"type": "mouse-selection", "indices": [0, 1.9]},
            {"type": "mouse-selection", "indices": [0, True]},
            {"type": "mouse-selection", "indices": [0, 99]},
            {"type": "measure", "kind": "distance", "atoms": "01"},
            {"type": "measure", "kind": "distance", "atoms": [0, "1"]},
            {"type": "measure", "kind": "distance", "atoms": [0, 1.9]},
            {"type": "measure", "kind": "distance", "atoms": [0, True]},
            {"type": "measure", "kind": "distance", "atoms": [0, 99]},
            {"type": "measure", "kind": "nonsense", "atoms": [0, 1]},
            {"type": "tug", "action": "begin", "atom": True},
            {"type": "tug", "action": "begin", "atom": 1.9},
            {"type": "tug", "action": "begin", "atom": 99},
            {"type": "tug", "action": "move", "atom": 1,
             "target": [0, 1, float("nan")]},
            {"type": "tug", "action": "move", "atom": 1},
            {"type": "volume-iso-changed", "ref": "volume-1",
             "value": float("nan")},
        ]
        for event in malformed:
            live._on_message(json.dumps(event))
        assert live._mouse_selection_indices == [0, 1]
        assert len(selected) == 1
        assert picked == [] and measured == [] and tugged == []

        live._on_message(json.dumps(
            {"type": "pick", "empty": True, "shift": False}))
        assert picked == [None]
        live._on_message(json.dumps(
            {"type": "tug", "action": "move", "atom": 1, "target": [1, 2, 3]}))
        assert tugged == [("move", 1, [1.0, 2.0, 3.0])]


def exercise_request_timeouts_are_validated_before_pending_slots():
    """A bad timeout must fail before a request id is registered — otherwise an
    accepted ``True``/``nan`` leaves a stale pending slot for a later response to
    answer."""
    with session() as live:
        before = dict(live._pending)
        for timeout in ("1", True, -1, float("nan"), float("inf")):
            with raises(ValueError):
                live.ping(timeout=timeout)
            with raises(ValueError):
                live.camera_state(timeout=timeout)
            with raises(ValueError):
                live.screenshot(timeout=timeout)
            with raises(ValueError):
                live.background_color(timeout=timeout)
            with raises(ValueError):
                live.wait_for_client(timeout=timeout)
            with raises(ValueError):
                live.wait_for_selection(timeout=timeout)
        assert live._pending == before
        assert live.ping(timeout=0) is None
        assert live.wait_for_client(timeout=0) is False
        assert live.wait_for_selection(timeout=0) is None


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
