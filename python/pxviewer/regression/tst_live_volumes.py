"""Volume appearance, clipping and screenshots over the wire.

A volume's color, style and level are baked into the MVSJ scene — but the scene is
composed from the app's entry state, so an appearance command issued at session level
never reaches it: those are recorded and replayed on connect, like everything else a
reload would lose. The clip, which is recomputed from the camera as it moves; the
scroll target, which says which volume the wheel contours; and hidden state, a render
skip, are replayed the same way. All of it went dead after any scene change before it
was replayed -- for hidden state that meant every viewport reload silently redrew
every hidden map, which is how a "hidden" local-resolution map ended up on screen as a
giant featureless blob.
"""

from __future__ import absolute_import, division, print_function

import asyncio
import base64
import json
import sys
import threading

from libtbx.test_utils import raises

from pxviewer.regression.tst_utils import _exercise_selected, have, skip

if not have("websockets", "numpy"):
    skip("websockets / numpy not available")

from pxviewer.regression.live_harness import (       # noqa: E402
    client, eventually, next_binary, next_text, run_client, session, url_for)


def _localres_payload(iso=1.5, lo=4.0, hi=14.0):
    """The smallest well-formed localres wire payload: a header plus two 1-voxel grids."""
    import struct

    grid = struct.pack("<iii", 1, 1, 1)
    grid += struct.pack("<fff", 0.0, 0.0, 0.0)
    grid += struct.pack("<fff", 1.0, 0.0, 0.0)
    grid += struct.pack("<fff", 0.0, 1.0, 0.0)
    grid += struct.pack("<fff", 0.0, 0.0, 1.0)
    grid += struct.pack("<f", 1.0)
    return struct.pack("<fffI", iso, lo, hi, 0) + grid + grid


# -- appearance commands ------------------------------------------------------


def exercise_binary_payloads_are_validated_before_replay():
    """Hotspot and local-resolution grids are opaque to the caller but not to
    the wire: malformed headers, truncated grids and trailing bytes must fail
    before either becomes replay state."""
    import struct

    import numpy as np
    from pxviewer import hotspots

    hotspot = hotspots.encode_severity_box(
        np.array([[[0.6]]], dtype=np.float64), 1.0, (0, 0, 0))
    localres = _localres_payload()
    bad_hotspot = bytearray(hotspot)
    struct.pack_into("<f", bad_hotspot, 0, float("nan"))

    with session() as live:
        for payload in (
            None, "cloud", b"", hotspot[:12], bytes(bad_hotspot),
            hotspot + b"x",
        ):
            with raises(ValueError):
                live.show_hotspot_volume(payload)
        for payload in (
            None, "grid", b"", localres[:20], _localres_payload(lo=14.0, hi=4.0),
            localres[:-1], localres + b"x",
        ):
            with raises(ValueError):
                live.show_localres_grid(payload)
        assert live._last_hotspot_volume is None
        assert live._last_localres is None

        before_anchors = live._hotspot_anchors
        for anchors in (
            {"yellow": 0.5, "red": 1.0},
            {"yellow": 0.8, "orange": 0.5, "red": 0.9},
            {"yellow": 0.5, "orange": 0.75, "red": 1.2},
        ):
            with raises(ValueError):
                live.set_hotspot_anchors(anchors)
        with raises(ValueError):
            live.set_hotspot_anchors(
                {"yellow": 0.5, "orange": 0.75, "red": 1.0},
                colors=[(0xff0000, 0.8), (0x00ff00, 0.2)])
        assert live._hotspot_anchors is before_anchors

        live.show_hotspot_volume(hotspot)
        live.show_localres_grid(localres)
        assert live._last_hotspot_volume[4:] == hotspot
        assert live._last_localres[4:] == localres


def exercise_volume_appearance_commands_reach_the_client():
    """Each is addressed by ref, since one session carries every volume's commands."""
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_volume_color("vol1", "green")
                assert await next_text(ws, "volume_color") == {
                    "type": "volume_color", "ref": "vol1", "color": "green"}

                live.reload_volume("vol9")
                assert await next_text(ws, "volume_reload") == {
                    "type": "volume_reload", "ref": "vol9"}

                live.set_volume_negative_color("vol1", "orange")
                assert await next_text(ws, "volume_negative_color") == {
                    "type": "volume_negative_color", "ref": "vol1", "color": "orange"}

                live.set_volume_opacity("vol2", 0.25)
                assert await next_text(ws, "volume_opacity") == {
                    "type": "volume_opacity", "ref": "vol2", "opacity": 0.25}

                live.set_volume_style("vol3", "mesh")
                assert await next_text(ws, "volume_style") == {
                    "type": "volume_style", "ref": "vol3", "style": "mesh"}

                live.set_volume_iso("vol5", 2.5)
                assert await next_text(ws, "volume_iso") == {
                    "type": "volume_iso", "ref": "vol5", "value": 2.5}

                # A boxed grid contours absolutely, and spells the negative out.
                live.set_volume_iso("vol5", -1.4, kind="absolute",
                                    negative_value=-4.1)
                assert await next_text(ws, "volume_iso") == {
                    "type": "volume_iso", "ref": "vol5", "value": -1.4,
                    "kind": "absolute", "negative_value": -4.1}
                live.set_volume_negative_iso("vol5", -4.1, kind="absolute")
                assert await next_text(ws, "volume_negative_iso") == {
                    "type": "volume_negative_iso", "ref": "vol5",
                    "value": -4.1, "kind": "absolute"}

                live.set_volume_position("vol4", (1.0, 2.0, 3.0))
                assert await next_text(ws, "volume_position") == {
                    "type": "volume_position", "ref": "vol4",
                    "position": [1.0, 2.0, 3.0]}

        run_client(scenario)


def exercise_invalid_volume_appearance_values_are_rejected():
    """The wire cannot describe a nonsense look, so the session must not record one —
    replay would otherwise turn one bad setter call into a persistent corrupted state."""
    nan = float("nan")
    with session() as live:
        for call in (
            lambda: live.set_volume_style("vol1", "nonsense"),
            lambda: live.set_volume_negative_style("vol1", "nonsense"),
            lambda: live.set_volume_opacity("vol1", 1.2),
            lambda: live.set_volume_opacity("vol1", nan),
            lambda: live.set_volume_negative_opacity("vol1", -0.1),
            lambda: live.set_volume_iso("vol1", nan),
            lambda: live.set_volume_iso("vol1", 1.0, negative_value=nan),
            lambda: live.set_volume_negative_iso("vol1", nan),
            lambda: live.set_volume_negative_iso("vol1", -2.0),
        ):
            with raises(ValueError):
                call()
        assert live._volume_style == {}
        assert live._volume_opacity == {}
        assert live._volume_iso == {}
        assert live._volume_negative_style == {}
        assert live._volume_negative_opacity == {}
        assert live._volume_negative_iso == {}


def exercise_forgetting_a_volume_drops_queued_commands_too():
    """Removal happens while the page is already navigating, so both the replay maps and
    the not-yet-sent outbox can carry the dead ref."""
    with session() as live:
        live.set_volume_style("dead", "mesh")
        live.set_volume_opacity("dead", 0.5)
        live.set_volume_scroll_target("dead")
        live.set_clip(0.2, 0.8, ref="dead")
        live._outbox.append(json.dumps(
            {"type": "volume_color", "ref": "dead", "color": "red"}))
        live._outbox.append(json.dumps(
            {"type": "volume_color", "ref": "live", "color": "blue"}))

        live.clear_volume_state("dead")
        assert "dead" not in live._volume_style
        assert "dead" not in live._volume_opacity
        assert "dead" not in live._clips
        assert live._volume_scroll_target is None
        assert [json.loads(m)["ref"] for m in live._outbox] == ["live"]


def exercise_the_scroll_target_is_replayed_to_a_late_client():
    """A volume's style, color and level survive a reload because the scene carries
    them. The scroll target is not part of the scene, so it must be replayed on connect
    -- otherwise wheel contouring goes dead after any scene change."""
    with session() as live:
        live.set_volume_scroll_target("vol6")

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "volume_scroll_target") == {
                    "type": "volume_scroll_target", "ref": "vol6"}

        run_client(scenario)


def exercise_the_map_box_style_precedes_its_payload_for_a_late_client():
    """The live density window wears the paired difference map's colors. A client
    connecting mid-drag must receive the style *before* the box payload, or the window
    builds in the default green/red and only repaints a frame later."""
    import struct

    with session() as live:
        # A standing window, as a drag leaves it (the payload bytes are opaque here —
        # ordering, not decoding, is what this pins).
        live._map_box_style = json.dumps(
            {"type": "map_box_style", "positive": "#ffcc00", "negative": "purple"})
        live._last_map_box = struct.pack("<I", 7) + b"opaque-grid"

        async def scenario():
            async with client(live) as ws:
                style, payload = None, None
                while payload is None:
                    message = await asyncio.wait_for(ws.recv(), timeout=10)
                    if isinstance(message, (bytes, bytearray)):
                        if bytes(message[:4]) == struct.pack("<I", 7):
                            payload = message
                    else:
                        decoded = json.loads(message)
                        if decoded.get("type") == "map_box_style":
                            style = decoded
                assert style is not None, "the payload arrived without its style"
                assert style["positive"] == "#ffcc00" and style["negative"] == "purple"

        run_client(scenario)


def exercise_a_contour_changed_in_the_viewport_reaches_a_handler():
    """Wheel contouring is applied in the viewer and echoed back, which is how the
    controls hear about a level they did not set."""
    with session() as live:
        seen = []
        live.on_volume_iso(lambda ref, value: seen.append((ref, value)))

        async def scenario():
            async with client(live) as ws:
                await ws.send(json.dumps(
                    {"type": "volume-iso-changed", "ref": "vol7", "value": 3.25}))
                assert await eventually(lambda: seen)

        run_client(scenario)
        assert seen == [("vol7", 3.25)]


# -- clipping -----------------------------------------------------------------


def exercise_a_clip_addresses_one_representation():
    """With a ref it clips that volume; without one, the session's own model. That is
    what lets density be cut open while the model inside it stays whole."""
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_clip(0.25, 0.75, ref="vol8")
                assert await next_text(ws, "clip") == {
                    "type": "clip", "ref": "vol8", "front": 0.25, "back": 0.75,
                    "radius": None, "center": None}

                live.set_clip(0.0, 1.0)                       # no ref: this model
                assert await next_text(ws, "clip") == {
                    "type": "clip", "ref": None, "front": 0.0, "back": 1.0,
                    "radius": None, "center": None}

                # A radius rides the same message: to the viewer the slab and the radius
                # are one clip, so either changing re-sends both.
                live.set_clip(0.0, 1.0, radius=12.0, ref="vol8")
                assert await next_text(ws, "clip") == {
                    "type": "clip", "ref": "vol8", "front": 0.0, "back": 1.0,
                    "radius": 12.0, "center": None}

                # An explicit center travels with it: a caller that just re-aimed the
                # camera pins the sphere on the selection, not on the still-moving view.
                live.set_clip(0.0, 1.0, radius=8.0, center=(1, 2.5, -3))
                assert await next_text(ws, "clip") == {
                    "type": "clip", "ref": None, "front": 0.0, "back": 1.0,
                    "radius": 8.0, "center": [1.0, 2.5, -3.0]}

        run_client(scenario)


def exercise_a_clip_is_replayed_to_a_late_client():
    """A clip is worked out from the camera and re-aimed as it moves, so unlike a color
    or a level it cannot be baked into the scene. The session has to replay it, or every
    viewport reload silently drops it."""
    with session() as live:
        live.set_clip(0.2, 0.8, radius=12.0, ref="vol9")       # before anyone connects

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "clip") == {
                    "type": "clip", "ref": "vol9", "front": 0.2, "back": 0.8,
                    "radius": 12.0, "center": None}

        run_client(scenario)


def exercise_live_styling_is_replayed_to_a_late_client():
    """A session-level appearance command never reaches the entry state the
    reload's MVSJ is composed from — so the session replays what it was told, or
    a reload falls back to composed defaults (a live-set color came back blue)."""
    with session() as live:
        live.set_volume_color("vol30", "teal")
        live.set_volume_opacity("vol30", 0.4)
        live.set_volume_position("vol30", [1, 2, 3])
        live.set_volume_negative_color("vol30", "#ff0000")
        live.set_volume_negative_style("vol30", "mesh")
        live.set_volume_negative_opacity("vol30", 0.7)

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "volume_color") == {
                    "type": "volume_color", "ref": "vol30", "color": "teal"}
                assert await next_text(ws, "volume_opacity") == {
                    "type": "volume_opacity", "ref": "vol30", "opacity": 0.4}
                assert await next_text(ws, "volume_position") == {
                    "type": "volume_position", "ref": "vol30", "position": [1.0, 2.0, 3.0]}
                assert await next_text(ws, "volume_negative_color") == {
                    "type": "volume_negative_color", "ref": "vol30", "color": "#ff0000"}
                assert await next_text(ws, "volume_negative_style") == {
                    "type": "volume_negative_style", "ref": "vol30", "style": "mesh"}
                assert await next_text(ws, "volume_negative_opacity") == {
                    "type": "volume_negative_opacity", "ref": "vol30", "opacity": 0.7}

        run_client(scenario)


def exercise_a_hidden_volume_stays_hidden_for_a_late_client():
    """Hiding is a broadcast render skip, and a viewport reload connects a new client:
    without replay, the reload redraws every hidden map."""
    with session() as live:
        live.set_volume_visible("vol20", False)                # before anyone connects

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "volume_visible") == {
                    "type": "volume_visible", "ref": "vol20", "value": False}

        run_client(scenario)


def exercise_a_reshown_volume_is_not_replayed():
    """Visible is the scene's default; replaying it would be a no-op message per map."""
    with session() as live:
        live.set_volume_visible("vol21", False)
        live.set_volume_visible("vol21", True)                 # shown again
        live.set_volume_visible("vol22", False)                # the one that should replay

        async def scenario():
            async with client(live) as ws:
                message = await next_text(ws, "volume_visible")
                assert message["ref"] == "vol22", "replayed a volume that is shown: %r" % message

        run_client(scenario)


def exercise_the_negative_contour_is_addressable_on_its_own():
    """A difference map's two contours share a download and an object row, but they are
    two readings -- unexplained density, and a model on nothing -- so each has to be
    reachable alone: its own level, and its own on/off."""
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_volume_negative_iso("vol1", 1.8)
                assert await next_text(ws, "volume_negative_iso") == {
                    "type": "volume_negative_iso", "ref": "vol1", "value": 1.8}

                # None re-links it to the positive level; the viewer reads that level off
                # the positive contour rather than being told it again.
                live.set_volume_negative_iso("vol1", None)
                assert await next_text(ws, "volume_negative_iso") == {
                    "type": "volume_negative_iso", "ref": "vol1", "value": None}

                live.set_volume_negative_visible("vol1", False)
                assert await next_text(ws, "volume_negative_visible") == {
                    "type": "volume_negative_visible", "ref": "vol1", "value": False}

        run_client(scenario)


def exercise_a_detached_negative_contour_survives_a_late_client():
    """The viewer keeps its own copy of the detached level, because the scroll wheel
    changes the positive one without the panel in the loop -- and a viewport reload is a
    new client, which would otherwise re-mirror it. Only the off state of the switch
    replays: on is the scene's default, as for any volume."""
    with session() as live:
        live.set_volume_negative_iso("vol30", 1.25)
        live.set_volume_negative_visible("vol31", False)
        live.set_volume_negative_visible("vol32", False)
        live.set_volume_negative_visible("vol32", True)        # back to the default

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "volume_negative_iso") == {
                    "type": "volume_negative_iso", "ref": "vol30", "value": 1.25}
                message = await next_text(ws, "volume_negative_visible")
                assert message["ref"] == "vol31", (
                    "replayed a negative contour that is shown: %r" % message)

        run_client(scenario)


def exercise_a_level_change_is_one_float_not_a_regrid():
    """set_localres_iso sends the number; the grids stay where they already are.

    The full localres payload is ~128 MB of grids that a level change does not touch.
    Live clients get a small JSON message and rebuild from the grids they retained; the
    *stored* payload's header is patched in place, so a client connecting later -- every
    viewport reload is one -- reconstructs at the current level with no extra replay
    state and no ordering against the payload to get wrong.
    """
    import struct

    with session() as live:
        payload = _localres_payload()
        live.show_localres_grid(payload)
        live.set_localres_iso(0.62)

        async def scenario():
            async with client(live) as ws:
                # The replayed binary payload carries the *patched* level...
                message = await next_binary(ws, tag=7)
                iso, lo, hi = struct.unpack_from("<fff", message, 4)
                assert abs(iso - 0.62) < 1e-6, "replay still carries the stale level: %r" % iso
                assert (lo, hi) == (4.0, 14.0), "patching the level disturbed its neighbors"
                assert message[20:] == payload[16:], "patching the level disturbed the grids"

                # ...and a live change reaches a connected client as one small message.
                # (The pre-connect 0.62 flushes from the outbox first — narrow on 0.7.)
                live.set_localres_iso(0.7)
                assert await next_text(ws, "localres", value=0.7) == {
                    "type": "localres", "action": "level", "value": 0.7}

        run_client(scenario)


def exercise_a_domain_change_patches_the_replay_and_broadcasts():
    """The color range lives beside the level in the payload header: patch and tell."""
    import struct

    with session() as live:
        payload = _localres_payload()
        live.show_localres_grid(payload)
        live.set_localres_domain(4.2, 7.0)

        async def scenario():
            async with client(live) as ws:
                message = await next_binary(ws, tag=7)
                iso, lo, hi = struct.unpack_from("<fff", message, 4)
                assert abs(iso - 1.5) < 1e-6, "the domain patch disturbed the level"
                assert (round(lo, 2), round(hi, 2)) == (4.2, 7.0), (lo, hi)
                assert message[20:] == payload[16:], "the domain patch disturbed the grids"

                # The pre-connect domain command rides the outbox flush — the
                # reconnect gap queues rather than drops. Narrow on the new
                # value so the flushed 4.2/7.0 message is skipped, not confused
                # for the live change this line is about.
                live.set_localres_domain(5.0, 9.0)
                assert await next_text(ws, "localres", lo=5.0) == {
                    "type": "localres", "action": "domain", "lo": 5.0, "hi": 9.0}

        run_client(scenario)


def exercise_the_downsample_factor_arrives_before_the_grids():
    """The factor must be in place when the payload's first build runs.

    A reloading client rebuilds the colored surface from the replayed payload the moment
    it arrives; a factor replayed after it would rebuild at the wrong resolution first
    and correct itself a beat later. So the replay sends the factor ahead of the payload,
    and the client stores it even before any grids exist.
    """
    with session() as live:
        payload = _localres_payload()
        live.show_localres_grid(payload)
        live.set_localres_downsample(4)

        async def scenario():
            async with client(live) as ws:
                first = await next_text(ws, "localres")
                assert first == {"type": "localres", "action": "downsample", "value": 4}, (
                    "the factor did not precede the payload: %r" % (first,))
                message = await next_binary(ws, tag=7)   # the payload follows
                assert message[20:] == payload[16:]

                live.set_localres_downsample(2)          # a live change broadcasts too
                # Narrow on the new value: the pre-connect downsample(4) also
                # flushes from the reconnect outbox, and it arrives first.
                assert await next_text(ws, "localres", value=2) == {
                    "type": "localres", "action": "downsample", "value": 2}

        run_client(scenario)


def exercise_the_viewport_can_report_the_coloring_drawn():
    """localres-shown flows viewport -> python, releasing the app's busy hold.

    Streaming the payload finishes long before the browser's build does, so "ready" is
    the client's acknowledgement, not the send -- without it the app dropped its busy
    indicator ~15 s before the surface existed.
    """
    fired = []
    with session() as live:
        live.on_localres_shown(lambda: fired.append(True))

        async def scenario():
            async with client(live) as ws:
                await ws.send(json.dumps({"type": "localres-shown"}))
                assert await eventually(lambda: fired), "the ack never reached the handler"

        run_client(scenario)
    assert fired


def exercise_stop_cancels_sends_parked_on_a_dead_socket():
    """Closing the app must not leave broadcast tasks pending.

    Broadcasts are fire-and-forget tasks, and when the app closes the embedded page goes
    away without a clean WebSocket close -- a queued send parks on ``websocket.send``
    forever. Before _shutdown canceled them, loop.close() destroyed each one and asyncio
    printed "Task was destroyed but it is pending!" per message queued at exit.
    """
    import time

    class StallingSocket:
        """A client whose send never completes -- the dead-page socket, distilled."""

        def __init__(self):
            self.parked = threading.Event()   # set once the send coroutine is running
            self.canceled = False

        async def send(self, data):
            self.parked.set()
            try:
                await asyncio.Event().wait()          # parks forever, like a full buffer
            except asyncio.CancelledError:
                self.canceled = True
                raise

    with session() as live:
        stalled = StallingSocket()
        live._clients.add(stalled)
        live.set_volume_visible("vol30", False)        # queues a send that will park
        assert stalled.parked.wait(timeout=10), "the broadcast never reached the socket"
        time.sleep(0.05)  # let it settle onto the forever-await before stopping
    # session() exits -> stop() -> _shutdown cancels the parked send before loop.close().
    assert stalled.canceled, "stop() left a parked send to be destroyed pending"


def exercise_an_open_clip_is_not_replayed():
    """Restoring a clip that clips nothing is shader cost for no effect.

    The stored-clip replay only carries closed clips. The reconnect-gap outbox
    does flush the close-then-open history — which is fine as long as the wire
    ends open, so that ordering is what this asserts.
    """
    with session() as live:
        live.set_clip(0.2, 0.8, ref="vol10")
        live.set_clip(0.0, 1.0, ref="vol10")                   # opened again

        async def scenario():
            async with client(live) as ws:
                clips = []
                while True:
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        break
                    if isinstance(message, str):
                        event = json.loads(message)
                        if event.get("type") == "clip" and event.get("ref") == "vol10":
                            clips.append(event)
                assert not clips or (
                    clips[-1]["front"] == 0.0 and clips[-1]["back"] == 1.0), clips

        run_client(scenario)


# -- screenshots --------------------------------------------------------------


def request_screenshot(live, into, timeout):
    """Call ``screenshot`` from another thread, since it blocks for the answer."""
    def ask():
        into["png"] = live.screenshot(timeout=timeout)

    caller = threading.Thread(target=ask)
    caller.start()
    return caller


def exercise_a_screenshot_round_trips():
    """The scene only exists in the browser, so the picture is taken there and comes
    back over the wire -- which is what makes this work for a remote viewer too."""
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n fake").decode()
    result = {}

    with session() as live:
        async def scenario():
            async with client(live) as ws:
                caller = request_screenshot(live, result, timeout=5)
                request = await next_text(ws, "screenshot")
                assert "reqId" in request              # answers are matched by request id
                await ws.send(json.dumps({
                    "type": "screenshot-result", "reqId": request["reqId"],
                    "dataUri": "data:image/png;base64,%s" % png}))
                caller.join(timeout=5)

        run_client(scenario)

    assert result["png"] == b"\x89PNG\r\n\x1a\n fake"          # decoded from the data URI


def exercise_a_screenshot_survives_a_large_image():
    """A real screenshot is megabytes: a 1640x1280 PNG is around 700 kB, and base64 in
    JSON inflates it by a third.

    The websockets default caps a message at 1 MiB and answers an oversized one by
    closing the connection with 1009 -- which killed the whole live session, not just the
    picture.
    """
    import websockets

    big = base64.b64encode(b"\x89PNG" + b"\x00" * (3 * 1024 * 1024)).decode()
    result = {}

    with session() as live:
        async def scenario():
            # max_size=None on the *client* too: this end has the same default cap.
            async with websockets.connect(url_for(live), max_size=None) as ws:
                await ws.recv()                                # topology
                caller = request_screenshot(live, result, timeout=15)
                request = await next_text(ws, "screenshot")
                await ws.send(json.dumps({
                    "type": "screenshot-result", "reqId": request["reqId"],
                    "dataUri": "data:image/png;base64,%s" % big}))
                caller.join(timeout=15)
                assert ws.state.name == "OPEN"                 # still usable afterwards

        run_client(scenario)

    assert result["png"] is not None
    assert len(result["png"]) > 3 * 1024 * 1024


def exercise_a_screenshot_returns_none_when_nobody_answers():
    """No viewer connected means no picture, rather than hanging forever."""
    with session() as live:
        assert live.screenshot(timeout=0.3) is None


def exercise_commands_sent_in_the_reconnect_gap_are_flushed_on_connect():
    """A reload disconnects the page and attaches a fresh client; commands issued
    in between used to drop silently -- the server thought they were sent while
    the page kept its old draw. They queue and flush to the next client now."""
    with session() as live:
        live.set_volume_iso("vol2", 3.5)
        live.set_volume_opacity("vol1", 0.5)   # not stored state: outbox only

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "volume_iso", ref="vol2") == {
                    "type": "volume_iso", "ref": "vol2", "value": 3.5}
                assert await next_text(ws, "volume_opacity", ref="vol1") == {
                    "type": "volume_opacity", "ref": "vol1", "opacity": 0.5}

        run_client(scenario)


def exercise_requests_sent_in_the_gap_are_not_replayed():
    """A ping/screenshot carries a reqId and a waiter that times out; flushing it
    on reconnect would re-run the request for an answer nobody is collecting."""
    with session() as live:
        live._send_control({"type": "ping", "reqId": 77777})
        live.set_volume_opacity("vol1", 0.5)   # queued right after; the marker

        async def scenario():
            async with client(live) as ws:
                seen = []
                while True:
                    event = await next_text(ws)
                    seen.append(event.get("type"))
                    if event.get("type") == "volume_opacity":
                        break
                assert "ping" not in seen, seen

        run_client(scenario)


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
