"""Overlays drawn over the structure: interactions, clashes and probe dots.

All three share a shape worth pinning once. Each is validated in Python before it reaches
the wire -- an index out of range or an unknown interaction kind is a clear error rather
than an overlay that silently draws nothing -- and each is **replayed to a client that
connects later**, because a viewport reload must not quietly lose what was drawn.
"""

from __future__ import absolute_import, division, print_function

import struct
import sys

from libtbx.test_utils import raises

from pxviewer.regression.tst_utils import _exercise_selected, have, skip

if not have("websockets", "numpy"):
    skip("websockets / numpy not available")

from pxviewer.regression.live_harness import (       # noqa: E402
    TAG_DOTS, client, next_text, run_client, session)


# -- the structure itself -----------------------------------------------------


def exercise_hiding_the_structure_reaches_the_client():
    """A render skip, so it is a command rather than a scene change."""
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_structure_visible(False)
                # A coordinate frame may arrive first, so take the next *control* message.
                assert await next_text(ws, "structure_visible") == {
                    "type": "structure_visible", "value": False}

        run_client(scenario)


# -- interactions -------------------------------------------------------------


def exercise_interactions_from_a_mapping_reach_the_client():
    """Aliases are normalized to canonical Mol* kinds, and indices are left alone."""
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_interactions({"h-bond": [(0, 1)], "salt-bridge": [(2, 3)]})
                event = await next_text(ws, "interactions")
                assert event["action"] == "set"
                assert {"kind": "hydrogen-bond", "a": 0, "b": 1} in event["contacts"]
                assert {"kind": "ionic", "a": 2, "b": 3} in event["contacts"]

        run_client(scenario)


def exercise_interactions_accept_tuple_and_dict_forms():
    """Both spellings normalize to the same contact, so callers need not care."""
    with session() as live:
        from_tuples = live.set_interactions([("hydrogen-bond", 0, 1, "backbone")])
        assert from_tuples == [{"kind": "hydrogen-bond", "a": 0, "b": 1,
                                "description": "backbone"}]
        from_dicts = live.set_interactions([{"kind": "hydrophobic", "a": 1, "b": 2}])
        assert from_dicts == [{"kind": "hydrophobic", "a": 1, "b": 2}]


def exercise_interactions_reject_a_bad_index_or_kind():
    """Either would reach the viewer and draw nothing, with nothing said about why."""
    with session() as live:
        live.set_interactions({"hydrogen-bond": [(0, 1)]})
        before = list(live._interactions_contacts)
        for payload in (
            {"hydrogen-bond": [(0, 999)]},
            {"hydrogen-bond": [(0, 0)]},
            {"hydrogen-bond": ["12"]},
            [("not-a-bond", 0, 1)],
            [("hydrogen-bond", 0, 1.9)],
        ):
            with raises(ValueError):
                live.set_interactions(payload)
        assert live._interactions_contacts == before


def exercise_clearing_interactions_reaches_the_client():
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_interactions({"hydrogen-bond": [(0, 1)]})
                await next_text(ws, "interactions", action="set")
                live.clear_interactions()
                assert await next_text(ws, "interactions") == {
                    "type": "interactions", "action": "clear"}

        run_client(scenario)


def exercise_interactions_are_replayed_to_a_late_client():
    with session() as live:
        live.set_interactions({"hydrogen-bond": [(0, 1)]})      # before anyone connects

        async def scenario():
            async with client(live) as ws:
                event = await next_text(ws, "interactions")
                assert event["action"] == "set"
                assert event["contacts"] == [{"kind": "hydrogen-bond", "a": 0, "b": 1}]

        run_client(scenario)


def exercise_computed_interactions_are_a_toggle():
    """Mol* computes these itself, so the session only says whether to show them."""
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_computed_interactions(True)
                assert await next_text(ws, "computed-interactions") == {
                    "type": "computed-interactions", "visible": True}
                live.hide_computed_interactions()
                assert await next_text(ws, "computed-interactions") == {
                    "type": "computed-interactions", "visible": False}

        run_client(scenario)


def exercise_computed_interactions_are_replayed_to_a_late_client():
    with session() as live:
        live.show_computed_interactions()

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "computed-interactions") == {
                    "type": "computed-interactions", "visible": True}

        run_client(scenario)


# -- clashes ------------------------------------------------------------------


def exercise_clashes_are_validated_and_deduped():
    """A clash is unordered, so (0, 2) and (2, 0) are one pair -- drawing both would
    double the markers on every clash in the structure."""
    with session() as live:
        assert live.set_clashes([(0, 2), (2, 0), {"a": 1, "b": 3}]) == [(0, 2), (1, 3)]

        with raises(ValueError) as e:
            live.set_clashes([(0, 99)])
        assert "out of range" in str(e.value)

        with raises(ValueError) as e:
            live.set_clashes([(1, 1)])
        assert "two distinct atoms" in str(e.value)

        before = list(live._clashes)
        for payload in (["12"], [(0, 1.9)]):
            with raises(ValueError):
                live.set_clashes(payload)
        assert live._clashes == before


def exercise_clashes_reach_the_client_and_can_be_cleared():
    with session() as live:
        async def scenario():
            async with client(live) as ws:
                live.set_clashes([(0, 2)])
                assert await next_text(ws, "clashes") == {
                    "type": "clashes", "action": "set", "pairs": [{"a": 0, "b": 2}]}
                live.clear_clashes()
                assert await next_text(ws, "clashes") == {
                    "type": "clashes", "action": "clear"}

        run_client(scenario)


def exercise_clashes_are_replayed_to_a_late_client():
    with session() as live:
        live.set_clashes([(0, 2)])

        async def scenario():
            async with client(live) as ws:
                assert await next_text(ws, "clashes") == {
                    "type": "clashes", "action": "set", "pairs": [{"a": 0, "b": 2}]}

        run_client(scenario)


# -- probe dots ---------------------------------------------------------------


def exercise_invalid_probe_dots_and_channels_are_rejected():
    """A malformed dot is binary garbage the page cannot name; a new channel would be
    an overlay nothing knows how to clear."""
    with session() as live:
        for dots in (
            None,
            "dots",
            [{"loc": (0, 0, 0)}],
            [((float("nan"), 0, 0), (0, 0, 0), (0, 255, 0))],
            [(("0", 0, 0), (0, 0, 0), (0, 255, 0))],
            [((0, 0, 0), "123", (0, 255, 0))],
            [((0, 0, 0), (0, 0, 0), (True, 0, 0))],
            [((0, 0, 0), (0, 0, 0), (0.5, 0, 0))],
            [((0, 0, 0), (0, 0, 0), (300, 0, 0))],
        ):
            with raises(ValueError):
                live.show_probe_dots(dots)
        for channel in (7, "1", 0.9, True):
            with raises(ValueError):
                live.show_probe_dots(
                    [((0, 0, 0), (0, 0, 0), (0, 255, 0))], channel=channel)
            with raises(ValueError):
                live.clear_probe_dots(channel=channel)
        assert live._probe_dots_payloads == {}


def exercise_nonfinite_primitive_opacity_is_rejected():
    """The option becomes a primitive's replay state, so validate before storing it."""
    with session() as live:
        before = dict(live._primitives)
        for opacity in (float("nan"), -0.1, 1.1):
            with raises(ValueError):
                live.add_angle(0, 1, 2, opacity=opacity)
            with raises(ValueError):
                live.add_dihedral(0, 1, 2, 3, opacity=opacity)
        assert live._primitives == before


def exercise_probe_dot_channels_are_independent():
    """Contacts and clashes are two overlays keyed by channel, so showing or clearing
    one must not disturb the other -- the Clashes tab toggles them separately."""
    from pxviewer.live import PROBE_CLASHES, PROBE_CONTACTS, _TAG_DOTS

    assert _TAG_DOTS == TAG_DOTS          # the harness mirrors the tag; keep them agreed

    with session() as live:
        live.show_probe_dots([((0, 0, 0), (0, 0, 0), (0, 255, 0))],
                             channel=PROBE_CONTACTS)
        live.show_probe_dots([((1, 0, 0), (1.2, 0, 0), (255, 0, 0))],
                             channel=PROBE_CLASHES)
        assert set(live._probe_dots_payloads) == {PROBE_CONTACTS, PROBE_CLASHES}

        # The payload leads with [tag][channel], so the client can route it.
        tag, channel = struct.unpack(
            "<II", live._probe_dots_payloads[PROBE_CLASHES][:8])
        assert tag == TAG_DOTS
        assert channel == PROBE_CLASHES

        live.clear_probe_dots(channel=PROBE_CLASHES)
        assert set(live._probe_dots_payloads) == {PROBE_CONTACTS}
        live.clear_probe_dots()                                  # every channel
        assert live._probe_dots_payloads == {}


def exercise_markup_payloads_are_validated_before_the_wire():
    """Validation markup is a schema, not whatever JSON-ish object a caller had:
    malformed channels, kinds, colors, geometry and display flags must fail
    before a corrupt overlay becomes replay state."""
    valid = [{"kind": "dots", "name": "dots", "color": [0, 255, 0],
              "points": [[0, 1, 2]]}]
    with session() as live:
        assert live.show_markup(10, valid) == 1
        for channel in (True, 10.5, -1, "10"):
            with raises(ValueError):
                live.show_markup(channel, valid)
        for primitives in (
            valid[0], "dots", 1,
            [{"kind": "nonsense", "name": "x", "color": [0, 0, 0]}],
            [{"kind": "dots", "name": "x", "color": "green", "points": []}],
            [{"kind": "dots", "name": "x", "color": [0, 255, 0],
              "points": [[0, 1, float("nan")]]}],
            [{"kind": "dots", "name": "x", "color": [0, 255, 0],
              "points": [[0, 1]]}],
            [{"kind": "vectors", "name": "x", "color": [0, 255, 0],
              "segments": ["not a segment"]}],
            [{"kind": "balls", "name": "x", "color": [0, 255, 0],
              "balls": [[[0, 0, 0], -1]]}],
            [{"kind": "triangles", "name": "x", "color": [0, 255, 0],
              "triangles": [[[0, 0, 0], [1, 0, 0]]]}],
            [{"kind": "dots", "name": "x", "color": [0, 255, 0],
              "points": [], "alpha": 2}],
            [{"kind": "vectors", "name": "x", "color": [0, 255, 0],
              "segments": [], "width": "wide", "off": "yes"}],
        ):
            with raises(ValueError):
                live.show_markup(10, primitives)
        assert live.show_markup(10, []) == 0


def exercise_rejected_representations_do_not_clear_or_advance_state():
    """A replace operation still has to validate first: a bad rep spec must not
    erase the standing stack or consume the next representation/attribute id."""
    with session() as live:
        live.add_representation("ball_and_stick", id="base")
        before = (
            dict(live._representations), live._representation_counter,
            live._attribute_counter, dict(live._attribute_payloads))
        calls = (
            lambda: live.set_representation("nonsense"),
            lambda: live.set_representation("spacefill", id=1),
            lambda: live.set_representation("spacefill", id="base"),
            lambda: live.set_representation("spacefill", color=1),
            lambda: live.set_representation("spacefill", color_value="not-a-color"),
            lambda: live.set_representation(
                "spacefill", carbon_color="not-a-color"),
            lambda: live.set_representation("spacefill", on=[0.9]),
            lambda: live.set_representation("spacefill", opacity=2),
            lambda: live.set_representation(
                "spacefill", params={"clip": float("nan")}),
            lambda: live.add_representation("nonsense"),
            lambda: live.color_by("bfactor", type="nonsense"),
            lambda: live.color_by("bfactor", on=[0.9]),
            lambda: live.color_by("bfactor", id="base"),
            lambda: live.color_by("bfactor", palette=object()),
            lambda: live.color_by("bfactor", domain=(1, 1)),
        )
        for call in calls:
            with raises((TypeError, ValueError)):
                call()
        assert (
            dict(live._representations), live._representation_counter,
            live._attribute_counter, dict(live._attribute_payloads)) == before


def exercise_boolean_controls_do_not_accept_truthy_values():
    """Every public flag is a real bool: a truthy string or 1 must not mutate a
    mode, replay state, representation stack, or primitive registry."""
    with session() as live:
        state = (
            live._structure_visible, dict(live._volume_visibility),
            dict(live._volume_negative_hidden), live._computed_interactions_visible,
            live._localres_visible, live._tug_mode, live._focus_surroundings,
            dict(live._representations), dict(live._primitives),
            live._attribute_counter)
        calls = (
            lambda: live.set_structure_visible("false"),
            lambda: live.set_volume_visible("volume-1", "false"),
            lambda: live.set_volume_negative_visible("volume-1", "false"),
            lambda: live.set_computed_interactions("yes"),
            lambda: live.set_localres_visible("yes"),
            lambda: live.set_tug_mode("yes"),
            lambda: live.set_focus_surroundings("yes"),
            lambda: live.set_marker_mode("yes"),
            lambda: live.select([0], highlight="yes"),
            lambda: live.select([0], focus="yes"),
            lambda: live.focus([0], frame="yes"),
            lambda: live.orient_camera(
                [0, 0, 0], [0, 1, 0], [0, 0, -1], 10, clip="yes"),
            lambda: live.add_distance(0, 1, label="yes"),
            lambda: live.add_angle(0, 1, 2, label="yes"),
            lambda: live.add_dihedral(0, 1, 2, 3, label="yes"),
            lambda: live.color_by([0, 1, 2, 3], replace="no"),
            lambda: live.show_map_box(object(), is_difference="yes"),
        )
        for call in calls:
            with raises(ValueError):
                call()
        assert (
            live._structure_visible, dict(live._volume_visibility),
            dict(live._volume_negative_hidden), live._computed_interactions_visible,
            live._localres_visible, live._tug_mode, live._focus_surroundings,
            dict(live._representations), dict(live._primitives),
            live._attribute_counter) == state


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
