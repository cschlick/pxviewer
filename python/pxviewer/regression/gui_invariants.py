"""Invariants that must hold after any GUI action — the bank a fuzzer asserts.

The value of driving the app randomly is entirely in what you check afterwards: almost
every GUI bug found by hand this cycle kept the app running and just left it *wrong*
(stray windows, a control session pointed at a socket nobody was listening on, focus on
an object that had been removed). Each check here is one of those failure modes turned
into an assertion, so a random walk that reaches the state trips it.

``assert_viewer_consistent(app)`` runs the whole bank. It is written to work headless,
against a ``DesktopApp`` whose webapp has been started.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, List


def assert_viewer_consistent(app: Any, *, check_windows: bool = True) -> None:
    """Assert every invariant. Raises AssertionError naming the first that fails."""
    if app is None:
        raise AssertionError("viewer app is required")
    if not isinstance(check_windows, bool):
        raise ValueError("check_windows must be bool, got %r" % (check_windows,))
    try:
        _ids_are_unique(app)
        _groups_are_consistent(app)
        _focus_is_valid(app)
        _active_model_is_valid(app)
        _control_session_is_reachable(app)
        _derived_queries_point_at_live_objects(app)
        _summary_round_trips(app)
        _appearance_values_are_well_formed(app)
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(
            "viewer app state is malformed: %s: %s" %
            (type(exc).__name__, exc)) from exc
    if check_windows:
        assert_no_stray_windows(app)


def _entries(app):
    try:
        entries = (list(app._models), list(app._volumes),
                   list(app._reflections))
    except (AttributeError, TypeError) as exc:
        raise AssertionError("viewer app must expose object registries") from exc
    for rows in entries:
        for row in rows:
            if not isinstance(row, Mapping) or \
                    not isinstance(row.get("id"), str) or not row["id"]:
                raise AssertionError("object registry row has no string id: %r"
                                     % (row,))
    return entries


def _ids_are_unique(app) -> None:
    models, volumes, reflections = _entries(app)
    ids = [e["id"] for e in models + volumes + reflections]
    assert len(ids) == len(set(ids)), f"duplicate object ids: {ids}"


def _groups_are_consistent(app) -> None:
    models, volumes, reflections = _entries(app)
    members: dict = {}
    for e in models + volumes + reflections:
        gid = e.get("group")
        if gid is not None:
            members.setdefault(gid, []).append(e["id"])
            assert gid in app._groups, f"object {e['id']} in unknown group {gid}"
    # No orphan groups: an empty group should have been pruned.
    for gid in app._groups:
        assert members.get(gid), f"group {gid} has no members but was not pruned"
        # If cctbx paired the group, its map is offered for masking/minimize only with a
        # model present — the pairing is meaningless otherwise.
        mmm = app.group_mmm(gid)
        if mmm is not None:
            assert mmm.model() is not None, f"group {gid} has a manager but no model"


def _focus_is_valid(app) -> None:
    kind, ident = app._controls._focused
    if ident is None:
        return
    entry = {"model": app._model_entry, "volume": app._volume_entry,
             "reflections": app._reflection_entry,
             "marker": app._marker_entry,
             # A negative-contour row carries its map's id.
             "negative": app._volume_entry}.get(kind, lambda _i: None)(ident)
    assert entry is not None, f"focused {kind} {ident} no longer exists"
    if kind == "negative":
        # ...and the pane edits a contour, so the map must still draw one. A map that
        # stopped being a difference map leaves this pane editing nothing.
        assert entry.get("negative_color"), (
            f"focused the negative contour of {ident}, which draws only one contour")


def _active_model_is_valid(app) -> None:
    if app._active_model_id is not None:
        assert app._model_entry(app._active_model_id) is not None, \
            f"active model {app._active_model_id} no longer exists"
    # A focused *model* must be the active one (focusing a model activates it).
    kind, ident = app._controls._focused
    if kind == "model" and ident is not None:
        assert app._active_model_id == ident, \
            f"model {ident} is focused but active model is {app._active_model_id}"


def _control_session_is_reachable(app) -> None:
    """Volume commands ride the control session, and the page connects to the sockets the
    viewport put in the page — every model (hiding is a render skip, not a drop, so all stay
    connected). A control session the page is not listening on means volume controls silently
    do nothing — the hidden-model bug."""
    control = app._control_session()
    if control is None:
        return
    if control is app._dummy:
        return
    reachable = {m["session"] for m in app._models}
    assert control in reachable, \
        "control session is not a socket the viewport is connected to"


def _derived_queries_point_at_live_objects(app) -> None:
    """The helpers the UI asks about state must never name a removed object."""
    for m in app._models:
        app.map_for_model(m["id"])  # must not raise / must resolve
    for v in app._volumes:
        app.can_mask_volume(v["id"])
    phasable = app.models_for_phasing()
    live_ids = {m["id"] for m in app._models}
    assert all(m["id"] in live_ids for m in phasable), "models_for_phasing named a ghost"
    pair_models, pair_volumes = app.pairable()
    assert all(m["id"] in live_ids for m in pair_models)
    vol_ids = {v["id"] for v in app._volumes}
    assert all(v["id"] in vol_ids for v in pair_volumes)


def _summary_round_trips(app) -> None:
    """Every id the Loaded tree publishes resolves to a real entry, and the tree can be
    rebuilt from it without error."""
    summary = app._loaded_summary()
    resolve = {"model": app._model_entry, "volume": app._volume_entry,
               "reflections": app._reflection_entry, "marker": app._marker_entry,
               # A difference map's negative contour is its own row, carrying the id of
               # the map it is drawn from -- so it resolves to that map's entry.
               "negative": app._volume_entry}
    for item in summary["items"]:
        assert resolve[item["kind"]](item["id"]) is not None, \
            f"summary lists {item['kind']} {item['id']} which does not exist"
        if item["kind"] == "negative":
            entry = app._volume_entry(item["id"])
            assert entry.get("negative_color"), (
                f"a negative-contour row for {item['id']}, which draws only one contour")
            assert item["pinned_to"] == item["id"], "it did not nest under its map"
    group_ids = {g["id"] for g in summary["groups"]}
    assert group_ids == set(app._groups), "summary groups disagree with the registry"
    # Rebuilding the tree from the summary must not raise.
    app._controls._on_loaded_changed(summary)


def _well_formed_clip(clip) -> bool:
    if isinstance(clip, (str, bytes, bytearray, Mapping)):
        return False
    try:
        front_raw, back_raw = clip
    except (TypeError, ValueError):
        return False
    if isinstance(front_raw, (bool, str, bytes, bytearray, complex)) or \
            isinstance(back_raw, (bool, str, bytes, bytearray, complex)):
        return False
    try:
        front, back = float(front_raw), float(back_raw)
    except (TypeError, ValueError):
        return False
    return (math.isfinite(front) and math.isfinite(back)
            and 0.0 <= front <= back <= 1.0)


def _appearance_values_are_well_formed(app) -> None:
    """The knobs stay in range. A slider or handler that writes a bad value — opacity
    over 1, a clip with front past back, a negative radius — would draw wrong or wedge
    the control, so it should never reach the entry in the first place."""
    for v in app._volumes:
        assert v["iso"] >= 0, f"volume {v['id']} iso {v['iso']} < 0"
        assert 0.0 <= v["opacity"] <= 1.0, f"volume {v['id']} opacity {v['opacity']} out of range"
        assert _well_formed_clip(v["clip"]), f"volume {v['id']} clip {v['clip']} malformed"
        sph = app._sphere_state(v)
        assert sph["mode"] in ("off", "selection", "view", "point"), (
            f"volume {v['id']} sphere mode {sph['mode']!r}")
        assert sph["radius"] is None or sph["radius"] > 0, (
            f"volume {v['id']} sphere radius {sph['radius']}")
        if sph["mode"] == "off":
            assert sph["radius"] is None, (
                f"volume {v['id']} sphere {sph} — 'off' carries no radius")
        # "selection" may also sit radius-None — armed, dormant until a
        # selection lands. And bounding is one setting for every map only for
        # maps still following it: a map's own Sphere row is a legitimate
        # per-map override, so radius == view_radius is not an invariant here.
        if v.get("negative_color"):
            assert 0.0 <= v["negative_opacity"] <= 1.0, (
                f"volume {v['id']} negative_opacity {v['negative_opacity']} out of range")
            assert v["negative_iso"] is None or v["negative_iso"] >= 0, (
                f"volume {v['id']} negative_iso {v['negative_iso']} < 0")
        assert v["mask_radius"] is None or v["mask_radius"] > 0, \
            f"volume {v['id']} mask_radius {v['mask_radius']}"
    for m in app._models:
        assert _well_formed_clip(m["clip"]), f"model {m['id']} clip {m['clip']} malformed"


# -- widget-level -------------------------------------------------------------

def stray_windows(app) -> List[Any]:
    """Parentless, visible input controls — which should never be top-level windows.

    Orphaning a still-visible widget (setParent(None)) turns it into a floating window;
    this is how a rebuilt Appearance pane spawned stray combo-box windows. Input controls
    are unambiguous: unlike a QWidget container (which the app's real windows are), a
    combo/slider/line-edit/button has no business being a window of its own.
    """
    if app is None:
        raise AssertionError("viewer app is required")
    from PySide6.QtWidgets import (
        QAbstractButton, QAbstractSlider, QApplication, QComboBox, QLineEdit,
    )

    kinds = (QComboBox, QAbstractSlider, QLineEdit, QAbstractButton)
    return [w for w in QApplication.topLevelWidgets()
            if isinstance(w, kinds) and w.parent() is None and w.isVisible()]


def assert_no_stray_windows(app) -> None:
    strays = stray_windows(app)
    assert not strays, "stray top-level widgets: " + ", ".join(
        f"{type(w).__name__}" for w in strays)
