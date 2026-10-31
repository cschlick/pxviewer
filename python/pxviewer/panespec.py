"""Pane spec: the Appearance pane's rows as serializable data.

A row is ``(kind, params)``; ``params`` carries state plus *declarative*
setters — ``{"verb": "set_volume_iso"}`` — rather than Python closures, so
the spec travels as JSON to any renderer. Renderers share one piece of
knowledge the spec does not spell out: each kind's binding contract
(a "sphere" row's on_pick passes ``(mode, radius)``, a "clip" row's setter
takes a ``(front, back)`` pair, and so on). Verb names, options, values and
tooltips all come from the spec — that is the part that must not drift.

``resolve()`` turns a declarative setter back into the callable a Qt row
builder expects; a web renderer calls the same verb over the wire.
"""

from __future__ import annotations

_STYLE_OPTIONS = [("Surface", "surface"),
                  # chickenwire — the crystallographer's map "mesh" (edges only)
                  ("Mesh", "mesh")]

_DOWNSAMPLE_OPTIONS = [("Full", 1), ("2\u00d7", 2), ("4\u00d7", 4),
                       ("8\u00d7", 8)]


def resolve(app, obj_id, spec, sources=None):
    """Resolve ``{"verb": ..., "extra": ...}`` to a callable.

    The callable passes through whatever values the row's binding contract
    delivers (single value or ``(front, back)`` pair — ``bind: "pair"``
    spreads the pair). ``sources`` lets compound rows resolve named row-side
    values (e.g. a box row's ``center``) through the same hook; renderers
    that keep widgets side-local can pass a getter here.
    """
    if spec is None:
        return None
    verb = spec["verb"]
    extra = spec.get("extra") or {}

    def _call(*values):
        if len(values) == 1 and spec.get("bind") == "pair":
            values = tuple(values[0])
        return getattr(app, verb)(obj_id, *values, **extra)
    return _call


def volume_pane_rows(vid, it):
    """The volume Appearance pane spec for ``vid`` — serializable as-is.

    ``it`` is the item dict the pane already maintains merged with
    ``volume_appearance()`` output; a remote renderer would feed it the same
    shape. The only non-JSON field a renderer must substitute is behavior
    hidden behind a verb name (e.g. ``set_volume_color_or_coloring`` — the
    localres-vs-flat-color conditional lives in AppCore, not the spec).
    """
    rows = [
        ("combo", {"label": "Style", "options": _STYLE_OPTIONS,
                   "value": it.get("style"),
                   "setter": {"verb": "set_volume_style"}, "record": "style"}),
        ("combo", {"label": "Downsample", "options": _DOWNSAMPLE_OPTIONS,
                   "value": int(it.get("localres_downsample") or 1),
                   "setter": {"verb": "set_volume_downsample"},
           "record": "localres_downsample"}),
        ("color", {"value": ("localres" if it.get("color_by_resolution")
                             else it.get("color")),
                   "setter": {"verb": "set_volume_color_or_coloring"},
           "record": "color",
                   "themes": ([("Local resolution", "localres")]
                              if it.get("resolution_map") else None),
                   "title": "Map color"}),
        ("opacity", {"label": "Opacity", "value": it.get("opacity"),
                     "setter": {"verb": "set_volume_opacity"}, "record": "opacity"}),
        ("iso", {"label": "Iso (sigma)", "value": it.get("iso"),
           "max_sigma": it.get("max_sigma"),
                 "setter": {"verb": "set_volume_iso"}, "record": "iso"}),
        ("clip", {"label": "Clip slab", "value": it.get("clip"),
                  "setter": {"verb": "set_volume_clip", "bind": "pair"},
           "record": "clip"}),
        ("sphere", {"label": "Clip sphere", "state": it.get("sphere"),
            "allow_selection": False,
                    "on_pick": {"verb": "set_volume_sphere"},
                    "on_radius": {"verb": "set_volume_sphere",
                                  "extra": {"refresh": False}}}),
        ("box", {"label": "Clip box", "state": it.get("box"),
                 "on_pick": {"verb": "set_volume_box"},
                 "on_radius": {"verb": "set_volume_box"}}),
        ("mask", {"label": "Mask radius", "value": it.get("mask_radius"),
                  "setter": {"verb": "set_volume_mask"}, "record": "mask_radius"}),
    ]
    if it.get("color_by_resolution"):
        # The coloring's own settings, shown only while "Local resolution" is
        # the selected coloring (the Color dropdown is the switch; this panel
        # is its detail) — the shared value-scale builder, so the map's range
        # control is the identical widget a model's B-factor coloring gets.
        rows.append(("value_scale", {
            "title": "Local resolution",
            "domain": it.get("localres_domain"), "unit": " \u00c5",
            "setter": {"verb": "set_localres_domain", "bind": "pair"},
            "on_fit": {"verb": "fit_localres_domain"},
            "on_reset": {"verb": "reset_localres_domain"},
            "fit_label": "Fit to surface",
            "fit_tip": "Span the ramp over the resolution values inside the "
                       "current contour \u2014 what is actually on screen."}))
    return rows


_REP_OPTIONS = [("Cartoon", "cartoon"), ("Ball & stick", "ball-and-stick"),
                ("Spacefill", "spacefill"), ("Surface", "surface")]

# The model's Color row: Mol* themes and attribute colorings ride one dropdown
# in the Qt pane (desktop.py _MODEL_COLOR_OPTIONS) — same list here so both
# renderers offer the same choices.
_MODEL_COLOR_OPTIONS = [
    ("Default", None),
    ("By element", "element-symbol"),
    ("By chain", "chain-id"),
    ("By secondary structure", "secondary-structure"),
    ("By residue", "residue-name"),
    ("By hydrophobicity", "hydrophobicity"),
    ("By B-factor", "bfactor"),
    ("By occupancy", "occupancy"),
]


def model_pane_rows(mid, it):
    """The model Appearance pane spec for ``mid`` — serializable as-is."""
    rows = [
        ("check", {"label": "Visible", "value": it.get("visible", True),
                   "setter": {"verb": "set_model_visible"},
                   "record": "visible"}),
        ("combo", {"label": "Representation", "options": _REP_OPTIONS,
                   "value": it.get("rep") or "cartoon",
                   "setter": {"verb": "set_model_representation"},
                   "record": "rep"}),
        ("combo", {"label": "Color", "options": _MODEL_COLOR_OPTIONS,
                   "value": it.get("color"),
                   "setter": {"verb": "set_model_color"},
                   "record": "color"}),
        ("clip", {"label": "Clip slab", "value": it.get("clip"),
                  "setter": {"verb": "set_model_clip", "bind": "pair"},
                  "record": "clip"}),
        ("sphere", {"label": "Clip sphere", "state": it.get("sphere"),
                    "allow_selection": True,
                    "on_pick": {"verb": "set_model_sphere"},
                    "on_radius": {"verb": "set_model_sphere",
                                  "extra": {"refresh": False}}}),
    ]
    conformers = it.get("conformers") or []
    if len(conformers) > 1:
        rows.insert(2, ("combo", {"label": "Conformer", "options": conformers,
                                  "value": it.get("conformer"),
                                  "setter": {"verb": "set_model_conformer"}}))
    if it.get("attribute") or it.get("value_domain"):
        rows.append(("value_scale", {
            "title": it.get("attribute") or "Values",
            "domain": it.get("value_domain"), "unit": "",
            "setter": {"verb": "set_model_value_domain", "bind": "pair"},
            "on_fit": {"verb": "fit_model_value_domain"},
            "on_reset": {"verb": "reset_model_value_domain"},
            "fit_label": "Fit to values",
            "fit_tip": "Span the ramp over the coloring's value range."}))
    return rows


def pane_rows(kind, oid, it):
    """Dispatch on object kind — the spec a renderer asks for by object id."""
    if kind == "model":
        return model_pane_rows(oid, it)
    if kind == "volume":
        return volume_pane_rows(oid, it)
    return []


def objects_list(app):
    """The Loaded pane's object list — kind/id/name/visible/active per entry."""
    objs = [{"id": m["id"], "kind": "model", "name": m.get("name") or m["id"],
             "visible": m.get("visible", True),
             "active": m["id"] == app._active_model_id}
            for m in app._models if not m.get("is_resolution")]
    objs += [{"id": v["id"], "kind": "volume",
              "name": v.get("name") or v["id"],
              "visible": v.get("visible", True), "active": False}
             for v in app._volumes if not v.get("is_resolution")]
    return objs
