"""Save and restore a view: the scene as JSON, optionally with its data bundled.

A saved view is a *figure file*: one JSON document naming everything a view is
made of — the objects, their representations, colors, clip slab and sphere,
selections and context, visibility, the annotation layers (measurement
primitives and markers), and the camera — plus a sibling ``*.data``
directory holding the coordinates and maps the JSON cannot describe.

``bundle_data`` decides what goes in that directory:

- ``True`` (the default): every object's data travels with the view — models
  materialize as mmCIF (the *current* coordinates, so dragged or minimized
  geometry reproduces exactly), maps write their working-frame copy. The file
  is self-contained and archivable; this is what figure reproduction wants.
- ``False``: objects that came from a file keep a reference (path + size +
  mtime) instead of a copy — twenty figures off one dataset stay twenty small
  JSONs. Anything without an external source still materializes: generated
  demos, computed maps and edited coordinates cannot be re-derived from a
  path, and a reference that cannot resolve is not a view.

Restoring is replay through the same setters the panes drive, in an order
chosen so nothing clobbers what a later step writes: objects load, then their
appearance, then selections, then clip state, then the camera (anything that
focuses would move it — it goes last).
"""

from __future__ import annotations

import json
import math
import operator
import time
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Optional

from .cctbx_io import (
    _normalized_filesystem_path,
    _normalized_input_path,
    _normalized_output_path,
)

VIEW_FORMAT = "pxviewer-view"
VIEW_VERSION = 1
VIEW_SUFFIX = ".pxview.json"


def _data_dir(path: Path) -> Path:
    """The sibling directory a bundled view's data files live in."""
    return path.parent / f"{path.name[:-len('.json')]}.data" \
        if path.name.endswith(".json") else path.parent / f"{path.name}.data"


def _stat(path: Path) -> dict:
    try:
        st = path.stat()
    except OSError:
        return {}
    return {"size": st.st_size, "mtime": st.st_mtime}


# -- save ----------------------------------------------------------------------

def save_view(app, path, *, bundle_data: bool = True) -> dict:
    """Serialize the scene to ``path``; returns the document written.

    ``app`` is the DesktopApp; entries are read off ``_models``/``_volumes``
    directly so a view captures *everything* the scene knows, not just what a
    pane last touched.
    """
    if not isinstance(bundle_data, bool):
        raise ValueError(f"bundle_data must be a bool, got {bundle_data!r}")
    path = _normalized_filesystem_path(path, "view path")
    if path.is_dir():
        raise ValueError(f"view path is a directory: {path}")
    if not str(path).endswith(".json"):
        path = path.with_suffix(VIEW_SUFFIX)
    path = _normalized_output_path(path, "view path")
    data_dir = _data_dir(path)
    objects = []
    for entry in app._models:
        objects.append(_model_spec(app, entry, path, data_dir, bundle_data))
    for entry in app._volumes:
        objects.append(_volume_spec(app, entry, path, data_dir, bundle_data))

    camera = None
    background = None
    control = app._control_session()
    if control is not None:
        try:
            camera = control.camera_state()
        except Exception:
            pass
        try:
            background = control.background_color()
        except Exception:
            pass

    doc = {
        "format": VIEW_FORMAT,
        "version": VIEW_VERSION,
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bundle_data": bundle_data,
        "camera": camera,
        "background": background,
        "active": app._active_model_id,
        "objects": objects,
        # Placed markers are app-level scene state — a figure file that
        # drops them loses part of what it was saved to show (figfuzz l04).
        "markers": [dict(m) for m in app._markers],
    }
    path.write_text(json.dumps(doc, indent=2))
    return doc


def _model_spec(app, entry, path, data_dir, bundle_data) -> dict:
    mid = entry["id"]
    with app._scene_lock:
        selection = sorted(app._scene_selection.get(mid, ()))
    attribute = entry.get("attribute") or {}
    # The live stack is the truth: session.set_representation()/color_by()
    # bypass entry["rep"], which keeps the load-time default — saving that
    # restores the wrong rep. set_/color_by clear-then-insert, so the first
    # spec is always the main layer (context/extra layers append after).
    live = list(getattr(entry.get("session"), "_representations", {}).values())
    rep = live[0]["type"] if live else entry.get("rep")
    # The stack may carry caller-added layers the entry model does not know
    # (session.add_representation/on=... — figfuzz n05). They always append
    # after the app's own stack, which ends at the fixed-id context layer if
    # one exists — locating it beats trusting entry["context_on"], which can
    # outlive the layer (stale after an incompatible rep switch).
    ctx_pos = next((i for i, r in enumerate(live)
                    if r.get("id") == f"context-{mid}"), None)
    n_app = (ctx_pos + 1) if ctx_pos is not None else \
        len(entry.get("reps") or [rep])
    extras = [dict(r) for r in live[n_app:]]
    spec = {
        "kind": "model",
        "id": mid,
        "name": entry["name"],
        "source": _source_spec(entry.get("source")),
        "data": None,
        "visible": bool(entry["visible"]),
        "group": _group_name(app, entry.get("group")),
        "rep": rep,
        "reprs": extras or None,
        "color": entry.get("color"),
        # Serialized, not re-rolled: the palette pick is random per session, so
        # without it a reloaded view could come back a different color.
        "color_default": entry.get("color_default"),
        "attribute": (
            {"name": attribute.get("name"), "domain": attribute.get("domain"),
             "palette": attribute.get("palette")}
            if attribute.get("name") else None),
        "hidden_types": sorted(entry.get("hidden_types") or ()),
        # Indices, not the expression: exact is the point, and
        # _selection_expression declines partial residues anyway.
        "hidden_atoms": sorted(entry.get("hidden_atoms") or ()),
        "clip": list(entry.get("clip") or (0.0, 1.0)),
        "sphere": dict(app._sphere_state(entry)),
        "clip_depth": entry.get("_auto_clip_depth"),
        "interactions": bool(entry.get("interactions")),
        # Summaries only: the cctbx restraint objects are not JSON-able, and the
        # coordinates they produced are already baked into the bundled file.
        "edits": app.model_edits(mid),
        "selection": {"indices": selection,
                      "expression": (app._selection_expression(entry, selection)
                                     if selection else "")},
        "context": bool(entry.get("context_on")),
        # The measurement/label primitives this model's session draws —
        # stored verbatim as the wire "add" messages: groups are i_seqs,
        # which are stable for the same coordinates, and the dicts are
        # already JSON-shaped for the wire.
        "primitives": [
            dict(m) for m in
            getattr(entry.get("session"), "_primitives", {}).values()],
    }
    spec["data"] = _model_data(app, entry, path, data_dir, bundle_data)
    return spec


def _volume_spec(app, entry, path, data_dir, bundle_data) -> dict:
    spec = {
        "kind": "volume",
        "id": entry["id"],
        "name": entry["name"],
        "source": _source_spec(entry.get("source")),
        "data": None,
        "visible": bool(entry["visible"]),
        "group": _group_name(app, entry.get("group")),
        "iso": entry.get("iso"),
        "color": entry.get("color"),
        "opacity": entry.get("opacity"),
        "style": entry.get("style"),
        "clip": list(entry.get("clip") or (0.0, 1.0)),
        "sphere": dict(app._sphere_state(entry)),
        "negative_color": entry.get("negative_color"),
        "iso_kind": entry.get("iso_kind"),
        "negative_iso": entry.get("negative_iso"),
        "negative_visible": entry.get("negative_visible"),
        "negative_opacity": entry.get("negative_opacity"),
        "negative_style": entry.get("negative_style"),
        "mask_radius": entry.get("mask_radius"),
        "position": list(entry["position"]) if entry.get("position") else None,
        "is_resolution": bool(entry.get("is_resolution")),
        "pinned_to": entry.get("pinned_to"),
        "color_by_resolution": bool(entry.get("color_by_resolution")),
        "downsample": int(entry.get("localres_downsample") or 1),
        "box": dict(entry["box"]) if entry.get("box") else None,
    }
    spec["data"] = _volume_data(app, entry, path, data_dir, bundle_data)
    return spec


def _source_spec(source) -> Optional[dict]:
    """The provenance block, freshened with the file's current stat."""
    if not isinstance(source, dict):
        return None
    out = dict(source)
    p = out.get("path")
    if p:
        out.update(_stat(Path(p)))
    return out


def _group_name(app, gid) -> Optional[str]:
    group = app._groups.get(gid) if gid else None
    return group.get("name") if isinstance(group, dict) else None


def _model_data(app, entry, path, data_dir, bundle_data) -> Optional[str]:
    """Where the model's coordinates live, relative to the view file — or None
    when the source reference stands for them."""
    source = entry.get("source") or {}
    dirty = entry.get("_coords_dirty") or entry.get("edits")
    # Only a single-file source can stand in: a group member's own file is not
    # distinguishable from its siblings' (they share the "files" source).
    if (not bundle_data and not dirty
            and source.get("kind") == "file"
            and Path(source.get("path") or "").is_file()):
        return None
    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / f"{entry['id']}.cif"
    app.write_object("model", entry["id"], str(out))
    return f"{data_dir.name}/{out.name}"


def _volume_data(app, entry, path, data_dir, bundle_data) -> Optional[str]:
    source = entry.get("source") or {}
    if (not bundle_data
            and source.get("kind") == "file"
            and Path(source.get("path") or "").is_file()):
        return None
    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / f"{entry['id']}.map"
    # The real map in the viewer's working frame — the same write the display
    # copy takes. A mask stays a mask-radius spec, applied again on restore.
    entry["data"].write_map(str(out), working_frame=True)
    return f"{data_dir.name}/{out.name}"


# -- load ----------------------------------------------------------------------

def _strict_index(value, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an atom index, got {value!r}")
    try:
        index = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be an atom index, got {value!r}") from exc
    if index < 0:
        raise ValueError(f"{label} must be an atom index, got {value!r}")
    return index


def _finite_number(value, label: str) -> float:
    if isinstance(value, (bool, str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return number


def _finite_vec3(value, label: str) -> None:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}") from exc
    if len(values) != 3:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    for item in values:
        _finite_number(item, label)


def _optional_bool(value, label: str) -> None:
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{label} must be a bool, got {value!r}")


def _optional_text(value, label: str, *, required: bool = False) -> None:
    if value is None and not required:
        return
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be non-empty text, got {value!r}")


def _mapping_sequence(value, label: str) -> None:
    if value is None:
        return
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a sequence of mappings")
    try:
        rows = list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence of mappings") from exc
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError(f"{label} must be a sequence of mappings")


def _index_sequence(value, label: str) -> None:
    if value is None:
        return
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a sequence of atom indices")
    try:
        rows = list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence of atom indices") from exc
    for row in rows:
        _strict_index(row, label)


def _encoded_index_set(value, label: str) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an encoded index mapping")
    for key in ("runs", "list"):
        encoded = value.get(key)
        if encoded is None:
            continue
        if isinstance(encoded, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"{label}.{key} must be a sequence")
        try:
            rows = list(encoded)
        except TypeError as exc:
            raise ValueError(f"{label}.{key} must be a sequence") from exc
        if key == "list":
            for row in rows:
                _strict_index(row, f"{label}.list")
        else:
            for row in rows:
                if isinstance(row, (str, bytes, bytearray, Mapping)):
                    raise ValueError(f"{label}.runs must contain index pairs")
                try:
                    pair = tuple(row)
                except TypeError as exc:
                    raise ValueError(
                        f"{label}.runs must contain index pairs") from exc
                if len(pair) != 2:
                    raise ValueError(f"{label}.runs must contain index pairs")
                start, end = (_strict_index(v, f"{label}.runs") for v in pair)
                if start > end:
                    raise ValueError(f"{label}.runs must be ascending index pairs")


def _validated_marker(marker: Mapping, label: str) -> None:
    _optional_text(marker.get("id"), f"{label}.id", required=True)
    _optional_text(marker.get("name"), f"{label}.name", required=True)
    _finite_vec3(marker.get("position"), f"{label}.position")
    atom = marker.get("atom")
    if atom is not None:
        _strict_index(atom, f"{label}.atom")
    if not isinstance(marker.get("visible"), bool):
        raise ValueError(f"{label}.visible must be a bool")


def _validated_camera(camera, label: str) -> None:
    if not isinstance(camera, Mapping):
        raise ValueError(f"{label} must be a camera state mapping")
    for key in ("target", "position", "up"):
        _finite_vec3(camera.get(key), f"{label}.{key}")
    radius = _finite_number(camera.get("radius"), f"{label}.radius")
    fov = _finite_number(camera.get("fov"), f"{label}.fov")
    if radius <= 0 or fov <= 0:
        raise ValueError(f"{label} radius and fov must be positive")


def _validated_saved_color(color, label: str, *, extras=()) -> None:
    if color is None:
        return
    if isinstance(color, str) and color in extras:
        return
    from .volume import _normalized_volume_color
    _normalized_volume_color(color, label)


_MODEL_COLOR_THEMES = frozenset({
    "element-symbol", "chain-id", "secondary-structure", "residue-name",
    "hydrophobicity", "bfactor", "occupancy", "qscore", "mapcc", "hotspot"})


def _validated_object_spec(spec: Mapping, label: str) -> None:
    kind = spec.get("kind")
    if kind not in ("model", "volume"):
        raise ValueError(f"{label} kind must be model or volume, got {kind!r}")
    _optional_text(spec.get("id"), f"{label}.id", required=True)
    _optional_text(spec.get("name"), f"{label}.name")
    _optional_text(spec.get("group"), f"{label}.group")
    source = spec.get("source")
    if source is not None:
        if not isinstance(source, Mapping):
            raise ValueError(f"{label} has a malformed source")
        _optional_text(source.get("kind"), f"{label}.source.kind")
        if source.get("kind") == "file":
            _optional_text(source.get("path"), f"{label}.source.path", required=True)
        else:
            _optional_text(source.get("path"), f"{label}.source.path")
        if source.get("fetched") is not None and not isinstance(
                source["fetched"], Mapping):
            raise ValueError(f"{label}.source.fetched must be a mapping")
    data = spec.get("data")
    if data is not None:
        _optional_text(data, f"{label}.data", required=True)
        if "\\" in data:
            raise ValueError(f"{label}.data path escapes the view")
        rel = PurePosixPath(data)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"{label}.data path escapes the view")
    for key in ("visible", "interactions", "context", "negative_visible",
                "is_resolution", "color_by_resolution"):
        _optional_bool(spec.get(key), f"{label}.{key}")
    clip = spec.get("clip")
    if clip is not None:
        if isinstance(clip, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"{label}.clip must be two finite numbers")
        try:
            values = tuple(clip)
        except TypeError as exc:
            raise ValueError(f"{label}.clip must be two finite numbers") from exc
        if len(values) != 2:
            raise ValueError(f"{label}.clip must be two finite numbers")
        for value in values:
            _finite_number(value, f"{label}.clip")
    sphere = spec.get("sphere")
    if sphere is not None:
        if not isinstance(sphere, Mapping):
            raise ValueError(f"{label}.sphere must be a mapping")
        _optional_text(sphere.get("mode"), f"{label}.sphere.mode")
        if sphere.get("radius") is not None:
            radius = _finite_number(sphere["radius"], f"{label}.sphere.radius")
            if radius <= 0:
                raise ValueError(f"{label}.sphere.radius must be positive")
        if sphere.get("center") is not None:
            _finite_vec3(sphere["center"], f"{label}.sphere.center")
    _mapping_sequence(spec.get("reprs"), f"{label}.reprs")
    _mapping_sequence(spec.get("primitives"), f"{label}.primitives")
    _index_sequence(spec.get("hidden_atoms"), f"{label}.hidden_atoms")
    if spec.get("hidden_types") is not None:
        if isinstance(spec["hidden_types"], (str, bytes, bytearray, Mapping)):
            raise ValueError(f"{label}.hidden_types must be a sequence")
        try:
            hidden_types = list(spec["hidden_types"])
        except TypeError as exc:
            raise ValueError(f"{label}.hidden_types must be a sequence") from exc
        for item in hidden_types:
            _optional_text(item, f"{label}.hidden_types", required=True)
    selection = spec.get("selection")
    if selection is not None:
        if not isinstance(selection, Mapping):
            raise ValueError(f"{label}.selection must be a mapping")
        _index_sequence(selection.get("indices"), f"{label}.selection.indices")
    for layer in spec.get("reprs") or []:
        _encoded_index_set(layer.get("on"), f"{label}.reprs.on")
    if spec.get("attribute") is not None and not isinstance(
            spec["attribute"], Mapping):
        raise ValueError(f"{label}.attribute must be a mapping")
    if spec.get("box") is not None and not isinstance(spec["box"], Mapping):
        raise ValueError(f"{label}.box must be a mapping")
    if spec.get("position") is not None:
        _finite_vec3(spec["position"], f"{label}.position")
    color_extras = _MODEL_COLOR_THEMES if kind == "model" else ()
    for key in ("color", "negative_color", "color_default"):
        _validated_saved_color(
            spec.get(key), f"{label}.{key}", extras=color_extras)


def _validated_view_document(doc, path: Path) -> dict:
    """Reject malformed view state before a restore can clear the scene."""
    if not isinstance(doc, Mapping):
        raise ValueError(f"{path.name} is not a pxviewer view document")
    if doc.get("format") != VIEW_FORMAT:
        raise ValueError(f"{path.name} is not a pxviewer view file")
    version = doc.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(f"{path.name} has no valid view version")
    if version > VIEW_VERSION:
        raise ValueError(
            f"{path.name} is a newer view format (version {version})")
    objects = doc.get("objects")
    if not isinstance(objects, list):
        raise ValueError(f"{path.name} has a malformed objects list")
    for i, spec in enumerate(objects):
        if not isinstance(spec, Mapping):
            raise ValueError(f"{path.name} object {i} is not an object specification")
        _validated_object_spec(spec, f"{path.name} object {i}")
    markers = doc.get("markers")
    if markers is not None:
        if (not isinstance(markers, list)
                or any(not isinstance(m, Mapping) for m in markers)):
            raise ValueError(f"{path.name} has a malformed markers list")
        for i, marker in enumerate(markers):
            _validated_marker(marker, f"{path.name} marker {i}")
    active = doc.get("active")
    if active is not None and not isinstance(active, str):
        raise ValueError(f"{path.name} has a malformed active object id")
    if doc.get("bundle_data") is not None and not isinstance(
            doc["bundle_data"], bool):
        raise ValueError(f"{path.name} has a malformed bundle_data flag")
    _validated_saved_color(doc.get("background"), f"{path.name} background")
    if doc.get("camera") is not None:
        _validated_camera(doc["camera"], f"{path.name} camera")
    if doc.get("saved") is not None and not isinstance(doc["saved"], str):
        raise ValueError(f"{path.name} has a malformed saved timestamp")
    return dict(doc)


def load_view(app, path) -> dict:
    """Restore a saved view into ``app``. Returns ``{spec_id: new_id}``.

    Unknown keys are ignored, so a newer file reads as much as this build can —
    and missing data raises on the object that names it, leaving the rest of
    the view to restore around it.
    """
    path = _normalized_filesystem_path(path, "view path")
    if not path.is_file() and not str(path).endswith(".json"):
        # save_view('scene') writes 'scene.pxview.json' — take the bare name too
        # rather than a FileNotFoundError on a path save accepted (figfuzz n05).
        suffixed = path.with_suffix(VIEW_SUFFIX)
        if suffixed.is_file():
            path = suffixed
    path = _normalized_input_path(path, "view path")
    doc = _validated_view_document(json.loads(path.read_text()), path)

    app.stop_demo()
    id_map = {}
    pending = []          # (spec, kind, new_id) — state applied after all loads
    groups: dict = {}     # saved group name -> {"models": [], "volumes": []}
    data_dir = _data_dir(path)

    def note(spec, kind, nid):
        if nid:
            id_map[spec["id"]] = nid
            pending.append((spec, kind, nid))
            g = spec.get("group")
            if g:
                groups.setdefault(g, {"models": [], "volumes": []})[
                    "models" if kind == "model" else "volumes"].append(nid)

    # One scene, composed once: teardown, loads and appearance replay all run
    # inside the batch so the viewport reloads once at the end. Without it a
    # volume's scene (MVSJ) is written at _add_volume time, before its saved
    # appearance lands on the entry — opacity/negative-contour/etc. render at
    # defaults, and the correcting live commands reach a page that has no such
    # surface yet (the user's "opacity didn't survive" bug).
    with app._batch_load():
        # A saved view is a whole scene, so restore means replace: objects
        # already loaded leave first, or the result is a hybrid neither file
        # describes. The menu path confirms first — the scene may hold unsaved
        # work.
        for rid in [r["id"] for r in list(app._reflections)]:
            try:
                app.remove_reflections(rid)
            except Exception:
                pass
        for vid in [v["id"] for v in list(app._volumes)]:
            try:
                app.remove_volume(vid)
            except Exception:
                pass
        for mid in [m["id"] for m in list(app._models)]:
            try:
                app.remove_model(mid)
            except Exception:
                pass

        for spec in doc.get("objects") or []:
            kind = spec.get("kind")
            try:
                nid = _load_object(app, spec, path, data_dir)
            except Exception:
                nid = None    # a missing source strands its object, not the view
            note(spec, kind, nid)

        # Pairing: objects that shared a group are re-paired so mask/alignment
        # semantics hold. Both blobs are already in one frame, so the relocation
        # inside pair_model_with_map is a no-op where it matters.
        for members in groups.values():
            for mid in members["models"]:
                for vid in members["volumes"]:
                    try:
                        app.pair_model_with_map(mid, vid)
                    except Exception:
                        pass

        for spec, kind, nid in pending:
            try:
                if kind == "model":
                    _apply_model_state(app, spec, nid)
                else:
                    _apply_volume_state(app, spec, nid)
            except Exception:
                pass

        # Resolution pins reference other volumes by the *saved* id — remap to
        # the new one, then enable color-by-resolution (it needs its pin first).
        for spec, kind, nid in pending:
            if kind != "volume":
                continue
            entry = app._volume_entry(nid)
            if entry is None:
                continue
            pinned = spec.get("pinned_to")
            if pinned and pinned in id_map:
                entry["pinned_to"] = id_map[pinned]
                parent = app._volume_entry(id_map[pinned])
                if parent is not None:
                    parent["resolution_map"] = nid
        for spec, kind, nid in pending:
            if kind == "volume" and spec.get("color_by_resolution"):
                try:
                    app.set_color_by_resolution(nid, True)
                except Exception:
                    pass

    active = id_map.get(doc.get("active") or "")
    if active:
        try:
            app.set_active_model(active)
        except Exception:
            pass

    # Markers are app-level: replace semantics, same as the objects — the file
    # describes the whole scene, so markers from the pre-load scene go first.
    app._markers.clear()
    app._draw_markers()
    markers = doc.get("markers") or []
    if markers:
        app._markers.extend(dict(m) for m in markers)
        for m in markers:
            try:
                tail = int(str(m.get("id", "")).rsplit("-", 1)[-1])
                app._marker_counter = max(app._marker_counter, tail)
            except (TypeError, ValueError):
                pass
        try:
            app._draw_markers()
            app._emit_loaded_changed()
        except Exception:
            pass

    background = doc.get("background")
    camera = doc.get("camera")
    control = app._control_session()
    if background and control is not None:
        try:
            control.set_background(background)
        except Exception:
            pass
    if camera and control is not None:
        # The camera is the last word: a camera-set into a building viewer loses
        # to the build's auto-frame, and the page may not even be connected here
        # (blocking to wait for it starves the navigation itself). set_camera
        # arms a one-shot that the session delivers on the client's "ready" —
        # the post-build ack that puts it safely behind the frame.
        try:
            control.set_camera(camera)
        except Exception:
            pass
    return id_map


def _load_object(app, spec, path, data_dir) -> Optional[str]:
    """Get the object's data on screen; return its new id."""
    data_rel = spec.get("data")
    source = spec.get("source") or {}
    file_path = None
    if data_rel:
        file_path = path.parent / data_rel
        if not file_path.is_file():
            raise FileNotFoundError(f"view data missing: {data_rel}")
    elif source.get("kind") == "file":
        file_path = Path(source["path"])
        if not file_path.is_file():
            # Stale reference: the file moved since the view was saved. The one
            # retry worth making is a re-fetch, for objects a fetch produced.
            if source.get("fetched"):
                file_path = _fetch_to_file(source["fetched"], spec)
            if file_path is None or not file_path.is_file():
                raise FileNotFoundError(f"referenced file missing: {source['path']}")
    if file_path is None:
        return None

    if spec.get("kind") == "model":
        from .live import LiveSession
        session = LiveSession.from_model_file(str(file_path))
        return app._add_model(session, spec.get("name") or file_path.name)
    if spec.get("kind") == "volume":
        from .volume_io import VolumeData
        vid = app._add_volume(
            VolumeData.from_map_file(str(file_path)),
            spec.get("name") or file_path.name,
            color=spec.get("color"), iso=spec.get("iso"),
            negative_color=spec.get("negative_color"),
            iso_kind=spec.get("iso_kind") or "relative",
            style=spec.get("style") or "surface")
        if spec.get("is_resolution"):
            # Set before anything draws it: the flag keeps it out of the volume
            # scene on the next reload, where a draw-first-set-later order leaks
            # a giant featureless blob over the data.
            app._volume_entry(vid)["is_resolution"] = True
            app._reload_viewport()
        return vid
    return None


def _fetch_to_file(fetched: dict, spec: dict) -> Optional[Path]:
    """Re-download a fetched object's data when the view references it."""
    entity = "model" if spec.get("kind") == "model" else "map"
    pdb_id = fetched.get("pdb_id")
    emdb_number = fetched.get("emdb_number")
    if not (pdb_id or emdb_number):
        return None
    import tempfile

    from . import fetch as fetchmod
    out = Path(tempfile.mkdtemp(prefix="pxview-fetch-"))
    paths = fetchmod.fetch_entry(
        entities=[entity], work_dir=out,
        pdb_id=pdb_id, emdb_number=emdb_number)
    return paths.get(entity)


def _apply_model_state(app, spec, mid) -> None:
    """Replay one model's saved appearance onto its restored entry.

    Order matters: representation and colors first (the context layer builds
    over the final rep), then the standing selection, then clip state last —
    the selection pipeline owns the sphere, so the saved sphere goes down after
    it or the pipeline would overwrite (or lift) the restored one.
    """
    entry = app._model_entry(mid)
    if entry is None:
        return
    if spec.get("color_default") is not None:
        # Before the rep apply below — the palette pick is read there.
        entry["color_default"] = spec["color_default"]
    if spec.get("rep"):
        app.set_model_representation(mid, spec["rep"])
    if spec.get("color") is not None:
        app.set_model_color(mid, spec["color"])
    attribute = spec.get("attribute") or {}
    domain = attribute.get("domain")
    if domain and len(domain) == 2:
        app.set_model_value_domain(mid, domain[0], domain[1])
    hidden_types = set(spec.get("hidden_types") or ())
    hidden_atoms = set(spec.get("hidden_atoms") or ())
    if hidden_types or hidden_atoms:
        entry["hidden_types"] = hidden_types
        entry["hidden_atoms"] = hidden_atoms
        app._apply_model_rep(entry)

    indices = (spec.get("selection") or {}).get("indices") or []
    session = entry["session"]
    if indices and getattr(session, "model", None) is not None:
        # focus=False — the saved camera restores later, once. clip=False so a
        # selection while "selection"-armed does not refit the sphere: the saved
        # state below is verbatim and wins.
        app._select_fragment(mid, session, entry, list(indices),
                             focus=False, clip=False,
                             context=bool(spec.get("context")))

    clip = spec.get("clip")
    if clip and len(clip) == 2:
        app.set_model_clip(mid, clip[0], clip[1])
    sphere = spec.get("sphere") or {}
    mode = sphere.get("mode")
    if mode:
        app._apply_model_sphere(
            entry, mode, radius=sphere.get("radius"),
            center=sphere.get("center"), depth=spec.get("clip_depth"))
    if "clip_depth" in spec:
        # _auto_clip_depth is caller bookkeeping _apply_model_sphere declines to
        # own — the restore is the caller here, and the parked slab has to come
        # back onto the entry too or a re-save (or a later re-apply) loses it.
        entry["_auto_clip_depth"] = spec["clip_depth"]
    if spec.get("visible") is not None:
        app.set_model_visible(mid, bool(spec["visible"]))
    entry["interactions"] = bool(spec.get("interactions"))
    try:
        entry["session"].set_computed_interactions(entry["interactions"])
    except Exception:
        pass

    # Annotation layers: the saved "add" messages go back into the session's
    # primitive table (where a reconnecting page finds them) and onto the wire
    # for the live one. The counter must advance past restored kind-N ids or
    # the next add collides with one.
    for message in spec.get("primitives") or []:
        pid = message.get("id")
        if not pid or message.get("action") != "add":
            continue
        session._primitives[pid] = dict(message)
        try:
            tail = int(str(pid).rsplit("-", 1)[-1])
            session._primitive_counter = max(
                session._primitive_counter, tail)
        except (TypeError, ValueError):
            pass
        try:
            session._send_control(dict(message))
        except Exception:
            pass

    # Caller-added representation layers — everything past the app's own
    # main/context layers (figfuzz n05). Replayed through the session verbs so
    # ids, selections and attribute payloads rebuild fresh; an unresolvable
    # layer skips rather than sinking the restore.
    for layer in spec.get("reprs") or []:
        _replay_rep_layer(session, layer)


def _decode_index_set(enc, n_atoms: int) -> list:
    """Inverse of live._encode_index_set — the wire's {runs}/{list} forms."""
    if not isinstance(enc, Mapping):
        raise ValueError("representation selection must be an encoded index mapping")
    _encoded_index_set(enc, "representation selection")
    n_atoms = _strict_index(n_atoms, "atom count")
    idx = []
    for s, e in enc.get("runs") or []:
        s, e = _strict_index(s, "run start"), _strict_index(e, "run end")
        if s > e or e >= n_atoms:
            raise ValueError("representation selection is outside the model")
        idx.extend(range(s, e + 1))
    for i in enc.get("list") or []:
        i = _strict_index(i, "atom index")
        if i >= n_atoms:
            raise ValueError("representation selection is outside the model")
        idx.append(i)
    return idx


def _replay_rep_layer(session, spec: dict) -> None:
    if not isinstance(spec, Mapping):
        raise ValueError("saved representation layer must be a mapping")
    model = getattr(session, "model", None)
    try:
        n_atoms = len(model.get_sites_cart()) if model is not None else 0
    except Exception:
        n_atoms = 0
    on = _decode_index_set(spec.get("on"), n_atoms) if spec.get("on") else None
    try:
        if spec.get("color") == "attribute":
            attr = spec.get("attribute") or {}
            domain = attr.get("domain")
            session.color_by(attr.get("name"), type=spec.get("type"),
                             palette=attr.get("palette") or "turbo",
                             domain=tuple(domain) if domain else None,
                             on=on, replace=False)
            return
        color = spec.get("color")
        session.add_representation(
            spec["type"],
            color=None if color in (None, "uniform") else color,
            color_value=spec.get("colorValue"),
            carbon_color=spec.get("carbonColor"),
            on=on,
            opacity=spec.get("opacity"),
            params=spec.get("params"))
    except Exception:  # pragma: no cover - a dead layer must not sink the load
        pass


def _apply_volume_state(app, spec, vid) -> None:
    entry = app._volume_entry(vid)
    if entry is None:
        return
    if spec.get("iso") is not None:
        app.set_volume_iso(vid, spec["iso"])
    if spec.get("style"):
        app.set_volume_style(vid, spec["style"])
    if spec.get("opacity") is not None:
        app.set_volume_opacity(vid, spec["opacity"])
    if spec.get("color") is not None:
        app.set_volume_color(vid, spec["color"])
    # The contour exists before its attributes: negative_color first, or the
    # iso/opacity/style setters — which refuse a map with no negative contour —
    # would drop their saved values.
    for key, setter in (
            ("negative_color", app.set_volume_negative_color),
            ("negative_iso", app.set_volume_negative_iso),
            ("negative_opacity", app.set_volume_negative_opacity),
            ("negative_style", app.set_volume_negative_style)):
        if spec.get(key) is not None:
            setter(vid, spec[key])
    if spec.get("negative_visible") is not None:
        app.set_volume_negative_visible(vid, bool(spec["negative_visible"]))
    clip = spec.get("clip")
    if clip and len(clip) == 2:
        app.set_volume_clip(vid, clip[0], clip[1])
    sphere = spec.get("sphere") or {}
    if sphere.get("mode"):
        # Verbatim: the saved mode/radius/center, composed with the slab by the
        # send. set_volume_sphere's own center defaults would only second-guess
        # what was saved.
        entry["sphere"] = {"mode": sphere["mode"], "radius": sphere.get("radius"),
                           "center": sphere.get("center")}
        app._send_volume_clip(entry)
    if spec.get("position") is not None:
        # Before the mask and the box: both are display-space intents carved
        # back through the offset — restoring position later would leave them
        # computed against the unmoved frame.
        app.set_volume_position(vid, spec["position"])
    if spec.get("mask_radius") is not None:
        try:
            app.set_volume_mask(vid, spec["mask_radius"])
        except Exception:
            pass     # needs the pair; restored above when both came back
    box = spec.get("box") or {}
    if box.get("center") and box.get("radius"):
        # Before the downsample: its derived file is carved off the box's.
        app.set_volume_box(vid, box["center"], box["radius"])
    if (spec.get("downsample") or 1) > 1:
        app.set_volume_downsample(vid, int(spec["downsample"]))
    if spec.get("visible") is not None:
        app.set_volume_visible(vid, bool(spec["visible"]))
