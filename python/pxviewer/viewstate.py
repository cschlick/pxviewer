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
import os
import re
import shutil
import struct
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Optional

import numpy as np

from .cctbx_io import (
    _normalized_filesystem_path,
    _normalized_input_path,
    _normalized_output_path,
    _write_text_atomic,
)
from .volume import (
    _normalized_volume_color,
    _normalized_volume_opacity,
    _normalized_volume_style,
)

VIEW_FORMAT = "pxviewer-view"
VIEW_VERSION = 1
VIEW_SUFFIX = ".pxview.json"
_VIEW_JSON_LIMIT = 64 * 1024 * 1024
_VIEW_FIELDS = frozenset({
    "format", "version", "saved", "bundle_data", "camera", "background",
    "active", "objects", "markers"})
_CAMERA_FIELDS = frozenset({
    "target", "position", "up", "radius", "fov", "radiusMax", "near", "far",
    "distance", "viewport", "transitioning"})

_OBJECT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_STRUCTURE_TYPES = frozenset((
    "Protein", "Nucleic acid", "Sugar", "Ion", "Water", "Ligand / other"))
_MODEL_VALUE_ATTRIBUTES = frozenset(("bfactor", "occupancy", "qscore", "mapcc", "hotspot"))
_MEASURE_ARITY = {"distance": 2, "angle": 3, "dihedral": 4, "label": 1}
_SPHERE_MODES = frozenset(("off", "selection", "view", "point"))
_VOLUME_SPHERE_MODES = frozenset(("off", "view", "point"))
_ISO_KINDS = frozenset(("relative", "absolute"))
_COMMON_OBJECT_FIELDS = frozenset({
    "kind", "id", "name", "source", "data", "visible", "group",
    "group_key", "group_paired", "clip", "sphere", "pinned_to",
    "camera_ref", "map_source", "resolutions"})
_MODEL_OBJECT_FIELDS = _COMMON_OBJECT_FIELDS | frozenset({
    "rep", "reps", "reprs", "color", "color_default", "attribute", "hidden_types",
    "hidden_atoms", "clip_depth", "conformer", "edits",
    # "interactions" is no longer written or applied (the Mol*-computed overlay
    # was removed); the key stays accepted so old saved scenes still validate.
    "interactions",
    "edits_phil",
    "selection", "context", "primitives"})
_VOLUME_OBJECT_FIELDS = _COMMON_OBJECT_FIELDS | frozenset({
    "iso", "color", "opacity", "style", "negative_color", "iso_kind",
    "negative_iso", "negative_visible", "negative_opacity", "negative_style",
    "mask_radius", "position", "is_resolution", "color_by_resolution",
    "localres_domain", "downsample", "downsample_source", "box"})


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

# How long save_view waits for a mid-transition camera to settle before it
# refuses rather than serializing half a lerp.
_CAMERA_SETTLE_S = 4.0


def save_view(app, path, *, bundle_data: bool = True) -> dict:
    """Serialize the scene to ``path``; returns the document written.

    ``app`` is the DesktopApp; entries are read off ``_models``/``_volumes``
    directly so a view captures *everything* the scene knows, not just what a
    pane last touched. Nothing is written until the generated document and
    every bundled payload have validated; publication is then one JSON replace
    plus one data-directory rename.
    """
    _strict_saved_bool(bundle_data, "bundle_data")
    path = _normalized_filesystem_path(path, "view path")
    if path.is_dir():
        raise ValueError(f"view path is a directory: {path}")
    # Before the suffix, not after: 'dir/   ' must be refused on its own
    # name, not waved through once it reads '   .pxview.json'.
    path = _normalized_output_path(path, "view path")
    if not str(path).endswith(".json"):
        path = path.with_suffix(VIEW_SUFFIX)
    data_dir = _data_dir(path)
    if data_dir.exists() and not data_dir.is_dir():
        raise ValueError(f"view data path is not a directory: {data_dir}")
    _validate_save_registry(app)

    objects = []
    pending = []
    for entry in app._models:
        try:
            spec = _model_spec(app, entry)
            data = _model_data_ref(entry, data_dir, bundle_data)
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError(
                f"could not serialize model {entry.get('id')!r}: {exc}") from exc
        spec["data"] = data
        objects.append(spec)
        if data is not None:
            pending.append(("model", entry, data))
    for entry in app._volumes:
        try:
            spec = _volume_spec(app, entry)
            data = _volume_data_ref(entry, data_dir, bundle_data)
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError(
                f"could not serialize volume {entry.get('id')!r}: {exc}") from exc
        spec["data"] = data
        objects.append(spec)
        if data is not None:
            pending.append(("volume", entry, data))

    camera = None
    background = None
    control = app._control_session()
    if control is not None:
        # A mid-transition snapshot can be half a lerp — below the radius
        # floor, or just not the camera the user sees. Save the settled
        # frame: poll until the page reports a camera that validates.
        deadline = time.time() + _CAMERA_SETTLE_S
        while True:
            try:
                camera = control.camera_state()
            except Exception:
                camera = None
                break
            if camera is None:
                break
            try:
                _validated_camera(camera, "live camera")
                if not camera.get("transitioning"):
                    break  # a valid, settled frame — the one to write
                camera_error = ValueError("camera mid-transition")
            except ValueError as exc:
                camera_error = exc
            if time.time() >= deadline:
                raise ValueError(
                    "the camera is still settling — save again once the "
                    "view finishes its transition") from camera_error
            time.sleep(0.1)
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
    _validated_view_document(doc, path)
    try:
        text = json.dumps(doc, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("saved view document must be finite JSON") from exc

    staged = None
    try:
        if pending:
            staged = Path(tempfile.mkdtemp(
                prefix=f".{data_dir.name}.", dir=path.parent))
            _write_bundled_objects(app, pending, staged)
        _publish_saved_view(path, data_dir, staged, text)
    finally:
        if staged is not None and staged.exists():
            shutil.rmtree(staged, ignore_errors=True)
    return doc


def _edits_phil(entry) -> Optional[str]:
    scope = entry.get("edits")
    if scope is None:
        return None
    from . import edits

    if not edits.count(scope):
        return None
    model = getattr(entry.get("session"), "model", None)
    return edits.edits_as_phil(scope, model)


def _saved_rep_attribute_values(session, layer: Mapping) -> None:
    """Materialize raw color-by values into a saved caller-layer record."""
    attribute = layer.get("attribute")
    if not isinstance(attribute, Mapping):
        return
    key = attribute.pop("key", None)  # wire keys are per-session, not portable
    if attribute.get("name") != "values":
        return
    payload = getattr(session, "_attribute_payloads", {}).get(key)
    if payload is None:
        raise ValueError("saved representation attribute has no value payload")
    values = _decode_attribute_payload(payload)
    attribute["values"] = [
        float(value) if math.isfinite(float(value)) else None
        for value in values]


def _decode_attribute_payload(payload) -> np.ndarray:
    """Read the live session's ``_TAG_ATTRIBUTE`` payload back to f32 values."""
    from .live import _TAG_ATTRIBUTE

    if not isinstance(payload, (bytes, bytearray, memoryview)) or len(payload) < 8:
        raise ValueError("attribute payload is malformed")
    tag, key_len = struct.unpack_from("<II", payload, 0)
    if tag != _TAG_ATTRIBUTE:
        raise ValueError("attribute payload has the wrong wire tag")
    offset = 8 + key_len
    offset += (-key_len) % 4
    if offset > len(payload) or (len(payload) - offset) % 4:
        raise ValueError("attribute payload has a malformed value block")
    return np.frombuffer(payload, dtype="<f4", offset=offset).astype(float)


def _saved_context_state(value) -> bool:
    """Whether a context selection stood, without serializing its atom list."""
    if value is None or value is False:
        return False
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError("model context state must be atom indices or None")
    try:
        return bool(list(value))
    except TypeError as exc:
        raise ValueError("model context state must be atom indices or None") from exc


def _model_spec(app, entry) -> dict:
    mid = entry["id"]
    with app._scene_lock:
        selection = sorted(app._scene_selection.get(mid, ()))
    attribute = entry.get("attribute")
    if attribute is not None and not isinstance(attribute, Mapping):
        raise ValueError("model attribute state must be a mapping or None")
    attribute = attribute or {}
    # The live stack is the truth: session.set_representation()/color_by()
    # bypass entry["rep"], which keeps the load-time default — saving that
    # restores the wrong rep. set_/color_by clear-then-insert, so the first
    # spec is always the main layer (context/extra layers append after).
    representations = getattr(entry.get("session"), "_representations", {})
    if not isinstance(representations, Mapping):
        raise ValueError("model representation state must be a mapping")
    live = list(representations.values())
    rep = live[0].get("type") if live else entry.get("rep")
    # The stack may carry caller-added layers the entry model does not know
    # (session.add_representation/on=... — figfuzz n05). They always append
    # after the app's own stack, which ends at the fixed-id context layer if
    # one exists — locating it beats trusting entry["context_on"], which can
    # outlive the layer (stale after an incompatible rep switch).
    ctx_pos = next((i for i, r in enumerate(live)
                    if r.get("id") == f"context-{mid}"), None)
    n_main = ctx_pos if ctx_pos is not None else \
        len(entry.get("reps") or [rep])
    app_reps = [r.get("type") for r in live[:n_main]] or \
        list(entry.get("reps") or ([rep] if rep else []))
    n_app = (ctx_pos + 1) if ctx_pos is not None else n_main
    extras = []
    for raw_layer in live[n_app:]:
        layer = dict(raw_layer)
        if isinstance(layer.get("attribute"), Mapping):
            layer["attribute"] = dict(layer["attribute"])
        _saved_rep_attribute_values(entry.get("session"), layer)
        extras.append(layer)
    spec = {
        "kind": "model",
        "id": mid,
        "name": entry.get("name"),
        "source": _source_spec(entry.get("source")),
        "data": None,
        "visible": entry.get("visible"),
        "group": _group_name(app, entry.get("group")),
        "group_key": entry.get("group"),
        "group_paired": _group_paired(app, entry.get("group")),
        "rep": rep,
        "reps": app_reps or None,
        "reprs": extras or None,
        "color": entry.get("color"),
        # Serialized, not re-rolled: the palette pick is random per session, so
        # without it a reloaded view could come back a different color.
        "color_default": entry.get("color_default"),
        "attribute": (
            {"name": attribute.get("name"), "domain": attribute.get("domain"),
             "default_domain": attribute.get("default_domain"),
             "palette": attribute.get("palette")}
            if attribute.get("name") is not None else None),
        "hidden_types": sorted(entry.get("hidden_types") or ()),
        # Indices, not the expression: exact is the point, and
        # _selection_expression declines partial residues anyway.
        "hidden_atoms": sorted(entry.get("hidden_atoms") or ()),
        "clip": list(entry.get("clip") or (0.0, 1.0)),
        "sphere": dict(app._sphere_state(entry)),
        "clip_depth": entry.get("_auto_clip_depth"),
        "conformer": entry.get("conformer"),
        # Summaries for the Objects table, plus the PHIL scope itself so the
        # same custom restraints apply to a restore — not just their old
        # coordinates.
        "edits": app.model_edits(mid),
        "edits_phil": _edits_phil(entry),
        "selection": {"indices": selection,
                      "expression": (app._selection_expression(entry, selection)
                                     if selection else "")},
        "context": _saved_context_state(entry.get("context_on")),
        # The measurement/label primitives this model's session draws —
        # stored verbatim as the wire "add" messages: groups are i_seqs,
        # which are stable for the same coordinates, and the dicts are
        # already JSON-shaped for the wire.
        "primitives": [
            dict(m) for m in
            getattr(entry.get("session"), "_primitives", {}).values()],
    }
    return spec


def _volume_spec(app, entry) -> dict:
    has_negative = entry.get("negative_color") is not None
    spec = {
        "kind": "volume",
        "id": entry["id"],
        "name": entry.get("name"),
        "source": _source_spec(entry.get("source")),
        "data": None,
        "visible": entry.get("visible"),
        "group": _group_name(app, entry.get("group")),
        "group_key": entry.get("group"),
        "group_paired": _group_paired(app, entry.get("group")),
        "iso": entry.get("iso"),
        "color": entry.get("color"),
        "opacity": entry.get("opacity"),
        "style": entry.get("style"),
        "clip": list(entry.get("clip") or (0.0, 1.0)),
        "sphere": dict(app._sphere_state(entry)),
        "negative_color": entry.get("negative_color"),
        "iso_kind": entry.get("iso_kind"),
        "negative_iso": entry.get("negative_iso") if has_negative else None,
        "negative_visible": entry.get("negative_visible") if has_negative else None,
        "negative_opacity": entry.get("negative_opacity") if has_negative else None,
        "negative_style": entry.get("negative_style") if has_negative else None,
        "mask_radius": entry.get("mask_radius"),
        "position": list(entry["position"]) if entry.get("position") else None,
        "is_resolution": entry.get("is_resolution"),
        "pinned_to": entry.get("pinned_to"),
        "color_by_resolution": entry.get("color_by_resolution"),
        "localres_domain": (list(entry["localres_domain"])
                            if entry.get("localres_domain") is not None else None),
        "downsample": entry.get("localres_downsample", 1),
        "downsample_source": entry.get("downsample_source"),
        "box": dict(entry["box"]) if entry.get("box") else None,
    }
    return spec


def _source_spec(source) -> Optional[dict]:
    """The provenance block, freshened with the file's current stat."""
    if source is None:
        return None
    if not isinstance(source, Mapping):
        raise ValueError("object source must be a mapping or None")
    out = dict(source)
    kind = out.get("kind")
    if kind == "file":
        source_path = _normalized_filesystem_path(
            out.get("path"), "object source path").absolute()
        out["path"] = str(source_path)
        out.update(_stat(source_path))
    elif kind == "files":
        paths = out.get("paths")
        if isinstance(paths, (str, bytes, Mapping)):
            raise ValueError("object source paths must be a sequence")
        try:
            normalized = [
                _normalized_filesystem_path(p, "object source path").absolute()
                for p in paths]
        except TypeError as exc:
            raise ValueError("object source paths must be a sequence") from exc
        out["paths"] = [str(p) for p in normalized]
    return out


def _group_name(app, gid) -> Optional[str]:
    group = app._groups.get(gid) if gid else None
    return group.get("name") if isinstance(group, dict) else None


def _group_paired(app, gid) -> bool:
    group = app._groups.get(gid) if gid else None
    return bool(isinstance(group, dict) and group.get("mmm") is not None)


def _source_file(source) -> Optional[Path]:
    """A usable single-file source path, or ``None`` when data must materialize."""
    if not isinstance(source, Mapping) or source.get("kind") != "file":
        return None
    path = _normalized_filesystem_path(
        source.get("path"), "object source path")
    return path if path.is_file() else None


def _data_ref(data_dir: Path, object_id: str, suffix: str) -> str:
    object_id = _safe_object_id(object_id, "object id")
    return f"{data_dir.name}/{object_id}.{suffix}"


def _model_data_ref(entry, data_dir: Path, bundle_data: bool) -> Optional[str]:
    """Where the model's coordinates/attributes live, or ``None`` for a source."""
    dirty = entry.get("_coords_dirty") or entry.get("edits")
    attribute = entry.get("attribute") or {}
    attribute_name = attribute.get("name") if isinstance(attribute, Mapping) else None
    representations = getattr(entry.get("session"), "_representations", {})
    named_layer_attribute = any(
        isinstance(layer.get("attribute"), Mapping)
        and layer["attribute"].get("name") not in (None, "values")
        for layer in representations.values())
    # The saved attribute records are authoritative: even the built-in bfactor/
    # occupancy names can be caller-registered arrays, not values the source
    # file necessarily carries. Any record therefore travels with the view.
    if (not bundle_data and not dirty and attribute_name is None
            and not named_layer_attribute
            and _source_file(entry.get("source")) is not None):
        return None
    return _data_ref(data_dir, entry.get("id"), "cif")


def _volume_data_ref(entry, data_dir: Path, bundle_data: bool) -> Optional[str]:
    if (not bundle_data and _source_file(entry.get("source")) is not None):
        return None
    return _data_ref(data_dir, entry.get("id"), "map")


def _write_bundled_objects(app, pending: list, staged: Path) -> None:
    """Write every staged payload; callers clean ``staged`` on failure."""
    for kind, entry, reference in pending:
        target = staged / PurePosixPath(reference).name
        if kind == "model":
            session = entry.get("session")
            write_cif = getattr(session, "write_cif", None)
            if callable(write_cif):
                write_cif(target)      # coordinates plus registered attributes
            else:
                app.write_object("model", entry["id"], str(target))
        else:
            # The real map in the viewer's working frame — the same write the
            # display copy takes. A mask stays a radius spec, applied on restore.
            entry["data"].write_map(str(target), working_frame=True)


def _remove_output(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _publish_saved_view(path: Path, data_dir: Path, staged: Optional[Path], text: str) -> None:
    """Publish JSON and its data directory as one all-or-nothing view update."""
    backup = None
    if data_dir.exists() or data_dir.is_symlink():
        backup = Path(tempfile.mkdtemp(
            prefix=f".{data_dir.name}.bak-", dir=path.parent))
        backup.rmdir()
        os.replace(data_dir, backup)
    if staged is not None:
        try:
            os.replace(staged, data_dir)
        except Exception:
            if backup is not None:
                os.replace(backup, data_dir)
            raise
    try:
        _write_text_atomic(path, text)
    except Exception:
        if staged is not None:
            _remove_output(data_dir)
        if backup is not None:
            os.replace(backup, data_dir)
        raise
    if backup is not None:
        try:
            _remove_output(backup)
        except OSError:
            pass


def _validate_save_registry(app) -> None:
    """Fail before filesystem work when registry ids cannot name bundle files."""
    raw_models = getattr(app, "_models", None)
    raw_volumes = getattr(app, "_volumes", None)
    if raw_models is None or raw_volumes is None:
        raise ValueError("model and volume registries must be sequences")
    models = _saved_sequence(raw_models, "model registry")
    volumes = _saved_sequence(raw_volumes, "volume registry")
    seen = set()
    model_ids = set()
    for label, entries in (("model", models), ("volume", volumes)):
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ValueError(f"{label} registry entries must be mappings")
            object_id = _safe_object_id(entry.get("id"), f"{label} id")
            if object_id in seen:
                raise ValueError(f"duplicate scene object id {object_id!r}")
            seen.add(object_id)
            if label == "model":
                model_ids.add(object_id)
    active = getattr(app, "_active_model_id", None)
    if active is not None:
        active = _safe_object_id(active, "active model id")
        if active not in model_ids:
            raise ValueError(f"active model id {active!r} is not loaded")
    raw_markers = getattr(app, "_markers", None)
    if raw_markers is None:
        raise ValueError("marker registry must be a sequence")
    markers = _saved_sequence(raw_markers, "marker registry")
    marker_ids = set()
    active_atoms = None
    if active is not None:
        active_entry = next(
            (entry for entry in models if entry.get("id") == active), None)
        session = active_entry.get("session") if active_entry is not None else None
        if session is not None:
            try:
                active_atoms = _model_atom_count(session)
            except Exception as exc:
                if isinstance(exc, ValueError):
                    raise
                raise ValueError("active model has no readable atom count") from exc
    for marker in markers:
        if not isinstance(marker, Mapping):
            raise ValueError("marker registry entries must be mappings")
        marker_id = _optional_text(marker.get("id"), "marker id", required=True)
        if marker_id in marker_ids:
            raise ValueError(f"duplicate marker id {marker_id!r}")
        marker_ids.add(marker_id)
        atom = marker.get("atom")
        if atom is not None:
            index = _strict_index(atom, "marker atom index")
            if active_atoms is None or index >= active_atoms:
                raise ValueError(
                    f"marker {marker_id!r} atom index is outside the active model")


# -- load ----------------------------------------------------------------------

def _strict_saved_bool(value, label: str) -> bool:
    if not isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def _saved_sequence(value, label: str) -> list:
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a sequence, got {value!r}")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence, got {value!r}") from exc


def _strict_index(value, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an atom index, got {value!r}")
    try:
        index = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be an atom index, got {value!r}") from exc
    if index < 0:
        raise ValueError(f"{label} must be an atom index, got {value!r}")
    return index


def _finite_number(value, label: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return number


def _finite_vec2(value, label: str) -> Optional[tuple]:
    if value is None:
        return None
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a finite 2-vector, got {value!r}")
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a finite 2-vector, got {value!r}") from exc
    if len(values) != 2:
        raise ValueError(f"{label} must be a finite 2-vector, got {value!r}")
    return tuple(_finite_number(item, label) for item in values)


def _finite_vec3(value, label: str) -> tuple:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}") from exc
    if len(values) != 3:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    return tuple(_finite_number(item, label) for item in values)


def _optional_bool(value, label: str) -> None:
    if value is not None:
        _strict_saved_bool(value, label)


def _optional_text(value, label: str, *, required: bool = False) -> Optional[str]:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip() or "\0" in value \
            or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _safe_object_id(value, label: str) -> str:
    value = _optional_text(value, label, required=True)
    if not _OBJECT_ID.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"{label} is not a safe object id, got {value!r}")
    return value


def _text_sequence(value, label: str, *, allowed=None) -> None:
    for item in _saved_sequence(value, label):
        text = _optional_text(item, label, required=True)
        if allowed is not None and text not in allowed:
            raise ValueError(f"{label} has unknown value {item!r}")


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


def _index_sequence(value, label: str) -> list:
    rows = _saved_sequence(value, label)
    return [_strict_index(row, label) for row in rows]


def _encoded_index_set(value, label: str) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an encoded index mapping")
    unknown = set(value) - {"runs", "list"}
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    if ("runs" in value) == ("list" in value):
        raise ValueError(f"{label} needs exactly one of 'runs' or 'list'")
    previous = -1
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
                index = _strict_index(row, f"{label}.list")
                if index <= previous:
                    raise ValueError(f"{label}.list must be strictly increasing")
                previous = index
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
                if start > end or start <= previous:
                    raise ValueError(
                        f"{label}.runs must be ascending, non-overlapping pairs")
                previous = end


_MARKER_FIELDS = frozenset({"id", "name", "position", "atom", "visible"})


def _validated_marker(marker: Mapping, label: str) -> None:
    unknown = set(marker) - _MARKER_FIELDS
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    _optional_text(marker.get("id"), f"{label}.id", required=True)
    _optional_text(marker.get("name"), f"{label}.name", required=True)
    _finite_vec3(marker.get("position"), f"{label}.position")
    atom = marker.get("atom")
    if atom is not None:
        _strict_index(atom, f"{label}.atom")
    _strict_saved_bool(marker.get("visible"), f"{label}.visible")


def _validated_camera(camera, label: str) -> None:
    if not isinstance(camera, Mapping):
        raise ValueError(f"{label} must be a camera state mapping")
    unknown = set(camera) - _CAMERA_FIELDS
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    target, position, up = (
        _finite_vec3(camera.get(key), f"{label}.{key}")
        for key in ("target", "position", "up"))
    radius = _finite_number(camera.get("radius"), f"{label}.radius")
    fov = _finite_number(camera.get("fov"), f"{label}.fov")
    axis = [t - p for t, p in zip(target, position)]
    axis_n = math.sqrt(sum(c * c for c in axis))
    up_n = math.sqrt(sum(c * c for c in up))
    if axis_n < 1e-9:
        raise ValueError(f"{label}.position equals target — no view axis")
    if up_n < 1e-9:
        raise ValueError(f"{label}.up is the zero vector — no frame")
    cross = (axis[1] * up[2] - axis[2] * up[1],
             axis[2] * up[0] - axis[0] * up[2],
             axis[0] * up[1] - axis[1] * up[0])
    if math.sqrt(sum(c * c for c in cross)) < 1e-9 * axis_n * up_n:
        raise ValueError(f"{label}.up is parallel to the view axis")
    if radius <= 0.05:
        raise ValueError(f"{label}.radius must exceed the camera's 0.05 floor")
    # LiveSession.set_camera takes radians. Mol* camera snapshots emit degrees;
    # the saved-view contract is the Python restore unit, so degree-shaped values
    # must fail here — before restore clears the live scene.
    if not 0.0 < fov < math.pi:
        raise ValueError(f"{label}.fov must be in (0, pi) radians")
    for key in ("radiusMax", "near", "far", "distance"):
        if camera.get(key) is not None:
            value = _finite_number(camera[key], f"{label}.{key}")
            if value < 0:
                raise ValueError(f"{label}.{key} must be non-negative")
    if camera.get("radiusMax") is not None \
            and float(camera["radiusMax"]) < radius:
        raise ValueError(f"{label}.radiusMax cannot be below radius")
    if camera.get("distance") is not None:
        distance = float(camera["distance"])
        if abs(distance - axis_n) > 1e-6 * max(1.0, axis_n):
            raise ValueError(f"{label}.distance does not match target/position")
    if camera.get("near") is not None and camera.get("far") is not None \
            and float(camera["near"]) >= float(camera["far"]):
        raise ValueError(f"{label}.near must be below far")
    if camera.get("transitioning") is not None:
        _strict_saved_bool(camera["transitioning"], f"{label}.transitioning")
    viewport = camera.get("viewport")
    if viewport is not None:
        if not isinstance(viewport, Mapping):
            raise ValueError(f"{label}.viewport must be a mapping")
        unknown = set(viewport) - {"width", "height"}
        if unknown:
            raise ValueError(
                f"{label}.viewport has unknown field(s): {sorted(unknown)}")
        for key in ("width", "height"):
            value = _strict_index(viewport.get(key), f"{label}.viewport.{key}")
            if value <= 0:
                raise ValueError(f"{label}.viewport.{key} must be positive")


def _validated_saved_color(color, label: str, *, extras=()) -> None:
    if color is None:
        return
    if isinstance(color, str) and color in extras:
        return
    _normalized_volume_color(color, label)


_COLOR_THEME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")


def _validated_model_color(color, label: str) -> None:
    if color is None:
        return
    text = _optional_text(color, label, required=True)
    try:
        _normalized_volume_color(text, label)
        return
    except ValueError:
        pass
    if not _COLOR_THEME.fullmatch(text) or text in ("uniform", "attribute"):
        raise ValueError(f"{label} must be a color or Mol* theme name, got {color!r}")


_SOURCE_FIELDS = frozenset({"kind", "path", "paths", "size", "mtime", "fetched"})


def _validated_source_metadata(source, label: str) -> str:
    if not isinstance(source, Mapping):
        raise ValueError(f"{label} has a malformed source")
    unknown = set(source) - _SOURCE_FIELDS
    if unknown:
        raise ValueError(f"{label}.source has unknown field(s): {sorted(unknown)}")
    kind = _optional_text(source.get("kind"), f"{label}.source.kind", required=True)
    if kind == "file":
        if source.get("paths") is not None:
            raise ValueError(f"{label}.source single-file record cannot carry paths")
        path = _optional_text(
            source.get("path"), f"{label}.source.path", required=True)
        path = _normalized_filesystem_path(path, f"{label}.source.path")
        if not path.is_absolute():
            raise ValueError(f"{label}.source.path must be absolute")
    elif kind == "files":
        if source.get("path") is not None or source.get("size") is not None \
                or source.get("mtime") is not None:
            raise ValueError(f"{label}.source files record cannot carry single-file fields")
        paths = _saved_sequence(source.get("paths"), f"{label}.source.paths")
        if not paths:
            raise ValueError(f"{label}.source.paths must not be empty")
        for path in paths:
            path = _optional_text(path, f"{label}.source.paths", required=True)
            path = _normalized_filesystem_path(path, f"{label}.source.paths")
            if not path.is_absolute():
                raise ValueError(f"{label}.source.paths must be absolute")
    else:
        raise ValueError(f"{label}.source.kind must be 'file' or 'files'")
    for key in ("size",):
        if source.get(key) is not None:
            size = _strict_index(source[key], f"{label}.source.{key}")
            if size < 0:
                raise ValueError(f"{label}.source.{key} must be non-negative")
    if source.get("mtime") is not None:
        mtime = _finite_number(source["mtime"], f"{label}.source.mtime")
        if mtime < 0:
            raise ValueError(f"{label}.source.mtime must be non-negative")
    fetched = source.get("fetched")
    if fetched is not None:
        if not isinstance(fetched, Mapping):
            raise ValueError(f"{label}.source.fetched must be a mapping")
        unknown = set(fetched) - {"pdb_id", "emdb_number"}
        if unknown:
            raise ValueError(
                f"{label}.source.fetched has unknown field(s): {sorted(unknown)}")
        from .fetch import _normalized_emdb_number, _normalized_pdb_id
        pdb_id = _normalized_pdb_id(fetched.get("pdb_id"))
        emdb_number = _normalized_emdb_number(fetched.get("emdb_number"))
        if pdb_id is None and emdb_number is None:
            raise ValueError(f"{label}.source.fetched needs an accession")
    return kind


def _validated_data_reference(spec: Mapping, label: str, kind: str) -> None:
    data = spec.get("data")
    if data is None:
        return
    data = _optional_text(data, f"{label}.data", required=True)
    if "\\" in data or ":" in data:
        raise ValueError(f"{label}.data path escapes the view")
    rel = PurePosixPath(data)
    directory = rel.parts[0] if len(rel.parts) == 2 else ""
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 2 \
            or not directory.endswith(".data") or directory == ".data" \
            or not rel.name:
        raise ValueError(f"{label}.data path escapes the view")
    suffix = "cif" if kind == "model" else "map"
    if rel.name != f"{spec['id']}.{suffix}":
        raise ValueError(f"{label}.data must be {spec['id']}.{suffix}")


def _validated_clip(clip, label: str) -> None:
    if clip is None:
        return
    try:
        front, back = tuple(clip)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a two-number slab") from exc
    front = _finite_number(front, f"{label}.front")
    back = _finite_number(back, f"{label}.back")
    if not 0.0 <= front <= back <= 1.0:
        raise ValueError(f"{label} needs 0 <= front <= back <= 1")


_SPHERE_FIELDS = frozenset({"mode", "radius", "center"})


def _validated_sphere(sphere, label: str, *, volume: bool = False) -> None:
    if sphere is None:
        return
    if not isinstance(sphere, Mapping):
        raise ValueError(f"{label} must be a sphere state mapping")
    unknown = set(sphere) - _SPHERE_FIELDS
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    allowed = _VOLUME_SPHERE_MODES if volume else _SPHERE_MODES
    mode = _optional_text(sphere.get("mode"), f"{label}.mode", required=True)
    if mode not in allowed:
        raise ValueError(f"{label}.mode must be one of {sorted(allowed)}")
    radius = sphere.get("radius")
    if radius is not None:
        radius = _finite_number(radius, f"{label}.radius")
        if radius <= 0:
            raise ValueError(f"{label}.radius must be positive")
    center = sphere.get("center")
    if center is not None:
        _finite_vec3(center, f"{label}.center")
    if mode == "off" and (radius is not None or center is not None):
        raise ValueError(f"{label} off carries no radius or center")
    if mode == "view" and (radius is None or center is not None):
        raise ValueError(f"{label} view needs a radius and no center")
    if mode == "point" and (radius is None or center is None):
        raise ValueError(f"{label} point needs a radius and center")
    if mode == "selection" and ((radius is None) != (center is None)):
        raise ValueError(f"{label} selection needs radius and center together")


def _validated_domain(domain, label: str) -> None:
    try:
        low, high = tuple(domain)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a (low, high) pair") from exc
    low = _finite_number(low, f"{label}.low")
    high = _finite_number(high, f"{label}.high")
    if not low < high:
        raise ValueError(f"{label} needs low < high")


_SAVED_ATTRIBUTE_FIELDS = frozenset({
    "name", "domain", "default_domain", "palette", "key", "values"})


def _validated_saved_attribute(attribute, label: str) -> None:
    if not isinstance(attribute, Mapping):
        raise ValueError(f"{label} must be an attribute mapping")
    unknown = set(attribute) - _SAVED_ATTRIBUTE_FIELDS
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    name = _optional_text(attribute.get("name"), f"{label}.name", required=True)
    from .cctbx_io import _normalized_attribute_name
    _normalized_attribute_name(name, f"{label}.name")
    if attribute.get("domain") is not None:
        _validated_domain(attribute["domain"], f"{label}.domain")
    if attribute.get("default_domain") is not None:
        _validated_domain(attribute["default_domain"], f"{label}.default_domain")
    if attribute.get("palette") is not None:
        from .live import _normalized_color_palette
        _normalized_color_palette(attribute["palette"])
    if attribute.get("key") is not None:
        _optional_text(attribute["key"], f"{label}.key", required=True)
    if attribute.get("values") is not None:
        values = _saved_sequence(attribute["values"], f"{label}.values")
        for value in values:
            if value is not None:
                _finite_number(value, f"{label}.values")


def _saved_repr_type(value, label: str) -> str:
    from .live import LiveSession
    return LiveSession._normalize_repr_type(value)


_SAVED_REP_FIELDS = frozenset({
    "id", "type", "on", "opacity", "params", "color", "colorValue",
    "carbonColor", "attribute"})


def _validated_saved_rep(layer, label: str) -> None:
    if not isinstance(layer, Mapping):
        raise ValueError(f"{label} must be a representation mapping")
    unknown = set(layer) - _SAVED_REP_FIELDS
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    layer["type"] = _saved_repr_type(layer.get("type"), f"{label}.type")
    if layer.get("id") is not None:
        _optional_text(layer["id"], f"{label}.id", required=True)
    if layer.get("on") is not None:
        _encoded_index_set(layer["on"], f"{label}.on")
    if layer.get("opacity") is not None:
        opacity = _finite_number(layer["opacity"], f"{label}.opacity")
        if not 0.0 <= opacity <= 1.0:
            raise ValueError(f"{label}.opacity must be in [0, 1]")
    if layer.get("params") is not None:
        if not isinstance(layer["params"], Mapping):
            raise ValueError(f"{label}.params must be a mapping")
        from .live import _finite_json, _safe_control_json
        _finite_json(layer["params"], f"{label}.params")
        _safe_control_json(layer["params"], f"{label}.params")
    color = layer.get("color")
    if color is not None and color not in ("uniform", "attribute"):
        _validated_model_color(color, f"{label}.color")
    if layer.get("colorValue") is not None:
        from .live import _normalized_wire_color
        _normalized_wire_color(layer["colorValue"], f"{label}.colorValue")
    if layer.get("carbonColor") is not None:
        from .live import _normalized_wire_color
        _normalized_wire_color(layer["carbonColor"], f"{label}.carbonColor")
    if color == "uniform" and layer.get("colorValue") is None:
        raise ValueError(f"{label} uniform color needs colorValue")
    if layer.get("colorValue") is not None and color != "uniform":
        raise ValueError(f"{label}.colorValue needs color='uniform'")
    if layer.get("carbonColor") is not None and color != "element-symbol":
        raise ValueError(f"{label}.carbonColor needs color='element-symbol'")
    attribute = layer.get("attribute")
    if attribute is not None:
        if color != "attribute":
            raise ValueError(f"{label}.attribute needs color='attribute'")
        _validated_saved_attribute(attribute, f"{label}.attribute")
        _validated_domain(attribute.get("domain"), f"{label}.attribute.domain")
        if attribute.get("values") is not None \
                and attribute.get("name") != "values":
            raise ValueError(f"{label}.attribute raw values must be named 'values'")
    elif color == "attribute":
        raise ValueError(f"{label} attribute color needs an attribute mapping")


def _validated_saved_edits(edits, label: str) -> None:
    for i, edit in enumerate(_saved_sequence(edits, label)):
        edit_label = f"{label}[{i}]"
        if not isinstance(edit, Mapping):
            raise ValueError(f"{edit_label} must be a mapping")
        unknown = set(edit) - {"kind", "summary", "i_seqs"}
        if unknown:
            raise ValueError(
                f"{edit_label} has unknown field(s): {sorted(unknown)}")
        kind = _optional_text(
            edit.get("kind"), f"{edit_label}.kind", required=True)
        from . import edits as edits_mod
        if kind not in edits_mod.EDIT_FIELDS:
            raise ValueError(f"{edit_label}.kind is not a restraint kind")
        _optional_text(edit.get("summary"), f"{edit_label}.summary", required=True)
        if edit.get("i_seqs") is not None:
            _index_sequence(edit["i_seqs"], f"{edit_label}.i_seqs")


def _validated_saved_selection(selection, label: str) -> None:
    if not isinstance(selection, Mapping):
        raise ValueError(f"{label} must be a selection mapping")
    unknown = set(selection) - {"indices", "expression"}
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    _index_sequence(selection.get("indices"), f"{label}.indices")
    expression = selection.get("expression")
    if expression is not None and (not isinstance(expression, str) or "\0" in expression):
        raise ValueError(f"{label}.expression must be text")


_SAVED_PRIMITIVE_FIELDS = frozenset({
    "type", "action", "kind", "id", "groups", "options"})


def _validated_saved_primitive(message, label: str) -> None:
    if not isinstance(message, Mapping):
        raise ValueError(f"{label} must be a primitive mapping")
    unknown = set(message) - _SAVED_PRIMITIVE_FIELDS
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    if message.get("type") != "primitive":
        raise ValueError(f"{label}.type must be 'primitive'")
    if message.get("action") != "add":
        raise ValueError(f"{label}.action must be 'add'")
    kind = _optional_text(message.get("kind"), f"{label}.kind", required=True)
    arity = _MEASURE_ARITY.get(kind)
    if arity is None:
        raise ValueError(f"{label}.kind must be one of {sorted(_MEASURE_ARITY)}")
    _optional_text(message.get("id"), f"{label}.id", required=True)
    groups = _saved_sequence(message.get("groups"), f"{label}.groups")
    if len(groups) != arity:
        raise ValueError(f"{label}.groups needs {arity} atom groups")
    for i, group in enumerate(groups):
        atoms = _index_sequence(group, f"{label}.groups[{i}]")
        if not atoms:
            raise ValueError(f"{label}.groups[{i}] must not be empty")
    options = message.get("options")
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError(f"{label}.options must be a mapping")
    unknown = set(options) - {"opacity", "label", "text"}
    if unknown:
        raise ValueError(
            f"{label}.options has unknown field(s): {sorted(unknown)}")
    from .live import _finite_json, _safe_control_json
    _finite_json(options, f"{label}.options")
    _safe_control_json(options, f"{label}.options")
    if options.get("label") is not None:
        _strict_saved_bool(options["label"], f"{label}.options.label")
    if options.get("text") is not None:
        _optional_text(options["text"], f"{label}.options.text", required=True)
    if kind == "label" and options.get("text") is None:
        raise ValueError(f"{label}.options.text is required for a label")
    if options.get("opacity") is not None:
        opacity = _finite_number(options["opacity"], f"{label}.options.opacity")
        if not 0.0 <= opacity <= 1.0:
            raise ValueError(f"{label}.options.opacity must be in [0, 1]")
    if kind == "label":
        _optional_text(options.get("text"), f"{label}.options.text", required=True)


def _validated_object_spec(spec: Mapping, label: str) -> None:
    kind = spec.get("kind")
    if kind not in ("model", "volume"):
        raise ValueError(f"{label} kind must be model or volume, got {kind!r}")
    allowed = _MODEL_OBJECT_FIELDS if kind == "model" else _VOLUME_OBJECT_FIELDS
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
    _safe_object_id(spec.get("id"), f"{label}.id")
    _optional_text(spec.get("name"), f"{label}.name", required=True)
    _optional_text(spec.get("group"), f"{label}.group")
    if spec.get("group_key") is not None:
        _safe_object_id(spec["group_key"], f"{label}.group_key")
        if spec.get("group") is None:
            raise ValueError(f"{label}.group_key needs a group name")
    source_kind = None
    source = spec.get("source")
    if source is not None:
        source_kind = _validated_source_metadata(source, f"{label}.source")
    _validated_data_reference(spec, label, kind)
    if spec.get("data") is None and source_kind != "file":
        raise ValueError(f"{label} needs bundled data or a single-file source")
    _validated_clip(spec.get("clip"), f"{label}.clip")
    _validated_sphere(spec.get("sphere"), f"{label}.sphere",
                      volume=kind == "volume")
    for key in ("visible", "interactions", "context", "negative_visible",
                "is_resolution", "color_by_resolution", "group_paired"):
        _optional_bool(spec.get(key), f"{label}.{key}")
    if spec.get("group_paired") and _saved_group_key(spec) is None:
        raise ValueError(f"{label}.group_paired needs a group")
    for key in ("pinned_to", "camera_ref", "map_source"):
        if spec.get(key) is not None:
            _safe_object_id(spec[key], f"{label}.{key}")
    if spec.get("resolutions") is not None:
        resolutions = spec["resolutions"]
        if not isinstance(resolutions, Mapping):
            raise ValueError(f"{label}.resolutions must be a mapping")
        for key, value in resolutions.items():
            _optional_text(key, f"{label}.resolutions key", required=True)
            _safe_object_id(value, f"{label}.resolutions[{key!r}]")

    if kind == "model":
        if spec.get("rep") is None:
            raise ValueError(f"{label}.rep is required")
        rep = _saved_repr_type(spec["rep"], f"{label}.rep")
        spec["rep"] = rep
        reps = None
        if spec.get("reps") is not None:
            rows = _saved_sequence(spec["reps"], f"{label}.reps")
            if not rows:
                raise ValueError(f"{label}.reps must not be empty")
            reps = [_saved_repr_type(row, f"{label}.reps") for row in rows]
            spec["reps"] = reps
        if reps is not None and rep is not None and reps[0] != rep:
            raise ValueError(f"{label}.reps must begin with rep")
        _validated_model_color(spec.get("color"), f"{label}.color")
        if spec.get("color_default") is not None:
            from .live import _normalized_wire_color
            _normalized_wire_color(spec["color_default"], f"{label}.color_default")
        attribute = spec.get("attribute")
        if attribute is not None:
            _validated_saved_attribute(attribute, f"{label}.attribute")
        if spec.get("color") in _MODEL_VALUE_ATTRIBUTES:
            if not isinstance(attribute, Mapping) \
                    or attribute.get("name") != spec.get("color"):
                raise ValueError(
                    f"{label} value color {spec['color']!r} needs matching attribute")
        _text_sequence(spec.get("hidden_types"), f"{label}.hidden_types",
                       allowed=_STRUCTURE_TYPES)
        _index_sequence(spec.get("hidden_atoms"), f"{label}.hidden_atoms")
        _validated_saved_selection(spec.get("selection"), f"{label}.selection") \
            if spec.get("selection") is not None else None
        if spec.get("context") and not (
                (spec.get("selection") or {}).get("indices") or []):
            raise ValueError(f"{label}.context needs a non-empty selection")
        _validated_saved_edits(spec.get("edits"), f"{label}.edits")
        phil = spec.get("edits_phil")
        if phil is not None and spec.get("edits") is None:
            raise ValueError(f"{label}.edits_phil needs edit summaries")
        if spec.get("edits") and phil is None:
            raise ValueError(f"{label} saved edit summaries without restraint PHIL")
        if phil is not None and (
                not isinstance(phil, str) or not phil.strip() or "\0" in phil
                or any((ord(c) < 32 and c not in "\t\n\r") or ord(c) == 127
                       for c in phil)):
            raise ValueError(f"{label}.edits_phil must be restraint PHIL text")
        primitive_ids = set()
        for i, message in enumerate(
                _saved_sequence(spec.get("primitives"), f"{label}.primitives")):
            _validated_saved_primitive(message, f"{label}.primitives[{i}]")
            primitive_id = message["id"]
            if primitive_id in primitive_ids:
                raise ValueError(
                    f"{label}.primitives has duplicate id {primitive_id!r}")
            primitive_ids.add(primitive_id)
        seen = set()
        for i, layer in enumerate(_saved_sequence(spec.get("reprs"), f"{label}.reprs")):
            _validated_saved_rep(layer, f"{label}.reprs[{i}]")
            layer_id = layer.get("id")
            if layer_id is not None:
                if layer_id in seen:
                    raise ValueError(f"{label}.reprs has duplicate id {layer_id!r}")
                seen.add(layer_id)
        if spec.get("clip_depth") is not None:
            depth = _finite_number(spec["clip_depth"], f"{label}.clip_depth")
            if depth <= 0:
                raise ValueError(f"{label}.clip_depth must be positive")
        if spec.get("conformer") is not None:
            spec["conformer"] = _optional_text(
                spec["conformer"], f"{label}.conformer", required=True).strip()
        return

    for key in ("iso", "negative_iso"):
        if spec.get(key) is not None:
            _finite_number(spec[key], f"{label}.{key}")
    if spec.get("negative_iso") is not None and spec["negative_iso"] < 0:
        raise ValueError(f"{label}.negative_iso must be non-negative")
    if spec.get("iso_kind") is not None and spec["iso_kind"] not in _ISO_KINDS:
        raise ValueError(f"{label}.iso_kind must be relative or absolute")
    for key in ("color", "negative_color"):
        _validated_saved_color(spec.get(key), f"{label}.{key}")
    if spec.get("negative_color") is None and (
            spec.get("negative_iso") is not None
            or spec.get("negative_opacity") is not None
            or spec.get("negative_style") is not None
            or spec.get("negative_visible") is False):
        raise ValueError(f"{label} negative-contour state needs negative_color")
    for key in ("opacity", "negative_opacity"):
        if spec.get(key) is not None:
            _normalized_volume_opacity(spec[key])
    for key in ("style", "negative_style"):
        if spec.get(key) is not None:
            _normalized_volume_style(spec[key])
    if spec.get("mask_radius") is not None:
        radius = _finite_number(spec["mask_radius"], f"{label}.mask_radius")
        if radius <= 0:
            raise ValueError(f"{label}.mask_radius must be positive")
    if spec.get("position") is not None:
        _finite_vec3(spec["position"], f"{label}.position")
    localres_domain = _finite_vec2(
        spec.get("localres_domain"), f"{label}.localres_domain")
    if localres_domain is not None and localres_domain[1] <= localres_domain[0]:
        raise ValueError(f"{label}.localres_domain max must exceed min")
    if spec.get("downsample") is not None:
        factor = _strict_index(spec["downsample"], f"{label}.downsample")
        if factor < 1:
            raise ValueError(f"{label}.downsample must be a positive integer")
    if spec.get("downsample_source") is not None \
            and spec["downsample_source"] not in ("user", "auto"):
        raise ValueError(
            f"{label}.downsample_source must be 'user' or 'auto'")
    if spec.get("downsample_source") == "auto" \
            and (spec.get("downsample") or 1) <= 1:
        raise ValueError(
            f"{label}.downsample_source 'auto' needs a factor above 1")
    box = spec.get("box")
    if box is not None:
        if not isinstance(box, Mapping):
            raise ValueError(f"{label}.box must be a mapping")
        unknown = set(box) - {"center", "radius"}
        if unknown:
            raise ValueError(f"{label}.box has unknown field(s): {sorted(unknown)}")
        _finite_vec3(box.get("center"), f"{label}.box.center")
        radius = _finite_number(box.get("radius"), f"{label}.box.radius")
        if radius <= 0:
            raise ValueError(f"{label}.box.radius must be positive")


def _saved_group_key(spec: Mapping) -> Optional[str]:
    return spec.get("group_key") or spec.get("group")


def _validate_references(doc: Mapping) -> None:
    """Cross-check object ids and dependent volumes before any restore starts."""
    objects = doc["objects"]
    by_id = {}
    model_ids = set()
    volume_ids = set()
    for i, spec in enumerate(objects):
        object_id = spec["id"]
        if object_id in by_id:
            raise ValueError(f"duplicate saved object id {object_id!r}")
        by_id[object_id] = spec
        (model_ids if spec["kind"] == "model" else volume_ids).add(object_id)
    active = doc.get("active")
    if active is not None and active not in model_ids:
        raise ValueError(f"active model id {active!r} is not a saved model")
    model_groups = {
        _saved_group_key(spec) for spec in objects
        if spec["kind"] == "model" and _saved_group_key(spec) is not None}
    paired_by_group = {}
    group_names = {}
    for spec in objects:
        group = _saved_group_key(spec)
        if not group:
            continue
        paired = spec.get("group_paired")
        if group in paired_by_group and paired_by_group[group] != paired:
            raise ValueError(
                f"saved group {group!r} has inconsistent pairing state")
        if group in group_names and group_names[group] != spec.get("group"):
            raise ValueError(f"saved group {group!r} has inconsistent names")
        paired_by_group[group] = paired
        group_names[group] = spec.get("group")
    group_kinds = {}
    for spec in objects:
        group = _saved_group_key(spec)
        if group:
            kinds = group_kinds.setdefault(group, {"models": 0, "volumes": 0})
            kinds["models" if spec["kind"] == "model" else "volumes"] += 1
    for group, paired in paired_by_group.items():
        kinds = group_kinds[group]
        if paired is True and (kinds["models"] != 1 or kinds["volumes"] < 1):
            raise ValueError(
                f"saved paired group {group!r} needs one model and at least one map")
    resolution_parents = {}
    for spec in objects:
        if spec["kind"] != "volume" or not spec.get("is_resolution"):
            continue
        parent = spec.get("pinned_to")
        if parent in resolution_parents:
            raise ValueError(
                f"saved object {parent!r} has more than one resolution map")
        resolution_parents[parent] = spec["id"]
    for i, spec in enumerate(objects):
        label = f"saved object {spec['id']!r}"
        for key in ("pinned_to", "camera_ref", "map_source"):
            ref = spec.get(key)
            if ref is not None:
                if ref not in by_id:
                    raise ValueError(f"{label}.{key} references missing object {ref!r}")
                if key == "pinned_to" and (
                        by_id[ref]["kind"] != "volume"
                        or by_id[ref].get("is_resolution")):
                    raise ValueError(
                        f"{label}.{key} must reference a full-map volume")
        if spec["kind"] != "volume":
            if spec.get("pinned_to") is not None:
                raise ValueError(f"{label}.pinned_to is only valid on a volume")
            if spec.get("resolutions") is not None:
                raise ValueError(f"{label}.resolutions is only valid on a volume")
            continue
        if spec.get("pinned_to") is not None and not spec.get("is_resolution"):
            raise ValueError(f"{label}.pinned_to requires is_resolution")
        if spec.get("is_resolution"):
            if spec.get("pinned_to") is None:
                raise ValueError(f"{label} is a resolution map without a parent")
            if spec.get("visible") is not False:
                raise ValueError(f"{label} resolution maps must restore hidden")
            if spec.get("color_by_resolution"):
                raise ValueError(f"{label} resolution maps cannot color themselves")
        if spec.get("pinned_to") == spec["id"]:
            raise ValueError(f"{label} cannot pin to itself")
        if spec.get("color_by_resolution") and spec["id"] not in resolution_parents:
            raise ValueError(f"{label} colors by a resolution map that is not pinned")
        if spec.get("mask_radius") is not None:
            group = _saved_group_key(spec)
            if group not in model_groups:
                raise ValueError(f"{label} mask needs a model in its group")
            if paired_by_group.get(group) is False:
                raise ValueError(f"{label} mask needs a paired model/map group")
        resolutions = spec.get("resolutions")
        if resolutions:
            for key, ref in resolutions.items():
                target = by_id.get(ref)
                if target is None:
                    raise ValueError(
                        f"{label}.resolutions[{key!r}] references missing object {ref!r}")
                if (target["kind"] != "volume"
                        or not target.get("is_resolution")
                        or target.get("pinned_to") != spec["id"]):
                    raise ValueError(
                        f"{label}.resolutions[{key!r}] must reference a "
                        "resolution map pinned to it")


def _json_object_pairs(pairs: list) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"view JSON has duplicate object key {key!r}")
        out[key] = value
    return out


def _validated_view_document(doc, path: Path) -> dict:
    """Reject malformed view state before a restore can clear the scene."""
    if not isinstance(doc, Mapping):
        raise ValueError(f"{path.name} is not a pxviewer view document")
    unknown = set(doc) - _VIEW_FIELDS
    if unknown:
        raise ValueError(
            f"{path.name} has unknown view field(s): {sorted(unknown)}")
    if doc.get("format") != VIEW_FORMAT:
        raise ValueError(f"{path.name} is not a pxviewer view file")
    version = doc.get("version")
    if isinstance(version, (bool, np.bool_)) or not isinstance(version, int) \
            or version != VIEW_VERSION:
        raise ValueError(f"{path.name} has no valid view version")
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
        marker_ids = set()
        for i, marker in enumerate(markers):
            _validated_marker(marker, f"{path.name} marker {i}")
            if marker["id"] in marker_ids:
                raise ValueError(f"{path.name} has duplicate marker id {marker['id']!r}")
            marker_ids.add(marker["id"])
    active = doc.get("active")
    if active is not None:
        _safe_object_id(active, f"{path.name} active")
    if doc.get("bundle_data") is not None:
        _strict_saved_bool(doc["bundle_data"], f"{path.name} bundle_data")
    if doc.get("background") is not None:
        from .live import _normalized_wire_color
        _normalized_wire_color(doc["background"], f"{path.name} background")
    if doc.get("camera") is not None:
        _validated_camera(doc["camera"], f"{path.name} camera")
    if doc.get("saved") is not None:
        saved = _optional_text(doc["saved"], f"{path.name} saved", required=True)
        try:
            time.strptime(saved, "%Y-%m-%d %H:%M:%S")
        except ValueError as exc:
            raise ValueError(f"{path.name} has a malformed saved timestamp") from exc
    _validate_references(doc)
    return dict(doc)


def load_view(app, path) -> dict:
    """Restore a saved view into ``app``. Returns ``{spec_id: new_id}``.

    Document validation and every data-file parse happen before the live scene
    is touched. A source reference that no longer resolves still strands only
    that object; malformed JSON, malformed state, or missing bundled data fails
    the whole load with the existing scene intact.
    """
    path = _normalized_filesystem_path(path, "view path")
    if not path.is_file() and not str(path).endswith(".json"):
        # save_view('scene') writes 'scene.pxview.json' — take the bare name too
        # rather than a FileNotFoundError on a path save accepted (figfuzz n05).
        suffixed = path.with_suffix(VIEW_SUFFIX)
        if suffixed.is_file():
            path = suffixed
    path = _normalized_input_path(path, "view path")
    try:
        with path.open("rb") as handle:
            raw_bytes = handle.read(_VIEW_JSON_LIMIT + 1)
        if len(raw_bytes) > _VIEW_JSON_LIMIT:
            raise ValueError(f"{path.name} is too large to be a view document")
        raw = json.loads(raw_bytes.decode("utf-8"),
                         object_pairs_hook=_json_object_pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name} is not readable view JSON") from exc
    doc = _validated_view_document(raw, path)

    prepared = []
    for spec in doc["objects"]:
        try:
            obj = _prepare_object(spec, path)
        except Exception as exc:
            raise ValueError(
                f"could not restore saved object {spec['id']!r}: {exc}") from exc
        if obj is not None:
            prepared.append((spec, obj))
    try:
        prepared_groups = _validate_prepared_links(doc, prepared)
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("saved object relationships did not validate") from exc

    app.stop_demo()
    id_map = {}
    pending = []          # (spec, kind, new_id) — state applied after all loads
    groups = {key: {"models": [], "volumes": [], "name": info["name"],
                    "paired": info["paired"], "mmm": info["mmm"]}
              for key, info in prepared_groups.items()}

    def note(spec, kind, nid):
        if nid:
            id_map[spec["id"]] = nid
            pending.append((spec, kind, nid))
            g = _saved_group_key(spec)
            if g:
                group = groups.setdefault(
                    g, {"models": [], "volumes": [], "name": spec.get("group"),
                        "paired": None, "mmm": None})
                group["models" if kind == "model" else "volumes"].append(nid)
                group["paired"] = spec.get("group_paired")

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
            app.remove_reflections(rid)
        for vid in [v["id"] for v in list(app._volumes)]:
            app.remove_volume(vid)
        for mid in [m["id"] for m in list(app._models)]:
            app.remove_model(mid)

        for spec, obj in prepared:
            kind = spec["kind"]
            nid = _add_prepared_object(app, spec, obj)
            note(spec, kind, nid)

        # Pairing: objects that shared a group go back into one group and, when
        # the shape permits, one map-model manager so mask/alignment semantics
        # hold. The saved name, not a synthesized pair label, is restored.
        for key, members in groups.items():
            _restore_saved_group(app, members.get("name") or key, members)

        for spec, kind, nid in pending:
            if kind == "model":
                _apply_model_state(app, spec, nid)
            else:
                _apply_volume_state(app, spec, nid)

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
                app.set_color_by_resolution(nid, True)

    active = id_map.get(doc.get("active") or "")
    if active:
        app.set_active_model(active)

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
        app._draw_markers()
        app._emit_loaded_changed()

    background = doc.get("background")
    camera = doc.get("camera")
    control = app._control_session()
    if background and control is not None:
        control.set_background(background)
    if camera and control is not None:
        # The camera is the last word: a camera-set into a building viewer loses
        # to the build's auto-frame, and the page may not even be connected here
        # (blocking to wait for it starves the navigation itself). set_camera
        # arms a one-shot that the session delivers on the client's "ready" —
        # the post-build ack that puts it safely behind the frame.
        control.set_camera(camera)
    return id_map


def _source_file_current(source: Mapping, path: Path) -> bool:
    """True when a file reference still names the bytes the view recorded."""
    try:
        stat = path.stat()
    except OSError:
        return False
    if source.get("size") is not None and stat.st_size != source["size"]:
        return False
    if source.get("mtime") is not None \
            and abs(stat.st_mtime - float(source["mtime"])) > 1e-6:
        return False
    return True


def _saved_data_path(path: Path, reference: str) -> Path:
    """Resolve a bundled path beneath this view's data directory, rejecting links out."""
    rel = PurePosixPath(reference)
    data_dir = path.parent / rel.parts[0]
    if data_dir.is_symlink() or not data_dir.is_dir():
        raise ValueError(f"view data missing: {reference}")
    raw = path.parent.joinpath(*rel.parts)
    try:
        root = data_dir.resolve(strict=True)
        resolved = raw.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"view data missing: {reference}") from exc
    if resolved.parent != root or not resolved.is_file():
        raise ValueError(f"view data path escapes the bundle: {reference}")
    return resolved


def _prepare_object(spec: Mapping, path: Path):
    """Read and semantic-check an object's bytes before the scene changes."""
    file_path = None
    fetched_dir = None
    if spec.get("data") is not None:
        file_path = _saved_data_path(path, spec["data"])
    else:
        source = spec.get("source") or {}
        source_path = _normalized_filesystem_path(
            source.get("path"), "object source path")
        if source_path.exists() and not source_path.is_file():
            raise ValueError(f"object source is not a file: {source_path}")
        if source_path.is_file() and _source_file_current(source, source_path):
            file_path = source_path
        elif source.get("fetched"):
            file_path, fetched_dir = _fetch_to_file(source["fetched"], spec)
    if file_path is None:
        return None
    try:
        if spec["kind"] == "model":
            from .live import LiveSession
            session = LiveSession.from_model_file(str(file_path))
            _validate_model_runtime(spec, session)
            return session
        from .volume_io import VolumeData
        data = VolumeData.from_map_file(str(file_path))
        _validate_volume_runtime(spec, data)
        return data
    finally:
        if fetched_dir is not None:
            fetched_dir.cleanup()


def _fetch_to_file(fetched: Mapping, spec: Mapping):
    """Re-download a fetched object's data when the view references it."""
    entity = "model" if spec["kind"] == "model" else "map"
    pdb_id = fetched.get("pdb_id")
    emdb_number = fetched.get("emdb_number")
    from . import fetch as fetchmod
    fetched_dir = tempfile.TemporaryDirectory(prefix="pxview-fetch-")
    try:
        paths = fetchmod.fetch_entry(
            entities=[entity], work_dir=Path(fetched_dir.name),
            pdb_id=pdb_id, emdb_number=emdb_number)
        file_path = _normalized_input_path(
            paths.get(entity), "fetched object path")
        if file_path.parent != Path(fetched_dir.name):
            raise ValueError("fetched object escaped its temporary directory")
    except Exception:
        fetched_dir.cleanup()
        raise
    return file_path, fetched_dir


def _model_atom_count(session) -> int:
    count = getattr(session, "_n_atoms", None)
    if count is not None:
        return _strict_index(count, "model atom count")
    model = getattr(session, "model", None)
    if model is None:
        raise ValueError("model session has no atom count")
    return _strict_index(len(model.get_sites_cart()), "model atom count")


def _validate_model_runtime(spec: Mapping, session) -> None:
    """Check saved atom indices and attributes against the parsed model."""
    n_atoms = _model_atom_count(session)
    label = f"saved model {spec['id']!r}"
    for field, indices in (
            ("hidden_atoms", spec.get("hidden_atoms")),
            ("selection", (spec.get("selection") or {}).get("indices"))):
        for index in indices or []:
            if index >= n_atoms:
                raise ValueError(f"{label}.{field} index {index} is outside the model")
    for i, edit in enumerate(spec.get("edits") or []):
        for index in edit.get("i_seqs") or []:
            if index >= n_atoms:
                raise ValueError(
                    f"{label}.edits[{i}] index {index} is outside the model")
    for i, layer in enumerate(spec.get("reprs") or []):
        if layer.get("on") is not None:
            _decode_index_set(layer["on"], n_atoms)
        if layer.get("color") == "attribute":
            attr = layer.get("attribute") or {}
            try:
                values = session._resolve_attribute(_saved_attribute_source(attr))
            except Exception as exc:
                raise ValueError(
                    f"{label}.reprs[{i}].attribute names absent values") from exc
            if len(values) != n_atoms:
                raise ValueError(
                    f"{label}.reprs[{i}].attribute has {len(values)} values "
                    f"for {n_atoms} atoms")
    for i, message in enumerate(spec.get("primitives") or []):
        for j, group in enumerate(message.get("groups") or []):
            for index in group:
                if index >= n_atoms:
                    raise ValueError(
                        f"{label}.primitives[{i}].groups[{j}] is outside the model")
    phil = spec.get("edits_phil")
    if phil is not None:
        from . import edits
        model = getattr(session, "model", None)
        if model is None:
            raise ValueError(f"{label} cannot restore restraint edits")
        scope = edits.edits_from_phil(phil, model)
        edits.validate(scope)
        summaries = spec.get("edits")
        kinds = [kind for kind, _ in edits.entries(scope)]
        if not kinds:
            raise ValueError(f"{label}.edits_phil contains no restraint edits")
        if summaries is not None:
            if len(summaries) != len(kinds):
                raise ValueError(
                    f"{label}.edits summaries do not match edits_phil")
            if [summary.get("kind") for summary in summaries] != kinds:
                raise ValueError(
                    f"{label}.edits summary kinds do not match edits_phil")
            scope_entries = list(edits.entries(scope))
            for summary, (kind, obj) in zip(summaries, scope_entries):
                if summary.get("i_seqs") is None:
                    continue
                expected = [
                    i for sel in edits.selections_of(kind, obj)
                    for i in model.selection(sel).iselection()]
                if list(summary["i_seqs"]) != expected:
                    raise ValueError(
                        f"{label}.edits summary atoms do not match edits_phil")
        edits.set_edits(model, scope)
        edits.build_restraints(model, force=True)
        session._pxviewer_saved_edits_scope = scope
    conformer = spec.get("conformer")
    if conformer is not None:
        arrays = getattr(getattr(session, "_data", None), "arrays", None)
        raw_altlocs = getattr(arrays, "altloc", None)
        altlocs = set() if raw_altlocs is None else {
            str(alt).strip() for alt in raw_altlocs if str(alt).strip()}
        if conformer.strip() not in altlocs:
            raise ValueError(f"{label}.conformer names an absent altloc")
    attribute = spec.get("attribute")
    if attribute is None:
        return
    resolve = getattr(session, "_resolve_attribute", None)
    if not callable(resolve):
        raise ValueError(f"{label} cannot resolve attribute {attribute['name']!r}")
    try:
        values = resolve(_saved_attribute_source(attribute))
    except Exception as exc:
        raise ValueError(
            f"{label}.attribute names values absent from the model data") from exc
    if len(values) != n_atoms:
        raise ValueError(
            f"{label}.attribute has {len(values)} values for {n_atoms} atoms")


def _validate_volume_runtime(spec: Mapping, data) -> None:
    """The parsed grid itself is checked by VolumeData; bound display state here."""
    factor = spec.get("downsample") or 1
    grid = tuple(getattr(data, "grid", ()) or ())
    origin = tuple(getattr(data, "origin", ()) or ())
    if len(grid) != 3 or len(origin) != 3:
        return
    try:
        if any(isinstance(v, (bool, np.bool_)) for v in (*grid, *origin)):
            raise TypeError
        grid = tuple(operator.index(dim) for dim in grid)
        origin = tuple(operator.index(offset) for offset in origin)
    except TypeError as exc:
        raise ValueError("parsed volume grid and origin must be integers") from exc
    if any(dim <= 0 for dim in grid):
        raise ValueError("parsed volume grid dimensions must be positive")
    for axis, (dim, offset) in enumerate(zip(grid, origin)):
        # VolumeData.decimated starts at -origin mod factor; a factor past that
        # lattice point's axis range samples no voxel at all on the axis.
        if (-offset) % factor >= dim:
            raise ValueError(
                f"saved volume {spec['id']!r} downsamples axis {axis} "
                f"past its {grid} grid")


def _saved_group_mmm(name: str, model_session, volume_data: list):
    """Build a saved pair manager before the live scene is touched."""
    model = getattr(model_session, "model", None)
    get_sites = getattr(model, "get_sites_cart", None)
    if model is None or not callable(get_sites):
        raise ValueError(f"saved group {name!r} has a model without cctbx data")
    map_ids = [data.map_id for data in volume_data]
    if len(set(map_ids)) != len(map_ids):
        raise ValueError(f"saved group {name!r} has duplicate map ids")
    # cctbx owns the primary map id: keep the manager's saved map_manager map in
    # that slot so masks can still address every saved map id after restore.
    primary = next((i for i, data in enumerate(volume_data)
                    if data.map_id == "map_manager"), 0)
    volume_data = [volume_data[primary], *volume_data[:primary],
                   *volume_data[primary + 1:]]
    map_ids = [data.map_id for data in volume_data]

    from iotbx.map_model_manager import map_model_manager

    from . import edits

    for data in volume_data:
        mm = data.map_manager
        data._pxviewer_saved_external_origin = tuple(
            getattr(mm, "_pxviewer_external_origin",
                    getattr(mm, "external_origin", (0, 0, 0))) or (0, 0, 0))
    with edits.RESTRAINT_BUILD_LOCK:
        mmm = map_model_manager(
            model=model,
            map_manager=volume_data[0].map_manager,
            extra_map_manager_list=[data.map_manager for data in volume_data[1:]],
            extra_map_manager_id_list=map_ids[1:],
            ignore_symmetry_conflicts=True)
        scope = getattr(model_session, "_pxviewer_saved_edits_scope", None)
        if scope is not None:
            # Pairing can install the map's cell symmetry on the model; rebuilt
            # restraints have to be interpreted in that final working frame.
            edits.set_edits(model, scope)
            edits.build_restraints(model, force=True)
        return mmm


def _validate_prepared_links(doc: Mapping, prepared: list) -> dict:
    """Check dependent objects and prepare pair managers before scene teardown."""
    loaded = {spec["id"] for spec, _ in prepared}
    if doc.get("active") is not None and doc["active"] not in loaded:
        raise ValueError(f"active model id {doc['active']!r} did not restore")
    expected_groups = {}
    for spec in doc["objects"]:
        group = _saved_group_key(spec)
        if not group:
            continue
        entry = expected_groups.setdefault(
            group, {"models": [], "volumes": [], "paired": None,
                    "name": spec.get("group")})
        entry["models" if spec["kind"] == "model" else "volumes"].append(spec["id"])
        entry["paired"] = spec.get("group_paired")
    prepared_by_id = {spec["id"]: (spec, obj) for spec, obj in prepared}
    active_id = doc.get("active")
    active_atoms = None
    if active_id is not None:
        _, active_obj = prepared_by_id[active_id]
        active_atoms = _model_atom_count(active_obj)
    for i, marker in enumerate(doc.get("markers") or []):
        atom = marker.get("atom")
        if atom is None:
            continue
        if active_atoms is None or atom >= active_atoms:
            raise ValueError(
                f"marker {i} atom index {atom} is outside the active model")
    models_by_group = {}
    volumes_by_group = {}
    for spec, obj in prepared:
        group = _saved_group_key(spec)
        if spec["kind"] == "model":
            models_by_group.setdefault(group, []).append((spec, obj))
        else:
            volumes_by_group.setdefault(group, []).append((spec, obj))
    resolution_parents = {
        spec.get("pinned_to") for spec, _ in prepared
        if spec["kind"] == "volume" and spec.get("is_resolution")}
    for spec, obj in prepared:
        label = f"saved object {spec['id']!r}"
        for key in ("pinned_to", "camera_ref", "map_source"):
            ref = spec.get(key)
            if ref is not None and ref not in loaded:
                raise ValueError(f"{label}.{key} did not restore")
        if spec["kind"] != "volume":
            continue
        if spec.get("mask_radius") is not None:
            models = models_by_group.get(_saved_group_key(spec)) or []
            if len(models) != 1:
                raise ValueError(
                    f"{label} mask needs exactly one restored model in its group")
        if spec.get("color_by_resolution"):
            if spec["id"] not in resolution_parents:
                raise ValueError(f"{label} resolution map did not restore")
            res_spec, res_obj = next(
                (s, o) for s, o in prepared
                if s["kind"] == "volume" and s.get("is_resolution")
                and s.get("pinned_to") == spec["id"])
            from .volume_io import grid_affine
            res_origin, res_steps = grid_affine(res_obj.map_manager)
            full_origin, full_steps = grid_affine(obj.map_manager)
            if tuple(getattr(res_obj, "grid", ())) != tuple(getattr(obj, "grid", ())) \
                    or not getattr(res_obj, "grid", None) \
                    or not (np.allclose(res_origin, full_origin)
                            and np.allclose(res_steps, full_steps)):
                raise ValueError(
                    f"{label} resolution map grid does not match the full map")
        for ref in (spec.get("resolutions") or {}).values():
            if ref not in loaded:
                raise ValueError(f"{label}.resolutions did not restore")

    groups = {}
    for name, expected in expected_groups.items():
        models = models_by_group.get(name, [])
        volumes = volumes_by_group.get(name, [])
        paired = expected["paired"]
        if paired is True:
            if expected["models"] != [s["id"] for s, _ in models] \
                    or sorted(expected["volumes"]) != sorted(
                        s["id"] for s, _ in volumes):
                raise ValueError(
                    f"saved paired group {name!r} lost an object on restore")
            mmm = _saved_group_mmm(
                name, models[0][1], [data for _, data in volumes])
        elif paired is None and len(expected["models"]) == 1 \
                and expected["volumes"] and len(models) == 1 and volumes:
            # Views written before group_paired existed treated a model+map
            # group as the pairable shape; keep that compatibility only when the
            # saved group itself had that shape, not when a stale source merely
            # left one model behind.
            mmm = _saved_group_mmm(
                name, models[0][1], [data for _, data in volumes])
        else:
            mmm = None
        groups[name] = {"paired": paired, "mmm": mmm,
                        "name": expected["name"]}
    return groups


def _restore_saved_group(app, name: str, members: Mapping) -> None:
    """Install the prepared group's cctbx manager, or its label-only membership."""
    models = [app._model_entry(mid) for mid in members["models"]]
    volumes = [app._volume_entry(vid) for vid in members["volumes"]]
    if not models and not volumes:
        return
    paired = members.get("paired")
    mmm = members.get("mmm")
    if paired is True and mmm is None:
        raise ValueError(f"saved paired group {name!r} did not prepare")
    if paired is False or mmm is None:
        gid = app._new_group(name, label="saved group")
        for entry in (*models, *volumes):
            entry["group"] = gid
        return

    gid = app._new_group(name, mmm=mmm)
    mentry = models[0]
    mentry["group"] = gid
    for entry in volumes:
        entry["group"] = gid
        mm = entry["data"].map_manager
        entry["external_origin_hint"] = getattr(
            entry["data"], "_pxviewer_saved_external_origin", tuple(
                getattr(mm, "_pxviewer_external_origin",
                        getattr(mm, "external_origin", (0, 0, 0))) or (0, 0, 0)))
    # The manager moved model and maps into the shared working frame; refresh
    # the wire model and every served map in that same frame.
    mentry["session"].push(mmm.model().get_sites_cart().as_numpy_array())
    for entry in volumes:
        app._write_display_map(entry["id"], entry["data"])


def _add_prepared_object(app, spec: Mapping, obj) -> str:
    source = dict(spec["source"]) if spec.get("source") is not None else None
    if spec["kind"] == "model":
        mid = app._add_model(obj, spec.get("name") or "model")
        app._model_entry(mid)["source"] = source
        return mid
    vid = app._add_volume(
        obj, spec.get("name") or "map",
        color=spec.get("color"), iso=spec.get("iso"),
        negative_color=spec.get("negative_color"),
        iso_kind=spec.get("iso_kind") or "relative",
        style=spec.get("style") or "surface")
    app._volume_entry(vid)["source"] = source
    if spec.get("is_resolution"):
        # Set before anything draws it: the flag keeps it out of the volume
        # scene on the next reload, where a draw-first-set-later order leaks
        # a giant featureless blob over the data.
        app._volume_entry(vid)["is_resolution"] = True
        app._reload_viewport()
    return vid


def _saved_attribute_source(attribute: Mapping):
    """The named attribute, or embedded values for a raw color-by layer."""
    values = attribute.get("values")
    if values is None:
        return attribute["name"]
    return np.asarray(
        [np.nan if value is None else float(value) for value in values],
        dtype=float)


def _restored_model_attribute(session, spec: Mapping) -> dict:
    """Rebuild the app entry's value-color record from bundled per-atom values."""
    saved = spec["attribute"]
    name = saved["name"]
    values = np.asarray(
        session._resolve_attribute(_saved_attribute_source(saved)), dtype=float)
    domain = tuple(saved["domain"]) if saved.get("domain") is not None else None
    default_domain = tuple(saved["default_domain"]) \
        if saved.get("default_domain") is not None else domain
    restored = {
        "name": name,
        "values": values,
        "domain": domain,
        "default_domain": default_domain,
        "palette": saved.get("palette") or "turbo",
    }
    model = getattr(session, "model", None)
    if model is not None and name in ("mapcc", "hotspot"):
        from . import hotspots
        restored["residue_values"] = hotspots.residue_broadcast(
            model, values, reduce=min if name == "mapcc" else max)
    return restored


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
    edits_scope = getattr(entry["session"], "_pxviewer_saved_edits_scope", None)
    if edits_scope is not None:
        entry["edits"] = edits_scope
    if spec.get("color_default") is not None:
        # Before the rep apply below — the palette pick is read there.
        entry["color_default"] = spec["color_default"]
    if spec.get("conformer") is not None:
        entry["conformer"] = spec["conformer"]
    reps = spec.get("reps") or ([spec["rep"]] if spec.get("rep") else None)
    if reps:
        # App-owned layers are separate from caller-added spec["reprs"]: restore
        # the whole stack, not just its first row.
        entry["rep"], entry["reps"] = reps[0], list(reps)
        app._apply_model_rep(entry)
    session = entry["session"]
    attribute = spec.get("attribute")
    restored_attribute = _restored_model_attribute(session, spec) \
        if attribute is not None else None
    if spec.get("color") is not None:
        if restored_attribute is not None \
                and spec["color"] == restored_attribute["name"]:
            # The saved values are authoritative: do not recompute qscore/mapcc/
            # hotspots just to put the same attribute back on the entry.
            entry["color"] = spec["color"]
            entry["attribute"] = restored_attribute
            app._apply_model_rep(entry)
        else:
            app.set_model_color(mid, spec["color"])
            if restored_attribute is not None:
                entry["attribute"] = restored_attribute
    elif restored_attribute is not None:
        entry["attribute"] = restored_attribute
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
        if mode in ("view", "point"):
            entry.pop("_auto_clip_depth", None)
        app._apply_model_sphere(
            entry, mode, radius=sphere.get("radius"),
            center=sphere.get("center"),
            depth=spec.get("clip_depth") if mode == "selection" else None)
    if "clip_depth" in spec and mode not in ("view", "point"):
        # _auto_clip_depth is caller bookkeeping _apply_model_sphere declines to
        # own — the restore is the caller here, and the parked slab has to come
        # back onto the entry too or a re-save (or a later re-apply) loses it.
        entry["_auto_clip_depth"] = spec["clip_depth"]
    if spec.get("visible") is not None:
        app.set_model_visible(mid, spec["visible"])
    # Saved "interactions" flags are ignored — the Mol*-computed overlay they
    # toggled no longer exists; explicit contacts ride the primitives channel.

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
        session._send_control(dict(message))

    # Caller-added representation layers — everything past the app's own
    # main/context layers (figfuzz n05). Replayed through the session verbs so
    # selections and attribute payloads rebuild fresh; malformed ids and
    # selections were rejected before the scene was cleared.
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
    layer_id = spec.get("id")
    if layer_id in getattr(session, "_representations", {}):
        # Freshly rebuilt app-owned layers may already own a generated id that
        # was free when this caller layer was saved. Renumber the caller layer
        # rather than overwrite (or fail) the representation that owns the id.
        layer_id = None
    if spec.get("color") == "attribute":
        attr = spec.get("attribute") or {}
        domain = attr.get("domain")
        session.color_by(_saved_attribute_source(attr), type=spec.get("type"),
                         palette=attr.get("palette") or "turbo",
                         domain=tuple(domain) if domain else None,
                         on=on, id=layer_id, replace=False)
        return
    color = spec.get("color")
    session.add_representation(
        spec["type"],
        color=None if color in (None, "uniform") else color,
        color_value=spec.get("colorValue"),
        carbon_color=spec.get("carbonColor"),
        on=on,
        opacity=spec.get("opacity"),
        params=spec.get("params"),
        id=layer_id)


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
    if spec.get("localres_domain") is not None:
        # Resolution links are restored before volume appearance; go through the
        # public setter so the already-encoded localres payload is repatched too.
        app.set_localres_domain(vid, *spec["localres_domain"])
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
        app.set_volume_mask(vid, spec["mask_radius"])
    box = spec.get("box") or {}
    if box.get("center") and box.get("radius"):
        # Before the downsample: its derived file is carved off the box's.
        app.set_volume_box(vid, box["center"], box["radius"])
    # _add_volume may already have auto-decimated a large grid. Apply the saved
    # factor even when it is 1, or the restored view keeps the loader's choice.
    app.set_volume_downsample(
        vid, int(spec.get("downsample") or 1),
        _source=spec.get("downsample_source") or "user")
    if spec.get("visible") is not None:
        app.set_volume_visible(vid, bool(spec["visible"]))
