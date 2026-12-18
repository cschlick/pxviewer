"""Live coordinate streaming between Python and the pxviewer Mol* frontend.

`LiveSession` runs a small WebSocket server that streams a *fixed topology* once
and then streams coordinate frames for that same topology, driving Mol*'s
in-place (Level 1) trajectory update path in the browser. It is duplex: the
frontend reports pick events (clicks) back over the same socket.

## Wire protocol (pxviewer-live/1)

The topology (which atoms exist, their names/elements/residues/bonds) is sent
*once*; every subsequent frame carries only coordinates, positionally aligned to
that topology. See `ATOM_IDENTITY_CONTRACT` below.

Server -> client (binary, little-endian; first uint32 is a tag):
  - tag 0 TOPOLOGY : [u32 tag=0][BinaryCIF bytes]
  - tag 1 FRAME    : [u32 tag=1][u32 frameIndex][f32 * 3N]  (x0,y0,z0,x1,y1,z1,...)
  - tag 5 DELTA    : [u32 tag=5][u32 frameIndex][u32 n][u32 * n indices][f32 * 3n]
                     Only the atoms that moved. A drag moves a fixed zone of ~130 atoms
                     whatever the structure's size, so sending the whole conformation
                     makes a frame cost O(model) for O(zone) of actual news. The client
                     holds the last full conformation and patches it.

Server -> client (UTF-8 JSON text control messages):
  - {"type": "highlight", "atoms": <index-set>}                show selection overlay
  - {"type": "focus", "atoms": <index-set>}                    aim the camera
  - {"type": "primitive", "action": "add",                     draw a measurement:
     "kind": "angle"|"distance"|"dihedral"|"label",             angle/distance/
     "id": str, "groups": [[int,...],...], "options": {...}}    dihedral/label
  - {"type": "primitive", "action": "remove", "id": str}       remove one primitive
  - {"type": "primitive", "action": "clear"}                   remove all primitives
  - {"type": "representations", "reprs": [{...}, ...]}          declarative repr list
  - {"type": "click-mode", "mode": str}                        'select'|measure|'off'
  - {"type": "focus-surroundings", "enabled": bool}            native Mol* click focus view
  - {"type": "ping", "reqId": int}                             liveness probe — bypasses
                                                             the apply chain (see pong)

Client -> server (UTF-8 JSON text):
  - {"type": "ready"}                              after topology is parsed
  - {"type": "pick", "empty": bool, "atom": {...}} on click (atom omitted if empty)
  - {"type": "mouse-selection", "indices": [int]} click-built selection ('select')
  - {"type": "measure", "kind": str, "atoms": [int]} click-built measurement
  - {"type": "volume-iso-changed", "ref": str, "value": float}  wheel contouring
  - {"type": "tug-mode", "enabled": bool}                    explicitly arm atom dragging
  - {"type": "tug", "action": str, "atom": int, "target": [x,y,z]}  drag of an atom
      (action "arm" — mode enabled, drag imminent — carries no atom/target)
  - {"type": "screenshot-result", "reqId": int, "dataUri": str}  rendered viewport
  - {"type": "background-result", "reqId": int, "color": str}   viewport background #rrggbb
  - {"type": "pong", "reqId": int, "pending": int, "busy": str,  liveness probe answer:
     "busyMs": int, "viewer": bool}                            answered off the apply
                                                              chain — reports what
                                                              holds it, not just life
  - {"type": "chain-stall", "ms": int, "label": str}           one state-tree update
                                                              held the apply chain
                                                              past the stall threshold

All atoms are addressed by *positional index* (row in the topology's _atom_site
table). Selections are resolved to indices entirely on the Python side; the wire
never carries a query language. An <index-set> is either {"list": [int,...]} or a
run-length {"runs": [[start,end],...]} (see `_encode_index_set`), and a highlight
with an empty set clears the selection.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import dataclasses
import json
import math
import operator
import re
import struct
import threading
import time
import warnings
from http import HTTPStatus
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, get_args

import numpy as np
from molviewspec.nodes import ColorNamesT, ComponentExpression, RepresentationTypeT

from .data import AtomArrays, encode_bcif_arrays
from .volume import (
    _normalized_finite,
    _normalized_volume_opacity,
    _normalized_volume_style,
)
from .cctbx_io import (
    ModelData,
    _normalized_attribute_name,
    _normalized_input_path,
    _normalized_output_path,
)

__all__ = ["LiveSession", "Selection", "Primitive", "ComponentExpression", "ATOM_IDENTITY_CONTRACT"]

# Representation vocabulary is MVS's RepresentationTypeT (structure subset), mapped
# to Mol*'s internal representation names. Colors are MVS ColorNamesT (uniform)
# or a Mol* color theme layered on top (e.g. 'element-symbol').
_SVG_COLOR_NAMES = set(get_args(ColorNamesT)) | {
    # Mol*'s ColorNames table has a handful of web-color extensions MVS omits.
    "laserlemon", "maroon2", "maroon3", "purple2", "purple3", "rebeccapurple",
}
_HEX_COLOR = re.compile(r"^#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$",
                        re.IGNORECASE)
_RGB_COLOR = re.compile(
    r"^rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)$",
    re.IGNORECASE)
_STRUCTURE_REPR_TYPES = set(get_args(RepresentationTypeT)) - {"isosurface"}  # isosurface is for volumes
_REPR_ALIASES = {
    "sphere": "spacefill",
    "ribbon": "cartoon",
    "ball-and-stick": "ball_and_stick",
    "molecular-surface": "surface",
    "gaussian-surface": "surface",
}
_MVS_TO_MOLSTAR_REPR = {
    "ball_and_stick": "ball-and-stick",
    "spacefill": "spacefill",
    "cartoon": "cartoon",
    "surface": "molecular-surface",
    "carbohydrate": "carbohydrate",
}
_POST_NAMES = {
    "occlusion": {"on", "off"},
    "shadow": {"on", "off"},
    "outline": {"on", "off"},
    "dof": {"on", "off"},
    "antialiasing": {"fxaa", "smaa", "off"},
    "sharpening": {"on", "off"},
    "bloom": {"on", "off"},
}
_BACKGROUND_VARIANTS = {"off", "skybox", "image", "horizontalGradient", "radialGradient"}
_CONTROL_KEYS = {"__proto__", "prototype", "constructor"}


def _safe_control_json(value: Any, label: str) -> None:
    """JSON keys that mutate an Object prototype must not enter Mol* params."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in _CONTROL_KEYS:
                raise ValueError(f"{label} contains reserved key {key!r}")
            _safe_control_json(item, label)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _safe_control_json(item, label)


def _normalized_postprocessing(post: Any) -> Dict[str, Any]:
    """A postprocessing control is a Mol* pass schema, not arbitrary JSON."""
    if not isinstance(post, Mapping):
        raise ValueError(f"post must be a mapping, got {post!r}")
    _safe_control_json(post, "postprocessing")
    allowed = set(_POST_NAMES) | {"background"}
    unknown_post = set(post) - allowed
    if unknown_post:
        raise ValueError(
            f"unknown postprocessing pass(es): {sorted(unknown_post)}")

    def mapped(name: str, value: Any, variants: set) -> Any:
        label = f"postprocessing {name}"
        if isinstance(value, str):
            if value not in variants:
                raise ValueError(f"{label} name must be one of {sorted(variants)}, got {value!r}")
            return value
        if not isinstance(value, Mapping):
            raise ValueError(
                f"{label} must be a pass name or name/params mapping, "
                f"got {value!r}")
        unknown = set(value) - {"name", "params"}
        if unknown:
            raise ValueError(f"{label} has unknown field(s): {sorted(unknown)}")
        variant = value.get("name")
        if variant is not None and (not isinstance(variant, str) or variant not in variants):
            raise ValueError(f"{label} name must be one of {sorted(variants)}, got {variant!r}")
        params = value.get("params")
        if params is not None and not isinstance(params, Mapping):
            raise ValueError(f"{label} params must be a mapping, got {params!r}")
        return dict(value)

    normalized = {}
    for name, value in post.items():
        if name != "background":
            normalized[name] = mapped(name, value, _POST_NAMES[name])
            continue
        label = "postprocessing background"
        if isinstance(value, str):
            value = {"variant": {"name": value}}
        elif isinstance(value, Mapping) and set(value) <= {"name", "params"}:
            value = {"variant": dict(value)}
        if (not isinstance(value, Mapping) or set(value) != {"variant"}
                or not isinstance(value["variant"], Mapping)):
            raise ValueError(
                f"{label} must be a variant name or variant mapping, got {value!r}")
        variant = dict(value["variant"])
        unknown = set(variant) - {"name", "params"}
        if unknown:
            raise ValueError(f"{label} variant has unknown field(s): {sorted(unknown)}")
        variant_name = variant.get("name")
        if variant_name is not None and (not isinstance(variant_name, str)
                                       or variant_name not in _BACKGROUND_VARIANTS):
            raise ValueError(
                f"{label} variant must be one of {sorted(_BACKGROUND_VARIANTS)}, "
                f"got {variant_name!r}")
        params = variant.get("params")
        if params is not None and not isinstance(params, Mapping):
            raise ValueError(f"{label} variant params must be a mapping, got {params!r}")
        normalized[name] = {"variant": variant}
    return normalized


# Cap on an inbound message. Everything the viewer sends back is small except a
# screenshot, which scales with the window: generous enough for any real one, but still
# a bound rather than None.
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024

_TAG_TOPOLOGY = 0
# ``symmetry_mate`` is a pxviewer predicate, not cctbx grammar — select_by
# splits it off before delegating to model.selection. One occurrence, joined
# to the rest of the expression by a single top-level and/or, is supported.
_MATE_PREDICATE = "symmetry_mate"
_MATE_HEAD_RE = re.compile(
    r"^(?P<neg>not\s+)?symmetry_mate\s+(?P<conj>and|or)\s+(?P<rest>.*)$", re.S)
_MATE_TAIL_RE = re.compile(
    r"^(?P<rest>.*?)\s+(?P<conj>and|or)\s+(?P<neg>not\s+)?symmetry_mate\s*$", re.S)
_TAG_FRAME = 1
_TAG_ATTRIBUTE = 2  # per-atom scalar values for color-by-attribute
_TAG_DOTS = 3       # probe2 contact-dot surface (positions + spikes + colors)
_TAG_MAP = 4        # a small live density box (affine + f32 grid); see volume_io.encode_map_box
_TAG_FRAME_DELTA = 5  # only the atoms that moved: [u32 n][u32 * n indices][f32 * 3n]
_TAG_HOTSPOT_VOLUME = 6  # a validation-severity grid drawn as a cloud; see hotspots.encode_severity_box
_TAG_LOCALRES = 7  # a second grid that colors the primary map's surface; see volume_io.encode_localres

# probe2 dot overlay channels — independently toggleable (full surface vs clashes).
PROBE_CONTACTS = 0
PROBE_CLASHES = 1
_PROBE_CHANNELS = (PROBE_CONTACTS, PROBE_CLASHES)

# cctbx bond-proxy origin_id -> _pxviewer_bond type_id (the _molstar_bond_site
# vocabulary, plus 'custm' for user-typed restraints). The mapping is also the
# draw style: covale/disulf render solid, metalc/hydrog/custm render dashed —
# so anything outside monomer-library covalent geometry and link_* origins
# (>=10, which fall to 'covale') is visually a non-standard restraint. See
# linking_class().get_bond_origin_id_labels().
_BOND_TYPE_BY_ORIGIN = {
    1: "disulf",   # SS BOND
    2: "hydrog",   # hydrogen bonds
    3: "metalc",   # metal coordination
    4: "custm",    # edits — user-supplied restraints
    5: "custm",    # glycosidic custom
    6: "custm",    # Misc. bond
    7: "custm",    # User supplied cif_link
    8: "hydrog",   # solvent network — soft distance restraints, drawn dashed
    9: "hydrog",   # reference hydrogen bonds
}


def _finite_vec3(value: Any, label: str) -> List[float]:
    """Normalize an Angstrom-space 3-vector, refusing malformed wire values."""
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    try:
        raw = list(value)
    except TypeError as exc:
        raise ValueError(
            f"{label} must be a finite 3-vector, got {value!r}") from exc
    if len(raw) != 3 or any(
            isinstance(c, (bool, str, bytes)) for c in raw):
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    try:
        return [_normalized_finite(c, label) for c in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} must be a finite 3-vector, got {value!r}") from exc


def _normalized_opacity(value: Any, label: str) -> float:
    """A drawable alpha: finite and inside [0, 1]."""
    opacity = _normalized_finite(value, label)
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"{label} must be in [0, 1], got {value!r}")
    return opacity


def _normalized_wire_color(value: Any, label: str) -> str:
    """A Mol* color the frontend can decode: an X11 name, hex or rgb()."""
    if not isinstance(value, str):
        raise ValueError(
            f"{label} must be a color string, got {value!r}")
    text = value.strip()
    lowered = text.lower()
    if lowered in _SVG_COLOR_NAMES or _HEX_COLOR.fullmatch(lowered):
        return text
    match = _RGB_COLOR.fullmatch(lowered)
    if match is not None and all(int(c) <= 255 for c in match.groups()):
        return text
    raise ValueError(
        f"{label} must be an X11 color name, #rgb/#rrggbb or rgb(), got {value!r}")


def _normalized_color_palette(palette: Any) -> Any:
    """A color-by palette is a Mol* list name or explicit wire colors."""
    if isinstance(palette, str):
        if not palette:
            raise ValueError("color palette name must be a non-empty string")
        return palette
    if isinstance(palette, (bytes, Mapping)):
        raise ValueError(f"color palette must be a name or color list, got {palette!r}")
    try:
        colors = list(palette)
    except TypeError as exc:
        raise ValueError(
            f"color palette must be a name or color list, got {palette!r}") from exc
    if not colors:
        raise ValueError("color palette must contain at least one color")
    return [_normalized_wire_color(color, "color palette entry")
            for color in colors]


def _finite_json(value: Any, label: str) -> Any:
    """Fail before non-finite numbers become NaN/Infinity in a control message."""
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON-serializable with finite numbers") from exc
    return value


def _normalized_probe_channel(channel: Any) -> int:
    """The two dot overlays are deliberately exhaustive: no ad-hoc channels."""
    if isinstance(channel, bool):
        raise ValueError(f"probe dot channel must be one of {_PROBE_CHANNELS}")
    try:
        channel = operator.index(channel)
    except TypeError as exc:
        raise ValueError(
            f"probe dot channel must be one of {_PROBE_CHANNELS}, got {channel!r}") from exc
    if channel not in _PROBE_CHANNELS:
        raise ValueError(
            f"probe dot channel must be one of {_PROBE_CHANNELS}, got {channel!r}")
    return channel


def _strict_bool(value: Any, label: str) -> bool:
    """A control flag means exactly that — truthy strings and 0/1 do not coerce."""
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def _normalized_attribute_values(values: Any, n_atoms: int, name: Any = "attribute") -> np.ndarray:
    """A one-dimensional numeric per-atom array; ``nan`` remains allowed."""
    try:
        raw = np.asarray(values)
    except Exception as exc:
        raise ValueError(f"{name!r} must be a one-dimensional numeric array") from exc
    if raw.ndim != 1 or raw.dtype == bool or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name!r} must be a one-dimensional numeric array")
    arr = raw.astype(float, copy=False)
    if arr.shape[0] != n_atoms:
        raise ValueError(
            f"{name!r} has {arr.shape[0]} values but the structure has {n_atoms} atoms")
    return arr


def _wire_atom_index(value: Any, n_atoms: int, label: str) -> int:
    """An atom index that crossed the wire: integral, non-bool and in range."""
    if isinstance(value, bool):
        raise ValueError(f"{label} {value!r} is not an atom index")
    try:
        index = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} {value!r} is not an atom index") from exc
    if not 0 <= index < n_atoms:
        raise ValueError(
            f"{label} {index} is out of range for a {n_atoms}-atom model")
    return index


def _wire_req_id(value: Any) -> int:
    """A request id from the client: an integer that cannot alias slot 1 via True."""
    if isinstance(value, bool):
        raise ValueError(f"request id must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"request id must be an integer, got {value!r}") from exc


def _normalized_volume_ref(ref: Any, *, allow_none: bool = False) -> Optional[str]:
    """A volume ref is the scene's string key; None only where the API says so."""
    if ref is None and allow_none:
        return None
    if not isinstance(ref, str) or not ref:
        raise ValueError(f"volume ref must be a non-empty string, got {ref!r}")
    return ref


def _normalized_markup_channel(channel: Any) -> int:
    """A markup channel is an integer overlay slot, not a truncatable number."""
    if isinstance(channel, bool):
        raise ValueError(f"markup channel must be an integer, got {channel!r}")
    try:
        channel = operator.index(channel)
    except TypeError as exc:
        raise ValueError(f"markup channel must be an integer, got {channel!r}") from exc
    if channel < 0:
        raise ValueError(f"markup channel must be non-negative, got {channel}")
    return channel


def _normalized_markup_primitives(primitives: Any) -> List[dict]:
    """Validate kinemage primitive payloads before they become a wire message.

    ``parse_kinemage`` is the producer, but ``show_markup`` is also a public API;
    trusting whichever dict a caller hands it lets a NaN serialize as invalid JSON
    or an unknown kind reach a mesh builder that silently drops it.
    """
    if isinstance(primitives, (str, bytes, Mapping)):
        raise ValueError("markup primitives must be a sequence of mappings")
    try:
        raw = list(primitives)
    except TypeError as exc:
        raise ValueError("markup primitives must be a sequence of mappings") from exc

    def entries(value: Any, label: str) -> list:
        if isinstance(value, (str, bytes, Mapping)):
            raise ValueError(f"{label} must be a sequence, got {value!r}")
        try:
            return list(value)
        except TypeError as exc:
            raise ValueError(f"{label} must be a sequence, got {value!r}") from exc

    def points(value: Any, label: str) -> list:
        return [_finite_vec3(point, label) for point in entries(value, label)]

    normalized: List[dict] = []
    for i, primitive in enumerate(raw):
        label = f"markup primitive {i}"
        if not isinstance(primitive, Mapping):
            raise ValueError(f"{label} must be a mapping, got {primitive!r}")
        kind = primitive.get("kind")
        if kind not in ("vectors", "dots", "balls", "triangles"):
            raise ValueError(
                f"{label} kind must be vectors, dots, balls, or triangles; "
                f"got {kind!r}")
        color = primitive.get("color")
        if isinstance(color, (str, bytes, Mapping)):
            raise ValueError(f"{label} color must be an RGB triple, got {color!r}")
        try:
            rgb = [operator.index(c) for c in color]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{label} color must be an RGB triple, got {color!r}") from exc
        if len(rgb) != 3 or any(isinstance(c, bool) or not 0 <= c <= 255 for c in rgb):
            raise ValueError(
                f"{label} color must contain three channels in [0, 255], "
                f"got {color!r}")
        out = dict(primitive)
        out["color"] = rgb
        name = out.setdefault("name", "")
        if not isinstance(name, str):
            raise ValueError(f"{label} name must be a string, got {name!r}")
        if kind == "dots":
            if "points" not in primitive:
                raise ValueError(f"{label} needs points")
            out["points"] = points(primitive["points"], f"{label} points")
        elif kind == "vectors":
            if "segments" not in primitive:
                raise ValueError(f"{label} needs segments")
            segments = []
            for segment in entries(primitive["segments"], f"{label} segments"):
                if isinstance(segment, (str, bytes, Mapping)):
                    raise ValueError(
                        f"{label} segments must contain point pairs")
                try:
                    start, end = segment
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{label} segments must contain point pairs") from exc
                segments.append([
                    _finite_vec3(start, f"{label} segment"),
                    _finite_vec3(end, f"{label} segment")])
            out["segments"] = segments
        elif kind == "balls":
            if "balls" not in primitive:
                raise ValueError(f"{label} needs balls")
            balls = []
            for ball in entries(primitive["balls"], f"{label} balls"):
                if isinstance(ball, (str, bytes, Mapping)):
                    raise ValueError(f"{label} balls must contain [point, radius]")
                try:
                    point, radius = ball
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{label} balls must contain [point, radius]") from exc
                if isinstance(radius, bool):
                    raise ValueError(f"{label} ball radius must be a positive number")
                radius = _normalized_finite(radius, f"{label} ball radius")
                if radius <= 0:
                    raise ValueError(f"{label} ball radius must be positive")
                balls.append([_finite_vec3(point, f"{label} ball"), radius])
            out["balls"] = balls
        else:
            if "triangles" not in primitive:
                raise ValueError(f"{label} needs triangles")
            triangles = []
            for triangle in entries(primitive["triangles"], f"{label} triangles"):
                if isinstance(triangle, (str, bytes, Mapping)):
                    raise ValueError(f"{label} triangles must contain point triples")
                try:
                    a, b, c = triangle
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{label} triangles must contain point triples") from exc
                triangles.append([
                    _finite_vec3(a, f"{label} triangle"),
                    _finite_vec3(b, f"{label} triangle"),
                    _finite_vec3(c, f"{label} triangle")])
            out["triangles"] = triangles
        width = out.get("width")
        if width is not None:
            if isinstance(width, bool):
                raise ValueError(f"{label} width must be a positive number")
            width = _normalized_finite(width, f"{label} width")
            if width <= 0:
                raise ValueError(f"{label} width must be positive")
            out["width"] = width
        alpha = out.get("alpha")
        if alpha is not None:
            if isinstance(alpha, bool):
                raise ValueError(f"{label} alpha must be in [0, 1]")
            out["alpha"] = _normalized_opacity(alpha, f"{label} alpha")
        if "off" in out:
            out["off"] = _strict_bool(out["off"], f"{label} off")
        normalized.append(_finite_json(out, label))
    return normalized


def _normalized_request_timeout(timeout: Any, label: str) -> float:
    """A request timeout is a finite non-negative number; never an implicit wait."""
    if isinstance(timeout, bool) or isinstance(timeout, (str, bytes)):
        raise ValueError(f"{label} must be a non-negative number, got {timeout!r}")
    timeout = _normalized_finite(timeout, label)
    if timeout < 0:
        raise ValueError(f"{label} must be non-negative, got {timeout!r}")
    return timeout


def _validated_callback(handler: Any, label: str) -> Callable:
    """Event registration must fail before a bad callback reaches the list."""
    if not callable(handler):
        raise ValueError(f"{label} handler must be callable, got {handler!r}")
    return handler


def _affine_payload_end(payload: bytes, offset: int, label: str) -> int:
    """Validate one encoded affine grid and return where its bytes end."""
    if len(payload) < offset + 60:
        raise ValueError(f"{label} is too short for an affine grid header")
    nx, ny, nz = struct.unpack_from("<iii", payload, offset)
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"{label} has invalid grid dimensions {(nx, ny, nz)!r}")
    geometry = struct.unpack_from("<12f", payload, offset + 12)
    if not all(math.isfinite(v) for v in geometry):
        raise ValueError(f"{label} has a non-finite affine geometry")
    end = offset + 60 + (nx * ny * nz * 4)
    if len(payload) < end:
        raise ValueError(f"{label} is truncated for grid dimensions {(nx, ny, nz)!r}")
    return end


def _validated_hotspot_payload(payload: Any) -> bytes:
    """The severity payload is an opaque wire object, not arbitrary bytes."""
    if not isinstance(payload, bytes):
        raise ValueError(f"hotspot volume payload must be bytes, got {payload!r}")
    if len(payload) < 8:
        raise ValueError("hotspot volume payload is too short")
    cut, steps = struct.unpack_from("<ff", payload, 0)
    if not all(math.isfinite(v) for v in (cut, steps)):
        raise ValueError("hotspot volume payload has a non-finite header")
    if not 0.0 <= cut <= 1.0 or steps <= 0:
        raise ValueError("hotspot volume payload has an invalid header")
    end = _affine_payload_end(payload, 8, "hotspot volume payload")
    if end != len(payload):
        raise ValueError("hotspot volume payload has trailing bytes")
    return payload


def _validated_localres_payload(payload: Any) -> bytes:
    """The local-resolution payload is two complete affine grids plus a header."""
    if not isinstance(payload, bytes):
        raise ValueError(f"local-resolution payload must be bytes, got {payload!r}")
    if len(payload) < 16:
        raise ValueError("local-resolution payload is too short")
    iso, lo, hi = struct.unpack_from("<fff", payload, 0)
    if not all(math.isfinite(v) for v in (iso, lo, hi)):
        raise ValueError("local-resolution payload has a non-finite header")
    if not lo < hi:
        raise ValueError("local-resolution payload has an invalid color domain")
    ncolors = struct.unpack_from("<I", payload, 12)[0]
    offset = 16 + ncolors * 4
    if len(payload) < offset:
        raise ValueError("local-resolution payload has a truncated palette")
    offset = _affine_payload_end(
        payload, offset, "local-resolution surface grid")
    offset = _affine_payload_end(
        payload, offset, "local-resolution color grid")
    if offset != len(payload):
        raise ValueError("local-resolution payload has trailing bytes")
    return payload


ATOM_IDENTITY_CONTRACT = """\
pxviewer atom-identity contract
-------------------------------
The topology sent at connect time defines the atom set and its order. Every
coordinate frame is *positional*: value triple i (x,y,z) always refers to the
same atom as row i of the topology's _atom_site table. Consequences:

  * The atom count is fixed for the lifetime of a session. A frame whose length
    does not match the topology is rejected (Mol* raises on element-count
    mismatch), rather than silently mis-assigning coordinates.
  * You may not add, remove, or reorder atoms mid-stream. To change the atom set,
    start a new session (new topology).
  * Per-atom identity (id/name/resname/resseq/chain) lives only in the topology;
    frames never resend it. Pick events reference atoms by that stable identity.

This is what makes the update "in-place": the browser reuses the parsed topology
(hierarchy + bonds) and swaps only the conformation for each frame.
"""


def describe_atom(info: Optional[dict]) -> str:
    """A one-line human label for a picked atom: ``"CA THR1 (alt A)"``.

    The altloc is shown only when the atom has one, because most structures have none and
    a trailing ``(alt )`` on every label would be noise. When it *is* present it is not
    decoration: two conformers of the same atom agree on name, residue and chain, so
    without the altloc the label names two different atoms identically.
    """
    if not info:
        return "empty space"
    name = info.get("name") or "?"
    resname = info.get("resname") or ""
    resseq = info.get("resseq")
    label = f"{name} {resname}{'' if resseq is None else resseq}".strip()
    altloc = (info.get("altloc") or "").strip()
    return f"{label} (alt {altloc})" if altloc else label


def _encode_index_set(indices: Iterable[int]) -> dict:
    """Compactly encode a set of atom indices for the wire.

    Selections are often contiguous (a chain, a residue range), so run-length
    encoding collapses them to a few ``[start, end]`` pairs. When runs would be
    larger than the explicit list (a scattered set), the plain list is sent
    instead. Indices are sorted and de-duplicated.
    """
    idx = sorted({int(i) for i in indices})
    runs: List[List[int]] = []
    for i in idx:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    if len(runs) * 2 <= len(idx):
        return {"runs": runs}
    return {"list": idx}


# The interaction kinds Mol*'s custom-interactions extension understands.
_INTERACTION_KINDS = frozenset({
    "unknown",
    "ionic",
    "pi-stacking",
    "cation-pi",
    "halogen-bond",
    "hydrogen-bond",
    "weak-hydrogen-bond",
    "hydrophobic",
    "metal-coordination",
    "water-bridge",
    "covalent",
})

# Friendly spellings people actually type -> the canonical kind.
_INTERACTION_ALIASES = {
    "h-bond": "hydrogen-bond",
    "hbond": "hydrogen-bond",
    "hydrogen bond": "hydrogen-bond",
    "weak-h-bond": "weak-hydrogen-bond",
    "weak hydrogen bond": "weak-hydrogen-bond",
    "salt-bridge": "ionic",
    "saltbridge": "ionic",
    "salt bridge": "ionic",
    "ionic-bond": "ionic",
    "pi-pi": "pi-stacking",
    "pi stacking": "pi-stacking",
    "pi-cation": "cation-pi",
    "cation pi": "cation-pi",
    "halogen": "halogen-bond",
    "metal": "metal-coordination",
    "metal coordination": "metal-coordination",
    "water bridge": "water-bridge",
}


def _normalize_kind(kind: Any) -> str:
    """Map a user-supplied interaction kind to a canonical Mol* kind."""
    key = str(kind).strip().lower().replace("_", "-")
    key = _INTERACTION_ALIASES.get(key, key)
    if key not in _INTERACTION_KINDS:
        raise ValueError(
            f"unknown interaction kind {kind!r}. Known kinds: {', '.join(sorted(_INTERACTION_KINDS))}"
        )
    return key


def _atom_index(idx: Any, n_atoms: int) -> int:
    """Normalize a positional atom index without accepting truncation or bools."""
    if isinstance(idx, bool):
        raise ValueError(f"atom index {idx!r} is not an integer")
    try:
        i = operator.index(idx)
    except TypeError as exc:
        raise ValueError(f"atom index {idx!r} is not an integer") from exc
    if not 0 <= i < n_atoms:
        raise ValueError(f"atom index {i} out of range [0, {n_atoms})")
    return i


def _pair_parts(pair: Any, label: str) -> tuple:
    if isinstance(pair, (str, bytes)):
        raise ValueError(f"{label} pair must be (a, b), got {pair!r}")
    try:
        a, b, *rest = pair
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} pair must be (a, b), got {pair!r}") from exc
    return a, b, rest


def _normalize_interactions(interactions: Any, n_atoms: int) -> List[dict]:
    """Coerce a user interaction table into a flat list of contact dicts.

    Accepts a ``{kind: pairs}`` mapping, an iterable of ``(kind, a, b)`` tuples,
    or an iterable of ``{kind, a, b, description?}`` dicts. Validates every atom
    index against ``n_atoms`` and every kind against the known set.
    """
    contacts: List[dict] = []
    seen = set()

    def _contact(kind: Any, a: Any, b: Any, description: Any = None) -> None:
        kind = _normalize_kind(kind)
        a = _atom_index(a, n_atoms)
        b = _atom_index(b, n_atoms)
        if a == b:
            raise ValueError(f"an interaction needs two distinct atoms, got ({a}, {a})")
        key = (kind, min(a, b), max(a, b))
        if key in seen:
            return
        seen.add(key)
        c = {"kind": kind, "a": a, "b": b}
        if description is not None:
            c["description"] = str(description)
        contacts.append(c)

    if interactions is None:
        return []

    if isinstance(interactions, dict):
        for kind, pairs in interactions.items():
            for pair in pairs:
                a, b, rest = _pair_parts(pair, "interaction")
                _contact(kind, a, b, rest[0] if rest else None)
        return contacts

    for item in interactions:
        if isinstance(item, dict):
            _contact(item["kind"], item["a"], item["b"], item.get("description"))
        else:
            kind, a, b, *rest = item
            _contact(kind, a, b, rest[0] if rest else None)
    return contacts


_MISSING_TOKENS = {"", ".", "nan", "na", "n/a", "none", "null"}


def _read_value_column(path: Any) -> np.ndarray:
    """Read a one-value-per-line text file into a float array.

    Blank lines and ``#`` comments are ignored; ``nan``/``.``/``na`` (any case) become
    NaN. Raises ``ValueError`` on a line that isn't a single number.
    """
    values: List[float] = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.lower() in _MISSING_TOKENS:
                values.append(float("nan"))
                continue
            try:
                values.append(float(s))
            except ValueError:
                raise ValueError(f"{path}:{lineno}: expected one number per line, got {s!r}") from None
    return np.array(values, dtype=float)


def _normalize_pairs(pairs: Any, n_atoms: int) -> List[dict]:
    """Coerce clash pairs (tuples or dicts) into validated ``{a, b}`` dicts."""
    out: List[dict] = []
    seen: set = set()
    for pair in pairs or []:
        if isinstance(pair, dict):
            a, b = _atom_index(pair["a"], n_atoms), _atom_index(pair["b"], n_atoms)
        else:
            a, b, _ = _pair_parts(pair, "clash")
            a, b = _atom_index(a, n_atoms), _atom_index(b, n_atoms)
        if a == b:
            raise ValueError(f"a clash needs two distinct atoms, got ({a}, {a})")
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        out.append({"a": key[0], "b": key[1]})
    return out


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
    """Angle a-b-c at vertex ``b``, in degrees (None if a ray has zero length)."""
    va, vc = a - b, c - b
    na, nc = np.linalg.norm(va), np.linalg.norm(vc)
    if na == 0 or nc == 0:
        return None
    cosang = float(np.clip(np.dot(va, vc) / (na * nc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosang)))


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Optional[float]:
    """Signed dihedral across the p1-p2 axis, in degrees on (-180, 180].

    Delegated to scitbx so the reported value is cctbx's own convention —
    the one the viewer's label draws. A hand-rolled normals formula here
    used to disagree with both (figfuzz l06).
    """
    from scitbx.array_family import flex
    from scitbx.math import dihedral_angle
    value = dihedral_angle(
        flex.vec3_double([tuple(float(c) for c in p)
                          for p in (p0, p1, p2, p3)]),
        deg=True)
    return None if value is None else float(value)


def _coords_to_f32(coords: Any, n_atoms: int) -> np.ndarray:
    """Normalize an (N,3) coordinate input to a contiguous little-endian f32 array."""
    try:
        # dtype=object preserves source values that a numeric cast would hide
        # (``np.asarray([True, 0])`` is an int64 array before validation sees it).
        objects = np.asarray(coords, dtype=object)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "coordinate frames must contain finite numeric values") from exc
    for value in objects.reshape(-1):
        if isinstance(value, (bool, np.bool_, str, bytes, complex,
                              np.complexfloating)):
            raise ValueError(
                "coordinate frames must contain finite numeric values")
    try:
        raw = np.asarray(coords)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "coordinate frames must contain finite numeric values") from exc
    if raw.dtype == np.dtype(bool) or np.issubdtype(raw.dtype, np.str_) \
            or np.issubdtype(raw.dtype, np.bytes_) \
            or np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError("coordinate frames must contain finite numeric values")
    try:
        arr = np.ascontiguousarray(raw.astype("<f4"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "coordinate frames must contain finite numeric values") from exc
    flat = arr.reshape(-1)
    if flat.size != n_atoms * 3:
        raise ValueError(
            f"frame has {flat.size} values but topology has {n_atoms} atoms "
            f"({n_atoms * 3} values expected); see ATOM_IDENTITY_CONTRACT"
        )
    if not np.isfinite(flat).all():
        raise ValueError("coordinate frames must contain finite values")
    if arr.ndim == 2 and arr.shape == (n_atoms, 3):
        return arr
    return flat.reshape(n_atoms, 3)


class Selection:
    """A set of atoms addressed by positional index (i_seq).

    ``indices`` are positional (0-based) rows into the topology's _atom_site table —
    the same stable identity the whole live protocol uses (see
    ``ATOM_IDENTITY_CONTRACT``); kept sorted and de-duplicated. Per-atom fields are
    exposed as **columnar lists** read from the session's columns on demand
    (``ids``, ``names``, ``resnames``, ``chains``, ``resseqs``, ``elements``) — no
    per-atom objects are built. Construct via :meth:`LiveSession.select_by`.
    """

    def __init__(self, indices: Iterable[int], n_total: int, arrays: "AtomArrays"):
        self.indices: List[int] = list(indices)
        self.n_total = n_total
        self._arrays = arrays  # shared reference to the session's columns (not copied)

    @property
    def ids(self) -> List[int]:
        """The ``_atom_site.id`` of each matched atom."""
        return [int(self._arrays.id[i]) for i in self.indices]

    @property
    def names(self) -> List[str]:
        """The atom name of each matched atom."""
        return [self._arrays.name[i] for i in self.indices]

    @property
    def resnames(self) -> List[str]:
        """The residue name of each matched atom."""
        return [self._arrays.resname[i] for i in self.indices]

    @property
    def chains(self) -> List[str]:
        """The chain id of each matched atom."""
        return [self._arrays.chain[i] for i in self.indices]

    @property
    def resseqs(self) -> List[int]:
        """The residue number of each matched atom."""
        return [int(self._arrays.resseq[i]) for i in self.indices]

    @property
    def elements(self) -> List[str]:
        """The element symbol of each matched atom."""
        return [self._arrays.element[i] for i in self.indices]

    @property
    def mask(self) -> np.ndarray:
        """A boolean array of length ``n_total``, True at matched positions."""
        m = np.zeros(self.n_total, dtype=bool)
        if self.indices:
            m[self.indices] = True
        return m

    def to_component_expression(self) -> List[ComponentExpression]:
        """Express this selection as MVS ``ComponentExpression`` objects (one per atom)."""
        return [ComponentExpression(atom_index=i) for i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        return iter(self.indices)

    def __repr__(self) -> str:
        head = self.indices[:8]
        tail = "..." if len(self.indices) > 8 else ""
        return f"Selection({len(self.indices)} atoms, indices={head}{tail})"


@dataclasses.dataclass
class Primitive:
    """Handle to a measurement primitive drawn in the viewer.

    ``id`` removes it via :meth:`LiveSession.remove_primitive`. ``kind`` is one of
    ``"angle"``, ``"distance"``, ``"dihedral"``, ``"label"``. ``value`` is the
    quantity measured in Python from the latest known coordinates — degrees for
    ``angle``/``dihedral``, Ångström for ``distance``, ``None`` for ``label`` (or
    when it can't be computed, e.g. coincident points). ``selections`` are the
    atom groups the primitive spans (1 for a label, 2 distance, 3 angle, 4
    dihedral); each group's centroid is used when it holds more than one atom.
    """

    id: str
    kind: str
    value: Optional[float]
    selections: List["Selection"]
    text: Optional[str] = None

    @property
    def degrees(self) -> Optional[float]:
        """The measured angle, for ``angle``/``dihedral`` primitives."""
        return self.value if self.kind in ("angle", "dihedral") else None

    @property
    def distance(self) -> Optional[float]:
        """The measured distance in Ångström, for ``distance`` primitives."""
        return self.value if self.kind == "distance" else None


class LiveSession:
    """Serve a fixed topology and stream coordinate frames to Mol* clients.

    Example:
        session = LiveSession.from_model_file("model.pdb")   # or from_cctbx_model / from_sites
        session.on_pick(lambda info: print("picked", info))
        session.start()                       # background thread, ws://127.0.0.1:8787
        for frame in trajectory:              # frame: (N,3) array-like
            session.push(frame)
    """

    def __init__(self, data: ModelData, *, topology: Optional[bytes] = None):
        # The session's atom source is a columnar :class:`ModelData` (numpy columns
        # plus the native cctbx model, carrying its own polymer/secondary-structure
        # flags). Build sessions via the classmethods — from_model_file /
        # from_cctbx_model / from_sites — which always route through cctbx; this
        # low-level constructor just wires up a prepared ModelData.
        if not isinstance(data, ModelData):
            raise TypeError(
                "LiveSession(data) takes a ModelData; build a session via "
                "LiveSession.from_model_file / from_cctbx_model / from_sites"
            )
        self._data = data
        if self._data.n_atoms == 0:
            raise ValueError("LiveSession requires at least one atom")
        self._n_atoms = self._data.n_atoms
        # Symmetry-mate ghost rows (SYMMETRY_MATES.md). Rows [0, _n_model_atoms)
        # are the real ASU; ghosts are read-only rows appended past it, each the
        # copy of a source atom under a crystallographic operator. Being real
        # wire rows, every index-addressed verb (select, focus, measure,
        # interactions) accepts them for free; their coordinates are derived, so
        # push() recomputes them from the pushed frame and drags/minimization
        # move mates automatically. Topology changes reach the frontend on the
        # next client connect — a live scene needs a viewport reload.
        self._n_model_atoms = self._data.n_atoms
        self._mates: List[dict] = []            # {ghost, source, op, label}
        self._mate_by_ghost: Dict[int, dict] = {}
        self._mate_lookup: Dict[tuple, int] = {}  # (source, op) -> ghost, or -1 when folded
        self._mate_folded: Dict[tuple, int] = {}  # (source, op) -> site it folded onto
        self._ghosts_of_source: Dict[int, List[int]] = {}
        self._mate_R = np.zeros((0, 3, 3))      # per-ghost fractional rotation
        self._mate_T = np.zeros((0, 3))         # per-ghost fractional translation
        self._mate_src = np.zeros(0, dtype=np.int64)
        self._mate_unit_cell: Any = None
        # Where drawn connectivity comes from: "cctbx" serializes the
        # restraints/pair-table into _pxviewer_bond; "infer" omits the
        # category and Mol* falls back to distance inference — kept for
        # comparison figures and debugging, never the default.
        self._bond_source = "cctbx"
        self._topology: bytes = topology if topology is not None else encode_bcif_arrays(
            data.arrays, polymer=data.polymer, secondary_structure=data.secondary_structure,
            bonds=self._wire_bonds(),
        )

        self._frame_index = 0
        self._last_frame: Optional[bytes] = None
        self._structure_visible = True  # this model's own visibility (replayed to late clients)
        self._last_map_box: Optional[bytes] = None  # current live density window, replayed to late clients
        self._map_box_style: Optional[str] = None   # its contour colors, replayed first
        self._last_hotspot_volume: Optional[bytes] = None  # current severity cloud, replayed to late clients
        self._hotspot_knee: Optional[float] = None  # current cloud opacity knee, replayed to late clients
        self._hotspot_anchors: Optional[dict] = None  # imported color contract, replayed to late clients
        self._last_localres: Optional[bytes] = None  # current local-resolution coloring, replayed to late clients
        # Volume visibility (ref -> shown), replayed to late clients. Hiding is a
        # render skip broadcast in place, but every viewport reload connects a *new*
        # client -- without replay, each reload silently redraws every hidden map.
        self._volume_visibility: Dict[str, bool] = {}
        # A difference map's negative contour, when it has been detached from the
        # positive one: ref -> magnitude in sigma, and the refs whose negative contour
        # is switched off. Both are replayed to late clients for the same reason the
        # visibility map is (a viewport reload is a new client).
        self._volume_negative_iso: Dict[str, float] = {}
        self._volume_negative_hidden: Dict[str, bool] = {}
        # In-place contour level / draw style per volume ref, replayed to late
        # clients like the visibility map is — a reload connects a new client.
        self._volume_iso: Dict[str, float] = {}
        self._volume_style: Dict[str, str] = {}
        # The rest of a volume's appearance, same replay contract — color, opacity,
        # translation, and the negative contour's own color/style/opacity. Without
        # them a viewport reload fell back to the scene's composed defaults and
        # live-set styling was lost.
        self._volume_color: Dict[str, str] = {}
        self._volume_opacity: Dict[str, float] = {}
        self._volume_position: Dict[str, list] = {}
        self._volume_negative_color: Dict[str, str] = {}
        self._volume_negative_opacity: Dict[str, float] = {}
        self._volume_negative_style: Dict[str, str] = {}
        # App-bound sessions can validate refs against the scene's real volumes. A
        # standalone session has no scene registry, so None keeps custom refs legal.
        self._volume_ref_validator: Optional[Callable[[str], bool]] = None
        # The camera the page last reported, replayed to a reconnected client as a
        # camera-set — a viewport reload is a new page and would otherwise drop the
        # user's framing for a scene-wide refit.
        self._last_camera_state: Optional[dict] = None
        # Control text broadcast while no client was attached — the navigation
        # gap of a viewport reload, or a dead renderer before reconnect. Flushed
        # to the next client after the stored-state replay, so newer intent
        # lands on top of it. Bounded: a session that never gains a viewer keeps
        # only its newest few hundred commands.
        self._outbox: "collections.deque" = collections.deque(maxlen=512)
        # Set by begin_reload() while the page this session feeds is navigating
        # away: the websocket is still open on this side, so a send now would
        # land on a dying page and vanish. Sends queue to the outbox instead.
        # A timestamp, not a flag: if the reload never happens (the load call
        # failed and the page stayed), it expires on its own and the still-live
        # client keeps getting commands rather than queueing forever.
        self._awaiting_reload = 0.0
        # The localres display-resolution factor, replayed to late clients *before* the
        # payload so the first build already uses it (control messages are applied ahead
        # of the queued binary payload on the client).
        self._localres_downsample: Optional[int] = None
        # Whether the localres surface is shown; replayed (before the payload, applied
        # after its build) so a reload keeps a hidden coloring hidden.
        self._localres_visible: Optional[bool] = None
        self._pick_handlers: List[Callable[[Optional[dict]], None]] = []
        # Apply-chain stall reports from the page ({ms, label}) — surfaced so a
        # wedged frontend names the work holding it instead of looking dead.
        self._stall_handlers: List[Callable[[dict], None]] = []
        self._last_chain_stall: Optional[dict] = None

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Set by stop(): the session is dead, not merely clientless. Sends at a
        # clientless-but-live session queue to the outbox; sends at a stopped
        # one could only ever be dropped, so they raise instead of silently
        # doing nothing (figfuzz k05 — a kept session outliving remove_model
        # reported success on a focus that went nowhere).
        self._stopped = False
        self._server: Any = None
        self._clients: set = set()
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._started_or_error = threading.Event()
        self._start_error: Optional[BaseException] = None
        self._client_ready = threading.Event()

        self._lock = threading.Lock()  # guards the primitive counter

        # Atom-id -> positional index, for building selections by id. Built from the
        # id column (no per-atom objects). Identity is otherwise i_seq (positional).
        self._id_to_index = {int(v): i for i, v in enumerate(self._data.arrays.id)}
        # Active highlight (positional indices), replayed to clients that connect later.
        self._last_highlight_indices: List[int] = []
        # Round-trip requests to the page (screenshot, camera, ping, background);
        # each waits on an Event keyed by a monotonic id.
        self._pending: dict = {}
        self._pending_lock = threading.Lock()
        # Control messages armed while there is no client to send them to yet.
        # Sent once, on the first "ready" -- the client's post-build ack, which
        # is also the point its auto-frame is behind it. One-shot, not replayed
        # state: a page reload minutes later must not snap back to a stale view.
        self._once_on_ready: list = []
        self._req_counter = 0
        # Active drawing primitives (id -> the "add" message), replayed to late clients.
        self._primitives: dict = {}
        self._primitive_counter = 0
        # Representations (id -> spec), sent declaratively; replayed to late clients.
        self._representations: dict = {}
        self._representation_counter = 0
        # Named per-atom scalar attributes (name -> float array of length N), for
        # color-by-attribute. Custom _atom_site columns from the model's mmCIF are
        # seeded here; b-factor / occupancy are always available from the topology.
        self._attributes: dict = {k: np.asarray(v, dtype=float) for k, v in self._data.attributes.items()}
        # Binary payloads (wire key -> bytes) for attributes referenced by a current
        # representation; sent as binary (not JSON) and replayed to late clients.
        self._attribute_payloads: dict = {}
        self._attribute_counter = 0
        # Explicit, Python-supplied interaction contacts (list of dicts); replayed.
        # There is no computed-inference path: only contacts the caller supplies
        # (extracted from cctbx objects) are ever drawn.
        self._interactions_contacts: List[dict] = []
        # probe2 dot overlays, keyed by channel (contacts / clashes) so they toggle
        # independently; each value is a binary payload replayed to late clients.
        self._probe_dots_payloads: Dict[int, bytes] = {}
        # Explicit clash-marker pairs drawn by set_clashes (list of {a, b} dicts);
        # replayed to late clients. Used by the synthetic streaming demo.
        self._clashes: List[dict] = []
        # Nonbonded contact pairs drawn by set_nonbonded ({a, b} wire rows).
        # _nonbonded_rows keeps the richer {a, b, distance, vdw, op} rows for
        # the contacts table; both replay to late clients.
        self._nonbonded: List[dict] = []
        self._nonbonded_rows: List[dict] = []

        # Click interaction mode: 'off' | 'select' | 'distance' | 'angle' | 'dihedral'
        # | 'label'. In 'select' the user builds a selection streamed back here; in a
        # measure mode they click N atoms and the primitive is drawn.
        self._click_mode = "off"
        self._tug_mode = False
        self._focus_surroundings = False
        self._mouse_selection_indices: List[int] = []
        self._volume_iso_handlers: List[Callable[[str, float], None]] = []
        self._localres_shown_handlers: List[Callable[[], None]] = []
        self._tug_handlers: List[Callable[[str, int, Optional[list]], None]] = []
        self._marker_handlers: List[Callable[[list, Optional[int]], None]] = []
        self._marker_move_handlers: List[Callable[[str, list, bool], None]] = []
        # Which volume the scroll wheel contours. Not part of the MVSJ scene (unlike a
        # volume's style/color/level, which a rebuild restores), so it has to be
        # replayed to late clients or the wheel goes dead after every scene reload.
        self._volume_scroll_target: Optional[str] = None
        # Clips, keyed by ref (None = this session's model). Replayed to late clients for
        # the same reason: a clip is worked out from the camera and re-aimed as it moves,
        # so it cannot be baked into the scene — a viewport reload would drop it.
        self._clips: dict = {}
        self._selection_handlers: List[Callable[[Selection], None]] = []
        self._measure_handlers: List[Callable[[Primitive], None]] = []
        self._selection_changed = threading.Event()
        # Per-connection send lock: websockets forbids concurrent send() on one
        # connection, so serialize sends (this also preserves message order).
        self._send_locks: dict = {}

        self.host = "127.0.0.1"
        self.port = 8787

    # -- construction (everything routes through cctbx) ------------------

    @classmethod
    def from_cctbx_model(cls, model: Any) -> "LiveSession":
        """Build a session from an ``mmtbx.model.manager`` (cctbx model object).

        Reads coordinates, labels and secondary structure from the model's
        ``pdb_hierarchy``; a multi-MODEL ensemble is reduced to model 1. The native
        model is retained, so selection uses cctbx's own machinery and polymer
        models render as cartoon.
        """
        required = ("get_model_input", "get_hierarchy", "get_sites_cart")
        if model is None or any(not callable(getattr(model, name, None))
                                for name in required):
            raise ValueError("from_cctbx_model needs an mmtbx model manager")
        return cls(ModelData.from_model(model))

    @classmethod
    def from_model_file(cls, path: Any) -> "LiveSession":
        """Read a model file (PDB/mmCIF) with cctbx and build a session from it."""
        from . import cctbx_io

        return cls(cctbx_io.load_model(path))

    @classmethod
    def from_sites(cls, sites: Any, **labels: Any) -> "LiveSession":
        """Build a session from raw coordinates (+ optional label columns), via cctbx.

        The synthetic-data counterpart to :meth:`from_model_file`: ``sites`` is an
        ``(N, 3)`` array and ``labels`` are the ``model_from_sites`` overrides
        (``elements``, ``names``, ``chains``, ``resseqs``, ``resnames``); it builds
        a real cctbx model so identity and selection go through cctbx like any other
        session. Defaults give a chain of carbons, one per residue.
        """
        from . import cctbx_io

        return cls.from_cctbx_model(cctbx_io.model_from_sites(sites, **labels))

    # -- scene -> python -------------------------------------------------

    def on_pick(self, handler: Callable[[Optional[dict]], None]) -> None:
        """Register a callback invoked (on the server's loop thread) for each pick."""
        self._pick_handlers.append(_validated_callback(handler, "pick"))

    def on_chain_stall(self, handler: Callable[[dict], None]) -> None:
        """Register a callback (server loop thread) for apply-chain stall reports."""
        self._stall_handlers.append(_validated_callback(handler, "chain stall"))

    def wait_for_client(self, timeout: Optional[float] = None) -> bool:
        """Block until a client has connected and reported it parsed the topology.

        Returns True if a client became ready within ``timeout`` seconds.
        """
        if timeout is not None:
            timeout = _normalized_request_timeout(timeout, "client wait timeout")
        return self._client_ready.wait(timeout)

    @property
    def client_count(self) -> int:
        return len(self._clients)

    # -- lifecycle -------------------------------------------------------

    def start(self, host: str = "127.0.0.1", port: int = 8787) -> "LiveSession":
        """Start the server in a background daemon thread and return self.

        Pass ``port=0`` to bind an ephemeral port; the chosen port is available as
        ``session.port`` once this call returns.
        """
        if self._thread is not None:
            raise RuntimeError("LiveSession already started")
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"host must be a non-empty string, got {host!r}")
        if isinstance(port, bool):
            raise ValueError(f"port must be an integer in [0, 65535], got {port!r}")
        try:
            port = operator.index(port)
        except TypeError as exc:
            raise ValueError(
                f"port must be an integer in [0, 65535], got {port!r}") from exc
        if not 0 <= port <= 65535:
            raise ValueError(f"port must be an integer in [0, 65535], got {port!r}")
        self._stopped = False
        self._ready.clear()
        self._started_or_error.clear()
        self._start_error = None
        self.host = host
        self.port = port
        self._thread = threading.Thread(target=self._run, name="pxviewer-live", daemon=True)
        try:
            self._thread.start()
            self._started_or_error.wait(timeout=10)
            if self._start_error is not None:
                raise RuntimeError(
                    f"LiveSession server failed to start on {host}:{port}"
                ) from self._start_error
            if not self._ready.is_set():
                raise RuntimeError(
                    f"LiveSession server failed to start on {host}:{port} (timeout)"
                )
        except Exception:
            self.stop()
            self._stopped = False
            raise
        return self

    def stop(self) -> None:
        """Stop the server and join the background thread. Idempotent."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass  # loop already stopped/closed (e.g. teardown interrupted then retried)
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5)
        self._thread = None
        self._loop = None
        self._stopped = True

    def __enter__(self) -> "LiveSession":
        if self._thread is None:
            self.start(self.host, self.port)
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # -- python -> scene -------------------------------------------------

    def push(self, coords: Any, changed: Any = None) -> int:
        """Broadcast a coordinate frame to all connected clients.

        ``coords`` is any (N,3) array-like in the topology's atom order. Returns the
        frame index. Thread-safe: may be called from any thread.

        ``changed`` names the atoms that actually moved (positional indices). Everything
        else in ``coords`` must be identical to the previous frame — the client patches
        its held conformation rather than replacing it, so the wire cost is the size of
        the change, not of the model. A drag moves a fixed ~130-atom zone whether the
        structure has 660 atoms or 66,000, so this is the difference between a frame
        costing O(zone) and O(model). Omit it and the whole conformation is sent.

        The full frame is always kept for replay: a client connecting mid-drag has no
        conformation to patch, so it is sent the complete one (see ``_handler``).
        """
        if self._mates:
            # Ghost rows are derived, never caller-supplied: a model-atom frame
            # gets its mate rows recomputed here; a wire-length frame is taken
            # as-is (the escape hatch for callers managing ghosts themselves).
            try:
                n_in = np.asarray(coords, dtype=object).size
            except (TypeError, ValueError):
                n_in = -1
            if n_in == self._n_model_atoms * 3:
                arr = _coords_to_f32(coords, self._n_model_atoms)
                arr = np.vstack([arr, self._mate_cart(arr).astype("<f4")])
            else:
                arr = _coords_to_f32(coords, self._n_atoms)
        else:
            arr = _coords_to_f32(coords, self._n_atoms)
        idx = None
        if changed is not None:
            if isinstance(changed, (str, bytes, Mapping)):
                raise ValueError(
                    "changed atoms must be a sequence of atom indices")
            try:
                raw_changed = list(changed)
            except TypeError as exc:
                raise ValueError(
                    "changed atoms must be a sequence of atom indices") from exc
            changed_idx = [
                _wire_atom_index(i, self._n_atoms, "changed atom index")
                for i in raw_changed]
            if self._mates:
                ghosts_named = [i for i in changed_idx if i >= self._n_model_atoms]
                if ghosts_named:
                    g = ghosts_named[0]
                    raise ValueError(
                        "symmetry-mate atoms are derived — pass the source atom "
                        f"index in changed (ghost {g} derives from atom "
                        f"{self._mate_by_ghost[g]['source']})")
                moved = set(changed_idx)
                for i in changed_idx:
                    moved.update(self._ghosts_of_source.get(i, ()))
                changed_idx = sorted(moved)
            idx = np.asarray(changed_idx, dtype=np.uint32)
        index = self._frame_index
        self._frame_index += 1
        self._last_frame = struct.pack("<II", _TAG_FRAME, index) + arr.tobytes()
        # The pushed frame is what the page draws — keep the Python-side
        # coordinate columns on it too, or select_by/masks/Selection.coords
        # keep reading the pre-push sites (the model's columns only refresh
        # when the cctbx manager itself is re-extracted).
        arrs = self._data.arrays
        arrs.x[:] = arr[:, 0]
        arrs.y[:] = arr[:, 1]
        arrs.z[:] = arr[:, 2]

        payload = self._last_frame
        if idx is not None:
            idx = np.ascontiguousarray(idx.ravel())
            # Only worth it while the change really is small; a delta covering most of
            # the model is the same bytes plus an index per atom.
            if len(idx) and len(idx) * 2 < self._n_atoms:
                payload = (struct.pack("<III", _TAG_FRAME_DELTA, index, len(idx))
                           + idx.tobytes() + arr[idx].tobytes())
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast, payload)
        return index


    def reset_view(self) -> None:
        """Reframe the camera to fit the whole scene at its default orientation.
        Thread-safe: may be called from any thread."""
        message = json.dumps({"type": "reset-view"})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def zoom_view(self, factor: float) -> None:
        """Step the camera in (factor < 1) or out (factor > 1) along its view direction.

        Deliberately not a reframe: the target and orientation are left alone, so this
        answers "closer, please" without moving what is being looked at. Thread-safe.
        """
        factor = _normalized_finite(factor, "zoom factor")
        if factor <= 0:
            raise ValueError(
                f"zoom factor must be positive (< 1 in, > 1 out), got {factor}")
        message = json.dumps({"type": "zoom", "factor": factor})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_perf_prefs(self, **prefs: Any) -> None:
        """Push debug render overrides to the viewer (see the frontend PerfMonitor).

        Recognized keys:

        - ``overlay`` (bool): the live perf HUD.
        - ``occlusionOff`` (bool): pin SSAO off.
        - ``pixelScale`` (float): render-resolution scale — above 1 is
          supersampling, the cheapest "make the picture better" switch
          (2 is a good figure value; it multiplies pixel cost by its square).
        - ``post`` (dict): merge into Mol*'s postprocessing group — per pass
          (``occlusion``, ``shadow``, ``outline``, ``dof``, ``antialiasing``,
          ``sharpening``, ``bloom``, ``background``) either a name
          (``"on"``/``"off"``/``"smaa"``/``"fxaa"``) or
          ``{"name": ..., "params": {...}}``.
        - ``illumination`` (bool or dict): Mol*'s progressive illumination
          pass — bounces, soft shadows, denoise; its closest thing to
          raytracing, and its most expensive render mode. A figure-quality
          switch, not an interactive one.

        Canvas-global — every session shares the one plugin, so this need only
        be sent on one. Thread-safe.
        """
        unknown = set(prefs) - {
            "overlay", "occlusionOff", "pixelScale", "post", "illumination"}
        if unknown:
            raise ValueError(f"unknown performance preference(s): {sorted(unknown)}")
        normalized: Dict[str, Any] = {}
        for key in ("overlay", "occlusionOff"):
            if key in prefs:
                if not isinstance(prefs[key], bool):
                    raise ValueError(f"{key} must be a bool, got {prefs[key]!r}")
                normalized[key] = prefs[key]
        if "pixelScale" in prefs:
            scale = prefs["pixelScale"]
            if isinstance(scale, bool):
                raise ValueError(f"pixelScale must be a positive number, got {scale!r}")
            scale = _normalized_finite(scale, "pixelScale")
            if scale <= 0:
                raise ValueError(f"pixelScale must be positive, got {scale!r}")
            normalized["pixelScale"] = scale
        if "post" in prefs:
            normalized["post"] = _normalized_postprocessing(prefs["post"])
        if "illumination" in prefs:
            illumination = prefs["illumination"]
            if not isinstance(illumination, (bool, Mapping)):
                raise ValueError(
                    f"illumination must be a bool or parameter mapping, got "
                    f"{illumination!r}")
            _safe_control_json(illumination, "illumination")
            normalized["illumination"] = (dict(illumination)
                                          if isinstance(illumination, Mapping)
                                          else illumination)
        message = json.dumps({"type": "perf_prefs",
                              **_finite_json(normalized, "performance preferences")})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_interactions(self, interactions: Any) -> List[dict]:
        """Draw an explicit set of non-covalent interactions between atom pairs.

        You supply the contacts; nothing is inferred. Each is a typed pair of
        positional atom indices (the same 0-based identity the rest of the live
        protocol uses). They are drawn as Mol*'s non-covalent interaction notation
        (dashed cylinders, colored by kind) and — because they reference atoms,
        not fixed positions — their endpoints track streamed coordinates.

        ``interactions`` may be:

        - a mapping of ``kind -> pairs``, e.g.::

              session.set_interactions({
                  "hydrogen-bond": [(0, 1), (5, 6)],
                  "salt-bridge":   [(3, 8)],
              })

        - an iterable of ``(kind, a, b)`` tuples, e.g. ``[("h-bond", 0, 1), ...]``
        - an iterable of dicts ``{"kind", "a", "b", "description"?}``

        Kinds are ``hydrogen-bond``, ``weak-hydrogen-bond``, ``ionic``,
        ``hydrophobic``, ``pi-stacking``, ``cation-pi``, ``halogen-bond``,
        ``metal-coordination``, ``water-bridge``, ``covalent`` and ``unknown``;
        common aliases like ``h-bond`` and ``salt-bridge`` are accepted.

        Returns the normalized contacts. Raises ``ValueError`` for an unknown kind
        or an out-of-range atom index (fail loud, per the identity contract).
        Thread-safe; the set is replayed to viewers that connect later. Pass an
        empty collection (or call :meth:`clear_interactions`) to remove them.
        """
        contacts = _normalize_interactions(interactions, self._n_atoms)
        self._interactions_contacts = contacts
        if contacts:
            message = json.dumps({"type": "interactions", "action": "set", "contacts": contacts})
        else:
            message = json.dumps({"type": "interactions", "action": "clear"})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)
        return contacts

    def clear_interactions(self) -> None:
        """Remove all explicit interactions. See :meth:`set_interactions`."""
        self._interactions_contacts = []
        message = json.dumps({"type": "interactions", "action": "clear"})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_clashes(self, pairs: Any) -> List[tuple]:
        """Draw red clash markers between the given atom-index pairs.

        A low-level drawing primitive: each pair becomes a distinct red marker
        (visually separate from the interaction notation). ``pairs`` is an iterable
        of ``(i, j)`` tuples or ``{"a", "b"}`` dicts; indices are positional and
        validated against the atom count, self-pairs are rejected, and duplicates are
        collapsed. Because the markers reference atoms, they track streamed
        coordinates. Returns the normalized ``(a, b)`` pairs. Thread-safe; replayed to
        late viewers. Pass an empty iterable (or call :meth:`clear_clashes`) to remove
        them. (Rigorous clash analysis is done with hydrogens via the probe2 dot
        overlay — see :meth:`show_probe_dots`.)
        """
        clashes = _normalize_pairs(pairs, self._n_atoms)
        self._clashes = clashes
        if clashes:
            message = json.dumps({"type": "clashes", "action": "set", "pairs": clashes})
        else:
            message = json.dumps({"type": "clashes", "action": "clear"})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)
        return [(c["a"], c["b"]) for c in clashes]

    def clear_clashes(self) -> None:
        """Remove all clash markers. See :meth:`set_clashes`."""
        self._clashes = []
        message = json.dumps({"type": "clashes", "action": "clear"})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def nonbonded_pairs(self, *, center: Any = None, radius: Optional[float] = None,
                        selection: Any = None,
                        cross_only: bool = False) -> List[dict]:
        """The nonbonded contact pairs cctbx tracks, as drawable wire rows.

        These are ``nonbonded_proxies`` — the close-neighbor bookkeeping the
        restraints manager keeps for energy evaluation — NOT restraints, so they
        never appear in :meth:`bonds` or the drawn connectivity. Each row is
        ``{"a", "b", "distance", "vdw", "op"}``: ``a``/``b`` wire atom indices
        (``b`` may be a symmetry-mate ghost row), ``distance`` the current
        atom–atom distance, ``vdw`` the pair's contact reference distance, and
        ``op`` the symmetry operator (xyz string) for a cross-boundary pair —
        ``None`` for an ordinary one.

        Scope, since the whole pair table is huge: ``center`` + ``radius``
        keeps pairs with an endpoint within the sphere; ``selection`` (a
        cctbx selection string, index list, mask, or :class:`Selection`) keeps
        pairs with an endpoint in it. With neither, every pair is returned —
        correct but large. ``cross_only`` keeps only symmetry-spanning pairs.
        A cross-boundary pair whose mate ASU is not materialized (see
        :meth:`add_symmetry_mates`) cannot be addressed or drawn and is
        skipped — same rule as bonds.

        A snapshot: the table is computed from the current sites and does not
        recompute on streamed frames."""
        model = self._data.model
        if model is None:
            return []
        with self._data._lock:
            if not model.restraints_manager_available():
                from . import edits
                edits.build_restraints(model)
            rm = model.get_restraints_manager()
            geometry = getattr(rm, "geometry", None) if rm is not None else None
            sites = model.get_sites_cart() if geometry is not None else None
            nb = geometry.pair_proxies(sites).nonbonded_proxies \
                if sites is not None else None
            if nb is None:
                return []
            xyz = np.asarray(self._data.coords, dtype=float)
            in_region = np.ones(self._n_atoms, dtype=bool)
            if center is not None:
                c = np.asarray(_finite_vec3(center, "nonbonded center"), dtype=float)
                if radius is None:
                    raise ValueError(
                        "nonbonded center needs a radius in Angstrom")
                radius = _normalized_finite(radius, "nonbonded radius")
                if radius <= 0:
                    raise ValueError(
                        f"nonbonded radius must be positive, got {radius!r}")
                in_region = np.linalg.norm(xyz - c, axis=1) <= radius
            elif selection is not None:
                in_region = np.zeros(self._n_atoms, dtype=bool)
                sel = (selection if isinstance(selection, Selection)
                       else self.select_by(selection=selection)
                       if isinstance(selection, str)
                       else self.select_by(indices=selection))
                in_region[np.asarray(sel.indices, dtype=int)] = True
            rows: List[dict] = []
            seen = set()

            def emit(a: int, b: int, vdw: float, op) -> None:
                if not (in_region[a] or in_region[b]):
                    return
                key = (a, b) if a <= b else (b, a)
                if key in seen:
                    return
                seen.add(key)
                d = float(np.linalg.norm(xyz[a] - xyz[b]))
                rows.append({"a": a, "b": b, "distance": d,
                             "vdw": float(vdw), "op": op})

            if not cross_only:
                for proxy in nb.simple:
                    i, j = (int(s) for s in proxy.i_seqs)
                    if i >= self._n_model_atoms or j >= self._n_model_atoms:
                        continue
                    emit(i, j, getattr(proxy, "vdw_distance", 0.0), None)
            if self._mates or self._mate_folded:
                for proxy in nb.asu:
                    i, j = int(proxy.i_seq), int(proxy.j_seq)
                    rt = nb.asu_mappings().get_rt_mx_ji(
                        nb.asu_mappings().make_pair(i, j, proxy.j_sym))
                    op = rt.as_xyz()
                    target = self._mate_lookup.get((j, op))
                    if target is not None and target < 0:
                        target = self._mate_folded.get((j, op))
                    if target is None or target == i:
                        continue
                    emit(i, target, getattr(proxy, "vdw_distance", 0.0), op)
            return rows

    def set_nonbonded(self, *, center: Any = None, radius: Optional[float] = None,
                      selection: Any = None, cross_only: bool = False) -> List[dict]:
        """Draw the nonbonded contact pairs cctbx tracks — thin muted lines,
        visually distinct from restraint connectivity.

        Same scoping as :meth:`nonbonded_pairs` (``center``+``radius`` or
        ``selection``; neither draws the whole pair table — legible only on
        tiny models). Returns the drawn ``{a, b, distance, vdw, op}`` rows.
        The overlay is a snapshot (see :meth:`nonbonded_pairs`) and replays to
        late clients; :meth:`clear_nonbonded` removes it. Thread-safe."""
        rows = self.nonbonded_pairs(center=center, radius=radius,
                                    selection=selection, cross_only=cross_only)
        self._nonbonded_rows = rows
        self._nonbonded = [{"a": r["a"], "b": r["b"]} for r in rows]
        self._send_nonbonded()
        return rows

    def clear_nonbonded(self) -> None:
        """Remove the nonbonded contact overlay. See :meth:`set_nonbonded`."""
        self._nonbonded = []
        self._nonbonded_rows = []
        self._send_nonbonded()

    def nonbonded(self) -> List[dict]:
        """The drawn nonbonded contact rows, as :meth:`set_nonbonded` last computed
        them — ``[]`` when the overlay is off. Unlike :meth:`nonbonded_pairs` this
        does not recompute; it reports what is on screen."""
        return [dict(r) for r in self._nonbonded_rows]

    def _send_nonbonded(self) -> None:
        message = (json.dumps({"type": "nonbonded", "action": "set",
                               "pairs": self._nonbonded})
                   if self._nonbonded else
                   json.dumps({"type": "nonbonded", "action": "clear"}))
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def show_probe_dots(self, dots: Any, *, channel: int = PROBE_CONTACTS) -> int:
        """Draw a probe2 dot overlay: ``dots`` is ``[(loc, spike, rgb), …]``.

        ``channel`` selects an independently toggleable overlay (:data:`PROBE_CONTACTS`
        for the non-clash contact surface, :data:`PROBE_CLASHES` for the bad-overlap
        dots — the two are disjoint). Sent as
        one binary payload (positions + spike tips + colors) and drawn as a Mol*
        point cloud plus clash spikes. Thread-safe; replayed to late viewers. Returns
        the number of dots. Pass an empty list (or :meth:`clear_probe_dots`) to remove
        that channel.
        """
        from .probe import encode_dots

        channel = _normalized_probe_channel(channel)
        if isinstance(dots, (str, bytes, Mapping)):
            raise ValueError("probe dots must be a sequence of (loc, spike, rgb)")
        try:
            dots = list(dots)
        except TypeError as exc:
            raise ValueError(
                "probe dots must be a sequence of (loc, spike, rgb)") from exc
        if not dots:
            self.clear_probe_dots(channel=channel)
            return 0
        payload = struct.pack("<II", _TAG_DOTS, channel) + encode_dots(dots)
        self._probe_dots_payloads[channel] = payload
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast, payload)
        return len(dots)

    def clear_probe_dots(self, *, channel: Optional[int] = None) -> None:
        """Remove a probe dot overlay (a single ``channel``, or all). See
        :meth:`show_probe_dots`."""
        if channel is None:
            self._probe_dots_payloads.clear()
        else:
            channel = _normalized_probe_channel(channel)
            self._probe_dots_payloads.pop(channel, None)
        message = json.dumps({"type": "dots", "action": "clear", "channel": channel})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def show_map_box(self, map_manager: Any, *, level: float = 3.0, is_difference: bool = True,
                     colors: Optional[tuple] = None, style: Optional[str] = None) -> None:
        """Stream a small live density window (a boxed ``map_manager``) to the viewport.

        The whole box is one binary payload — an affine plus the raw f32 grid (see
        :func:`pxviewer.volume_io.encode_map_box`) — so it updates in place with no file
        staging, the density counterpart of a coordinate frame. Used to follow a drag with
        a recomputed difference map around the tug. Thread-safe; replayed to late viewers.
        Call :meth:`clear_map_box` to remove it.
        """
        from .volume_io import encode_map_box

        level = _normalized_finite(level, "map box contour level")
        if level <= 0:
            raise ValueError(f"map box contour level must be positive, got {level!r}")
        normalized_colors = None
        if colors is not None:
            if isinstance(colors, (str, bytes, Mapping)):
                raise ValueError(
                    "map box colors must be a (positive, negative) pair")
            try:
                positive, negative = colors
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "map box colors must be a (positive, negative) pair") from exc
            normalized_colors = (
                _normalized_wire_color(positive, "positive map box color"),
                _normalized_wire_color(negative, "negative map box color"))
        normalized_style = (_normalized_volume_style(style)
                            if style is not None else None)

        is_difference = _strict_bool(is_difference, "map-box difference flag")
        if map_manager is None or not callable(getattr(map_manager, "map_data", None)):
            raise ValueError(
                f"map box needs a cctbx map manager, got {map_manager!r}")
        payload = struct.pack("<I", _TAG_MAP) + encode_map_box(
            map_manager, level=level, is_difference=is_difference)
        style_message = None
        if normalized_colors is not None or normalized_style is not None:
            # The window's look (contour colors, surface/mesh style) — sent as a tiny
            # text message so the binary payload format stays untouched; the viewer
            # keeps it and repaints the standing window if it changed.
            body = {"type": "map_box_style"}
            if normalized_colors is not None:
                body["positive"], body["negative"] = normalized_colors
            if normalized_style is not None:
                body["style"] = normalized_style
            style_message = json.dumps(body)
        self._last_map_box = payload
        self._map_box_style = style_message
        loop = self._send_loop()
        if loop is not None:
            if style_message is not None:
                loop.call_soon_threadsafe(self._broadcast_text, style_message)
            loop.call_soon_threadsafe(self._broadcast, payload)

    def clear_map_box(self) -> None:
        """Remove the live density window (see :meth:`show_map_box`). Thread-safe."""
        self._last_map_box = None
        self._map_box_style = None
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(
                self._broadcast_text, json.dumps({"type": "map_box", "action": "clear"}))

    def show_hotspot_volume(self, payload: bytes) -> None:
        """Stream a validation-severity grid to the viewport as a value-colored cloud.

        ``payload`` is a pre-encoded severity box (see
        :func:`pxviewer.hotspots.encode_severity_box`) — the same affine-plus-grid shape as a
        density box, so it builds a Mol* volume the same way, but rendered as a direct-volume
        cloud (transparent where clean, ramping through yellow to red) rather than a contour.

        On its own channel, not the density box's: an X-ray model can be following a live
        difference map at the same time, and the two must not evict each other. Thread-safe;
        replayed to late viewers. Call :meth:`clear_hotspot_volume` to remove it.
        """
        payload = _validated_hotspot_payload(payload)
        message = struct.pack("<I", _TAG_HOTSPOT_VOLUME) + payload
        self._last_hotspot_volume = message
        self._hotspot_knee = None  # a fresh cloud starts at its header's default knee (the cut)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast, message)

    def set_hotspot_opacity(self, knee: float) -> None:
        """Move the severity cloud's opacity knee — where it starts to become visible — in the
        grid's own [0, 1] units (severity / cap).

        A lightweight control message that updates the existing cloud's transfer function in
        place, so it can be driven from a dragging slider without re-streaming the grid. The
        value is remembered and re-sent to late viewers so a reload keeps the chosen knee.
        Thread-safe.
        """
        knee = _normalized_finite(knee, "hotspot opacity knee")
        if not 0.0 <= knee <= 1.0:
            raise ValueError("hotspot opacity knee must be within [0, 1]")
        self._hotspot_knee = knee
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(
                self._broadcast_text,
                json.dumps({"type": "hotspot_opacity", "knee": knee}))

    def set_hotspot_anchors(self, anchors: Optional[dict],
                            colors: Optional[list] = None) -> None:
        """Pin where yellow, orange and red fall on the cloud's [0, 1] value scale.

        This is the *display contract*, not a user control: an imported concern field carries
        its anchors in its manifest, and the viewer paints those positions rather than
        inferring a ramp from the opacity knee — which moves. Passing ``None`` restores the
        knee-relative ramp the computed severity field uses.

        ``colors`` is an optional explicit ramp — ``[(0xRRGGBB, stop), …]`` on the same
        [0, 1] scale — that overrides both anchor modes wholesale (the map-model CC
        deficit cloud paints the px spectrum this way). Omitting it clears any standing
        override, so severity and concern always get their own ramps back.

        Remembered and re-sent to late viewers, so a reload does not repaint the old scale.
        Thread-safe.
        """
        normalized_anchors = None
        if anchors is not None:
            if not isinstance(anchors, Mapping):
                raise ValueError(
                    f"hotspot anchors must be a mapping or None, got {anchors!r}")
            if set(anchors) != {"yellow", "orange", "red"}:
                raise ValueError(
                    "hotspot anchors must name yellow, orange and red, "
                    f"got {sorted(map(str, anchors))}")
            normalized_anchors = {}
            for key, value in anchors.items():
                stop = _normalized_finite(value, f"hotspot anchor {key}")
                if not 0.0 <= stop <= 1.0:
                    raise ValueError(
                        f"hotspot anchor {key} must be in [0, 1], got {value!r}")
                normalized_anchors[key] = stop
            if not (normalized_anchors["yellow"] <= normalized_anchors["orange"]
                    <= normalized_anchors["red"]):
                raise ValueError(
                    "hotspot anchors must be ordered yellow <= orange <= red, "
                    f"got {normalized_anchors!r}")
        normalized_colors = None
        if colors is not None:
            if isinstance(colors, (str, bytes, Mapping)):
                raise ValueError(
                    f"hotspot colors must be (RGB, stop) pairs, got {colors!r}")
            normalized_colors = []
            try:
                color_items = list(colors)
            except TypeError as exc:
                raise ValueError(
                    f"hotspot colors must be (RGB, stop) pairs, got {colors!r}") from exc
            last_stop = -math.inf
            for i, item in enumerate(color_items):
                try:
                    color, stop = item
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"hotspot color {i} must be an (RGB, stop) pair, "
                        f"got {item!r}") from exc
                value = _normalized_finite(stop, "hotspot color stop")
                if not 0.0 <= value <= 1.0:
                    raise ValueError(
                        f"hotspot color stop must be in [0, 1], got {stop!r}")
                if value < last_stop:
                    raise ValueError("hotspot color stops must be nondecreasing")
                last_stop = value
                if isinstance(color, bool):
                    raise ValueError(
                        f"hotspot color must be an RGB integer, got {color!r}")
                try:
                    color = operator.index(color)
                except TypeError as exc:
                    raise ValueError(
                        f"hotspot color must be an RGB integer, got {color!r}") from exc
                if not 0 <= color <= 0xFFFFFF:
                    raise ValueError(
                        f"hotspot color must be an RGB integer, got {color!r}")
                normalized_colors.append([color, value])
        self._hotspot_anchors = {
            "anchors": normalized_anchors,
            "colors": normalized_colors,
        }
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(
                self._broadcast_text,
                json.dumps({"type": "hotspot_anchors", **self._hotspot_anchors}))

    def clear_hotspot_volume(self) -> None:
        """Remove the severity cloud (see :meth:`show_hotspot_volume`). Thread-safe."""
        self._last_hotspot_volume = None
        self._hotspot_knee = None
        self._hotspot_anchors = None
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(
                self._broadcast_text, json.dumps({"type": "hotspot_volume", "action": "clear"}))

    def show_localres_grid(self, payload: bytes) -> None:
        """Stream a local-resolution coloring to the viewport (see
        :func:`pxviewer.volume_io.encode_localres`).

        ``payload`` carries two co-registered grids — the primary map (contoured to the
        surface the user sees) and a second field sampled at each surface vertex — so the
        frontend redraws the *actual* map's surface value-colored by the second map. On its
        own channel, independent of the density box and the severity cloud. Thread-safe;
        replayed to late viewers. Call :meth:`clear_localres_grid` to remove it.
        """
        payload = _validated_localres_payload(payload)
        message = struct.pack("<I", _TAG_LOCALRES) + payload
        self._last_localres = message
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast, message)

    def set_localres_downsample(self, factor: int) -> None:
        """Set the localres display resolution: contour every ``factor``-th voxel.

        A client-side rendering parameter -- the grids are already in the browser, which
        rebuilds from a decimated copy. Stored and replayed (before the payload, so a
        reloading client's first build uses it) because unlike the level it has no slot
        in the payload header to patch. Thread-safe.
        """
        factor = _normalized_finite(factor, "local-resolution downsample")
        if factor < 1 or factor != int(factor):
            raise ValueError(
                f"local-resolution downsample must be an integer >= 1, got {factor!r}")
        self._localres_downsample = int(factor)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, json.dumps(
                {"type": "localres", "action": "downsample",
                 "value": self._localres_downsample}))

    def set_localres_visible(self, visible: bool) -> None:
        """Hide or show the localres coloring in place -- a render skip, everything
        kept, so showing again is instant. Stored and replayed. Thread-safe."""
        visible = _strict_bool(visible, "local-resolution visibility")
        self._localres_visible = visible
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, json.dumps(
                {"type": "localres", "action": "visible", "value": visible}))

    def set_localres_iso(self, iso_level: float) -> None:
        """Re-contour the local-resolution coloring at a new level, in place.

        The full payload (:meth:`show_localres_grid`) carries two complete grids that a
        level change does not touch, so re-sending it per slider tick moved ~128 MB to
        deliver one float. This sends just the number: connected clients rebuild the
        surface from the grids they retained with the first payload.

        The stored replay payload's header is patched to the new level too (layout:
        ``u32 tag; f32 isoLevel; …`` — see :func:`pxviewer.volume_io.encode_localres`),
        so a client that connects later — every viewport reload is one — reconstructs at
        the current level rather than the level the payload was first built at. That
        keeps this message stateless: nothing extra to replay, no ordering against the
        payload to get wrong. Thread-safe.
        """
        iso_level = _normalized_finite(iso_level, "local-resolution contour level")
        if self._last_localres is not None:
            patched = bytearray(self._last_localres)
            struct.pack_into("<f", patched, 4, iso_level)
            self._last_localres = bytes(patched)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, json.dumps(
                {"type": "localres", "action": "level", "value": iso_level}))

    def set_localres_domain(self, lo: float, hi: float) -> None:
        """Re-map the localres color ramp to ``[lo, hi]`` (Angstrom), in place.

        Like the level, the domain lives in the payload header (two f32 after the
        level), so the stored replay is byte-patched and a late client reconstructs with
        the current mapping -- nothing extra to replay, no ordering to get wrong.
        Connected clients get the numbers and re-map locally. Thread-safe.
        """
        lo = _normalized_finite(lo, "local-resolution domain low")
        hi = _normalized_finite(hi, "local-resolution domain high")
        if not lo < hi:
            raise ValueError(
                f"local-resolution domain needs low < high, got ({lo!r}, {hi!r})")
        if self._last_localres is not None:
            patched = bytearray(self._last_localres)
            struct.pack_into("<ff", patched, 8, lo, hi)
            self._last_localres = bytes(patched)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, json.dumps(
                {"type": "localres", "action": "domain", "lo": lo, "hi": hi}))

    def clear_localres_grid(self) -> None:
        """Remove the local-resolution coloring (see :meth:`show_localres_grid`). Thread-safe."""
        self._last_localres = None
        self._localres_downsample = None
        self._localres_visible = None
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(
                self._broadcast_text, json.dumps({"type": "localres", "action": "clear"}))

    def show_markup(self, channel: int, primitives: Any) -> int:
        """Draw MolProbity validation markup on ``channel``: ``primitives`` is a list
        of kinemage primitives (see :mod:`pxviewer.kinemage`) — vectors/dots/balls/
        triangles — rendered as a Mesh. Pass an empty list to clear. Thread-safe."""
        channel = _normalized_markup_channel(channel)
        primitives = _normalized_markup_primitives(primitives)
        message = json.dumps({"type": "markup", "channel": channel,
                              "primitives": primitives}, allow_nan=False)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)
        return len(primitives)

    def clear_markup(self, channel: int) -> None:
        """Remove a validation markup overlay. See :meth:`show_markup`."""
        self.show_markup(channel, [])

    def set_volume_color(self, ref: str, color: str) -> None:
        """Broadcast a command to change the color of a volume by reference.

        The ``ref`` is the volume reference used when the scene was built (e.g.
        ``volume-0`` or a custom :class:`Volume` ref). Recorded and replayed to
        late clients — a viewport reload is a new client. Thread-safe.
        """
        ref = _normalized_volume_ref(ref)
        color = _normalized_wire_color(color, "volume color")
        self._volume_color[ref] = color
        message = json.dumps({"type": "volume_color", "ref": ref, "color": color})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def reload_volume(self, ref: str) -> None:
        """Ask the viewer to re-download a volume's map file and swap the density in
        place. The camera and every appearance setting stand — unlike a viewport
        reload. For maps whose backing file was rewritten (re-phasing). Thread-safe."""
        ref = _normalized_volume_ref(ref)
        validator = self._volume_ref_validator
        if validator is not None and not validator(ref):
            raise ValueError(f"unknown volume ref {ref!r}")
        message = json.dumps({"type": "volume_reload", "ref": ref})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_negative_color(self, ref: str, color: str) -> None:
        """Change a difference map's negative-contour color by reference.
        Recorded and replayed to late clients. Thread-safe."""
        ref = _normalized_volume_ref(ref)
        color = _normalized_wire_color(color, "negative volume color")
        self._volume_negative_color[ref] = color
        message = json.dumps(
            {"type": "volume_negative_color", "ref": ref, "color": color})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_structure_visible(self, visible: bool) -> None:
        """Show or hide this session's own structure (all its representations) in place — a
        render skip, not a teardown, so nothing reloads and no GPU resource is disposed.
        Remembered and replayed to late clients, so a scene reload keeps a hidden model
        hidden. Thread-safe."""
        visible = _strict_bool(visible, "structure visibility")
        self._structure_visible = visible
        message = json.dumps({"type": "structure_visible", "value": visible})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_visible(self, ref: str, visible: bool) -> None:
        """Show or hide a volume by reference in place (a render skip on its isosurface, no
        reload, no dispose). The scene keeps the map; this only stops drawing it. Recorded
        and replayed to late clients, since a viewport reload is a new client: without the
        replay, every reload redrew every hidden map. Thread-safe."""
        ref = _normalized_volume_ref(ref)
        visible = _strict_bool(visible, "volume visibility")
        self._volume_visibility[ref] = visible
        message = json.dumps({"type": "volume_visible", "ref": ref, "value": visible})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_negative_visible(self, ref: str, visible: bool) -> None:
        """Show or hide only a difference map's negative contour, by reference.

        Half a difference map is a legitimate thing to want on screen, so this is
        independent of the map's own visibility and survives it being toggled. Recorded
        and replayed to late clients. Thread-safe."""
        ref = _normalized_volume_ref(ref)
        visible = _strict_bool(visible, "negative contour visibility")
        self._volume_negative_hidden[ref] = not visible
        message = json.dumps(
            {"type": "volume_negative_visible", "ref": ref, "value": visible})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_negative_style(self, ref: str, style: str) -> None:
        """Change a difference map's negative-contour style (surface or mesh). The
        contour is its own row in the object panel, so this is its own setting rather
        than the map's. Recorded and replayed to late clients. Thread-safe."""
        ref = _normalized_volume_ref(ref)
        style = _normalized_volume_style(style)
        self._volume_negative_style[ref] = style
        message = json.dumps(
            {"type": "volume_negative_style", "ref": ref, "style": style})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_negative_opacity(self, ref: str, opacity: float) -> None:
        """Change a difference map's negative-contour opacity. Recorded and
        replayed to late clients. Thread-safe."""
        ref = _normalized_volume_ref(ref)
        opacity = _normalized_volume_opacity(opacity)
        self._volume_negative_opacity[ref] = opacity
        message = json.dumps({"type": "volume_negative_opacity", "ref": ref,
                              "opacity": opacity})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_negative_iso(self, ref: str, value: Optional[float],
                                *, kind: str = "relative") -> None:
        """Give a difference map's negative contour its own level (a magnitude in sigma),
        or ``None`` to put it back to mirroring the positive one.

        ``kind="absolute"`` sends the contour's density value itself — a boxed grid
        cannot take a sigma, and its negative level is ``mean - n*sigma``, not the
        negated positive one.

        Recorded and replayed to late clients. Thread-safe."""
        ref = _normalized_volume_ref(ref)
        kind = str(kind)
        if kind not in ("relative", "absolute"):
            raise ValueError("negative contour level kind must be 'relative' or "
                             f"'absolute', got {kind!r}")
        if value is None:
            level = None
        else:
            level = _normalized_finite(value, "negative contour level")
            if kind == "relative" and level < 0.0:
                raise ValueError("negative contour level magnitude must be "
                                 f"non-negative, got {value!r}")
        msg: dict = {"type": "volume_negative_iso", "ref": ref, "value": level}
        if kind != "relative":
            msg["kind"] = kind
        if level is None:
            self._volume_negative_iso.pop(ref, None)
        else:
            self._volume_negative_iso[ref] = msg
        message = json.dumps(msg)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_opacity(self, ref: str, opacity: float) -> None:
        """Broadcast a command to change the opacity of a volume by reference.

        Recorded and replayed to late clients. Thread-safe: may be called from
        any thread.
        """
        ref = _normalized_volume_ref(ref)
        opacity = _normalized_volume_opacity(opacity)
        self._volume_opacity[ref] = opacity
        message = json.dumps({"type": "volume_opacity", "ref": ref, "opacity": opacity})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_style(self, ref: str, style: str) -> None:
        """Broadcast a command to change the isosurface style of a volume by reference.

        ``style`` is ``'surface'`` or ``'mesh'`` (``'wireframe'`` is a legacy alias for
        ``'mesh'``). Thread-safe: may be called from any thread.
        """
        ref = _normalized_volume_ref(ref)
        style = _normalized_volume_style(style)
        self._volume_style[ref] = style
        message = json.dumps({"type": "volume_style", "ref": ref, "style": style})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_iso(self, ref: str, value: float, *, kind: str = "relative",
                       negative_value: Optional[float] = None) -> None:
        """Broadcast a command to set a volume's contour level, in sigma.

        The level is relative (sigma), so it means the same thing for any map — the
        viewer never has to know a map's absolute scale to contour it sensibly.
        ``kind="absolute"`` sends an already-computed density value — how a boxed
        (carved) grid is contoured honestly, since the box's own sigma is not the
        map's; ``negative_value`` then carries the negative contour's absolute
        level explicitly, because ``-absolute`` is not ``mean - n*sigma``.
        Thread-safe: may be called from any thread.
        """
        ref = _normalized_volume_ref(ref)
        kind = str(kind)
        if kind not in ("relative", "absolute"):
            raise ValueError("contour level kind must be 'relative' or 'absolute', "
                             f"got {kind!r}")
        value = _normalized_finite(value, "contour level")
        msg: dict = {"type": "volume_iso", "ref": ref, "value": value}
        if kind != "relative":
            msg["kind"] = kind
        if negative_value is not None:
            msg["negative_value"] = _normalized_finite(
                negative_value, "negative contour level")
        self._volume_iso[ref] = msg
        message = json.dumps(msg)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def screenshot(self, *, timeout: float = 20.0) -> Optional[bytes]:
        """Render the viewport and return the PNG bytes (None if nobody answers).

        The picture is taken in the browser, which is the only place the scene exists,
        and comes back over the wire — so this works for a remote viewer as much as the
        desktop one. Blocks until the image arrives; call it off the GUI thread.
        """
        timeout = _normalized_request_timeout(timeout, "screenshot timeout")
        req_id = self._next_req()
        slot: dict = {"event": threading.Event(), "uri": None, "error": None}
        with self._pending_lock:
            self._pending[req_id] = slot
        try:
            self._send_control({"type": "screenshot", "reqId": req_id})
            answered = slot["event"].wait(timeout)
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)
        if not answered:
            return None
        if slot["error"]:
            raise RuntimeError(f"screenshot failed: {slot['error']}")
        uri = slot["uri"] or ""
        if "," not in uri:
            return None
        return base64.b64decode(uri.split(",", 1)[1])

    def camera_state(self, *, timeout: float = 5.0) -> Optional[dict]:
        """The viewer's applied camera state (target/position/up/radius/near/far/fov/
        viewport), asked of the browser. Diagnostic: what the camera actually holds,
        as opposed to what was sent -- the difference is where orientation bugs live.
        Blocks; call off the GUI thread. None if no viewer answers."""
        timeout = _normalized_request_timeout(timeout, "camera-state timeout")
        req_id = self._next_req()
        slot: dict = {"event": threading.Event(), "state": None, "error": None}
        with self._pending_lock:
            self._pending[req_id] = slot
        try:
            self._send_control({"type": "camera-state", "reqId": req_id})
            answered = slot["event"].wait(timeout)
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)
        return slot["state"] if answered else None

    def wait_camera_settled(self, *, timeout: float = 30.0,
                            poll: float = 0.25) -> Optional[dict]:
        """Block until the viewer camera reports ``transitioning`` is false and
        return its settled :meth:`camera_state` — the wait scripted framing needs.

        :meth:`orient_camera` and :meth:`focus` are fire-and-forget: they start a
        ~250 ms tween and return before it lands, and under a slow renderer the
        tween can stretch far past its nominal duration. A caller that issues a
        camera move and then screenshots or clips must wait for the move to finish
        or it captures the take-off, not the destination. ``poll`` is the delay
        between ``camera_state`` round-trips. Returns the last reported state —
        ``None`` when no viewer answered at all; on timeout the still-transitioning
        state is returned rather than raising, so callers can inspect or proceed
        anyway."""
        timeout = _normalized_request_timeout(timeout, "camera-settle timeout")
        if not isinstance(poll, (int, float)) or isinstance(poll, bool) \
                or poll <= 0:
            raise ValueError(f"camera-settle poll must be positive, got {poll!r}")
        deadline = time.monotonic() + timeout
        last = None
        while True:
            state = self.camera_state(timeout=min(5.0, max(deadline - time.monotonic(), 0.05)))
            if state is not None:
                last = state
                if not state.get("transitioning", True):
                    return last
            if time.monotonic() >= deadline:
                return last
            time.sleep(min(poll, max(deadline - time.monotonic(), 0)))

    @property
    def reloading(self) -> bool:
        """Whether a viewport reload is in flight — the attached page is
        navigating away and outgoing commands are queued for the next client.

        Topology changes (edits, mates, bond source) propagate by rebuilding the
        page, so a driver that just triggered one can poll this (or
        :meth:`wait_for_client` for the new page's post-build ack) instead of
        racing the navigation gap."""
        return bool(self._awaiting_reload
                    and time.monotonic() - self._awaiting_reload < 15)

    def ping(self, *, timeout: float = 2.0) -> Optional[dict]:
        """Ask the page whether it is alive, bypassing the state-tree apply chain.

        Every other control message queues behind serialized scene work, so a single
        stalled update makes a healthy page look dead. ``ping`` is answered directly;
        its ``pong`` reports ``pending`` (messages queued behind the current work) and
        ``busy``/``busyMs`` (what the chain is in and for how long) — the difference
        between "viewport dead" and "viewport stuck in one slow update"."""
        timeout = _normalized_request_timeout(timeout, "ping timeout")
        req_id = self._next_req()
        slot: dict = {"event": threading.Event(), "state": None}
        with self._pending_lock:
            self._pending[req_id] = slot
        try:
            self._send_control({"type": "ping", "reqId": req_id})
            answered = slot["event"].wait(timeout)
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)
        return slot["state"] if answered else None

    def set_camera(self, state: dict) -> None:
        """Apply a :meth:`camera_state` snapshot — the restore half of a saved view.

        Only the aiming fields travel (target/position/up/radius/fov); near/far are
        the clip machinery's business and are restored through it, not the camera.
        Non-finite components are refused here — the wire is JSON, so they would
        either corrupt the frame or make the page drop the message silently.
        """
        if not isinstance(state, dict):
            raise TypeError("set_camera expects a dict — a snapshot from "
                            "camera_state() carries all the fields")
        snapshot = dict(state)
        missing = [k for k in ("target", "position", "up", "radius", "fov")
                   if snapshot.get(k) is None]
        if missing:
            # The client rejects a partial spec on arrival — catching it here
            # turns a silent drop into an error at the call site.
            raise ValueError(
                f"set_camera needs {missing} — a snapshot from camera_state() "
                "carries all of them")
        # Validate every field ourselves: anything malformed that reaches the
        # wire is dropped client-side, which reads as a silent no-op (the
        # figfuzz probe: a 2-vector target and a string radius both passed
        # this check and died in the page).
        values: List[float] = []
        for key in ("target", "position", "up"):
            vec = snapshot.get(key)
            if not isinstance(vec, (list, tuple)) or len(vec) != 3:
                raise ValueError(
                    f"set_camera: {key} must be a 3-vector, got {vec!r}")
            try:
                values += [float(c) for c in vec]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"set_camera: {key} is not numeric ({exc})") from exc
        for key in ("radius", "fov", "radiusMax"):
            if snapshot.get(key) is not None:
                if isinstance(snapshot[key], bool) or not isinstance(
                        snapshot[key], (int, float)):
                    raise ValueError(
                        f"set_camera: {key} must be a number, "
                        f"got {snapshot[key]!r}")
                values.append(float(snapshot[key]))
        if not all(math.isfinite(v) for v in values):
            raise ValueError("set_camera received a non-finite camera state")
        # Geometric degeneracy is as fatal as NaN: a camera sitting on its own
        # target has no view axis, a zero or view-parallel up vector leaves no
        # basis to build the frame from, and a non-positive radius or
        # out-of-range fov is silently clamped client-side — "accepted" while
        # drawing a blank frame (figfuzz m04).
        target, position, up = values[0:3], values[3:6], values[6:9]
        axis = [t - p for t, p in zip(target, position)]
        axis_n = math.sqrt(sum(c * c for c in axis))
        up_n = math.sqrt(sum(c * c for c in up))
        if axis_n < 1e-9:
            raise ValueError("set_camera: position equals target — no view axis")
        if up_n < 1e-9:
            raise ValueError("set_camera: up is the zero vector — no frame")
        cross = (axis[1] * up[2] - axis[2] * up[1],
                 axis[2] * up[0] - axis[0] * up[2],
                 axis[0] * up[1] - axis[1] * up[0])
        if math.sqrt(sum(c * c for c in cross)) < 1e-9 * axis_n * up_n:
            raise ValueError("set_camera: up is parallel to the view axis")
        if float(snapshot["radius"]) <= 0.05:
            raise ValueError("set_camera: radius must exceed the camera's 0.05 floor")
        fov = float(snapshot["fov"])
        if not 0.0 < fov < math.pi:
            raise ValueError("set_camera: fov must be in (0, pi) radians")
        self._send_or_arm({"type": "camera-set", "state": snapshot})

    def set_background(self, color: str) -> None:
        """Set the viewport's background color — the restore half of a saved view."""
        self._send_or_arm({
            "type": "background-set",
            "color": _normalized_wire_color(color, "background color"),
        })

    def _send_or_arm(self, message: dict) -> None:
        """Send now when a client is connected, else hold for its "ready".

        A connected client applies the message immediately (queued behind its
        build if the viewer is still coming up -- these are viewer messages).
        With no client the message is armed: it rides the first post-build ack,
        landing after the auto-frame that would otherwise overwrite it.
        """
        if self._clients:
            self._send_control(message)
        else:
            self._once_on_ready.append(message)

    def background_color(self, *, timeout: float = 5.0) -> Optional[str]:
        """The viewport's background color as ``#rrggbb``, asked of the browser (None if no
        viewer answers in time).

        The renderer's background only exists in the browser, so — like :meth:`screenshot` —
        this is a round-trip. Used to color a model's clean atoms to match, so the
        unremarkable protein fades into the background and only the hotspots stand out.
        Blocks; call it off the GUI thread.
        """
        timeout = _normalized_request_timeout(timeout, "background timeout")
        req_id = self._next_req()
        slot: dict = {"event": threading.Event(), "color": None, "error": None}
        with self._pending_lock:
            self._pending[req_id] = slot
        try:
            self._send_control({"type": "query-background", "reqId": req_id})
            answered = slot["event"].wait(timeout)
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)
        if not answered or slot["error"]:
            return None
        color = slot["color"]
        return color if isinstance(color, str) and color.startswith("#") else None

    def set_clip(
        self,
        front: float,
        back: float,
        *,
        radius: Optional[float] = None,
        center: Optional[Any] = None,
        ref: Optional[str] = None,
        depth: Optional[float] = None,
    ) -> None:
        """Clip a representation: a front/rear slab, a radius around a point, or both.

        ``front`` and ``back`` run 0..1 across the scene's depth: ``(0, 1)`` clips
        nothing, and when the two meet everything is clipped and the object disappears.
        ``radius`` (Angstrom) draws only what is near ``center``; None draws it all.
        ``center`` (Angstrom coordinates) fixes the radius sphere; without it the sphere
        sits on the camera's *current* target, which follows the view like Coot's — right
        for the pane's manual controls, but a caller that just re-aimed the camera must
        pass the point explicitly: the clip lands while the camera is still animating,
        and a sampled target would center the sphere on the old view and clip out the
        very thing being framed. ``ref`` names a volume; without one this session's own
        model is clipped. ``depth`` (Angstrom) re-establishes the camera's own
        near/far slab: a lift frees it, and re-applying a selection clip asks for
        it back so the restored view matches the clipped one, not just its sphere.

        The slab follows the camera, and clips are per representation deliberately — it
        is what lets density be cut open, or thinned out, while the model inside stays
        whole. Thread-safe.
        """
        key = _normalized_volume_ref(ref, allow_none=True)
        front = _normalized_finite(front, "clip front")
        back = _normalized_finite(back, "clip back")
        if not 0.0 <= front <= back <= 1.0:
            raise ValueError(
                f"clip slab needs 0 <= front <= back <= 1, got ({front!r}, {back!r})")
        if radius is not None:
            radius = _normalized_finite(radius, "clip radius")
            if radius <= 0:
                raise ValueError(f"clip radius must be positive, got {radius!r}")
        if depth is not None:
            depth = _normalized_finite(depth, "clip depth")
            if depth <= 0:
                raise ValueError(f"clip depth must be positive, got {depth!r}")
        clip = {
            "type": "clip", "ref": key,
            "front": front, "back": back,
            "radius": radius,
            "center": None if center is None else _finite_vec3(center, "clip center"),
        }
        if depth is not None:
            clip["depth"] = depth
        if clip["front"] <= 0 and clip["back"] >= 1 and clip["radius"] is None:
            self._clips.pop(key, None)  # nothing to restore
        else:
            self._clips[key] = clip
        message = json.dumps(clip)
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def on_tug(self, handler: Callable[[str, int, Optional[list]], None]) -> None:
        """Register a callback for atom drags: ``(action, atom, target)``.

        ``action`` is 'begin', 'move' or 'end'; ``target`` is the pointer in space for
        'move' and None otherwise. Dragging must first be explicitly armed with
        :meth:`set_tug_mode`.
        """
        self._tug_handlers.append(_validated_callback(handler, "tug"))

    def set_tug_mode(self, enabled: bool) -> None:
        """Enable or disable coordinate-changing atom drags in the viewport."""
        self._tug_mode = _strict_bool(enabled, "tug mode")
        self._send_control({"type": "tug-mode", "enabled": self._tug_mode})

    def set_focus_surroundings(self, enabled: bool) -> None:
        """Show or hide Mol*'s native click-focus ball-and-stick neighborhood."""
        self._focus_surroundings = _strict_bool(enabled, "focus surroundings")
        self._send_control({
            "type": "focus-surroundings", "enabled": self._focus_surroundings})

    def on_marker(self, handler: Callable[[list, Optional[int]], None]) -> None:
        """Register a callback for a marker placed in the viewport: ``handler(position,
        atom)``, where ``position`` is a world-space ``[x, y, z]`` and ``atom`` is the
        picked atom index if the click landed on one, else ``None``. Armed one-shot with
        :meth:`set_marker_mode`; the click reports a point rather than rotating.
        """
        self._marker_handlers.append(_validated_callback(handler, "marker"))

    def on_marker_move(self, handler: Callable[[str, list, bool], None]) -> None:
        """Register a callback for a marker dragged in the viewport: ``handler(id, position,
        final)``. A Shift-drag that grabs a marker sphere moves it in the view plane and
        reports each new position; ``final`` is True on the last one (mouse-up)."""
        self._marker_move_handlers.append(
            _validated_callback(handler, "marker move"))

    def set_markers(self, markers: Any, radius: float) -> None:
        """Tell the viewer where the (visible) markers are, so a Shift-drag can grab one.

        ``markers`` is ``[{"id": str, "position": [x, y, z]}, ...]``. The viewer hit-tests
        against these to decide a drag is a marker move rather than a molecule tug; it does
        not read the drawn spheres. Thread-safe."""
        radius = _normalized_finite(radius, "marker radius")
        if radius <= 0:
            raise ValueError(f"marker radius must be positive, got {radius!r}")
        if isinstance(markers, (str, bytes, Mapping)):
            raise ValueError("markers must be a sequence of marker mappings")
        try:
            raw_markers = list(markers)
        except TypeError as exc:
            raise ValueError("markers must be a sequence of marker mappings") from exc
        payload = []
        seen = set()
        for i, marker in enumerate(raw_markers):
            if not isinstance(marker, Mapping):
                raise ValueError(f"marker {i} must be a mapping, got {marker!r}")
            marker_id = marker.get("id")
            if not isinstance(marker_id, str) or not marker_id:
                raise ValueError(
                    f"marker {i} id must be a non-empty string, got {marker_id!r}")
            if marker_id in seen:
                raise ValueError(f"duplicate marker id {marker_id!r}")
            seen.add(marker_id)
            payload.append({
                "id": marker_id,
                "position": _finite_vec3(
                    marker.get("position"), f"marker {marker_id!r} position"),
            })
        message = json.dumps({"type": "markers", "markers": payload, "radius": radius})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_marker_mode(self, on: bool) -> None:
        """Arm (or disarm) 'place a marker' mode in the viewport. While on, the next
        click reports a 3D point back via :meth:`on_marker` instead of rotating, then the
        viewer disarms itself. The point snaps to the atom under the cursor, or falls to
        the view-plane depth for a click in empty space. Thread-safe.
        """
        message = json.dumps(
            {"type": "marker-mode", "on": _strict_bool(on, "marker mode")})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def set_volume_scroll_target(self, ref: Optional[str]) -> None:
        """Name the volume the viewport's scroll wheel contours (None = nothing).

        The wheel is a shortcut for the contour control the user is looking at, so the
        target is whichever volume the controls are pointing at rather than anything the
        viewport decides for itself. Thread-safe: may be called from any thread.
        """
        self._volume_scroll_target = _normalized_volume_ref(ref, allow_none=True)
        message = json.dumps(
            {"type": "volume_scroll_target", "ref": self._volume_scroll_target})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    def on_volume_iso(self, handler: Callable[[str, float], None]) -> None:
        """Register a callback for contour levels changed in the viewport (the wheel).

        Called with ``(ref, value)``. The viewer applies the change itself; this is how
        the controls hear about it, so the slider keeps telling the truth.
        """
        self._volume_iso_handlers.append(
            _validated_callback(handler, "volume iso"))

    def clear_volume_state(self, ref: str) -> None:
        """Forget every replayed live command that names ``ref``.

        A removed map must not survive as replay state on its control session: the next
        client would otherwise spend seconds trying to apply commands to a ref the new
        scene does not contain. This clears stored state and any queued command for it;
        the caller composes the replacement scene separately.
        """
        ref = _normalized_volume_ref(ref)
        for state in (
                self._volume_visibility, self._volume_negative_iso,
                self._volume_negative_hidden, self._volume_iso,
                self._volume_style, self._volume_color,
                self._volume_opacity, self._volume_position,
                self._volume_negative_color, self._volume_negative_opacity,
                self._volume_negative_style):
            state.pop(ref, None)
        if self._volume_scroll_target == ref:
            self._volume_scroll_target = None
        self._clips.pop(ref, None)
        kept = collections.deque(maxlen=self._outbox.maxlen)
        for message in self._outbox:
            try:
                decoded = json.loads(message)
            except (TypeError, ValueError):
                decoded = None
            if not isinstance(decoded, dict) or decoded.get("ref") != ref:
                kept.append(message)
        self._outbox = kept

    def on_localres_shown(self, handler: Callable[[], None]) -> None:
        """Register a callback for the viewport having *drawn* a localres coloring.

        Sent by the client after the payload's surface build commits — the moment the
        colored map is on screen and interactive. Streaming the payload finishes long
        before that (it is ~128 MB and the client's marching cubes over it is seconds),
        so this is what "ready" means, not the send.
        """
        self._localres_shown_handlers.append(
            _validated_callback(handler, "localres shown"))

    def set_volume_position(self, ref: str, position: Any) -> None:
        """Broadcast a command to translate a volume by reference.

        ``position`` is a 3-element sequence of Angstrom offsets. Recorded and
        replayed to late clients. Thread-safe: may be called from any thread.
        """
        ref = _normalized_volume_ref(ref)
        position = _finite_vec3(position, "volume position")
        self._volume_position[ref] = position
        message = json.dumps(
            {"type": "volume_position", "ref": ref, "position": position})
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast_text, message)

    # -- selection (python -> scene -> python) ---------------------------

    def select(
        self,
        atoms: Any,
        *,
        highlight: bool = True,
        focus: bool = True,
    ) -> Selection:
        """Show a set of atoms in the viewer: highlight and/or focus.

        Draws only — the highlight is a viewing layer, not the app's scene
        selection: it does not feed ``measure_selection``/``add_edit_from_selection``,
        does not appear in ``status()``'s selection map, and does not survive a
        viewport reload. For that selection use ``app.select_by_expression`` /
        ``select_picked_atom`` / ``toggle_picked_residue`` (or viewport clicks).

        ``atoms`` is a :class:`Selection` or anything coercible to one — an atom
        index, an iterable of indices, or a boolean mask of length N. Selection
        prose is resolved first via :meth:`select_by` (``selection=...``) or
        ``app.select_by_expression(...)`` — cctbx's grammar, in this process;
        only integer index sets ever reach the viewer.
        """
        highlight = _strict_bool(highlight, "selection highlight")
        focus = _strict_bool(focus, "selection focus")
        sel = self._as_selection(atoms)
        if highlight:
            self.highlight(sel)
        if focus:
            self.focus(sel)
        return sel

    @property
    def model(self) -> Any:
        """The native cctbx ``mmtbx.model.manager`` backing this session, or ``None``.

        Present when built via :meth:`from_model_file` / :meth:`from_cctbx_model`.
        """
        return self._data.model

    def diff(self) -> Optional[str]:
        """Check the cached columns still match the cctbx model; see ``ModelData.diff``.

        Returns ``None`` when in sync (or no model is attached), else a drift message.
        """
        return self._data.diff()

    def _make_selection(self, indices: Iterable[int]) -> Selection:
        """Build a :class:`Selection` from indices, validating and de-duplicating.

        The Selection holds only the indices plus a reference to the session's
        columns — per-atom fields are read columnarly on access, nothing is
        materialized per atom.
        """
        if isinstance(indices, (str, bytes, Mapping)):
            raise ValueError("selection indices must be a sequence of atom indices")
        try:
            idx = sorted({_wire_atom_index(i, self._n_atoms, "selection index")
                          for i in indices})
        except TypeError as exc:
            raise ValueError(
                "selection indices must be a sequence of atom indices") from exc
        return Selection(idx, self._n_atoms, self._data.arrays)

    def select_by(
        self,
        *,
        indices: Optional[Iterable[int]] = None,
        ids: Optional[Iterable[int]] = None,
        mask: Optional[Any] = None,
        selection: Optional[str] = None,
    ) -> Selection:
        """Build a :class:`Selection` from positional indices, atom ids, a mask, or a
        cctbx atom-selection string.

        Pass exactly one of ``indices``, ``ids``, ``mask`` (a boolean array of length
        N), or ``selection`` (a cctbx/Phenix selection string, e.g.
        ``"chain A and resseq 5:14 and name CA"``, resolved by cctbx's own machinery —
        requires a model-backed session). Pure Python; no viewer needed.
        """
        if sum(x is not None for x in (indices, ids, mask, selection)) != 1:
            raise ValueError("pass exactly one of indices=, ids=, mask=, or selection=")
        if selection is not None:
            if not isinstance(selection, str):
                raise ValueError(
                    f"selection expression must be a string, got {selection!r}")
            idx = self._selection_indices_with_mates(selection)
        elif mask is not None:
            m = np.asarray(mask)
            if m.shape != (self._n_atoms,):
                raise ValueError(f"mask must have shape ({self._n_atoms},), got {tuple(m.shape)}")
            if m.dtype != np.bool_:
                raise ValueError("selection mask must contain booleans")
            idx = [int(i) for i in np.nonzero(m)[0]]
        elif ids is not None:
            if isinstance(ids, (str, bytes, Mapping)):
                raise ValueError("atom ids must be a sequence")
            try:
                raw_ids = list(ids)
            except TypeError as exc:
                raise ValueError("atom ids must be a sequence") from exc
            idx = []
            for value in raw_ids:
                if isinstance(value, bool):
                    raise ValueError(f"atom id {value!r} is not an integer")
                try:
                    idx.append(self._id_to_index[operator.index(value)])
                except TypeError as exc:
                    raise ValueError(f"atom id {value!r} is not an integer") from exc
                except KeyError:
                    raise ValueError(f"unknown atom id {value!r}") from None
        else:
            if isinstance(indices, (str, bytes, Mapping)):
                raise ValueError("selection indices must be a sequence of atom indices")
            try:
                idx = [_wire_atom_index(i, self._n_atoms, "selection index")
                       for i in indices]  # type: ignore[union-attr]
            except TypeError as exc:
                raise ValueError(
                    "selection indices must be a sequence of atom indices") from exc
        return self._make_selection(idx)

    # -- symmetry mates ---------------------------------------------------

    def add_symmetry_mates(
        self,
        ops: Any = None,
        *,
        sources: Optional[Iterable[int]] = None,
        tolerance: float = 0.1,
    ) -> List[int]:
        """Append read-only ghost rows for ``sources`` under crystallographic ops.

        ``ops`` are operators applied in fractional space: ``sgtbx.rt_mx``
        objects, strings ``sgtbx.rt_mx`` parses (``"-x+y,-x,z"``), or ints
        indexing ``space_group().smx()`` (``0`` is the identity); the default
        is every non-identity space-group operator — a full partner ASU when
        ``sources`` is also left open. ``sources`` restricts the expansion to
        those ASU atoms (positional indices; ghost indices are rejected).

        A candidate landing within ``tolerance`` Å of an existing site — an
        atom on a special position copies onto itself, the classic case —
        folds onto that atom instead of materializing a duplicate.

        Ghosts are appended wire indices, so every index-addressed verb
        (select, focus, measure, interactions) accepts them; their rows copy
        the source atom's chemistry, ``_atom_site.id`` continues the
        sequential series, and ``push`` re-derives their positions from the
        pushed frame. The frontend picks the new rows up on the next client
        connect — on a live scene, call this before a viewport reload.
        Returns the new ghost wire indices.
        """
        model = self._data.model
        symmetry = model.crystal_symmetry() if model is not None else None
        if symmetry is None or symmetry.unit_cell() is None:
            raise ValueError(
                "symmetry mates require a model with crystal symmetry")
        if isinstance(tolerance, bool):
            raise ValueError(
                f"mate dedupe tolerance must be a finite number >= 0, got {tolerance!r}")
        try:
            tolerance = float(tolerance)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"mate dedupe tolerance must be a finite number >= 0, got {tolerance!r}") from exc
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError(
                f"mate dedupe tolerance must be a finite number >= 0, got {tolerance!r}")
        parsed = self._normalize_mate_ops(ops, symmetry.space_group())
        if not parsed:
            raise ValueError(
                "no non-identity symmetry operators to expand "
                "(a P1-only model has no mates)")
        n_model = self._n_model_atoms
        if sources is None:
            src_idx = np.arange(n_model, dtype=np.int64)
        else:
            if isinstance(sources, (str, bytes, Mapping)):
                raise ValueError("mate sources must be a sequence of atom indices")
            try:
                src_idx = np.asarray([
                    _wire_atom_index(i, n_model, "mate source index")
                    for i in sources], dtype=np.int64)
            except TypeError as exc:
                raise ValueError(
                    "mate sources must be a sequence of atom indices") from exc
            if not src_idx.size:
                return []
        from scitbx.array_family import flex  # lazy: cctbx only enters here
        uc = symmetry.unit_cell()
        current = self._data.arrays.xyz.astype(np.float64)
        frac = np.asarray(uc.fractionalize(
            flex.vec3_double(np.ascontiguousarray(current[:n_model]))
        ).as_numpy_array())
        new_srcs: List[int] = []
        new_pos: List[np.ndarray] = []
        new_ops: List[tuple] = []
        occupied = current.copy()
        for rt, label in parsed:
            R = np.array(rt.r().as_double(), dtype=np.float64).reshape(3, 3)
            T = np.array(rt.t().as_double(), dtype=np.float64)
            mc = np.asarray(uc.orthogonalize(flex.vec3_double(
                frac[src_idx] @ R.T + T)).as_numpy_array())
            for k, s in enumerate(src_idx):
                key = (int(s), rt.as_xyz())
                if key in self._mate_lookup:
                    continue
                pos = mc[k]
                dists = np.linalg.norm(occupied - pos, axis=1)
                if np.min(dists) <= tolerance:
                    self._mate_lookup[key] = -1  # coincident site — no ghost needed
                    self._mate_folded[key] = int(np.argmin(dists))
                    continue
                new_srcs.append(int(s))
                new_pos.append(pos)
                new_ops.append((rt, label))
                occupied = np.vstack([occupied, pos[None, :]])
        if not new_srcs:
            return []
        n_prev = self._n_atoms
        src_arr = np.asarray(new_srcs, dtype=np.int64)
        arrs = self._data.arrays
        xyz = np.asarray(new_pos, dtype=np.float32)
        # Columns copy the source atom's chemistry; ids continue the sequential
        # _atom_site.id series the frontend's wire index map relies on.
        arrs.element.extend(arrs.element[i] for i in new_srcs)
        arrs.name.extend(arrs.name[i] for i in new_srcs)
        arrs.resname.extend(arrs.resname[i] for i in new_srcs)
        arrs.chain.extend(arrs.chain[i] for i in new_srcs)
        arrs.resseq = np.concatenate([arrs.resseq, arrs.resseq[src_arr]])
        arrs.x = np.concatenate([arrs.x, xyz[:, 0]])
        arrs.y = np.concatenate([arrs.y, xyz[:, 1]])
        arrs.z = np.concatenate([arrs.z, xyz[:, 2]])
        arrs.id = np.concatenate(
            [arrs.id, np.arange(n_prev + 1, n_prev + len(new_srcs) + 1, dtype=np.int32)])
        if arrs.altloc is not None:
            arrs.altloc.extend(arrs.altloc[i] for i in new_srcs)
        if arrs.b is not None:
            arrs.b = np.concatenate([arrs.b, arrs.b[src_arr]])
        if arrs.occ is not None:
            arrs.occ = np.concatenate([arrs.occ, arrs.occ[src_arr]])
        for attrs in (self._data.attributes, self._attributes):
            for name, values in list(attrs.items()):
                if len(values) == n_prev:
                    attrs[name] = np.concatenate([values, values[src_arr]])
        ghosts = list(range(n_prev, n_prev + len(new_srcs)))
        for ghost, s, (rt, label) in zip(ghosts, new_srcs, new_ops):
            rec = {"ghost": ghost, "source": s, "op": rt.as_xyz(), "label": label}
            self._mates.append(rec)
            self._mate_by_ghost[ghost] = rec
            self._mate_lookup[(s, rt.as_xyz())] = ghost
            self._ghosts_of_source.setdefault(s, []).append(ghost)
            self._id_to_index[int(arrs.id[ghost])] = ghost
        self._mate_R = np.concatenate([self._mate_R, np.stack([
            np.array(rt.r().as_double(), dtype=np.float64).reshape(3, 3)
            for rt, _ in new_ops])])
        self._mate_T = np.concatenate([self._mate_T, np.stack([
            np.array(rt.t().as_double(), dtype=np.float64) for rt, _ in new_ops])])
        self._mate_src = np.concatenate([self._mate_src, src_arr])
        self._mate_unit_cell = uc
        self._n_atoms += len(new_srcs)
        self._retopologize()
        return ghosts

    def clear_symmetry_mates(self) -> int:
        """Drop every ghost row; returns the ASU atom count. No-op without mates."""
        if not self._mates:
            return self._n_atoms
        n = self._n_model_atoms
        arrs = self._data.arrays
        del arrs.element[n:]
        del arrs.name[n:]
        del arrs.resname[n:]
        del arrs.chain[n:]
        arrs.resseq = arrs.resseq[:n]
        arrs.x, arrs.y, arrs.z = arrs.x[:n], arrs.y[:n], arrs.z[:n]
        arrs.id = arrs.id[:n]
        if arrs.altloc is not None:
            del arrs.altloc[n:]
        if arrs.b is not None:
            arrs.b = arrs.b[:n]
        if arrs.occ is not None:
            arrs.occ = arrs.occ[:n]
        for attrs in (self._data.attributes, self._attributes):
            for name, values in list(attrs.items()):
                if len(values) == self._n_atoms:
                    attrs[name] = values[:n]
        self._id_to_index = {int(v): i for i, v in enumerate(arrs.id)}
        self._mates.clear()
        self._mate_by_ghost.clear()
        self._mate_lookup.clear()
        self._mate_folded.clear()
        self._ghosts_of_source.clear()
        self._mate_R = np.zeros((0, 3, 3))
        self._mate_T = np.zeros((0, 3))
        self._mate_src = np.zeros(0, dtype=np.int64)
        self._mate_unit_cell = None
        self._n_atoms = n
        # Drawn nonbonded pairs index the pre-truncation atom space — a ghost
        # endpoint is gone. Drop the overlay; the app re-arms it if wanted.
        if self._nonbonded:
            self._nonbonded = []
            self._nonbonded_rows = []
            self._send_nonbonded()
        self._retopologize()
        return n

    def mate_indices(self) -> List[int]:
        """Wire indices of materialized ghost rows, sorted."""
        return sorted(self._mate_by_ghost)

    def mate_info(self, index: Any) -> Optional[dict]:
        """Provenance of a ghost row, or ``None`` for an ASU atom.

        ``{"index", "source", "op", "label"}`` — ``source`` is the ASU atom the
        ghost copies, ``op`` its ``rt_mx`` xyz string, ``label`` the display
        name (``"2_555"``-style when the op is a space-group symmetry op).
        """
        i = _wire_atom_index(index, self._n_atoms, "atom index")
        rec = self._mate_by_ghost.get(i)
        if rec is None:
            return None
        return {"index": i, "source": rec["source"],
                "op": rec["op"], "label": rec["label"]}

    @property
    def n_atoms(self) -> int:
        """Wire atom count — ASU rows plus any materialized ghost rows."""
        return self._n_atoms

    @property
    def model_atom_count(self) -> int:
        """ASU atoms only — the boundary between real rows and ghost rows."""
        return self._n_model_atoms

    def source_atom_index(self, index: int) -> int:
        """The ASU atom a wire row derives from — itself, or a ghost's source."""
        rec = self._mate_by_ghost.get(index)
        return rec["source"] if rec is not None else index

    def _mate_cart(self, sites: np.ndarray) -> np.ndarray:
        """The (M,3) ghost coordinates implied by an ``(n_model,3)`` frame."""
        from scitbx.array_family import flex
        uc = self._mate_unit_cell
        frac = np.asarray(uc.fractionalize(
            flex.vec3_double(np.ascontiguousarray(sites, dtype=np.float64))
        ).as_numpy_array())
        mf = np.einsum("mij,mj->mi", self._mate_R, frac[self._mate_src]) + self._mate_T
        return np.asarray(uc.orthogonalize(flex.vec3_double(mf)).as_numpy_array())

    def _normalize_mate_ops(self, ops: Any, space_group: Any) -> List[tuple]:
        """Each op becomes ``(rt_mx, label)``; labels prefer PDB ``k_555``
        numbering when the operator matches a space-group symmetry op."""
        from cctbx import sgtbx
        smx = list(space_group.smx())
        if ops is None:
            return [(rt, f"{i + 1}_555")
                    for i, rt in enumerate(smx) if not rt.is_unit_mx()]
        if isinstance(ops, str) or isinstance(ops, (int, np.integer)) \
                or hasattr(ops, "as_xyz"):
            ops = [ops]
        try:
            ops = list(ops)
        except TypeError as exc:
            raise ValueError(
                "mate ops must be an operator or a sequence of operators") from exc
        parsed = []
        for op in ops:
            if isinstance(op, bool):
                raise ValueError(f"mate op {op!r} is not an operator")
            if isinstance(op, (int, np.integer)):
                if not 0 <= op < len(smx):
                    raise ValueError(
                        f"space-group op index {op} out of range [0, {len(smx)})")
                rt = smx[op]
            elif isinstance(op, str):
                try:
                    rt = sgtbx.rt_mx(op)
                except RuntimeError as exc:
                    raise ValueError(f"cannot parse mate op {op!r}") from exc
            elif hasattr(op, "as_xyz"):
                rt = op
            else:
                raise ValueError(f"mate op {op!r} is not an operator")
            label = next((f"{i + 1}_555" for i, s in enumerate(smx) if rt == s),
                         rt.as_xyz())
            parsed.append((rt, label))
        return parsed

    def _wire_bonds(self) -> Optional[List[Tuple[int, int, str]]]:
        """``(i, j, type_id)`` rows for the topology's ``_pxviewer_bond`` category.

        Every bond the viewer draws is serialized from a cctbx restraint
        object — Mol* is never left to infer connectivity, and pxviewer draws
        no bond a restraint does not back. The ASU pairs are
        ``bond_proxies.simple``: connectivity that already went through
        ``pdb_interpretation`` (monomer library, links, metal coordination,
        edits), typed by ``origin_id``. Cross-boundary bonds come from
        ``bond_proxies.asu`` — restraints that carry ``j``'s symmetry
        operator — resolved to the ghost row that materialized it (or the
        site it folded onto). An edge whose mate is not on screen contributes
        nothing, and a folded edge can emit a bond between two ordinary ASU
        rows. ``plain_pair_sym_table`` is deliberately *not* a source: it
        enumerates nonbonded neighbors, so separating bonds from contacts by
        distance would be pxviewer inference — cctbx restrains nothing
        across the boundary that is not in ``asu``.

        ``None`` means "no cctbx connectivity available" — the category is
        omitted and Mol* infers bonds as before (a model without usable
        restraints, a model-less session, or ``bond_source="infer"``).
        """
        if self._bond_source != "cctbx":
            return None
        model = self._data.model
        if model is None:
            return None
        with self._data._lock:
            try:
                if not model.restraints_manager_available():
                    from . import edits
                    edits.build_restraints(model)
                rm = model.get_restraints_manager()
                geometry = getattr(rm, "geometry", None) if rm is not None else None
                sites = model.get_sites_cart() if geometry is not None else None
                bonds = (geometry.pair_proxies(sites).bond_proxies
                         if sites is not None else None)
            except Exception:
                bonds = geometry = None
            if bonds is None:
                return None
            seen = set()
            rows = []
            for proxy in bonds.simple:
                i, j = (int(s) for s in proxy.i_seqs)
                key = (min(i, j), max(i, j))
                if key in seen or i >= self._n_model_atoms or j >= self._n_model_atoms:
                    continue
                seen.add(key)
                origin = getattr(proxy, "origin_id", None)
                rows.append((i, j, _BOND_TYPE_BY_ORIGIN.get(
                    int(origin) if origin is not None else 0, "covale")))
            if self._mates or self._mate_folded:
                # Every ASU bond has an image under each materialized op —
                # between the ghost endpoints, or the sites folded endpoints
                # landed on. Without this an expanded partner ASU would show
                # atoms but no sticks, since Mol* inference is off wherever
                # the category exists.
                image_by_op: Dict[str, Dict[int, int]] = {}
                for (src, op), target in self._mate_lookup.items():
                    site = (target if target >= 0
                            else self._mate_folded.get((src, op)))
                    if site is not None:
                        image_by_op.setdefault(op, {})[src] = site
                asu_rows = list(rows)
                for image in image_by_op.values():
                    for i, j, type_id in asu_rows:
                        a, b = image.get(i), image.get(j)
                        if a is None or b is None or a == b:
                            continue
                        key = (min(a, b), max(a, b))
                        if key in seen:
                            continue
                        seen.add(key)
                        rows.append((a, b, type_id))
                mappings = bonds.asu_mappings()
            else:
                mappings = None
            if mappings is not None:
                for proxy in bonds.asu:
                    i, j = int(proxy.i_seq), int(proxy.j_seq)
                    rt = mappings.get_rt_mx_ji(mappings.make_pair(i, j, proxy.j_sym))
                    target = self._mate_lookup.get((j, rt.as_xyz()))
                    if target is not None and target < 0:
                        target = self._mate_folded.get((j, rt.as_xyz()))
                    if target is None or target == i:
                        continue
                    key = (min(i, target), max(i, target))
                    if key in seen:
                        continue
                    seen.add(key)
                    origin = getattr(proxy, "origin_id", None)
                    rows.append((i, target, _BOND_TYPE_BY_ORIGIN.get(
                        int(origin) if origin is not None else 0, "covale")))
            return rows

    def bonds(self) -> Optional[List[Tuple[int, int, str]]]:
        """The restraint topology the viewer draws, as ``(i, j, type_id)`` rows.

        Public mirror of what the ``_pxviewer_bond`` category carries: every row
        is backed by a cctbx restraint proxy (see :meth:`_wire_bonds` for the
        exact sources), ``type_id`` one of ``covale``/``disulf``/``metalc``/
        ``hydrog``/``custm``. ``None`` when cctbx connectivity is unavailable or
        ``bond_source`` is ``"infer"``. Indices are wire order — the same index
        space selections and :meth:`focus` speak."""
        return self._wire_bonds()

    def _retopologize(self) -> None:
        """Re-encode the topology and refresh the replay frame after the atom
        count changed. Connected clients keep their old topology — they see the
        new rows on reconnect/reload — and stale index-keyed replay state is
        trimmed to the new count."""
        self._topology = encode_bcif_arrays(
            self._data.arrays, polymer=self._data.polymer,
            secondary_structure=self._data.secondary_structure,
            bonds=self._wire_bonds())
        index = self._frame_index
        self._frame_index += 1
        self._last_frame = struct.pack("<II", _TAG_FRAME, index) + np.ascontiguousarray(
            self._data.coords.astype("<f4")).tobytes()
        self._data._polymer_atom_mask_cache = None
        self._last_highlight_indices = [
            i for i in self._last_highlight_indices if i < self._n_atoms]

    @property
    def bond_source(self) -> str:
        return self._bond_source

    def set_bond_source(self, source: str) -> str:
        """Pick where drawn connectivity comes from: ``"cctbx"`` (the default —
        the ``_pxviewer_bond`` category, Mol* inference off) or ``"infer"``
        (no category; Mol*'s distance heuristics, for comparison figures and
        debugging). Re-encodes the topology; connected clients pick up the
        change on reload, so callers driving a viewer should reload the
        viewport afterward (``app.set_bond_source`` does)."""
        if source not in ("cctbx", "infer"):
            raise ValueError(
                f'bond source must be "cctbx" or "infer", got {source!r}')
        if source != self._bond_source:
            self._bond_source = source
            self._retopologize()
        return self._bond_source

    def _selection_indices_with_mates(self, expression: str) -> List[int]:
        """Resolve a selection string, handling the pxviewer-side
        ``symmetry_mate`` predicate before delegating the rest to cctbx.

        ``symmetry_mate`` alone names every ghost row; ``X and symmetry_mate``
        the ghosts whose source atom matches ``X``; ``X and not
        symmetry_mate`` is ``X`` (plain selectors are already ASU-only);
        ``X or symmetry_mate`` unions in all ghosts. Anything fancier raises —
        the predicate combines once, at the top level."""
        e = expression.strip()
        if _MATE_PREDICATE not in e:
            return [int(i) for i in self._data.selection_indices(e)]
        asu = set(range(self._n_model_atoms))
        mate = set(self._mate_by_ghost)
        if e == _MATE_PREDICATE:
            return sorted(mate)
        if e == f"not {_MATE_PREDICATE}":
            return sorted(asu)
        m = _MATE_HEAD_RE.match(e) or _MATE_TAIL_RE.match(e)
        rest = m.group("rest") if m else None
        if m is None or not rest or _MATE_PREDICATE in rest:
            raise ValueError(
                f"unsupported use of 'symmetry_mate' in selection {expression!r} — "
                "it combines once, with 'and' or 'or', against a cctbx expression")
        conj, neg = m.group("conj"), bool(m.group("neg"))
        sel_x = {int(i) for i in self._data.selection_indices(rest)}
        if conj == "and":
            if neg:
                return sorted(sel_x)
            return sorted(g for g in mate if self._mate_by_ghost[g]["source"] in sel_x)
        return sorted(sel_x | (asu if neg else mate))

    # -- graphics primitives ---------------------------------------------

    def add_distance(self, a: Any, b: Any, *, label: bool = True, id: Optional[str] = None) -> Primitive:
        """Draw a distance line between two atom groups. See :meth:`add_angle`."""
        label = _strict_bool(label, "distance label")
        return self._add_primitive("distance", [a, b], {"label": label}, id)

    def add_angle(
        self, a: Any, b: Any, c: Any, *, opacity: float = 0.35, label: bool = True, id: Optional[str] = None
    ) -> Primitive:
        """Draw a pie-shaped angle wedge at the three atom groups ``a``-``b``-``c``.

        Each argument is a :class:`Selection` or anything coercible to one: an atom
        index, an iterable of indices, or a boolean mask of length N. A multi-atom
        group uses its centroid, so this also draws the angle between three groups.
        The wedge tracks the atoms as they move.

        ``opacity`` sets how translucent the wedge is; ``label`` toggles the degree
        text. Returns a :class:`Primitive` whose ``id`` removes it later and whose
        ``value``/``degrees`` is the current angle computed in Python.
        """
        opacity = _normalized_opacity(opacity, "angle opacity")
        label = _strict_bool(label, "angle label")
        return self._add_primitive("angle", [a, b, c], {"opacity": opacity, "label": label}, id)

    def add_dihedral(
        self, a: Any, b: Any, c: Any, d: Any, *, opacity: float = 0.35, label: bool = True, id: Optional[str] = None
    ) -> Primitive:
        """Draw a dihedral (torsion) between four atom groups. See :meth:`add_angle`."""
        opacity = _normalized_opacity(opacity, "dihedral opacity")
        label = _strict_bool(label, "dihedral label")
        return self._add_primitive(
            "dihedral", [a, b, c, d], {"opacity": opacity, "label": label}, id
        )

    _LABEL_ATTACHMENTS = (
        "top-left", "top-center", "top-right", "middle-right",
        "bottom-right", "bottom-center", "bottom-left", "middle-left")

    def add_label(self, a: Any, text: str, *, size: Optional[float] = None,
                  attachment: Optional[str] = None,
                  tether_length: Optional[float] = None,
                  id: Optional[str] = None) -> Primitive:
        """Draw a floating text label at an atom group's position.

        ``size`` overrides the text size in Mol* units (default ~0.5 — labels
        render at a fixed display size, not scaled by the anchor's radius).
        ``attachment`` pins the label's off-anchor direction — one of
        ``LiveSession._LABEL_ATTACHMENTS``; the default is a round-robin fan.
        Mol* names the text-block corner that touches the tether, so e.g.
        ``'bottom-right'`` places the text up-LEFT of the anchor.
        ``tether_length`` scales the leader line (requires ``attachment``).
        :meth:`arrange_labels` picks attachments for the current camera.
        """
        if not isinstance(text, str) or not text:
            raise ValueError(f"label text must be a non-empty string, got {text!r}")
        options: dict = {"text": text}
        if size is not None:
            options["size"] = _normalized_finite(size, "label size")
        if attachment is not None:
            if attachment not in self._LABEL_ATTACHMENTS:
                raise ValueError(
                    f"label attachment must be one of: {', '.join(self._LABEL_ATTACHMENTS)}")
            options["attachment"] = attachment
            options["tether"] = True
            if tether_length is not None:
                options["tetherLength"] = _normalized_finite(tether_length, "tether length")
        elif tether_length is not None:
            raise ValueError("tether_length needs an explicit attachment")
        return self._add_primitive("label", [a], options, id)

    def arrange_labels(self, ids: Any = None, *, camera: Optional[dict] = None,
                       margin: float = 12.0,
                       text_px: Optional[float] = None,
                       tether_px: Optional[float] = None) -> dict:
        """Re-place label primitives for the CURRENT camera view.

        Projects every atom into viewport pixels, then for each label tries the
        eight attachment directions: the label's estimated text rect sits at
        anchor + direction * (tether + half-box). A candidate is scored by atoms
        in front of the anchor landing inside the rect (occluded glyphs), plus
        overlap with already-placed labels and any part off-screen; the lowest
        score wins and the label's stored ``attachment`` is updated — so the
        placement replays to late viewers too. A guess-and-check helper for
        figures: deterministic for a fixed camera, so run it after orienting.

        ``ids`` limits to specific primitive ids (default: all label
        primitives). ``camera`` supplies the view explicitly — a
        :meth:`camera_state` dict captured while the apply chain is still
        responsive — otherwise the settled camera is queried (which waits out
        a busy chain, and fails when no viewer answers). ``margin`` is the
        off-screen penalty band in px. ``text_px``/``tether_px`` override the
        label-height / leader-length estimates in pixels when the defaults
        misjudge the render. Returns ``{primitive_id: attachment}``.
        """
        cam = camera if camera is not None else self.wait_camera_settled(timeout=60)
        if not cam:
            raise RuntimeError("arrange_labels needs a connected viewer's camera")
        margin = _normalized_finite(margin, "label margin")
        pos, tgt = np.asarray(cam["position"], float), np.asarray(cam["target"], float)
        fwd = tgt - pos
        fwd = fwd / np.linalg.norm(fwd)
        up = np.asarray(cam["up"], float)
        right = np.cross(fwd, up)
        right = right / np.linalg.norm(right)
        upv = np.cross(right, fwd)
        w, h = float(cam["viewport"]["width"]), float(cam["viewport"]["height"])
        tanf = math.tan(float(cam["fov"]) / 2.0)

        coords = self._current_coords()
        rel = coords - pos
        z = rel @ fwd
        sx = w / 2.0 + (rel @ right) / (z * tanf) * (h / 2.0)
        sy = h / 2.0 - (rel @ upv) / (z * tanf) * (h / 2.0)
        visible = z > 1e-6

        labels = {
            pid: msg for pid, msg in self._primitives.items()
            if msg.get("kind") == "label"
            and (ids is None or pid in set(ids))}
        # Mol*'s attachment names the text-block CORNER that touches the tether,
        # so the block displaces the opposite way: 'top-left' puts the text
        # down-right of its anchor. Keys are the desired screen displacement
        # (dx right, dy up) -> attachment name that produces it.
        OPPOSITE = {"top-left": "bottom-right", "top-center": "bottom-center",
                    "top-right": "bottom-left", "middle-right": "middle-left",
                    "bottom-right": "top-left", "bottom-center": "top-center",
                    "bottom-left": "top-right", "middle-left": "middle-right"}
        DIRS = {"top-left": (-1, 1), "top-center": (0, 1), "top-right": (1, 1),
                "middle-right": (1, 0), "bottom-right": (1, -1),
                "bottom-center": (0, -1), "bottom-left": (-1, 0), "middle-left": (-1, 0)}

        placed: List[tuple] = []   # (x0, y0, x1, y1) rects already committed
        chosen: dict = {}
        for pid, msg in labels.items():
            opts = msg["options"]
            text = opts.get("text", "?")
            size = float(opts.get("size", 0.5))
            tlen = float(opts.get("tetherLength", 1.4))
            group = msg["groups"][0]
            anchor = coords[group].mean(axis=0)
            va = anchor - pos
            az = float(va @ fwd)
            ax = w / 2.0 + float(va @ right) / (az * tanf) * (h / 2.0)
            ay = h / 2.0 - float(va @ upv) / (az * tanf) * (h / 2.0)
            # Text geometry estimates (calibrated against a 1500px viewport:
            # Mol* label height ~= 0.022 * size * viewport-h; char aspect ~0.6).
            # The estimate errs small more often than large, so pad it.
            th = (text_px if text_px is not None else 0.022 * size * h) * 1.3
            tw = max(1.0, len(text)) * 0.6 * th
            lead = tether_px if tether_px is not None else tlen * th
            best, best_score = None, float("inf")
            for direction, (dx, dy) in DIRS.items():
                off = lead + 0.5 * math.hypot(tw * dx, th * dy)
                cx, cy = ax + dx * off, ay - dy * off   # screen y is down
                x0, y0, x1, y1 = cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2
                inside = ((visible) & (z < az) &
                          (sx >= x0) & (sx <= x1) & (sy >= y0) & (sy <= y1))
                score = 10.0 * float(inside.sum())
                for rx0, ry0, rx1, ry1 in placed:
                    if x0 < rx1 and x1 > rx0 and y0 < ry1 and y1 > ry0:
                        score += 5.0
                if x0 < margin or y0 < margin or x1 > w - margin or y1 > h - margin:
                    score += 3.0
                if score < best_score:
                    best, best_score = direction, score
            opts["attachment"] = OPPOSITE[best]
            opts["tether"] = True
            opts["tetherLength"] = tlen
            self._send_control(msg)
            dx, dy = DIRS[best]
            off = lead + 0.5 * math.hypot(tw * dx, th * dy)
            cx, cy = ax + dx * off, ay - dy * off
            placed.append((cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2))
            chosen[pid] = OPPOSITE[best]
        return chosen

    def remove_primitive(self, primitive_id: str) -> None:
        """Remove a primitive (angle/distance/dihedral/label) by its id. Thread-safe."""
        if not isinstance(primitive_id, str) or not primitive_id:
            raise ValueError(f"primitive id must be a non-empty string, got {primitive_id!r}")
        if primitive_id not in self._primitives:
            raise ValueError(f"no primitive {primitive_id!r}")
        del self._primitives[primitive_id]
        self._send_control({"type": "primitive", "action": "remove", "id": primitive_id})

    def clear_primitives(self) -> None:
        """Remove all primitives from the viewer. Thread-safe."""
        self._primitives.clear()
        self._send_control({"type": "primitive", "action": "clear"})

    # -- representations -------------------------------------------------

    def set_representation(
        self,
        type: str,
        *,
        color: Optional[str] = None,
        color_value: Optional[str] = None,
        carbon_color: Optional[str] = None,
        on: Any = None,
        opacity: Optional[float] = None,
        params: Optional[dict] = None,
        id: Optional[str] = None,
    ) -> str:
        """Replace all representations with a single one. See :meth:`add_representation`."""
        self._validate_representation_id(id)
        spec = self._make_repr_spec(
            type, color, color_value, carbon_color, on, opacity, params, id)
        self._representations.clear()
        self._representations[spec["id"]] = spec
        self._send_representations()
        hook = getattr(self, "_on_attribute_coloring", None)
        if callable(hook):
            try:
                hook({"name": spec["attribute"]["name"], "key": key,
                      "domain": spec["attribute"]["domain"],
                      "palette": palette, "values": values})
            except Exception:
                pass
        return spec["id"]

    def add_representation(
        self,
        type: str,
        *,
        color: Optional[str] = None,
        color_value: Optional[str] = None,
        carbon_color: Optional[str] = None,
        on: Any = None,
        opacity: Optional[float] = None,
        params: Optional[dict] = None,
        id: Optional[str] = None,
    ) -> str:
        """Add a representation of the structure (or a subset).

        ``type`` is an MVS representation — ``'ball_and_stick'``, ``'spacefill'``
        (alias ``'sphere'``), ``'cartoon'`` (alias ``'ribbon'``), ``'surface'``, or
        ``'carbohydrate'``. ``color`` is either a **uniform** color (an SVG name
        such as ``'orange'``, or ``'#ff8800'``) or a Mol* **color theme** name
        (``'element-symbol'``, ``'chain-id'``, ``'secondary-structure'``,
        ``'residue-name'``, ``'hydrophobicity'``, …); ``color_value`` also forces a
        uniform color. ``carbon_color`` tints only the carbons (an SVG name / hex) while
        the other elements keep their standard colors — the "element theme, but carbon is
        this color" look — and implies the ``element-symbol`` theme. ``on`` restricts it to
        a subset (a :class:`Selection` or anything coercible — indices or a mask;
        resolve prose via :meth:`select_by` first); omit for the whole structure. ``opacity`` sets transparency and
        ``params`` passes type-specific options. Returns the id; representations track
        streamed coordinates.

        With no color argument at all the layer inherits the base representation's
        coloring (uniform color, theme, carbon tint, or attribute coloring) rather
        than reverting to the renderer's element-symbol default — adding a layer is
        additive, not a restyle. Pass ``color='element-symbol'`` explicitly for the
        default look over a colored model.
        """
        self._validate_representation_id(id)
        spec = self._make_repr_spec(
            type, color, color_value, carbon_color, on, opacity, params, id)
        if color is None and color_value is None and carbon_color is None:
            base = next(iter(self._representations.values()), None)
            if base is not None:
                for field in ("color", "colorValue", "carbonColor"):
                    if field in base:
                        spec[field] = base[field]
                if "attribute" in base:
                    spec["attribute"] = dict(base["attribute"])
        self._representations[spec["id"]] = spec
        self._send_representations()
        hook = getattr(self, "_on_attribute_coloring", None)
        if callable(hook):
            try:
                hook({"name": spec["attribute"]["name"], "key": key,
                      "domain": spec["attribute"]["domain"],
                      "palette": palette, "values": values})
            except Exception:
                pass
        return spec["id"]

    def remove_representation(self, representation_id: str) -> None:
        """Remove a representation by id. Thread-safe."""
        if not isinstance(representation_id, str) or not representation_id:
            raise ValueError(
                f"representation id must be a non-empty string, got {representation_id!r}")
        if representation_id not in self._representations:
            raise ValueError(f"no representation {representation_id!r}")
        del self._representations[representation_id]
        self._send_representations()

    def clear_representations(self) -> None:
        """Remove all representations (restoring the default ball-and-stick). Thread-safe."""
        self._representations.clear()
        self._send_representations()

    # -- color by per-atom attribute ------------------------------------

    def set_attribute(self, name: str, values: Any) -> None:
        """Register a named per-atom scalar attribute (a length-N array).

        Once registered it can be used with :meth:`color_by`. Values are floats
        (use ``nan`` for "missing" — those atoms take the theme's missing color).
        ``bfactor`` and ``occupancy`` are always available from the topology and
        need not be registered.
        """
        name = _normalized_attribute_name(name)
        self._attributes[name] = _normalized_attribute_values(
            values, self._n_atoms, name)

    def attributes(self) -> List[str]:
        """The attributes available to :meth:`color_by` (registered + built-in)."""
        names = list(self._attributes)
        if self._data.arrays.b is not None:
            names.append("bfactor")
        if self._data.arrays.occ is not None:
            names.append("occupancy")
        return names

    def load_attributes(self, path: Any) -> List[str]:
        """Read custom ``_atom_site`` columns from an mmCIF file and register them.

        The file is matched to this session's model **by atom identity** (chain,
        residue, insertion code, altloc, atom name), so it need not be in the same
        order; atoms absent from the file get ``nan``. Returns the attribute names
        loaded. Requires a model-backed session.
        """
        if self._data.model is None:
            raise ValueError("load_attributes needs a model-backed session")
        from . import cctbx_io

        path = _normalized_input_path(path, "attribute CIF path")
        loaded = cctbx_io.attributes_from_cif(path, self._data.model)
        for name, values in loaded.items():
            self.set_attribute(name, values)
        return list(loaded)

    def load_attribute_text(self, name: str, path: Any) -> str:
        """Register a per-atom attribute from a plain one-value-per-line text file.

        Values align to atoms **by position** — line *i* is atom *i* (i_seq order) —
        so the file must have exactly one value per atom (blank lines and ``#``
        comments are ignored; ``nan``/``.``/``na`` mark missing). Simpler than an
        mmCIF column when you just have a column of numbers in atom order. Returns
        the attribute name.
        """
        name = _normalized_attribute_name(name)
        path = _normalized_input_path(path, "attribute text path")
        values = _read_value_column(path)
        self.set_attribute(name, values)
        return name

    def write_cif(self, path: Any, *, attributes: Any = None) -> None:
        """Write the model, plus per-atom attributes, to an mmCIF file.

        Each attribute becomes a custom ``_atom_site.<name>`` column. ``attributes``
        is a list of attribute names (defaults to every registered custom attribute)
        or a ``{name: values}`` mapping; ``'bfactor'`` / ``'occupancy'`` and raw
        arrays are resolved like :meth:`color_by`. Requires a model-backed session.
        """
        if self._data.model is None:
            raise ValueError("write_cif needs a model-backed session")
        from . import cctbx_io

        path = _normalized_output_path(path, "attribute CIF path")
        if attributes is None:
            selected = {(_normalized_attribute_name(n)): n for n in self._attributes}
        elif isinstance(attributes, Mapping):
            selected = {_normalized_attribute_name(n): v for n, v in attributes.items()}
        else:
            if isinstance(attributes, (str, bytes)) or not hasattr(attributes, "__iter__"):
                raise ValueError("attributes must be a name sequence or mapping")
            selected = {_normalized_attribute_name(n): n for n in attributes}
        resolved = {name: self._resolve_attribute(value)
                    for name, value in selected.items()}
        cctbx_io.write_model_with_attributes(self._data.model, resolved, path)

    def _resolve_attribute(self, attribute: Any) -> np.ndarray:
        """Resolve an attribute name (or a raw length-N array) to a float array."""
        if isinstance(attribute, str):
            if attribute in self._attributes:
                return self._attributes[attribute]
            if attribute in ("bfactor", "b_factor", "b", "b_iso"):
                if self._data.arrays.b is None:
                    raise ValueError("this model has no B-factors")
                return np.asarray(self._data.arrays.b, dtype=float)
            if attribute in ("occupancy", "occ"):
                if self._data.arrays.occ is None:
                    raise ValueError("this model has no occupancies")
                return np.asarray(self._data.arrays.occ, dtype=float)
            raise ValueError(
                f"unknown attribute {attribute!r}; register it with set_attribute() "
                f"or use 'bfactor' / 'occupancy'"
            )
        return _normalized_attribute_values(attribute, self._n_atoms)

    # Theme names a user is likely to reach for in color_by — they are Mol* color
    # themes, not per-atom attributes, so route them to set_representation.
    _COLOR_THEME_ALIASES = {
        "chain": "chain-id",
        "chain-id": "chain-id",
        "element": "element-symbol",
        "element-symbol": "element-symbol",
        "secondary-structure": "secondary-structure",
        "residue-name": "residue-name",
        "sequence-id": "sequence-id",
        "hydrophobicity": "hydrophobicity",
    }

    def color_by(
        self,
        attribute: Any,
        *,
        type: Optional[str] = None,
        palette: Any = "turbo",
        domain: Optional[tuple] = None,
        on: Any = None,
        id: Optional[str] = None,
        replace: bool = True,
    ) -> str:
        """Color atoms by a per-atom attribute, mapped through a color scale.

        ``attribute`` is ``'bfactor'``, ``'occupancy'``, the name of an attribute
        registered with :meth:`set_attribute`, or a raw length-N array of values.
        The values are mapped onto ``palette`` (a Mol* color-list name such as
        ``'turbo'``, ``'viridis'``, ``'spectral'``, or an explicit list of colors)
        over ``domain`` (``(min, max)``; taken from the finite values when omitted).
        Non-finite values render in the theme's missing color.

        This sets a single representation of ``type`` (optionally limited to ``on``),
        replacing any current ones — like :meth:`set_representation` — unless
        ``replace=False``, which *adds* the attribute-colored layer alongside what is
        already drawn (the selection-neighborhood layer over a value-colored model).
        ``type`` defaults to the current stack's base representation — coloring a
        model should not change how it is drawn, so a ``cartoon`` colored by a value
        stays a cartoon — and falls back to ``'ball_and_stick'`` when nothing is
        drawn yet. Returns the representation id. The coloring is replayed to late
        viewers.
        """
        replace = _strict_bool(replace, "color_by replace")
        base: Optional[dict] = None
        if type is None:
            base = next(iter(self._representations.values()), None)
            type = base["type"] if base is not None else "ball_and_stick"
        if isinstance(attribute, str):
            theme = self._COLOR_THEME_ALIASES.get(attribute.strip().lower())
            if theme is not None:
                # 'chain'/'element'/theme names are Mol* color themes, not scalar
                # attributes — the rep path is what the caller meant. An inferred
                # type keeps the base rep's drawing style — see the spec build
                # below (figfuzz b8-under-glass: a recolor stripped surface
                # opacity).
                rep_id = self.set_representation(
                    type, color=theme, on=on,
                    opacity=(base or {}).get("opacity"),
                    params=(base or {}).get("params"), id=id)
                hook = getattr(self, "_on_attribute_coloring", None)
                if callable(hook):
                    try:
                        hook({"name": theme})
                    except Exception:
                        pass
                return rep_id
        values = self._resolve_attribute(attribute)
        if domain is None:
            finite = values[np.isfinite(values)]
            lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
            if lo == hi:
                hi = lo + 1.0
            domain = (lo, hi)
        else:
            try:
                lo, hi = domain
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"color domain must be a (low, high) pair, got {domain!r}") from exc
            lo = _normalized_finite(lo, "color domain low")
            hi = _normalized_finite(hi, "color domain high")
            if not lo < hi:
                raise ValueError(
                    f"color domain needs low < high, got ({lo!r}, {hi!r})")
            domain = (lo, hi)

        self._validate_representation_id(id)
        palette = _normalized_color_palette(palette)
        # An inferred type means "the same drawing style" — carry the base
        # rep's non-color fields (a translucent surface stays translucent).
        # Color fields deliberately do not carry: that is what is being
        # recolored (figfuzz b8-under-glass).
        spec = self._make_repr_spec(
            type, None, None, None, on,
            (base or {}).get("opacity"), (base or {}).get("params"), id)

        # The per-atom values go over the wire as a compact binary message (f32,
        # NaN = missing), keyed so the representation JSON can stay small — this is
        # what makes coloring very large structures cheap. See _TAG_ATTRIBUTE.
        self._attribute_counter += 1
        key = f"attr-{self._attribute_counter}"
        key_bytes = key.encode("utf-8")
        f32 = values.astype("<f4", copy=False)
        # Pad the key so the f32 block is 4-byte aligned -> the client reads it as a
        # zero-copy Float32Array view (header is [u32 tag][u32 keyLen][key][pad]).
        pad = (-len(key_bytes)) % 4
        payload = (
            struct.pack("<II", _TAG_ATTRIBUTE, len(key_bytes))
            + key_bytes + b"\x00" * pad + f32.tobytes()
        )

        if replace:
            self._representations.clear()
        spec["color"] = "attribute"
        spec["attribute"] = {
            "name": attribute if isinstance(attribute, str) else "values",
            "key": key,
            "domain": [float(domain[0]), float(domain[1])],
            "palette": palette,
        }
        self._representations[spec["id"]] = spec
        self._attribute_payloads[key] = payload

        # Send the values (binary) before the representation (JSON) that names them.
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(self._broadcast, payload)
        self._send_representations()
        hook = getattr(self, "_on_attribute_coloring", None)
        if callable(hook):
            try:
                hook({"name": spec["attribute"]["name"], "key": key,
                      "domain": spec["attribute"]["domain"],
                      "palette": palette, "values": values})
            except Exception:
                pass
        return spec["id"]

    def _prune_attributes(self) -> None:
        """Drop attribute payloads no longer referenced by any representation."""
        keys = {
            r["attribute"]["key"]
            for r in self._representations.values()
            if r.get("color") == "attribute" and "attribute" in r
        }
        self._attribute_payloads = {k: v for k, v in self._attribute_payloads.items() if k in keys}

    def highlight(self, atoms: Any) -> Selection:
        """Show the selection overlay on the given atoms (:class:`Selection` or coercible)."""
        sel = self._as_selection(atoms)
        self._last_highlight_indices = sel.indices
        self._send_control({"type": "highlight", "atoms": _encode_index_set(sel.indices)})
        return sel

    def focus(self, atoms: Any, *, distance: Optional[float] = None,
              frame: bool = False) -> Selection:
        """Aim the viewer camera at the given atoms (:class:`Selection` or coercible).

        A bare ``focus`` aims and dollies to fit the selection's bounding
        sphere (Mol*'s own focus — the subject fills a sensible share of the
        frame). ``distance`` instead dollies the eye to exactly that many
        Angstroms from the selection, and ``frame`` dollies so the bounding
        sphere fills the viewport. All three keep the current orientation —
        a dolly, not an orbit.
        """
        frame = _strict_bool(frame, "focus frame")
        sel = self._as_selection(atoms)
        message: dict = {"type": "focus", "atoms": _encode_index_set(sel.indices)}
        if distance is not None:
            distance = _normalized_finite(distance, "focus distance")
            if distance <= 0:
                raise ValueError(f"focus distance must be positive, got {distance!r}")
            message["distance"] = distance
        elif frame:
            message["frame"] = True
        self._send_control(message)
        return sel

    def orient_camera(self, target: Any, up: Any, direction: Any, radius: float,
                      extents: Any = None, clip: bool = True) -> None:
        """Aim the camera at ``target`` with an explicit orientation. ``up`` is
        screen-up, ``direction`` is the view axis (eye -> target), ``radius`` frames
        the view. ``extents`` (rx, ry, rz half-extents along screen-right/up/the view
        axis) lets the viewer fill the frame with the selection and clip a slab that
        just contains it -- the camera math needs the viewer's own fov and aspect, so
        the numbers travel and the trigonometry stays client-side. Thread-safe.
        Used to show a residue N->C left-to-right, side chain up.
        """
        def vec3(value, name):
            try:
                out = [float(c) for c in value]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"orient_camera: {name} is not a numeric 3-vector "
                    f"({exc})") from exc
            if len(out) != 3:
                raise ValueError(
                    f"orient_camera: {name} must be a 3-vector, got {value!r}")
            return out

        clip = _strict_bool(clip, "orient-camera clip")
        if isinstance(radius, bool):
            raise ValueError("orient_camera: radius must be a positive number")
        radius = _normalized_finite(radius, "orient-camera radius")
        t, u, d = vec3(target, "target"), vec3(up, "up"), vec3(direction, "direction")
        numbers = t + u + d + [radius]
        ext = vec3(extents, "extents") if extents is not None else None
        if ext is not None:
            numbers += ext
        # A non-finite component would serialize as bare NaN/Infinity — invalid
        # JSON the page drops silently — or worse, poison the camera outright.
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError("orient_camera received a non-finite camera parameter")
        # Degenerate frames must fail HERE, not as a silent drop in the page:
        # a zero axis or a zero up vector leaves nothing to build the view
        # from (the viewer checks the same things and refuses quietly).
        if math.sqrt(sum(c * c for c in u)) < 1e-9:
            raise ValueError("orient_camera: up is the zero vector")
        d_n = math.sqrt(sum(c * c for c in d))
        if d_n < 1e-9:
            raise ValueError("orient_camera: direction is the zero vector")
        u_n = math.sqrt(sum(c * c for c in u))
        cross = (d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2],
                 d[0] * u[1] - d[1] * u[0])
        if math.sqrt(sum(c * c for c in cross)) < 1e-9 * d_n * u_n:
            raise ValueError("orient_camera: up is parallel to direction")
        if float(radius) <= 0:
            raise ValueError("orient_camera: radius must be positive")
        if ext is not None and any(e < 0 for e in ext):
            raise ValueError("orient_camera: extents must be non-negative")
        message = {
            "type": "orient",
            "target": numbers[0:3],
            "up": numbers[3:6],
            "direction": numbers[6:9],
            "radius": numbers[9],
        }
        if ext is not None:
            message["extents"] = ext
        if not clip:
            message["clip"] = False  # frame and orient, but leave the scene unclipped
        self._send_control(message)

    def clear_selection(self) -> None:
        """Clear any highlighted selection in the viewer. Thread-safe."""
        self._last_highlight_indices = []
        self._send_control({"type": "highlight", "atoms": _encode_index_set([])})

    def _next_req(self) -> int:
        with self._pending_lock:
            self._req_counter += 1
            return self._req_counter

    # -- click interaction (scene -> python) -----------------------------

    _MEASURE_ARITY = {"distance": 2, "angle": 3, "dihedral": 4, "label": 1}

    def enable_mouse_selection(self, on_change: Optional[Callable[[Selection], None]] = None) -> None:
        """Select mode: let the user pick atoms by clicking (shift-click adds/removes).

        This is the primary mode — the picked set is reported back to Python: read
        the :attr:`mouse_selection` property, register ``on_change`` (or
        :meth:`on_selection`) for a callback, or block with
        :meth:`wait_for_selection`. Thread-safe.
        """
        if on_change is not None:
            self.on_selection(on_change)
        self._set_click_mode("select")

    def enable_measure_mode(
        self, kind: str, on_measure: Optional[Callable[["Primitive"], None]] = None
    ) -> None:
        """Measure mode: let the user click atoms to draw a measurement.

        A distinct mode from :meth:`enable_mouse_selection`. ``kind`` is
        ``"distance"`` (2 clicks), ``"angle"`` (3), ``"dihedral"`` (4), or
        ``"label"`` (1). Each completed set is drawn as a primitive that tracks the
        atoms; ``on_measure`` (or :meth:`on_measurement`) is called with the
        resulting :class:`Primitive`. Thread-safe.
        """
        if kind not in self._MEASURE_ARITY:
            raise ValueError(f"unknown measure kind {kind!r}; use one of {list(self._MEASURE_ARITY)}")
        if on_measure is not None:
            self.on_measurement(on_measure)
        self._set_click_mode(kind)

    def disable_mouse_selection(self) -> None:
        """Turn off any click interaction (select or measure mode). Thread-safe."""
        self._set_click_mode("off")

    def _set_click_mode(self, mode: str) -> None:
        self._click_mode = mode
        self._send_control({"type": "click-mode", "mode": mode})

    def on_selection(self, handler: Callable[[Selection], None]) -> None:
        """Register a callback invoked with a :class:`Selection` when the mouse selection changes."""
        self._selection_handlers.append(
            _validated_callback(handler, "selection"))

    def on_measurement(self, handler: Callable[["Primitive"], None]) -> None:
        """Register a callback invoked with a :class:`Primitive` when the user draws a measurement."""
        self._measure_handlers.append(
            _validated_callback(handler, "measurement"))

    @property
    def mouse_selection(self) -> Selection:
        """The current mouse selection — the atoms the user has clicked in the viewer."""
        return self._make_selection(self._mouse_selection_indices)

    def wait_for_selection(self, timeout: Optional[float] = None) -> Optional[Selection]:
        """Block until the mouse selection next changes, then return it.

        Returns the new :class:`Selection`, or ``None`` if ``timeout`` elapses first.
        """
        if timeout is not None:
            timeout = _normalized_request_timeout(timeout, "selection wait timeout")
        self._selection_changed.clear()
        if self._selection_changed.wait(timeout):
            return self.mouse_selection
        return None

    # -- internals -------------------------------------------------------

    def _send_loop(self) -> Optional[asyncio.AbstractEventLoop]:
        """The serving loop, or None while the session simply has no server yet.

        Raises for a *stopped* session: its loop is gone for good, so a send
        would be silently dropped while the caller is told the verb ran.
        """
        if self._stopped:
            raise RuntimeError(
                "this LiveSession is stopped — its model was removed "
                "(or the app is closing) and it no longer feeds a viewer")
        return self._loop

    def _send_control(self, message: dict) -> None:
        """Broadcast a JSON control message to all clients (thread-safe)."""
        loop = self._send_loop()
        if loop is not None:
            loop.call_soon_threadsafe(
                self._broadcast_text, json.dumps(message, allow_nan=False))

    def _next_primitive_id(self, kind: str) -> str:
        with self._lock:
            self._primitive_counter += 1
            return f"{kind}-{self._primitive_counter}"

    def _validate_representation_id(self, id: Optional[str]) -> None:
        if id is not None:
            if not isinstance(id, str) or not id:
                raise ValueError(
                    f"representation id must be a non-empty string, got {id!r}")
            if id in self._representations:
                raise ValueError(f"representation id {id!r} is already in use")

    def _next_representation_id(self) -> str:
        with self._lock:
            self._representation_counter += 1
            candidate = f"repr-{self._representation_counter}"
            while candidate in self._representations:
                self._representation_counter += 1
                candidate = f"repr-{self._representation_counter}"
            return candidate

    @staticmethod
    def _normalize_repr_type(type: str) -> str:
        """Validate an MVS representation type and map it to Mol*'s internal name."""
        mvs = _REPR_ALIASES.get(type, type)
        if mvs not in _STRUCTURE_REPR_TYPES:
            raise ValueError(
                f"unknown representation type {type!r}; use one of "
                f"{sorted(_STRUCTURE_REPR_TYPES)} (or aliases 'sphere', 'ribbon')"
            )
        return _MVS_TO_MOLSTAR_REPR[mvs]

    def _make_repr_spec(self, type, color, color_value, carbon_color, on, opacity, params, id) -> dict:
        spec: dict = {"type": self._normalize_repr_type(type)}
        if color is not None and not isinstance(color, str):
            raise ValueError(f"representation color must be a string, got {color!r}")
        # Color: a uniform SVG name / hex (MVS ColorT), else a Mol* color theme.
        if carbon_color is not None:
            # Element theme, but carbon is this one color (O/N/S keep their standard hues).
            spec["color"], spec["carbonColor"] = (
                "element-symbol",
                _normalized_wire_color(carbon_color, "carbon color"))
        elif color_value is not None:
            spec["color"], spec["colorValue"] = (
                "uniform", _normalized_wire_color(color_value, "representation color"))
        elif color is not None and (color.startswith("#") or color in _SVG_COLOR_NAMES):
            spec["color"], spec["colorValue"] = (
                "uniform", _normalized_wire_color(color, "representation color"))
        elif color is not None:
            spec["color"] = color  # a Mol* color theme, e.g. 'element-symbol'
        on_indices: Optional[List[int]] = None
        if on is not None:
            on_indices = [int(i) for i in self._as_selection(on).indices]
            spec["on"] = _encode_index_set(on_indices)
        if spec["type"] == "cartoon" and not self._selection_has_polymer(on_indices):
            warnings.warn(
                "a 'cartoon' representation traces only polymer chains and this "
                + ("model has none" if on is None else "selection covers none")
                + " — the representation will draw no geometry",
                stacklevel=3)
        if opacity is not None:
            spec["opacity"] = _normalized_opacity(opacity, "representation opacity")
        if params:
            spec["params"] = _finite_json(params, "representation params")
            _safe_control_json(spec["params"], "representation params")
        spec["id"] = id if id is not None else self._next_representation_id()
        return spec

    def _send_representations(self) -> None:
        self._prune_attributes()  # drop payloads no representation references anymore
        self._send_control({"type": "representations", "reprs": list(self._representations.values())})
        # A rebuilt representation starts from spec params — the clip that patched
        # the old nodes is gone with them. Re-asserting the standing clips keeps
        # "clip is scene state" true across set/add/remove/color_by however the
        # frontend built the new nodes. Volume-ref clips re-apply harmlessly.
        for clip in self._clips.values():
            self._send_control(clip)

    def _polymer_atom_mask(self) -> np.ndarray:
        """Atoms a polymer-grained representation can trace, per ``model_is_polymer``.

        Model-less sessions (from_sites) and models where the residue-class
        table is missing fall back to the model-level ``polymer`` flag broadcast
        over all atoms — conservative, i.e. it won't warn about an empty draw it
        can't disprove."""
        mask = getattr(self._data, "_polymer_atom_mask_cache", None)
        if mask is None:
            if not self._data.polymer:
                mask = np.zeros(self._n_atoms, dtype=bool)
            elif self._data.model is not None:
                from .cctbx_io import model_polymer_atom_mask
                mask = model_polymer_atom_mask(self._data.model, self._n_atoms)
            else:
                mask = np.ones(self._n_atoms, dtype=bool)
            self._data._polymer_atom_mask_cache = mask
        return mask

    def _selection_has_polymer(self, indices: Optional[List[int]]) -> bool:
        mask = self._polymer_atom_mask()
        if indices is None:
            return bool(mask.any())
        if not indices:
            return False
        return bool(mask[np.asarray(indices, dtype=np.int64)].any())

    def _as_selection(self, spec: Any) -> Selection:
        """Coerce a Selection / index / indices / mask to a Selection.

        Selection strings are deliberately not accepted here: prose is resolved
        only at ``select_by(selection=...)`` / ``app.select_by_expression(...)``,
        so the grammar on the viewing API is unambiguously cctbx's and only
        integer index sets ever reach the wire.
        """
        if isinstance(spec, Selection):
            return spec
        if isinstance(spec, str):
            raise TypeError(
                "selection prose goes through select_by(selection=...) — "
                "specs here are a Selection, indices, or a mask"
            )
        if isinstance(spec, bool):  # bool is an int subclass; reject to avoid surprises
            raise TypeError("bool is not a valid atom specifier")
        if isinstance(spec, (int, np.integer)):
            return self.select_by(indices=[int(spec)])
        arr = np.asarray(spec)
        if arr.dtype == bool:
            return self.select_by(mask=arr)
        try:
            idx = list(arr.reshape(-1))
        except (TypeError, ValueError):
            raise TypeError(f"cannot interpret {spec!r} as atom(s)") from None
        return self.select_by(indices=idx)

    def _add_primitive(self, kind: str, specs: List[Any], options: dict, primitive_id: Optional[str]) -> Primitive:
        if primitive_id is not None:
            if not isinstance(primitive_id, str) or not primitive_id:
                raise ValueError(
                    f"primitive id must be a non-empty string, got {primitive_id!r}")
            if primitive_id in self._primitives:
                raise ValueError(f"primitive id {primitive_id!r} is already in use")
        selections = [self._as_selection(s) for s in specs]
        groups = [s.indices for s in selections]
        for group in groups:
            if not group:
                raise ValueError(f"each {kind} vertex needs at least one atom")
        options = _finite_json(dict(options), f"{kind} options")
        pid = primitive_id if primitive_id is not None else self._next_primitive_id(kind)
        message = {
            "type": "primitive",
            "action": "add",
            "kind": kind,
            "id": pid,
            "groups": groups,
            "options": options,
        }
        self._primitives[pid] = message
        self._send_control(message)
        return Primitive(
            id=pid,
            kind=kind,
            value=self._measure(kind, groups),
            selections=selections,
            text=options.get("text"),
        )

    def _on_measure(self, event: dict) -> None:
        """Draw a primitive the user built by clicking atoms, and fire callbacks."""
        kind = event.get("kind")
        arity = self._MEASURE_ARITY.get(kind)
        raw = event.get("atoms")
        if arity is None or not isinstance(raw, list) or len(raw) != arity:
            return  # ignore malformed / incomplete requests
        try:
            atoms = [_wire_atom_index(i, self._n_atoms, "measure atom") for i in raw]
        except ValueError:
            return
        options = self._default_measure_options(kind, atoms)
        try:
            primitive = self._add_primitive(kind, atoms, options, None)
        except Exception:  # pragma: no cover - defensive
            return
        for handler in self._measure_handlers:
            try:
                handler(primitive)
            except Exception:  # pragma: no cover - user callback errors
                pass

    def _default_measure_options(self, kind: str, atoms: List[int]) -> dict:
        if kind == "label":
            arr, i = self._data.arrays, atoms[0]
            return {"text": f"{arr.name[i]}{int(arr.resseq[i])}"}
        options: dict = {"label": True}
        if kind in ("angle", "dihedral"):
            options["opacity"] = 0.35
        return options

    def _current_coords(self) -> np.ndarray:
        """The most recent coordinates (last streamed frame, else the topology's)."""
        if self._last_frame is not None:
            arr = np.frombuffer(self._last_frame[8:], dtype="<f4")
            return arr.reshape(self._n_atoms, 3).astype(float)
        return self._data.coords.astype(float)

    def _measure(self, kind: str, groups: List[List[int]]) -> Optional[float]:
        if kind == "label":
            return None
        coords = self._current_coords()
        pts = [coords[group].mean(axis=0) for group in groups]
        if kind == "distance":
            return float(np.linalg.norm(pts[1] - pts[0]))
        if kind == "angle":
            return _angle_deg(pts[0], pts[1], pts[2])
        if kind == "dihedral":
            return _dihedral_deg(pts[0], pts[1], pts[2], pts[3])
        return None

    def _run(self) -> None:
        try:
            import websockets  # noqa: F401
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "LiveSession needs the 'websockets' package. Install pxviewer[live]."
            ) from exc

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
            loop.run_forever()
        except Exception as exc:
            self._start_error = exc
            self._started_or_error.set()
        finally:
            loop.run_until_complete(self._shutdown())
            loop.close()

    async def _serve(self) -> None:
        import websockets

        self._server = await websockets.serve(
            self._handler, self.host, self.port, process_request=self._process_request,
            # Screenshots come back this way and are genuinely large — a 1640x1280 PNG
            # is ~700 kB before base64 adds a third. The default 1 MiB cap does not just
            # drop an oversized message, it closes the connection (1009), so one picture
            # would take the whole live session down with it.
            max_size=_MAX_MESSAGE_BYTES,
        )
        # Resolve the actual bound port (matters when port=0 was requested).
        for sock in self._server.sockets or []:
            self.port = sock.getsockname()[1]
            break
        self._ready.set()
        self._started_or_error.set()

    async def _shutdown(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        # Cancel what is still in flight. Broadcasts are fire-and-forget tasks
        # (_safe_send / _safe_send_text), and when the app closes, the embedded page
        # goes away without a clean WebSocket close -- so a queued send can be parked on
        # ``websocket.send`` forever, waiting on a write that will never drain. Left
        # alone, ``loop.close()`` destroys each one and asyncio prints "Task was
        # destroyed but it is pending!" per message queued at exit. Canceling first
        # lets them unwind; the gather waits for that and swallows the CancelledErrors.
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    def _process_request(self, connection: Any, request: Any) -> Any:
        """Answer plain HTTP requests with a helpful page instead of failing the
        handshake (which otherwise logs a traceback for every stray browser hit)."""
        upgrade = request.headers.get("Upgrade", "") or ""
        if "websocket" in upgrade.lower():
            return None  # genuine WebSocket handshake — let it proceed
        body = (
            "pxviewer live WebSocket endpoint\n\n"
            "This address speaks the WebSocket protocol, not HTTP web pages, so it\n"
            "cannot be opened directly in a browser. Open the pxviewer frontend page\n"
            "instead and pass this address to it as ?ws=... (the demo command prints\n"
            "a ready-to-click http:// URL that does this for you).\n"
        )
        return connection.respond(HTTPStatus.UPGRADE_REQUIRED, body)

    async def _handler(self, websocket: Any) -> None:
        self._send_locks[websocket] = asyncio.Lock()
        self._clients.add(websocket)
        try:
            await self._locked_send(websocket, struct.pack("<I", _TAG_TOPOLOGY) + self._topology)
            if self._last_frame is not None:
                await self._locked_send(websocket, self._last_frame)
            if not self._structure_visible:
                # A model hidden before this client connected: hide it again (render skip).
                await self._locked_send(
                    websocket, json.dumps({"type": "structure_visible", "value": False}))
            if self._last_highlight_indices:
                # Bring a late-joining viewer up to the current highlight.
                await self._locked_send(
                    websocket,
                    json.dumps({"type": "highlight", "atoms": _encode_index_set(self._last_highlight_indices)}),
                )
            for message in list(self._primitives.values()):
                # Bring a late-joining viewer up to the active drawing primitives.
                await self._locked_send(websocket, json.dumps(message))
            # Attribute values (binary) must precede the representations that
            # reference them by key, so the client has them when it colors.
            for payload in self._attribute_payloads.values():
                await self._locked_send(websocket, payload)
            if self._representations:
                await self._locked_send(
                    websocket, json.dumps({"type": "representations", "reprs": list(self._representations.values())})
                )
            if self._interactions_contacts:
                await self._locked_send(
                    websocket,
                    json.dumps({"type": "interactions", "action": "set", "contacts": self._interactions_contacts}),
                )
            if self._volume_scroll_target is not None:
                await self._locked_send(
                    websocket,
                    json.dumps({"type": "volume_scroll_target", "ref": self._volume_scroll_target}),
                )
            for clip in list(self._clips.values()):
                await self._locked_send(websocket, json.dumps(clip))
            # Only the hidden ones: visible is the scene's default, so replaying it is noise.
            for ref, shown in list(self._volume_visibility.items()):
                if not shown:
                    await self._locked_send(websocket, json.dumps(
                        {"type": "volume_visible", "ref": ref, "value": False}))
            # A detached negative level is composed into the scene, but the viewer keeps
            # its own copy to serve wheel-driven level changes -- so it has to be told.
            for ref, level in list(self._volume_negative_iso.items()):
                msg = {"type": "volume_negative_iso", "ref": ref}
                if isinstance(level, dict):
                    msg.update(level)
                else:
                    msg["value"] = level
                await self._locked_send(websocket, json.dumps(msg))
            for ref, level in list(self._volume_iso.items()):
                msg = {"type": "volume_iso", "ref": ref}
                if isinstance(level, dict):
                    msg.update(level)
                else:
                    msg["value"] = level
                await self._locked_send(websocket, json.dumps(msg))
            for ref, style in list(self._volume_style.items()):
                await self._locked_send(websocket, json.dumps(
                    {"type": "volume_style", "ref": ref, "style": style}))
            for ref, color in list(self._volume_color.items()):
                await self._locked_send(websocket, json.dumps(
                    {"type": "volume_color", "ref": ref, "color": color}))
            for ref, opacity in list(self._volume_opacity.items()):
                await self._locked_send(websocket, json.dumps(
                    {"type": "volume_opacity", "ref": ref, "opacity": opacity}))
            for ref, position in list(self._volume_position.items()):
                await self._locked_send(websocket, json.dumps(
                    {"type": "volume_position", "ref": ref, "position": position}))
            for ref, color in list(self._volume_negative_color.items()):
                await self._locked_send(websocket, json.dumps(
                    {"type": "volume_negative_color", "ref": ref, "color": color}))
            for ref, opacity in list(self._volume_negative_opacity.items()):
                await self._locked_send(websocket, json.dumps(
                    {"type": "volume_negative_opacity", "ref": ref, "opacity": opacity}))
            for ref, style in list(self._volume_negative_style.items()):
                await self._locked_send(websocket, json.dumps(
                    {"type": "volume_negative_style", "ref": ref, "style": style}))
            for ref, hidden in list(self._volume_negative_hidden.items()):
                if hidden:
                    await self._locked_send(websocket, json.dumps(
                        {"type": "volume_negative_visible", "ref": ref, "value": False}))
            if self._clashes:
                await self._locked_send(
                    websocket, json.dumps({"type": "clashes", "action": "set", "pairs": self._clashes})
                )
            if self._nonbonded:
                await self._locked_send(
                    websocket, json.dumps({"type": "nonbonded", "action": "set",
                                           "pairs": self._nonbonded})
                )
            for payload in self._probe_dots_payloads.values():
                await self._locked_send(websocket, payload)
            if self._last_map_box is not None:
                if getattr(self, "_map_box_style", None):
                    # Style first, so the window builds in the right colors.
                    await self._locked_send(websocket, self._map_box_style)
                await self._locked_send(websocket, self._last_map_box)
            if self._localres_downsample is not None:
                # Before the payload: the factor must be in place when the grids build.
                await self._locked_send(websocket, json.dumps(
                    {"type": "localres", "action": "downsample",
                     "value": self._localres_downsample}))
            if self._localres_visible is False:
                # Hidden is worth replaying; shown is the default.
                await self._locked_send(websocket, json.dumps(
                    {"type": "localres", "action": "visible", "value": False}))
            if self._last_localres is not None:
                await self._locked_send(websocket, self._last_localres)
            if self._last_hotspot_volume is not None:
                # Anchors first: they are the scale the grid is painted on, so sending them
                # after the grid would show the wrong colors for a frame.
                if self._hotspot_anchors is not None:
                    await self._locked_send(websocket, json.dumps(
                        {"type": "hotspot_anchors", **self._hotspot_anchors}))
                await self._locked_send(websocket, self._last_hotspot_volume)
                if self._hotspot_knee is not None:  # keep a slider-adjusted knee across reloads
                    await self._locked_send(websocket, json.dumps(
                        {"type": "hotspot_opacity", "knee": self._hotspot_knee}))
            if self._click_mode != "off":
                await self._locked_send(websocket, json.dumps({"type": "click-mode", "mode": self._click_mode}))
            if self._tug_mode:
                await self._locked_send(
                    websocket, json.dumps({"type": "tug-mode", "enabled": True}))
            if self._focus_surroundings:
                await self._locked_send(websocket, json.dumps(
                    {"type": "focus-surroundings", "enabled": True}))
            if self._last_camera_state is not None:
                # Give the reconnecting page its framing back — otherwise a
                # viewport reload opens at a scene-wide refit. The client delays
                # the restore until the scene has geometry, so the auto-fit can't
                # stomp it.
                await self._locked_send(websocket, json.dumps(
                    {"type": "camera-set", "state": self._last_camera_state}))
            # Commands broadcast while nobody was attached land last: they are
            # newer intent than the stored-state replay above.
            for message in self._outbox:
                await self._locked_send(websocket, message)
            self._outbox.clear()
            # A client is attached again — the reload (if any) is behind us, so
            # sends go to the wire rather than queueing behind nothing.
            self._awaiting_reload = 0.0
            async for message in websocket:
                if isinstance(message, (bytes, bytearray)):
                    continue
                self._on_message(message)
        except Exception:  # pragma: no cover - client disconnects are routine
            pass
        finally:
            self._clients.discard(websocket)
            self._send_locks.pop(websocket, None)
            if not self._clients:
                # A reload reconnects: ready must mean THIS client's build, so a
                # wait_for_client caller can hold a command until it lands.
                self._client_ready.clear()
                # The dying page is gone; sends from here queue on the empty
                # client set until the new page attaches, not on the flag.
                self._awaiting_reload = 0.0

    def _on_message(self, message: str) -> None:
        try:
            event = json.loads(message)
        except (ValueError, TypeError):
            return
        if not isinstance(event, Mapping):
            return
        etype = event.get("type")
        if not isinstance(etype, str):
            return
        if etype == "ready":
            self._client_ready.set()
            if self._once_on_ready:
                # "ready" is this client's post-build ack; a reply lands after
                # its auto-frame and after the pending-control flush it runs on
                # send, so an armed camera restore is the last word.
                for armed in self._once_on_ready:
                    self._send_control(armed)
                self._once_on_ready.clear()
        elif etype == "pick":
            empty = event.get("empty")
            shift = event.get("shift", False)
            if not isinstance(empty, bool) or not isinstance(shift, bool):
                return
            info = None if empty else event.get("atom")
            if not empty and not isinstance(info, Mapping):
                return
            if info is not None:
                if not isinstance(info, Mapping):
                    return
                info = dict(info)
                try:
                    info["index"] = _wire_atom_index(
                        info.get("index"), self._n_atoms, "picked atom index")
                    for key in ("id", "resseq"):
                        if isinstance(info.get(key), bool):
                            raise ValueError
                        info[key] = operator.index(info[key])
                    for key in ("name", "resname", "chain", "altloc", "repr"):
                        if not isinstance(info.get(key), str):
                            raise ValueError
                    info = _finite_json(info, "pick atom")
                except (TypeError, ValueError):
                    return
                # The click's shift modifier rides along with the atom: a handler that
                # grows/shrinks a selection needs to know how the click was made.
                info["shift"] = shift
            for handler in self._pick_handlers:
                try:
                    handler(info)
                except Exception:  # pragma: no cover - user callback errors
                    pass
        elif etype == "mouse-selection":
            raw = event.get("indices")
            if not isinstance(raw, list):
                return
            try:
                ordered = [_wire_atom_index(i, self._n_atoms, "mouse-selection index")
                           for i in raw]
            except ValueError:
                return
            indices = sorted(set(ordered))
            self._mouse_selection_indices = indices
            selection = self._make_selection(indices)
            # Vertex order is semantic for angle/dihedral measures and edits —
            # keep the click order alongside the sorted set so appcode that
            # needs sequence (measure_selection, add_edit_from_selection) has it.
            selection.order = list(dict.fromkeys(ordered))
            self._selection_changed.set()
            for handler in self._selection_handlers:
                try:
                    handler(selection)
                except Exception:  # pragma: no cover - user callback errors
                    pass
        elif etype == "measure":
            self._on_measure(event)
        elif etype == "tug":
            action = event.get("action")
            if action in ("arm", "miss"):
                # arm: refine-drag mode enabled, no atom yet — the app clears the way
                # (e.g. stops a running minimization) before the first grab.
                # miss: a grab in tug mode found no atom under the pointer — pure
                # diagnostics, so a session where grabs keep dying names itself.
                for handler in self._tug_handlers:
                    try:
                        handler(action, -1, None)
                    except Exception:  # pragma: no cover - user callback errors
                        pass
            elif action in ("begin", "move", "end"):
                try:
                    atom = _wire_atom_index(
                        event.get("atom"), self._n_atoms, "tug atom")
                    target = (_finite_vec3(event.get("target"), "tug target")
                              if action == "move" else None)
                except ValueError:
                    return
                for handler in self._tug_handlers:
                    try:
                        handler(action, atom, target)
                    except Exception:  # pragma: no cover - user callback errors
                        pass
        elif etype == "marker":
            atom = event.get("atom")
            try:
                pos = _finite_vec3(event.get("position"), "marker position")
            except ValueError:
                return
            if atom is None:
                idx = None
            elif (isinstance(atom, int) and not isinstance(atom, bool)
                    and 0 <= atom < self._n_atoms):
                idx = atom
            else:
                return
            for handler in self._marker_handlers:
                try:
                    handler(pos, idx)
                except Exception:  # pragma: no cover - user callback errors
                    pass
        elif etype == "marker-move":
            mid = event.get("id")
            try:
                pos = _finite_vec3(event.get("position"), "marker position")
            except ValueError:
                return
            final = event.get("final")
            if (not isinstance(mid, str) or not mid
                    or not isinstance(final, bool)):
                return
            for handler in self._marker_move_handlers:
                try:
                    handler(mid, pos, final)
                except Exception:  # pragma: no cover - user callback errors
                    pass
        elif etype == "volume-iso-changed":
            ref, value = event.get("ref"), event.get("value")
            if not isinstance(ref, str) or not ref or isinstance(value, bool):
                return
            try:
                value = _normalized_finite(value, "volume iso")
            except ValueError:
                return
            for handler in self._volume_iso_handlers:
                try:
                    handler(ref, value)
                except Exception:  # pragma: no cover - user callback errors
                    pass
        elif etype == "localres-shown":
            for handler in self._localres_shown_handlers:
                try:
                    handler()
                except Exception:  # pragma: no cover - user callback errors
                    pass
        elif etype == "pong":
            try:
                req_id = _wire_req_id(event.get("reqId"))
                if isinstance(event.get("pending"), bool):
                    raise ValueError
                pending = operator.index(event.get("pending"))
                busy_ms = _normalized_finite(event.get("busyMs"), "pong busy time")
                if busy_ms < 0:
                    raise ValueError
                busy = event.get("busy")
                viewer = event.get("viewer")
                if pending < 0 or (busy is not None and not isinstance(busy, str)) \
                        or not isinstance(viewer, bool):
                    raise ValueError
            except (TypeError, ValueError):
                return
            with self._pending_lock:
                slot = self._pending.get(req_id)
            if slot is not None:
                slot["state"] = {"pending": pending, "busy": busy,
                                 "busyMs": busy_ms, "viewer": viewer}
                slot["event"].set()
        elif etype == "chain-stall":
            # The page is alive but one state-tree update has held the apply chain
            # past the warning threshold — everything else (screenshots included) is
            # queued behind it. Surface the culprit, don't just look dead.
            label = event.get("label")
            try:
                ms = _normalized_finite(event.get("ms"), "chain stall time")
                if ms < 0 or not isinstance(label, str):
                    raise ValueError
            except ValueError:
                return
            stall = {"ms": ms, "label": label}
            self._last_chain_stall = stall
            for handler in self._stall_handlers:
                try:
                    handler(stall)
                except Exception:  # pragma: no cover - user callback errors
                    pass
        elif etype == "camera-state-result":
            try:
                req_id = _wire_req_id(event.get("reqId"))
                state = event.get("state")
                if state is not None:
                    if not isinstance(state, Mapping):
                        raise ValueError
                    state = _finite_json(dict(state), "camera state")
            except ValueError:
                return
            with self._pending_lock:
                slot = self._pending.get(req_id)
            if slot is not None:
                slot["state"] = state
                slot["event"].set()
        elif etype == "camera-report":
            # The page's running camera, volunteered on state change (debounced
            # client-side). Stored so a reconnected/reloaded client gets its
            # framing back as a camera-set — the viewport reload is a new page
            # with no memory of where the old one was looking. A report with a
            # ~zero slab is the *never-fitted* camera, not a view — storing it
            # replays a blank frame over whatever the reload was for (a
            # volume-only load's first page reports exactly this before its
            # isosurface exists).
            state = event.get("state")
            if not isinstance(state, Mapping):
                return
            try:
                state = _finite_json(dict(state), "camera report")
                for key in ("target", "position", "up"):
                    _finite_vec3(state.get(key), f"camera report {key}")
                radius = _normalized_finite(
                    state.get("radius"), "camera report radius")
                fov = _normalized_finite(
                    state.get("fov"), "camera report field of view")
                if radius <= 0.05 or not 0 < fov < 180:
                    return
            except ValueError:
                return
            self._last_camera_state = state
        elif etype == "screenshot-result":
            try:
                req_id = _wire_req_id(event.get("reqId"))
                uri = event.get("dataUri")
                error = event.get("error")
                if (uri is not None and not isinstance(uri, str)) or (
                        error is not None and not isinstance(error, str)):
                    raise ValueError
            except ValueError:
                return
            with self._pending_lock:
                slot = self._pending.get(req_id)
            if slot is not None:
                slot["uri"] = uri
                slot["error"] = error
                slot["event"].set()
        elif etype == "background-result":
            try:
                req_id = _wire_req_id(event.get("reqId"))
                color = event.get("color")
                error = event.get("error")
                if (color is not None and not isinstance(color, str)) or (
                        error is not None and not isinstance(error, str)):
                    raise ValueError
            except ValueError:
                return
            with self._pending_lock:
                slot = self._pending.get(req_id)
            if slot is not None:
                slot["color"] = color
                slot["error"] = error
                slot["event"].set()

    def _broadcast(self, payload: bytes) -> None:
        for websocket in list(self._clients):
            # Fire-and-forget: scheduling the coroutine keeps push() non-blocking.
            asyncio.ensure_future(self._safe_send(websocket, payload))

    def begin_reload(self) -> None:
        """The page this session feeds is about to navigate away (an app-initiated
        viewport reload). The socket stays open on this side until the close
        handshake lands, so a send issued right now would reach a dying page and
        be silently lost — the race behind commands issued in the same breath as
        a box/mask reload being dropped. Sends queue to the outbox instead until
        the old client is actually gone. Thread-safe."""
        self._awaiting_reload = time.monotonic()

    def _broadcast_text(self, message: str) -> None:
        # 15 s covers the close handshake after navigation with room to spare;
        # a still-connected client past that means the reload never happened.
        reloading = self._awaiting_reload and time.monotonic() - self._awaiting_reload < 15
        if not self._clients or reloading:
            # No page attached right now (the navigation gap of a viewport
            # reload, or a dead renderer before reconnect) — or a page on its
            # way out that a send would reach only as it dies. Queue for the
            # next client instead of dropping the command silently. Request/
            # response messages queue too: their waiter is usually still
            # blocked on its timeout, so an answer from the reloaded page is
            # strictly better than a guaranteed miss — and one for a waiter
            # that already expired is ignored.
            self._outbox.append(message)
            return
        for websocket in list(self._clients):
            asyncio.ensure_future(self._safe_send_text(websocket, message))

    async def _locked_send(self, websocket: Any, data: Any) -> None:
        """Send holding the per-connection lock so sends never overlap or reorder."""
        lock = self._send_locks.get(websocket)
        if lock is None:
            await websocket.send(data)
        else:
            async with lock:
                await websocket.send(data)

    async def _safe_send(self, websocket: Any, payload: bytes) -> None:
        try:
            await self._locked_send(websocket, payload)
        except Exception:  # pragma: no cover - drop on closed sockets
            self._clients.discard(websocket)
            self._send_locks.pop(websocket, None)

    async def _safe_send_text(self, websocket: Any, message: str) -> None:
        try:
            await self._locked_send(websocket, message)
        except Exception:  # pragma: no cover - drop on closed sockets
            self._clients.discard(websocket)
            self._send_locks.pop(websocket, None)


def oscillating_frames(
    sites: Any,
    *,
    steps: int = 240,
    amplitude: float = 3.0,
    wavelength: float = 4.0,
) -> Iterable[np.ndarray]:
    """Yield a looping demo trajectory: a traveling sine wave along +y.

    ``sites`` is the base ``(N, 3)`` coordinates. Topology is unchanged; only y is
    displaced per frame. Useful for exercising the live path without a simulation.
    """
    base = np.asarray(sites, dtype="<f4").reshape(-1, 3)
    n = base.shape[0]
    step = 0
    while True:
        phase = 2.0 * np.pi * (step / steps)
        offsets = amplitude * np.sin(np.arange(n) / wavelength + phase)
        frame = base.copy()
        frame[:, 1] = base[:, 1] + offsets
        yield frame
        step = (step + 1) % steps
