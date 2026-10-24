"""Parse MolProbity kinemage markup into drawable primitives.

The MolProbity validators emit their markup as kinemage text: ``@vectorlist``
(line segments), ``@dotlist`` (points), ``@balllist`` (spheres) and
``@trianglelist`` (filled triangles). We parse that into plain, JSON-serializable
primitives the viewer can render directly.

Kinemage point syntax (one or more points per physical line)::

    {label} <flags> x, y, z       flags: P = pen-up (move / start), L = line-to,
    {label} r=0.322 x, y, z       r= gives a ball radius; coords are comma or space
                                  separated and come AFTER the {label} (labels can
                                  themselves contain numbers).

A primitive is a dict: always ``kind``, ``name`` (the kinemage list's name, so callers
can pick lists out) and ``color`` ([r,g,b]); geometry per kind: ``vectors``->
``segments`` [[p,p],..], ``dots``->``points`` [p,..], ``balls``->``balls``
[[p,radius],..], ``triangles``->``triangles`` [[p,p,p],..]. A list with per-point
colors yields one primitive per color. Two list-level display flags are
carried through when the header sets them: ``alpha`` (a 0..1 opacity,
e.g. CaBLAM's wheels) and ``off`` (a list hidden by default, e.g.
CaBLAM's disfavored fan).
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# Kinemage named colors -> RGB (the palette MolProbity validation markup uses).
_KIN_COLORS = {
    "green": (0x00, 0xFF, 0x00), "gold": (0xFF, 0xD7, 0x00), "magenta": (0xFF, 0x00, 0xFF),
    "sea": (0x00, 0xFF, 0xC0), "lime": (0x80, 0xFF, 0x00), "yellow": (0xFF, 0xFF, 0x00),
    "purple": (0xA0, 0x20, 0xF0), "red": (0xFF, 0x00, 0x00), "white": (0xFF, 0xFF, 0xFF),
    "pink": (0xFF, 0x8C, 0xC0), "hotpink": (0xFF, 0x00, 0x80), "blue": (0x00, 0x00, 0xFF),
    "sky": (0x00, 0xB0, 0xFF), "orange": (0xFF, 0x80, 0x00), "cyan": (0x00, 0xFF, 0xFF),
    "deadblack": (0x00, 0x00, 0x00), "black": (0x00, 0x00, 0x00), "gray": (0x80, 0x80, 0x80),
    "grey": (0x80, 0x80, 0x80), "peach": (0xFF, 0xB0, 0x70), "yellowtint": (0xFF, 0xFF, 0xC0),
    "greentint": (0xA0, 0xFF, 0xA0),
}
_DEFAULT_COLOR = (0xFF, 0xFF, 0xFF)
_DEFAULT_BALL_RADIUS = 0.2

# Pen flags: P starts a new stroke/strip (pen-up move), the rest just continue it.
_FLAGS = {"P", "L", "U", "M", "X"}

_LIST_KINDS = {
    "@vectorlist": "vectors", "@dotlist": "dots",
    "@balllist": "balls", "@trianglelist": "triangles",
}

_COLOR_RE = re.compile(r"color=\s*(\w+)")
_NAME_RE = re.compile(r"^@\w+list\s*\{([^}]*)\}")  # the list's name: @vectorlist {name} …
_OFF_RE = re.compile(r"\boff\b")  # a list hidden by default, e.g. CaBLAM's disfavored fan
_POINT_RE = re.compile(r"\{[^}]*\}([^{]*)")  # capture the text after each {label}


def _parse_point(chunk: str):
    """Parse the text after one ``{label}`` into (flags, xyz, radius, color). xyz is
    None if the chunk has no coordinate triple; color is None unless the point names
    one (a per-point color overrides the list's, e.g. CaBLAM's score-coded wheels)."""
    import math

    flags = set()
    radius = None
    color = None
    coords: List[float] = []
    for tok in chunk.replace(",", " ").split():
        if tok.startswith("r="):
            try:
                radius = float(tok[2:])
            except ValueError as exc:
                raise ValueError(f"kinemage ball radius is not a number: {tok!r}") from exc
            if not math.isfinite(radius) or radius <= 0:
                raise ValueError(f"kinemage ball radius must be positive: {tok!r}")
        elif tok.startswith("width="):
            try:
                width = int(tok.split("=", 1)[1])
            except ValueError as exc:
                raise ValueError(f"kinemage point width must be an integer: {tok!r}") from exc
            if width <= 0:
                raise ValueError(f"kinemage point width must be positive: {tok!r}")
        elif tok in _FLAGS:
            flags.add(tok)
        else:
            try:
                coords.append(float(tok))
            except ValueError:
                if tok.lower() in _KIN_COLORS:
                    color = _KIN_COLORS[tok.lower()]
                else:
                    raise ValueError(
                        f"kinemage point has an unknown token: {tok!r}") from None
    if coords and len(coords) != 3:
        raise ValueError(f"kinemage point needs three coordinates, got {coords!r}")
    if any(not math.isfinite(c) for c in coords):
        raise ValueError(f"kinemage coordinates must be finite, got {coords!r}")
    xyz = tuple(coords) if coords else None
    return flags, xyz, radius, color


def _points_in_line(line: str):
    """Yield (flags, xyz, radius, color) for every ``{label} … x y z`` point."""
    chunks = _POINT_RE.findall(line)
    if not chunks:
        raise ValueError(f"kinemage point line has no labeled point: {line!r}")
    for chunk in chunks:
        flags, xyz, radius, color = _parse_point(chunk)
        if xyz is None:
            raise ValueError(f"kinemage point is missing coordinates: {line!r}")
        yield flags, xyz, radius, color


def _resolve_colors(points, header_color):
    """Give each point its effective color: the list's, overridden by a per-point
    color which then persists for the following points (kinemage's rule)."""
    resolved = []
    current = header_color
    for flags, xyz, radius, color in points:
        if color is not None:
            current = color
        resolved.append((flags, xyz, radius, current))
    return resolved


def _segments(points) -> dict:
    """color -> line segments. P is a pen-up move; others draw from the previous
    point (the segment takes the color of the point it draws to)."""
    segments: dict = {}
    prev = None
    for flags, xyz, _r, color in points:
        if "P" in flags or prev is None:
            prev = xyz
        else:
            segments.setdefault(color, []).append([list(prev), list(xyz)])
            prev = xyz
    return segments


def _triangles(points) -> dict:
    """color -> triangles. P starts a new strip; within a strip each new point makes
    a triangle with the previous two."""
    triangles: dict = {}
    strip: List[tuple] = []
    for flags, xyz, _r, color in points:
        if "P" in flags:
            strip = [xyz]
        else:
            strip.append(xyz)
            if len(strip) >= 3:
                a, b, c = strip[-3], strip[-2], strip[-1]
                triangles.setdefault(color, []).append([list(a), list(b), list(c)])
    return triangles


def parse_kinemage(text: str) -> List[dict]:
    """Parse kinemage ``text`` into a list of drawable primitive dicts."""
    import math

    if not isinstance(text, str):
        raise ValueError(f"kinemage markup must be text, got {text!r}")
    if any((ord(c) < 32 and c not in "\t\n\r") or ord(c) == 127 for c in text):
        raise ValueError("kinemage markup must not contain control characters")
    prims: List[dict] = []
    kind = None
    name = ""
    width: Optional[int] = None
    alpha: Optional[float] = None
    off = False
    color = _DEFAULT_COLOR
    points: List[tuple] = []

    def decorate(prim: dict):
        """Attach the list-level display flags a renderer should honor."""
        if alpha is not None:
            prim["alpha"] = alpha
        if off:
            prim["off"] = True
        return prim

    def flush():
        """Emit one primitive per distinct color in the list just parsed."""
        if kind is None or not points:
            return
        resolved = _resolve_colors(points, color)
        if kind == "dots":
            by: dict = {}
            for _f, xyz, _r, c in resolved:
                by.setdefault(c, []).append(list(xyz))
            for c, pts in by.items():
                prims.append(decorate({"kind": "dots", "name": name, "color": list(c), "points": pts}))
        elif kind == "balls":
            by = {}
            for _f, xyz, r, c in resolved:
                by.setdefault(c, []).append([list(xyz), r if r is not None else _DEFAULT_BALL_RADIUS])
            for c, balls in by.items():
                prims.append(decorate({"kind": "balls", "name": name, "color": list(c), "balls": balls}))
        elif kind == "vectors":
            for c, segs in _segments(resolved).items():
                # width is the kinemage line width when the list gives one, else None
                # ("unspecified") — it is screen-space, so how to draw it is the
                # renderer's call.
                prims.append(decorate({"kind": "vectors", "name": name, "color": list(c),
                                       "width": width, "segments": segs}))
        elif kind == "triangles":
            for c, tris in _triangles(resolved).items():
                prims.append(decorate({"kind": "triangles", "name": name, "color": list(c), "triangles": tris}))

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("@"):
            head = line.split(None, 1)[0]
            if head in _LIST_KINDS:
                flush()
                kind = _LIST_KINDS[head]
                points = []
                m = _COLOR_RE.search(line)
                color = _KIN_COLORS.get(m.group(1).lower(), _DEFAULT_COLOR) if m else _DEFAULT_COLOR
                m = _NAME_RE.match(line)
                name = m.group(1) if m else ""
                width = None
                if "width=" in line:
                    m = re.search(r"width=\s*([^\s]+)", line)
                    if m is None:
                        raise ValueError(f"kinemage width is missing a value: {line!r}")
                    try:
                        width = int(m.group(1))
                    except ValueError as exc:
                        raise ValueError(
                            f"kinemage width must be a positive integer: {m.group(1)!r}"
                        ) from exc
                    if width <= 0:
                        raise ValueError("kinemage width must be positive")
                alpha = None
                if "alpha=" in line:
                    m = re.search(r"alpha=\s*([^\s]+)", line)
                    if m is None:
                        raise ValueError(f"kinemage alpha is missing a value: {line!r}")
                    try:
                        alpha = float(m.group(1))
                    except ValueError as exc:
                        raise ValueError(
                            f"kinemage alpha must be a number in [0, 1]: {m.group(1)!r}"
                        ) from exc
                    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
                        raise ValueError("kinemage alpha must be in [0, 1]")
                off = bool(_OFF_RE.search(line))
            else:  # @subgroup / @group / @master etc. end the current list
                flush()
                kind = None
                points = []
            continue
        if kind is not None:
            points.extend(_points_in_line(line))
    flush()
    return prims
