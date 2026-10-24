"""Run cctbx's probe2 (MolProbity all-atom contacts) and extract its dot surface.

probe2 produces a flat list of contact "dots": each has a surface position
(``loc``), a spike tip (``spike``; for an overlap it points into the clash), an
interaction ``type`` (wide/close contact, H-bond, small/bad overlap), and the
``gap`` between atoms. We turn that into drawable dots — a position, a spike tip,
and a MolProbity color — for the viewer to render as a point cloud plus clash
spikes.

probe2 wants explicit hydrogens for a full analysis; when the model has none we
fall back to a heavy-atom run (``ignore_lack_of_explicit_hydrogens``).
"""

from __future__ import annotations

import json
import math
import operator
import struct
from collections.abc import Iterable, Mapping

import numpy as np
from typing import Any, List, Tuple

# MolProbity gap -> RGB (mirrors probe2._color_for_gap); H-bonds get green-tint.
_HBOND_RGB = (0x8C, 0xFF, 0xB4)


def _dot_rgb(dtype: str, gap: float) -> Tuple[int, int, int]:
    if dtype not in _DOT_TYPES:
        raise ValueError(f"probe dot type must be one of {sorted(_DOT_TYPES)}, got {dtype!r}")
    gap = _finite_number(gap, "probe dot gap")
    if dtype == "hb":
        return _HBOND_RGB
    if gap > 0.35:
        return (0x40, 0x40, 0xFF)  # blue (wide contact)
    if gap > 0.25:
        return (0x60, 0xA8, 0xFF)  # sky
    if gap > 0.15:
        return (0x00, 0xD0, 0xB0)  # sea
    if gap > 0.0:
        return (0x30, 0xD0, 0x30)  # green
    if gap > -0.1:
        return (0xD8, 0xD8, 0x60)  # yellowtint
    if gap > -0.2:
        return (0xF5, 0xF5, 0x00)  # yellow
    if gap > -0.3:
        return (0xFF, 0x9A, 0x00)  # orange
    if gap > -0.4:
        return (0xFF, 0x30, 0x30)  # red
    return (0xFF, 0x66, 0xB4)      # hotpink (bad clash)


def _model_has_hydrogens(model: Any) -> bool:
    from .cctbx_io import _require_interface

    hierarchy = _require_interface(
        model.get_hierarchy(), ("atoms",), "model hierarchy")
    atoms = _require_interface(
        hierarchy.atoms(), ("extract_element",), "model atoms")
    elements = atoms.extract_element()
    if isinstance(elements, (str, bytes)) or not isinstance(elements, Iterable):
        raise ValueError("model atoms did not return element symbols")
    if any(not isinstance(e, str) for e in elements):
        raise ValueError("model atoms returned a non-string element symbol")
    return any(e.strip() == "H" for e in elements)


_DOT_TYPES = {"wc", "cc", "hb", "so", "bo"}


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, Mapping)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return number


def _finite_vector(value: Any, label: str) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    try:
        values = list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}") from exc
    if len(values) != 3:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    return tuple(_finite_number(v, label) for v in values)


def _probe_row(row: Any, index: int = 0) -> dict:
    """Return a validated copy of one probe2 ``flat_results`` row."""
    if not isinstance(row, Mapping):
        raise ValueError(f"probe row {index} must be a mapping, got {row!r}")
    missing = {"loc", "spike", "type", "gap"} - row.keys()
    if missing:
        raise ValueError(f"probe row {index} is missing {sorted(missing)}")
    dtype = row["type"]
    if dtype not in _DOT_TYPES:
        raise ValueError(f"probe row {index} has an invalid type: {dtype!r}")
    return {
        **row,
        "loc": _finite_vector(row["loc"], f"probe row {index} location"),
        "spike": _finite_vector(row["spike"], f"probe row {index} spike"),
        "gap": _finite_number(row["gap"], f"probe row {index} gap"),
    }


def _probe_rows(rows: Any) -> List[dict]:
    if isinstance(rows, (str, bytes, Mapping)):
        raise ValueError("probe rows must be a sequence of mappings")
    try:
        rows = list(rows)
    except TypeError as exc:
        raise ValueError("probe rows must be a sequence of mappings") from exc
    return [_probe_row(row, i) for i, row in enumerate(rows)]


def run_probe_dots(model: Any, *, data_manager: Any = None) -> List[dict]:
    """Run probe2 on a cctbx model in memory; return the raw ``flat_results`` dots.

    No disk round-trip: the model goes straight into a DataManager (no PDB write) and
    probe2's JSON is captured from ``run()``'s return value with
    ``output.write_files=False`` (nothing written or read back). ``run_program`` isn't
    used because it discards that return value — probe2's ``get_results`` is commented
    out — so the Program is built and run directly, mirroring how the CLI parser
    assembles the master phil (probe2's scope plus the base output scope).
    """
    from .cctbx_io import _require_interface

    _require_interface(model, ("get_hierarchy",), "model")
    has_hydrogens = _model_has_hydrogens(model)
    if data_manager is not None:
        _require_interface(data_manager, ("add_model",), "data manager")

    import iotbx.phil
    from libtbx.program_template import ProgramTemplate
    from libtbx.utils import null_out
    from mmtbx.programs import probe2

    from .cctbx_io import data_manager as _dm

    dm = _require_interface(_dm(data_manager), ("add_model",), "data manager")
    dm.add_model("model", model)

    master = iotbx.phil.parse(probe2.Program.master_phil_str, process_includes=True)
    master.adopt_scope(iotbx.phil.parse(ProgramTemplate.output_phil_str))
    params = master.extract()
    params.approach = "self"
    params.source_selection = "all"
    params.output.format = "json"
    params.output.write_files = False        # capture the JSON from run()'s return, not a file
    params.output.filename = "probe.json"    # set (never written) so validate() stays quiet
    if not has_hydrogens:
        params.ignore_lack_of_explicit_hydrogens = True

    task = probe2.Program(dm, params, master_phil=master, logger=null_out())
    task.validate()
    result = task.run()
    if not isinstance(result, (tuple, list)) or len(result) != 2 \
            or not isinstance(result[1], str):
        raise ValueError("probe2 returned a malformed result")
    try:
        payload = json.loads(result[1])
        rows = payload.get("flat_results") if isinstance(payload, Mapping) else None
    except (AttributeError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("probe2 returned malformed JSON") from exc
    return _probe_rows(rows)


# probe2 dot types: wc/cc wide+close contact, hb hydrogen bond, so small overlap,
# bo bad overlap. MolProbity "clashes" are the bad overlaps — the dots _dot_rgb
# paints hotpink (gap < -0.4 A, non-hb). probe2's "bo" letter is *not* the same
# set: a site that trips it is surrounded by "so"/"cc" dots equally deep in the
# pink band, so splitting on the letter leaves most of the pink in contacts and
# the Clashes toggle looks dead. Split on the color instead.
_BAD_CLASH_RGB = (0xFF, 0x66, 0xB4)


def _is_clash(row: Any) -> bool:
    """Whether a probe2 ``flat_results`` row is a bad-overlap (pink) dot."""
    row = _probe_row(row)
    return _dot_rgb(row["type"], row["gap"]) == _BAD_CLASH_RGB


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def probe_dots(
    model: Any, *, only_clashes: bool = False, data_manager: Any = None,
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[int, int, int]]]:
    """``[(loc, spike, rgb), ...]`` — drawable dots with MolProbity colors.

    With ``only_clashes`` the result is limited to bad-overlap dots (the MolProbity
    clashes), for drawing a clash-only overlay separate from the full surface.
    """
    only_clashes = _strict_bool(only_clashes, "only_clashes")
    dots = []
    for row in run_probe_dots(model, data_manager=data_manager):
        if only_clashes and not _is_clash(row):
            continue
        dots.append((tuple(row["loc"]), tuple(row["spike"]), _dot_rgb(row["type"], row["gap"])))
    return dots


def split_dots(rows: Any):
    """Split probe2 ``flat_results`` into ``(contacts, clashes)`` drawable dots.

    The two lists are disjoint — clash dots go *only* to ``clashes`` — so the
    two overlays are independently toggleable: if ``contacts`` also carried the
    bad-overlap dots, turning the clash overlay off would leave them drawn and
    the toggle would look dead. Together they still draw the full surface.

    Separate from the probe run so a caller holding cached rows (see
    :class:`pxviewer.analysis.ModelAnalysis`) can draw both overlays without paying for probe
    again — it is by far the most expensive step in the validation stack.
    """
    contacts, clashes = [], []
    for row in _probe_rows(rows):
        dot = (tuple(row["loc"]), tuple(row["spike"]), _dot_rgb(row["type"], row["gap"]))
        (clashes if _is_clash(row) else contacts).append(dot)
    return contacts, clashes


def probe_dots_split(model: Any, *, data_manager: Any = None):
    """Run probe2 once and return ``(contacts, clashes)`` — the non-clash dot
    surface and the bad-overlap dots — so both overlays come from a single run."""
    return split_dots(run_probe_dots(model, data_manager=data_manager))


def encode_dots(dots) -> bytes:
    """Pack dots for the wire: ``[u32 n][per dot: f32 loc xyz, f32 spike xyz, u32 rgb]``."""
    if isinstance(dots, (str, bytes, Mapping)):
        raise ValueError("probe dots must be a sequence of (loc, spike, rgb)")
    try:
        dots = list(dots)
    except TypeError as exc:
        raise ValueError("probe dots must be a sequence of (loc, spike, rgb)") from exc

    def vec(value: Any, label: str) -> list:
        if isinstance(value, (str, bytes, Mapping)):
            raise ValueError(f"{label} must be a 3-vector, got {value!r}")
        try:
            out = list(value)
        except TypeError as exc:
            raise ValueError(f"{label} must be a 3-vector, got {value!r}") from exc
        if len(out) != 3:
            raise ValueError(f"{label} must be a 3-vector, got {value!r}")
        numbers = []
        for coordinate in out:
            if isinstance(coordinate, (bool, np.bool_, str, bytes)):
                raise ValueError(f"{label} must be numeric, got {value!r}")
            try:
                coordinate = float(coordinate)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{label} must be numeric, got {value!r}") from exc
            if not math.isfinite(coordinate):
                raise ValueError(f"{label} must be finite, got {value!r}")
            if abs(coordinate) > float(np.finfo(np.float32).max):
                raise ValueError(f"{label} does not fit a float32 payload")
            numbers.append(coordinate)
        return numbers

    def rgb_vec(value: Any, label: str) -> list:
        if isinstance(value, (str, bytes, Mapping)):
            raise ValueError(f"{label} must be an RGB triple, got {value!r}")
        try:
            raw = list(value)
        except TypeError as exc:
            raise ValueError(f"{label} must be an RGB triple, got {value!r}") from exc
        if len(raw) != 3:
            raise ValueError(f"{label} must be an RGB triple, got {value!r}")
        channels = []
        for channel in raw:
            if isinstance(channel, (bool, np.bool_)):
                raise ValueError(f"{label} must contain integer channels, got {value!r}")
            try:
                channel = operator.index(channel)
            except TypeError as exc:
                raise ValueError(
                    f"{label} must contain integer channels, got {value!r}") from exc
            if not 0 <= channel <= 255:
                raise ValueError(f"{label} has an out-of-range channel: {value!r}")
            channels.append(channel)
        return channels

    parts = [struct.pack("<I", len(dots))]
    for i, dot in enumerate(dots):
        try:
            loc, spike, rgb = dot
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"probe dot {i} must be (loc xyz, spike xyz, rgb), got {dot!r}") from exc
        numbers = vec(loc, f"probe dot {i} location") + vec(
            spike, f"probe dot {i} spike")
        channels = rgb_vec(rgb, f"probe dot {i} color")
        lx, ly, lz, sx, sy, sz = numbers
        r, g, b = channels
        packed_rgb = (r << 16) | (g << 8) | b
        parts.append(struct.pack("<6fI", lx, ly, lz, sx, sy, sz, packed_rgb))
    return b"".join(parts)
