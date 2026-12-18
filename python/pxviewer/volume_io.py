"""cctbx-native volume I/O — the map counterpart to :mod:`pxviewer.cctbx_io`.

All map reading goes through cctbx (``DataManager`` / ``map_manager``), exactly as
model reading goes through cctbx. We never import ``mrcfile`` ourselves: cctbx
already owns that, and hands the grid over as ``map_data().as_numpy_array()``.

Two things fall out of using cctbx for I/O:

* A **map + model loaded together** arrives as a cctbx ``map_model_manager``, which
  *is* the group — we don't have to guess whether files belong together, cctbx
  tells us. :func:`split_map_model_manager` splits one into a :class:`ModelData`
  and its :class:`VolumeData` maps.
* The numpy grid is a round-trip through flex. That copy is the price of letting
  cctbx do all the I/O, so we take it lazily — metadata and re-writing the map for
  the browser need only the ``map_manager``, never the numpy array.
"""

from __future__ import annotations

import operator
import os
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

from .cctbx_io import (ModelData, _normalized_input_path,
                       _normalized_output_path, _require_interface)

# MVS renders isosurfaces at a *relative* level in sigma units; 1.5σ is a sane
# default for both cryo-EM and crystallographic maps.
DEFAULT_ISO_SIGMA = 1.5

# Opening-contour guess (see VolumeData.suggested_iso): the share of voxels the
# surface may enclose, the histogram subsample cap, and the sigma clamp on the
# derived level.
_ISO_GUESS_FRACTION = 0.95
_ISO_GUESS_SAMPLES = 2_000_000
_ISO_GUESS_MIN_SIGMA = 0.5
_ISO_GUESS_MAX_SIGMA = 10.0


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not np.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _float32(value: Any, label: str) -> float:
    number = _finite_number(value, label)
    if abs(number) > float(np.finfo(np.float32).max):
        raise ValueError(f"{label} does not fit a float32 payload")
    return number


def _has_bool_member(value: Any) -> bool:
    try:
        values = np.asarray(value, dtype=object)
    except Exception:  # pragma: no cover - defensive; numeric parse rejects next
        return isinstance(value, (bool, np.bool_))
    return any(isinstance(v, (bool, np.bool_)) for v in values.flat)


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value


def _map_manager(value: Any, label: str = "map manager") -> Any:
    return _require_interface(
        value, ("map_data", "crystal_symmetry", "unit_cell", "pixel_sizes"), label)


def _model(
    value: Any, label: str = "model", methods: Tuple[str, ...] = ()
) -> Any:
    return _require_interface(
        value,
        ("get_hierarchy", "get_xray_structure", "get_sites_cart", "deep_copy",
         "get_scattering_table") + tuple(methods),
        label)


def _map_model_manager(
    value: Any, label: str = "map-model manager", methods: Tuple[str, ...] = ()
) -> Any:
    return _require_interface(
        value,
        ("model", "map_id_list", "get_map_manager_by_id", "deep_copy")
        + tuple(methods),
        label)


def _map_id_list(mmm: Any, label: str = "map id list") -> list:
    ids = _sequence(mmm.map_id_list(), label)
    return [_nonempty_text(map_id, label) for map_id in ids]


def _map_data(map_manager: Any) -> Any:
    data = _require_interface(
        map_manager.map_data(), ("all", "origin", "as_numpy_array"), "map data")
    dims = _sequence(data.all(), "map grid dimensions")
    if len(dims) != 3:
        raise ValueError("map grid dimensions must have three entries")
    for dim in dims:
        if isinstance(dim, (bool, np.bool_)):
            raise ValueError("map grid dimensions must be positive integers")
        try:
            size = operator.index(dim)
        except TypeError as exc:
            raise ValueError("map grid dimensions must be positive integers") from exc
        if size <= 0:
            raise ValueError("map grid dimensions must be positive integers")
    origin = _sequence(data.origin(), "map grid origin")
    if len(origin) != 3:
        raise ValueError("map grid origin must have three entries")
    for offset in origin:
        value = _finite_number(offset, "map grid origin")
        if not value.is_integer():
            raise ValueError("map grid origin must be integer grid offsets")
    return data


def _grid_array(map_manager: Any) -> np.ndarray:
    data = _map_data(map_manager)
    try:
        raw = np.asarray(data.as_numpy_array())
    except (TypeError, ValueError) as exc:
        raise ValueError("map data must be a finite numeric 3-D grid") from exc
    if raw.ndim != 3 or tuple(raw.shape) != tuple(map(int, data.all())) \
            or raw.dtype == bool or raw.dtype.kind not in "iuf" \
            or not np.isfinite(raw.astype("float64")).all():
        raise ValueError("map data must be a finite numeric 3-D grid")
    return raw


def _unit_cell(map_manager: Any) -> Any:
    symmetry = _require_interface(
        map_manager.crystal_symmetry(), ("unit_cell", "space_group"),
        "map crystal symmetry")
    cell = _require_interface(
        symmetry.unit_cell(),
        ("parameters", "orthogonalization_matrix", "fractionalization_matrix"),
        "map unit cell")
    params = _sequence(cell.parameters(), "unit cell parameters")
    if len(params) != 6:
        raise ValueError("unit cell must provide six parameters")
    for value in params:
        _finite_number(value, "unit cell parameter")
    for method in ("orthogonalization_matrix", "fractionalization_matrix"):
        rows = _sequence(getattr(cell, method)(), "unit cell transform")
        if len(rows) == 9:
            values = rows
        elif len(rows) == 3:
            values = []
            for row in rows:
                row_values = _sequence(row, "unit cell transform row")
                if len(row_values) != 3:
                    raise ValueError("unit cell transform must be 3 by 3")
                values.extend(row_values)
        else:
            raise ValueError("unit cell transform must be 3 by 3")
        for value in values:
            _finite_number(value, "unit cell transform")
    return cell


def _positive_pixel_sizes(map_manager: Any) -> Tuple[float, float, float]:
    values = _sequence(map_manager.pixel_sizes(), "map pixel sizes")
    if len(values) != 3:
        raise ValueError("map pixel sizes must have three entries")
    sizes = tuple(_finite_number(value, "map pixel size") for value in values)
    if min(sizes) <= 0:
        raise ValueError("map pixel sizes must be positive")
    return sizes


def _write_binary_atomic(path: Path, writer: Any) -> None:
    fd, temp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        writer(temp_name)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _sequence(value: Any, label: str) -> list:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a sequence, got {value!r}")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence, got {value!r}") from exc


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a positive integer, got {value!r}") from exc
    if number <= 0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return int(number)


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}") from exc
    if number < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return int(number)


class VolumeData:
    """A single map: the native cctbx ``map_manager`` plus a lazy numpy view.

    The ``map_manager`` is the authority — grid metadata is read from it and the
    map is re-written from it to serve to the browser. ``array`` materializes the
    grid as numpy only on first access (and caches it), so viewing a large map
    never forces the flex→numpy copy.
    """

    def __init__(self, map_manager: Any, *, name: str = "map", map_id: str = "map_manager"):
        self.map_manager = _map_manager(map_manager)
        self.name = _nonempty_text(name, "map name")
        self.map_id = _nonempty_text(map_id, "map id")
        _map_data(self.map_manager)
        _unit_cell(self.map_manager)
        _positive_pixel_sizes(self.map_manager)
        self._array: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    # -- constructors ----------------------------------------------------

    @classmethod
    def from_map_manager(cls, map_manager: Any, *, name: str = "map", map_id: str = "map_manager") -> "VolumeData":
        return cls(map_manager, name=name, map_id=map_id)

    @classmethod
    def from_map_file(cls, path: Any, *, data_manager: Any = None) -> "VolumeData":
        """Read a map file (MRC/MAP/CCP4/…) through a cctbx ``DataManager``."""
        from .cctbx_io import data_manager as _dm

        source = _normalized_input_path(path, "map path")
        dm = _require_interface(
            _dm(data_manager), ("process_real_map_file", "get_real_map"),
            "data manager")
        dm.process_real_map_file(str(source))
        return cls.from_map_manager(dm.get_real_map(str(source)), name=source.name)

    @classmethod
    def from_numpy(
        cls,
        array: np.ndarray,
        *,
        spacing: Any = 1.0,
        origin: Tuple[int, int, int] = (0, 0, 0),
        name: str = "map",
    ) -> "VolumeData":
        """Wrap a numpy ``[x, y, z]`` grid in a cctbx ``map_manager`` (P1).

        Used to bring generated grids (e.g. demos) through cctbx like everything
        else, so nothing needs to touch ``mrcfile`` directly. ``spacing`` is the
        voxel size (a scalar, or a per-axis ``(sx, sy, sz)``); ``origin`` is the
        integer grid offset of the box (cctbx models origin in grid units).
        """
        from cctbx import crystal
        from iotbx.map_manager import map_manager
        from scitbx.array_family import flex

        if isinstance(array, (str, bytes)):
            raise ValueError("map array must be a non-empty 3-D numeric array")
        raw = np.asarray(array)
        if raw.ndim != 3 or 0 in raw.shape or raw.dtype == bool \
                or raw.dtype.kind not in "iuf" or _has_bool_member(array):
            raise ValueError("map array must be a non-empty 3-D numeric array")
        arr = np.ascontiguousarray(raw, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("map array values must be finite")

        if np.isscalar(spacing):
            spacing = (spacing,) * 3
        else:
            spacing = _sequence(spacing, "map spacing")
        if len(spacing) != 3:
            raise ValueError("map spacing must be a scalar or three finite values")
        sx, sy, sz = (_finite_number(s, "map spacing") for s in spacing)
        if min(sx, sy, sz) <= 0:
            raise ValueError("map spacing must be positive")

        origin = _sequence(origin, "map origin")
        if len(origin) != 3:
            raise ValueError("map origin must be three integer grid offsets")
        converted = []
        for value in origin:
            offset = _finite_number(value, "map origin")
            if not offset.is_integer():
                raise ValueError("map origin must be three integer grid offsets")
            converted.append(int(offset))
        ox, oy, oz = converted
        nx, ny, nz = arr.shape
        grid = flex.double(arr.reshape(-1))
        grid.reshape(flex.grid((ox, oy, oz), (ox + nx, oy + ny, oz + nz)))
        symmetry = crystal.symmetry(
            unit_cell=(nx * sx, ny * sy, nz * sz, 90, 90, 90),
            space_group_symbol="P1",
        )
        mm = map_manager(
            map_data=grid,
            unit_cell_grid=(nx, ny, nz),
            unit_cell_crystal_symmetry=symmetry,
            wrapping=False,
        )
        return cls.from_map_manager(mm, name=name)

    # -- grid access -----------------------------------------------------

    @property
    def array(self) -> np.ndarray:
        """The grid as a numpy array (``map_data().as_numpy_array()``), cached."""
        with self._lock:
            if self._array is None:
                self._array = _grid_array(self.map_manager)
            return self._array

    # -- metadata (read from the map_manager; no array copy) -------------

    @property
    def grid(self) -> Tuple[int, int, int]:
        """The grid dimensions of this map's box (``map_data().all()``)."""
        return tuple(int(v) for v in _map_data(self.map_manager).all())

    @property
    def origin(self) -> Tuple[int, int, int]:
        """The grid origin of the box (nonzero for a boxed/cut-out map)."""
        return tuple(int(v) for v in _map_data(self.map_manager).origin())

    @property
    def unit_cell(self) -> Tuple[float, ...]:
        return tuple(float(v) for v in _unit_cell(self.map_manager).parameters())

    @property
    def unit_cell_grid(self) -> Tuple[int, int, int]:
        values = _sequence(
            getattr(self.map_manager, "unit_cell_grid", None), "unit cell grid")
        if len(values) != 3:
            raise ValueError("unit cell grid must have three entries")
        return tuple(_positive_int(v, "unit cell grid") for v in values)

    @property
    def pixel_sizes(self) -> Tuple[float, ...]:
        return _positive_pixel_sizes(self.map_manager)

    @property
    def space_group(self) -> str:
        symmetry = _require_interface(
            self.map_manager.crystal_symmetry(), ("space_group",),
            "map crystal symmetry")
        group = _require_interface(
            symmetry.space_group(), ("type",), "map space group")
        kind = _require_interface(group.type(), ("lookup_symbol",), "space group type")
        return _nonempty_text(kind.lookup_symbol(), "space group symbol")

    def decimated(self, factor: int) -> "VolumeData":
        """A copy sampling every ``factor``-th voxel per axis, exactly on-lattice.

        The slice start is phase-shifted per axis (``s = -origin mod factor``) so every
        sampled point sits on a whole-voxel position of the coarser grid: the decimated
        map's cartesian origin is ``(origin + s) * pixel`` with spacing ``pixel * factor``,
        which places each kept value at exactly the position it had in the source. A
        naive ``[::f]`` from a shifted origin would need a fractional grid origin and
        drift the map against its model by up to a voxel.
        """
        f = _positive_int(factor, "downsample factor")
        if f == 1:
            return self
        arr = self.array
        origin = self.origin
        starts = [(-int(o)) % f for o in origin]
        sliced = np.ascontiguousarray(
            arr[starts[0]::f, starts[1]::f, starts[2]::f]).astype(np.float32)
        spacing = tuple(p * f for p in self.pixel_sizes)
        new_origin = tuple((int(o) + s) // f for o, s in zip(origin, starts))
        return VolumeData.from_numpy(sliced, spacing=spacing, origin=new_origin,
                                     name=f"{self.name} (1/{f})")

    def trimmed(self, pad: int = 2) -> "VolumeData":
        """A copy sliced to its nonzero voxels (plus ``pad`` grid units), in place
        on the same lattice — the origin shifts so every kept voxel stays where it
        was. For display this is lossless: masked maps are exactly zero outside the
        mask, and the isosurface only reads the nonzero region. The grid extent is
        what the viewport's bounding sphere fits to, so a full-extent masked copy
        would keep the scene bounds at the source grid's size. Noisy maps have
        nonzero voxels everywhere and return unchanged.
        """
        pad = _nonnegative_int(pad, "trim padding")
        arr = self.array
        idx = np.nonzero(arr)
        if idx[0].size == 0:
            return self
        lo = [max(int(i.min()) - pad, 0) for i in idx]
        hi = [min(int(i.max()) + 1 + pad, s) for i, s in zip(idx, arr.shape)]
        if all(l == 0 for l in lo) and all(h == s for h, s in zip(hi, arr.shape)):
            return self
        sliced = np.ascontiguousarray(arr[tuple(slice(l, h) for l, h in zip(lo, hi))])
        new_origin = tuple(int(o) + l for o, l in zip(self.origin, lo))
        return VolumeData.from_numpy(sliced, spacing=self.pixel_sizes,
                                     origin=new_origin, name=self.name)

    def stats(self) -> dict:
        """Basic grid statistics (min/max/mean/std) — forces the numpy copy."""
        a = self.array
        return {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()), "std": float(a.std())}

    def suggested_iso(self) -> float:
        """A reasonable opening isosurface level, in sigma (relative).

        Not a constant: the level that leaves only a small share of the grid
        above it. A Gaussian-noise map lands at ~1.6σ — the classic default —
        while a map whose bulk is one smooth mass tightens until the contour
        hugs its densest core instead of hiding, as an opaque ball, whatever
        the map was loaded with (figfuzz fig3: every model+map load opened as
        an everything-swallowing sphere at 1.5σ). Flat or degenerate grids
        keep the constant."""
        a = self.array
        if a.size == 0:
            return DEFAULT_ISO_SIGMA
        step = max(1, a.size // _ISO_GUESS_SAMPLES)
        sample = np.asarray(a.ravel()[::step], dtype=np.float64)
        sd = float(sample.std())
        if not np.isfinite(sd) or sd <= 0.0:
            return DEFAULT_ISO_SIGMA
        level = float(np.quantile(sample, _ISO_GUESS_FRACTION))
        sigma = (level - float(sample.mean())) / sd
        if not np.isfinite(sigma):
            return DEFAULT_ISO_SIGMA
        return float(min(max(sigma, _ISO_GUESS_MIN_SIGMA),
                         _ISO_GUESS_MAX_SIGMA))

    # -- output ----------------------------------------------------------

    def write_map(self, path: Any, *, working_frame: bool = False) -> None:
        """Write the map out via cctbx.

        By default cctbx writes a map back in the frame it was *read* in: the CCP4
        header carries the original origin, so a reader puts the map back where it came
        from. That is what someone saving a file wants.

        ``working_frame`` writes the map where it currently *is* instead. Pairing a map
        with a model shifts both into a common frame — cctbx's convention is to work
        shifted and shift back on output — and the viewer draws the model at its shifted
        coordinates. So the copy the viewer renders has to be written in that same frame,
        or the model is drawn away from its own density.
        """
        target = _normalized_output_path(path, "map output path")
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"map output path is not a regular file: {target}")
        working_frame = _strict_bool(working_frame, "working frame")
        mm = self.map_manager
        if working_frame:
            mm = _require_interface(
                mm, ("shift_cart", "deep_copy",
                     "set_original_origin_and_gridding", "write_map"),
                "map manager")
            shift = _sequence(mm.shift_cart(), "map shift")
            if len(shift) != 3:
                raise ValueError("map shift must have three entries")
            if any(_finite_number(value, "map shift") != 0 for value in shift):
                mm = _require_interface(
                    mm.deep_copy(),
                    ("set_original_origin_and_gridding", "write_map"),
                    "map manager copy")
                mm.set_original_origin_and_gridding(original_origin=(0, 0, 0))
        else:
            mm = _require_interface(mm, ("write_map",), "map manager")
        _write_binary_atomic(target, mm.write_map)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"VolumeData(name={self.name!r}, map_id={self.map_id!r}, grid={self.grid})"


def split_map_model_manager(mmm: Any, *, name: Optional[str] = None) -> Tuple[Optional[ModelData], List[VolumeData]]:
    """Split a cctbx ``map_model_manager`` into a model + its maps (the group).

    Returns ``(model_data_or_None, [VolumeData, ...])``. The maps keep their cctbx
    ids (``map_manager``, ``map_manager_1``/``map_manager_2`` for half-maps, …), so
    a multi-map manager yields one :class:`VolumeData` per map.
    """
    mmm = _map_model_manager(mmm)
    if name is not None:
        name = _nonempty_text(name, "group name")
    model = mmm.model()
    model_data = ModelData.from_model(model) if model is not None else None
    map_ids = _map_id_list(mmm)

    volumes: List[VolumeData] = []
    for map_id in map_ids:
        mm = mmm.get_map_manager_by_id(map_id)
        if mm is None:
            continue
        label = map_id if name is None else f"{name}:{map_id}"
        volumes.append(VolumeData.from_map_manager(mm, name=label, map_id=map_id))
    return model_data, volumes


def masked_map_copy(mmm: Any, map_id: str, radius: float, model: Any = None) -> Any:
    """A copy of ``mmm``'s ``map_id`` with density further than ``radius`` A from the
    model removed.

    A *copy*, emphatically: cctbx's ``mask_all_maps_around_atoms`` masks the manager's
    maps in place, and the map being refined against must not quietly acquire holes
    because someone tidied up the view. The mask and the copy are cctbx's own, and both
    scratch maps are removed from the manager on the way out so repeated masking does
    not pile them up.

    Needs a paired model — which is the manager's whole point, and why this takes one.
    ``model`` overrides it: callers that need the mask drawn around shifted or
    filtered atoms pass their own. With an override the mask runs on a scratch
    ``deep_copy`` of the manager: mask creation leaves bookkeeping on the mmm
    that makes a *second* mask against a model it does not own come back empty,
    and the scratch manager also keeps the register/remove churn off the real one.
    """
    mmm = _map_model_manager(
        mmm,
        methods=("create_mask_around_atoms", "create_masked_copies_of_maps",
                 "remove_map_manager_by_id"))
    map_id = _nonempty_text(map_id, "map id")
    map_ids = _map_id_list(mmm)
    if map_id not in map_ids:
        raise ValueError(f"map-model manager has no map {map_id!r}")
    radius = _finite_number(radius, "mask radius")
    if radius <= 0:
        raise ValueError("mask radius must be positive")
    target = _model(model, "mask model") if model is not None else mmm.model()
    if target is None:
        raise ValueError("masking needs a model in the map-model manager")
    target = _model(target, "mask model")

    work = _map_model_manager(
        mmm.deep_copy() if model is not None else mmm,
        methods=("create_mask_around_atoms", "create_masked_copies_of_maps",
                 "remove_map_manager_by_id"))
    made = []
    try:
        work.create_mask_around_atoms(model=target, mask_atoms_atom_radius=radius)
        made = _sequence(
            work.create_masked_copies_of_maps(
                map_id_list=[map_id], mask_id="mask"),
            "masked map ids")
        if not made or any(not isinstance(map_id, str) or not map_id
                           for map_id in made):
            raise ValueError("cctbx produced malformed masked map ids")
        copied = _map_manager(
            work.get_map_manager_by_id(made[0]), "masked map manager")
        return _map_manager(copied.deep_copy(), "masked map manager copy")
    finally:
        for scratch in made + ["mask"]:
            try:
                work.remove_map_manager_by_id(scratch)
            except Exception:  # pragma: no cover - nothing to remove
                pass


def encode_map_box(map_manager: Any, *, level: float = 3.0, is_difference: bool = True) -> bytes:
    """Serialize a (boxed) map as a self-contained density window for the live viewer.

    A small binary header followed by the raw f32 grid, holding everything the browser
    needs to place and contour the box without any crystallography of its own: the box
    dimensions, the Cartesian position of grid point ``(0, 0, 0)``, and the three Cartesian
    voxel *step-vectors* (so a non-orthogonal cell simply gives non-axis-aligned steps).
    This is the density counterpart of the raw-f32 coordinate frame — no parse, just an
    affine and a float buffer the frontend drops onto a Mol* volume.

    ``level`` is a contour in sigma of the (sigma-scaled) map; a difference map is drawn at
    ``+level`` (green) and ``-level`` (red). Grid values are C-order: index ``(i, j, k)`` is
    at ``data[(i*ny + j)*nz + k]`` and sits at Cartesian ``origin + i*step0 + j*step1 + k*step2``.

    Layout (little-endian; the sender prepends the u32 message tag):
        u32 flags (bit 0 = is_difference); f32 level;
        i32 nx, ny, nz; f32 origin[3]; f32 step0[3], step1[3], step2[3]; f32 data[nx*ny*nz]
    """
    import struct

    map_manager = _map_manager(map_manager)
    level = _float32(level, "map contour level")
    if level <= 0:
        raise ValueError("map contour level must be positive")
    is_difference = _strict_bool(is_difference, "difference-map flag")
    header = struct.pack("<If", int(is_difference), level)
    return header + _encode_affine_grid(map_manager)


def grid_affine(map_manager: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Where a map's grid sits in Cartesian space: ``(origin, steps)``.

    Grid point ``(i, j, k)`` is at ``origin + i*steps[:, 0] + j*steps[:, 1] + k*steps[:, 2]``.
    This is the single definition of map placement — the wire encoders serialize it
    (:func:`_encode_affine_grid`) and :func:`sample_at_sites` inverts it, so a value read out
    of a map in Python lands at the same Cartesian point the browser draws it at.

    Two maps on the same physical grid give the same ``(origin, steps)``, which is what lets
    one map's surface be colored by another's values (see :func:`encode_localres`).
    """
    map_manager = _map_manager(map_manager)
    md = _map_data(map_manager)
    nx, ny, nz = (int(v) for v in md.all())
    cell = _unit_cell(map_manager)
    _positive_pixel_sizes(map_manager)
    ortho = np.array(cell.orthogonalization_matrix(), dtype="float64").reshape(3, 3)
    # The map_manager's own cell spans exactly this grid (for a boxed map, the box's cell over
    # the box's dims), so the Cartesian step along grid axis j is column j of the frac->cart
    # matrix divided by that axis's grid count. (unit_cell_grid still refers to the full cell,
    # so it must NOT be used here.)
    steps = ortho @ np.diag([1.0 / nx, 1.0 / ny, 1.0 / nz])
    # Cartesian placement is the grid's own data frame: the first stored
    # element sits at the NXSTART coordinate times the step vectors. Inside a
    # map_model_manager's working frame the box re-origins to (0, 0, 0) and
    # shift_cart records the way back to FILE coordinates — subtracting it here
    # answered in a frame nothing draws in (paired maps reported ~shift away
    # from the model; figfuzz n04). Converting to file coordinates is
    # ``write_map``'s job, not placement's.
    grid_origin = np.asarray(md.origin(), dtype="float64")
    return steps @ grid_origin, steps


def sample_at_sites(map_manager: Any, sites_cart: Any, *, array: Any = None) -> np.ndarray:
    """Read a map at arbitrary Cartesian points — the inverse of :func:`grid_affine`.

    Trilinear, to match what the viewport shows: the browser raymarches these grids through an
    interpolating sampler, so nearest-neighbor would report a value the renderer never draws
    — and on a coarse output grid (the generator's 2 A setting) an atom can sit most of a
    voxel away from the point whose value it was given. Points outside the box read 0.

    ``array`` lets a caller pass a grid it has already materialized (and validated) rather
    than paying for a second flex->numpy copy.
    """
    map_manager = _map_manager(map_manager)
    if isinstance(sites_cart, (str, bytes)):
        raise ValueError("sites must be an (N, 3) numeric array")
    sites = np.asarray(sites_cart)
    if sites.ndim != 2 or sites.shape[1] != 3 or sites.dtype == bool \
            or sites.dtype.kind not in "iuf" or _has_bool_member(sites_cart):
        raise ValueError("sites must be an (N, 3) numeric array")
    sites = sites.astype("float64", copy=False)
    if not np.isfinite(sites).all():
        raise ValueError("sites must contain finite coordinates")

    map_grid = _grid_array(map_manager)
    if array is None:
        values = np.asarray(map_grid, dtype="float64")
    else:
        values = np.asarray(array)
        if values.ndim != 3 or values.shape != map_grid.shape or values.dtype == bool \
                or values.dtype.kind not in "iuf" or _has_bool_member(array):
            raise ValueError("sampled map array must match the map manager's 3-D numeric grid")
        values = np.asarray(values, dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("sampled map values must be finite")
    dims = np.array(values.shape)
    origin, steps = grid_affine(map_manager)
    # steps' columns are the grid axes, so inverting maps Cartesian offsets back to indices.
    frac = np.linalg.solve(steps, (sites - origin).T)          # (3, n) fractional indices
    base = np.floor(frac).astype(np.int64)
    weight = frac - base

    inside = np.all((frac >= 0) & (frac <= (dims - 1)[:, None]), axis=0)
    out = np.zeros(sites.shape[0], dtype="float64")
    if not inside.any():
        return out

    b = np.clip(base[:, inside], 0, (dims - 1)[:, None])
    hi = np.minimum(b + 1, (dims - 1)[:, None])
    w = weight[:, inside]
    total = np.zeros(b.shape[1], dtype="float64")
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                corner = (np.where(dx, hi[0], b[0]), np.where(dy, hi[1], b[1]),
                          np.where(dz, hi[2], b[2]))
                share = ((w[0] if dx else 1 - w[0])
                         * (w[1] if dy else 1 - w[1])
                         * (w[2] if dz else 1 - w[2]))
                total += share * values[corner]
    out[inside] = total
    return out


def gaussian_grid_from_sites(
    sites: Any,
    weights: Any = None,
    *,
    resolution: float = 4.0,
    spacing: Any = None,
    padding: float = 5.0,
    max_voxels: int = 64_000_000,
) -> Tuple[np.ndarray, Tuple[float, float, float], Tuple[int, int, int]]:
    """A molmap-style density grid: one Gaussian per Cartesian site, summed.

    ``resolution`` sets the Gaussian width — ``sigma = resolution / (pi*sqrt(2))``,
    the ChimeraX ``molmap`` ``sigmaFactor`` convention — so the number the user
    picks reads like a map resolution. ``spacing`` defaults to ``resolution/3``
    and ``padding`` is the clear margin around the sites' bounding box.

    Returns ``(grid, spacing, origin)`` in the conventions
    :meth:`VolumeData.from_numpy` takes — grid point ``(i, j, k)`` sits at
    ``(origin + index) * spacing`` in the sites' Cartesian frame.
    """
    pts = np.asarray(sites, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError("map sites must be a non-empty (n, 3) coordinate array")
    if not np.isfinite(pts).all():
        raise ValueError("map sites must be finite")
    n_sites = pts.shape[0]
    if weights is None:
        w = np.ones(n_sites, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != n_sites or not np.isfinite(w).all():
            raise ValueError("site weights must be finite and one per site")

    res = _finite_number(resolution, "map resolution")
    if res <= 0:
        raise ValueError(f"map resolution must be positive, got {resolution!r}")
    if spacing is None:
        spacing = res / 3.0
    if np.isscalar(spacing):
        sp = (_finite_number(spacing, "map spacing"),) * 3
    else:
        seq = _sequence(spacing, "map spacing")
        if len(seq) != 3:
            raise ValueError("map spacing must be a scalar or three values")
        sp = tuple(_finite_number(s, "map spacing") for s in seq)
    if min(sp) <= 0:
        raise ValueError(f"map spacing must be positive, got {spacing!r}")
    sp = np.asarray(sp, dtype=np.float64)
    pad = _finite_number(padding, "map padding")
    if pad < 0:
        raise ValueError(f"map padding must be nonnegative, got {padding!r}")
    max_voxels = _positive_int(max_voxels, "map voxel cap")

    lo = pts.min(axis=0) - pad
    hi = pts.max(axis=0) + pad
    origin = np.floor(lo / sp).astype(np.int64)
    dims = np.ceil((hi - origin * sp) / sp).astype(np.int64) + 1
    if int(dims.prod()) > max_voxels:
        raise ValueError(
            f"map would be {tuple(dims)} ({int(dims.prod()):,} voxels) — "
            "coarsen the grid spacing or raise the resolution")

    grid = np.zeros(tuple(int(d) for d in dims), dtype=np.float32)
    sigma = res / (np.pi * np.sqrt(2.0))
    cutoff = 3.0 * sigma
    inv2 = -0.5 / (sigma * sigma)
    world0 = origin * sp  # cartesian position of grid vertex (0, 0, 0)
    for p, wgt in zip(pts, w):
        i0 = np.maximum(np.ceil((p - cutoff - world0) / sp).astype(np.int64), 0)
        i1 = np.minimum(
            np.floor((p + cutoff - world0) / sp).astype(np.int64) + 1, dims)
        if (i1 <= i0).any():
            continue
        dx = world0[0] + np.arange(i0[0], i1[0]) * sp[0] - p[0]
        dy = world0[1] + np.arange(i0[1], i1[1]) * sp[1] - p[1]
        dz = world0[2] + np.arange(i0[2], i1[2]) * sp[2] - p[2]
        grid[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] += wgt * np.exp(
            inv2 * (dx[:, None, None] ** 2
                    + dy[None, :, None] ** 2
                    + dz[None, None, :] ** 2)).astype(np.float32)
    return grid, tuple(float(s) for s in sp), tuple(int(o) for o in origin)


def _encode_affine_grid(map_manager: Any) -> bytes:
    """The affine + f32 grid common to every live map payload, without any per-payload
    header: everything the browser needs to *place* a grid but nothing about how to draw it.

    Layout (little-endian): ``i32 nx, ny, nz; f32 origin[3]; f32 step0[3], step1[3],
    step2[3]; f32 data[nx*ny*nz]`` — grid point ``(i, j, k)`` sits at Cartesian
    ``origin + i*step0 + j*step1 + k*step2`` and is at ``data[(i*ny + j)*nz + k]``.
    """
    import struct

    map_manager = _map_manager(map_manager)
    md = _map_data(map_manager)
    nx, ny, nz = (int(v) for v in md.all())
    raw = _grid_array(map_manager)
    data = np.ascontiguousarray(raw, dtype="<f4")
    if not np.isfinite(data).all():
        raise ValueError("map grid values do not fit a float32 payload")
    origin, steps = grid_affine(map_manager)
    origin = [_float32(value, "map origin") for value in origin]
    steps = [[_float32(value, "map grid step") for value in row]
             for row in steps]

    header = struct.pack("<iii", nx, ny, nz)
    header += struct.pack("<fff", *origin)
    for j in range(3):
        header += struct.pack("<fff", steps[0][j], steps[1][j], steps[2][j])
    return header + data.tobytes()


def encode_hotspot_concern(map_manager: Any, *, concern_knee: float = 0.5,
                           steps_per_cell: float = 8.0) -> bytes:
    """Serialize a bounded ``[0, 1]`` concern map for direct-volume rendering.

    Unlike the legacy severity-field encoder, this performs no rescaling: the Hotspots
    project's concern values are already the authoritative display coordinates.  Keeping the
    map manager also preserves CCP4 NXSTART and ``shift_cart`` placement through the affine
    grid payload.
    """
    import struct

    map_manager = _map_manager(map_manager)
    knee = _float32(concern_knee, "concern knee")
    if not 0.0 <= knee <= 1.0:
        raise ValueError("concern knee must be in [0, 1]")
    steps = _float32(steps_per_cell, "cloud steps per cell")
    if steps <= 0:
        raise ValueError("cloud steps per cell must be positive")
    return struct.pack("<ff", knee, steps) + _encode_affine_grid(map_manager)


def encode_localres(
    surface_map: Any, color_map: Any, *, iso_level: float, domain: Tuple[float, float],
    palette: Optional[List[int]] = None,
) -> bytes:
    """Serialize a local-resolution coloring: two co-registered grids the frontend turns
    into one surface whose *shape* is the primary map and whose *color* is a second field.

    ``surface_map`` (grid A) is the primary/display map — the browser contours it at
    ``iso_level`` (an **absolute** value on A's own scale) to get the surface the user
    already sees. ``color_map`` (grid B) is the local-resolution map — its value is sampled
    at every surface vertex and mapped through ``domain`` = ``(lo, hi)`` onto a color ramp.
    Both grids ride along so the frontend needs no crystallography and no state-tree lookup;
    they must share a physical grid for the sampling to line up (see :func:`_encode_affine_grid`).

    ``palette`` is an optional explicit color ramp — 0xRRGGBB ints, low to high —
    for a coloring that is not local resolution (the map-model CC field ships the
    brand spectrum this way). An empty count means the frontend's built-in
    resolution ramp, so existing colorings are unchanged.

    Layout (little-endian; the sender prepends the u32 message tag):
        f32 isoLevel; f32 domainLo, domainHi; u32 nColors; u32 rgb × nColors;
        <affine-grid A>; <affine-grid B>
    """
    import struct

    surface_map = _map_manager(surface_map, "surface map manager")
    color_map = _map_manager(color_map, "color map manager")
    iso_level = _float32(iso_level, "local-resolution iso level")
    domain = _sequence(domain, "local-resolution domain")
    if len(domain) != 2:
        raise ValueError("local-resolution domain must be (low, high)")
    lo, hi = (_float32(v, "local-resolution domain") for v in domain)
    if not lo < hi:
        raise ValueError("local-resolution domain must be increasing")
    if palette is None:
        palette = []
    palette = _sequence(palette, "local-resolution palette")
    colors = []
    for color in palette:
        if isinstance(color, (bool, np.bool_)):
            raise ValueError("palette colors must be 0xRRGGBB integers")
        try:
            rgb = operator.index(color)
        except TypeError as exc:
            raise ValueError("palette colors must be 0xRRGGBB integers") from exc
        if not 0 <= rgb <= 0xFFFFFF:
            raise ValueError("palette colors must be 0xRRGGBB integers")
        colors.append(int(rgb))
    if tuple(_map_data(surface_map).all()) != tuple(_map_data(color_map).all()):
        raise ValueError("surface and color maps must share a grid")
    surface_origin, surface_steps = grid_affine(surface_map)
    color_origin, color_steps = grid_affine(color_map)
    if not (np.allclose(surface_origin, color_origin)
            and np.allclose(surface_steps, color_steps)):
        raise ValueError("surface and color maps must share placement")

    header = struct.pack("<fffI", iso_level, lo, hi, len(colors))
    header += struct.pack("<%dI" % len(colors), *colors) if colors else b""
    return header + _encode_affine_grid(surface_map) + _encode_affine_grid(color_map)


def real_space_difference_map(map_data: Any, model: Any, *, d_min: float,
                              reach: float = 3.0) -> "VolumeData":
    """An observed-minus-calculated difference map, computed in real space.

    The reciprocal-space mFo-DFc map needs reflections to phase; this needs only a map
    and a model, which is the usual situation in cryo-EM. cctbx computes the density the
    model predicts on the experimental map's own grid
    (``map_model_manager.generate_map``), and the two are subtracted — so positive
    density is what the map has and the model does not account for, and negative is
    model with no map under it.

    The subtraction is only meaningful once the two are on one scale, and that fit is
    the whole difficulty. Two things make it honest:

    * **Gain and background together.** ``exp ≈ k·calc + b`` is solved by least squares
      rather than scaling alone: a map with a non-zero solvent level (most deposited
      cryo-EM maps) would otherwise leave that offset in the difference everywhere, and
      a flat pedestal is indistinguishable from real unmodeled density.
    * **Fitted where the model speaks.** Only voxels within ``reach`` of an atom are
      used to fit k and b. The model map is zero across the solvent, so including it
      would drive the fit to match empty space against noise — the same reasoning that
      gates the map-model CC field.

    Returned on the experimental grid, so it overlays the map it came from.
    """
    mm = _map_manager(
        getattr(map_data, "map_manager", map_data), "experimental map")
    model = _model(
        model, methods=("setup_scattering_dictionaries",)).deep_copy()
    model = _model(model, methods=("setup_scattering_dictionaries",))
    d_min = _finite_number(d_min, "resolution limit")
    if d_min <= 0:
        raise ValueError("resolution limit must be positive")
    reach = _finite_number(reach, "fitting reach")
    if reach <= 0:
        raise ValueError("fitting reach must be positive")

    import numpy as np
    from iotbx.map_model_manager import map_model_manager
    from scipy.spatial import cKDTree

    scattering = model.get_scattering_table() or "electron"
    if not isinstance(scattering, str) or not scattering.strip() or "\0" in scattering:
        raise ValueError("scattering table must be a non-empty string")
    model.setup_scattering_dictionaries(scattering_table=scattering)
    mm_copy = _map_manager(
        _require_interface(mm, ("deep_copy", "customized_copy"),
                           "experimental map").deep_copy(),
        "experimental map copy")
    mmm = _require_interface(
        map_model_manager(map_manager=mm_copy, model=model),
        ("generate_map", "get_map_manager_by_id"), "map-model manager")
    mmm.generate_map(model=model, d_min=d_min, map_id="model_map",
                     scattering_table=scattering)

    exp = _grid_array(mm).astype(np.float64)
    calc_manager = _map_manager(
        mmm.get_map_manager_by_id("model_map"), "calculated map")
    calc = _grid_array(calc_manager).astype(np.float64)
    if calc.shape != exp.shape:
        raise ValueError("calculated map does not share the experimental grid")

    # Where the model makes a claim: the voxels the fit is allowed to see.
    hierarchy = _require_interface(
        model.get_hierarchy(), ("atoms",), "model hierarchy")
    atoms = _require_interface(hierarchy.atoms(), ("extract_xyz",), "model atoms")
    xyz_result = _require_interface(
        atoms.extract_xyz(), ("as_numpy_array",), "model atom coordinates")
    try:
        xyz = np.asarray(xyz_result.as_numpy_array())
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "model atom coordinates must be a finite (N, 3) array") from exc
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype == bool \
            or xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all():
        raise ValueError("model atom coordinates must be a finite (N, 3) array")
    spacing = [float(p) for p in _positive_pixel_sizes(mm)]
    origin = [float(o) for o in _map_data(mm).origin()]
    axes = [(o + np.arange(n)) * s
            for o, n, s in zip(origin, exp.shape, spacing)]
    grid = np.meshgrid(*axes, indexing="ij")
    voxels = np.column_stack([g.ravel() for g in grid])
    distance, _index = cKDTree(xyz).query(voxels, distance_upper_bound=reach)
    near = np.isfinite(distance).reshape(exp.shape)

    if near.any():
        a, b_obs = calc[near], exp[near]
        design = np.column_stack([a, np.ones_like(a)])
        (gain, offset), *_ = np.linalg.lstsq(design, b_obs, rcond=None)
    else:  # pragma: no cover - a model with no atoms near its own map
        gain, offset = 1.0, 0.0

    difference = exp - (gain * calc + offset)

    from cctbx.array_family import flex

    out = mm.customized_copy(
        map_data=flex.double(np.ascontiguousarray(difference)))
    return VolumeData.from_map_manager(out, name="real-space difference")


def local_resolution_from_half_maps(
    half_map_1: Any, half_map_2: Any, full_map: Any = None, *, d_min: Optional[float] = None,
) -> "VolumeData":
    """Compute a local-resolution map from two half-maps (native cctbx).

    Returns a :class:`VolumeData` whose every voxel is the local resolution in Ångström,
    from :meth:`map_model_manager.local_resolution_map` (the resolution at which the local
    half-map FSC crosses 0.143 at each point). ``half_map_1``/``half_map_2``/``full_map``
    may each be a :class:`VolumeData` or a bare cctbx ``map_manager``; if ``full_map`` is
    omitted the average of the two halves stands in for it. The three must share a grid —
    which fetched EMDB half-maps and their full map always do.

    ``d_min`` is the finest resolution correlations are computed at, and it sets the floor
    of the result: nothing can come back finer than it. Left as None, cctbx derives it from
    its own ``map_model_manager.resolution()`` estimate, which can be well off — on
    EMD-53478 it estimates 7.7 A against a deposited 4.2 A, flooring every voxel at 6.4 A
    and flattening exactly the variation the map is for. Pass the deposited resolution when
    it is known (``fetch.reported_resolution`` looks it up).

    Note that the values shift with ``d_min`` rather than merely being clipped by it — the
    resolution shells move — so two maps are only comparable if they were computed at the
    same ``d_min``. Measured on EMD-53478: at 4.2 A the median is 8.3 A, at 3.0 A it is
    7.3 A. Using the deposited resolution is what makes the choice reproducible.
    """
    from iotbx.map_model_manager import map_model_manager

    def _mm(x: Any, label: str) -> Any:
        return _map_manager(getattr(x, "map_manager", x), label)

    hm1 = _mm(half_map_1, "first half-map")
    hm2 = _mm(half_map_2, "second half-map")
    if d_min is not None:
        d_min = _finite_number(d_min, "resolution limit")
        if d_min <= 0:
            raise ValueError("resolution limit must be positive")
    full = _mm(full_map, "full map") if full_map is not None else None
    hm1_grid = tuple(_map_data(hm1).all())
    if hm1_grid != tuple(_map_data(hm2).all()):
        raise ValueError("half-maps must share a grid")
    if full is not None and tuple(_map_data(full).all()) != hm1_grid:
        raise ValueError("full and half maps must share a grid")
    if full is None:
        full = _require_interface(
            hm1.deep_copy(), ("set_map_data",), "full map copy")
        full.set_map_data((_map_data(hm1) + _map_data(hm2)) * 0.5)
    mmm = _require_interface(
        map_model_manager(map_manager=full, map_manager_1=hm1, map_manager_2=hm2),
        ("local_resolution_map",), "local-resolution manager")
    resolution_map = _map_manager(
        mmm.local_resolution_map(d_min=d_min), "local-resolution map")
    return VolumeData.from_map_manager(resolution_map, name="local resolution")


def map_model_manager_from_files(
    model_file: Optional[Any] = None,
    map_files: Any = (),
    *,
    ignore_symmetry_conflicts: bool = True,
    data_manager: Any = None,
) -> Any:
    """Build a cctbx ``map_model_manager`` from files — cctbx decides the grouping.

    Note that ``get_map_model_manager`` *consumes* its inputs: it removes the model and
    maps from the DataManager on the way out, since building the manager shifts them.
    The returned manager is therefore the only record that these files belong together.
    """
    from .cctbx_io import data_manager as _dm

    if model_file is not None:
        model_file = _normalized_input_path(model_file, "model path")
    map_files = _sequence(map_files, "map paths")
    maps = [str(_normalized_input_path(p, "map path")) for p in map_files]
    ignore_symmetry_conflicts = _strict_bool(
        ignore_symmetry_conflicts, "symmetry-conflict handling")
    dm = _require_interface(
        _dm(data_manager),
        ("process_real_map_file", "get_real_map", "get_map_model_manager"),
        "data manager")
    # Preserve raw MRC ORIGIN values before get_map_model_manager shifts every map to its
    # working origin. A non-grid external origin is otherwise warned about, discarded and
    # cleared by cctbx, leaving a later user-requested density alignment without its best
    # starting hypothesis.
    origin_hints = {}
    if maps:
        for path in maps:
            dm.process_real_map_file(path)
            probe = _map_manager(dm.get_real_map(path), "loaded map manager")
            hint_values = _sequence(
                getattr(probe, "external_origin", (0, 0, 0)) or (0, 0, 0),
                "external map origin")
            if len(hint_values) != 3:
                raise ValueError("external map origin must have three entries")
            hint = tuple(_finite_number(v, "external map origin")
                         for v in hint_values)
            origin_hints[str(Path(path).resolve())] = hint
            probe._pxviewer_external_origin = hint
            # map_model_manager.shift_origin would emit a warning and discard a sub-voxel
            # external origin. We have preserved it for the explicit Align action, so prevent
            # that destructive attempted conversion during automatic pairing.
            if any(abs(v) > 1e-6 for v in hint):
                _require_interface(
                    probe, ("external_origin_is_compatible_with_gridding",),
                    "loaded map manager")
                if not probe.external_origin_is_compatible_with_gridding():
                    probe.external_origin = (0, 0, 0)

    mmm = _map_model_manager(
        dm.get_map_model_manager(
            model_file=str(model_file) if model_file is not None else None,
            map_files=maps,
            ignore_symmetry_conflicts=ignore_symmetry_conflicts))
    for map_id in _map_id_list(mmm):
        mm = _map_manager(mmm.get_map_manager_by_id(map_id), "loaded map manager")
        source = getattr(mm, "file_name", None)
        if source:
            hint = origin_hints.get(str(Path(source).resolve()))
            if hint is not None:
                mm._pxviewer_external_origin = hint
    return mmm
