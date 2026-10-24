"""Read X-ray reflections with cctbx.

Reflections are the one thing here that cannot be drawn. What a viewer shows is the
density they imply, which is an FFT away — and, for a file carrying only amplitudes, a
model away too, since the phases have to come from somewhere. So this module reads a
reflection file and says what is in it; turning that into a map is a separate step with
its own requirements.

Which of the two kinds of file it is, is cctbx's call, not ours. ``map_coefficients`` is
a child datatype of ``miller_array`` in the DataManager, so cctbx already separates a
refinement file (2FOFCWT/PH2FOFCWT — coefficients, ready to transform) from a data file
(F/SIGF — amplitudes, needing a model for phases). We ask it rather than reading column
names ourselves.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, List, Optional, Sequence

import numpy as np

from .cctbx_io import (_normalized_input_path, _require_interface)

__all__ = [
    "DEFAULT_RESOLUTION_FACTOR",
    "MAP_STYLE",
    "DIFFERENCE_MAP_TYPES",
    "PHASED_MAP_TYPES",
    "phased_maps",
    "LiveDifferenceMap",
    "ReflectionData",
    "is_difference_map",
    "map_from_coefficients",
    "root_label",
]

#: Grid spacing for transforming coefficients, as a fraction of the resolution. cctbx's
#: own default, and the same spacing as Coot's default sampling rate of 1.5 (clipper
#: states it as a rate r, which is this at 1/(2r)) — so the map is gridded the way a
#: crystallographer expects. 0.25 is smoother at ~2.2x the voxels, which we pay for
#: twice: writing the file and isosurfacing it on the GPU.
DEFAULT_RESOLUTION_FACTOR = 1.0 / 3.0

#: How each kind of map is shown, following crystallographic convention (and Coot):
#: ``(color, level, negative color)``. A 2Fo-Fc map is blue at 1.5 sigma and has no
#: negative side worth drawing. A difference map is read at both signs at once — green
#: where the density wants more than the model has, red where it wants less — so it is
#: drawn twice, at +level and -level, and is only half a map without both.
MAP_STYLE = {
    False: ("dodgerblue", 1.5, None),  # a regular map
    True: ("green", 3.0, "red"),       # a difference map
}

# Map-coefficient label conventions. cctbx knows an array *is* coefficients but not what
# they mean — no format records "this is a difference map" — so, like every other viewer,
# we keep the table. phenix writes 2FOFCWT/FOFCWT, refmac FWT/DELFWT.
#
# Matched on the whole root, never as a substring: "2FOFCWT" contains "FOFCWT", so a
# substring test calls the 2Fo-Fc map a difference map. test_2fofc_is_not_a_difference_map.
_DIFFERENCE_ROOTS = frozenset({
    "FOFCWT", "FOFCWT_NO_FILL",  # phenix
    "DELFWT",                     # refmac
})


def _nonempty_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _sequence(value: Any, label: str) -> list:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a sequence, got {value!r}")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence, got {value!r}") from exc


def _model(value: Any) -> Any:
    return _require_interface(
        value, ("get_hierarchy", "get_xray_structure", "set_restraint_objects"),
        "model")


def _miller_array(value: Any, label: str = "miller array") -> Any:
    return _require_interface(
        value, ("info", "crystal_symmetry", "d_max_min", "size"), label)


def _fft_result(value: Any) -> Any:
    return _require_interface(
        value,
        ("apply_sigma_scaling", "real_map_unpadded", "n_real"),
        "FFT result")


def _fmodel(value: Any) -> Any:
    return _require_interface(
        value,
        ("update_all_scales", "electron_density_map", "r_work", "r_free",
         "update_xray_structure"),
        "fmodel")


def _density_map(value: Any) -> Any:
    return _require_interface(value, ("map_coefficients",), "electron density map")


def _map_data(value: Any) -> Any:
    value = _require_interface(value, ("all", "as_numpy_array"), "map data")
    shape = _sequence(value.all(), "map dimensions")
    if len(shape) != 3 or any(
            isinstance(v, (bool, np.bool_)) for v in shape):
        raise ValueError("map data must be a finite 3-D grid")
    try:
        import operator
        shape = tuple(operator.index(v) for v in shape)
    except TypeError as exc:
        raise ValueError("map data must be a finite 3-D grid") from exc
    if any(v <= 0 for v in shape):
        raise ValueError("map data must be a finite 3-D grid")
    try:
        array = np.asarray(value.as_numpy_array())
    except (TypeError, ValueError) as exc:
        raise ValueError("map data must be a finite 3-D grid") from exc
    if array.ndim != 3 or tuple(array.shape) != shape \
            or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("map data must be a finite 3-D grid")
    return value


def _finite_result(value: Any, label: str) -> float:
    value = _finite_number(value, label)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must lie in [0, 1], got {value!r}")
    return value


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def root_label(label: str) -> str:
    """The amplitude column's root, e.g. '2FOFCWT,PHI2FOFCWT' -> '2FOFCWT'.

    What a crystallographer calls the map, and short enough for the object list.
    """
    root = _nonempty_text(label, "map coefficient label").split(",")[0].strip()
    if not root:
        raise ValueError(f"map coefficient label has no root label, got {label!r}")
    return root


def _root_label(label: str) -> str:
    return root_label(label).upper()


def is_difference_map(label: str) -> bool:
    """Whether a map-coefficient label names a difference map, by convention.

    A guess, and unavoidably so — the file does not say. It decides how the map is
    contoured and colored, not what it contains, so being wrong is cosmetic.
    """
    return _root_label(label) in _DIFFERENCE_ROOTS


def map_from_coefficients(
    coefficients: Any, *, resolution_factor: float = DEFAULT_RESOLUTION_FACTOR
) -> Any:
    """Transform map coefficients into a cctbx ``map_manager``.

    Sigma-scaled, so a contour level means the same thing here as it does everywhere
    else in crystallography: "1.5 sigma" is 1.5 standard deviations of this map.
    """
    from iotbx.map_manager import map_manager

    coefficients = _require_interface(
        coefficients, ("fft_map", "crystal_symmetry"), "map coefficients")
    symmetry = _require_interface(
        coefficients.crystal_symmetry(), ("unit_cell", "space_group"),
        "map coefficient symmetry")
    resolution_factor = _finite_number(
        resolution_factor, "map resolution factor")
    if resolution_factor <= 0:
        raise ValueError("map resolution factor must be positive")
    fft = _fft_result(coefficients.fft_map(resolution_factor=resolution_factor))
    fft.apply_sigma_scaling()
    map_data = _map_data(fft.real_map_unpadded())
    grid = _sequence(fft.n_real(), "FFT grid")
    if len(grid) != 3 or any(
            isinstance(v, (bool, np.bool_)) for v in grid):
        raise ValueError("FFT grid must be three positive integers")
    try:
        import operator
        grid = tuple(operator.index(v) for v in grid)
    except TypeError as exc:
        raise ValueError("FFT grid must be three positive integers") from exc
    if any(v <= 0 for v in grid):
        raise ValueError("FFT grid must be three positive integers")
    return map_manager(
        map_data=map_data,
        unit_cell_grid=grid,
        unit_cell_crystal_symmetry=symmetry,
        wrapping=True,
    )


#: The maps to compute from amplitudes and a model: the density, and what the model does
#: not account for. Both, because a difference map is how you find what the density says
#: and the model does not — reading one without the other is half the job.
PHASED_MAP_TYPES = ("2mFo-DFc", "mFo-DFc")

#: Which of those is a difference map. We name these, rather than reading them off a
#: file, so this is knowledge and not a guess like _DIFFERENCE_ROOTS. Spelled as a set
#: rather than a prefix test for the same reason that table matches whole roots:
#: "2mFo-DFc" ends with "mFo-DFc".
DIFFERENCE_MAP_TYPES = frozenset({"mFo-DFc"})


def phased_maps(
    model: Any,
    reflection_file: Any,
    *,
    map_types: Sequence[str] = PHASED_MAP_TYPES,
    resolution_factor: float = DEFAULT_RESOLUTION_FACTOR,
    scattering_table: str = "n_gaussian",
    data_manager: Any = None,
) -> dict:
    """Compute density from amplitudes and a model, which is where the phases come from.

    Returns ``{"maps": {map_type: map_manager}, "r_work": float, "r_free": float}``.

    ``model`` is a live ``mmtbx.model.manager``, not a filename: the model the viewer
    holds often exists nowhere on disk — reduce2 built it, or Minimize moved it — and
    recomputing density after the model moves is the point of keeping the reflections
    around at all. The DataManager takes it directly (``add_model``), and ``get_fmodel``
    then gathers it with the diffraction data.

    ``update_all_scales`` is not optional. ``get_fmodel`` returns an unscaled fmodel —
    no bulk solvent, no overall scaling — and 2mFo-DFc computed from that is wrong for
    real data, in a way that looks plausible rather than broken.
    """
    from .cctbx_io import data_manager as _dm

    model = _model(model)
    reflection_file = _normalized_input_path(
        reflection_file, "reflections path")
    map_types = _sequence(map_types, "map types")
    if not map_types or any(
            not isinstance(kind, str) or kind not in PHASED_MAP_TYPES
            for kind in map_types):
        raise ValueError(
            "map types must be non-empty strings from "
            + ", ".join(PHASED_MAP_TYPES))
    resolution_factor = _finite_number(
        resolution_factor, "map resolution factor")
    if resolution_factor <= 0:
        raise ValueError("map resolution factor must be positive")
    scattering_table = _nonempty_text(scattering_table, "scattering table")
    if any(c.isspace() for c in scattering_table):
        raise ValueError("scattering table must be one token")
    dm = _require_interface(
        _dm(data_manager),
        ("add_model", "process_miller_array_file", "get_fmodel"),
        "data manager")
    dm.add_model("model", model)
    dm.process_miller_array_file(str(reflection_file))

    fmodel = _fmodel(dm.get_fmodel(scattering_table=scattering_table))
    fmodel.update_all_scales()
    density = _density_map(fmodel.electron_density_map())
    maps = {
        map_type: map_from_coefficients(
            _require_interface(
                density.map_coefficients(map_type=map_type),
                ("fft_map", "crystal_symmetry"), "map coefficients"),
            resolution_factor=resolution_factor)
        for map_type in map_types
    }
    return {"maps": maps,
            "r_work": _finite_result(fmodel.r_work(), "R-work"),
            "r_free": _finite_result(fmodel.r_free(), "R-free")}


class LiveDifferenceMap:
    """Recompute an mFo-DFc difference map fast, as a model moves — the *warm* path.

    A full :func:`phased_maps` re-derives bulk solvent and rescales every call (~0.1-1 s),
    far too slow to follow a drag. This builds the scaled ``fmodel`` **once** and then, per
    update, recomputes *only* f_calc from the moved atoms and re-FFTs the difference
    coefficients — 5-40x faster: interactive (tens of Hz) for a small protein, a few Hz for
    a few-thousand-atom model. See ``scripts/bench_live_maps.py`` for numbers.

    Two deliberate crystallographic choices, both about honesty rather than speed:

    * It recomputes the **difference** map (mFo-DFc), not 2mFo-DFc. The difference map shows
      where the model disagrees with the data, so watching it flatten as you fit is real
      feedback. Recomputing 2mFo-DFc live would instead just echo the moving model back —
      model bias, the one thing a crystallographer is trained to distrust.
    * Scales and the bulk-solvent mask are **frozen** at construction (``update_f_calc``
      only, never ``update_all_scales`` per frame): the map answers to the model you are
      moving, not to a re-fit of the experiment to that model, and :attr:`r_free` stays a
      fixed reference that dragging cannot flatter. The frozen mask does go stale under
      large rearrangements — call :meth:`rescale` (the expensive step) to refresh it.
    """

    def __init__(
        self,
        model: Any,
        reflection_file: Any,
        *,
        resolution_factor: float = DEFAULT_RESOLUTION_FACTOR,
        scattering_table: str = "n_gaussian",
        data_manager: Any = None,
    ) -> None:
        from .cctbx_io import data_manager as _dm

        model = _model(model)
        reflection_file = _normalized_input_path(
            reflection_file, "reflections path")
        resolution_factor = _finite_number(
            resolution_factor, "map resolution factor")
        if resolution_factor <= 0:
            raise ValueError("map resolution factor must be positive")
        scattering_table = _nonempty_text(scattering_table, "scattering table")
        if any(c.isspace() for c in scattering_table):
            raise ValueError("scattering table must be one token")
        dm = _require_interface(
            _dm(data_manager),
            ("add_model", "process_miller_array_file", "get_fmodel"),
            "data manager")
        dm.add_model("model", model)
        dm.process_miller_array_file(str(reflection_file))
        self._fmodel = _fmodel(dm.get_fmodel(scattering_table=scattering_table))
        _require_interface(
            getattr(self._fmodel, "xray_structure", None),
            ("deep_copy_scatterers", "set_sites_cart", "sites_cart"),
            "fmodel xray structure")
        self._fmodel.update_all_scales()  # once: bulk solvent + overall scaling (the slow part)
        self._resolution_factor = resolution_factor

    def recompute(
        self,
        *,
        model: Any = None,
        sites_cart: Any = None,
        xray_structure: Any = None,
        map_type: str = "mFo-DFc",
    ) -> Any:
        """A fresh difference ``map_manager`` for the moved atoms.

        Give the new conformation as a cctbx ``model``, an ``xray_structure``, or a
        ``sites_cart`` array (flex ``vec3_double`` or an ``(N, 3)`` / flat numpy array).
        Only f_calc is recomputed; the frozen scales and mask are reused.
        """
        supplied = sum(source is not None
                       for source in (model, sites_cart, xray_structure))
        if supplied > 1:
            raise ValueError("give one conformation source, not several")
        if map_type not in PHASED_MAP_TYPES:
            raise ValueError(f"map type must be one of {', '.join(PHASED_MAP_TYPES)}")
        if model is not None:
            _require_interface(model, ("get_xray_structure",), "model")
        if xray_structure is not None:
            _require_interface(
                xray_structure,
                ("deep_copy_scatterers", "set_sites_cart", "sites_cart"),
                "xray structure")

        xrs = xray_structure
        if xrs is None and model is not None:
            xrs = _require_interface(
                model.get_xray_structure(),
                ("deep_copy_scatterers", "set_sites_cart", "sites_cart"),
                "xray structure")
        if xrs is None:
            xrs = _require_interface(
                self._fmodel.xray_structure.deep_copy_scatterers(),
                ("deep_copy_scatterers", "set_sites_cart", "sites_cart"),
                "xray structure")
            if sites_cart is not None:
                xrs.set_sites_cart(_as_vec3(sites_cart))
        self._fmodel.update_xray_structure(xray_structure=xrs, update_f_calc=True)
        density = _density_map(self._fmodel.electron_density_map())
        coefficients = _require_interface(
            density.map_coefficients(map_type=map_type),
            ("fft_map", "crystal_symmetry"), "map coefficients")
        return map_from_coefficients(coefficients, resolution_factor=self._resolution_factor)

    def recompute_local(
        self,
        center: Any,
        *,
        radius: float = 6.0,
        model: Any = None,
        sites_cart: Any = None,
        xray_structure: Any = None,
        map_type: str = "mFo-DFc",
    ) -> Any:
        """A small difference-map box (~``2*radius`` A on a side) centered on ``center``
        (Cartesian ``(x, y, z)`` in A) — the map to stream while tugging *there*.

        The full map is recomputed and only then cropped: the FFT is over all of reciprocal
        space, so a local window does not cut the compute (see ``scripts/bench_live_maps.py``)
        — what it cuts is *delivery*. A 5 A window is a ~20-grid-point box of tens of KB
        instead of the whole-cell megabytes, cheap to ship and redraw every frame. Reach for
        a full :meth:`recompute` behind a deliberate "recompute" action for the whole model.

        Returns a boxed ``map_manager`` whose origin records where the window sits in the cell.
        """
        import math

        import numpy as np
        from cctbx import crystal
        from iotbx.map_manager import map_manager
        from scitbx.array_family import flex

        center = _as_vec3(center).as_numpy_array()
        if center.shape != (1, 3):
            raise ValueError("local map center must be one (x, y, z) coordinate")
        radius = _finite_number(radius, "local map radius")
        if radius <= 0:
            raise ValueError("local map radius must be positive")
        full = _require_interface(
            self.recompute(
                model=model, sites_cart=sites_cart,
                xray_structure=xray_structure, map_type=map_type),
            ("crystal_symmetry", "map_data", "pixel_sizes"), "difference map")
        center = center[0]
        symmetry = _require_interface(
            full.crystal_symmetry(), ("unit_cell", "space_group"),
            "difference map symmetry")
        unit_cell = _require_interface(
            symmetry.unit_cell(), ("parameters", "fractionalize"), "unit cell")
        n_grid = _sequence(getattr(full, "unit_cell_grid", None), "map grid")
        if len(n_grid) != 3 or any(
                isinstance(v, (bool, np.bool_)) for v in n_grid):
            raise ValueError("difference map grid must be three dimensions")
        try:
            import operator
            n_grid = tuple(operator.index(v) for v in n_grid)
        except TypeError as exc:
            raise ValueError("difference map grid must be three dimensions") from exc
        if any(v <= 0 for v in n_grid):
            raise ValueError("difference map grid must be three dimensions")
        edges = _sequence(unit_cell.parameters(), "unit cell parameters")
        if len(edges) != 6 or any(
                isinstance(v, (bool, np.bool_)) for v in edges) \
                or not np.isfinite(np.asarray(edges, dtype=float)).all():
            raise ValueError("unit cell parameters must be six finite numbers")
        frac = unit_cell.fractionalize(tuple(float(c) for c in center))
        lower, upper = [], []
        for axis in range(3):
            half = radius / (edges[axis] / n_grid[axis])   # window half-width in grid points
            middle = frac[axis] * n_grid[axis]
            lower.append(int(math.floor(middle - half)))
            upper.append(int(math.ceil(middle + half)))

        # Keep the box in the model's coordinate frame without relying on
        # shift_cart. A map_model_manager's shift is the way back to the FILE frame;
        # model sites in the viewer already moved into the working frame, so a map
        # carrying only that shift streams to the browser at the wrong position.
        # Explicit map_data().origin() is placement the affine encoder always uses.
        data = _require_interface(
            _map_data(full.map_data()), ("origin",), "difference map data")
        source_origin = np.asarray(data.origin(), dtype=np.int64)
        if source_origin.shape != (3,):
            raise ValueError("difference map origin must be three indices")
        source = data.as_numpy_array()
        indices = [
            (np.arange(lo, hi, dtype=np.int64) - source_origin[axis]) % n_grid[axis]
            for axis, (lo, hi) in enumerate(zip(lower, upper))]
        boxed = np.ascontiguousarray(source[np.ix_(*indices)])
        shape = tuple(int(hi - lo) for lo, hi in zip(lower, upper))
        grid = flex.double(boxed.reshape(-1))
        grid.reshape(flex.grid(tuple(lower), tuple(upper)))
        pixels = tuple(float(p) for p in full.pixel_sizes())
        box_cell = tuple(shape[i] * pixels[i] for i in range(3)) + tuple(
            unit_cell.parameters()[3:])
        symmetry = crystal.symmetry(
            unit_cell=box_cell,
            space_group_symbol=full.crystal_symmetry().space_group().type().lookup_symbol())
        return map_manager(
            map_data=grid,
            unit_cell_grid=shape,
            unit_cell_crystal_symmetry=symmetry,
            wrapping=False)

    def rescale(self) -> None:
        """Re-derive bulk solvent and overall scales — the expensive step frozen per frame.
        Call after a large rearrangement so the stale mask stops distorting the map."""
        self._fmodel.update_all_scales()

    @property
    def r_work(self) -> float:
        return _finite_result(self._fmodel.r_work(), "R-work")

    @property
    def r_free(self) -> float:
        """R-free against the frozen scales — a fixed reference, not re-fit to the model."""
        return _finite_result(self._fmodel.r_free(), "R-free")


def _as_vec3(sites: Any) -> Any:
    """Coerce ``(N,3)`` / flat numpy coordinates (or a flex array) to flex ``vec3_double``."""
    import numpy as np
    from scitbx.array_family import flex

    if isinstance(sites, flex.vec3_double):
        arr = sites.as_numpy_array()
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
            raise ValueError("sites must be a finite (N, 3) coordinate array")
        return sites

    if isinstance(sites, (str, bytes)):
        raise ValueError("sites must be a finite (N, 3) coordinate array")
    try:
        raw = np.asarray(sites)
        object_view = np.asarray(sites, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("sites must be a finite (N, 3) coordinate array") from exc
    if raw.dtype == bool or raw.dtype.kind not in "iuf" or any(
            isinstance(v, (bool, np.bool_)) for v in object_view.flat):
        raise ValueError("sites must be a finite (N, 3) coordinate array")
    if raw.ndim == 1:
        if raw.size % 3:
            raise ValueError("flat sites must have a multiple of three values")
    elif raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("sites must be a finite (N, 3) coordinate array")
    arr = np.ascontiguousarray(raw, dtype="float64").reshape(-1, 3)
    if not np.isfinite(arr).all():
        raise ValueError("sites must contain finite coordinates")
    return flex.vec3_double(arr)


class ReflectionData:
    """A reflection file, as cctbx read it: the arrays plus what to say about them."""

    def __init__(
        self,
        arrays: Sequence[Any],
        labels: Sequence[str],
        map_coefficient_labels: Sequence[str] = (),
        *,
        name: str = "reflections",
        path: Optional[Any] = None,
    ):
        self.arrays: List[Any] = [
            _miller_array(array) for array in _sequence(arrays, "miller arrays")]
        self.labels: List[str] = [
            _nonempty_text(label, "reflection label") for label in
            _sequence(labels, "reflection labels")]
        # Empty unless the file already carries map coefficients (see the module note).
        self.map_coefficient_labels: List[str] = [
            _nonempty_text(label, "map coefficient label") for label in
            _sequence(map_coefficient_labels, "map coefficient labels")]
        if len(self.arrays) != len(self.labels):
            raise ValueError("reflection arrays and labels must have the same length")
        unknown = set(self.map_coefficient_labels) - set(self.labels)
        if unknown:
            raise ValueError(
                "map coefficient labels must name loaded arrays: "
                + ", ".join(sorted(unknown)))
        self.name = _nonempty_text(name, "reflections name")
        self.path = (str(_normalized_input_path(path, "reflections path"))
                     if path is not None else None)

    @classmethod
    def from_file(cls, path: Any, *, data_manager: Any = None) -> "ReflectionData":
        """Read a reflection file (MTZ, or mmCIF structure factors) through cctbx."""
        from .cctbx_io import data_manager as _dm

        source = _normalized_input_path(path, "reflections path")
        dm = _require_interface(
            _dm(data_manager),
            ("process_miller_array_file", "get_miller_arrays",
             "get_miller_array_labels", "has_map_coefficients",
             "get_map_coefficients_labels"),
            "data manager")
        name = str(source)
        dm.process_miller_array_file(name)
        coefficients = (dm.get_map_coefficients_labels(name)
                        if _strict_bool(
                            dm.has_map_coefficients(), "map-coefficient result")
                        else [])
        return cls(
            dm.get_miller_arrays(filename=name),
            dm.get_miller_array_labels(name),
            coefficients,
            name=source.name,
            path=source,
        )

    # -- what the file is ------------------------------------------------

    @property
    def has_map_coefficients(self) -> bool:
        """True when the file carries map coefficients, so density needs no model.

        The fork the whole feature turns on: with coefficients a map is one transform
        away; without them the phases have to be computed against a model.
        """
        return bool(self.map_coefficient_labels)

    def map_coefficient_arrays(self) -> List[Any]:
        """The arrays that are map coefficients (empty for a data file)."""
        wanted = set(self.map_coefficient_labels)
        return [a for a in self.arrays if _label_of(a) in wanted]

    # -- metadata (read from the arrays; cctbx is the authority) ---------

    @property
    def crystal_symmetry(self) -> Any:
        if not self.arrays:
            return None
        return _require_interface(
            self.arrays[0].crystal_symmetry(), ("unit_cell", "space_group"),
            "reflection symmetry")

    @property
    def resolution_range(self) -> Optional[tuple]:
        """``(d_max, d_min)`` in Angstrom across every array, or None if empty."""
        ranges = []
        for array in self.arrays:
            try:
                import operator
                count = operator.index(array.size())
            except TypeError as exc:
                raise ValueError("miller array size must be an integer") from exc
            if isinstance(array.size(), (bool, np.bool_)) or count < 0:
                raise ValueError("miller array size must be a nonnegative integer")
            if not count:
                continue
            pair = _sequence(array.d_max_min(), "reflection resolution range")
            if len(pair) != 2:
                raise ValueError("reflection resolution range must be (d_max, d_min)")
            d_max = _finite_number(pair[0], "reflection d_max")
            d_min = _finite_number(pair[1], "reflection d_min")
            if d_max <= 0 or d_min <= 0 or d_max < d_min:
                raise ValueError("reflection resolution range is malformed")
            ranges.append((d_max, d_min))
        if not ranges:
            return None
        return max(r[0] for r in ranges), min(r[1] for r in ranges)

    @property
    def n_reflections(self) -> int:
        counts = []
        for array in self.arrays:
            try:
                import operator
                count = operator.index(array.size())
            except TypeError as exc:
                raise ValueError("miller array size must be an integer") from exc
            if isinstance(array.size(), (bool, np.bool_)) or count < 0:
                raise ValueError("miller array size must be a nonnegative integer")
            counts.append(count)
        return max(counts, default=0)

    def summary(self) -> str:
        """One line for the status bar / object list."""
        parts = [f"{len(self.labels)} array(s)", f"{self.n_reflections} reflections"]
        span = self.resolution_range
        if span is not None:
            parts.append(f"{span[0]:.1f}-{span[1]:.2f} A")
        parts.append("map coefficients" if self.has_map_coefficients else "amplitudes")
        return ", ".join(parts)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"ReflectionData(name={self.name!r}, labels={self.labels!r})"


def _label_of(array: Any) -> str:
    """The label cctbx knows an array by, matching DataManager's label strings."""
    info = _miller_array(array).info()
    if info is None:
        return ""
    label = _require_interface(info, ("label_string",), "miller array info")
    value = label.label_string()
    if not isinstance(value, str):
        raise ValueError("miller array label must be text")
    return value
