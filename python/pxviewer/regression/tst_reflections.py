"""Reading X-ray reflections, and turning them into density.

The pure-cctbx half: recognizing what kind of MTZ is in hand, reading its metadata, and
computing maps from it. The desktop side of the same feature -- what loading one does to
the scene -- is in ``tst_reflections_gui.py``, which needs Qt.

Two kinds of MTZ exist in practice and the difference decides everything downstream: a
refinement file carries map coefficients and is density already, while a data file
carries amplitudes and needs a model before it is anything at all.
"""

from __future__ import absolute_import, division, print_function

import contextlib
import os
import sys

from libtbx.test_utils import approx_equal, raises

from pxviewer.regression.tst_utils import (data_path, _exercise_selected,
    have, skip, tmp_dir)

if not have("iotbx.data_manager", "numpy"):
    skip("iotbx.data_manager / numpy not available")

import numpy as np                                   # noqa: E402

MODEL = data_path("1ubq.pdb")
D_MIN = 2.0


@contextlib.contextmanager
def mtz(coefficients):
    """Write one of the two kinds of MTZ and yield its path.

    ``coefficients=True`` gives a refinement file (2FOFCWT and FOFCWT); ``False`` gives a
    data file (amplitudes with sigmas, plus free flags).
    """
    from pxviewer.cctbx_io import read_model

    f_calc = read_model(MODEL).get_xray_structure().structure_factors(d_min=D_MIN).f_calc()
    with tmp_dir() as directory:
        if coefficients:
            dataset = f_calc.as_mtz_dataset(column_root_label="2FOFCWT")
            dataset.add_miller_array(f_calc, column_root_label="FOFCWT")
            path = os.path.join(directory, "refine_maps.mtz")
        else:
            f_obs = abs(f_calc).set_observation_type_xray_amplitude()
            f_obs = f_obs.customized_copy(sigmas=f_obs.data() * 0.05)
            dataset = f_obs.as_mtz_dataset(column_root_label="F")
            dataset.add_miller_array(f_obs.generate_r_free_flags(fraction=0.05),
                                     column_root_label="R-free-flags")
            path = os.path.join(directory, "data.mtz")
        dataset.mtz_object().write(path)
        yield path


# -- recognizing the file -----------------------------------------------------


def exercise_file_kind_recognizes_reflections():
    from pxviewer.loader import file_kind

    assert file_kind("data.mtz") == "reflections"
    assert file_kind("model.pdb") == "model"
    assert file_kind("map.mrc") == "volume"


def exercise_map_coefficients_are_cctbxs_call_not_ours():
    """Whether density needs a model is the fork the whole feature turns on, and cctbx
    answers it: map_coefficients is a child datatype of miller_array, so the DataManager
    has already separated a refinement file from a data file. Column names are never
    read here -- there is no agreed vocabulary for them across programs."""
    from pxviewer.reflections import ReflectionData

    with mtz(coefficients=True) as path:
        refinement = ReflectionData.from_file(path)
        assert refinement.has_map_coefficients
        assert len(refinement.map_coefficient_arrays()) == 2      # 2FOFCWT and FOFCWT

    with mtz(coefficients=False) as path:
        data = ReflectionData.from_file(path)
        assert not data.has_map_coefficients
        assert data.map_coefficient_arrays() == []
        assert "F,SIGF" in data.labels


def exercise_reflection_metadata():
    from pxviewer.reflections import ReflectionData

    with mtz(coefficients=False) as path:
        data = ReflectionData.from_file(path)

        d_max, d_min = data.resolution_range
        assert approx_equal(d_min, D_MIN, eps=0.01)
        assert d_max > d_min
        assert data.n_reflections > 1000
        assert approx_equal(
            data.crystal_symmetry.unit_cell().parameters()[0], 50.84, eps=0.01)
        assert "amplitudes" in data.summary()


# -- naming traps -------------------------------------------------------------


def exercise_2fofc_is_not_a_difference_map():
    """The trap in the label table: "2FOFCWT" contains "FOFCWT", so a substring test
    calls the 2Fo-Fc map a difference map and contours the main map at 3 sigma in green.

    No file records which is which, so the table is unavoidable -- matching it loosely
    is not.
    """
    from pxviewer.reflections import is_difference_map

    assert not is_difference_map("2FOFCWT,PH2FOFCWT")
    assert not is_difference_map("2FOFCWT_no_fill,PH2FOFCWT_no_fill")
    assert not is_difference_map("FWT,PHWT")               # refmac's regular map
    assert is_difference_map("FOFCWT,PHFOFCWT")            # phenix
    assert is_difference_map("FOFCWT_no_fill,PHFOFCWT_no_fill")
    assert is_difference_map("DELFWT,PHDELWT")             # refmac


def exercise_2mfo_dfc_is_not_the_difference_map():
    """The same trap in the map-type names: "2mFo-DFc" ends with "mFo-DFc", so a prefix
    or substring test styles the main map as a difference map."""
    from pxviewer.reflections import DIFFERENCE_MAP_TYPES

    assert "2mFo-DFc" not in DIFFERENCE_MAP_TYPES
    assert "mFo-DFc" in DIFFERENCE_MAP_TYPES


# -- making density -----------------------------------------------------------


def exercise_a_map_from_coefficients_is_sigma_scaled():
    """Contour levels are in sigma throughout the viewer, so a transformed map has to
    arrive on that scale: "1.5" must mean 1.5 standard deviations of this map."""
    from pxviewer.reflections import ReflectionData, map_from_coefficients

    with mtz(coefficients=True) as path:
        data = ReflectionData.from_file(path)
        mm = map_from_coefficients(data.map_coefficient_arrays()[0])
        grid = mm.map_data().as_numpy_array()

        assert approx_equal(grid.mean(), 0.0, eps=1e-6)
        assert approx_equal(grid.std(), 1.0, eps=1e-6)
        assert mm.map_data().origin() == (0, 0, 0)
        # Gridded at cctbx's default 1/3, which is Coot's default sampling too.
        assert grid.shape == (80, 72, 45)


def exercise_phased_maps_take_a_live_model_and_scale_it():
    """Two things the density depends on.

    The model is a live object rather than a filename -- the viewer's model is often
    nowhere on disk, because reduce2 built it or Minimize moved it, and recomputing
    density after it moves is the reason the reflections are kept at all.

    And the fmodel has to be scaled: ``get_fmodel`` returns one that is not, and a
    2mFo-DFc map from an unscaled fmodel is wrong in a way that looks entirely plausible.
    """
    from pxviewer.cctbx_io import read_model
    from pxviewer.reflections import PHASED_MAP_TYPES, phased_maps

    model = read_model(MODEL)                          # in memory only
    with mtz(coefficients=False) as path:
        out = phased_maps(model, path)

    assert set(out["maps"]) == set(PHASED_MAP_TYPES)
    assert 0.0 <= out["r_work"] <= 1.0
    assert 0.0 <= out["r_free"] <= 1.0
    for name, mm in sorted(out["maps"].items()):
        grid = mm.map_data().as_numpy_array()
        assert approx_equal(grid.std(), 1.0, eps=1e-6), name    # sigma-scaled, like the rest
        assert mm.is_compatible_model(model), name             # and in the model's frame


def exercise_reflection_factories_and_labels_validate_first():
    """Malformed reflection containers and paths fail at the boundary rather
    than as raw list, attribute or filesystem errors."""
    from pxviewer.reflections import (ReflectionData, is_difference_map,
                                      root_label)

    class Info(object):
        def label_string(self): return "A"

    class Symmetry(object):
        def unit_cell(self): return object()
        def space_group(self): return object()

    array = type("MillerArray", (), {
        "info": lambda self: Info(),
        "crystal_symmetry": lambda self: Symmetry(),
        "d_max_min": lambda self: (10.0, 2.0),
        "size": lambda self: 1,
    })()
    with tmp_dir() as work:
        directory = os.path.join(work, "dir")
        os.mkdir(directory)
        path = os.path.join(work, "data.mtz")
        open(path, "w").close()
        for call in (
            lambda: ReflectionData(None, ["A"]),
            lambda: ReflectionData(3, ["A"]),
            lambda: ReflectionData("ABC", ["A"]),
            lambda: ReflectionData({"a": array}, ["A"]),
            lambda: ReflectionData([object()], ["A"]),
            lambda: ReflectionData([array], None),
            lambda: ReflectionData([array], "A"),
            lambda: ReflectionData([array], [None]),
            lambda: ReflectionData([array], [""]),
            lambda: ReflectionData([array], ["A", "B"]),
            lambda: ReflectionData([array], ["A"], "B"),
            lambda: ReflectionData([array], ["A"], map_coefficient_labels=3),
            lambda: ReflectionData([array], ["A"], name=None),
            lambda: ReflectionData([array], ["A"], name=3),
            lambda: ReflectionData([array], ["A"], name=""),
            lambda: ReflectionData([array], ["A"], path=3),
            lambda: ReflectionData([array], ["A"], path="missing.mtz"),
            lambda: ReflectionData([array], ["A"], path=directory),
            lambda: ReflectionData([array], ["A"], path="has\0nul"),
            lambda: ReflectionData.from_file(None),
            lambda: ReflectionData.from_file(3),
            lambda: ReflectionData.from_file("missing.mtz"),
            lambda: ReflectionData.from_file(directory),
            lambda: ReflectionData.from_file(path, data_manager=3),
        ):
            with raises(ValueError):
                call()

    data = ReflectionData([array], ["A"], ["A"], name="set", path=MODEL)
    assert data.has_map_coefficients
    for value in (None, 3, True, [], {}, b"FOFCWT", ",PHI"):
        with raises(ValueError):
            root_label(value)
        with raises(ValueError):
            is_difference_map(value)


def exercise_map_calls_validate_before_the_expensive_work():
    """A live model, a real file and known map types are all prerequisites;
    a malformed value must fail before DataManager or FFT work starts."""
    from pxviewer.cctbx_io import read_model
    from pxviewer.reflections import (LiveDifferenceMap, ReflectionData,
                                      map_from_coefficients, phased_maps)

    model = read_model(MODEL)
    with mtz(coefficients=True) as coefficients_path:
        data = ReflectionData.from_file(coefficients_path)
        coefficients = data.map_coefficient_arrays()[0]
        for call in (
            lambda: map_from_coefficients(None),
            lambda: map_from_coefficients(3),
            lambda: map_from_coefficients(coefficients, resolution_factor=None),
            lambda: map_from_coefficients(coefficients, resolution_factor=True),
            lambda: map_from_coefficients(
                coefficients, resolution_factor=np.bool_(True)),
            lambda: map_from_coefficients(coefficients, resolution_factor="1/3"),
            lambda: map_from_coefficients(coefficients, resolution_factor=float("nan")),
            lambda: map_from_coefficients(coefficients, resolution_factor=0),
        ):
            with raises(ValueError):
                call()

    with mtz(coefficients=False) as path:
        for call in (
            lambda: phased_maps(None, path),
            lambda: phased_maps(3, path),
            lambda: phased_maps("model", path),
            lambda: phased_maps(model, None),
            lambda: phased_maps(model, 3),
            lambda: phased_maps(model, "missing.mtz"),
            lambda: phased_maps(model, path, map_types=None),
            lambda: phased_maps(model, path, map_types="mFo-DFc"),
            lambda: phased_maps(model, path, map_types=[]),
            lambda: phased_maps(model, path, map_types=[None]),
            lambda: phased_maps(model, path, map_types=["nonsense"]),
            lambda: phased_maps(model, path, resolution_factor=None),
            lambda: phased_maps(model, path, resolution_factor=True),
            lambda: phased_maps(model, path, resolution_factor=np.bool_(True)),
            lambda: phased_maps(model, path, resolution_factor="1/3"),
            lambda: phased_maps(model, path, resolution_factor=float("nan")),
            lambda: phased_maps(model, path, resolution_factor=0),
            lambda: phased_maps(model, path, scattering_table=None),
            lambda: phased_maps(model, path, scattering_table=3),
            lambda: phased_maps(model, path, scattering_table=""),
            lambda: phased_maps(model, path, scattering_table="not a table"),
            lambda: phased_maps(model, path, data_manager=3),
        ):
            with raises(ValueError):
                call()

        live = LiveDifferenceMap(model, path)
        sites = model.get_sites_cart()
        for call in (
            lambda: live.recompute(model=model, sites_cart=sites),
            lambda: live.recompute(model=3),
            lambda: live.recompute(xray_structure=3),
            lambda: live.recompute(sites_cart=3),
            lambda: live.recompute(sites_cart="sites"),
            lambda: live.recompute(sites_cart=np.zeros((2, 4))),
            lambda: live.recompute(sites_cart=np.array([[True] * 3])),
            lambda: live.recompute(sites_cart=np.array([[0.0] * 3, [float("nan")] * 3])),
            lambda: live.recompute(map_type="nonsense"),
            lambda: live.recompute_local(None),
            lambda: live.recompute_local("center"),
            lambda: live.recompute_local(np.zeros(6)),
            lambda: live.recompute_local(np.zeros(3), radius=None),
            lambda: live.recompute_local(np.zeros(3), radius=True),
            lambda: live.recompute_local(np.zeros(3), radius=float("nan")),
            lambda: live.recompute_local(np.zeros(3), radius=-1),
            lambda: live.recompute_local(np.zeros(3), sites_cart=sites,
                                         xray_structure=model.get_xray_structure()),
        ):
            with raises(ValueError):
                call()
        assert live.recompute(sites_cart=sites).map_data().all()
        assert live.recompute_local(tuple(sites[0]), radius=3.0).map_data().all()


def exercise_reflection_result_boundaries():
    """Malformed DataManager, miller-array, FFT and fmodel results fail as
    ValueError instead of being read as empty metadata or reaching the next
    collaborator."""
    from pxviewer.cctbx_io import read_model
    from pxviewer.reflections import (LiveDifferenceMap, ReflectionData,
                                      map_from_coefficients, phased_maps)

    class Info(object):
        def __init__(self, label="A"): self._label = label
        def label_string(self): return self._label

    class Symmetry(object):
        def unit_cell(self): return object()
        def space_group(self): return object()

    class Array(object):
        def info(self): return Info()
        def crystal_symmetry(self): return Symmetry()
        def d_max_min(self): return (10.0, 2.0)
        def size(self): return 1

    bad_info = type("BadInfo", (), {
        "info": lambda self: object(),
        "crystal_symmetry": Array.crystal_symmetry,
        "d_max_min": Array.d_max_min,
        "size": Array.size})()
    with raises(ValueError):
        ReflectionData([bad_info], ["A"], ["A"]).map_coefficient_arrays()

    bad_symmetry = type("BadSymmetry", (), {
        "info": Array.info,
        "crystal_symmetry": lambda self: object(),
        "d_max_min": Array.d_max_min,
        "size": Array.size})()
    with raises(ValueError):
        ReflectionData([bad_symmetry], ["A"]).crystal_symmetry

    for size in (True, "many", -1):
        bad_size = type("BadSize", (), {
            "info": Array.info,
            "crystal_symmetry": Array.crystal_symmetry,
            "d_max_min": Array.d_max_min,
            "size": lambda self, value=size: value})()
        with raises(ValueError):
            ReflectionData([bad_size], ["A"]).n_reflections

    bad_range = type("BadRange", (), {
        "info": Array.info,
        "crystal_symmetry": Array.crystal_symmetry,
        "d_max_min": lambda self: (2.0, 10.0),
        "size": Array.size})()
    with raises(ValueError):
        ReflectionData([bad_range], ["A"]).resolution_range

    class BadCoefficients(object):
        def crystal_symmetry(self): return Symmetry()
        def fft_map(self, **kwargs): return object()

    with raises(ValueError):
        map_from_coefficients(BadCoefficients())

    class DataManager(object):
        def __init__(self, fmodel): self._fmodel = fmodel
        def add_model(self, name, model): pass
        def process_miller_array_file(self, path): pass
        def get_fmodel(self, **kwargs): return self._fmodel

    model = read_model(MODEL)
    with tmp_dir() as work:
        path = os.path.join(work, "empty.mtz")
        open(path, "w").close()
        for call in (
            lambda: phased_maps(
                model, path, data_manager=DataManager(object())),
            lambda: LiveDifferenceMap(
                model, path, data_manager=DataManager(object())),
        ):
            with raises(ValueError):
                call()


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
