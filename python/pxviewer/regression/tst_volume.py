"""The volume data helpers: MRC round trips and the MVSJ scene a Volume builds."""

from __future__ import absolute_import, division, print_function

import json
import os
import sys

from libtbx.test_utils import approx_equal, raises

from pxviewer.regression.tst_utils import (_exercise_selected, have, skip,
    tmp_dir)

if not have("numpy"):
    skip("numpy not available")

import numpy as np                                   # noqa: E402

from pxviewer import read_volume, write_volume       # noqa: E402


def exercise_write_volume_round_trip():
    """Write a volume as MRC and read it back."""
    with tmp_dir() as work:
        data = np.zeros((10, 12, 14), dtype=np.float32)
        data[5, 6, 7] = 5.0
        path = os.path.join(work, "density.mrc")
        # cctbx snaps the origin to whole voxels, so use a grid-aligned angstrom origin.
        write_volume(data, path, voxel_size=(1.0, 2.0, 3.0), origin=(4.0, 6.0, 6.0))

        read = read_volume(path)
        assert read["shape"] == (10, 12, 14)
        assert approx_equal(read["voxel_size"], (1.0, 2.0, 3.0))
        assert approx_equal(read["origin"], (4.0, 6.0, 6.0))
        assert approx_equal(read["data"][5, 6, 7], 5.0)


def exercise_write_volume_xyz_order():
    """Data given in data[x, y, z] order must come back in MRC order."""
    with tmp_dir() as work:
        data_xyz = np.zeros((14, 12, 10), dtype=np.float32)
        data_xyz[7, 6, 5] = 3.0
        path = os.path.join(work, "density.mrc")
        write_volume(data_xyz, path, voxel_size=1.0, data_order="xyz")

        read = read_volume(path)
        assert read["shape"] == (10, 12, 14)
        assert approx_equal(read["data"][5, 6, 7], 3.0)


def exercise_write_volume_grid_origin():
    """An origin given in grid cells rather than angstroms."""
    with tmp_dir() as work:
        data = np.zeros((8, 8, 8), dtype=np.float32)
        data[1, 2, 3] = 9.0
        path = os.path.join(work, "density.mrc")
        write_volume(data, path, voxel_size=1.0, origin=(3, 2, 1), origin_units="grid")

        read = read_volume(path)
        assert read["shape"] == (8, 8, 8)
        assert approx_equal(read["data"][1, 2, 3], 9.0)


def exercise_float64_is_cast_to_float32():
    """MRC is float32, so float64 input is cast rather than refused."""
    with tmp_dir() as work:
        path = os.path.join(work, "density.mrc")
        write_volume(np.ones((4, 4, 4), dtype=np.float64) * 1.5, path, voxel_size=1.0)

        read = read_volume(path)
        assert read["data"].dtype == np.float32
        assert approx_equal(read["data"][0, 0, 0], 1.5)


def scene_tree(volume):
    """The MVSJ node tree for one Volume, flattened depth-first."""
    import molviewspec as mvs

    from pxviewer.volume import _build_volume

    builder = mvs.create_builder()
    _build_volume(builder, volume, volume.ref)
    state = json.loads(builder.get_state().dumps())

    found = []

    def walk(node):
        found.append(node)
        for child in node.get("children") or []:
            walk(child)

    walk(state["root"])
    return found


def exercise_a_difference_map_is_drawn_at_both_signs():
    """A difference map is only readable as a pair -- green where the density wants more
    than the model has, red where it wants less. Both contours hang off one volume node, so
    the map is downloaded and parsed once, and one level drives both."""
    if not have("molviewspec"):
        print("  skipping: molviewspec not available")
        return
    from pxviewer.volume import Volume

    nodes = scene_tree(Volume(url="d.map", ref="v1", isosurface_value=3.0,
                              color="green", negative_color="red"))
    reprs = [n for n in nodes if n["kind"] == "volume_representation"]
    assert len(reprs) == 2
    assert [r["params"]["relative_isovalue"] for r in reprs] == [3.0, -3.0]
    assert [n["ref"] for n in reprs] == ["v1-repr", "v1-repr-neg"]
    # One download and one parse feed both.
    assert len([n for n in nodes if n["kind"] == "download"]) == 1
    assert len([n for n in nodes if n["kind"] == "volume"]) == 1
    # The colors differ; that is the entire point of drawing both.
    colors = [c["params"]["color"] for r in reprs
              for c in (r.get("children") or []) if c["kind"] == "color"]
    assert colors == ["green", "red"]


def exercise_a_detached_negative_contour_keeps_its_own_level():
    """The two contours mirror by default, but they answer different questions -- density
    the model does not account for, versus a model sitting on nothing -- and are not
    obliged to be equally strong. A level that reads one can over-contour the other, so
    the negative side can be given a magnitude of its own and the scene must compose it
    there rather than at minus the positive level."""
    if not have("molviewspec"):
        print("  skipping: molviewspec not available")
        return
    from pxviewer.volume import Volume

    nodes = scene_tree(Volume(url="d.map", ref="v1", isosurface_value=3.0,
                              color="green", negative_color="red",
                              negative_isosurface_value=1.8))
    reprs = [n for n in nodes if n["kind"] == "volume_representation"]
    assert [r["params"]["relative_isovalue"] for r in reprs] == [3.0, -1.8]
    # Still one download and one parse: detaching a level does not split the object.
    assert len([n for n in nodes if n["kind"] == "download"]) == 1

    # An absolute contour is a signed level already: unlike a sigma magnitude it
    # may be negative, and the builder must not negate it a second time.
    nodes = scene_tree(Volume(url="d.map", ref="v1", isosurface_value=0.8,
                              isosurface_kind="absolute", color="green",
                              negative_color="red",
                              negative_isosurface_value=-0.3))
    reprs = [n for n in nodes if n["kind"] == "volume_representation"]
    assert [r["params"]["absolute_isovalue"] for r in reprs] == [0.8, -0.3]


def exercise_a_regular_map_has_one_contour():
    """Only difference maps have a negative side worth drawing; a 2Fo-Fc map's would be
    noise, and a second isosurface is not free."""
    if not have("molviewspec"):
        print("  skipping: molviewspec not available")
        return
    from pxviewer.volume import Volume

    nodes = scene_tree(Volume(url="d.map", ref="v1", isosurface_value=1.5,
                              color="dodgerblue"))
    assert len([n for n in nodes if n["kind"] == "volume_representation"]) == 1


def exercise_write_volume_arguments_validate_before_the_file():
    """A malformed array, path, spacing, origin or flag must fail before the
    output path is opened."""
    with tmp_dir() as work:
        path = os.path.join(work, "density.mrc")
        for args, kwargs in (
            ((None, path), {}),
            (("not an array", path), {}),
            ((np.zeros((2, 2)), path), {}),
            ((np.zeros((2, 2, 2), dtype=bool), path), {}),
            ((np.full((2, 2, 2), np.nan), path), {}),
            ((np.zeros((2, 2, 2)), None), {}),
            ((np.zeros((2, 2, 2)), 3), {}),
            ((np.zeros((2, 2, 2)), work), {}),
            ((np.zeros((2, 2, 2)), os.path.join(work, "missing", "x.mrc")), {}),
            ((np.zeros((2, 2, 2)), path), {"voxel_size": 0}),
            ((np.zeros((2, 2, 2)), path), {"voxel_size": "1"}),
            ((np.zeros((2, 2, 2)), path), {"origin": (1, 2)}),
            ((np.zeros((2, 2, 2)), path), {"origin": (1, 2, np.nan)}),
            ((np.zeros((2, 2, 2)), path), {"origin": (1.5, 2, 3),
                                           "origin_units": "grid"}),
            ((np.zeros((2, 2, 2)), path), {"origin_units": "voxels"}),
            ((np.zeros((2, 2, 2)), path), {"data_order": "abc"}),
            ((np.zeros((2, 2, 2)), path), {"overwrite": "yes"}),
        ):
            with raises(ValueError):
                write_volume(*args, **kwargs)
            assert not os.path.exists(path)


def exercise_volume_document_arguments_validate_before_output():
    """MVS helpers reject malformed URLs, colors, opacities, refs and MVSJ
    documents before composing state or writing either output file."""
    if not have("molviewspec"):
        print("  skipping: molviewspec not available")
        return
    from pxviewer.volume import (Volume, create_volume_view,
                                 create_volume_view_from_data,
                                 set_volume_color, set_volume_opacity,
                                 set_volume_style)

    for kwargs in (
        {"volume_url": None, "volumes": None},
        {"volume_url": "map.mrc", "volumes": ["other.mrc"]},
        {"volume_url": 3},
        {"volume_url": ""},
        {"volume_url": "map.mrc", "color": "not-a-color"},
        {"volume_url": "map.mrc", "opacity": 2},
        {"volume_url": "map.mrc", "style": "nonsense"},
        {"volume_url": "map.mrc", "focus": "yes"},
        {"volumes": "map.mrc"},          # not one volume per character
        {"volumes": [3]},
        {"volumes": [{"url": "map.mrc", "opacity": np.nan}]},
    ):
        with raises(ValueError):
            create_volume_view(**kwargs)

    for kwargs in (
        {"url": ""},
        {"url": "map.mrc", "ref": 3},
        {"url": "map.mrc", "color": "#12345"},
        {"url": "map.mrc", "negative_isosurface_value": -1},
        {"url": "map.mrc", "position": (1, 2)},
        {"url": "map.mrc", "rotation": [0] * 8},
        {"url": "map.mrc", "matrix": [1] * 15},
        {"url": "map.mrc", "instances": [3]},
        {"url": "map.mrc", "clip": "clip"},
    ):
        with raises(ValueError):
            Volume(**kwargs)

    mvsj = create_volume_view("map.mrc", color="gold")
    for args in (
        (None, "volume-0", "red"), ("{}", 3, "red"),
        ("not json", "volume-0", "red"),
        (mvsj, "volume-0", "not-a-color"), (mvsj, "missing", "red"),
    ):
        with raises(ValueError):
            set_volume_color(*args)
    for args in ((mvsj, "volume-0", "1"), (mvsj, "volume-0", -0.1)):
        with raises(ValueError):
            set_volume_opacity(*args)
    for args in ((mvsj, "volume-0", "nonsense"), (mvsj, "volume-0", True)):
        with raises(ValueError):
            set_volume_style(*args)

    state = json.loads(mvsj)
    found = []

    def walk(node):
        found.append(node)
        for child in node.get("children") or []:
            walk(child)

    walk(state["root"])
    volume = next(node for node in found
                  if node.get("kind") == "volume" and
                  node.get("ref") == "volume-0")
    repr_node = next(node for node in volume["children"]
                     if node.get("kind") == "volume_representation")
    volume["children"].append(dict(repr_node, children="bad"))
    with raises(ValueError):
        set_volume_color(json.dumps(state), "volume-0", "red")

    state = json.loads(mvsj)
    found = []
    walk(state["root"])
    volume = next(node for node in found
                  if node.get("kind") == "volume" and
                  node.get("ref") == "volume-0")
    repr_node = next(node for node in volume["children"]
                     if node.get("kind") == "volume_representation")
    volume["children"].append(dict(repr_node, params="bad"))
    with raises(ValueError):
        set_volume_style(json.dumps(state), "volume-0", "mesh")

    with tmp_dir() as work:
        mrc = os.path.join(work, "density.mrc")
        missing_mvsj = os.path.join(work, "missing", "scene.mvsj")
        with raises(ValueError):
            create_volume_view_from_data(
                np.zeros((3, 3, 3), dtype=np.float32), mrc_path=mrc,
                mvsj_path=missing_mvsj)
        assert not os.path.exists(mrc), "an invalid MVSJ path still wrote the map"

        mvsj_path = os.path.join(work, "scene.mvsj")
        state = create_volume_view_from_data(
            np.zeros((3, 3, 3), dtype=np.float32), mrc_path=mrc,
            mvsj_path=mvsj_path)
        assert os.path.exists(mrc) and json.loads(state)["root"]


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
