"""The kinemage markup parser."""

from __future__ import absolute_import, division, print_function

import sys

from libtbx.test_utils import raises

from pxviewer.kinemage import parse_kinemage
from pxviewer.regression.tst_utils import _exercise_selected

def exercise_balllist_with_radius():
    """Real cbetadev output: a magenta ball with an r= radius (labels contain numbers)."""
    text = ("@balllist {CB dev Ball} color= magenta master= {Cbeta dev}\n"
            "{cb lys A  33   0.322 -103.46} r=0.322  38.432, 32.849, 8.581")
    assert parse_kinemage(text) == [
        {"kind": "balls", "name": "CB dev Ball", "color": [255, 0, 255],
         "balls": [[[38.432, 32.849, 8.581], 0.322]]}]


def exercise_vectorlist_segments():
    """kin_vec style: {k} P start {k} L end -> one segment."""
    text = ("@vectorlist {chain A} color= gold\n"
            "{a} P 1.0 2.0 3.0 {b} L 4.0 5.0 6.0")
    assert parse_kinemage(text) == [
        {"kind": "vectors", "name": "chain A", "color": [255, 215, 0],
         "width": None,     # this list sets none, like MolProbity's rotamers
         "segments": [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]}]


def exercise_vector_width_is_kept():
    """Kinemage line width drives how thick we draw a vector: MolProbity uses width=4 for
    its outlier markup and width=1 for CaBLAM's wheel outlines. A list that sets none
    reports None, and the renderer decides."""
    text = ("@vectorlist {bad Rama Ca} width= 4 color= green\n{a} P 0 0 0 {b} 1 1 1\n"
            "@vectorlist {cablam_wheels_lines} color=deadblack width= 1 alpha=0.75\n"
            "{c} P 0 0 0 {d} 2 2 2\n"
            "@vectorlist {chain A} color= gold\n{e} P 0 0 0 {f} 3 3 3")
    assert [(p["name"], p["width"]) for p in parse_kinemage(text)] == [
        ("bad Rama Ca", 4), ("cablam_wheels_lines", 1), ("chain A", None)]


def exercise_trianglelist_strip():
    """P starts the strip; 4 points -> 2 triangles."""
    text = ("@trianglelist {t} color= yellow\n"
            "{a} P X 0 0 0 {b} 1 0 0 {c} 1 1 0 {d} 0 1 0")
    prims = parse_kinemage(text)
    assert prims[0]["kind"] == "triangles"
    assert prims[0]["triangles"] == [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]]


def exercise_dotlist_points():
    text = "@dotlist {s} color= white\n{x} 1 2 3 {y} 4 5 6"
    assert parse_kinemage(text) == [
        {"kind": "dots", "name": "s", "color": [255, 255, 255],
         "points": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}]


def exercise_list_name_is_kept():
    """Callers pick lists out by name -- CaBLAM drops its wheel outlines that way."""
    text = ("@trianglelist {cablam_wheels} alpha=0.75\n"
            "{} P X magenta 0 0 0\n{} magenta 1 0 0\n{} magenta 1 1 0\n"
            "@vectorlist {cablam_wheels_lines} color=deadblack width= 1\n"
            "{} P 0 0 0 {} 1 1 1")
    assert [p["name"] for p in parse_kinemage(text)] == [
        "cablam_wheels", "cablam_wheels_lines"]


def exercise_per_point_color_splits_primitives():
    """CaBLAM's wheels carry a color per point ({} P X magenta x y z) instead of on the
    list header (which has none) -- score-coded magenta/purple wedges. Each color becomes
    its own primitive; ignoring them rendered the wheels white."""
    text = ("@trianglelist {cablam_wheels} alpha=0.75\n"
            "{} P X magenta 0 0 0\n{} magenta 1 0 0\n{} magenta 1 1 0\n"
            "{} P X purple 0 0 0\n{} purple 0 1 0\n{} purple 0 0 1")
    prims = parse_kinemage(text)
    assert set(tuple(p["color"]) for p in prims) == set(
        [(255, 0, 255), (160, 32, 240)])
    assert all(p["kind"] == "triangles" and len(p["triangles"]) == 1 for p in prims)


def exercise_per_point_color_persists():
    """A per-point color applies to following points until the next color."""
    text = "@vectorlist {v} color= green\n{a} P red 0 0 0 {b} 1 1 1 {c} 2 2 2"
    prims = parse_kinemage(text)
    assert len(prims) == 1 and prims[0]["color"] == [255, 0, 0]   # red, not list green
    assert len(prims[0]["segments"]) == 2


def exercise_unknown_color_and_empty():
    assert parse_kinemage("") == []
    assert parse_kinemage(
        "@vectorlist {v} color= chartreuse\n{a} P 0 0 0 {b} 1 1 1") == [
        {"kind": "vectors", "name": "v", "color": [255, 255, 255], "width": None,
         "segments": [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]}]


def exercise_malformed_markup_is_rejected_not_silently_drawn():
    """The parser is an input boundary too: a NaN coordinate or bad display value
    must not become a wire payload the mesh code drops without saying why."""
    for text in (
        None,
        "@dotlist {x}\n{a} 0 1 nan",
        "@dotlist {x}\n{a} 0 1 2 3",
        "@balllist {x}\n{a} r=nan 0 1 2",
        "@balllist {x}\n{a} r=-1 0 1 2",
        "@vectorlist {x} alpha=nan\n{a} P 0 0 0 {b} 1 1 1",
        "@vectorlist {x} alpha=2\n{a} P 0 0 0 {b} 1 1 1",
        "@vectorlist {x} width=wide\n{a} P 0 0 0 {b} 1 1 1",
        "@vectorlist {x} width=0\n{a} P 0 0 0 {b} 1 1 1",
        "@dotlist {x}\n{a} bogus",
        "@dotlist {x}\n{a} width=wide 0 1 2",
        "@dotlist {x}\n{a} width=0 0 1 2",
        "@dotlist {x}\nnot-a-point",
        "@dotlist {x}\n{}",
        "@dotlist {x}\n{a} 1 2 3\n\0",
    ):
        with raises(ValueError):
            parse_kinemage(text)


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
