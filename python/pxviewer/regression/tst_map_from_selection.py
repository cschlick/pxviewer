"""Map-from-selection: generated density over the selected atoms.

The feature is one click in Map tools (or ``app.generate_map_from_selection``):
a Gaussian at each selected atom, weighted by electrons x occupancy and blurred
to a nominal resolution -- a molmap-style generated map that lands on the
selection's own coordinates. These exercises pin both the grid math (peak on
the heavy atom, exact origin/spacing convention, guard rails) and the app path
(select -> generate -> a real volume object that renders).
"""

from __future__ import absolute_import, division, print_function

import sys

from pxviewer.regression.tst_utils import data_path, _exercise_selected, have, skip

if not have("numpy"):
    skip("numpy not available")

import numpy as np  # noqa: E402


def exercise_gaussian_grid_places_peaks_on_the_sites():
    """Peak sits on the heavier atom; grid vertex (origin+i)*spacing is the
    cartesian convention VolumeData.from_numpy consumes."""
    from pxviewer.volume_io import gaussian_grid_from_sites

    g, sp, org = gaussian_grid_from_sites(
        np.array([[0., 0., 0.], [10., 0., 0.]]),
        np.array([1., 8.]), resolution=4.0, spacing=1.0, padding=5.0)
    peak = np.unravel_index(np.argmax(g), g.shape)
    pos = (np.asarray(org) + np.asarray(peak)) * np.asarray(sp)
    assert np.allclose(pos, [10., 0., 0.]), f"peak at {pos}, expected [10,0,0]"
    i0 = np.rint(-np.asarray(org)).astype(int)   # voxel of the atom at origin
    assert abs(g[tuple(i0)] - 1.0) < 0.05, g[tuple(i0)]

    # default spacing is resolution/3
    _, sp2, _ = gaussian_grid_from_sites(np.array([[0., 0., 0.]]),
                                         resolution=3.0, padding=2.0)
    assert abs(sp2[0] - 1.0) < 1e-9, sp2


def exercise_gaussian_grid_validates_input():
    from pxviewer.volume_io import gaussian_grid_from_sites

    for sites in (np.zeros((0, 3)), np.zeros((3, 2)),
                  np.array([[np.nan, 0., 0.]])):
        try:
            gaussian_grid_from_sites(sites)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad sites accepted: {sites!r}")
    try:
        gaussian_grid_from_sites(np.zeros((1, 3)), resolution=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("nonpositive resolution accepted")
    try:  # 2000 A box at 0.1 A spacing -> way over the voxel cap
        gaussian_grid_from_sites(np.array([[0., 0., 0.], [2000., 0., 0.]]),
                                 spacing=0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("absurd grid not refused")


def exercise_generate_map_from_selection_in_app():
    """Select one atom, generate the map, and the rendered density's peak must
    sit where that atom is -- the whole point of the feature."""
    from pxviewer.regression.visual.harness import (
        dispose, make_app, pump, settle, wait_viewer)

    app = make_app()
    try:
        wait_viewer(app)
        app.load_file(data_path("zn_site.pdb"))
        pump(until=lambda: len(app._models) >= 1, timeout=90)
        settle(1.0)
        session = app._control_session()

        n = app.select_by_expression(
            "element ZN", focus=False, clip=False, context=False)
        assert n == 1, n
        xyz = session.model.get_sites_cart().as_numpy_array()
        zn_i = [i for i, a in enumerate(session.model.get_hierarchy().atoms())
                if a.element.strip() == "ZN"][0]
        zn = xyz[zn_i]

        vid = app.generate_map_from_selection(
            resolution=4.0, spacing=1.0, padding=5.0)
        entry = [v for v in app._volumes if v["id"] == vid]
        assert entry, f"{vid} not registered"
        data = entry[0]["data"]
        arr = data.array
        peak = np.unravel_index(np.argmax(arr), arr.shape)
        peak_pos = (np.asarray(data.origin) + np.asarray(peak)) * \
            np.asarray(data.pixel_sizes)
        assert np.linalg.norm(peak_pos - zn) <= 1.5, (
            f"map peak at {np.round(peak_pos, 2)}, Zn at {np.round(zn, 2)}")

        settle(3.0)
        session.set_background("#ffffff")
        settle(0.5)
        shot = bytes(session.screenshot())
        import io
        from PIL import Image
        img = np.asarray(Image.open(io.BytesIO(shot)).convert("RGB"),
                         dtype=np.int64)
        nonwhite = int((img.sum(axis=2) < 720).sum())
        assert nonwhite > 5_000, f"generated map not rendering: {nonwhite} px"
    finally:
        dispose(app)


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
