"""Visual regression: generated maps must stay rendered across downsample
round-trips.

Reported bug: on a generated density map, switching the display to the full
grid ("Downsample: Full") left the viewport empty -- the volume was registered
but drew nothing. The plain-surface path swaps the scene's served file between
the decimated copy and the full map on every factor change, so a missing or
stale file makes exactly that symptom: invisible at full res, visible while
decimated.

The fixture is an oversized generated map (256^3 > 2^23 voxels), so the auto
decimator engages on load -- the same state the report came from. Screenshots
count non-background pixels: a rendered isosurface is tens of thousands of
pixels on the white field; an invisible map is hundreds.
"""

from __future__ import absolute_import, division, print_function

import io
import sys

from pxviewer.regression.tst_utils import _exercise_selected, have, skip

if not have("numpy", "PIL"):
    skip("numpy / PIL not available")

import numpy as np  # noqa: E402


def _rendered_px(png_bytes) -> int:
    """Non-near-white pixels in the viewport shot -- the rendered isosurface."""
    from PIL import Image

    img = np.asarray(Image.open(io.BytesIO(bytes(png_bytes))).convert("RGB"),
                     dtype=np.int64)
    return int((img.sum(axis=2) < 720).sum())


def _big_blob():
    x = np.linspace(-1.0, 1.0, 256)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / 0.08).astype(np.float32)


def exercise_generated_map_stays_visible_to_full_and_back():
    """Load an oversized generated map (auto-decimated), switch to Full, then
    back -- the isosurface must be on screen at every step. The failure mode is
    an empty viewport, which is a pixel-count check, not an opinion."""
    from pxviewer.regression.visual.harness import (
        _call_session, dispose, make_app, pump, settle, wait_viewer)

    app = make_app()
    try:
        wait_viewer(app)
        from pxviewer.volume_io import VolumeData
        app._add_volume(VolumeData.from_numpy(_big_blob(), name="biggen"),
                        "gen: big")
        pump(until=lambda: len(app._volumes) >= 1, timeout=60)
        settle(4.0)
        session = app._control_session()
        session.set_background("#ffffff")
        settle(0.5)

        vid = app._volumes[0]["id"]
        assert app._volumes[0]["localres_downsample"] == 2, (
            "256^3 map should auto-decimate to factor 2")

        for factor in (2, 1, 2, 1):
            if factor != app._volumes[0]["localres_downsample"]:
                app.set_volume_downsample(vid, factor)
            settle(4.0)
            shot = _call_session(app, "screenshot", 30)
            px = _rendered_px(shot)
            assert px > 5_000, (
                f"volume invisible at downsample={factor}: only {px} "
                "non-background pixels rendered")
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
