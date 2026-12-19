"""Frontend helpers, run under node against independent references.

``cropGrid`` and ``decimateGrid`` (frontend/src/live.ts) are what make a level change on
a color-by-resolution map cheap: contouring visits only the sub-box holding voxels at or
above the level (12.7x fewer voxels at EMD-53478's deposited level), and slider drags
preview from a 2x-decimated copy (8x fewer even when the crop cannot help). An indexing
mistake in either would not fail loudly -- it would draw the surface subtly wrong or in
the wrong place -- so their arithmetic is asserted in frontend/src/localres-grids.test.ts
against independently-written traversals. ``camera-lock.test.ts`` guards the partial
props object that locks a restored camera without re-writing its radius, and
``live-wire.test.ts`` checks malformed binary/index payloads before allocation or scene
work. All run the only way frontend code can run here: bundled by the vendored esbuild,
executed by node.

Skips cleanly when the frontend toolchain is absent (an installed package, or a checkout
that never ran `npm ci`), same as the GUI tests skip without Qt.
"""

from __future__ import absolute_import, division, print_function

import os
import shutil
import glob
import subprocess
import sys
import tempfile

from pxviewer.regression.tst_utils import _exercise_selected, skip

_here = os.path.dirname(os.path.abspath(__file__))
_frontend = os.path.abspath(os.path.join(_here, os.pardir, os.pardir, os.pardir, "frontend"))
# The vendored binary for whichever platform npm installed: @esbuild/<os>-<arch>/bin/esbuild,
# or @esbuild/win32-<arch>/esbuild.exe on Windows (as scripts/build_frontend.sh finds it).
_vendored = os.path.join(_frontend, "node_modules", "@esbuild", "*")
_esbuild = next(iter(sorted(glob.glob(os.path.join(_vendored, "bin", "esbuild"))
                            + glob.glob(os.path.join(_vendored, "esbuild.exe")))), "")
if not os.path.isdir(_frontend):
    skip("no frontend/ in this tree (installed package)")
for _test in ("localres-grids.test.ts", "camera-lock.test.ts", "live-wire.test.ts",
              "structure-visible.test.ts"):
    if not os.path.isfile(os.path.join(_frontend, "src", _test)):
        skip(f"frontend test {_test} not present")
node = shutil.which("node")
if node is None:
    skip("node not on PATH (environment.yml provides it)")
if not os.path.isfile(_esbuild):
    # The vendored binary is platform-specific; fall back to any esbuild on PATH.
    _esbuild = shutil.which("esbuild") or ""
    if not _esbuild:
        skip("no esbuild (run `npm ci` in frontend/)")


def _run_frontend_test(source, marker):
    with tempfile.TemporaryDirectory() as work:
        bundle = os.path.join(work, source.replace(".ts", ".js"))
        subprocess.run(
            [_esbuild, os.path.join(_frontend, "src", source),
             "--bundle", "--platform=node", "--outfile=" + bundle],
            check=True, capture_output=True, cwd=_frontend)
        result = subprocess.run([node, bundle], capture_output=True, text=True)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        assert result.returncode == 0, f"{source} assertions failed under node"
        assert marker in result.stdout


def exercise_the_grid_helpers_match_their_references():
    _run_frontend_test("localres-grids.test.ts", "OK (grid helpers)")


def exercise_the_camera_lock_sends_only_the_flag():
    _run_frontend_test("camera-lock.test.ts", "OK (camera lock)")


def exercise_malformed_live_wire_payloads_are_dropped():
    _run_frontend_test("live-wire.test.ts", "OK (live wire boundaries)")


def exercise_hiding_a_model_leaves_the_colored_map_alone():
    _run_frontend_test("structure-visible.test.ts", "OK (structure visibility)")


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
