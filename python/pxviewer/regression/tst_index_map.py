"""Wire-index <-> element-index identity across the Mol* parse boundary.

The live protocol addresses atoms positionally: session index i is row i of the
topology's ``_atom_site`` table (see ATOM_IDENTITY_CONTRACT in live.py). Mol*
does NOT promise to keep that order -- ``sortAtomSite`` re-buckets rows by
(entity, asym, seq) during mmCIF parsing, so on any file not already in that
order the renderer's element index diverges from the wire index. Every
index-addressed verb -- selections, highlights, focus, measurements,
interactions, clash pairs, per-atom attributes, and clicks reported back --
then silently acts on the wrong atoms. On 1LNF (real heterogen block) 185 of
2633 atoms moved, enough for a 1.98 A Zn--NE2 distance primitive to draw
12.03 A across the scene.

The frontend rebuilds the permutation from ``_atom_site.id``, which the
encoder writes sequential in wire order and Mol* preserves on
``atomicConformation.atomId``. These exercises pin both halves:

  * the server-side invariant (``_atom_site.id`` is sequential -- if it ever
    isn't, the map silently degrades to identity and the bug returns), and
  * the end-to-end behavior (index-addressed verbs land on the right atoms
    through the real Mol* parse) on a fixture built to reorder.

``SCRAMBLED_PDB`` is deliberately hostile: one chain whose resseqs run
30, 10, 20, then waters at 9 and 3, then an unsequenced ion. Verified against
Mol*'s own parser (node + molstar/lib): 17 of 18 atoms reorder, so the index
map is exercised, not merely present. If a Mol* update ever stops reordering
it, the fixture degrades to an identity-map test -- still correct, just
shallower; the sequential-id exercise is what keeps the trap armed.
"""

from __future__ import absolute_import, division, print_function

import sys
import tempfile

from pxviewer.regression.tst_utils import data_path, _exercise_selected, have, skip

if not have("numpy", "iotbx.data_manager"):
    skip("numpy / iotbx.data_manager not available")

import numpy as np  # noqa: E402

from pxviewer import bcif  # noqa: E402
from pxviewer.live import LiveSession  # noqa: E402


SCRAMBLED_PDB = """\
ATOM      1  N   ALA A  30       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A  30       1.500   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A  30       1.500   1.500   0.000  1.00 10.00           C
ATOM      4  O   ALA A  30       1.500   2.500   0.000  1.00 10.00           O
ATOM      5  CB  ALA A  30       2.500   0.000   0.000  1.00 10.00           C
ATOM      6  N   GLY A  10      20.000   0.000   0.000  1.00 10.00           N
ATOM      7  CA  GLY A  10      21.500   0.000   0.000  1.00 10.00           C
ATOM      8  C   GLY A  10      21.500   1.500   0.000  1.00 10.00           C
ATOM      9  O   GLY A  10      21.500   2.500   0.000  1.00 10.00           O
ATOM     10  N   SER A  20      40.000   0.000   0.000  1.00 10.00           N
ATOM     11  CA  SER A  20      41.500   0.000   0.000  1.00 10.00           C
ATOM     12  C   SER A  20      41.500   1.500   0.000  1.00 10.00           C
ATOM     13  O   SER A  20      41.500   2.500   0.000  1.00 10.00           O
ATOM     14  CB  SER A  20      42.500   0.000   0.000  1.00 10.00           C
ATOM     15  OG  SER A  20      43.000   1.000   0.000  1.00 10.00           O
HETATM   16  O   HOH A   9      60.000   0.000   0.000  1.00 10.00           O
HETATM   17  O   HOH A   3      70.000   0.000   0.000  1.00 10.00           O
HETATM   18  ZN   ZN A 800      80.000   0.000   0.000  1.00 10.00          ZN
END
"""


def exercise_atom_site_id_column_is_sequential():
    """The frontend's index map reads ``atomicConformation.atomId`` and treats
    ``id - 1`` as the wire index. That is only sound while the encoder writes
    ``_atom_site.id`` as 1..n in row order -- assert it, on a plain model and
    on the altloc-rich one (the reordering class this whole path exists for).
    """
    for path in (
        _scrambled_path(),
        data_path("3nir.pdb"),
        data_path("1ubq.pdb"),
    ):
        session = LiveSession.from_model_file(path)
        block = bcif.decode(session._topology)["PXVIEWER"]
        ids = np.asarray(block["_atom_site"]["id"], dtype=np.int64)
        expected = np.arange(1, session._n_atoms + 1, dtype=np.int64)
        assert ids.shape == expected.shape, (path, ids.shape, expected.shape)
        assert (ids == expected).all(), (
            f"{path}: _atom_site.id is not sequential in wire order -- "
            "the frontend index map will degrade to identity")


def exercise_focus_lands_on_wire_indexed_atoms():
    """End to end through the real Mol* parse: for every atom of the scrambled
    model, ``focus`` must aim the camera at THAT atom's coordinates -- i.e. the
    wire index has to reach the right element, reorder or not.
    """
    from pxviewer.regression.visual.harness import (
        dispose, make_app, pump, settle, wait_viewer)

    app = make_app()
    try:
        wait_viewer(app)
        app.load_file(_scrambled_path())
        pump(until=lambda: len(app._models) >= 1, timeout=90)
        settle(1.0)
        session = app._control_session()
        xyz = session.model.get_sites_cart().as_numpy_array()
        n = session._n_atoms
        # the first focus follows the viewer's initial whole-scene framing --
        # its camera transition needs a beat before camera_state() is stable
        session.focus([0], distance=15.0)
        settle(1.8)
        for i in range(n):
            session.focus([i], distance=15.0)
            settle(0.9)
            state = session.camera_state()
            assert state is not None, f"no camera state after focus({i})"
            target = np.asarray(state["target"], dtype=float)
            assert np.allclose(target, xyz[i], atol=0.5), (
                f"focus({i}) aimed at {np.round(target, 2)}, "
                f"expected wire atom {i} at {np.round(xyz[i], 2)} -- "
                "wire->element index map is off")
    finally:
        dispose(app)


def exercise_select_then_focus_uses_the_same_map():
    """Selections resolve server-side but focus still ships raw indices to the
    viewer -- the same map must apply when a Selection object drives it."""
    from pxviewer.regression.visual.harness import (
        dispose, make_app, pump, settle, wait_viewer)

    app = make_app()
    try:
        wait_viewer(app)
        app.load_file(_scrambled_path())
        pump(until=lambda: len(app._models) >= 1, timeout=90)
        settle(1.0)
        session = app._control_session()
        xyz = session.model.get_sites_cart().as_numpy_array()
        # 'element ZN' is a single atom -- the last wire index, which the
        # scrambled parse also moves (to element 17 only because it has no
        # label_seq to sort by; on real files het atoms move plenty).
        sel = session.select_by(selection="element ZN")
        assert len(sel.indices) == 1
        # first focus on a fresh viewer: let the initial framing settle first
        session.focus([0], distance=15.0)
        settle(1.8)
        session.focus(sel, distance=15.0)
        settle(1.0)
        state = session.camera_state()
        target = np.asarray(state["target"], dtype=float)
        assert np.allclose(target, xyz[sel.indices[0]], atol=0.5), (
            f"selection-driven focus aimed at {np.round(target, 2)}, "
            f"expected {np.round(xyz[sel.indices[0]], 2)}")
    finally:
        dispose(app)


_scrambled_tmp = []


def _scrambled_path() -> str:
    if not _scrambled_tmp:
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=".pdb", prefix="pxv-scrambled-", delete=False)
        f.write(SCRAMBLED_PDB)
        f.close()
        _scrambled_tmp.append(f.name)
    return _scrambled_tmp[0]


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
