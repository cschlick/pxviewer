"""Symmetry-mate ghost rows (SYMMETRY_MATES.md, phase 1 substrate).

Covers the LiveSession machinery without a viewer: fractional-space
derivation, special-position/coincidence folding, wire-identity invariants
(sequential _atom_site.id, ASU/ghost boundary), the ``symmetry_mate``
selection predicate, push-time re-derivation, and clear.
"""

from __future__ import absolute_import, division, print_function

import struct
import sys

from libtbx.test_utils import raises

from pxviewer.regression.tst_utils import (data_path, _exercise_selected,
    have, skip)

if not have("iotbx.data_manager", "numpy", "websockets"):
    skip("iotbx.data_manager / numpy / websockets not available")

import numpy as np                                    # noqa: E402

from pxviewer.cctbx_io import read_model              # noqa: E402
from pxviewer.live import LiveSession                 # noqa: E402

UBIQUITIN = data_path("1ubq.pdb")                     # P 21 21 21

# Two atoms: B sits exactly where op 1 of P 21 21 21 (x+1/2,-y+1/2,-z) sends A
# in a 20x20x20 cell — A(5,5,5) -> (15,5,-5). Used to prove a mate landing
# on an existing site folds onto it instead of duplicating it.
_FOLD_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 21 21 21    1
ATOM      1  CA  ALA A   1       5.000   5.000   5.000  1.00 10.00           C
ATOM      2  CA  ALA A   2      15.000   5.000  -5.000  1.00 10.00           C
END
"""

# Three atoms: C(-4.5,5,-5) has no ASU neighbor, but its image under op 1
# lands at (5.5,5,5) — 0.5 A from A: a bond that exists only across the
# crystallographic boundary, the pair_sym_table edge the surgical scope
# materializes. B is still A's own image (fold case).
_BOND_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 21 21 21    1
ATOM      1  CA  ALA A   1       5.000   5.000   5.000  1.00 10.00           C
ATOM      2  CA  ALA A   2      15.000   5.000  -5.000  1.00 10.00           C
ATOM      3  CA  ALA A   3      -4.500   5.000  -5.000  1.00 10.00           C
END
"""

# An N-CA pair: the only bond in the ASU is intra-residue. Under op 1 both
# atoms ghost to an empty region, so the mate's internal connectivity is
# purely the image of the ASU bond — not a pair-table cross edge.
_PAIR_PDB = """\
CRYST1   20.000   20.000   20.000  90.00  90.00  90.00 P 21 21 21    1
ATOM      1  N   ALA A   1       5.000   5.000   5.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       6.450   5.000   5.000  1.00 10.00           C
END
"""


def _session(pdb_text=None, path=None):
    if path is not None:
        return LiveSession.from_model_file(path)
    from iotbx.data_manager import DataManager
    dm = DataManager()
    return LiveSession.from_cctbx_model(dm.get_model(dm.process_model_str("t", pdb_text)))


def _expected_mate(session, source, op_xyz):
    """Independent derivation: fractionalize -> apply rt -> orthogonalize."""
    from cctbx import sgtbx
    from scitbx.array_family import flex
    model = session._data.model
    uc = model.crystal_symmetry().unit_cell()
    rt = sgtbx.rt_mx(op_xyz)
    sites = model.get_sites_cart()
    frac = uc.fractionalize(flex.vec3_double([tuple(sites[source])]))
    return np.asarray(uc.orthogonalize(flex.vec3_double([rt * frac[0]]))[0])


def exercise_mate_rows_derive_in_fractional_space():
    session = _session(path=UBIQUITIN)
    n0 = session.model_atom_count
    ghosts = session.add_symmetry_mates(ops=[1], sources=range(8))
    assert len(ghosts) == 8
    assert ghosts == list(range(n0, n0 + 8))
    assert session._n_atoms == n0 + 8
    model = session._data.model
    op = list(model.crystal_symmetry().space_group().smx())[1]
    arrs = session._data.arrays
    for g, s in zip(ghosts, range(8)):
        expected = _expected_mate(session, s, op.as_xyz())
        actual = np.array([arrs.x[g], arrs.y[g], arrs.z[g]])
        assert np.allclose(actual, expected, atol=1e-3), \
            f"ghost {g} at {actual}, expected {expected}"
        # chemistry identity is the source's; id continues the sequence
        assert arrs.name[g] == arrs.name[s]
        assert arrs.chain[g] == arrs.chain[s]
        assert arrs.resseq[g] == arrs.resseq[s]
        assert arrs.id[g] == g + 1
        info = session.mate_info(g)
        assert info["source"] == s and info["label"] == "2_555", info
    assert session.mate_info(0) is None


def exercise_mate_folds_onto_coincident_site():
    session = _session(pdb_text=_FOLD_PDB)
    # A's mate under op 1 lands on B — no ghost may be materialized.
    assert session.add_symmetry_mates(ops=[1], sources=[0]) == []
    assert session.mate_indices() == []
    # B's mate under the same op is a genuinely new site — one ghost.
    ghosts = session.add_symmetry_mates(ops=[1], sources=[1])
    assert len(ghosts) == 1
    # Repeating a request folds onto the already-materialized ghost.
    assert session.add_symmetry_mates(ops=[1], sources=[1]) == []
    assert session.mate_indices() == ghosts


def exercise_mate_ops_default_and_labels():
    session = _session(path=UBIQUITIN)
    ghosts = session.add_symmetry_mates(sources=[0, 1, 2])
    labels = [session.mate_info(g)["label"] for g in ghosts]
    # P 21 21 21: three non-identity ops, all PDB-numbered. Ghosts append
    # per-op — every source under op 1, then op 2, then op 3.
    assert labels == ["2_555"] * 3 + ["3_555"] * 3 + ["4_555"] * 3, labels
    # String ops parse through sgtbx.rt_mx.
    g2 = session.add_symmetry_mates(ops="-x+1/2,-y,z+1/2", sources=[3])
    assert len(g2) == 1


def exercise_mate_predicate():
    session = _session(path=UBIQUITIN)
    ghosts = session.add_symmetry_mates(ops=[1], sources=range(6))
    got = session.select_by(selection="symmetry_mate").indices
    assert got == ghosts
    # Plain selectors stay ASU-only; the predicate scopes to ghost sources.
    ca_ghosts = session.select_by(
        selection="name CA and symmetry_mate").indices
    src_names = [session._data.arrays.name[i] for i in range(6)]
    expected = [g for g, s in zip(ghosts, range(6)) if src_names[s] == "CA"]
    assert ca_ghosts == expected
    assert session.select_by(selection="not symmetry_mate").indices == \
        list(range(session.model_atom_count))
    assert session.select_by(selection="name CA and not symmetry_mate").indices == \
        session.select_by(selection="name CA").indices
    with raises(ValueError):
        session.select_by(selection="symmetry_mate and symmetry_mate")


def exercise_push_rederives_ghost_rows():
    session = _session(pdb_text=_FOLD_PDB)
    ghosts = session.add_symmetry_mates(ops=[1], sources=[0, 1])
    assert len(ghosts) == 1  # A's mate folded onto B
    moved = np.array([[12.0, 5.0, 5.0], [15.0, 5.0, -5.0]])
    session.push(moved)  # model-atom frame: ghost row re-derived
    arrs = session._data.arrays
    expected = _expected_mate(session, 1, "x+1/2,-y+1/2,-z")
    # source B did not move, so its ghost position is unchanged by derivation
    assert np.allclose([arrs.x[ghosts[0]], arrs.y[ghosts[0]], arrs.z[ghosts[0]]],
                       expected, atol=1e-3)
    # A wire-length frame is respected verbatim.
    full = np.vstack([moved, [[5.0, 5.0, 5.0]]])
    session.push(full)
    assert arrs.x[ghosts[0]] == 5.0
    # changed= sources pull their ghosts into the delta; ghosts are refused.
    session.push(moved, changed=[0])
    with raises(ValueError):
        session.push(moved, changed=[ghosts[0]])


def exercise_clear_mates_restores_asu():
    session = _session(path=UBIQUITIN)
    n0 = session.model_atom_count
    session.add_symmetry_mates(sources=range(4))
    assert session._n_atoms == n0 + 12
    assert session.clear_symmetry_mates() == n0
    assert session.mate_indices() == []
    assert session._n_atoms == n0
    assert list(session._data.arrays.id) == list(range(1, n0 + 1))
    session.push(np.zeros((n0, 3)))  # model-length frames valid again
    assert session.clear_symmetry_mates() == n0  # second clear is a no-op


def exercise_mates_require_crystal_symmetry():
    session = LiveSession.from_sites([[0, 0, 0], [1, 0, 0]])
    with raises(ValueError):
        session.add_symmetry_mates()


def exercise_wire_bonds_serialize_cctbx_connectivity():
    """The topology's _pxviewer_bond is cctbx's bond graph, not the renderer's
    guess: restraint proxies become intra-ASU rows, and a cross-boundary edge
    becomes a real (i, ghost) row once its mate is on screen."""
    from pxviewer import bcif

    def bonds(s):
        b = bcif.decode(s._topology)["PXVIEWER"]["_pxviewer_bond"]
        return sorted(zip(b["atom_1"], b["atom_2"], b["type_id"]))

    # zn_site carries metal-coordination proxies (origin 3 -> 'metalc').
    zn = _session(path=data_path("zn_site.pdb"))
    rows = bonds(zn)
    assert len(rows) == 33, rows
    assert sum(1 for r in rows if r[2] == "metalc") == 3
    assert sum(1 for r in rows if r[2] == "covale") == 30

    # _BOND_PDB: atom 0 and the op-1 image of atom 2 sit 0.5 A apart — the
    # pair table calls them neighbors, but proximity is not a restraint.
    # Materializing the mate must draw nothing: only bond_proxies.asu crosses
    # the boundary, and pdb_interpretation put nothing there.
    session = _session(pdb_text=_BOND_PDB)
    assert bonds(session) == []
    ghosts = session.add_symmetry_mates(ops=[1], sources=[2])
    assert bonds(session) == []

    # Restraint the same pair through a symmetry_operation edit — now it is a
    # real asu proxy, and the drawn bond is restraint-backed.
    from pxviewer import edits
    model = session._data.model
    scope = edits.get_edits(model)
    e = edits.edits_from_phil('''geometry_restraints.edits {
      bond {
        action = *add delete change
        atom_selection_1 = resid 1 and name CA
        atom_selection_2 = resid 3 and name CA
        symmetry_operation = "x+1/2,-y+1/2,-z"
        distance_ideal = 2.0
        sigma = 0.02
      }
    }''', model)
    scope.bond = list(scope.bond) + [e.bond[0]]
    edits.set_edits(model, scope)
    edits.build_restraints(model, force=True)
    session._retopologize()
    # origin 4 (user edit) serializes as 'custm' — drawn dashed, like other
    # non-monomer restraints.
    assert bonds(session) == [(0, ghosts[0], "custm")]
    # And it is gone again when the mates are.
    session.clear_symmetry_mates()
    assert bonds(session) == []


def exercise_public_topology_and_reload_surface():
    """The public mirrors a scripted driver needs: session.bonds() exposes the
    restraint topology _wire_bonds serializes, and session.reloading reports the
    navigation gap begin_reload opens for queued sends."""
    session = _session(pdb_text=_PAIR_PDB)
    assert session.bonds() == session._wire_bonds() == [(0, 1, "covale")]
    session.set_bond_source("infer")
    assert session.bonds() is None  # infer: no restraint topology to report
    session.set_bond_source("cctbx")
    assert not session.reloading
    session.begin_reload()
    assert session.reloading


def exercise_wire_bonds_folds_emit_asu_rows():
    """A restraint whose mate folded onto an existing site resolves to that
    site — and if the fold site is the restraint's own i, the degenerate
    self-row must be dropped rather than emitted."""
    from pxviewer import bcif

    def bonds(s):
        b = bcif.decode(s._topology)["PXVIEWER"]["_pxviewer_bond"]
        return sorted(zip(b["atom_1"], b["atom_2"], b["type_id"]))

    session = _session(pdb_text=_BOND_PDB)
    # A's op-1 image lands exactly on B's site. A restraint
    # (resid 2 -> resid 1 image under op 1) is then i == folded target — the
    # distance is literally 0 — and must produce no row.
    from pxviewer import edits
    model = session._data.model
    scope = edits.get_edits(model)
    e = edits.edits_from_phil('''geometry_restraints.edits {
      bond {
        action = *add delete change
        atom_selection_1 = resid 2 and name CA
        atom_selection_2 = resid 1 and name CA
        symmetry_operation = "x+1/2,-y+1/2,-z"
        distance_ideal = 2.0
        sigma = 0.02
      }
    }''', model)
    scope.bond = list(scope.bond) + list(e.bond)
    edits.set_edits(model, scope)
    edits.build_restraints(model, force=True)
    assert session.add_symmetry_mates(ops=[1], sources=[0]) == []
    assert session._mate_folded == {(0, "x+1/2,-y+1/2,-z"): 1}
    assert bonds(session) == []


def exercise_bond_source_toggles_the_category():
    """bond_source is the API escape hatch for comparison figures: "infer"
    drops _pxviewer_bond from the topology entirely (Mol* falls back to its
    own heuristics), "cctbx" restores it. No GUI surface may expose it."""
    from pxviewer import bcif

    session = _session(pdb_text=_PAIR_PDB)
    cat = lambda: bcif.decode(session._topology)["PXVIEWER"].get("_pxviewer_bond")
    assert list(cat()["type_id"]) == ["covale"]
    assert session.set_bond_source("infer") == "infer"
    assert cat() is None
    assert session.set_bond_source("infer") == "infer"  # idempotent
    assert session.set_bond_source("cctbx") == "cctbx"
    assert list(cat()["type_id"]) == ["covale"]
    with raises(ValueError):
        session.set_bond_source("molstar")


def exercise_wire_bonds_image_asu_connectivity():
    """Expanding a mate is expanding an ASU: its internal bonds ride along as
    images of the ASU rows — otherwise the partner renders atoms but no sticks
    (Mol* inference is off wherever _pxviewer_bond exists)."""
    from pxviewer import bcif

    def bonds(s):
        b = bcif.decode(s._topology)["PXVIEWER"]["_pxviewer_bond"]
        return sorted(zip(b["atom_1"], b["atom_2"], b["type_id"]))

    session = _session(pdb_text=_PAIR_PDB)
    assert bonds(session) == [(0, 1, "covale")]
    ghosts = session.add_symmetry_mates(ops=[1], sources=[0, 1])
    assert ghosts == [2, 3]
    rows = bonds(session)
    # The ASU row plus its op-1 image between the ghost endpoints.
    assert (0, 1, "covale") in rows and (2, 3, "covale") in rows, rows
    assert all(a < 4 and b < 4 for a, b, _ in rows), rows


def exercise_show_symmetry_mates_surgical_in_app():
    """The user flow the feature exists for: select an atom, show the mates
    that bond to it, and the partner residue materializes as ghost rows —
    here C's image under op 1, sitting 0.5 A off the selected atom."""
    import tempfile
    from pxviewer.regression.visual.harness import (
        dispose, make_app, pump, settle, wait_viewer)

    f = tempfile.NamedTemporaryFile(
        mode="w", suffix=".pdb", prefix="pxv-mate-", delete=False)
    f.write(_BOND_PDB)
    f.close()
    app = make_app()
    try:
        wait_viewer(app)
        app.load_file(f.name)
        pump(until=lambda: len(app._models) >= 1, timeout=90)
        settle(1.0)
        mid = app._models[0]["id"]
        session = app.session_for(mid)

        bonds = app.cross_symmetry_bonds(mid)
        by_op = {(b["i"], b["j"], b["op"]) for b in bonds}
        assert (0, 2, "x+1/2,-y+1/2,-z") in by_op, by_op

        result = app.show_symmetry_mates(mid, around=[0])
        assert result["ghosts"] >= 1, result
        arrs = session._data.arrays
        ghost = result["indices"][0]
        pos = np.array([arrs.x[ghost], arrs.y[ghost], arrs.z[ghost]])
        assert np.allclose(pos, [5.5, 5.0, 5.0], atol=0.05), pos
        assert session.mate_info(ghost)["source"] == 2  # C's whole residue

        # The bonded row now resolves the ghost endpoint.
        bonds = app.cross_symmetry_bonds(mid)
        edge = [b for b in bonds
                if (b["i"], b["j"]) == (0, 2)][0]
        assert edge["j_ghost"] == ghost, edge

        out = app.hide_symmetry_mates(mid)
        assert out["atoms"] == 3 and session.mate_indices() == []
        settle(0.5)
    finally:
        dispose(app)


def exercise_nonbonded_contacts_scoped_and_cross_boundary():
    """The computed nonbonded channel: cctbx's close-neighbor bookkeeping drawn
    as contacts — scoped (sphere/selection/cross_only), ghost-resolved, and
    kept strictly out of the restraint topology."""
    zn = _session(path=data_path("zn_site.pdb"))
    xyz = np.asarray(zn._data.coords)
    zni = next(i for i, a in enumerate(zn.model.get_hierarchy().atoms())
               if a.element.strip() == "ZN")
    rows = zn.nonbonded_pairs(center=xyz[zni], radius=4.0)
    assert rows and all(r["op"] is None for r in rows)
    assert any(r["a"] == zni or r["b"] == zni for r in rows)
    # A pair survives on ONE endpoint in the sphere; distances are current.
    sel_rows = zn.nonbonded_pairs(selection=[zni])
    assert 0 < len(sel_rows) < len(rows)
    assert all(r["a"] == zni or r["b"] == zni for r in sel_rows)
    with raises(ValueError):
        zn.nonbonded_pairs(center=xyz[zni])          # a center needs a radius
    with raises(ValueError):
        zn.nonbonded_pairs(center=xyz[zni], radius=0)
    # Draw / report / clear is stored state replayed to late clients — and
    # never restraint topology.
    drawn = zn.set_nonbonded(selection=[zni])
    assert zn.nonbonded() == drawn
    assert zn._nonbonded == [{"a": r["a"], "b": r["b"]} for r in drawn]
    assert all(tuple(sorted((r["a"], r["b"]))) not in
               {(min(a, b), max(a, b)) for a, b, _ in zn.bonds()}
               for r in drawn)
    zn.clear_nonbonded()
    assert zn.nonbonded() == [] and zn._nonbonded == []

    # _BOND_PDB: A sits 0.5 A off C's op-1 image — cctbx tracks the contact
    # across the boundary; it draws once the mate is a ghost row, never as a
    # bond (the suite's restraint edge proves the OTHER direction).
    session = _session(pdb_text=_BOND_PDB)
    assert session.nonbonded_pairs(cross_only=True) == []   # no mate, no row
    ghosts = session.add_symmetry_mates(ops=[1], sources=[2])
    rows = session.nonbonded_pairs(cross_only=True)
    cross = [r for r in rows if (r["a"], r["b"]) == (0, ghosts[0])]
    assert len(cross) == 1, rows
    r = cross[0]
    assert abs(r["distance"] - 0.5) < 0.05, r
    assert r["op"] == "x+1/2,-y+1/2,-z", r
    assert session.bonds() == []
    # Dropping the mates drops the overlay whose endpoint was a ghost.
    session.set_nonbonded(cross_only=True)
    assert session.nonbonded()
    session.clear_symmetry_mates()
    assert session.nonbonded() == [] and session._nonbonded == []


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
