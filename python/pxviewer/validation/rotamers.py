"""Rotamer (side-chain chi angle) validation via mmtbx's rotalyze.

Run rotalyze over the model's hierarchy, turn every residue into a table row (its
rotamer name and up to four chi angles), and draw MolProbity's gold side-chain
markup on each outlier. rotalyze's own ``as_kinemage`` needs the PDB Chemical
Component Dictionary (absent here), so we draw the same gold side-chain bonds from
interatomic distance instead — same atoms, no extra reference data.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import (
    ValidationResult, _bool, _fmt as _format, _hierarchy, _nonnegative_int,
    _number, _result_rows, _sequence, _text, register,
)

_GOLD = (0xFF, 0xD7, 0x00)          # MolProbity gold for rotamer-outlier side chains
_MAINCHAIN = {"N", "C", "O", "OXT"}  # excluded so only the side chain (+ Ca-Cb) is drawn
_BOND_MAX = 1.9                      # A: heavy-atom covalent bond cutoff

COLUMNS = ["chain", "resid", "res", "rotamer", "chi1", "chi2", "chi3", "chi4", "score"]


def _xyz(value, label):
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite 3-vector") from exc
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"{label} must be a finite 3-vector")
    return point


def _outlier_ids(value):
    ids = set()
    for i, row in enumerate(_sequence(value, "outlier ids")):
        if isinstance(row, (str, bytes, bytearray)):
            raise ValueError(f"outlier id {i} must be a chain/residue pair")
        try:
            chain, resid = row
        except (TypeError, ValueError) as exc:
            raise ValueError(f"outlier id {i} must be a chain/residue pair") from exc
        ids.add((_text(chain, f"outlier id {i} chain").strip(),
                 _text(resid, f"outlier id {i} residue").strip()))
    return ids


def _sidechain_vectors(hierarchy, outlier_ids) -> list:
    """Gold line segments along each outlier residue's side-chain bonds, inferred
    from interatomic distance (Ca included so the Ca-Cb bond anchors the side chain)."""
    outlier_ids = _outlier_ids(outlier_ids)
    chains = getattr(hierarchy, "chains", None)
    if not callable(chains):
        raise ValueError("model hierarchy must provide chains()")
    segments = []
    for chain in chains():
        cid = _text(getattr(chain, "id", None), "chain id").strip()
        residue_groups = getattr(chain, "residue_groups", None)
        if not callable(residue_groups):
            raise ValueError("chain must provide residue_groups()")
        for rg in _sequence(residue_groups(), "residue groups"):
            resid = getattr(rg, "resid", None)
            atom_groups = getattr(rg, "atom_groups", None)
            if not callable(resid) or not callable(atom_groups):
                raise ValueError("residue group must provide resid() and atom_groups()")
            if (cid, _text(resid(), "residue id").strip()) not in outlier_ids:
                continue
            for ag in _sequence(atom_groups(), "atom groups"):
                atom_rows = getattr(ag, "atoms", None)
                if not callable(atom_rows):
                    raise ValueError("atom group must provide atoms()")
                atoms = []
                for atom in _sequence(atom_rows(), "atoms"):
                    element = _text(getattr(atom, "element", None),
                                    "atom element").strip().upper()
                    name = _text(getattr(atom, "name", None), "atom name").strip()
                    if element != "H" and (name == "CA" or name not in _MAINCHAIN):
                        atoms.append(_xyz(getattr(atom, "xyz", None), "atom xyz"))
                for i in range(len(atoms)):
                    for j in range(i + 1, len(atoms)):
                        if np.linalg.norm(atoms[i] - atoms[j]) < _BOND_MAX:
                            segments.append([atoms[i].tolist(), atoms[j].tolist()])
    return segments


def _fmt(value: Any, ndigits: int) -> str:
    """Format an angle/score to ``ndigits`` decimals, blank when None."""
    return _format(value, ndigits, "residue value")


def _chi(chi_angles: Any, index: int) -> str:
    """Format the ``index``-th chi angle, blank when absent or None."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("chi index must be a non-negative integer")
    if chi_angles is None:
        return ""
    if isinstance(chi_angles, (str, bytes, bytearray, dict)):
        raise ValueError("chi angles must be a sequence")
    try:
        angles = list(chi_angles)
    except TypeError as exc:
        raise ValueError("chi angles must be a sequence") from exc
    if index >= len(angles):
        return ""
    return _format(angles[index], 1, "chi angle")


@register("rotamers", "Rotamers")
def run(model: Any, analysis: Any = None) -> ValidationResult:
    # Shared with the hotspot score; see ramachandran.run for the rationale.
    from ..analysis import for_model

    result = for_model(model, analysis).rotalyze()
    result_rows = _result_rows(result, "rotalyze result")
    n_outliers = _nonnegative_int(
        getattr(result, "n_outliers", None), "rotalyze outlier count")
    favored = _number(
        getattr(result, "percent_favored", None),
        "rotalyze favored percentage", none=False)

    rows = []
    outlier_ids = []
    for i, res in enumerate(result_rows):
        chain = _text(getattr(res, "chain_id", None),
                      f"rotalyze row {i} chain").strip()
        resid = _text(getattr(res, "resid", None),
                      f"rotalyze row {i} residue id").strip()
        if _bool(getattr(res, "outlier", None),
                 f"rotalyze row {i} outlier flag"):
            outlier_ids.append((chain, resid))
        rows.append([
            chain,
            resid,
            _text(getattr(res, "resname", None),
                  f"rotalyze row {i} residue name"),
            _text(getattr(res, "rotamer_name", None),
                  f"rotalyze row {i} rotamer"),
            _chi(getattr(res, "chi_angles", None), 0),
            _chi(getattr(res, "chi_angles", None), 1),
            _chi(getattr(res, "chi_angles", None), 2),
            _chi(getattr(res, "chi_angles", None), 3),
            _format(getattr(res, "score", None), 2, f"rotalyze row {i} score"),
        ])

    segments = _sidechain_vectors(_hierarchy(model), outlier_ids)
    markup = [{"kind": "vectors", "color": list(_GOLD), "segments": segments}] if segments else []

    summary = f"{n_outliers} outliers, {favored:.1f}% favored"
    return ValidationResult(
        key="rotamers",
        title="Rotamers",
        columns=COLUMNS,
        rows=rows,
        markup=markup,
        summary=summary,
        tab="Rota",
        notes=(
            "chi1–chi4 are the side-chain dihedrals in degrees; rotamer names the "
            "nearest library conformation (or OUTLIER); score is the percentage of the "
            "rotamer distribution at that conformation — below 0.3% is an outlier, 2% "
            "or more favored."
        ),
    )
