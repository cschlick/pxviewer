"""Cis/twisted peptide validation via mmtbx's omegalyze.

Run omegalyze over the model's hierarchy, turn every residue into a table row,
and drop a marker on each non-trans peptide's anchor position. Cis-prolines,
cis-nonprolines, and twisted peptides each get a distinct marker color.
Mirror ramachandran.py's shape.
"""

from __future__ import annotations

from typing import Any

from . import (
    ValidationResult, _count, _fmt as _format, _hierarchy, _kinemage_text,
    _result_rows, _text, register,
)
from ..kinemage import parse_kinemage

COLUMNS = ["chain", "resid", "res", "omega", "type"]


def _fmt(value: Any, ndigits: int) -> str:
    """Format an angle to ``ndigits`` decimals, blank when None."""
    return _format(value, ndigits, "residue value")


@register("omegalyze", "Cis/twisted peptides")
def run(model: Any) -> ValidationResult:
    from mmtbx.validation import omegalyze

    result = omegalyze.omegalyze(
        pdb_hierarchy=_hierarchy(model), nontrans_only=False
    )
    result_rows = _result_rows(result, "omegalyze result")
    known_types = {omegalyze.OMEGALYZE_TRANS, omegalyze.OMEGALYZE_CIS,
                   omegalyze.OMEGALYZE_TWISTED}

    rows = []
    for i, res in enumerate(result_rows):
        omega_type = getattr(res, "omega_type", None)
        if isinstance(omega_type, bool) or not isinstance(omega_type, int) or \
                omega_type not in known_types:
            raise ValueError(f"omegalyze row {i} has unknown type {omega_type!r}")
        resname = _text(getattr(res, "resname", None),
                        f"omegalyze row {i} residue name")
        if omega_type == omegalyze.OMEGALYZE_TWISTED:
            kind = "twisted"
        elif omega_type == omegalyze.OMEGALYZE_CIS:
            kind = "cis-Pro" if resname.strip() == "PRO" else "cis-nonPro"
        else:
            kind = "trans"

        rows.append([
            _text(getattr(res, "chain_id", None), f"omegalyze row {i} chain"),
            _text(getattr(res, "resid", None), f"omegalyze row {i} residue id"),
            resname,
            _format(getattr(res, "omega", None), 1,
                    f"omegalyze row {i} omega"),
            kind,
        ])

    kinemage = _kinemage_text(result)
    summary = (
        f"{_count(result, 'n_cis_proline')} cis-Pro, "
        f"{_count(result, 'n_cis_general')} cis-nonPro, "
        f"{_count(result, 'n_twisted_general')} twisted"
    )
    return ValidationResult(
        key="omegalyze",
        title="Cis/twisted peptides",
        columns=COLUMNS,
        rows=rows,
        markup=parse_kinemage(kinemage),  # filled cis/twisted triangles
        summary=summary,
        tab="Omega",
        notes=(
            "omega is the peptide bond's dihedral in degrees: about 180 is trans, about "
            "0 is cis, and anything between is twisted. Cis non-proline and twisted "
            "peptides are rare enough to be worth checking."
        ),
    )
