"""C-beta deviation validation via mmtbx's cbetadev.

Run cbetadev over the model's hierarchy, turn every residue into a table row,
and draw a magenta displacement vector (Cbeta ideal -> observed) on each
outlier. Mirrors ``ramachandran.py``.
"""

from __future__ import annotations

from typing import Any

from . import (
    ValidationResult, _fmt as _format, _hierarchy, _kinemage_text,
    _nonnegative_int, _result_rows, _text, register,
)
from ..kinemage import parse_kinemage

COLUMNS = ["chain", "resid", "res", "deviation", "dihedral"]


def _fmt(value: Any, ndigits: int) -> str:
    """Format a distance/angle to ``ndigits`` decimals, blank when None."""
    return _format(value, ndigits, "residue value")


@register("cbetadev", "Cbeta deviation")
def run(model: Any) -> ValidationResult:
    from mmtbx.validation.cbetadev import cbetadev

    result = cbetadev(
        pdb_hierarchy=_hierarchy(model), outliers_only=False)
    result_rows = _result_rows(result, "cbetadev result")
    n_outliers = _nonnegative_int(
        getattr(result, "n_outliers", None), "cbetadev outlier count")

    rows = []
    for i, res in enumerate(result_rows):
        rows.append([
            _text(getattr(res, "chain_id", None), f"cbetadev row {i} chain"),
            _text(getattr(res, "resid", None), f"cbetadev row {i} residue id"),
            _text(getattr(res, "resname", None), f"cbetadev row {i} residue name"),
            _format(getattr(res, "deviation", None), 3,
                    f"cbetadev row {i} deviation"),
            _format(getattr(res, "dihedral_NABB", None), 1,
                    f"cbetadev row {i} dihedral"),
        ])

    kinemage = _kinemage_text(result)
    summary = f"{n_outliers} outliers > 0.25 A"
    return ValidationResult(
        key="cbetadev",
        title="Cbeta deviation",
        columns=COLUMNS,
        rows=rows,
        markup=parse_kinemage(kinemage),  # magenta ball + dot scatter
        summary=summary,
        tab="Cbeta",
        notes=(
            "deviation is how far the modeled C-beta sits from where the backbone puts "
            "it, in Angstrom — above 0.25 A is an outlier. dihedral is N-CA-CB, in "
            "degrees."
        ),
    )
