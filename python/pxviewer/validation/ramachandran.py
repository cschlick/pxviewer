"""Ramachandran (phi/psi) validation via mmtbx's ramalyze.

Reference validator for the package: run ramalyze over the model's hierarchy,
turn every residue into a table row, and drop a green marker on each outlier's
anchor position. Mirror this module's shape when adding a new validator.
"""

from __future__ import annotations

from typing import Any

from . import (
    ValidationResult, _bool, _fmt as _format, _kinemage_text, _nonnegative_int,
    _number, _result_rows, _text, register,
)
from ..kinemage import parse_kinemage

COLUMNS = ["chain", "resid", "res", "phi", "psi", "type", "score"]


def _fmt(value: Any, ndigits: int) -> str:
    """Format an angle/score to ``ndigits`` decimals, blank when None."""
    return _format(value, ndigits, "residue value")


@register("ramachandran", "Ramachandran")
def run(model: Any, analysis: Any = None) -> ValidationResult:
    # Share the ramalyze run with the hotspot score (and anything else): if an analysis was
    # passed it may already hold it; otherwise this computes and caches it there.
    from ..analysis import for_model

    result = for_model(model, analysis).ramalyze()
    result_rows = _result_rows(result, "ramalyze result")
    n_outliers = _nonnegative_int(
        getattr(result, "n_outliers", None), "ramalyze outlier count")
    favored = _number(
        getattr(result, "percent_favored", None),
        "ramalyze favored percentage", none=False)

    rows = []
    for i, res in enumerate(result_rows):
        ramalyze_type = getattr(res, "ramalyze_type", None)
        if not callable(ramalyze_type):
            raise ValueError(f"ramalyze row {i} must provide ramalyze_type()")
        rows.append([
            _text(getattr(res, "chain_id", None), f"ramalyze row {i} chain"),
            _text(getattr(res, "resid", None), f"ramalyze row {i} residue id"),
            _text(getattr(res, "resname", None), f"ramalyze row {i} residue name"),
            _format(getattr(res, "phi", None), 1, f"ramalyze row {i} phi"),
            _format(getattr(res, "psi", None), 1, f"ramalyze row {i} psi"),
            _text(ramalyze_type(), f"ramalyze row {i} type"),
            _format(getattr(res, "score", None), 2, f"ramalyze row {i} score"),
        ])
        if hasattr(res, "outlier"):
            _bool(res.outlier, f"ramalyze row {i} outlier flag")

    kinemage = _kinemage_text(result)
    summary = (
        f"{n_outliers} outliers, {favored:.1f}% favored "
        f"/ {len(result_rows)} residues"
    )
    return ValidationResult(
        key="ramachandran",
        title="Ramachandran",
        columns=COLUMNS,
        rows=rows,
        markup=parse_kinemage(kinemage),  # green Ca outlier vectors
        summary=summary,
        tab="Rama",
        notes=(
            "phi and psi are the backbone dihedrals in degrees; score is how much of "
            "the reference distribution sits at that conformation, as a percentage — "
            "below 0.05% is an outlier and 2% or more is favored, which is what type "
            "reports."
        ),
    )
