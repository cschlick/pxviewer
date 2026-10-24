"""CaBLAM (CA-based low-resolution annotation) validation via mmtbx's cablamalyze.

Run cablamalyze over the model's hierarchy, turn every residue into a table
row, and drop a distinctly-colored marker on each of the three kinds of flag
CaBLAM raises: a CaBLAM *outlier*, a CaBLAM *disfavored* conformation, and a
*CA-geometry* outlier. Mirrors :mod:`pxviewer.validation.ramachandran`.
"""

from __future__ import annotations

from typing import Any

from . import (
    ValidationResult, _bool, _fmt as _format, _hierarchy, _kinemage_text,
    _result_rows, _text, register,
)
from ..kinemage import parse_kinemage

COLUMNS = ["chain", "resid", "res", "cablam", "ca_geom", "type"]


def _fmt(value: Any, ndigits: int) -> str:
    """Format a score to ``ndigits`` decimals, blank when None."""
    return _format(value, ndigits, "residue value")


def _nullable_flag(value, label):
    if value is None:
        return False
    return _bool(value, label)


def _classify(feedback: Any) -> str:
    """A one-word ``type`` label for the residue, prioritizing the flags that
    drive the markers, then falling back to the identified secondary structure."""
    if feedback is None:
        raise ValueError("CaBLAM row must provide feedback")
    if _bool(getattr(feedback, "cablam_outlier", None), "cablam_outlier"):
        return "CaBLAM outlier"
    if _bool(getattr(feedback, "cablam_disfavored", None), "cablam_disfavored"):
        return "CaBLAM disfavored"
    if _bool(getattr(feedback, "c_alpha_geom_outlier", None),
             "c_alpha_geom_outlier"):
        return "CA geom outlier"
    if _nullable_flag(getattr(feedback, "alpha", None), "alpha"):
        return "alpha"
    if _nullable_flag(getattr(feedback, "beta", None), "beta"):
        return "beta"
    if _nullable_flag(getattr(feedback, "threeten", None), "threeten"):
        return "threeten"
    return ""


@register("cablam", "CaBLAM")
def run(model: Any) -> ValidationResult:
    from mmtbx.validation.cablam import cablamalyze
    from libtbx.utils import null_out

    result = cablamalyze(
        pdb_hierarchy=_hierarchy(model),
        outliers_only=False,
        out=null_out(),
        quiet=True,
    )
    result_rows = _result_rows(result, "cablam result")

    rows = []
    n_outlier = n_disfavored = n_geom = 0
    for i, res in enumerate(result_rows):
        fb = getattr(res, "feedback", None)
        scores = getattr(res, "scores", None)
        if scores is None:
            raise ValueError(f"cablam row {i} must provide scores")
        rows.append([
            _text(getattr(res, "chain_id", None), f"cablam row {i} chain"),
            _text(getattr(res, "resid", None), f"cablam row {i} residue id"),
            _text(getattr(res, "resname", None), f"cablam row {i} residue name"),
            _format(getattr(scores, "cablam", None), 3,
                    f"cablam row {i} score"),
            _format(getattr(scores, "c_alpha_geom", None), 3,
                    f"cablam row {i} CA geometry"),
            _classify(fb),
        ])
        n_outlier += fb.cablam_outlier
        n_disfavored += fb.cablam_disfavored
        n_geom += fb.c_alpha_geom_outlier

    kinemage = _kinemage_text(result)
    summary = (
        f"{n_outlier} CaBLAM outliers, {n_disfavored} disfavored, "
        f"{n_geom} CA-geometry outliers / {len(result_rows)} residues"
    )
    return ValidationResult(
        key="cablam",
        title="CaBLAM",
        columns=COLUMNS,
        rows=rows,
        # outlier/disfavored/CA-geom vectors + the score wheels and their outlines
        markup=parse_kinemage(kinemage),
        summary=summary,
        tab="CaBLAM",
        notes=(
            "cablam and ca_geom are probabilities from 0 to 1 against CaBLAM's backbone "
            "reference, so lower is less likely: below 0.05 is disfavored and below "
            "0.01 an outlier. ca_geom judges the CA trace itself; type names whichever "
            "was raised."
        ),
    )
