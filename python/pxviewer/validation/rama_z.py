"""Rama-Z (whole-model Ramachandran Z-score) via mmtbx's rama_z.

Unlike the per-residue Ramachandran validator, Rama-Z is a whole-model metric:
``rama_z`` reports a Z-score (and its standard error) for each backbone region
— helix, sheet, loop — plus a combined whole-model score. There is nothing to
anchor per residue, so this validator draws no markers; its output is the
four-region score table. Mirror :mod:`pxviewer.validation.ramachandran` for the
overall module shape.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from . import (
    ValidationResult, _fmt as _format, _model, _number, _sequence, register,
)

COLUMNS = ["region", "z_score", "std_err"]

# rama_z region key -> human-readable label, in report order.
_REGIONS = [("H", "Helix"), ("S", "Sheet"), ("L", "Loop"), ("W", "Whole")]


def _fmt(value: Any, ndigits: int) -> str:
    """Format a score/error to ``ndigits`` decimals, blank when None."""
    return _format(value, ndigits, "Rama-Z score")


@register("rama_z", "Rama-Z")
def run(model: Any) -> ValidationResult:
    from libtbx.utils import null_out
    from mmtbx.validation.rama_z import rama_z

    model = _model(model)
    result = rama_z(models=[model], log=null_out())
    get_scores = getattr(result, "get_z_scores", None)
    if not callable(get_scores):
        raise ValueError("rama_z result must provide get_z_scores()")
    scores = get_scores()
    if not isinstance(scores, Mapping):
        raise ValueError("rama_z scores must be a region mapping")

    def region(key):
        pair = scores.get(key)  # None when the region could not be scored
        if pair is None:
            return None, None
        if isinstance(pair, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"rama_z region {key!r} must be a score pair")
        try:
            z, err = _sequence(pair, f"rama_z region {key!r}")
        except ValueError as exc:
            raise ValueError(f"rama_z region {key!r} must be a score pair") from exc
        return (_number(z, f"rama_z {key} z-score"),
                _number(err, f"rama_z {key} standard error"))

    rows = []
    for key, label in _REGIONS:
        z, err = region(key)
        rows.append([label, _format(z, 2, "Rama-Z z-score"),
                     _format(err, 2, "Rama-Z standard error")])

    whole_z, _whole_err = region("W")
    summary = (f"whole-model Z = {whole_z:+.2f}" if whole_z is not None
               else "no score — too few scored residues")
    return ValidationResult(
        key="rama_z",
        title="Rama-Z",
        columns=COLUMNS,
        rows=rows,
        markup=[],  # whole-model metric: nothing to anchor per residue
        summary=summary,
        tab="Rama-Z",
        notes=(
            "a whole-model score per secondary-structure class, in standard deviations "
            "from the mean of well-refined structures: 0 is typical and |Z| above 2 is "
            "worth a look, either way (too tight is as odd as too loose). std_err is "
            "its uncertainty."
        ),
    )
