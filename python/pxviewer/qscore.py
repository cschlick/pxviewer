"""Per-atom Q-score — how well each atom actually sits in the density.

Q-score (Pintilie et al.) places probe points on a series of shells around an atom, reads the
map at them, and correlates that radial profile against the one a well-resolved atom would
give. So it is a per-atom map-model fit measure: 1 is a textbook fit, and low or negative
means the atom is somewhere the density does not support.

Unlike B-factor or occupancy this is not in the file — it has to be computed against a map,
which is why it goes through the viewer's attribute-coloring path (a per-atom array pushed to
the frontend) rather than one of Mol*'s built-in themes.

cctbx does the real work (``cctbx.maptbx.qscore``); this wraps it for the viewer.
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Mapping
from typing import Any, List, Optional

import numpy as np

#: cctbx's own defaults for the probe geometry (see cctbx.programs.qscore's phil): 20 shells
#: from 0.1 to 2.0 A, 32 probes each. Matching them means our number is the number
#: phenix.qscore would report, rather than a lookalike computed some other way.
SHELL_RADII: List[float] = [float(r) for r in np.linspace(0.1, 2.0, 20)]
N_PROBES = 32
RTOL = 0.9

#: Q-score runs 0 (no fit) to 1 (textbook), so color it on a fixed scale rather than
#: stretching to whatever this model happens to span — the point of an absolute metric is
#: that the same color means the same quality in every structure you look at.
DOMAIN = (0.0, 1.0)
#: Low is bad, high is good, so the palette has to run that way round.
PALETTE = "red-yellow-green"

_HYDROGEN = {"H", "D"}


def per_atom_qscore(mmm: Any, *, n_probes: int = N_PROBES, rtol: float = RTOL,
                    shells: Optional[List[float]] = None) -> np.ndarray:
    """Q-score for every atom of ``mmm``'s model, as a float array in the model's atom order.

    Hydrogens get ``nan``: cctbx never scores them (it strips them first), and nan is what
    the viewer's attribute theme draws in its "missing" color, so they read as unmeasured
    rather than as a bad fit.

    Runs against a copy of the manager. ``calc_qscore`` removes hydrogens from the model it
    is handed and calls ``set_model`` back onto the manager — on the live one that would swap
    the model the viewer is streaming out from under it, mid-session.
    """
    if not callable(getattr(mmm, "model", None)) or not callable(
            getattr(mmm, "deep_copy", None)):
        raise ValueError("mmm must provide model() and deep_copy()")
    if isinstance(n_probes, bool):
        raise ValueError("n_probes must be a positive integer, got a bool")
    try:
        n_probes = operator.index(n_probes)
    except TypeError as exc:
        raise ValueError(f"n_probes must be a positive integer, got {n_probes!r}") from exc
    if n_probes <= 0:
        raise ValueError(f"n_probes must be a positive integer, got {n_probes!r}")
    if isinstance(rtol, (bool, np.bool_)) or not isinstance(rtol, numbers.Real):
        raise ValueError(f"rtol must be a finite number in (0, 1), got {rtol!r}")
    rtol = float(rtol)
    if not math.isfinite(rtol) or not (0.0 < rtol < 1.0):
        raise ValueError(f"rtol must be a finite number in (0, 1), got {rtol!r}")
    if shells is None:
        shell_values = list(SHELL_RADII)
    else:
        if isinstance(shells, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"shells must be a sequence of radii, got {shells!r}")
        try:
            shell_values = list(shells)
        except TypeError as exc:
            raise ValueError(f"shells must be a sequence of radii, got {shells!r}") from exc
        if not shell_values:
            raise ValueError("shells must not be empty")
        if any(not isinstance(r, numbers.Real)
               or isinstance(r, (bool, np.bool_)) for r in shell_values):
            raise ValueError("shells must contain only numbers")
        shell_values = [float(r) for r in shell_values]
        if (not all(math.isfinite(r) and r > 0 for r in shell_values)
                or any(b <= a for a, b in zip(shell_values, shell_values[1:]))):
            raise ValueError("shells must be finite positive radii in increasing order")

    model = mmm.model()
    try:
        raw_elements = model.get_hierarchy().atoms().extract_element()
    except Exception as exc:
        raise ValueError("mmm.model() must provide a cctbx hierarchy") from exc
    if isinstance(raw_elements, (str, bytes, Mapping)):
        raise ValueError("model hierarchy returned malformed element symbols")
    try:
        elements = [e.strip().upper() for e in raw_elements]
    except (AttributeError, TypeError) as exc:
        raise ValueError("model hierarchy returned malformed element symbols") from exc
    if any(not isinstance(e, str) for e in elements):
        raise ValueError("model hierarchy returned non-string element symbols")
    scored_atoms = np.array([e not in _HYDROGEN for e in elements], dtype=bool)
    mmm_copy = mmm.deep_copy()
    if mmm_copy is None or not callable(getattr(mmm_copy, "model", None)):
        raise ValueError("mmm.deep_copy() must return a map-model manager")

    from cctbx.maptbx.qscore import calc_qscore

    result = calc_qscore(mmm_copy, shells=shell_values,
                         n_probes=n_probes, rtol=rtol, nproc=1)
    if not isinstance(result, Mapping) or "qscore_per_atom" not in result:
        raise ValueError("q-score did not return qscore_per_atom")
    raw_scores = result["qscore_per_atom"]
    if isinstance(raw_scores, (str, bytes, Mapping)):
        raise ValueError("q-score returned malformed per-atom values")
    try:
        raw_scores = np.asarray(raw_scores)
    except (TypeError, ValueError) as exc:
        raise ValueError("q-score returned malformed per-atom values") from exc
    if raw_scores.dtype == bool or raw_scores.dtype.kind not in "iuf":
        raise ValueError("q-score returned malformed per-atom values")
    scored = np.asarray(raw_scores, dtype=float).reshape(-1)
    if not np.isfinite(scored).all():
        raise ValueError("q-score returned non-finite per-atom values")

    expected = int(scored_atoms.sum())
    if scored.size != expected:
        raise ValueError(
            f"q-score returned {scored.size} values for {expected} non-hydrogen atoms")

    values = np.full(len(elements), np.nan, dtype=float)
    values[scored_atoms] = scored
    return values
