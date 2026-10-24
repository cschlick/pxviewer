"""One model, analyzed once — shared between the Validation tab and the Hotspots score.

Both features lean on the same expensive mmtbx analyzers: Ramachandran (``ramalyze``) and
rotamers (``rotalyze``) are computed by a validator *and* by the hotspot score, on the same
model. Running them twice is pure waste, and the user notices — a full validation runs again
the moment they ask for hotspots, and vice versa.

:class:`ModelAnalysis` wraps a model at a fixed geometry and memoizes those analyzers, so
whichever feature runs first pays for them and the other reuses the result. It is deliberately
*state-bound*: it caches results for one set of coordinates, and the desktop drops it whenever
the model moves (a minimization, a tug, an edit) so a stale fit can never be shown.

The two genuinely expensive steps are **reduce2** (adding hydrogens, ~10 s) and **probe2**
(~12-22 s) — an order of magnitude more than every other analyzer combined — so both live here
too, and the Clashes tab and the hotspot score share one run of each instead of paying
separately. That also fixes a correctness gap: clashes are overwhelmingly hydrogen-mediated, so
scoring them on a model without hydrogens misses most of them (52 flagged atoms vs 579 on
1TEC), and everything now goes through the same hydrogenated model MolProbity would use.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

import numpy as np


def _model(value: Any) -> Any:
    """A cctbx model has the hierarchy/coordinate surface the analyzers consume."""
    if value is None or not all(callable(getattr(value, name, None)) for name in (
            "get_hierarchy", "get_sites_cart", "model_as_pdb")):
        raise ValueError("model must provide get_hierarchy(), get_sites_cart() and model_as_pdb()")
    return value


def _data_manager(value: Any) -> Any:
    if value is None:
        return None
    if not callable(getattr(value, "add_model", None)):
        raise ValueError("data_manager must provide add_model()")
    return value


def _hierarchy(model: Any) -> Any:
    hierarchy = model.get_hierarchy()
    if hierarchy is None or not all(
            callable(getattr(hierarchy, name, None))
            for name in ("atoms", "overall_counts", "as_pdb_string")):
        raise ValueError("model hierarchy must provide atoms(), overall_counts() "
                         "and as_pdb_string()")
    atoms = hierarchy.atoms()
    if atoms is None or not all(callable(getattr(atoms, name, None)) for name in (
            "extract_element", "extract_i_seq", "size")):
        raise ValueError("model hierarchy atoms must provide extract_element(), "
                         "extract_i_seq() and size()")
    i_seqs = atoms.extract_i_seq()
    if i_seqs is None or not callable(getattr(i_seqs, "all_eq", None)):
        raise ValueError("model hierarchy atom indices must provide all_eq()")
    return hierarchy


def _element_symbols(value: Any) -> list:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError("atom elements must be a sequence of strings")
    try:
        elements = list(value)
    except TypeError as exc:
        raise ValueError("atom elements must be a sequence of strings") from exc
    if not all(isinstance(element, str) for element in elements):
        raise ValueError("atom elements must contain only strings")
    return elements


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


class ModelAnalysis:
    """Memoized ramalyze / rotalyze / probe for one model at one geometry.

    Create one per model and hand the *same* instance to both :func:`pxviewer.validation.run_all`
    and :func:`pxviewer.hotspots.score`; the second call reuses whatever the first computed.
    Throw it away (do not mutate) when the coordinates change.
    """

    def __init__(self, model: Any, *, data_manager: Any = None):
        self.model = _model(model)
        self._data_manager = _data_manager(data_manager)
        self._cache: dict = {}

    def _memo(self, key: str, compute: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def ramalyze(self) -> Any:
        """The full ramalyze result (all residues, not outliers-only)."""
        from mmtbx.validation.ramalyze import ramalyze

        return self._memo(
            "ramalyze",
            lambda: ramalyze(pdb_hierarchy=_hierarchy(self.model), outliers_only=False))

    def rotalyze(self) -> Any:
        """The full rotalyze result (all residues, not outliers-only)."""
        from mmtbx.validation.rotalyze import rotalyze

        return self._memo(
            "rotalyze",
            lambda: rotalyze(pdb_hierarchy=_hierarchy(self.model), outliers_only=False))

    def hydrogenated(self) -> Any:
        """This model with explicit hydrogens added by reduce2 — memoized, because it is one of
        the two genuinely expensive steps in the whole validation stack (~10 s on a small
        protein).

        Returns the model unchanged if it already has hydrogens, or if reduce2 is unavailable
        (no monomer library) — callers get a usable model either way, just a less accurate one
        for clashes.
        """
        return self._memo("hydrogenated", self._add_hydrogens)

    def _add_hydrogens(self) -> Any:
        from .hydrogens import add_hydrogens, hydrogens_available

        elements = _element_symbols(_hierarchy(self.model).atoms().extract_element())
        if any(e.strip().upper() in ("H", "D") for e in elements):
            return self.model            # already hydrogenated; nothing to do
        if not hydrogens_available():
            return self.model            # no monomer library — fall back, less accurate
        try:
            return add_hydrogens(self.model)
        except Exception:  # pragma: no cover - reduce2 runtime errors
            return self.model

    def probe_model(self, use_hydrogens: bool = True) -> Any:
        """The model probe should run on — hydrogenated, or the bare one for a fast pass."""
        use_hydrogens = _strict_bool(use_hydrogens, "use_hydrogens")
        return self.hydrogenated() if use_hydrogens else self.model

    def probe_dots(self, use_hydrogens: bool = True) -> Any:
        """probe2 ``flat_results``, with or without hydrogens.

        **With** hydrogens is the MolProbity path and the accurate one: clashes are
        overwhelmingly hydrogen-mediated, so a bare run misses the great majority — on 1TEC it
        flags 52 atoms against 579. **Without** is a much cheaper heavy-atom-only pass (it skips
        reduce2 entirely and probes a third as many atoms), useful when responsiveness matters
        more than catching every clash.

        Both are memoized under their own key, so a session can use the fast pass and later turn
        hydrogens on without losing either result — or the shared Ramachandran/rotamer runs.
        """
        from .probe import run_probe_dots

        use_hydrogens = _strict_bool(use_hydrogens, "use_hydrogens")
        key = "probe:h" if use_hydrogens else "probe:bare"
        return self._memo(key, lambda: run_probe_dots(
            self.probe_model(use_hydrogens), data_manager=self._data_manager))

    def probe_dots_split(self, use_hydrogens: bool = True) -> Any:
        """The cached probe run split into ``(contacts, clashes)`` drawable dots."""
        from .probe import split_dots

        use_hydrogens = _strict_bool(use_hydrogens, "use_hydrogens")
        key = "probe_split:h" if use_hydrogens else "probe_split:bare"
        return self._memo(key, lambda: split_dots(self.probe_dots(use_hydrogens)))


def for_model(model: Any, analysis: Any = None, *, data_manager: Any = None) -> ModelAnalysis:
    """Return ``analysis`` if it already wraps ``model``, else a fresh :class:`ModelAnalysis`.

    Lets a function take an optional shared analysis and fall back to a private one without the
    caller having to build it — and guards against being handed one for a different model.
    """
    model = _model(model)
    if analysis is not None and not isinstance(analysis, ModelAnalysis):
        raise ValueError("analysis must be a ModelAnalysis or None")
    if isinstance(analysis, ModelAnalysis) and analysis.model is model:
        return analysis
    return ModelAnalysis(model, data_manager=data_manager)
