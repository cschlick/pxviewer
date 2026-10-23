"""Validation events: the physics layer of the hotspot field.

Each validation problem (a Ramachandran outlier, a bad rotamer, a clash) becomes
an *event* carrying:

  - the atom positions it implicates in space (its native spatial footprint), and
  - a calibrated *severity* mark, anchored so 1.0 == the community outlier cut.

This layer does NOT smooth anything into a grid. It just extracts the marked
events. The field is a cheap convolution built on top of these (separate module),
so the expensive mmtbx work is decoupled from the spatial smoothing and its knob.

**Extraction now comes from ``validation_events``**, the module shared verbatim with
pxviewer. That file owns the one definition of *which residue a result belongs to and
which atoms it implicates*; this file owns only the calibration on top. Keeping those
separate is the point: pxviewer maps the same events to unbounded surprisal severity
while ``concern.py`` here maps them to bounded [0, 1] concern, and neither is a
rescaling of the other -- but they must never disagree about *where* a problem is.

Severity marks below are the legacy surprisal scale, retained because they are what
``is_outlier`` and ``meta['native_severity']`` mean. The bounded concern calibration
that actually drives the maps lives in ``concern.py``.

  - Ramachandran / rotamer: surprisal  -log10(p) / -log10(p_cut), p from the
    percentage the analyzer already returns.  (p_cut = 0.05% rama, 0.30% rota.)
  - Clash: |overlap| / 0.40 A.  No reference tail exists for clash overlap, so
    this is a linear anchor at the 0.4 A MolProbity cut (an assumed shape).

Run under the phenix python (libtbx.python) so the reference data (rotarama_data,
geostd, reduce2/probe2) is wired up automatically.
"""
from __future__ import annotations

import gzip
import importlib.util
import math
import operator
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import iotbx.pdb


def _load_shared(name: str = "validation_events"):
    """Import the shared extractor from the one place it lives.

    There is exactly one copy of that file, never two: a second copy that drifts looks like
    one definition while being two, which is the failure the file exists to prevent. While
    this directory sits inside pxviewer, the copy is ``python/pxviewer/validation_events.py``.

    Loaded by explicit path rather than through ``sys.path`` on purpose — pxviewer's package
    directory holds its own ``concern.py`` and ``field.py``, whose names collide with this
    package's, so putting it on the path would risk shadowing them.

    **Splitting this directory back out:** drop a copy of the file beside this one. The
    sibling location is tried first, so it takes over with no code change here.
    """
    here = Path(__file__).resolve().parent
    candidates = (here / f"{name}.py",                                    # standalone
                  here.parent.parent / "python" / "pxviewer" / f"{name}.py")   # in pxviewer
    for path in candidates:
        if not path.exists():
            continue
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    raise ImportError(
        f"could not find {name}.py — expected beside this file or at "
        f"{candidates[-1]}. It is shared verbatim with pxviewer; copy it, do not rewrite it.")


ve = _load_shared()

# --- community outlier thresholds (the calibration we inherit) ------------------
RAMA_CUT_PCT = 0.05   # Ramachandran outlier: score < 0.05 %
ROTA_CUT_PCT = 0.30   # rotamer outlier:      score < 0.30 %
CLASH_CUT_A = ve.CLASH_OUTLIER_A   # MolProbity clash: overlap >= 0.40 A

# floor the probability so score==0 gives a finite (large) surprisal rather than inf
_SCORE_FLOOR_PCT = 1.0e-3

#: Kept for reference; the shared module owns the localization rules now.
_BACKBONE = set(ve.MAINCHAIN)

Xyz = Tuple[float, float, float]


def _nonempty_text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _finite_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return number


def _nonnegative_finite(value, label: str) -> float:
    number = _finite_number(value, label)
    if number < 0:
        raise ValueError(f"{label} must be non-negative, got {value!r}")
    return number


def _positive_finite(value, label: str) -> float:
    number = _finite_number(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return number


def _strict_integer(value, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be an integer, got {value!r}") from exc
    if number < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value!r}")
    return number


def _finite_vec3(value, label: str) -> Xyz:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}") from exc
    if len(values) != 3:
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    return tuple(_finite_number(item, label) for item in values)


def _input_file_path(value, label: str) -> str:
    try:
        path = os.fspath(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a filesystem path, got {value!r}") from exc
    if not isinstance(path, str) or not path or "\0" in path:
        raise ValueError(f"{label} must be a filesystem path, got {value!r}")
    if not os.path.isfile(path):
        raise ValueError(f"{label} does not name an existing file: {value!r}")
    return path


def _model_interface(model, label: str = "model"):
    if not callable(getattr(model, "get_hierarchy", None)):
        raise ValueError(f"{label} must be an mmtbx model, got {model!r}")
    try:
        hierarchy = model.get_hierarchy()
    except Exception as exc:
        raise ValueError(f"{label} could not provide a hierarchy") from exc
    if not callable(getattr(hierarchy, "atoms", None)):
        raise ValueError(f"{label} must provide an atom hierarchy")
    return model


def _validated_events(events: Iterable["Event"], label: str = "events") -> List["Event"]:
    if isinstance(events, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be an iterable of Event objects")
    try:
        values = list(events)
    except TypeError as exc:
        raise ValueError(f"{label} must be an iterable of Event objects") from exc
    for event in values:
        if not isinstance(event, Event):
            raise ValueError(f"{label} must contain only Event objects, got {event!r}")
    return values


def _validated_dots(dots):
    if dots is None:
        return None
    if isinstance(dots, (str, bytes, bytearray, Mapping)):
        raise ValueError("dots must be a sequence of probe row mappings")
    try:
        rows = list(dots)
    except TypeError as exc:
        raise ValueError("dots must be a sequence of probe row mappings") from exc
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError(f"probe rows must be mappings, got {row!r}")
        dot_type = row.get("type", "")
        if dot_type is not None and not isinstance(dot_type, str):
            raise ValueError(f"probe row type must be text, got {dot_type!r}")
        if "gap" in row:
            _finite_number(row["gap"], "probe row gap")
        for side_key in ("src", "target"):
            side = row.get(side_key)
            if side is not None and not isinstance(side, Mapping):
                raise ValueError(f"probe row {side_key} must be a mapping")
        loc = row.get("loc")
        if loc is not None:
            _finite_vec3(loc, "probe row loc")
    return rows


@dataclass
class Event:
    """One validation problem, localized in space with a calibrated severity."""
    metric: str                 # 'rama' | 'rota' | 'clash'
    severity: float             # dimensionless mark, 1.0 == outlier cut
    atoms_xyz: List[Xyz]        # positions this event deposits severity at
    meta: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.metric = _nonempty_text(self.metric, "event metric")
        self.severity = _nonnegative_finite(self.severity, "event severity")
        if isinstance(self.atoms_xyz, (str, bytes, bytearray, Mapping)):
            raise ValueError("event atoms_xyz must be a sequence of 3-vectors")
        try:
            atoms = list(self.atoms_xyz)
        except TypeError as exc:
            raise ValueError("event atoms_xyz must be a sequence of 3-vectors") from exc
        self.atoms_xyz = [
            _finite_vec3(atom, "event atom") for atom in atoms]
        if not isinstance(self.meta, Mapping):
            raise ValueError(f"event meta must be a mapping, got {self.meta!r}")
        self.meta = dict(self.meta)

    @property
    def is_outlier(self) -> bool:
        return self.severity >= 1.0


# --- severity marks -------------------------------------------------------------
def _surprisal_mark(score_pct: float, cut_pct: float) -> float:
    """-log10(p) / -log10(p_cut), with p = score_pct/100. ==1.0 at the cut."""
    p = max(float(score_pct), _SCORE_FLOOR_PCT) / 100.0
    pc = cut_pct / 100.0
    return math.log10(p) / math.log10(pc)   # both logs negative -> positive ratio


def _clash_mark(overlap_a: float) -> float:
    """|overlap|/0.4. overlap is negative for a real clash; >=0 -> no severity."""
    return max(0.0, -float(overlap_a)) / CLASH_CUT_A


# --- model loading --------------------------------------------------------------
def load_hierarchy(path: str):
    """Load a .pdb/.cif (optionally .gz) into a pdb hierarchy."""
    return load_model(path).get_hierarchy()


def load_model(path: str):
    """Load a .pdb/.cif (optionally .gz) into an mmtbx model manager.

    A model, not just a hierarchy: clash extraction runs probe2, which needs one.
    """
    from mmtbx.model import manager as model_manager

    path = _input_file_path(path, "model path")
    if path.endswith(".gz"):
        suffix = ".cif" if ".cif" in path else ".pdb"
        fd, tmp_name = tempfile.mkstemp(suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as tmp:
                with gzip.open(path, "rb") as compressed:
                    shutil.copyfileobj(compressed, tmp)
        except Exception:
            os.unlink(tmp_name)
            raise
        path = tmp_name
    return model_manager(model_input=iotbx.pdb.input(file_name=path), log=None)


# --- extractors -----------------------------------------------------------------
#
# Thin adapters over validation_events: it decides which atoms a result implicates,
# this decides what number rides along. Keep it that way -- a localization rule that
# lives here and not there is exactly the drift the shared file exists to stop.


def _rama_event(e) -> Event:
    return Event("rama", _surprisal_mark(e.value, RAMA_CUT_PCT), list(e.atoms_xyz),
                 meta=dict(id=e.detail.get("id", ""), score=e.value,
                           res_type=e.detail.get("res_type"),
                           rama_type=e.detail.get("rama_type"),
                           outlier=bool(e.outlier)))


def _rota_event(e) -> Event:
    return Event("rota", _surprisal_mark(e.value, ROTA_CUT_PCT), list(e.atoms_xyz),
                 meta=dict(id=e.detail.get("id", ""), score=e.value,
                           rotamer=e.detail.get("rotamer"),
                           outlier=bool(e.outlier)))


def _clash_event(e) -> Event:
    # Deposit at the contact point: the true interface, always populated, and robust to
    # H atoms that live only in the H-added model. The shared extractor implicates both
    # atoms (and each one's parent heavy atom) and carries the contact point alongside,
    # so this choice stays here rather than being made for us. Falls back to the atoms if
    # a dot arrived without a location.
    contact = e.detail.get("contact_xyz")
    xyz = [tuple(contact)] if contact else list(e.atoms_xyz)
    # concern.py reads meta['overlap'] in probe's signed convention (negative == clash);
    # the shared event carries it as a positive magnitude.
    return Event("clash", _clash_mark(-e.value), xyz,
                 meta=dict(id="", overlap=-float(e.value), outlier=bool(e.outlier)))


def _contour_event(e) -> Event:
    """CaBLAM / CA-geometry: a contour fraction where lower is worse, like rama/rota."""
    cut = ve.CABLAM_OUTLIER if e.metric == "cablam" else ve.CA_GEOM_OUTLIER
    # Reuse the surprisal shape for the legacy severity mark; the score is a fraction, so
    # scale to a percentage first to match _surprisal_mark's units.
    return Event(e.metric, _surprisal_mark(e.value * 100.0, cut * 100.0), list(e.atoms_xyz),
                 meta=dict(id=e.detail.get("id", ""), score=e.value,
                           disfavored=e.detail.get("disfavored"),
                           outlier=bool(e.outlier)))


def _cbeta_event(e) -> Event:
    return Event("cbeta", e.value / ve.CBETA_OUTLIER_A, list(e.atoms_xyz),
                 meta=dict(id=e.detail.get("id", ""), deviation=e.value,
                           dihedral_NABB=e.detail.get("dihedral_NABB"),
                           outlier=bool(e.outlier)))


def _omega_event(e) -> Event:
    return Event("omega", 1.0 if e.outlier else 0.0, list(e.atoms_xyz),
                 meta=dict(id=e.detail.get("id", ""), twist=e.value,
                           omega=e.detail.get("omega"), kind=e.detail.get("kind"),
                           is_proline=e.detail.get("is_proline"),
                           resname=e.detail.get("resname"), outlier=bool(e.outlier)))


def _covalent_event(e) -> Event:
    # The residue travels for these two alone: they are the only channels reporting per
    # *restraint* rather than per residue, so the concern layer has to roll them up to one
    # event per residue (concern.PER_RESTRAINT_METRICS) and needs a key to group on.
    return Event(e.metric, e.detail["z"] / 4.0, list(e.atoms_xyz),
                 meta=dict(id="", z=e.detail["z"], delta=e.detail["delta"],
                           sigma=e.detail["sigma"], ideal=e.detail["ideal"],
                           residue=((e.residue.chain, e.residue.resseq, e.residue.icode)
                                    if e.residue is not None else None),
                           outlier=bool(e.outlier)))


#: Which adapter each shared metric goes through.
_ADAPTERS = {
    "rama": lambda e: _rama_event(e), "rota": lambda e: _rota_event(e),
    "clash": lambda e: _clash_event(e),
    "cablam": _contour_event, "ca_geom": _contour_event,
    "cbeta": _cbeta_event, "omega": _omega_event,
    "bond": _covalent_event, "angle": _covalent_event,
}

#: Every channel this module can extract. rama/rota/clash are the calibrated core; the rest
#: complete the MolProbity set and the covalent geometry.
ALL_METRICS = ("rama", "rota", "clash", "cablam", "ca_geom", "cbeta", "omega",
               "bond", "angle")
CORE_METRICS = ("rama", "rota", "clash")


def extract_ramachandran(hierarchy, amap=None) -> List[Event]:
    """Rama result -> deposit on residue i's backbone atoms (N, CA, C, O)."""
    return [_rama_event(e) for e in ve.extract_ramachandran(hierarchy)]


def extract_rotamer(hierarchy, amap=None) -> List[Event]:
    """Rotamer result -> deposit on the sidechain atoms only (not N/CA/C/O)."""
    return [_rota_event(e) for e in ve.extract_rotamer(hierarchy)]


def model_has_hydrogens(model) -> bool:
    """Whether probe2 can run on this model as it stands.

    "Any hydrogen present" is the wrong test and was the one used here. probe2 requires
    *both* polar and non-polar hydrogens, and a deposit carrying only some -- polar-only, a
    handful on waters, a ligand modeled with H in an otherwise heavy-atom protein -- passes
    an any-H check, skips reduce2, and then dies inside probe2 with "Did not find both polar
    and non-polar Hydrogens". That failure is indistinguishable from a real extraction error
    in a corpus log, so it silently costs structures rather than routing them to reduce2.

    A hydrogen on carbon is the non-polar case and one on N/O/S the polar case, so both
    classes must be present for the model to be usable unmodified.
    """
    _model_interface(model)
    hierarchy = model.get_hierarchy()
    elements = [e.strip().upper() for e in hierarchy.atoms().extract_element()]
    if not (set(elements) & {"H", "D"}):
        return False
    polar = nonpolar = False
    for h, parent in ve.hydrogen_parents(hierarchy).items():
        if elements[h] not in ("H", "D"):
            continue
        if elements[parent] == "C":
            nonpolar = True
        elif elements[parent] in ("N", "O", "S"):
            polar = True
        if polar and nonpolar:
            return True
    return False


def add_hydrogens(model):
    """Return a new model with explicit H placed and optimized by reduce2.

    Clashes are overwhelmingly hydrogen-mediated and MolProbity's clashscore is *defined*
    with explicit H, so this is the calibrated path; a heavy-atom-only pass finds a small
    fraction of the contacts. ``approach=add`` with ``n_terminal_charge=no_charge`` avoids
    the N-terminal propeller placement that crashes on these inputs, and
    ``ignore_missing_restraints`` keeps ions from stopping the run. cctbx exposes no
    in-memory entry point, so this round-trips through a temp file.
    """
    from iotbx.cli_parser import run_program
    from iotbx.data_manager import DataManager
    from mmtbx.programs import reduce2

    _model_interface(model)
    if not callable(getattr(model, "model_as_pdb", None)):
        raise ValueError(f"model must serialize to PDB, got {model!r}")

    # The temp directory is removed on the way out. It used to leak one directory of ~20 MB
    # per call, which is invisible for a single model and fills a 12 GB /tmp after ~600 of
    # them -- found the hard way at 2,731 orphaned directories and 4.8 GB during corpus work.
    # reduce2 writes several intermediates beside its output, so the whole directory goes,
    # not just the two files named here.
    workdir = tempfile.mkdtemp(prefix="hotspots-reduce2-")
    try:
        in_path = os.path.join(workdir, "in.pdb")
        out_path = os.path.join(workdir, "in_H.pdb")
        with open(in_path, "w") as fh:
            fh.write(model.model_as_pdb())
        args = [in_path, "approach=add", "n_terminal_charge=no_charge",
                "ignore_missing_restraints=True", "add_flip_movers=True",
                f"output.filename={out_path}", "output.overwrite=True"]
        with open(os.devnull, "w") as devnull:
            run_program(program_class=reduce2.Program, args=args, logger=devnull)

        dm = DataManager()
        dm.set_overwrite(True)
        dm.process_model_file(out_path)
        # Read before the directory goes: get_model returns a model built from that file.
        return dm.get_model(out_path)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def extract_clash(model, keep_hydrogens=False, dots=None):
    """Clash -> deposit at the contact point. Returns ``(events, clashscore)``.

    Uses **probe2** (ships with cctbx) rather than ``mmtbx.validation.clashscore``, which
    shells out to the classic Duke ``probe`` binary that is not installed in every
    environment -- that absence is what used to make this channel impossible to generate
    here.

    ``model`` is used as given: add hydrogens first (see :func:`add_hydrogens`) for the
    calibrated MolProbity path. The returned clashscore normalizes on this model's atom
    count, so it is comparable to MolProbity's only when H are present.
    """
    _model_interface(model)
    if not isinstance(keep_hydrogens, bool):
        raise ValueError(f"keep_hydrogens must be a bool, got {keep_hydrogens!r}")
    dots = _validated_dots(dots)
    shared = ve.extract_clashes(model, dots=dots)
    events = [_clash_event(e) for e in shared]
    n_atoms = model.get_hierarchy().atoms_size()
    n_outliers = sum(1 for e in shared if e.outlier)
    clashscore = (1000.0 * n_outliers / n_atoms) if n_atoms else float("nan")
    return events, clashscore


def extract_all(model, use_hydrogens=True, dots=None, metrics=CORE_METRICS,
                extras_out=None) -> Dict:
    """Extract ``metrics``. Returns events plus a manifest of what went into them.

    ``model`` is an mmtbx model manager (see :func:`load_model`). ``metrics`` defaults to
    the calibrated core (rama, rota, clash); pass :data:`ALL_METRICS` for the full
    MolProbity set plus covalent geometry.

    With ``use_hydrogens`` (the default) hydrogens are placed by reduce2 before probing,
    which is the calibrated MolProbity clash path; without, only heavy-atom contacts are
    found and the manifest says so. Every other channel reads the *original* model, so the
    residue numbering in the manifest matches the input.
    """
    _model_interface(model)
    if not isinstance(use_hydrogens, bool):
        raise ValueError(f"use_hydrogens must be a bool, got {use_hydrogens!r}")
    if extras_out is not None and not isinstance(extras_out, MutableMapping):
        raise ValueError(
            f"extras_out must be a mutable mapping, got {extras_out!r}")
    dots = _validated_dots(dots)
    if isinstance(metrics, (str, bytes, bytearray, Mapping)):
        raise ValueError("metrics must be a sequence of metric names")
    try:
        metrics = tuple(metrics)
    except TypeError as exc:
        raise ValueError("metrics must be a sequence of metric names") from exc
    if not metrics or any(not isinstance(m, str) or not m for m in metrics):
        raise ValueError(f"metrics must contain non-empty names, got {metrics!r}")
    unknown = [m for m in metrics if m not in _ADAPTERS]
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown}; known: {list(_ADAPTERS)}")

    hierarchy = model.get_hierarchy()
    # Restraints first when the covalent channels are wanted: building them reorders the
    # hierarchy, so anything indexed beforehand would point at the wrong atoms.
    geometry = None
    if "bond" in metrics or "angle" in metrics:
        geometry = ve._restraints_geometry(model)
    index = ve.residue_atom_index(hierarchy)

    hierarchy_metrics = tuple(m for m in metrics if m != "clash")
    shared = ve.extract_all(model, metrics=hierarchy_metrics, geometry=geometry) \
        if hierarchy_metrics else []
    events: List[Event] = [_ADAPTERS[e.metric](e) for e in shared if e.metric in metrics]
    # A corpus driver needs the *shared* events (native value + outlier flag, the ground
    # truth a field is scored against) and the H-added model the clash events are indexed
    # against. Both are built here and would otherwise have to be rebuilt -- reduce2 twice
    # is the expensive step in the stack. Same contract as make_concern_maps' ``fields_out``.
    extras = extras_out if extras_out is not None else {}
    extras["shared_events"] = list(shared)

    hydrogens_used = None
    clashscore_val = None
    clash_model = model
    if "clash" in metrics:
        # Hydrogens go on a *separate* model used only for probe2. Events carry Cartesian
        # footprints, so they need no atom-index agreement with the original -- and leaving
        # the original alone means every other channel is unaffected by the H placement.
        hydrogens_used = bool(use_hydrogens)
        if use_hydrogens and not model_has_hydrogens(model):
            try:
                clash_model = add_hydrogens(model)
            except Exception as exc:   # reduce2 unavailable or refused this model
                hydrogens_used = False
                print(f"warning: reduce2 could not add hydrogens ({exc}); "
                      f"falling back to the heavy-atom clash pass", flush=True)
        # Probe the dots once and hand the same set to both consumers. probe2 is the most
        # expensive step in the stack, so letting extract_clash and the extras each probe
        # independently would double the cost of every corpus model.
        if dots is None and extras_out is not None:
            dots = ve.probe2_dots(clash_model)
        clash_events, clashscore_val = extract_clash(clash_model, dots=dots)
        events += clash_events
        if extras_out is not None:
            extras["clash_model"] = clash_model
            extras["shared_clash"] = ve.extract_clashes(clash_model, dots=dots)

    return dict(
        events=events,
        manifest=dict(
            core_metrics=list(metrics),
            hydrogens=hydrogens_used,
            clashscore=clashscore_val,
            n_atoms=hierarchy.atoms_size(),
            clash_n_atoms=clash_model.get_hierarchy().atoms_size(),
        ),
    )


if __name__ == "__main__":
    import sys
    from collections import Counter

    path = sys.argv[1]
    model = load_model(path)
    out = extract_all(model, use_hydrogens=True)
    evs, man = out["events"], out["manifest"]

    print(f"model: {path}")
    print(f"manifest: {man}")
    by = Counter(e.metric for e in evs)
    print(f"events: {len(evs)}  by metric: {dict(by)}")
    outliers = [e for e in evs if e.is_outlier]
    outc = Counter(e.metric for e in outliers)
    print(f"outliers (severity>=1.0): {len(outliers)}  by metric: {dict(outc)}")
    for m in ("rama", "rota", "clash"):
        top = sorted((e for e in evs if e.metric == m),
                     key=lambda e: e.severity, reverse=True)[:3]
        print(f"\n  top {m}:")
        for e in top:
            print(f"    sev={e.severity:5.2f}  natoms={len(e.atoms_xyz)}  {e.meta}")
