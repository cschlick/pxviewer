"""Read, write and apply cctbx/phenix geometry-restraints *edits* — custom bond, angle and
dihedral restraints a user adds on top of the library defaults.

When cctbx builds restraints it only knows a monomer's *internal* geometry and the standard
links between adjacent residues; it is blind to anything the library does not already
enumerate. Two common cases where that bites:

  * a **covalent ligand** — the bond from a ligand's warhead to a catalytic Cys is not in
    any link definition, so minimization/refinement lets the two drift apart;
  * a **metal center** — there are no Zn–N/Zn–S bonds in the library, so the site collapses.

An *edits* file is the escape hatch: a small PHIL scope
(``geometry_restraints.edits``) adding those bonds/angles/dihedrals by hand.

**The file is cctbx's, and it is kept that way.** A user's PHIL is fetched against cctbx's
own master scope and the resulting scope is handed to ``pdb_interpretation`` whole, so the
proxies fall out of it exactly as they would in phenix. This module holds no representation
of an edit of its own — it stores the scope, projects it for display, and appends to it when
the GUI authors one.

That is a correction, not a preference. An earlier version parsed each edit into a dict and
rebuilt the params from those dicts at build time. Every field the dict had no key for was
silently lost: ``symmetry_operation`` (so a bond to a symmetry mate restrained the wrong
pair of atoms), ``slack``, ``limit``, ``top_out``, and planarity and parallelity restraints
entirely — which were counted as "unsupported" and discarded. Nothing about them needed
supporting; they only needed not to be thrown away.

See :mod:`pxviewer.desktop` for the wiring and the authoring UI (which turns two/three/four
picked atoms into an edit).
"""

from __future__ import annotations

import math
import operator
import threading
from collections.abc import Mapping, Sequence

import numpy as np

from typing import Any, List, Optional, Tuple

# The structured edits are carried on a cctbx model here, so restraint builds pick them up.
_ATTR = "_pxviewer_edits"

KIND_ARITY = {"bond": 2, "angle": 3, "dihedral": 4}

#: Sigmas used when the *user authors* an edit in the GUI, where there is no file to read
#: one from and clicking "add a bond restraint" has to mean something. Deliberately **not**
#: applied to a PHIL: a file that leaves sigma out is refused by :func:`validate`, cctbx's
#: own check, rather than quietly restrained at a tightness nobody chose.
AUTHORING_SIGMA = {"bond": 0.02, "angle": 3.0, "dihedral": 20.0}


def _require_interface(value: Any, methods: Tuple[str, ...], label: str) -> Any:
    if value is None or any(not callable(getattr(value, method, None))
                            for method in methods):
        raise ValueError(f"{label} does not provide {', '.join(methods)}")
    return value


def _model(model: Any, methods: Tuple[str, ...] = ()) -> Any:
    return _require_interface(
        model,
        ("get_default_pdb_interpretation_scope",) + tuple(methods),
        "model")


def _scope(scope: Any) -> Any:
    if scope is None or any(not hasattr(scope, kind) for kind in EDIT_FIELDS):
        raise ValueError("edits scope must provide the geometry_restraints.edits fields")
    return scope


def _kind(kind: Any) -> str:
    if not isinstance(kind, str) or kind not in EDIT_FIELDS:
        raise ValueError(f"unknown edit kind {kind!r}")
    return kind


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a positive integer, got {value!r}") from exc
    if number <= 0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return int(number)


def _index(value: Any, upper: int, label: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    try:
        index = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be an integer, got {value!r}") from exc
    if not 0 <= index < upper:
        raise IndexError(f"no edit at position {index}")
    return int(index)


def _sequence(value: Any, label: str) -> list:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a sequence")
    return list(value)


def _text(value: Any, label: str) -> str:
    if (not isinstance(value, str) or not value or "\0" in value
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError(f"{label} must be a non-empty string without control characters, got {value!r}")
    return value


def _point(value: Any) -> Any:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"geometry point must be a finite 3-vector, got {value!r}")
    point = np.asarray(value)
    if (point.shape != (3,) or point.dtype == bool
            or point.dtype.kind not in "iuf"
            or any(isinstance(v, (bool, np.bool_)) for v in np.asarray(value, dtype=object).flat)):
        raise ValueError(f"geometry point must be a finite 3-vector, got {value!r}")
    point = point.astype(float)
    if not np.isfinite(point).all():
        raise ValueError(f"geometry point must be finite, got {value!r}")
    return point


def _master_scope(model: Any) -> Any:
    """cctbx's own pdb_interpretation phil scope, taken from the model.

    The master, not a hand-rolled subset: everything a user may legitimately write is
    defined in it, and fetching against it is what makes their file mean the same thing
    here as it does to phenix.
    """
    return model.get_default_pdb_interpretation_scope()


def _standalone_master() -> Any:
    """The edits scope alone, for reading a file with no model in hand.

    Carries the ``.alias = refinement.geometry_restraints`` the full master has, so a file
    phenix.refine wrote (``refinement.geometry_restraints.edits``) resolves as well as a
    bare ``geometry_restraints.edits``.
    """
    import iotbx.phil
    from mmtbx.monomer_library.pdb_interpretation import geometry_restraints_edits_str

    return iotbx.phil.parse(
        "geometry_restraints\n  .alias = refinement.geometry_restraints\n{\n"
        "  edits {\n%s\n  }\n}" % geometry_restraints_edits_str)


def edits_from_phil(text: str, model: Any = None) -> Any:
    """Fetch a ``geometry_restraints.edits`` PHIL string against cctbx's master.

    Returns the extracted ``edits`` scope -- cctbx's own object, with every field it
    defines, including the ones pxviewer has no opinion about (``symmetry_operation``,
    ``slack``, ``limit``, ``top_out``, planarity and parallelity restraints).

    This deliberately does **not** convert to any structure of pxviewer's own. An earlier
    version parsed each edit into a dict and rebuilt the params from those dicts at build
    time, which silently dropped every field the dict had no key for: a symmetry-related
    metal bond lost its ``symmetry_operation`` and was restrained to the wrong atom, and
    planarity restraints were counted and discarded. The file the user wrote is now handed
    to cctbx as-is and the proxies fall out of it normally.
    """
    if (not isinstance(text, str) or "\0" in text
            or any((ord(c) < 32 and c not in "\t\n\r") or ord(c) == 127
                   for c in text)):
        raise ValueError(f"edits PHIL must be text, got {text!r}")
    if model is not None:
        model = _model(model)

    import iotbx.phil

    master = _master_scope(model) if model is not None else _standalone_master()
    extracted = master.fetch(sources=[iotbx.phil.parse(text)]).extract()
    return extracted.geometry_restraints.edits


def empty_edits(model: Any = None) -> Any:
    """An edits scope with nothing in it."""
    return edits_from_phil("", model)


def validate(scope: Any) -> None:
    """Check an edits scope with cctbx's own validator, raising on anything incomplete.

    ``pdb_interpretation.validate_geometry_edits_params`` is the check phenix runs over
    this scope, and it has to be called deliberately: nothing inside ``model.process``
    invokes it, so an edit missing its ``sigma`` or its ideal value is not refused there
    -- it is **silently skipped**, and the user is left with a restraint they believe is
    holding two atoms together and is not.

    Calling cctbx's function rather than writing the same checks here is the point: the
    rules for a well-formed edit belong to cctbx, and a copy of them would drift.
    """
    from mmtbx.monomer_library.pdb_interpretation import validate_geometry_edits_params

    validate_geometry_edits_params(_scope(scope))


#: The edit kinds cctbx defines, and the atom-selection fields each one carries. Order is
#: the order they are listed to the user.
EDIT_FIELDS = {
    "bond": ("atom_selection_1", "atom_selection_2"),
    "angle": ("atom_selection_1", "atom_selection_2", "atom_selection_3"),
    "dihedral": ("atom_selection_1", "atom_selection_2", "atom_selection_3",
                 "atom_selection_4"),
    "planarity": ("atom_selection",),
    "parallelity": ("atom_selection_1", "atom_selection_2"),
}

#: What each kind calls its target value, and how to render it.
_IDEAL_FIELD = {"bond": "distance_ideal", "angle": "angle_ideal",
                "dihedral": "angle_ideal", "parallelity": "target_angle_deg"}


def entries(scope: Any):
    """``(kind, object)`` for every populated edit in ``scope``, in cctbx's own order.

    A *view* of the scope for display and removal -- never a copy that gets applied. An
    entry counts as populated when its selections are filled in; cctbx's extract yields no
    empty templates, but a partially written one should not be listed as a restraint.
    """
    scope = _scope(scope)
    out = []
    for kind, fields in EDIT_FIELDS.items():
        raw = getattr(scope, kind, None)
        if raw is None:
            continue
        if isinstance(raw, (str, bytes, Mapping)) or not isinstance(raw, Sequence):
            raise ValueError(f"{kind} edits must be a sequence")
        for obj in raw:
            selections_of(kind, obj)  # malformed entries are not silently skipped
            out.append((kind, obj))
    return out


def selections_of(kind: str, obj: Any) -> List[str]:
    kind = _kind(kind)
    fields = EDIT_FIELDS[kind]
    if any(not hasattr(obj, field) for field in fields):
        raise ValueError(f"{kind} edit does not provide its atom selections")
    selections = [getattr(obj, f) for f in fields]
    if any(not isinstance(s, str) or not s.strip() for s in selections):
        raise ValueError(f"{kind} edit has an empty atom selection")
    return [_text(s, f"{kind} atom selection") for s in selections]


def summarize(kind: str, obj: Any) -> str:
    """A one-line human label for the edits list in the UI."""
    kind = _kind(kind)
    if kind in _IDEAL_FIELD and not hasattr(obj, _IDEAL_FIELD[kind]):
        raise ValueError(f"{kind} edit does not provide {_IDEAL_FIELD[kind]}")
    tags = [_short(s) for s in selections_of(kind, obj)]
    sigma = getattr(obj, "sigma", None)
    if sigma is not None:
        sigma = _finite_number(sigma, f"{kind} sigma")
    suffix = f"  (\u03c3 {sigma:g})" if sigma is not None else ""
    if kind == "bond":
        value = _finite_number(obj.distance_ideal, "bond distance_ideal")
        symop = getattr(obj, "symmetry_operation", None)
        via = f"  [{symop}]" if symop else ""
        return f"bond  {tags[0]} \u2013 {tags[1]}   {value:.2f} \u00c5{via}{suffix}"
    if kind == "angle":
        return (f"angle  {tags[0]} \u2013 {tags[1]} \u2013 {tags[2]}   "
                f"{_finite_number(obj.angle_ideal, 'angle ideal'):.1f}\u00b0{suffix}")
    if kind == "dihedral":
        return (f"dihedral  {tags[0]} \u2013 {tags[1]} \u2013 {tags[2]} \u2013 {tags[3]}   "
                f"{_finite_number(obj.angle_ideal, 'dihedral ideal'):.1f}\u00b0{suffix}")
    if kind == "planarity":
        return f"planarity  {tags[0]}{suffix}"
    target = getattr(obj, "target_angle_deg", 0)
    if target is None:
        target = 0
    return (f"parallelity  {tags[0]} \u2013 {tags[1]}   "
            f"{_finite_number(target, 'parallelity target'):.1f}\u00b0{suffix}")


def count(scope: Any) -> int:
    return len(entries(scope))


def merge(scope: Any, other: Any) -> int:
    """Append ``other``'s edits onto ``scope``. Returns how many were added."""
    scope = _scope(scope)
    incoming_by_kind = {
        kind: [obj for k, obj in entries(other) if k == kind]
        for kind in EDIT_FIELDS
    }
    added = 0
    for kind, incoming in incoming_by_kind.items():
        if incoming:
            setattr(scope, kind, list(getattr(scope, kind, None) or []) + incoming)
            added += len(incoming)
    return added


def remove(scope: Any, index: int) -> None:
    """Drop the ``index``-th populated edit, numbered as :func:`entries` lists them."""
    scope = _scope(scope)
    listing = entries(scope)
    index = _index(index, len(listing), "edit index")
    kind, target = listing[index]
    setattr(scope, kind,
            [obj for obj in getattr(scope, kind) if obj is not target])


def new_entry(model: Any, kind: str, selections: List[str], *, ideal: float,
              sigma: float, periodicity: int = 1) -> Any:
    """A populated cctbx edit object of ``kind``, for the GUI's authoring path.

    Written as PHIL and fetched back, rather than assembled field by field. It is the same
    round trip a file takes, so an authored edit and a loaded one are the same kind of
    object with the same defaults filled in, and there is still no place where pxviewer
    decides what an edit is made of.
    """
    model = _model(model)
    kind = _kind(kind)
    fields = EDIT_FIELDS[kind]
    selections = _sequence(selections, "atom selections")
    if len(selections) != len(fields):
        raise ValueError("a %s needs %d selections (got %d)"
                         % (kind, len(fields), len(selections)))
    selections = [_text(selection, "atom selection")
                  for selection in selections]
    ideal = _finite_number(ideal, f"{kind} ideal")
    if ideal <= 0:
        raise ValueError(f"{kind} ideal must be positive")
    sigma = _finite_number(sigma, f"{kind} sigma")
    if sigma <= 0:
        raise ValueError(f"{kind} sigma must be positive")
    if kind == "dihedral":
        periodicity = _positive_int(periodicity, "dihedral periodicity")
    elif _positive_int(periodicity, "periodicity") != 1:
        raise ValueError("periodicity only applies to dihedral edits")

    lines = ["    action = add"]
    for field, selection in zip(fields, selections):
        lines.append('    %s = "%s"' % (field, selection.replace('"', "'")))
    if kind in _IDEAL_FIELD:
        lines.append("    %s = %.6f" % (_IDEAL_FIELD[kind], ideal))
    lines.append("    sigma = %.6f" % sigma)
    if kind == "dihedral":
        lines.append("    periodicity = %d" % periodicity)

    text = "geometry_restraints.edits {\n  %s {\n%s\n  }\n}" % (
        kind, "\n".join(lines))
    return getattr(edits_from_phil(text, model), kind)[0]


def add_entry(scope: Any, obj: Any, kind: str) -> None:
    scope = _scope(scope)
    kind = _kind(kind)
    selections_of(kind, obj)
    current = getattr(scope, kind, None)
    if current is None:
        current = []
    elif isinstance(current, (str, bytes, Mapping)) or not isinstance(current, Sequence):
        raise ValueError(f"{kind} edits must be a sequence")
    setattr(scope, kind, list(current) + [obj])


def edits_as_phil(scope: Any, model: Any = None) -> str:
    """Serialize an edits scope back to PHIL text, via cctbx's own formatter.

    ``fetch_diff`` rather than a plain format, so the file holds what the user actually
    set and not the whole master: every default a bare format emits -- an empty ``angle``
    block, ``symmetry_operation = None``, ``action = *add delete change`` -- is noise in a
    file someone has to read, and ``excessive_bond_distance_limit = 10`` is a setting they
    never made.

    Still cctbx doing the writing, though. A field pxviewer never looks at is written out
    if the user set it, and means the same thing when the file is read back -- by this, by
    phenix, or by a person.
    """
    scope = _scope(scope)
    if model is not None:
        model = _model(model)
    master = _master_scope(model) if model is not None else _standalone_master()
    params = master.fetch(sources=[]).extract()
    params.geometry_restraints.edits = scope
    diff = master.fetch_diff(source=master.format(python_object=params))
    block = diff.get_without_substitution("geometry_restraints.edits")
    block = block[0] if isinstance(block, list) else block
    text = _require_interface(block, ("as_str",), "edits PHIL block").as_str()
    if not isinstance(text, str) or not text:
        raise ValueError("edits PHIL serialization did not produce text")
    return "\n".join([
        "# Custom geometry-restraints edits, written by pxviewer.",
        "# Bond/angle/dihedral restraints added on top of the monomer-library defaults \u2014",
        "# e.g. a covalent-ligand link or metal coordination the library does not know.",
        "# Read by cctbx/phenix (refinement.geometry_restraints.edits) and by pxviewer.",
        "geometry_restraints {",
        text.rstrip(),
        "}",
        "",
    ])


def _short(selection: str) -> str:
    """Compact an atom selection to 'A/145 SG' for the list, keeping chain/resseq/name."""
    parts = {}
    toks = str(selection).split()
    for key in ("chain", "resseq", "resid", "name", "resname"):
        if key in toks:
            i = toks.index(key)
            if i + 1 < len(toks):
                parts[key] = toks[i + 1].strip("'\"")
    chain = parts.get("chain", "")
    res = parts.get("resseq", parts.get("resid", ""))
    name = parts.get("name", "")
    label = "/".join(x for x in (chain, res) if x)
    return f"{label} {name}".strip() or str(selection)


def selection_for_atom(model: Any, atom_index: int) -> str:
    """A cctbx atom-selection string uniquely naming one atom of ``model`` — chain, residue
    and atom name (plus altloc if any) — for authoring an edit from a picked atom."""
    model = _require_interface(model, ("get_hierarchy",), "model")
    hierarchy = _require_interface(model.get_hierarchy(), ("atoms",), "model hierarchy")
    atoms = _require_interface(
        hierarchy.atoms(), ("size", "__getitem__"), "model atoms")
    if isinstance(atom_index, (bool, np.bool_)):
        raise ValueError(f"atom index must be an integer, got {atom_index!r}")
    try:
        atom_index = operator.index(atom_index)
    except TypeError as exc:
        raise ValueError(f"atom index must be an integer, got {atom_index!r}") from exc
    size = atoms.size()
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 0:
        raise ValueError("model atoms must report a non-negative size")
    if not 0 <= atom_index < size:
        raise IndexError(f"no atom at index {atom_index}")
    atom = atoms[atom_index]
    try:
        ag = atom.parent()             # atom_group: resname, altloc
        rg = ag.parent()               # residue_group: resseq, icode
        chain = rg.parent()            # chain: id
        chain_id = chain.id.strip() or "A"
        resseq = rg.resseq.strip()
        atom_name = atom.name.strip()
        altloc = ag.altloc.strip()
        icode = rg.icode.strip()
    except (AttributeError, TypeError) as exc:
        raise ValueError("model atom does not provide selection labels") from exc
    for label, text in (("chain", chain_id), ("resseq", resseq),
                        ("atom name", atom_name), ("altloc", altloc),
                        ("icode", icode)):
        if label in ("chain", "resseq", "atom name") and not text:
            raise ValueError(f"model atom has no {label} label")
        if text:
            _text(text, f"model atom {label} label")
            if any(c.isspace() for c in text):
                raise ValueError(f"model atom {label} label must be a single token")
    terms = [f"chain {chain_id}", f"resseq {resseq}", f"name {atom_name}"]
    if altloc:
        terms.append(f"altloc {altloc}")
    if icode:
        terms.append(f"icode {icode}")
    return " and ".join(terms)


def geometry_value(kind: str, points: List[Any]) -> float:
    """The current distance (Å) / angle / dihedral (deg) of ``points`` (each an (x,y,z)),
    so an edit authored from picked atoms defaults its target to what is already there."""
    arities = {"bond": 2, "angle": 3, "dihedral": 4}
    if not isinstance(kind, str) or kind not in arities:
        raise ValueError(f"geometry kind must be bond, angle or dihedral, got {kind!r}")
    points = _sequence(points, "geometry points")
    if len(points) != arities[kind]:
        raise ValueError(
            f"a {kind} needs {arities[kind]} geometry points, got {len(points)}")
    p = [_point(x) for x in points]
    if kind == "bond":
        value = float(np.linalg.norm(p[0] - p[1]))
    elif kind == "angle":
        u, v = p[0] - p[1], p[2] - p[1]
        denominator = float(np.linalg.norm(u) * np.linalg.norm(v))
        if denominator <= 0:
            raise ValueError("angle points must not be coincident")
        c = float(np.dot(u, v) / denominator)
        value = float(np.degrees(np.arccos(max(-1.0, min(1.0, c)))))
    else:
        # dihedral p0-p1-p2-p3
        b1, b2, b3 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        b2_norm = float(np.linalg.norm(b2))
        if (b2_norm <= 0 or np.linalg.norm(n1) <= 0 or np.linalg.norm(n2) <= 0
                or not np.isfinite([b1, b2, b3, n1, n2]).all()):
            raise ValueError("dihedral points must not be coincident or collinear")
        m = np.cross(n1, b2 / b2_norm)
        x, y = float(np.dot(n1, n2)), float(np.dot(m, n2))
        value = float(np.degrees(np.arctan2(y, x)))
    if not math.isfinite(value):
        raise ValueError(f"{kind} geometry is not finite")
    return value


def get_edits(model: Any) -> Any:
    """The edits scope carried on ``model`` -- cctbx's own object, never a copy of it."""
    model = _model(model)
    scope = getattr(model, _ATTR, None)
    if scope is None:
        scope = empty_edits(model)
        setattr(model, _ATTR, scope)
    return scope


#: Serializes restraint builds; see build_restraints.
_BUILD_LOCK = threading.Lock()

#: Public alias of ``_BUILD_LOCK`` for *mutators*, not builders: ``model.process()``
#: reads ``crystal_symmetry()`` at entry and stamps a rebuilt one at the end, so a
#: symmetry/frame write that lands while a build is in flight (pairing installing the
#: map's working frame over a background restraint warm, figfuzz n04) is silently
#: overwritten. Hold the same lock around those writes and either order is correct.
RESTRAINT_BUILD_LOCK = _BUILD_LOCK


def set_edits(model: Any, scope: Any) -> None:
    """Carry an edits scope on ``model`` so the next restraint build applies it.

    Refuses anything that is not one. This module used to take a list of dicts, and a
    caller still passing that shape was not corrected -- the value was stored, ``entries``
    found no ``bond`` attribute on a list, and the build applied nothing at all. No error,
    no restraint, and a test that had been checking a custom bond quietly checked nothing.
    An argument of the wrong type is worth a sentence rather than a silence.
    """
    model = _model(model)
    if scope is None:
        scope = empty_edits(model)
    elif not all(hasattr(scope, kind) for kind in EDIT_FIELDS):
        raise ValueError(
            "edits are a cctbx geometry_restraints.edits scope, not %s -- build one with "
            "edits_from_phil() or empty_edits() and add to it with new_entry()"
            % type(scope).__name__)
    else:
        entries(scope)  # refuse malformed restraint entries before storing them
    setattr(model, _ATTR, scope)


#: Load-time inferred bond pairs kept on the model for union-on-rebuild.
_BASELINE_ATTR = "_pxviewer_baseline_bonds"
_BASELINE_LABELS_ATTR = "_pxviewer_baseline_labels"


def _atom_labels(model: Any) -> list:
    """A per-i_seq identity label — catches a hierarchy rebuild shifting an
    index onto a different atom before a baseline pair is restored onto it."""
    return [(a.chain_id, a.resid(), a.name, a.altloc, a.resname)
            for a in model.get_hierarchy().atoms_with_labels()]


def _bond_table(model: Any) -> dict:
    """{sorted i_seq pair: (distance_ideal, weight, slack, limit, top_out)}
    for every bond proxy the restraints manager currently carries."""
    rm = model.get_restraints_manager()
    proxies = rm.geometry.pair_proxies(
        sites_cart=model.get_sites_cart()).bond_proxies.simple
    table = {}
    for p in proxies:
        key = (min(int(p.i_seqs[0]), int(p.i_seqs[1])),
               max(int(p.i_seqs[0]), int(p.i_seqs[1])))
        table[key] = (float(p.distance_ideal), float(p.weight),
                      float(p.slack), float(p.limit), bool(p.top_out))
    return table


def _edited_out_bond_pairs(model: Any, scope: Any) -> set:
    """Bond pairs an authored edit explicitly deletes — never restored."""
    removed = set()
    for entry in getattr(scope, "bond", None) or []:
        if getattr(entry, "action", "add") not in ("delete", "remove"):
            continue
        try:
            sels = [model.selection(getattr(entry, f"atom_selection_{n}"))
                    for n in (1, 2)]
            idx = [int(s.iselection()[0]) for s in sels
                   if s is not None and s.count_selected() == 1]
            if len(idx) == 2:
                removed.add((min(idx), max(idx)))
        except Exception:
            continue
    return removed


def _restore_baseline_bonds(model: Any, scope: Any) -> int:
    """Re-add load-time inferred bonds the positional rebuild dropped.

    Rebuilds infer bonds from *current* coordinates: a pair tugged past the
    inference distance ceases to look bonded and silently leaves the restraint
    set (figfuzz: tug Zn + any edits call + minimize -> 4.32 A instead of
    2.30 A). The first build on a model snapshots its inferred pairs; here we
    union them back — unless an authored edit explicitly deleted the pair, or
    the hierarchy shifted the i_seqs onto different atoms (labels recorded at
    baseline catch that)."""
    baseline = getattr(model, _BASELINE_ATTR, None)
    labels = getattr(model, _BASELINE_LABELS_ATTR, None)
    if baseline is None:
        setattr(model, _BASELINE_ATTR, _bond_table(model))
        setattr(model, _BASELINE_LABELS_ATTR, _atom_labels(model))
        return 0
    current = _bond_table(model)
    removed = _edited_out_bond_pairs(model, scope)
    now_labels = _atom_labels(model)
    from cctbx_geometry_restraints_ext import bond_simple_proxy
    proxies = []
    for (i, j), (ideal, weight, slack, limit, top_out) in baseline.items():
        if (i, j) in current or (i, j) in removed:
            continue
        if i >= len(now_labels) or j >= len(now_labels) or labels is None \
                or now_labels[i] != labels[i] or now_labels[j] != labels[j]:
            continue
        proxies.append(bond_simple_proxy(
            i_seqs=(i, j), distance_ideal=ideal, weight=weight,
            slack=slack, limit=limit, top_out=top_out, origin_id=0))
    if proxies:
        # Default cutoff caps at 5.1 A — a baseline pair tugged farther than
        # that is exactly the case this restore exists for, so size the ASU
        # buffer for the pairs actually being re-added.
        sites = np.asarray(model.get_sites_cart().as_numpy_array())
        farthest = max(np.linalg.norm(sites[p.i_seqs[0]] - sites[p.i_seqs[1]])
                       for p in proxies)
        model.get_restraints_manager().geometry\
            .add_new_bond_restraints_in_place(
                proxies, model.get_sites_cart(),
                max_distance_between_connecting_atoms=5.0 + farthest)
    setattr(model, "_pxviewer_restored_bonds", len(proxies))
    return len(proxies)


def build_restraints(model: Any, *, make_restraints: bool = True, force: bool = False) -> None:
    """Process ``model``'s restraints, folding in any edits carried on it — the one call
    every pxviewer restraint build (minimize, drag) goes through, so custom bonds/angles/
    dihedrals are honored everywhere.

    ``force=False`` (minimize/drag): reuse an existing restraints manager if there is one —
    matching the old ``process()`` behavior and avoiding a costly rebuild every minimize
    cycle. The manager it reuses already reflects the current edits, because changing them
    goes through ``force=True``, which unsets and rebuilds. ``force=True`` (after edits
    change): always rebuild, so an edit added or removed takes effect (and a cleared edit
    is really gone — ``process()`` only drops the old manager when given explicit params).

    Serialized across threads. Building replaces the model's restraints manager in place, so
    two builds of the same model at once leave it in a state neither asked for. There is a
    real chance of that: the drag pre-warm runs on its own thread precisely so the user is
    not waiting on it, while minimize and the drag itself build from theirs. The lock is
    global rather than per-model because a build is rare, seconds long, and CPU-bound —
    letting two run at once would not help even on different models.
    """
    model = _model(
        model,
        ("restraints_manager_available", "get_default_pdb_interpretation_params",
         "process"))
    make_restraints = _strict_bool(make_restraints, "make_restraints")
    force = _strict_bool(force, "force")
    with _BUILD_LOCK:
        if not force and model.restraints_manager_available():
            return
        params = model.get_default_pdb_interpretation_params()
        # pdb_interpretation defaults to swapping symmetric-pair coordinates
        # (ASP OD1/OD2, PHE/TYR rings, ...) so names conform to IUPAC. That is a
        # validation nicety for phenix — here it silently mutates sites_cart
        # away from the file's atom order, and every i_seq-keyed structure
        # pxviewer keeps (streamed wire, selection cache, measure/edit atoms)
        # diverges from the model by ~2.5 A on those atoms.
        params.pdb_interpretation.flip_symmetric_amino_acids = False
        scope = getattr(model, _ATTR, None)
        if scope is not None and count(scope):
            # cctbx skips an incomplete edit rather than refusing it, so check first --
            # see validate().
            validate(scope)
            # The user's scope, handed over whole. Nothing is rebuilt from an
            # intermediate of pxviewer's own, so nothing cctbx understands is lost on
            # the way -- see edits_from_phil.
            params.geometry_restraints.edits = scope
        model.process(pdb_interpretation_params=params, make_restraints=make_restraints)
        if make_restraints and model.restraints_manager_available():
            _restore_baseline_bonds(model, scope)
