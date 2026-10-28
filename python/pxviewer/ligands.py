"""Place a small-molecule ligand — from the monomer library or a SMILES string — and fit
it into density.

For a library component the ideal coordinates come from geostd (the same CIFs that carry
the restraints), so any of its ~54,000 entries can be dropped in centered on a chosen point
(a marker). For anything else, a SMILES string is embedded to a 3D conformer by rdkit and
that conformer's geometry is written into a monomer restraint CIF on the fly, so a novel
ligand is placed and restrained the same way. Either way, where a map is available the
placed model is settled into the local density with a large radius of convergence via
explode-and-refine (``mmtbx.refinement.real_space.explode_and_refine`` — the engine inside
phenix/lifi's fit, but license-clean and needing no boxing).

Everything here is cctbx + rdkit (both BSD); no phenix. See :mod:`pxviewer.desktop` for
the marker wiring.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import threading
from collections.abc import Mapping
from typing import Any, List, Optional, Tuple

import numpy as np

from .cctbx_io import _require_interface


# os.chdir is process-global, and explode_and_refine calls can overlap on
# background job threads. Without this lock one fit's cwd restore can fire
# while another is still writing, so its scratch PDBs land in the user's cwd.
_EAR_CWD_LOCK = threading.Lock()

__all__ = ["available", "ideal_atoms", "build_ligand_model",
           "build_ligand_from_smiles", "restraints_cif_text", "coarse_orient",
           "fit_into_density", "unknown_ligands", "restraints_from_residue",
           "apply_generated_restraints"]


def _component_code(code: Any, *, required: bool = True,
                    max_length: Optional[int] = None) -> str:
    if code is None:
        if required:
            raise ValueError("ligand code must be a non-empty string")
        return ""
    if not isinstance(code, str):
        raise ValueError(f"ligand code must be a string, got {code!r}")
    normalized = code.strip().upper()
    if required and not normalized:
        raise ValueError("ligand code must be a non-empty string")
    if "\0" in normalized or "/" in normalized or "\\" in normalized \
            or any(c.isspace() for c in normalized):
        raise ValueError(f"ligand code must be one CIF-safe token, got {code!r}")
    if max_length is not None and len(normalized) > max_length:
        raise ValueError(
            f"ligand code must be at most {max_length} characters, got {code!r}")
    return normalized


def _smiles_text(smiles: Any) -> str:
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES must be a non-empty string")
    if "\0" in smiles or any(c.isspace() for c in smiles):
        raise ValueError("SMILES must be one token")
    return smiles


def _center(value: Any) -> np.ndarray:
    if isinstance(value, (str, bytes)):
        raise ValueError("center must be a finite (x, y, z) coordinate")
    center = np.asarray(value)
    object_view = np.asarray(value, dtype=object)
    if center.shape != (3,) or center.dtype == bool or center.dtype.kind not in "iuf" \
            or any(isinstance(v, (bool, np.bool_)) for v in object_view.flat):
        raise ValueError("center must be a finite (x, y, z) coordinate")
    center = center.astype(float)
    if not np.isfinite(center).all():
        raise ValueError("center must contain finite coordinates")
    return center


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not np.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    try:
        import operator
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a positive integer, got {value!r}") from exc
    if number <= 0:
        raise ValueError(f"{label} must be positive, got {value!r}")
    return int(number)


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a bool, got {value!r}")
    return value


def _model(model: Any, label: str = "model", extra_methods: tuple = ()) -> Any:
    return _require_interface(
        model,
        ("get_hierarchy", "get_sites_cart", "set_sites_cart", "crystal_symmetry",
         "get_xray_structure") + tuple(extra_methods),
        label)


def _sequence(value: Any, label: str) -> list:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a sequence, got {value!r}")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence, got {value!r}") from exc


def _text_list(value: Any, label: str) -> List[str]:
    items = _sequence(value, label)
    if not items or not all(
            isinstance(item, str) and item.strip() and "\0" not in item
            for item in items):
        raise ValueError(f"{label} must contain non-empty strings")
    return items


def _coordinate_array(value: Any, label: str = "model sites") -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite (N, 3) coordinate array") from exc
    if array.ndim != 2 or array.shape[1] != 3 or array.dtype.kind not in "iuf" \
            or not np.isfinite(array).all():
        raise ValueError(f"{label} must be a finite (N, 3) coordinate array")
    return array


def _sites_array(sites: Any, label: str = "model sites") -> np.ndarray:
    sites = _require_interface(sites, ("as_numpy_array",), label)
    return _coordinate_array(sites.as_numpy_array(), label)


def _model_sites(model: Any) -> np.ndarray:
    return _sites_array(model.get_sites_cart())


def _unit_cell(model: Any) -> Any:
    symmetry = model.crystal_symmetry()
    if symmetry is None:
        return None
    symmetry = _require_interface(
        symmetry, ("unit_cell", "space_group"), "crystal symmetry")
    unit_cell = _require_interface(
        symmetry.unit_cell(), ("parameters", "fractionalize"), "unit cell")
    parameters = _sequence(unit_cell.parameters(), "unit cell parameters")
    if len(parameters) != 6 or any(
            isinstance(v, (bool, np.bool_)) for v in parameters) \
            or not np.isfinite(np.asarray(parameters, dtype=float)).all():
        raise ValueError("unit cell parameters must be six finite numbers")
    return unit_cell


def _map_data(map_data: Any) -> Any:
    map_data = _require_interface(map_data, ("all", "as_numpy_array"), "map data")
    values = _sequence(map_data.all(), "map dimensions")
    if len(values) != 3:
        raise ValueError("map dimensions must be three positive integers")
    shape = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("map dimensions must be three positive integers")
        try:
            import operator
            value = operator.index(value)
        except TypeError as exc:
            raise ValueError("map dimensions must be three positive integers") from exc
        if value <= 0:
            raise ValueError("map dimensions must be three positive integers")
        shape.append(int(value))
    array = np.asarray(map_data.as_numpy_array())
    if array.ndim != 3 or tuple(array.shape) != tuple(shape) \
            or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("map data must be a finite 3-D array matching its dimensions")
    return map_data


def _hierarchy(model: Any) -> Any:
    hierarchy = _require_interface(
        model.get_hierarchy(), ("atoms", "as_pdb_string"), "model hierarchy")
    atoms = _require_interface(
        hierarchy.atoms(), ("size", "__len__", "__getitem__"), "hierarchy atoms")
    size = atoms.size()
    if isinstance(size, (bool, np.bool_)):
        raise ValueError("hierarchy atoms must report a nonnegative size")
    try:
        count = int(size)
    except (TypeError, ValueError) as exc:
        raise ValueError("hierarchy atoms must report a nonnegative size") from exc
    if count < 0:
        raise ValueError("hierarchy atoms must report a nonnegative size")
    return hierarchy


def _restraint_objects(model: Any) -> list:
    objects = _sequence(
        model.get_restraint_objects() or [], "model restraint objects")
    out = []
    for item in objects:
        pair = _sequence(item, "model restraint object")
        if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0] \
                or "\0" in pair[0] or pair[1] is None:
            raise ValueError("model restraint objects must be (filename, object) pairs")
        out.append((pair[0], pair[1]))
    return out


def _monomer_root() -> Optional[str]:
    from .geometry import monomer_library_root

    return monomer_library_root()


def _cif_path(code: Any) -> Optional[str]:
    """geostd buckets a component by its lowercased first character: ``g/data_GOL.cif``."""
    root = _monomer_root()
    if code is None or not isinstance(code, str):
        raise ValueError(f"ligand code must be a string, got {code!r}")
    code = _component_code(code, required=False)
    if not root or not code:
        return None
    path = os.path.join(root, code[0].lower(), f"data_{code}.cif")
    return path if os.path.isfile(path) else None


def available(code: Any) -> bool:
    """Whether the monomer library has this component with ideal coordinates."""
    return _cif_path(code) is not None


def ideal_atoms(code: Any) -> Tuple[List[str], List[str], np.ndarray]:
    """``(names, elements, xyz)`` ideal coordinates for a monomer, straight from geostd.

    ``xyz`` is an ``(N, 3)`` array. Raises ValueError if the component is not in the
    library or carries no coordinates.
    """
    import iotbx.cif

    path = _cif_path(code)
    if path is None:
        raise ValueError(f"no monomer '{code.upper()}' in the library")
    block = iotbx.cif.reader(file_path=path).model()[f"comp_{code.upper()}"]
    try:
        names = _text_list(block["_chem_comp_atom.atom_id"], "monomer atom names")
        elements = _text_list(
            block["_chem_comp_atom.type_symbol"], "monomer element symbols")
        xyz = np.array(
            [[float(x), float(y), float(z)] for x, y, z in zip(
                block["_chem_comp_atom.x"], block["_chem_comp_atom.y"],
                block["_chem_comp_atom.z"])],
            dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"monomer '{code.upper()}' has no ideal coordinates") from exc
    if len(names) != len(elements) or xyz.shape != (len(names), 3) \
            or not np.isfinite(xyz).all():
        raise ValueError(f"monomer '{code.upper()}' has malformed ideal coordinates")
    return names, elements, xyz


def build_ligand_model(code: str, center, *, crystal_symmetry: Any = None,
                       data_manager: Any = None) -> Any:
    """A restraints-ready cctbx model of ``code``, its centroid moved to ``center``.

    ``crystal_symmetry`` should be the frame the model will live/refine in (e.g. the
    paired map's) so a later fit indexes the density correctly; without one a loose P1
    box around the ligand is used, which is fine for placing but not for fitting.
    """
    code = _component_code(code)
    center = _center(center)
    if crystal_symmetry is not None:
        _require_interface(
            crystal_symmetry, ("unit_cell", "space_group"), "crystal symmetry")
    if data_manager is not None:
        _require_interface(
            data_manager, ("process_model_str", "get_model"), "data manager")
    names, elements, xyz = ideal_atoms(code)
    placed = xyz - xyz.mean(axis=0) + center  # centroid -> center
    # One residue whose name is the code, so cctbx finds its restraints in the same
    # library the coordinates came from — no restraint CIF needed.
    model = _assemble_model(placed, names, elements, code.upper(),
                            crystal_symmetry=crystal_symmetry, data_manager=data_manager)
    # Carry the library's own geostd CIF so it can be saved too — it already holds the
    # library's provenance, so it is copied verbatim (no rdkit block).
    path = _cif_path(code)
    if path is not None:
        try:
            with open(path) as fh:
                setattr(model, _RESTRAINTS_CIF_ATTR, fh.read())
        except OSError:  # pragma: no cover - unreadable library file
            pass
    return model


def build_ligand_from_smiles(smiles: str, code: str, center, *,
                             crystal_symmetry: Any = None,
                             data_manager: Any = None) -> Any:
    """A restraints-ready cctbx model of an arbitrary ``smiles`` ligand, centroid at
    ``center`` — for anything not in the monomer library.

    rdkit parses the SMILES, adds hydrogens and embeds a 3D conformer (cleaned up with
    MMFF); that single conformer supplies both the coordinates and — measured off it — the
    ideal bond lengths and angles, which are written into a monomer restraint CIF that
    cctbx reads to build the geometry. Coordinates and restraints therefore come from the
    same source, so the placed model is immediately fit-ready, exactly like
    :func:`build_ligand_model`. ``code`` is the (<=3-char) residue name it is filed under.

    Raises ValueError if rdkit cannot parse or embed the SMILES.
    """
    smiles = _smiles_text(smiles)
    code = "LIG" if code is None else _component_code(code, max_length=3)
    center = _center(center)
    if crystal_symmetry is not None:
        _require_interface(
            crystal_symmetry, ("unit_cell", "space_group"), "crystal symmetry")
    if data_manager is not None:
        _require_interface(
            data_manager, ("process_model_str", "get_model"), "data manager")
    names, elements, xyz, cif_object, cif_text = _smiles_restraints(smiles, code)
    placed = xyz - xyz.mean(axis=0) + center  # centroid -> center
    model = _assemble_model(placed, names, elements, code,
                            crystal_symmetry=crystal_symmetry, data_manager=data_manager,
                            restraint_objects=[(f"{code}.cif", cif_object)])
    # Keep the exact CIF that built these restraints on the model, so it can be saved as a
    # geostd-style monomer file later — same bytes cctbx used, not a regenerated conformer.
    setattr(model, _RESTRAINTS_CIF_ATTR, cif_text)
    return model


_RESTRAINTS_CIF_ATTR = "_pxviewer_restraints_cif"


def restraints_cif_text(model: Any) -> Optional[str]:
    """The geostd-style restraint CIF that built ``model``'s geometry, if one is carried
    (SMILES-derived ligands, and library ligands via :func:`build_ligand_model`). ``None``
    for an ordinary model whose restraints come from the library at large."""
    text = getattr(model, _RESTRAINTS_CIF_ATTR, None)
    if text is not None and not isinstance(text, str):
        raise ValueError("carried ligand restraints must be CIF text or None")
    return text


def _assemble_model(placed: np.ndarray, names: List[str], elements: List[str], code: str,
                    *, crystal_symmetry: Any = None, data_manager: Any = None,
                    restraint_objects: Any = None) -> Any:
    """A processed, restraints-ready one-residue model from placed coordinates.

    ``crystal_symmetry`` should be the frame the model will live/refine in (e.g. the paired
    map's) so a later fit indexes the density correctly; without one a loose P1 box around
    the ligand is used, fine for placing but not for fitting. ``restraint_objects``, when
    given, carries the ligand's own restraint CIF (the SMILES path); otherwise the residue
    name must resolve in the monomer library.
    """
    from . import cctbx_io
    import mmtbx.model

    names = _text_list(names, "ligand atom names")
    elements = _text_list(elements, "ligand element symbols")
    if len(names) != len(elements):
        raise ValueError("ligand atom names and elements must have the same length")
    placed = _coordinate_array(placed, "ligand coordinates")
    n = len(names)
    if placed.shape[0] != n:
        raise ValueError("ligand coordinates must match their atom names")
    base = cctbx_io.model_from_sites(
        placed, elements=elements, names=names,
        resnames=[code] * n, chains=["A"] * n, resseqs=[900] * n,
        label=code, data_manager=data_manager)
    _model(base, "assembled model", ("crystal_symmetry",))
    model = mmtbx.model.manager(
        model_input=None,
        pdb_hierarchy=base.get_hierarchy(),
        crystal_symmetry=crystal_symmetry or base.crystal_symmetry(),
        restraint_objects=restraint_objects,
        log=None)
    _model(model, "assembled model", ("process",))
    model.process(make_restraints=True)
    _model(model, "assembled model")
    return model


def _smiles_restraints(smiles: str, code: str
                       ) -> Tuple[List[str], List[str], np.ndarray, Any]:
    """``(names, elements, xyz, cif_object)`` for a SMILES ligand.

    The atom names are generated once here and used for both the coordinates and the
    restraint CIF, so cctbx maps the two together. ``cif_object`` is an in-memory
    ``iotbx.cif`` monomer block (``comp_list`` + ``comp_<code>``) with ideal bond/angle
    values read straight off the embedded conformer.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from mmtbx.ligands import rdkit_utils
    import iotbx.cif

    smiles = _smiles_text(smiles)
    code = _component_code(code, max_length=3)
    try:
        # embed3d + addHs: a hydrogen-complete 3D conformer.
        mol = rdkit_utils.mol_from_smiles(smiles.strip(), embed3d=True)
    except Exception as exc:
        raise ValueError(f"rdkit could not build a 3D model from {smiles!r}: {exc}") from exc
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"rdkit could not embed a conformer for {smiles!r}")
    try:  # tidy the geometry so measured ideals are sensible; not fatal if it can't
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:  # pragma: no cover - force field just not parameterized
        pass

    conf = mol.GetConformer()
    xyz = _coordinate_array(
        np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                   conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())]),
        "embedded ligand coordinates")
    elements = _text_list(
        [a.GetSymbol() for a in mol.GetAtoms()], "embedded ligand elements")
    if xyz.shape[0] != len(elements):
        raise ValueError("rdkit produced mismatched ligand coordinates and elements")
    # Unique PDB-style names: element symbol + a per-element running index (C1, C2, O1…).
    counts: dict = {}
    names = []
    for el in elements:
        counts[el] = counts.get(el, 0) + 1
        names.append(f"{el}{counts[el]}")

    provenance = _rdkit_provenance(mol, smiles)
    cif_text = _monomer_cif_text(mol, code, names, elements, xyz, provenance)
    cif_object = iotbx.cif.reader(input_string=cif_text).model()
    return names, elements, xyz, cif_object, cif_text


def _rdkit_provenance(mol: Any, smiles: str) -> dict:
    """What rdkit knows about the ligand, for the restraint CIF's provenance block: the
    canonical structure (SMILES / InChI / InChIKey), formula and charge, and the rdkit
    version that produced it. Best-effort — any field rdkit cannot supply is just omitted."""
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    prov: dict = {"input_smiles": (smiles or "").strip(),
                  "rdkit_version": rdkit.__version__}
    try:  # the depositor-facing structure is the H-suppressed graph
        noh = Chem.RemoveHs(mol)
        prov["canonical_smiles"] = Chem.MolToSmiles(noh)
        prov["formula"] = rdMolDescriptors.CalcMolFormula(noh)
        prov["formal_charge"] = Chem.GetFormalCharge(mol)
    except Exception:  # pragma: no cover - odd molecules
        pass
    try:  # InChI needs rdkit's InChI support; skip cleanly if absent
        inchi = Chem.MolToInchi(mol) or ""
        if inchi:
            prov["inchi"] = inchi
            prov["inchikey"] = Chem.InchiToInchiKey(inchi)
    except Exception:  # pragma: no cover - InChI backend missing
        pass
    return prov


_BOND_TYPES = None


def _cif_quote(value: Any) -> str:
    """CIF-quote a value for a loop cell. Double quotes suit SMILES/InChI (which never
    contain a double quote but do contain spaces, ``#``, ``()``, …, all of which end or
    reserve a bare token); a missing value becomes the CIF null ``.``."""
    if value is None or value == "":
        return "."
    return '"' + str(value).replace('"', "'") + '"'


def _provenance_header(code: str, provenance: dict, date: str) -> List[str]:
    """A comment header documenting how these restraints were made — read before trusting
    them: the ideals are measured off one rdkit conformer, not a library or QM."""
    # Two ways in, and the header must not claim the wrong one: a SMILES the user typed
    # is a statement of what the ligand *is*, while one read back out of coordinates is a
    # guess that can be wrong, and anyone judging whether to trust these restraints needs
    # to know which they are holding.
    from_coordinates = provenance.get("derived_from", "").startswith("model coordinates")
    smiles_label = "Perceived SMILES" if from_coordinates else "Source SMILES  "
    if from_coordinates:
        method = [
            "# Method        : bonds perceived from the modeled coordinates by rdkit",
            "#                 (proximity bonding, then bond orders); ideal lengths and",
            "#                 angles MEASURED off a *fresh* conformer of that perceived",
            "#                 chemistry -- NOT off the coordinates, which are usually the",
            "#                 thing being fixed. Nominal esds (bond 0.020 A, angle 3.0 deg).",
            "# Check         : the perceived SMILES above is a guess about chemistry the",
            "#                 model file never stated. Confirm it before refining.",
        ]
    else:
        method = [
            "# Method        : SMILES parsed, hydrogens added, one 3D conformer embedded",
            "#                 (ETKDG) and MMFF-optimized; ideal bond lengths and angles",
            "#                 MEASURED off that single conformer, with nominal esds",
            "#                 (bond 0.020 A, angle 3.0 deg).",
        ]
    lines = [
        "# ---------------------------------------------------------------------------",
        f"# Monomer restraints for {code}, generated by pxviewer.",
        f"# {smiles_label}: {provenance.get('input_smiles', '(unknown)')}",
        f"# Generator     : RDKit {provenance.get('rdkit_version', '(unknown)')}",
    ] + method + [
        "# Caveat        : geometric estimates, not library- or QM-quality restraints —",
        "#                 review (and ideally regularize with AceDRG/eLBOW) before",
        "#                 production refinement.",
    ]
    if provenance.get("formula"):
        lines.append(f"# Formula       : {provenance['formula']}"
                     f"   Formal charge: {provenance.get('formal_charge', '?')}")
    if provenance.get("inchikey"):
        lines.append(f"# InChIKey      : {provenance['inchikey']}")
    lines.append(f"# Generated     : {date}")
    lines.append("# ---------------------------------------------------------------------------")
    return lines


def _monomer_cif_text(mol: Any, code: str, names: List[str], elements: List[str],
                      xyz: np.ndarray, provenance: Optional[dict] = None) -> str:
    """A CCP4-monomer restraint CIF for ``mol`` — ideal bond/angle values off its
    conformer. Enough for cctbx to build a full geometry restraints manager: atoms (with
    the element as its own generic energy type, which the energy library accepts), bonds,
    and every bond–bond angle. ``provenance`` (rdkit facts, see :func:`_rdkit_provenance`)
    is woven in as a comment header, ``_chem_comp`` fields, and a standard
    ``_pdbx_chem_comp_descriptor`` block so the saved file records where it came from."""
    import datetime

    from rdkit import Chem

    global _BOND_TYPES
    if _BOND_TYPES is None:
        _BOND_TYPES = {Chem.BondType.SINGLE: "single", Chem.BondType.DOUBLE: "double",
                       Chem.BondType.TRIPLE: "triple", Chem.BondType.AROMATIC: "aromatic"}

    def angle(i: int, j: int, k: int) -> float:
        u, v = xyz[i] - xyz[j], xyz[k] - xyz[j]
        c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        return math.degrees(math.acos(max(-1.0, min(1.0, c))))

    prov = provenance or {}
    date = datetime.date.today().isoformat()
    charge = prov.get("formal_charge")
    n_all = mol.GetNumAtoms()
    n_nh = sum(1 for e in elements if e != "H")
    out = _provenance_header(code, prov, date)
    out += [
        "data_comp_list", "loop_",
        "_chem_comp.id", "_chem_comp.three_letter_code", "_chem_comp.name",
        "_chem_comp.group", "_chem_comp.number_atoms_all",
        "_chem_comp.number_atoms_nh", "_chem_comp.desc_level",
        "_chem_comp.formula", "_chem_comp.pdbx_formal_charge", "_chem_comp.pdbx_initial_date",
        f"{code} {code} 'ligand from SMILES' non-polymer {n_all} {n_nh} . "
        f"{_cif_quote(prov.get('formula'))} {charge if charge is not None else '.'} {date}",
        f"data_comp_{code}", "loop_",
        "_chem_comp_atom.comp_id", "_chem_comp_atom.atom_id", "_chem_comp_atom.type_symbol",
        "_chem_comp_atom.type_energy", "_chem_comp_atom.x", "_chem_comp_atom.y",
        "_chem_comp_atom.z",
    ]
    for i in range(n_all):
        out.append(f"{code} {names[i]} {elements[i]} {elements[i]} "
                   f"{xyz[i][0]:.4f} {xyz[i][1]:.4f} {xyz[i][2]:.4f}")

    out += ["loop_", "_chem_comp_bond.comp_id", "_chem_comp_bond.atom_id_1",
            "_chem_comp_bond.atom_id_2", "_chem_comp_bond.type",
            "_chem_comp_bond.value_dist", "_chem_comp_bond.value_dist_esd"]
    neighbors: dict = {i: set() for i in range(n_all)}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        neighbors[i].add(j)
        neighbors[j].add(i)
        dist = float(np.linalg.norm(xyz[i] - xyz[j]))
        out.append(f"{code} {names[i]} {names[j]} "
                   f"{_BOND_TYPES.get(b.GetBondType(), 'single')} {dist:.4f} 0.020")

    out += ["loop_", "_chem_comp_angle.comp_id", "_chem_comp_angle.atom_id_1",
            "_chem_comp_angle.atom_id_2", "_chem_comp_angle.atom_id_3",
            "_chem_comp_angle.value_angle", "_chem_comp_angle.value_angle_esd"]
    for j in range(n_all):  # every pair of bonds sharing atom j is an angle about j
        ns = sorted(neighbors[j])
        for a in range(len(ns)):
            for b in range(a + 1, len(ns)):
                i, k = ns[a], ns[b]
                out.append(f"{code} {names[i]} {names[j]} {names[k]} "
                           f"{angle(i, j, k):.3f} 3.0")

    # The structure's provenance, the standard mmCIF way: which program produced which
    # descriptor. cctbx ignores this category, so it rides along without disturbing the
    # restraints, and any tool reading the file back learns exactly where it came from.
    version = prov.get("rdkit_version", ".")
    descriptors = [
        ("SMILES", prov.get("input_smiles")),
        ("SMILES_CANONICAL", prov.get("canonical_smiles")),
        ("InChI", prov.get("inchi")),
        ("InChIKey", prov.get("inchikey")),
    ]
    rows = [(kind, val) for kind, val in descriptors if val]
    if rows:
        out += ["loop_", "_pdbx_chem_comp_descriptor.comp_id",
                "_pdbx_chem_comp_descriptor.type", "_pdbx_chem_comp_descriptor.program",
                "_pdbx_chem_comp_descriptor.program_version",
                "_pdbx_chem_comp_descriptor.descriptor"]
        for kind, val in rows:
            out.append(f"{code} {kind} RDKit {version} {_cif_quote(val)}")
    return "\n".join(out) + "\n"


def coarse_orient(model: Any, map_data: Any, *, step_deg: int = 30) -> Any:
    """Rotate the rigid ligand about its centroid to the best-scoring orientation in the
    density, centroid held where it is. Gives explode-and-refine a good starting
    orientation — the thing it can otherwise get trapped away from for a compact ligand,
    since it perturbs and refines but does not itself do a global rotation search.

    A coarse Euler grid, each orientation scored by summed density at the atoms
    (``maptbx.real_space_target_simple``). Rigid + a C++ score, so a few hundred–thousand
    evaluations stay well under a second. Writes the winning orientation onto ``model``.
    """
    model = _model(model)
    map_data = _map_data(map_data)
    step_deg = _positive_int(step_deg, "orientation step")

    from cctbx import maptbx
    from cctbx.array_family import flex
    from scitbx.math import euler_angles

    unit_cell = _unit_cell(model)
    if unit_cell is None:
        raise ValueError("ligand orientation needs a model with crystal symmetry")
    sites = model.get_sites_cart()
    sites_xyz = _sites_array(sites)
    centered = sites_xyz - sites_xyz.mean(axis=0)
    center = sites_xyz.mean(axis=0)

    def score(sc):
        value = maptbx.real_space_target_simple(
            unit_cell=unit_cell, density_map=map_data, sites_cart=sc)
        value = _finite_number(value, "orientation score")
        return value

    best_score, best_sites = score(sites), sites  # baseline: leave it as placed
    for a in range(0, 360, step_deg):
        for b in range(0, 181, step_deg):
            for c in range(0, 360, step_deg):
                rot = np.array(euler_angles.xyz_matrix(a, b, c)).reshape(3, 3)
                cand = flex.vec3_double(
                    np.ascontiguousarray(centered @ rot.T + center))
                s = score(cand)
                if s > best_score:
                    best_score, best_sites = s, cand
    model.set_sites_cart(best_sites)
    return model


def fit_into_density(model: Any, map_data: Any, *, resolution: float = 3.0,
                     number_of_trials: int = 20, nproc: int = 1,
                     presearch: bool = True) -> Any:
    """Fit ``model`` into ``map_data`` with a large radius of convergence.

    First a coarse rotational pre-search (``presearch``) rotates the rigid ligand to the
    best-scoring orientation in the density, then
    ``mmtbx.refinement.real_space.explode_and_refine`` does many trials of a big random
    perturbation ('explode') then real-space refine, scored by map correlation, best
    kept — so orientation *and* conformation are searched. The pre-search matters because
    explode perturbs from wherever it starts; a badly-oriented compact ligand can trap
    it. ``map_data`` and ``model`` must share a crystal symmetry (frame). Returns the
    fitted sites as an ``(N, 3)`` numpy array (also written back onto ``model``). No
    boxing needed.
    """
    model = _model(model, extra_methods=("get_restraints_manager",))
    map_data = _map_data(map_data)
    hierarchy = _hierarchy(model)
    xray_structure = _require_interface(
        model.get_xray_structure(), ("sites_cart",), "xray structure")
    restraints = model.get_restraints_manager()
    if restraints is None or getattr(restraints, "geometry", None) is None:
        raise ValueError("restraints manager must provide a geometry")
    if _unit_cell(model) is None:
        raise ValueError("ligand fitting needs a model with crystal symmetry")
    resolution = _finite_number(resolution, "ligand fit resolution")
    if resolution <= 0:
        raise ValueError("ligand fit resolution must be positive")
    number_of_trials = _positive_int(number_of_trials, "ligand fit trials")
    nproc = _positive_int(nproc, "ligand fit processor count")
    presearch = _strict_bool(presearch, "ligand fit presearch")
    if presearch:
        coarse_orient(model, map_data)

    from mmtbx.refinement.real_space import explode_and_refine

    # explode_and_refine writes scratch PDBs (merged.pdb, …) to the current directory, so
    # run it in a throwaway temp dir, with the chdir serialized across fits. The app's
    # own file I/O uses absolute paths, so the process-wide chdir does not disturb it,
    # and the result is read from memory below.
    tmp = tempfile.mkdtemp(prefix="pxviewer-ligand-")
    with _EAR_CWD_LOCK:
        cwd = os.getcwd()
        try:
            os.chdir(tmp)
            ear = explode_and_refine.run(
                xray_structure=xray_structure,
                pdb_hierarchy=hierarchy,
                map_data=map_data,
                restraints_manager=restraints,
                resolution=resolution,
                number_of_trials=number_of_trials,
                nproc=nproc,
                # Keep the single best-by-correlation trial. The default "merge_models"
                # scoring averages the ensemble, and its merge step is broken under
                # Python 3 in this mmtbx (an uncomparable-object sort); "cc" takes the
                # best pose, which is what a ligand fit wants anyway.
                score_method=["cc"],
                show=False,
                log=None)
        finally:
            os.chdir(cwd)
            shutil.rmtree(tmp, ignore_errors=True)
    ear_xray = _require_interface(
        getattr(ear, "xray_structure", None), ("sites_cart",),
        "ligand fit result")
    sites = ear_xray.sites_cart()
    result = _sites_array(sites, "ligand fit sites")
    if result.shape != _model_sites(model).shape:
        raise ValueError("ligand fit result changed the atom count")
    model.set_sites_cart(sites)
    return result


# -- ligands the monomer library does not know --------------------------------
#
# A model carrying a ligand cctbx cannot type has no restraints at all -- not for the
# ligand, and not for the protein around it, because pdb_interpretation refuses the whole
# file. So minimize, drag, the Geometry tables and validation are all unavailable over one
# unrecognized residue. rdkit can read the chemistry back out of the coordinates, which is
# enough to write the monomer dictionary cctbx is asking for.


def unknown_ligands(model: Any) -> List[dict]:
    """Residues whose atoms cctbx cannot assign an energy type to.

    Asked of cctbx rather than worked out here: ``pdb_interpretation`` builds a registry
    of nonbonded energy types while it interprets the file and records exactly which atoms
    it could not place, so this reads that registry instead of second-guessing what the
    monomer library contains. Checking a residue name against the library is *not*
    equivalent -- a code the library knows still fails when the model's atom names do not
    match the entry's, which is a common way for a hand-edited ligand to break.

    Returns one dict per residue: ``{"code", "chain", "resseq", "i_seqs", "n_atoms"}``.
    Empty when the model interprets cleanly, which is the usual case and costs one
    interpretation pass to establish.
    """
    model = _model(model, extra_methods=("get_restraint_objects",))
    hierarchy = _hierarchy(model)
    _unit_cell(model)
    pdb_text = hierarchy.as_pdb_string(
        crystal_symmetry=model.crystal_symmetry())
    if not isinstance(pdb_text, str) or not pdb_text.strip() or "\0" in pdb_text:
        raise ValueError("model hierarchy must serialize to non-empty PDB text")

    import mmtbx.monomer_library.pdb_interpretation as pdb_interpretation
    import mmtbx.monomer_library.server

    import iotbx.pdb

    pdb_inp = iotbx.pdb.input(
        source_info=None,
        lines=pdb_text.splitlines())

    # Any dictionary the model already carries is registered first, or a ligand that has
    # just been given restraints would be reported as still needing them.
    mon_lib_srv = mmtbx.monomer_library.server.server()
    for file_name, cif_object in _restraint_objects(model):
        try:
            mon_lib_srv.process_cif_object(cif_object, file_name=file_name)
        except Exception:  # pragma: no cover - a dictionary cctbx will reject anyway
            pass

    with open(os.devnull, "w") as devnull:
        processed = pdb_interpretation.process(
            mon_lib_srv=mon_lib_srv,
            ener_lib=mmtbx.monomer_library.server.ener_lib(),
            pdb_inp=pdb_inp,
            log=devnull)
    chain_proxies = getattr(processed, "all_chain_proxies", None)
    registry = getattr(chain_proxies, "nonbonded_energy_type_registry", None)
    pdb_atoms = getattr(chain_proxies, "pdb_atoms", None)
    if registry is None or pdb_atoms is None or not callable(
            getattr(registry, "get_unknown_atoms", None)):
        raise ValueError("ligand interpretation returned malformed chain proxies")
    raw_atoms = _sequence(
        registry.get_unknown_atoms(pdb_atoms, return_iseqs=True) or [],
        "unknown atom indices")
    atoms = []
    for index in raw_atoms:
        if isinstance(index, (bool, np.bool_)):
            raise ValueError("unknown atom indices must be integers")
        try:
            import operator
            atoms.append(int(operator.index(index)))
        except TypeError as exc:
            raise ValueError("unknown atom indices must be integers") from exc
    if not atoms:
        return []

    # The registry flags the atoms it could not type, which is usually only part of the
    # residue -- hydrogens often type fine while their heavy atoms do not. A dictionary
    # has to describe the whole residue, and perceiving chemistry from a subset of a
    # molecule fails outright, so each flagged atom is widened to its whole atom group.
    hierarchy_atoms = hierarchy.atoms()
    if min(atoms) < 0 or max(atoms) >= int(hierarchy_atoms.size()):
        raise ValueError("unknown atom index outside the model")
    grouped: dict = {}
    for i_seq in atoms:
        group = hierarchy_atoms[int(i_seq)].parent()
        residue = group.parent()
        try:
            key = (residue.parent().id.strip(), residue.resseq.strip(),
                   group.resname.strip())
            i_seqs = [int(a.i_seq) for a in group.atoms()]
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("model hierarchy returned malformed residue atoms") from exc
        grouped.setdefault(key, set()).update(i_seqs)
    return [{"chain": chain, "resseq": resseq, "code": code,
             "i_seqs": sorted(i_seqs), "n_atoms": len(i_seqs)}
            for (chain, resseq, code), i_seqs in sorted(grouped.items())]


def restraints_from_residue(model: Any, i_seqs: List[int], code: str) -> Tuple[str, str]:
    """``(cif_text, smiles)`` -- a monomer dictionary for one residue, read off its atoms.

    rdkit infers the bonds from interatomic distances and then the bond orders from the
    resulting graph, which is how a ligand with no dictionary can still be given one.

    **The ideal values do not come from the model's own coordinates.** They are measured
    off a *fresh* conformer embedded and MMFF-optimized from the perceived chemistry, for
    the reason that makes this worth doing at all: a ligand needing restraints is usually
    one that is modeled badly, and measuring its ideals off the geometry as-built would
    restrain it to the distortion you were trying to fix. The atom order is preserved from
    the perceived molecule, so those ideals still land on the right atoms.

    The names in the dictionary are the model's own, so cctbx matches the two without the
    caller renaming anything.
    """
    model = _model(model, extra_methods=("select",))
    hierarchy = _hierarchy(model)
    hierarchy_atoms = hierarchy.atoms()
    code = _component_code(code)
    if isinstance(i_seqs, (str, bytes, Mapping)):
        raise ValueError("ligand atom indices must be a sequence of integers")
    try:
        raw_indices = list(i_seqs)
    except TypeError as exc:
        raise ValueError("ligand atom indices must be a sequence of integers") from exc
    selected = []
    for index in raw_indices:
        if isinstance(index, bool):
            raise ValueError("ligand atom indices must be integers")
        try:
            import operator
            selected.append(int(operator.index(index)))
        except TypeError as exc:
            raise ValueError("ligand atom indices must be integers") from exc
    if not selected:
        raise ValueError("no atoms given for %s" % code)
    if min(selected) < 0 or max(selected) >= int(hierarchy_atoms.size()):
        raise ValueError("ligand atom index outside the model")
    if len(set(selected)) != len(selected):
        raise ValueError("ligand atom indices must be unique")

    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds

    block = _residue_pdb_block(model, selected)
    mol = Chem.MolFromPDBBlock(block, removeHs=False, proximityBonding=True, sanitize=False)
    if mol is None or mol.GetNumAtoms() != len(selected):
        raise ValueError("rdkit could not read %s back from its coordinates" % code)
    try:
        rdDetermineBonds.DetermineBondOrders(mol, charge=0)
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise ValueError(
            "rdkit could not work out the chemistry of %s from its coordinates: %s"
            % (code, exc)) from exc

    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))

    ideal = Chem.Mol(mol)                       # same atom order, clean geometry
    if AllChem.EmbedMolecule(ideal, randomSeed=0xf00d) != 0:
        raise ValueError("rdkit could not embed a clean conformer for %s" % code)
    try:
        AllChem.MMFFOptimizeMolecule(ideal)
    except Exception:  # pragma: no cover - force field simply not parameterized
        pass

    names = _text_list(
        [hierarchy_atoms[i].name.strip() for i in selected],
        "selected ligand atom names")
    elements = _text_list(
        [hierarchy_atoms[i].element.strip() for i in selected],
        "selected ligand elements")
    conformer = ideal.GetConformer()
    xyz = _coordinate_array(
        np.array([[conformer.GetAtomPosition(i).x,
                   conformer.GetAtomPosition(i).y,
                   conformer.GetAtomPosition(i).z]
                  for i in range(ideal.GetNumAtoms())]),
        "ideal ligand coordinates")
    if xyz.shape[0] != len(names):
        raise ValueError("rdkit produced a different ligand atom count")

    provenance = _rdkit_provenance(ideal, smiles)
    provenance["derived_from"] = "model coordinates (bond perception)"
    return _monomer_cif_text(ideal, code, names, elements, xyz, provenance), smiles


def _residue_pdb_block(model: Any, i_seqs: List[int]) -> str:
    """A PDB block holding just these atoms, for rdkit to read.

    Written out rather than handed over as objects because rdkit's reader is what does the
    proximity bonding, and it takes a file format. cctbx does the formatting: a PDB line
    hand-assembled here was wrong by one column -- the altloc field -- which rdkit read as
    a malformed element and turned into an atom bonded to nothing.
    """
    from scitbx.array_family import flex

    selected = _require_interface(
        model.select(flex.size_t([int(i) for i in i_seqs])),
        ("get_hierarchy",), "selected ligand model")
    hierarchy = _require_interface(
        selected.get_hierarchy(), ("as_pdb_string",), "selected ligand hierarchy")
    text = hierarchy.as_pdb_string()
    if not isinstance(text, str) or not text.strip() or "\0" in text:
        raise ValueError("selected ligand must serialize to non-empty PDB text")
    return text


def apply_generated_restraints(model: Any, dictionaries: dict) -> None:
    """Attach generated monomer dictionaries to ``model`` so its next build sees them.

    ``dictionaries`` maps residue code to CIF text. They are added to whatever restraint
    objects the model already carries rather than replacing them, so generating one
    ligand's dictionary does not discard another's.
    """
    import iotbx.cif

    model = _require_interface(
        model, ("get_restraint_objects", "set_restraint_objects"), "model")
    if not isinstance(dictionaries, Mapping) or not dictionaries:
        raise ValueError("generated restraints must be a non-empty code->CIF mapping")
    parsed = []
    for raw_code, cif_text in dictionaries.items():
        code = _component_code(raw_code)
        if not isinstance(cif_text, str) or not cif_text.strip():
            raise ValueError(f"restraints for {code} must be non-empty CIF text")
        parsed.append((code, iotbx.cif.reader(input_string=cif_text).model()))
    parsed.sort(key=lambda item: item[0])

    existing = _restraint_objects(model)
    known = {name for name, _obj in existing}
    for code, cif_object in parsed:
        filename = "%s.cif" % code
        if filename in known:
            continue
        existing.append((filename, cif_object))
    model.set_restraint_objects(existing)
