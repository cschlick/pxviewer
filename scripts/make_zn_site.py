"""Generate the bundled metal-coordination example, pxviewer/data/zn_site.pdb.

A carbonic-anhydrase-like zinc site: a Zn(II) coordinated by three histidines (a real HIS,
lifted from the bundled 1UBQ and rotated so each NE2 points at the metal) plus one water in
the fourth position. cctbx auto-restrains the Zn-His coordination (metal linking), but not
the Zn-water bond — which is exactly what the "restraint edits" tutorials add by hand.

Run from the repo root:  python scripts/make_zn_site.py
"""

import argparse
import os
import pathlib
import stat
import sys
import tempfile

import numpy as np

from iotbx.data_manager import DataManager

from pxviewer import cctbx_io

DATA = pathlib.Path(__file__).resolve().parents[1] / "python" / "pxviewer" / "data"
D = 2.10  # metal-donor coordination distance, Angstrom
TETRAHEDRON = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
HIS_ORDER = ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"]
HIS_REQUIRED = {"CE1", "CD2", "NE2"}


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"{label} must be a path, got {value!r}")
    try:
        return pathlib.Path(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a path, got {value!r}") from exc


def _dir(value, label):
    path = _path(value, label)
    if not path.is_dir():
        raise ValueError(f"{label} is not a directory: {value!r}")
    return path


def _regular_file(value, label):
    path = _path(value, label)
    try:
        mode = os.lstat(path).st_mode
    except OSError as exc:
        raise ValueError(f"{label} is not a file: {value!r}") from exc
    if not stat.S_ISREG(mode):
        raise ValueError(f"{label} is not a regular file: {value!r}")
    return path


def _output_file(value, label):
    path = _path(value, label)
    if not path.name or path.name in (".", "..") or "/" in path.name or \
            "\\" in path.name:
        raise ValueError(f"{label} must be a file path, got {value!r}")
    _dir(path.parent, f"{label} parent")
    if path.exists() and path.is_dir():
        raise ValueError(f"{label} is a directory: {value!r}")
    return path


def _vec3(value, label):
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be a 3-vector, got {value!r}")
    try:
        vec = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a 3-vector, got {value!r}") from exc
    if vec.shape != (3,) or not np.isfinite(vec).all():
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    return vec


def _unit(v):
    v = _vec3(v, "site vector")
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"site vector must have non-zero length, got {v!r}")
    return v / norm


def _rotation(a, b):
    """Rotation mapping unit vector a onto unit vector b (Rodrigues)."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-8:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis = _unit(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _real_histidine(data_dir=DATA):
    data_dir = _dir(data_dir, "bundled data directory")
    source = _regular_file(data_dir / "1ubq.pdb", "histidine source")
    dm = DataManager()
    dm.process_model_file(str(source))
    model = dm.get_model()
    if model is None:
        raise ValueError(f"histidine source did not load as a model: {source}")
    hierarchy = model.get_hierarchy()
    if hierarchy is None:
        raise ValueError("histidine source has no hierarchy")
    groups = [ag for rg in hierarchy.residue_groups()
              for ag in rg.atom_groups() if ag.resname.strip() == "HIS"]
    if not groups:
        raise ValueError(f"histidine source has no HIS residue: {source}")
    coord = {a.name.strip(): _vec3(a.xyz, f"HIS atom {a.name.strip()}")
             for a in groups[0].atoms()}
    missing = HIS_REQUIRED - set(coord)
    if missing:
        raise ValueError(f"histidine source lacks atoms: {sorted(missing)!r}")
    names = [n for n in HIS_ORDER if n in coord]
    return names, np.array([coord[n] for n in names]), coord


def _histidine_schema(value):
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError("histidine data must be a names/coordinates/atoms row")
    try:
        names, xyz, coord = value
    except (TypeError, ValueError) as exc:
        raise ValueError("histidine data must be a names/coordinates/atoms row") from exc
    if isinstance(names, (str, bytes, bytearray)):
        raise ValueError("histidine names must be a sequence")
    try:
        names = list(names)
    except TypeError as exc:
        raise ValueError("histidine names must be a sequence") from exc
    if not names or len(set(names)) != len(names) or \
            any(not isinstance(name, str) or name not in HIS_ORDER
                for name in names):
        raise ValueError(f"histidine names must be unique and from {HIS_ORDER!r}")
    try:
        xyz = np.asarray(xyz, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("histidine coordinates must be a finite Nx3 array") from exc
    if xyz.shape != (len(names), 3) or not np.isfinite(xyz).all():
        raise ValueError("histidine coordinates must be a finite Nx3 array")
    if not isinstance(coord, dict):
        raise ValueError("histidine atom coordinates must be a mapping")
    missing = HIS_REQUIRED - set(coord)
    if missing:
        raise ValueError(f"histidine source lacks atoms: {sorted(missing)!r}")
    coord = {name: _vec3(point, f"HIS atom {name}")
             for name, point in coord.items()
             if isinstance(name, str)}
    return names, xyz, coord


def _write_text(path, text):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".pdb", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def build(out_path=None, data_dir=DATA):
    data_dir = _dir(data_dir, "bundled data directory")
    out_path = _output_file(
        data_dir / "zn_site.pdb" if out_path is None else out_path,
        "zn_site output")
    names, xyz, coord = _histidine_schema(_real_histidine(data_dir))
    try:
        distance = float(D)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"coordination distance must be positive, got {D!r}") from exc
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError(f"coordination distance must be positive, got {D!r}")
    ne2, ce1, cd2 = coord["NE2"], coord["CE1"], coord["CD2"]
    lone_pair = -_unit(_unit(ce1 - ne2) + _unit(cd2 - ne2))  # imidazole N lone pair
    tet = [_unit(np.array(d)) for d in TETRAHEDRON]
    if len(tet) < 4:
        raise ValueError("tetrahedron directions must contain four vectors")

    sites, at_names, elements, chains, resseqs, resnames = [], [], [], [], [], []
    for k, direction in enumerate(tet[:3]):  # three histidines, each NE2 aimed at the metal
        rot = _rotation(lone_pair, -direction)
        placed = (xyz - ne2) @ rot.T + distance * direction
        if placed.shape != (len(names), 3) or not np.isfinite(placed).all():
            raise ValueError("histidine placement produced malformed coordinates")
        for name, point in zip(names, placed):
            sites.append(point)
            at_names.append(name)
            elements.append(name[0])
            chains.append("ABC"[k])
            resseqs.append(1)
            resnames.append("HIS")
    sites.append(np.zeros(3))  # the metal, at the origin
    at_names.append("ZN"); elements.append("ZN"); chains.append("S")
    resseqs.append(1); resnames.append("ZN")
    sites.append(distance * tet[3])  # a coordinating water in the fourth position
    at_names.append("O"); elements.append("O"); chains.append("S")
    resseqs.append(2); resnames.append("HOH")

    sites = np.asarray(sites, dtype=float)
    if sites.shape != (len(at_names), 3) or not np.isfinite(sites).all():
        raise ValueError("generated zn_site coordinates are malformed")
    model = cctbx_io.model_from_sites(
        sites, elements=elements, names=at_names,
        chains=chains, resseqs=resseqs, resnames=resnames, label="zn_site")
    as_pdb = getattr(model, "model_as_pdb", None)
    if not callable(as_pdb):
        raise ValueError("generated model does not provide model_as_pdb()")
    pdb = as_pdb()
    if not isinstance(pdb, str) or not pdb.strip() or "\0" in pdb:
        raise ValueError("generated model did not produce PDB text")
    _write_text(out_path, pdb)
    print(f"wrote {out_path} ({len(sites)} atoms)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args(argv)
    build()


if __name__ == "__main__":
    main(sys.argv[1:])
