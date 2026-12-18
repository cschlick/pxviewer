"""Metal-coordination figure: cctbx-typed bonds vs. what the file presents.

Loads thermolysin (1LNF — a Zn site plus four Ca sites), asks cctbx's ion
machinery (``mmtbx.ions`` — allowed donor atoms, residues, backbone atoms,
coordination-number and geometry rules) which bonds each metal should make,
draws exactly those as ``metal-coordination`` interactions, and photographs
them next to the same view drawn plain — the structure as the coordinate
file alone presents it. The Ca sites are the sharpest contrast: real
coordination runs through backbone carbonyl oxygens and long (2.8 A)
sidechain bonds — typed bonds invisible to the bare model.
pxviewer draws only cctbx-object content; no inferred-contact overlay is
drawn anywhere in this figure. Panels land in fig_metals/; ``compose`` joins
them.

    python fig_metals.py                    # capture + compose
    python fig_metals.py --compose-only     # re-grid existing fig_metals/*.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from pxviewer.regression.visual.harness import (
    _call_session,
    dispose,
    make_app,
    pump,
    settle,
    wait_viewer,
)
from pxviewer.loader import sample_structure_path

OUT = Path(__file__).resolve().parent / "fig_metals"
PDB_ID = "1LNF"
SITES = [("ca", "CA", "901"), ("zn", "ZN", "800")]
PANEL_NAMES = tuple(f"{k}_{v}" for k, *_ in SITES for v in ("cctbx", "plain"))


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"{label} must be a path, got {value!r}")
    try:
        return Path(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a path, got {value!r}") from exc


def _output_dir(value):
    path = _path(value, "figure output directory")
    if path.exists() and not path.is_dir():
        raise ValueError(f"figure output path is not a directory: {value!r}")
    return path


def _input_file(value, label):
    path = _path(value, label)
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {value!r}")
    return path


def _safe_name(value, label="shot name"):
    if not isinstance(value, str) or not value.strip() or "\0" in value or \
            value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError(f"{label} must stay in the output directory: {value!r}")
    return value


def _png(value, label="screenshot"):
    if not isinstance(value, (bytes, bytearray, memoryview)) or not value:
        raise ValueError(f"{label} must be PNG bytes, got {value!r}")
    data = bytes(value)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{label} is not PNG data")
    return data


def _write_bytes(path, data):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _write_image(path, image):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".png", dir=str(path.parent))
    os.close(fd)
    try:
        image.save(temp_name)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def shot(app, name: str):
    name = _safe_name(name)
    out_dir = _output_dir(OUT)
    if not out_dir.is_dir():
        raise ValueError(f"figure output directory does not exist: {out_dir}")
    png = _png(_call_session(app, "screenshot", 30), f"screenshot {name}")
    path = out_dir / f"{name}.png"
    _write_bytes(path, png)
    print(f"  {path.name}")
    return path


def cctbx_coordination(model, metal_atom) -> list:
    """Coordination bonds cctbx asserts for one metal atom: donors within
    reach whose element is allowed for that ion, whose residue is an allowed
    coordinating residue or water, and backbone atoms only where the ion's
    own parameters permit them (Ca/Mg sites genuinely use peptide carbonyls).

    Returns ``(kind, metal_i_seq, donor_i_seq, label)`` tuples.
    """
    from mmtbx.ions import server
    import numpy as np

    atoms = list(model.get_hierarchy().atoms())
    sites = model.get_sites_cart().as_numpy_array()
    mp = server.get_metal_parameters(metal_atom.element.strip())
    if mp is None:
        raise ValueError(f"{metal_atom.id_str()} is not a known ion")
    allowed_atoms = set(mp.allowed_coordinating_atoms or ())
    allowed_res = set(mp.allowed_coordinating_residues or ())
    allowed_bb = set(mp.allowed_backbone_atoms or ())
    mxyz = sites[metal_atom.i_seq]
    pairs = []
    for a in atoms:
        if a.i_seq == metal_atom.i_seq:
            continue
        if a.element.strip() not in allowed_atoms:
            continue
        parent = a.parent()
        resname = parent.resname.strip() if parent is not None else ""
        backbone = resname not in ("HOH", "WAT") and \
                a.name.strip() in ("N", "CA", "C", "O")
        if backbone and a.name.strip() not in allowed_bb:
            continue
        if resname not in ("HOH", "WAT") and allowed_res and \
                resname not in allowed_res:
            continue
        d = float(np.linalg.norm(sites[a.i_seq] - mxyz))
        if 0.4 < d < 3.2:
            pairs.append(("metal-coordination", int(metal_atom.i_seq),
                          int(a.i_seq), f"{a.id_str()} {d:.2f} A"))
    return pairs


def frame_site(app, model, pairs):
    """Aim at the metal, radius covering the site, viewing down a direction
    that spreads the tetrahedron (roughly perpendicular to its mean bond)."""
    import numpy as np

    sites = model.get_sites_cart().as_numpy_array()
    metal_i = pairs[0][1]
    donor_i = sorted({a for _, _, a, _ in pairs if a != metal_i} |
                     {b for _, b, _, _ in pairs if b != metal_i})
    center = sites[metal_i]
    span = np.linalg.norm(sites[donor_i] - center, axis=1).max()
    bonds = sites[donor_i] - center
    mean = bonds.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-3:
        mean = np.array([0.0, 1.0, 0.0]); norm = 1.0
    up = mean / norm  # donors ring the view axis -> bonds lie in the plane
    view = np.cross(up, [0.0, 0.0, 1.0])
    if np.linalg.norm(view) < 0.1:
        view = np.cross(up, [1.0, 0.0, 0.0])
    view /= np.linalg.norm(view)
    app._control_session().orient_camera(
        center.tolist(), up.tolist(), view.tolist(), float(span) + 6.0)


def fetch_pdb(pdb_id: str) -> Path:
    """The structure this figure is about, downloaded beside the script."""
    path = OUT / f"{pdb_id.lower()}.pdb"
    if not path.is_file():
        import urllib.request
        urllib.request.urlretrieve(
            f"https://files.rcsb.org/download/{pdb_id}.pdb", path)
    return path


def capture() -> dict:
    import numpy as np

    app = make_app()
    shots = {}
    try:
        wait_viewer(app)
        app.load_file(str(fetch_pdb(PDB_ID)))
        pump(until=lambda: len(app._models) >= 1, timeout=90)
        settle(2.0)
        session = app._control_session()
        session.set_background("#ffffff")
        session.set_representation("ball_and_stick")
        model = app._models[-1]["session"].model
        atoms = list(model.get_hierarchy().atoms())
        xyz = model.get_sites_cart().as_numpy_array()

        for key, element, resseq in SITES:
            metal = next(a for a in atoms
                         if a.element.strip() == element
                         and f"{element} E {resseq}" in a.id_str())
            pairs = cctbx_coordination(model, metal)
            print(f"{key}: {metal.id_str()} x{len(pairs)}")
            for _, _, _, label in pairs:
                print("   ", label)
            frame_site(app, model, pairs)
            settle(1.5)
            session.set_interactions([(k, a, b) for k, a, b, _ in pairs])
            settle(1.5)
            shots[f"{key}_cctbx"] = shot(app, f"{key}_cctbx")
            session.clear_interactions()
            settle(2.0)
            shots[f"{key}_plain"] = shot(app, f"{key}_plain")
    finally:
        dispose(app)
    return shots


def compose(shots: dict) -> Path:
    """Two panels side by side, lettered (a) cctbx / (b) inferred."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def trim(img: Image.Image) -> Image.Image:
        a = np.asarray(img.convert("RGB"))
        mask = (a < 245).any(axis=-1)
        if not mask.any():
            return img
        rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        return img.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))

    if shots is None:
        shots = {}
    if not isinstance(shots, Mapping):
        raise ValueError("panel shots must be a name-to-path mapping")
    unknown = set(shots) - set(PANEL_NAMES)
    if unknown:
        raise ValueError(f"unknown panel names: {sorted(unknown)!r}")
    out_dir = _output_dir(OUT)
    if shots:
        paths = {}
        for name in PANEL_NAMES:
            if name not in shots:
                raise ValueError(f"missing panel shot: {name!r}")
            paths[name] = _input_file(shots[name], f"panel {name}")
    else:
        if not out_dir.is_dir():
            raise ValueError(f"figure output directory does not exist: {out_dir}")
        paths = {name: _input_file(out_dir / f"{name}.png", f"panel {name}")
                 for name in PANEL_NAMES}
    panels = {name: trim(Image.open(path).convert("RGB"))
              for name, path in paths.items()}

    cell_w, cell_h, pad, label_h = 900, 700, 18, 46
    width = 2 * cell_w + 3 * pad
    height = 2 * (cell_h + label_h) + 3 * pad
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("Helvetica.ttc", 30)
    except OSError:
        font = ImageFont.load_default()
    labels = {
        "ca_cctbx": "(a) Ca site E 901 — cctbx metal-coordination",
        "ca_plain": "(b) same view — no typed contacts",
        "zn_cctbx": "(c) Zn site E 800 — cctbx metal-coordination",
        "zn_plain": "(d) same view — no typed contacts",
    }
    for i, name in enumerate(PANEL_NAMES):
        img = panels[name].copy()
        img.thumbnail((cell_w, cell_h))
        r, c = divmod(i, 2)
        x = pad + c * (cell_w + pad)
        y = pad + r * (cell_h + label_h + pad)
        draw.text((x, y), labels[name], fill="black", font=font)
        canvas.paste(img, (x + (cell_w - img.width) // 2,
                           y + label_h + (cell_h - img.height) // 2))
    out = Path(__file__).resolve().parent / "fig_metals.png"
    _write_image(out, canvas)
    print(f"composed -> {out}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--compose-only", action="store_true",
                        help="re-grid existing fig_metals/*.png")
    try:
        args = parser.parse_args(argv)
        out_dir = _output_dir(OUT)
    except ValueError as exc:
        parser.error(str(exc))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.compose_only:
        compose({})
        return 0
    shots = capture()
    if shots:
        compose(shots)
    return 0


if __name__ == "__main__":
    sys.exit(main())
