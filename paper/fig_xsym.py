"""Cross-symmetry bond figure: bonds a renderer cannot draw.

Insulin's T6 hexamer (4INS, space group R 3 :H) places each axial Zn on the
crystallographic threefold axis, occupancy 1/3. cctbx's connectivity
(``plain_pair_sym_table``) records each Zn's three NE2-His10 ligands — one in
the asymmetric unit, two on symmetry-related copies — as real bonds across
the ASU boundary (edges (i, j, rt_mx)). An ASU-only renderer cannot draw two
of the three bonds: the atoms are not in the file.

This script expands the ASU by the two non-identity threefold rotations into
extra chains (E–H, I–L), loads the combined model, and photographs the Zn
site before and after: one His ligand in the ASU view, the full threefold
coordination — two bonds crossing the symmetry boundary — in the expanded
view. Wide panels show the same transition on the whole hexamer.

    python fig_xsym.py                    # capture + compose
    python fig_xsym.py --compose-only     # re-grid existing fig_xsym/*.png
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

OUT = Path(__file__).resolve().parent / "fig_xsym"
PDB_ID = "4INS"
ASU_CHAINS = "ABCD"
# r1 and r2 are the two non-identity threefold ops of R3 in the hexagonal
# setting (verified against plain_pair_sym_table: rt*Zn101 == Zn101).
THREE_FOLD = (("-x+y,-x,z", "EFGH"), ("-y,x-y,z", "IJKL"))
PANEL_NAMES = ("site_asu", "site_xsym", "wide_asu", "wide_xsym")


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


def fetch_pdb(pdb_id: str) -> Path:
    """The structure this figure is about, downloaded beside the script."""
    path = OUT / f"{pdb_id.lower()}.pdb"
    if not path.is_file():
        import urllib.request
        urllib.request.urlretrieve(
            f"https://files.rcsb.org/download/{pdb_id}.pdb", path)
    return path


def expand_pdb(path: Path) -> Path:
    """The ASU plus its two threefold mates, as one PDB file.

    Mate copies come from applying each op in *fractional* space (orthorhombic
    intuitions fail on hexagonal cells — the rotation has off-axis terms) and
    carry protein atoms only: the Zn sits on the special position, so its
    copies coincide with the ASU ion, and waters would only add noise. New
    chains get fresh ids so the viewer can style them as symmetry mates.
    """
    from cctbx import sgtbx, uctbx

    out_path = OUT / f"{path.stem}_expanded.pdb"
    lines = path.read_text().splitlines()
    cryst = next(l for l in lines if l.startswith("CRYST1"))
    a, b, c = (float(cryst[6 + i * 9:15 + i * 9]) for i in range(3))
    al, be, ga = (float(cryst[33 + i * 7:40 + i * 7]) for i in range(3))
    uc = uctbx.unit_cell((a, b, c, al, be, ga))
    ops = [(sgtbx.rt_mx(s), letters) for s, letters in THREE_FOLD]

    asu_atoms = [l for l in lines
                 if l.startswith(("ATOM  ", "HETATM"))]
    protein = [l for l in asu_atoms
               if l.startswith("ATOM") and l[21] in ASU_CHAINS]

    def mate_line(line, rt, new_chain):
        x, y, z = (float(line[30 + i * 8:38 + i * 8]) for i in range(3))
        fx, fy, fz = rt * uc.fractionalize((x, y, z))
        nx, ny, nz = uc.orthogonalize((fx, fy, fz))
        return (line[:21] + new_chain + line[22:30]
                + f"{nx:8.3f}{ny:8.3f}{nz:8.3f}" + line[54:])

    out = [cryst]
    serial = 1
    for line in asu_atoms:
        out.append(f"ATOM  {serial:5d}" + line[11:] if line.startswith("ATOM")
                   else f"HETATM{serial:5d}" + line[11:])
        serial += 1
    for rt, letters in ops:
        for base_chain, new_chain in zip(ASU_CHAINS, letters):
            for line in protein:
                if line[21] == base_chain:
                    out.append("ATOM  " + f"{serial:5d}"
                               + mate_line(line, rt, new_chain)[11:])
                    serial += 1
    out.append("END")
    out_path.write_text("\n".join(out) + "\n")
    print(f"expanded model -> {out_path} ({serial - 1} atoms)")
    return out_path


def _atom_i(model, chain, resseq, name):
    """i_seq of the atom named (chain, resseq, atom-name), or None."""
    atoms = model.get_hierarchy().atoms()
    for a in atoms:
        rg = a.parent().parent()
        if rg.parent().id == chain and rg.resseq.strip() == str(resseq) \
                and a.name.strip() == name:
            return a.i_seq
    return None


def capture() -> dict:
    import numpy as np

    app = make_app()
    shots = {}
    try:
        wait_viewer(app)
        expanded = expand_pdb(fetch_pdb(PDB_ID))
        app.load_file(str(expanded))
        pump(until=lambda: len(app._models) >= 1, timeout=90)
        settle(2.0)
        session = app._control_session()
        session.set_background("#ffffff")
        model = app._models[-1]["session"].model
        xyz = model.get_sites_cart().as_numpy_array()

        mate_chains = "".join(letters for _, letters in THREE_FOLD)
        sel_asu = session.select_by(
            selection="not (" + " or ".join(
                f"chain {c}" for c in mate_chains) + ")")
        sel_mate = session.select_by(
            selection=" or ".join(f"chain {c}" for c in mate_chains))

        # The Zn on the threefold: three His10 NE2 ligands, one per symmetry
        # copy — ASU chain B, threefold mates F (r1) and J (r2).
        zn_i = _atom_i(model, "B", 101, "ZN")
        lig = {c: _atom_i(model, c, 10, "NE2")
               for c in ("B", "F", "J")}
        assert zn_i is not None and all(v is not None for v in lig.values()), \
            "expanded model is missing the site atoms"
        zn = xyz[zn_i]
        for c, i in lig.items():
            d = np.linalg.norm(xyz[i] - zn)
            print(f"  NE2 HIS 10 {c} -> ZN 101 B: {d:.2f} A")
            assert d < 2.5, f"{c}-chain ligand {d:.2f} A — expansion is off"

        zns = [a.i_seq for a in model.get_hierarchy().atoms()
               if a.element.strip() == "ZN"]
        hex_center = xyz[zns].mean(axis=0)
        sel_zn = session.select_by(selection="element ZN")
        sel_his_asu = session.select_by(
            selection="chain B and resseq 10 and resname HIS")
        sel_his_mate = session.select_by(
            selection="(chain F or chain J) and resseq 10 and resname HIS")

        # -- panels (a)/(b): the site, down the threefold axis -------------
        up = xyz[lig["B"]] - zn
        up = up - np.array([0.0, 0.0, up[2]])  # in-plane toward the ASU His
        up /= np.linalg.norm(up)
        view = np.array([0.0, 0.0, 1.0])

        session.set_representation(
            "ball_and_stick", on=sel_asu, opacity=0.5)
        session.add_representation("ball_and_stick", on=sel_his_asu)
        session.add_representation(
            "spacefill", on=sel_zn, color="#9c8bd4",
            params={"sizeFactor": 0.55})
        session.orient_camera(zn.tolist(), up.tolist(), view.tolist(), 7.5)
        settle(1.5)
        session.set_interactions(
            {"metal-coordination": [(int(lig["B"]), int(zn_i))]})
        settle(1.5)
        shots["site_asu"] = shot(app, "site_asu")

        mate_bs = session.add_representation(
            "ball_and_stick", on=sel_mate, color="#8b98a9", opacity=0.45)
        session.add_representation("ball_and_stick", on=sel_his_mate)
        session.set_interactions({"metal-coordination": [
            (int(lig[c]), int(zn_i)) for c in ("B", "F", "J")]})
        settle(1.5)
        shots["site_xsym"] = shot(app, "site_xsym")

        # -- panels (c)/(d): the whole thing, down the axis ----------------
        session.clear_interactions()
        session.set_representation("cartoon", on=sel_asu)
        session.add_representation(
            "spacefill", on=sel_zn, color="#9c8bd4",
            params={"sizeFactor": 0.55})
        session.orient_camera(
            hex_center.tolist(), [1.0, 0.0, 0.0], view.tolist(), 33.0)
        settle(1.5)
        shots["wide_asu"] = shot(app, "wide_asu")

        session.add_representation(
            "cartoon", on=sel_mate, color="#8b98a9", opacity=0.45)
        settle(1.5)
        shots["wide_xsym"] = shot(app, "wide_xsym")
    finally:
        dispose(app)
    return shots


def compose(shots: dict) -> Path:
    """Four panels in a grid: site pair on top, hexamer pair below."""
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
        "site_asu": "(a) axial Zn site — asymmetric unit",
        "site_xsym": "(b) + threefold mates — cross-symmetry bonds",
        "wide_asu": "(c) asymmetric unit (chains A–D)",
        "wide_xsym": "(d) symmetry expansion — the T6 hexamer",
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
    out = Path(__file__).resolve().parent / "fig_xsym.png"
    _write_image(out, canvas)
    print(f"composed -> {out}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--compose-only", action="store_true",
                        help="re-grid existing fig_xsym/*.png")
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
