"""Bond-source figure: who asserts the connectivity matters.

Same atoms, two renderer regimes. Insulin's axial Zn site (4INS, R 3 :H) is
completed by His10 NE2 ligands on crystallographic threefold mates — the
ghosts are materialized with the real ``show_symmetry_mates`` path, so both
panels hold the identical atom set. The only thing that changes is the
bond layer's source:

- ``infer`` — the ``_pxviewer_bond`` category is dropped and Mol* computes
  bonds from coordinates and chemistry alone. Intra-residue sticks still
  draw, but the ion/water gate admits no bond into the Zn or water units at
  all: the metal sits unbonded inside a tetrahedron of ligands.
- ``cctbx`` — the declared connectivity: restraint proxies (His–Zn, the
  axial water) plus the pair-table cross-symmetry edges resolved onto the
  ghost rows, typed ``metalc`` and drawn as coordination dashes.

    python fig_bonds.py                    # capture + compose
    python fig_bonds.py --compose-only     # re-grid existing fig_bonds/*.png
"""

from __future__ import annotations

import argparse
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

OUT = Path(__file__).resolve().parent / "fig_bonds"
PDB_ID = "4INS"
PANEL_NAMES = ("site_infer", "site_cctbx", "wide_infer", "wide_cctbx")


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
        app.load_file(str(fetch_pdb(PDB_ID)))
        pump(until=lambda: len(app._models) >= 1, timeout=90)
        settle(2.0)
        session = app._control_session()
        session.set_background("#ffffff")
        mid = app._models[-1]["id"]
        model = app._models[-1]["session"].model
        xyz = model.get_sites_cart().as_numpy_array()

        # The axial Zn site: ASU His10 B + two threefold mate copies.
        zn_i = _atom_i(model, "B", 101, "ZN")
        ne2_i = _atom_i(model, "B", 10, "NE2")
        assert zn_i is not None and ne2_i is not None, "site atoms missing"
        result = app.show_symmetry_mates(mid, around=[zn_i])
        print(f"  mates: {result}")
        assert result["ghosts"] > 0, "bonded mates did not materialize"
        wait_viewer(app)
        settle(1.0)

        # Identical styling in both regimes: ghost rows muted so the panel
        # labels ("symmetry mate") are visible in the pixels, Zn undersized.
        session.set_representation("ball_and_stick", opacity=0.5)
        sel_mate = session.select_by(selection="symmetry_mate")
        session.add_representation(
            "ball_and_stick", on=sel_mate, color="#8b98a9")
        sel_zn = session.select_by(selection="element ZN")
        session.add_representation(
            "spacefill", on=sel_zn, color="#9c8bd4",
            params={"sizeFactor": 0.55})

        zn = xyz[zn_i]
        up = xyz[ne2_i] - zn
        up = up - np.array([0.0, 0.0, up[2]])  # in-plane toward the ASU His
        up /= np.linalg.norm(up)
        view = [0.0, 0.0, 1.0]
        zns = [a.i_seq for a in model.get_hierarchy().atoms()
               if a.element.strip() == "ZN"]
        hex_center = xyz[zns].mean(axis=0)

        for source in ("infer", "cctbx"):
            app.set_bond_source(source, mid)
            wait_viewer(app)
            settle(1.0)
            session.orient_camera(zn.tolist(), up.tolist(), view, 9.0)
            settle(1.5)
            shots[f"site_{source}"] = shot(app, f"site_{source}")
            session.orient_camera(
                hex_center.tolist(), [1.0, 0.0, 0.0], view, 33.0)
            settle(1.5)
            shots[f"wide_{source}"] = shot(app, f"wide_{source}")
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
        "site_infer": "(a) axial Zn site — Mol* bond inference",
        "site_cctbx": "(b) same atoms — cctbx-declared bonds",
        "wide_infer": "(c) hexamer — Mol* inference",
        "wide_cctbx": "(d) hexamer — cctbx-declared bonds",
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
    out = Path(__file__).resolve().parent / "fig_bonds.png"
    _write_image(out, canvas)
    print(f"composed -> {out}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--compose-only", action="store_true",
                        help="re-grid existing fig_bonds/*.png")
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
