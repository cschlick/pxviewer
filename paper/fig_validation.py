"""Multi-panel MolProbity validation figure.

Loads the packaged validation-demo structure (1TEC — deliberately imperfect;
see ``pxviewer.loader.SAMPLES``), runs the real validation machinery in the
real app, and photographs each validator's MolProbity markup zoomed on one of
its flagged residues (ball-and-stick), plus the probe2 contact/clash dots on
the hydrogenated sibling model. Panels land in ``fig_validation/``;
``compose`` joins them into ``fig_validation.png`` with Pillow.

    python fig_validation.py                    # capture + compose
    python fig_validation.py --compose-only     # re-grid existing fig_validation/*.png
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

OUT = Path(__file__).resolve().parent / "fig_validation"

# One flagged residue per validator, hand-picked from 1TEC's validation tables
# (real outliers, mid-chain; picks tuned interactively through the app's MCP
# endpoint — see the git history of this file). (validator key, chain, resid,
# caption). rama_z is a whole-model metric with no per-residue markup, so it
# has no panel.
PANELS = [
    ("rotamers", "E", "270", "rotamer outlier (Arg 270, score 0.00)"),
    ("ramachandran", "E", "61", "Ramachandran outlier (Asn 61)"),
    ("cablam", "E", "215", "CaBLAM outlier (Thr 215)"),
    ("cbetadev", "E", "156", "C-beta deviation (Val 156, 0.59 A)"),
    ("omegalyze", "E", "172", "cis-Pro peptide (Pro 172)"),
]
PANEL_NAMES = ("overview",) + tuple(f"zoom_{key}" for key, _, _, _ in PANELS) + (
    "zoom_clashes",)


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


def _positive_seconds(value, label):
    if isinstance(value, (bool, str, bytes, bytearray, complex)):
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive number, got {value!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    return seconds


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


def _vec3(value, label):
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a 3-vector, got {value!r}")
    try:
        vec = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a 3-vector, got {value!r}") from exc
    if len(vec) != 3 or not all(math.isfinite(v) for v in vec):
        raise ValueError(f"{label} must be a finite 3-vector, got {value!r}")
    return vec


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


def wait_jobs(app, timeout: float = 300.0):
    """Pump until every background job drains."""
    timeout = _positive_seconds(timeout, "job wait timeout")
    state = getattr(app, "job_state", None)
    if not callable(state):
        raise ValueError("app must provide job_state()")

    def drained():
        current = state()
        if not isinstance(current, Mapping) or \
                not isinstance(current.get("busy"), bool):
            raise ValueError("job_state() must return a mapping with boolean busy")
        return not current["busy"]

    pump(until=drained, timeout=timeout)
    settle(1.0)


def markups(app, on: set[str]):
    """Show exactly the ``on`` validators' markup; clear the rest."""
    from pxviewer import validation

    if isinstance(on, (str, bytes, bytearray, Mapping)):
        raise ValueError("markup selection must be a set of validator keys")
    try:
        on = set(on)
    except TypeError as exc:
        raise ValueError("markup selection must be a set of validator keys") from exc
    for key in on:
        if not isinstance(key, str) or not key or "\0" in key:
            raise ValueError(f"validator key must be non-empty text, got {key!r}")
    set_markers = getattr(app, "set_validation_markers", None)
    if not callable(set_markers):
        raise ValueError("app must provide set_validation_markers()")
    for spec in validation.validators():
        set_markers(spec.key, spec.key in on)


def clash_center(hentry, top: int = 8):
    """Aim at the worst-overlap cluster: the centroid of the ``top`` longest
    clash spikes, viewed perpendicular to their mean direction so the spikes
    show length. Returns ``(target, up, direction)`` or None with no clashes."""
    import numpy as np
    from pxviewer.live import PROBE_CLASHES

    if not isinstance(hentry, Mapping):
        raise ValueError("model entry must be a mapping")
    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError(f"clash count must be a positive integer, got {top!r}")
    dots = hentry.get("probe_dots")
    if dots is not None and not isinstance(dots, Mapping):
        raise ValueError("probe dots must be a channel mapping")
    clashes = (dots or {}).get(PROBE_CLASHES) or []
    if isinstance(clashes, (str, bytes, bytearray, Mapping)):
        raise ValueError("clash dots must be a sequence of rows")
    try:
        clashes = list(clashes)
    except TypeError as exc:
        raise ValueError("clash dots must be a sequence of rows") from exc
    rows = []
    for i, row in enumerate(clashes):
        if isinstance(row, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"clash row {i} must be a (point, spike, color) row")
        try:
            point, spike, _color = row
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"clash row {i} must be a (point, spike, color) row") from exc
        rows.append((_vec3(point, f"clash row {i} point"),
                     _vec3(spike, f"clash row {i} spike")))
    if not rows:
        return None
    order = np.argsort([np.linalg.norm(s) for _, s in rows])[::-1][:top]
    locs = np.array([rows[i][0] for i in order], dtype=float)
    spk = np.array([rows[i][1] for i in order], dtype=float)
    mspk = spk.mean(axis=0)
    norm = np.linalg.norm(mspk)
    if not np.isfinite(norm) or norm == 0:
        return None
    mspk /= norm
    d = np.cross(mspk, [0.0, 1.0, 0.0])
    if np.linalg.norm(d) < 0.1:
        d = np.cross(mspk, [1.0, 0.0, 0.0])
    d /= np.linalg.norm(d)
    return locs.mean(axis=0), np.cross(d, mspk), d


def compose(shots: dict) -> Path:
    """Whitespace-crop every panel, then lay out: overview spanning the top,
    six detail panels in a 2x3 grid under it, lettered (a)-(g)."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def trim(img: Image.Image) -> Image.Image:
        a = np.asarray(img.convert("RGB"))
        mask = (a < 245).any(axis=-1)  # non-white pixels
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
    panels = {}
    try:
        for name, path in paths.items():
            panels[name] = trim(Image.open(path).convert("RGB"))
    except (OSError, ValueError) as exc:
        raise ValueError("panel files must be readable images") from exc

    cell_w, cell_h, pad, label_h = 900, 700, 18, 46
    grid_cols = 3
    width = cell_w * (grid_cols + 1) + pad * (grid_cols + 2)
    ov_h = 2 * (cell_h + label_h) + pad  # left column spans both detail rows
    height = ov_h + label_h + 2 * pad

    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("Helvetica.ttc", 30)
    except OSError:
        font = ImageFont.load_default()

    labels = {
        "overview": "(a) 1TEC — all residue-validator markup",
        "zoom_rotamers": "(b) " + PANELS[0][3],
        "zoom_ramachandran": "(c) " + PANELS[1][3],
        "zoom_cablam": "(d) " + PANELS[2][3],
        "zoom_cbetadev": "(e) " + PANELS[3][3],
        "zoom_omegalyze": "(f) " + PANELS[4][3],
        "zoom_clashes": "(g) probe2 contacts + clashes (model + H)",
    }

    def place(img, x, y, w, h, label):
        img = img.copy()
        img.thumbnail((w, h))
        draw.text((x, y), label, fill="black", font=font)
        canvas.paste(img, (x + (w - img.width) // 2,
                           y + label_h + (h - img.height) // 2))

    place(panels["overview"], pad, pad, cell_w + pad, ov_h, labels["overview"])
    order = ["zoom_rotamers", "zoom_ramachandran", "zoom_cablam",
             "zoom_cbetadev", "zoom_omegalyze", "zoom_clashes"]
    for i, name in enumerate(order):
        r, c = divmod(i, grid_cols)
        x = cell_w + 2 * pad + c * (cell_w + pad)
        y = pad + r * (cell_h + label_h + pad)
        place(panels[name], x, y, cell_w, cell_h, labels[name])

    out = Path(__file__).resolve().parent / "fig_validation.png"
    _write_image(out, canvas)
    print(f"composed -> {out}")
    return out


def capture() -> dict:
    """Drive the real app through every panel; return {name: png path}."""
    app = make_app()
    shots = {}
    try:
        wait_viewer(app)
        sample = sample_structure_path("1tec.pdb")
        if sample is None:
            raise ValueError("bundled validation sample is unavailable")
        app.load_file(str(sample))
        pump(until=lambda: len(app._models) >= 1, timeout=60)
        mid = app._models[-1]["id"]
        settle(2.0)
        app._control_session().set_background("#ffffff")

        print("running validators…")
        app.run_validation(keys=None, clashes=False)
        wait_jobs(app)
        results = app._model_entry(mid)["validation"]
        print("  results:", {k: len(r.rows) for k, r in results.items()})

        # (a) overview: cartoon, every residue validator's markup at once.
        session = app._control_session()
        session.set_representation("cartoon")
        markups(app, {k for k, _, _, _ in PANELS})
        session.reset_view()
        settle(1.5)
        shots["overview"] = shot(app, "overview")

        # (b–f) one validator's markup at a time, ball-and-stick, framed on a
        # flagged residue. The selection highlight is cleared after framing:
        # it paints the residue green, which swallows the green Ramachandran
        # flag and competes with every other marker.
        session.set_representation("ball_and_stick")
        for key, chain, resid, caption in PANELS:
            r = results.get(key)
            if r is None or not r.rows or not r.markup:
                print(f"  {key}: no rows/markup, skipped")
                continue
            markups(app, {key})
            app.focus_residue(chain, resid, focus=True, clip=True, context=False)
            session.clear_selection()
            settle(1.5)
            shots[f"zoom_{key}"] = shot(app, f"zoom_{key}")
            print(f"    {key} -> {caption} ({r.summary})")

        # (g) all-atom contacts: reduce2 + probe2 on the hydrogenated sibling.
        # The dots are the subject — aim at the worst-overlap cluster rather
        # than a residue.
        print("running clashes (reduce2 + probe2)…")
        app.run_validation(keys=[], clashes=True)
        wait_jobs(app)
        hmodels = [m for m in app._models if "+ H" in m.get("name", "")]
        hentry = app._model_entry(hmodels[-1]["id"]) if hmodels else None
        if hentry is not None:
            app.set_model_visible(mid, False)
            aim = clash_center(hentry)
            if aim:
                hentry["session"].orient_camera(aim[0].tolist(),
                                                aim[1].tolist(),
                                                aim[2].tolist(), 3.2)
                settle(1.5)
            shots["zoom_clashes"] = shot(app, "zoom_clashes")
            print("    clashes" + ("" if aim else " (no cluster found)"))
    finally:
        dispose(app)
    return shots


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--compose-only", action="store_true",
                        help="re-grid existing fig_validation/*.png")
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
    sys.exit(main(sys.argv[1:]))
