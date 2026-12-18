"""Restraint-only connectivity figure: nothing drawn that cctbx does not score.

One calcium site in 1LNF (chain E, CA 901 — eight candidate donors around it),
two states of the same model:

- ``default`` — the restraint graph pdb_interpretation produces. No bond
  touches the calcium: cctbx's default metal linking restrains the two His
  donors to the distant Zn but declares nothing here, so the ion sits bare
  among the atoms its proximity says should coordinate it.
- ``edits`` — the identical camera and styling after
  ``app.load_edits(1lnf_metals.edits)`` turns the candidate pairs into real
  ``geometry_restraints.edits`` bonds. They land as origin-4 (user-supplied)
  proxies and draw *dashed*: custom/miscellaneous restraints render dotted so
  the eye can tell authored restraints from library ones. Both panels draw
  only restraint proxies — there is no inferred connectivity to compare.

    python fig_restraints.py                    # capture + compose
    python fig_restraints.py --compose-only     # re-grid existing panels
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

OUT = Path(__file__).resolve().parent / "fig_restraints"
PDB = Path(__file__).resolve().parent / "fig_metals" / "1lnf.pdb"
EDITS = Path(__file__).resolve().parent / "fig_bonds" / "1lnf_metals.edits"
PANEL_NAMES = ("ca_default", "ca_edits")
SITE = ("E", 901, "CA")  # chain, resseq, atom name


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
        raise ValueError(f"{label} does not exist: {path}")
    return path


def _safe_name(value):
    name = Path(str(value)).name
    if not name or name != str(value) or any(c in name for c in '<>:"/\\|?*\0'):
        raise ValueError(f"panel name must be a bare filename stem, got {value!r}")
    return name


def _write_bytes(path, data):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".png", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(temp_name, path)
    except Exception:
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


def _png(value, label="screenshot"):
    if not isinstance(value, (bytes, bytearray)) or not value:
        raise ValueError(f"{label} returned no image data")
    data = bytes(value)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{label} did not return a PNG")
    return data


def _wait(pred, timeout: float, label: str, interval: float = 0.25):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if pred():
                return True
        except Exception:
            pass
        time.sleep(interval)
    raise TimeoutError(label)


def capture() -> dict:
    """Boot headless AppCore instances (current tree), one per panel, and shoot
    each on its own fresh page. Panel (b)'s edits are applied BEFORE the page
    first navigates, so both panels ride the same well-tested first-connect
    path — no mid-session reload. Screenshots come from Chromium's compositor
    (``page.screenshot``), not the in-page ``getImageDataUri`` round-trip —
    SwiftShader under headless drops RAF ticks, which leaves the in-page
    capture path hanging while the compositor still has a frame."""
    import numpy as np
    os.environ.setdefault("PXVIEWER_SETTINGS_DIR", tempfile.mkdtemp())
    os.environ["PXVIEWER_MCP"] = "0"
    from pxviewer.appcore import AppCore
    from pxviewer import console as console_mod

    class _RecordViewport:
        """Satisfies the viewport contract but launches no browser of its own —
        the playwright page below is the viewer, and the compositor capture
        sidesteps the in-page screenshot path entirely."""
        def __init__(self):
            self.url = None
            self.loads = 0
        def load(self, url):
            # The recomposed URL is often byte-identical (same ws endpoints) —
            # count navigations, not string changes.
            self.url = url
            self.loads += 1
        def close(self):
            pass

    shots = {}

    def panel(name: str, with_edits: bool) -> None:
        viewport = _RecordViewport()
        app = AppCore(host="127.0.0.1", port=0, viewport=viewport)
        app._webapp.start()
        app._start_services()
        proxy = console_mod.GuiThreadProxy(app, app.invoke_on_gui)
        done = threading.Event()

        def drive():
            try:
                app.load_file(str(PDB))
                _wait(lambda: len(app._models) >= 1, 90, "model load")
                mid = app._models[-1]["id"]
                session = app._models[-1]["session"]
                # Ball-and-stick must be on the rep spec BEFORE the page connects:
                # changing representation after the page is up rebuilds the render
                # objects, which SwiftShader does not survive — the initial build is
                # the only safe one. The spec is replayed to the late client, so
                # setting it here is enough. carbon_color pins the carbon tint,
                # which a fresh app instance would otherwise pick at random — both
                # panels must share it.
                proxy.set_model_representation(mid, "ball-and-stick")
                session.set_representation("ball-and-stick", carbon_color="#d4a04a")
                if with_edits:
                    # Apply BEFORE the page navigates: the custm bonds ride in on
                    # the first-connect topology rather than a mid-session reload.
                    proxy.load_edits(mid, str(EDITS))
                    _wait(lambda: any(b[2] == "custm" for b in (session.bonds() or ())),
                          30, "custm restraints on the wire")
                _wait(lambda: viewport.url and "ws=" in viewport.url, 60, "viewer URL")

                # Playwright's sync API owns a greenlet shim bound to its creating
                # thread — it must live inside drive(), not on the app thread.
                from playwright.sync_api import sync_playwright
                pw = sync_playwright().start()
                browser = pw.chromium.launch(headless=True, args=[
                    "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                    "--use-gl=angle", "--use-angle=swiftshader"])
                page = browser.new_context(
                    viewport={"width": 1280, "height": 960}).new_page()
                page.goto(viewport.url + "&debug",
                          wait_until="domcontentloaded", timeout=30000)
                page.wait_for_function(
                    "() => !!window.__pxviewer_plugin", timeout=20000)
                _wait(lambda: session.ping().get("viewer") is True, 60, "page alive")
                session.set_background("#ffffff")

                model = session.model
                xyz = model.get_sites_cart().as_numpy_array()
                chain, resseq, name_ = SITE
                ca_i = next(
                    a.i_seq for a in model.get_hierarchy().atoms()
                    if a.element.strip() == "CA"
                    and a.parent().parent().resseq.strip() == str(resseq)
                    and a.parent().parent().parent().id == chain
                    and a.name.strip() == name_)
                ca = xyz[ca_i]

                # Isolate the site: a live clip sphere, not a cropped file.
                session.set_clip(0, 1, radius=8.5, center=ca.tolist())

                # Face the metal with its donor shell spreading behind it.
                shell = [i for i, p in enumerate(xyz)
                         if i != ca_i and 0.5 < float(np.linalg.norm(p - ca)) < 8.0]
                mean = xyz[shell].mean(axis=0) - ca
                mean /= np.linalg.norm(mean)
                # The first orient races the post-load reset_view: issue, wait
                # for a settled pose that is actually aimed at the site from
                # close range, and retry if the default framing won the race.
                for _attempt in range(4):
                    session.orient_camera(
                        ca.tolist(), [0.0, 0.0, 1.0], (-mean).tolist(), 15.0)
                    st = session.wait_camera_settled(timeout=45) or {}
                    t = np.asarray(st.get("target") or [9e9] * 3, dtype=float)
                    if np.linalg.norm(t - ca) < 0.5 and st.get("distance", 9e9) < 40:
                        break
                else:
                    raise RuntimeError("camera never settled on the site")

                # Camera tweens + rep builds take real seconds under SwiftShader;
                # give the compositor a frame before reading it.
                time.sleep(4.0)
                shots[name] = shot(app, page, name)
                browser.close()
                pw.stop()
            finally:
                done.set()
                app._app.quit()

        threading.Thread(target=drive, daemon=True).start()
        app._app.exec()
        done.wait(300)
        app.stop()

    panel("ca_default", with_edits=False)
    panel("ca_edits", with_edits=True)
    return shots


def shot(app, page, name: str):
    import io
    import numpy as np
    from PIL import Image
    name = _safe_name(name)
    out_dir = _output_dir(OUT)
    if not out_dir.is_dir():
        raise ValueError(f"figure output directory does not exist: {out_dir}")
    png = None
    for attempt in range(8):
        data = page.screenshot(timeout=45000)
        if data:
            png = _png(data, f"screenshot {name}")
            # A page that hasn't built the model yet (fresh reload, SwiftShader
            # still rasterizing) captures as near-blank — keep waiting rather
            # than writing an empty panel.
            arr = np.asarray(Image.open(io.BytesIO(png)).convert("L"))
            if (arr < 240).mean() > 0.005:
                break
            png = None
        time.sleep(2.0 * (attempt + 1))
    if png is None:
        raise ValueError(f"screenshot {name} returned no image data")
    path = out_dir / f"{name}.png"
    _write_bytes(path, png)
    print(f"  {path.name}")
    return path


def compose(shots: dict) -> Path:
    """Two panels side by side, labeled with the restraint state."""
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

    cell_w, cell_h, pad, label_h = 900, 780, 18, 46
    width = 2 * cell_w + 3 * pad
    height = cell_h + label_h + 2 * pad
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("Helvetica.ttc", 28)
    except OSError:
        font = ImageFont.load_default()
    labels = {
        "ca_default": "(a) Ca site, cctbx defaults — nothing restrained",
        "ca_edits": "(b) same site + geometry_restraints.edits — custom bonds (dashed)",
    }
    for i, name in enumerate(PANEL_NAMES):
        img = panels[name].copy()
        img.thumbnail((cell_w, cell_h))
        x = pad + i * (cell_w + pad)
        y = pad
        draw.text((x, y + 6), labels[name], fill="black", font=font)
        canvas.paste(img, (x + (cell_w - img.width) // 2,
                           y + label_h + (cell_h - img.height) // 2))
    out = Path(__file__).resolve().parent / "fig_restraints.png"
    _write_image(out, canvas)
    print(f"composed -> {out}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--compose-only", action="store_true",
                        help="re-grid existing fig_restraints/*.png")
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
    raise SystemExit(main())
