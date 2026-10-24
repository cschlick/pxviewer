"""Regenerate a paper figure from a saved view (.pxview.json).

Usage::

    python regen_figure.py <view.pxview.json> <out.png> [--controls]

Loads the view into the real desktop app, waits for the Mol* page to come up
and the saved camera to land, then writes the browser-side render to
``out.png``. ``--controls`` composites a Qt grab of the controls window to
the right of the viewport, for full-GUI shots like the paper's Figure 1.

The viewport image comes from ``session.screenshot()`` — ``QWidget.grab()``
on a QWebEngineView returns a blank frame, so the browser-side capture is the
only faithful one (this is the same reason the visual harness has
``shot_viewport``). The controls window is a plain Qt widget, where grab is
fine, so the composite uses each capture path where it works.

Run with the pxviewer environment's python. Real windows open briefly —
``make_app`` uses the native platform because an offscreen WebEngine renders
nothing to photograph.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from pxviewer import viewstate
from pxviewer.regression.visual.harness import (
    _call_session, dispose, make_app, pump, settle, wait_viewer)


def _to_path(value, label):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"{label} must be a file path, got {value!r}")
    try:
        return Path(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a file path, got {value!r}") from exc


def _input_file(value, label="input file"):
    path = _to_path(value, label)
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {value!r}")
    return path


def _saved_view(value):
    path = _input_file(value, "saved view")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"saved view is not readable JSON: {value!r}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"saved view must contain a JSON object: {value!r}")
    return path


def _output_file(value, label="output file"):
    path = _to_path(value, label)
    if path.is_dir() or not path.parent.is_dir():
        raise ValueError(f"{label} is not writable: {value!r}")
    return path


def _nonnegative_seconds(value):
    if isinstance(value, (bool, str, bytes, bytearray, complex)):
        raise ValueError(f"settle seconds must be a number, got {value!r}")
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"settle seconds must be a number, got {value!r}") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"settle seconds must be non-negative, got {value!r}")
    return seconds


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


def _png_bytes(value):
    if not isinstance(value, (bytes, bytearray, memoryview)) or not value:
        raise ValueError(f"viewport screenshot must be PNG bytes, got {value!r}")
    data = bytes(value)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("viewport screenshot is not PNG data")
    return data


def _composite(app, viewport_png: bytes) -> bytes:
    """Viewport render on the left, controls window (Qt grab) on the right."""
    from PIL import Image

    viewport_png = _png_bytes(viewport_png)
    fd, temp_name = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    ctrl_path = Path(temp_name)
    try:
        try:
            app._controls.widget().grab().save(str(ctrl_path))
            controls = Image.open(ctrl_path).convert("RGB")
        except (OSError, ValueError) as exc:
            raise ValueError("controls capture is not a readable PNG") from exc
    finally:
        try:
            ctrl_path.unlink()
        except OSError:
            pass
    try:
        view = Image.open(io.BytesIO(viewport_png)).convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError("viewport screenshot is not a readable PNG") from exc
    height = view.height
    if controls.height <= 0 or controls.width <= 0 or height <= 0:
        raise ValueError("figure captures must have positive dimensions")
    controls = controls.resize(
        (round(controls.width * height / controls.height), height))
    out = Image.new("RGB", (controls.width + view.width, height), "white")
    out.paste(view, (0, 0))
    out.paste(controls, (view.width, 0))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()


def capture(view_path: str, out_png: str, *, with_controls: bool = False,
            settle_s: float = 5.0) -> Path:
    view_path = _saved_view(view_path)
    out = _output_file(out_png, "output image")
    if not isinstance(with_controls, bool):
        raise ValueError(f"with_controls must be a boolean, got {with_controls!r}")
    settle_s = _nonnegative_seconds(settle_s)
    app = make_app()
    try:
        viewstate.load_view(app, str(view_path))
        pump(until=lambda: bool(app._models) or bool(app._volumes),
             timeout=60)
        # The restore reloads the page; the saved camera is an armed one-shot
        # delivered on the client's "ready", so wait for the page then settle.
        ok, _ = wait_viewer(app)
        if not ok:
            raise RuntimeError("viewport never came up")
        settle(settle_s)
        png = _call_session(app, "screenshot", 30)
        if not png:
            raise RuntimeError("screenshot came back empty")
        png = _png_bytes(png)
        if with_controls:
            png = _composite(app, png)
        _write_bytes(out, png)
        return out
    finally:
        dispose(app)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("view", help="saved .pxview.json file")
    parser.add_argument("out", help="output PNG")
    parser.add_argument("--controls", action="store_true",
                        help="include a Qt grab of the controls window")
    parser.add_argument("--settle", type=float, default=5.0,
                        help="seconds to wait after the saved view restores")
    try:
        args = parser.parse_args(argv)
        out = capture(args.view, args.out, with_controls=args.controls,
                      settle_s=args.settle)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
