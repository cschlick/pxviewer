"""Drive the real desktop app and save screenshots -- eyes for development.

    QT_QPA_PLATFORM=cocoa libtbx.python scripts/dev_snap.py MODEL [SELECTION] [OUT.png]

Loads MODEL (a path, or a bundled sample name like 3nir.pdb), optionally applies a
typed SELECTION (driving the same focus/orient/clip pipeline the Selection box uses),
and writes the viewer's own screenshot to OUT.png (default: snap.png).

The environment matters, and each requirement below was found the hard way:

* ``QT_QPA_PLATFORM=cocoa`` -- the test helpers default to Qt's ``offscreen`` platform
  on any machine without $DISPLAY, which includes every Mac (that variable is X11's).
  Offscreen windows are never really shown, the web page believes it is 0x0, WebGL
  never initializes, and screenshots fail with "empty textures are not allowed".
* ``gpu.configure`` must run before QApplication exists, as run_desktop does, or the
  WebEngine backend is undecided.
* Show ``app._main`` -- the app is one QMainWindow; the viewport window object is a
  reparented child and showing it directly does nothing.
* The screenshot is Mol*'s own (``session.screenshot()``): real renderer pixels. A
  QWidget.grab() of the main window also works once the window is truly shown, and
  captures the whole UI including the controls pane.

This is also the calibration instrument for the orient framing (FOV_CALIBRATION in
frontend/src/live.ts): orient at a known distance, screenshot, measure the fraction of
the frame the selection spans.
"""
import argparse
import os
import sys
import tempfile
import time

from pxviewer.regression.tst_utils import data_path, dispose, process_events  # noqa: E402


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _model_path(value):
    value = _text(value, "model")
    if "/" not in value and "\\" not in value:
        bundled = data_path(value)
        if bundled is not None:
            return str(bundled)
    if not os.path.isfile(value):
        raise ValueError(f"model is not a file: {value!r}")
    return value


def _output_path(value):
    value = _text(value, "output path")
    if os.path.isdir(value):
        raise ValueError(f"output path is a directory: {value!r}")
    parent = os.path.dirname(value) or "."
    if not os.path.isdir(parent):
        raise ValueError(f"output parent is not a directory: {value!r}")
    return value


def _png(value):
    if not isinstance(value, (bytes, bytearray, memoryview)) or not value:
        raise ValueError(f"screenshot must be PNG bytes, got {value!r}")
    data = bytes(value)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("screenshot is not PNG data")
    return data


def _write_png(path, data):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.", dir=os.path.dirname(path) or ".")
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", nargs="?", default="3nir.pdb")
    parser.add_argument("selection", nargs="?", default="")
    parser.add_argument("out", nargs="?", default="snap.png")
    try:
        args = parser.parse_args(argv)
        model = _model_path(args.model)
        if not isinstance(args.selection, str) or "\0" in args.selection:
            raise ValueError("selection must be text")
        out = _output_path(args.out)
        selection = args.selection.strip()
    except ValueError as exc:
        parser.error(str(exc))

    from pxviewer import gpu as gpu_backend
    from pxviewer.desktop import DesktopApp

    gpu_backend.configure("hardware")
    app = DesktopApp(port=0)
    app._webapp.start()
    try:
        app._main.resize(1700, 900)
        app._main.show()
        for _ in range(20):
            process_events(); time.sleep(0.1)
        app.load_file(model)
        mid = app._active_model_id
        app.set_model_representation(mid, "ball-and-stick")
        for _ in range(60):
            process_events(); time.sleep(0.1)
        if selection:
            app.select_by_expression(selection)
            for _ in range(30):
                process_events(); time.sleep(0.1)
        png = _png(app._model_entry(mid)["session"].screenshot(timeout=30))
        _write_png(out, png)
        print(f"wrote {out} ({len(png)} bytes)")
        return 0
    finally:
        dispose(app)


if __name__ == "__main__":
    sys.exit(main())
