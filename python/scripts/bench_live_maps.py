"""Feasibility benchmark for real-time difference-map recompute (LiveDifferenceMap).

Measures the *warm* per-update cost — recompute f_calc from moved atoms + FFT the mFo-DFc
difference coefficients, reusing the scaled fmodel — against the *cold* full recompute
(update_all_scales + both maps) that make_maps does. The warm path is what a live loop
would run every frame.

    python scripts/bench_live_maps.py

Numbers on the dev box (2.0 A): ~660 atoms ~60 Hz, ~2700 atoms ~6 Hz. Compute scales with
reflection count (FFT) and atom count (f_calc), so it is interactive for small structures
and a few Hz for medium ones — fine for local fitting, not for whole-structure high-res.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path

from pxviewer.cctbx_io import read_model
from pxviewer.loader import sample_structure_path
from pxviewer.reflections import LiveDifferenceMap


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"{label} must be a path, got {value!r}")
    try:
        return Path(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a path, got {value!r}") from exc


def _input_file(value, label):
    path = _path(value, label)
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {value!r}")
    return path


def _output_file(value, label):
    path = _path(value, label)
    if not path.parent.is_dir():
        raise ValueError(f"{label} parent is not a directory: {value!r}")
    if path.exists() and path.is_dir():
        raise ValueError(f"{label} is a directory: {value!r}")
    return path


def _positive(value, label):
    if isinstance(value, (bool, str, bytes, bytearray, complex)):
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    return number


def _synthetic_mtz(model, d_min, out):
    """Write amplitudes computed from the model, so the demo is self-contained."""
    get_xrs = getattr(model, "get_xray_structure", None)
    if not callable(get_xrs):
        raise ValueError("model must provide get_xray_structure()")
    d_min = _positive(d_min, "d_min")
    out = _output_file(out, "synthetic MTZ")
    try:
        xrs = get_xrs()
    except Exception as exc:
        raise ValueError("model did not provide an xray structure") from exc
    factors = getattr(xrs, "structure_factors", None)
    if not callable(factors):
        raise ValueError("model xray structure must provide structure_factors()")
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{out.name}.", suffix=".mtz", dir=str(out.parent))
    os.close(fd)
    try:
        f_obs = abs(factors(d_min=d_min).f_calc())
        f_obs.set_observation_type_xray_amplitude()
        rfree = f_obs.generate_r_free_flags()
        ds = f_obs.as_mtz_dataset(column_root_label="F")
        ds.add_miller_array(rfree, column_root_label="FreeR_flag")
        ds.mtz_object().write(temp_name)
        os.replace(temp_name, out)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return f_obs.size()


def _time(fn, reps):
    if not callable(fn):
        raise ValueError(f"timed function must be callable, got {fn!r}")
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError(f"repetition count must be a positive integer, got {reps!r}")
    fn()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - start) / reps * 1e3


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args(argv)

    print(f"{'structure':>12} | {'atoms':>6} | {'refl':>7} | {'d_min':>5} | "
          f"{'warm recompute':>14} | {'rate':>7}")
    print("-" * 72)
    find_sample = sample_structure_path
    if not callable(find_sample):
        raise ValueError("sample_structure_path must be callable")
    for fname in ("1ubq.pdb", "1tec.pdb"):
        path = find_sample(fname)
        if path is None:
            continue
        path = _input_file(path, "sample structure")
        model = read_model(str(path))
        atom_count = getattr(model, "get_number_of_atoms", None)
        if not callable(atom_count):
            raise ValueError("benchmark model does not report an atom count")
        for d_min in (3.0, 2.0):
            with tempfile.TemporaryDirectory() as td:
                mtz = Path(td) / "data.mtz"
                nrefl = _synthetic_mtz(model, d_min, mtz)
                engine = LiveDifferenceMap(read_model(str(path)), mtz)  # scales once
                xrs = engine._fmodel.xray_structure.deep_copy_scatterers()
                xrs.shake_sites_in_place(mean_distance=0.3)
                warm_ms = _time(lambda: engine.recompute(xray_structure=xrs), reps=6)
            print(f"{fname:>12} | {atom_count():>6} | {nrefl:>7} | "
                  f"{d_min:>5.1f} | {warm_ms:>11.1f} ms | {1000 / warm_ms:>5.0f} Hz")


if __name__ == "__main__":
    main(sys.argv[1:])
