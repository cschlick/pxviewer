"""Generate local sample files for manually testing the desktop Load-file dialog.

Writes into ``tests/data`` (git-ignored) so you have real files on disk to browse
to when exercising the three load paths:

  * a model            -> Load file… -> 1ubq.pdb        (single model)
  * a map              -> Load file… -> 1ubq_map.mrc    (single volume)
  * a map + model group-> Load file… -> select both     (map_model_manager group)

The map is computed from the bundled model with cctbx (no download), so nothing
here needs to be committed. Run:

    python scripts/make_dev_fixtures.py
"""

import argparse
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

from iotbx.data_manager import DataManager
from iotbx.map_model_manager import map_model_manager

from pxviewer.loader import sample_structure_path

OUT = Path(__file__).resolve().parents[1] / "tests" / "data"


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"{label} must be a path, got {value!r}")
    try:
        return Path(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a path, got {value!r}") from exc


def _output_root(value):
    path = _path(value, "fixture output directory")
    if not path.is_absolute():
        raise ValueError(f"fixture output directory must be absolute: {value!r}")
    probe = path
    missing = []
    while not probe.exists():
        missing.append(probe)
        if probe.parent == probe:
            break
        probe = probe.parent
    if probe.exists() and not probe.is_dir():
        raise ValueError(f"fixture output root is blocked by a file: {probe}")
    if any(part.name in ("", ".", "..") for part in missing):
        raise ValueError(f"fixture output path is unsafe: {path}")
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


def _temp_path(path, suffix=""):
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=suffix, dir=str(path.parent))
    os.close(fd)
    return Path(temp_name)


def _copy_atomic(source, target):
    temp = _temp_path(target)
    try:
        shutil.copyfile(source, temp)
        os.replace(temp, target)
    except OSError:
        try:
            temp.unlink()
        except OSError:
            pass
        raise


def _map_atomic(map_manager, target):
    temp = _temp_path(target, suffix=".mrc")
    try:
        map_manager.write_map(str(temp))
        _regular_file(temp, "generated map")
        os.replace(temp, target)
    except Exception:
        try:
            temp.unlink()
        except OSError:
            pass
        raise


def _model(sample):
    dm = DataManager()
    try:
        dm.process_model_file(str(sample))
        model = dm.get_model()
        mmm = map_model_manager(model=model)
        mmm.generate_map(d_min=3.0)
    except Exception as exc:
        raise ValueError(f"sample did not generate a density map: {sample}") from exc
    if model is None:
        raise ValueError(f"sample did not load as a model: {sample}")
    manager = mmm.map_manager()
    if manager is None or not callable(getattr(manager, "write_map", None)):
        raise ValueError("generated model has no writable map manager")
    return manager


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args(argv)

    out = _output_root(OUT)
    find_sample = sample_structure_path
    if not callable(find_sample):
        raise ValueError("sample_structure_path must be callable")
    try:
        sample = find_sample()
    except Exception as exc:
        raise ValueError("bundled sample lookup failed") from exc
    if sample is None:
        raise SystemExit("bundled sample model not found (pxviewer/data)")
    sample = _regular_file(sample, "bundled sample model")

    # Finish model/map work before creating the fixture directory or touching
    # either destination path.
    map_manager = _model(sample)

    model_path = out / sample.name
    map_path = out / f"{sample.stem}_map.mrc"
    out.mkdir(parents=True, exist_ok=True)
    _copy_atomic(sample, model_path)
    _map_atomic(map_manager, map_path)

    print(f"wrote:\n  {model_path}\n  {map_path}")
    print("\nIn the desktop app:")
    print("  Load file…  -> the .pdb           (model)")
    print("  Load file…  -> the .mrc           (volume)")
    print("  Load file…  -> select both files  (map+model group)")


if __name__ == "__main__":
    main(sys.argv[1:])
