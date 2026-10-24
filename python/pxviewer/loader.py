"""Classify user files and stage volumes for the browser viewer.

Atomic models are read by cctbx and streamed through a live session — never
parsed in the browser (see :mod:`pxviewer.cctbx_io`). So this module only builds a
browser scene for *volumes*, which still load as MVSJ + MRC. It also holds the
file-kind detection used to route a dropped file, and the bundled sample.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from .cctbx_io import (
    _normalized_filesystem_path, _normalized_input_path, _write_text_atomic)
from .volume import Volume, create_volume_view

__all__ = [
    "MODEL_FORMATS",
    "VOLUME_FORMATS",
    "FILE_DIALOG_FILTER",
    "REFLECTION_FORMATS",
    "SAMPLE_STRUCTURE",
    "file_kind",
    "sample_structure_path",
    "create_volume_file_view",
]

# Ubiquitin (PDB 1UBQ) — a small, iconic single-chain protein shipped inside the
# package (pxviewer/data) so the desktop app always has something real to open,
# and the map+model demo can compute a density from it.
SAMPLE_STRUCTURE = ("1ubq.pdb", "Ubiquitin (1UBQ)")

# Every bundled sample. 1TEC is deliberately imperfect: it trips every MolProbity
# validator — Ramachandran, rotamer, Cbeta and CaBLAM outliers plus a cis-proline
# *and* a cis-nonproline — so the Validation tab has a structure that shows all of
# its markup. (1UBQ is near-pristine and shows almost none.)
SAMPLES = [
    SAMPLE_STRUCTURE,
    ("1tec.pdb", "Thermitase-eglin (1TEC) — validation demo"),
    ("zn_site.pdb", "Metal site — Zn coordination (restraint edits)"),
]


def sample_structure_path(filename: str | None = None) -> Path | None:
    """Path to a bundled sample model (package data), or None if it isn't there.
    Defaults to :data:`SAMPLE_STRUCTURE`; pass a filename from :data:`SAMPLES`."""
    if filename is None:
        filename = SAMPLE_STRUCTURE[0]
    if (not isinstance(filename, str) or not filename or filename != filename.strip()
            or "\0" in filename or Path(filename).name != filename):
        raise ValueError(f"sample filename must be a bundled file name, got {filename!r}")
    data_dir = (Path(__file__).resolve().parent / "data").resolve()
    path = (data_dir / filename).resolve()
    if path.parent != data_dir:
        raise ValueError(f"sample filename must not leave the package data: {filename!r}")
    return path if path.is_file() else None


# Model formats cctbx's DataManager reads (streamed live, not browser-parsed).
MODEL_FORMATS = {
    ".pdb": "pdb",
    ".ent": "pdb",
    ".cif": "mmcif",
    ".mmcif": "mmcif",
}

# Volume formats, still staged as MVSJ + MRC for the browser.
VOLUME_FORMATS = {
    ".mrc": "map",
    ".map": "map",
    ".ccp4": "map",
}

# Reflection formats. Nothing here is drawable: these carry the density a viewer shows,
# but only as coefficients (see pxviewer.reflections). mmCIF structure factors are not
# listed because .cif already means "model" above and the suffix cannot tell them apart —
# cctbx has to read the file to know, which a suffix table cannot do.
REFLECTION_FORMATS = {
    ".mtz": "mtz",
}


def _filter(label: str, suffixes) -> str:
    patterns = " ".join(f"*{s}" for s in sorted(suffixes))
    return f"{label} ({patterns})"


FILE_DIALOG_FILTER = ";;".join(
    [
        _filter("All supported",
                list(MODEL_FORMATS) + list(VOLUME_FORMATS) + list(REFLECTION_FORMATS)),
        _filter("Models", MODEL_FORMATS),
        _filter("Volumes", VOLUME_FORMATS),
        _filter("Reflections", REFLECTION_FORMATS),
        "All files (*)",
    ]
)


def file_kind(path: str | Path) -> str:
    """Classify a path as ``"model"``, ``"volume"`` or ``"reflections"`` by its suffix."""
    path = _normalized_filesystem_path(path, "file path")
    suffix = path.suffix.lower()
    if suffix in MODEL_FORMATS:
        return "model"
    if suffix in VOLUME_FORMATS:
        return "volume"
    if suffix in REFLECTION_FORMATS:
        return "reflections"
    known = ", ".join(sorted(set(MODEL_FORMATS) | set(VOLUME_FORMATS) | set(REFLECTION_FORMATS)))
    raise ValueError(f"unsupported file type '{suffix or path}'. Supported: {known}")


def create_volume_file_view(path: str | Path, *, out_dir: str | Path) -> Path:
    """Copy a volume file into ``out_dir`` and write an MVSJ scene that loads it.

    The scene refers to the copy by bare filename, so both are served from the
    same directory. Returns the MVSJ path. Models are not handled here — they load
    through cctbx into a live session — so a non-volume path is rejected.
    """
    src = _normalized_input_path(path, "volume path")
    if file_kind(src) != "volume":
        raise ValueError(f"{src.name} is not a volume; atomic models are loaded via cctbx")

    out = _normalized_filesystem_path(out_dir, "volume output directory")
    if out.exists() and not out.is_dir():
        raise ValueError(f"volume output directory is not a directory: {out}")
    copy = out / src.name
    mvsj_path = out / "scene.mvsj"
    if copy.is_symlink() or (copy.exists() and not copy.is_file()):
        raise ValueError(f"volume output name is not a regular file: {copy}")
    if mvsj_path.is_symlink() or (mvsj_path.exists() and not mvsj_path.is_file()):
        raise ValueError(f"volume scene output is not a regular file: {mvsj_path}")

    mvsj = create_volume_view(
        volumes=[Volume(url=copy.name, ref="volume-0", isosurface_kind="relative", isosurface_value=2.0)],
        title=src.name,
    )
    if not isinstance(mvsj, str) or not mvsj or "\0" in mvsj:
        raise ValueError("volume scene did not produce MVSJ text")

    out.mkdir(parents=True, exist_ok=True)
    if copy.resolve() != src.resolve():
        fd, temp_name = tempfile.mkstemp(
            prefix=copy.name + ".", suffix=".part", dir=out)
        os.close(fd)
        try:
            shutil.copyfile(src, temp_name)
            os.replace(temp_name, copy)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
    _write_text_atomic(mvsj_path, mvsj)
    return mvsj_path
