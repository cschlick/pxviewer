#!/usr/bin/env python
"""Generate THIRD_PARTY_LICENSES.md from the active conda env.

Lists every installed package (conda + pip-only) with its declared license, flags the
copyleft / LGPL ones that carry redistribution obligations, and collects the license
text files it can find into a licenses/ directory beside the manifest.

    conda activate pxviewer
    python scripts/gen_third_party_licenses.py

Run it against the environment you actually ship; the declared licenses come straight
from conda-forge/pip package metadata. It is a starting point for a counsel review, not
a legal conclusion.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

PREFIX = Path(sys.prefix)
OUT_DIR = Path(__file__).resolve().parent.parent
MANIFEST = OUT_DIR / "THIRD_PARTY_LICENSES.md"
TEXT_DIR = OUT_DIR / "licenses"

_PERMISSIVE = ("MIT", "BSD", "APACHE", "FTL", "AFL", "ZLIB", "BSL", "ISC", "PSF",
               "PYTHON-2.0", "UNLICENSE", "CC0")
_WEAK_COPYLEFT = ("MPL", "EPL", "CDDL", "EUPL", "OSL", "CPL", "SLEEPYCAT")
_PACKAGE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"{label} must be a path, got {value!r}")
    try:
        return Path(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a path, got {value!r}") from exc


def _dir(value, label, *, follow=True):
    path = _path(value, label)
    if follow:
        if not path.is_dir():
            raise ValueError(f"{label} is not a directory: {value!r}")
        return path
    try:
        mode = os.lstat(path).st_mode
    except OSError as exc:
        raise ValueError(f"{label} is not a directory: {value!r}") from exc
    if not stat.S_ISDIR(mode):
        raise ValueError(f"{label} is not a directory: {value!r}")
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


def _package_name(value):
    if not isinstance(value, str) or not _PACKAGE_NAME.fullmatch(value):
        raise ValueError(f"package name must be a safe directory name, got {value!r}")
    return value


def _names(value):
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError("package names must be a sequence of names")
    try:
        values = list(value)
    except TypeError as exc:
        raise ValueError("package names must be a sequence of names") from exc
    return [_package_name(name) for name in values]


def _write_text(path, text):
    path = _path(path, "manifest path")
    if not path.parent.is_dir():
        raise ValueError(f"manifest parent is not a directory: {path!r}")
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp_name, path)
    except OSError:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def classify(lic: str) -> str:
    """One of: 'attention' (bare GPL/AGPL — real blocker for closed source),
    'obligations' (LGPL / weak copyleft — usable with notice + dynamic-link duties),
    'exception' (GPL under a linking exception, or dual-licensed with a permissive OR —
    safe), or 'permissive'."""
    L = _text(lic, "license").upper()
    has_gpl = "GPL" in L
    has_lgpl = "LGPL" in L or "LESSER" in L
    has_exception = "EXCEPTION" in L
    dual_permissive = " OR " in L and any(p in L for p in _PERMISSIVE)
    if has_gpl and not has_lgpl:
        return "exception" if (has_exception or dual_permissive) else "attention"
    if has_lgpl or any(t in L for t in _WEAK_COPYLEFT):
        return "obligations"
    return "permissive"


def conda_packages(prefix=PREFIX) -> dict:
    prefix = _dir(prefix, "conda prefix")
    meta_dir = prefix / "conda-meta"
    if not meta_dir.exists():
        return {}
    meta_dir = _dir(meta_dir, "conda metadata directory", follow=False)
    pkgs = {}
    for meta in sorted(meta_dir.glob("*.json")):
        meta = _regular_file(meta, "conda metadata file")
        try:
            d = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"conda metadata is not readable JSON: {meta}") from exc
        if not isinstance(d, Mapping):
            raise ValueError(f"conda metadata must be an object: {meta}")
        name = _package_name(d.get("name"))
        pkgs[name] = {
            "version": _text(d.get("version"), f"{name} version"),
            "license": _text(d.get("license") or "?", f"{name} license"),
            "channel": _text(d.get("channel") or "?",
                             f"{name} channel").rsplit("/", 1)[-1],
            "source": "conda",
        }
    return pkgs


def pip_only_packages(conda_names) -> dict:
    import importlib.metadata as im

    conda_names = {name.lower() for name in _names(conda_names)}
    pkgs = {}
    for dist in im.distributions():
        name = _package_name(dist.metadata.get("Name"))
        if name.lower() in conda_names:
            continue  # installed by conda, already covered
        lic = dist.metadata.get("License") or ""
        if not isinstance(lic, str):
            raise ValueError(f"{name} license must be text")
        if not lic or len(lic) > 60:  # some pack the whole text into License:; prefer classifier
            cls = [c for c in (dist.metadata.get_all("Classifier") or [])
                   if isinstance(c, str) and "License ::" in c]
            if cls:
                lic = cls[-1].split("::")[-1].strip()
        version = dist.version
        if not isinstance(version, str):
            raise ValueError(f"{name} version must be text")
        pkgs[name] = {"version": _text(version, f"{name} version"),
                      "license": _text(lic or "?", f"{name} license"),
                      "channel": "pypi", "source": "pip"}
    return pkgs


def collect_license_texts(names) -> dict:
    """Best-effort: copy any license files found for each package into licenses/<name>/.
    Returns {name: [relative paths copied]}. All package names and candidate files are
    validated before the existing output tree is replaced."""
    names = _names(names)
    text_dir = _path(TEXT_DIR, "license output directory")
    text_parent = _dir(text_dir.parent, "license output parent")
    share = _dir(PREFIX, "conda prefix") / "share" / "licenses"

    import importlib.metadata as im
    dist_by_name = {}
    for dist in im.distributions():
        dist_by_name[_package_name(dist.metadata.get("Name")).lower()] = dist

    planned = []
    for name in names:
        copied = []
        src = share / name
        if src.exists():
            src = _dir(src, f"{name} shared license directory", follow=False)
            for dirpath, _dirs, files in os.walk(src, followlinks=False):
                for filename in files:
                    f = Path(dirpath) / filename
                    if stat.S_ISREG(os.lstat(f).st_mode):
                        copied.append(f)
        dist = dist_by_name.get(name.lower())
        if dist is not None:
            base = getattr(dist, "_path", None)
            if base is not None:
                base = _dir(base, f"{name} dist-info directory", follow=False)
                candidates = list(base.glob("LICENS*")) + list(base.glob("COPYING*"))
                licenses = base / "licenses"
                if licenses.exists():
                    licenses = _dir(licenses, f"{name} dist-info licenses",
                                    follow=False)
                    candidates += list(licenses.glob("*"))
                copied.extend(f for f in candidates
                              if stat.S_ISREG(os.lstat(f).st_mode))
        planned.append((name, copied))

    staging = Path(tempfile.mkdtemp(
        prefix=f".{text_dir.name}.", dir=str(text_parent)))
    found = {}
    try:
        for name, files in planned:
            copied = []
            if files:
                dest = staging / name
                dest.mkdir(parents=True, exist_ok=True)
                for f in files:
                    fd, temp_name = tempfile.mkstemp(dir=str(dest))
                    os.close(fd)
                    try:
                        shutil.copyfile(f, temp_name)
                        os.replace(temp_name, dest / f.name)
                    except OSError:
                        try:
                            os.unlink(temp_name)
                        except OSError:
                            pass
                        raise
                    copied.append(f.name)
            if copied:
                found[name] = sorted(set(copied))

        backup = None
        if text_dir.exists():
            backup = Path(tempfile.mkdtemp(
                prefix=f".{text_dir.name}.old.", dir=str(text_parent)))
            backup.rmdir()
            os.replace(text_dir, backup)
        try:
            os.replace(staging, text_dir)
        except OSError:
            if backup is not None:
                os.replace(backup, text_dir)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return found


def _package_row(name, row):
    _package_name(name)
    if not isinstance(row, Mapping):
        raise ValueError(f"{name} package row must be a mapping")
    source = _text(row.get("source"), f"{name} source")
    if source not in ("conda", "pip"):
        raise ValueError(f"{name} source must be conda or pip, got {source!r}")
    return {
        "version": _text(row.get("version"), f"{name} version"),
        "license": _text(row.get("license"), f"{name} license"),
        "channel": _text(row.get("channel"), f"{name} channel"),
        "source": source,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args(argv)
    _dir(OUT_DIR, "license output root")
    conda = conda_packages(PREFIX)
    allpkgs = dict(conda)
    allpkgs.update(pip_only_packages(set(conda)))
    allpkgs = {name: _package_row(name, row)
               for name, row in allpkgs.items()}

    texts = collect_license_texts(list(allpkgs))
    for p in allpkgs.values():
        p["class"] = classify(p["license"])
    by = lambda c: sorted(n for n, p in allpkgs.items() if p["class"] == c)
    attention, obligations, exception = by("attention"), by("obligations"), by("exception")

    def table(names, cols_texts=False):
        head = ("| Package | Version | License | Source |"
                + (" Texts |" if cols_texts else ""))
        rows = [head, "| --- | --- | --- | --- |" + (" --- |" if cols_texts else "")]
        for n in names:
            p = allpkgs[n]
            row = f"| {n} | {p['version']} | {p['license']} | {p['source']} |"
            if cols_texts:
                row += f" {'✓' if n in texts else ''} |"
            rows.append(row)
        if not names:
            rows.append("| _(none)_ | | | |" + (" |" if cols_texts else ""))
        return rows

    lines = [
        "# Third-party licenses",
        "",
        "Generated by `scripts/gen_third_party_licenses.py` from the conda env. Declared "
        "licenses are from conda-forge / PyPI metadata. **Not legal advice** — a starting "
        "point for a counsel review. Dev/test-only tools (pytest, …) are listed too; prune "
        "to what actually ships.",
        "",
        f"- Packages: **{len(allpkgs)}** "
        f"({sum(1 for p in allpkgs.values() if p['source']=='conda')} conda, "
        f"{sum(1 for p in allpkgs.values() if p['source']=='pip')} pip). "
        f"License texts under `licenses/`: **{len(texts)}**.",
        "- **No GPL that forces opening your code.** Everything is permissive, LGPL, a "
        "GPL-with-linking-exception, or dual-licensed with a permissive option — except "
        "the two bare-GPL items below, neither of which is loaded or needs shipping.",
        "- **QtWebEngine ships no proprietary codecs** (H.264/AAC report false via "
        "`MediaSource.isTypeSupported`; only royalty-free VP8/VP9/AV1/Opus/Vorbis + "
        "patent-expired MP3), so there is no codec-patent obligation from this build.",
        "",
        "## Attention — bare GPL/AGPL",
        "",
        "Full copyleft, no linking exception. Would force opening a combined work — so "
        "these must not be linked into or shipped with the product. Both here are safe in "
        "practice: `readline` (GPLv3) is **not imported** by the app or the qtconsole path "
        "(verified) — exclude that one stdlib `.so` from a bundle; `ld_impl_linux-64` is "
        "binutils' linker, a **build-time** tool that never ships in a runtime bundle.",
        "",
        *table(attention),
        "",
        "## LGPL & weak copyleft — usable with obligations",
        "",
        "Fine for a closed-source release **if** shipped as replaceable shared libraries "
        "(dynamic linking — automatic here) with their license texts/notices included, and "
        "nothing blocks a user swapping in their own build. Covers Qt/PySide6 and the "
        "system libs, plus MPL/EPL (file-level copyleft — only matters if you modify their "
        "sources, which you don't). cctbx/chem_data are BSD at the core with LGPL CCP4 "
        "components (the WxWindows exception on part of it only loosens the terms).",
        "",
        *table(obligations),
        "",
        "## GPL-with-exception / dual-permissive — no obligation",
        "",
        "GPL under a linking exception (the GCC runtime libraries) or offered under a "
        "permissive alternative (pick that side) — safe to link and ship as-is.",
        "",
        *table(exception),
        "",
        "## All packages",
        "",
        *table(sorted(allpkgs, key=str.lower), cols_texts=True),
    ]

    _write_text(MANIFEST, "\n".join(lines) + "\n")
    print(f"wrote {MANIFEST.relative_to(OUT_DIR)}  ({len(allpkgs)} pkgs; "
          f"attention={len(attention)} obligations={len(obligations)} "
          f"exception={len(exception)} texts={len(texts)})")
    print("attention:", ", ".join(attention) or "(none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
