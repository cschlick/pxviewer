"""Fetch models, maps, half-maps and reflections from the PDB/EMDB.

A thin wrapper over cctbx's own :mod:`iotbx.pdb.fetch`: it downloads the requested
pieces of an entry into a working directory and hands back the file paths, so the rest
of the app can load them like any other files. Cryo-EM maps are served gzipped; those are
decompressed on the way in (models and structure factors arrive already decompressed).

The one thing cctbx's fetch does not do is turn a PDB id into the EMDB number its maps
live under — that mapping is looked up from the RCSB REST API (standard library only).

Downloads are streamed rather than read whole, for two reasons. A cryo-EM half-map is
~50 MB gzipped and a pair of them is over 100 MB, which is minutes on a slow link: read
in one call, that is an unbroken silence with no way to tell a slow download from a hung
one, so :func:`fetch_entry` takes a ``progress`` callback and reports bytes as they
arrive. And each file lands on a ``.part`` beside its destination and is renamed only
once complete, so an interrupted download can never be mistaken for a finished one --
which matters because ``reuse_existing`` skips files that are already there.

Failures are raised as :class:`FetchError` with the URL and something to do about it.
The underlying errors (``HTTPError``, ``URLError``, ``socket.timeout``, cctbx's ``Sorry``)
are various and none of them say which entry or file was being fetched.
"""

from __future__ import annotations

import gzip
import json
import math
import numbers
import os
import re
import shutil
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

#: Read size for streamed downloads. Big enough that the syscall overhead is nothing,
#: small enough that progress moves visibly on a slow link.
_CHUNK = 1 << 16

#: A syntactically valid stand-in PDB id, for fetching EMDB entities when the caller gave
#: only an EMDB number. iotbx.pdb.fetch validates its ``id`` argument before looking at the
#: entity, and rejects anything whose first character is not 1-9 -- so the obvious "0000"
#: raises "Invalid pdb id" and makes an EMDB-only fetch impossible. The map URLs are built
#: from ``emdb_number`` alone, so the value is never used for anything else.
_EMDB_ONLY_PDB_ID = "1xxx"

#: entity -> what to call it when telling the user what is being fetched.
_LABELS = {
    "model": "model",
    "reflections": "structure factors",
    "map": "map",
    "half_map_1": "half-map 1",
    "half_map_2": "half-map 2",
}


class FetchError(RuntimeError):
    """A download failed, with an explanation the user can act on."""


#: Called as ``progress(entity, stage, done_bytes, total_bytes_or_None)`` during a fetch.
#: ``stage`` is "downloading", "decompressing", "cached" or "done". ``total`` is None when
#: the server does not send a Content-Length.
ProgressFn = Callable[[str, str, int, Optional[int]], None]


def describe(entity: str) -> str:
    """A human name for an entity key, for progress and error messages."""
    if not isinstance(entity, str):
        raise ValueError(f"entity must be a string, got {entity!r}")
    return _LABELS.get(entity, entity)


def format_bytes(n: Optional[int]) -> str:
    """``52035724`` -> ``"49.6 MB"``; None -> ``"?"``."""
    if n is None:
        return "?"
    if isinstance(n, bool) or not isinstance(n, numbers.Real):
        raise ValueError(f"byte count must be a finite number, got {n!r}")
    value = float(n)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"byte count must be finite and nonnegative, got {n!r}")
    step = 1024.0
    for unit in ("B", "KB", "MB", "GB"):
        if value < step or unit == "GB":
            return "%.0f %s" % (value, unit) if unit == "B" else "%.1f %s" % (value, unit)
        value /= step
    return "%.1f GB" % value


_PDB_ID = re.compile(r"[1-9][0-9a-zA-Z]{3}\Z")
_EMDB_ID = re.compile(r"(?:EMD-)?[0-9]+\Z", re.IGNORECASE)


def _normalized_pdb_id(pdb_id: Optional[str]) -> Optional[str]:
    if pdb_id is None:
        return None
    if not isinstance(pdb_id, str) or not _PDB_ID.fullmatch(pdb_id.strip()):
        raise ValueError(f"pdb_id must be a PDB accession, got {pdb_id!r}")
    return pdb_id.strip().lower()


def _normalized_emdb_number(emdb_number: Optional[str]) -> Optional[str]:
    if emdb_number is None:
        return None
    if not isinstance(emdb_number, str) or not _EMDB_ID.fullmatch(emdb_number.strip()):
        raise ValueError(f"emdb_number must be an EMDB accession, got {emdb_number!r}")
    return emdb_number.strip().upper().removeprefix("EMD-")


def _normalized_timeout(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, numbers.Real):
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
    return timeout


def _normalized_work_dir(work_dir) -> Path:
    try:
        raw = os.fspath(work_dir)
    except TypeError as exc:
        raise ValueError(f"work_dir must be a filesystem path, got {work_dir!r}") from exc
    if not isinstance(raw, str):
        raise ValueError(f"work_dir must be a text filesystem path, got {work_dir!r}")
    if not raw:
        raise ValueError("work_dir must not be empty")
    if "\0" in raw:
        raise ValueError("work_dir contains an embedded NUL byte")
    path = Path(raw).expanduser()
    if path.exists() and not path.is_dir():
        raise ValueError(f"work_dir is not a directory: {path}")
    return path


def _content_length(response) -> Optional[int]:
    """The declared size of a response, if it declares one.

    ``iotbx.pdb.fetch.fetch`` hands back the raw urlopen response for maps and a
    ``GzipFile`` wrapper for models; only the former carries headers, and for the latter
    the header would describe the compressed size anyway, not what we are about to write.
    """
    headers = getattr(response, "headers", None)
    if headers is None or not callable(getattr(headers, "get", None)):
        return None
    try:
        value = headers.get("Content-Length")
        parsed = int(value) if value else None
        return parsed if parsed is None or parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _staging_path(path: Path) -> Path:
    if os.path.lexists(path) and (path.is_symlink() or not path.is_file()):
        raise ValueError(f"download staging path is not a regular file: {path}")
    return path


def _stream_to_file(response, path: Path, *, entity: str, progress: Optional[ProgressFn]):
    """Copy ``response`` to ``path`` in chunks, reporting progress. Returns bytes written."""
    if not callable(getattr(response, "read", None)):
        raise ValueError("download response must provide read()")
    path = _staging_path(path)
    total = _content_length(response)
    done = 0
    try:
        if progress:
            progress(entity, "downloading", 0, total)
        with open(path, "wb") as handle:
            while True:
                chunk = response.read(_CHUNK)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray, memoryview)):
                    raise ValueError("download response must produce bytes")
                handle.write(chunk)
                done += len(chunk)
                if progress:
                    progress(entity, "downloading", done, total)
    finally:
        close = getattr(response, "close", None)
        if callable(close):
            close()
    return done

# Our entity keys -> (iotbx.pdb.fetch entity name, filename template). The templates use
# {pdb} and {emdb}; a model is fetched as mmCIF (more complete than the legacy PDB format).
_ENTITIES = {
    "model": ("model_cif", "{pdb}.cif"),
    "reflections": ("sf", "{pdb}-sf.cif"),
    "map": ("em_map", "emd_{emdb}.map"),
    "half_map_1": ("em_half_map_1", "emd_{emdb}_half_map_1.map"),
    "half_map_2": ("em_half_map_2", "emd_{emdb}_half_map_2.map"),
}
# Which entities are EMDB (need an emdb number) vs PDB (need a pdb id).
_EM_ENTITIES = {"map", "half_map_1", "half_map_2"}


def default_work_dir() -> Path:
    """Where downloads land unless the user picks somewhere else: ``~/pxviewer-data``
    (a data directory of its own, kept clear of any ``~/pxviewer`` source checkout)."""
    return Path.home() / "pxviewer-data"


def emdb_for_pdb(pdb_id: str, *, timeout: float = 30.0) -> Optional[str]:
    """The EMDB number a PDB entry's maps live under (e.g. ``"1234"``), or ``None``.

    Cryo-EM entries carry one or more ``EMD-####`` ids in their RCSB metadata; X-ray
    entries carry none. Returns the first, stripped to its digits. Any network or schema
    problem is swallowed into ``None`` — the caller can then ask the user for the number.
    """
    pdb_id = _normalized_pdb_id(pdb_id)
    if pdb_id is None:
        raise ValueError("pdb_id must be a PDB accession, got None")
    timeout = _normalized_timeout(timeout)
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            meta = json.load(response)
    except Exception:
        return None
    ids = (meta.get("rcsb_entry_container_identifiers") or {}).get("emdb_ids") or []
    if not ids:
        return None
    return str(ids[0]).split("-")[-1]  # "EMD-1234" -> "1234"


def experiment_methods(pdb_id: str, *, timeout: float = 30.0) -> Optional[list]:
    """The experimental method(s) an entry was solved by, or ``None``.

    RCSB's strings, e.g. ``"X-RAY DIFFRACTION"`` or ``"ELECTRON MICROSCOPY"``. This is
    what makes a requested entity nonsensical before any download starts: a crystal
    entry has no EMDB map, and a cryo-EM entry deposits no structure factors. Any
    network or schema problem is swallowed into ``None`` — the mismatch checks are then
    skipped and the download's own failure message stands, the old behavior.
    """
    pdb_id = _normalized_pdb_id(pdb_id)
    if pdb_id is None:
        raise ValueError("pdb_id must be a PDB accession, got None")
    timeout = _normalized_timeout(timeout)
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            meta = json.load(response)
        methods = [str(e["method"]) for e in (meta.get("exptl") or []) if e.get("method")]
        return methods or None
    except Exception:
        return None


def reported_resolution(pdb_id: str, *, timeout: float = 30.0) -> Optional[float]:
    """The resolution an entry is deposited at, in Angstrom, or ``None``.

    Worth asking for because cctbx's own estimate can be well off, and a local-resolution
    calculation is clamped by it: ``local_resolution_map`` derives its ``d_min`` from
    ``map_model_manager.resolution()``, and no voxel can come out finer than that. On
    EMD-53478 the estimate is 7.7 A against a deposited 4.2 A, which floors the entire
    local-resolution map at 6.4 A and hides exactly the variation it is meant to show.

    Any network or schema problem is swallowed into ``None`` -- the caller falls back to
    cctbx's estimate, which is the old behavior rather than a failure.
    """
    pdb_id = _normalized_pdb_id(pdb_id)
    if pdb_id is None:
        raise ValueError("pdb_id must be a PDB accession, got None")
    timeout = _normalized_timeout(timeout)
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            meta = json.load(response)
        values = (meta.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        return float(values[0]) if values else None
    except Exception:
        return None


def recommended_contour(emdb_number: str, *, timeout: float = 30.0) -> Optional[float]:
    """The contour level an EMDB entry's authors recommend, or ``None``.

    A cryo-EM map's useful contour is a property of that map, not a constant: pxviewer's
    default of 1.5 sigma puts 2.5% of EMD-53478's voxels inside the surface, which draws
    the particle envelope wrapped in a haze of solvent noise rather than anything you can
    read. The deposited level is 3.7 sigma for the same map -- 0.57% of voxels -- and is
    what the authors intend the map to be looked at through.

    Returns the primary contour where the entry marks one, else the first. Any network or
    schema problem is swallowed into ``None``, leaving the caller with its own default.
    """
    number = _normalized_emdb_number(emdb_number)
    if number is None:
        raise ValueError("emdb_number must be an EMDB accession, got None")
    timeout = _normalized_timeout(timeout)
    url = f"https://www.ebi.ac.uk/emdb/api/entry/EMD-{number}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            meta = json.load(response)
        contours = ((meta.get("map") or {}).get("contour_list") or {}).get("contour") or []
        if not contours:
            return None
        primary = next((c for c in contours if c.get("primary")), contours[0])
        level = primary.get("level")
        return float(level) if level is not None else None
    except Exception:
        return None


def fetch_entry(
    *,
    entities: Iterable[str],
    work_dir,
    pdb_id: Optional[str] = None,
    emdb_number: Optional[str] = None,
    mirror: str = "rcsb",
    log=None,
    progress: Optional[ProgressFn] = None,
    reuse_existing: bool = False,
) -> Dict[str, Path]:
    """Download ``entities`` for an entry into ``work_dir``; return ``{entity: Path}``.

    ``entities`` is any subset of ``model``, ``reflections``, ``map``, ``half_map_1``,
    ``half_map_2``. Model/reflections need ``pdb_id``; the maps need ``emdb_number`` — if
    that is not given but a ``pdb_id`` is, it is looked up (see :func:`emdb_for_pdb`).

    Missing prerequisites raise ``ValueError`` before anything is downloaded. Each map is
    gunzipped to a plain ``.map`` so cctbx can read it directly.

    ``progress`` is called as ``progress(entity, stage, done, total)`` while each file is
    fetched; see :data:`ProgressFn`. ``reuse_existing`` keeps a file that is already in
    ``work_dir`` instead of downloading it again -- worth setting for the 100 MB of
    half-maps a local-resolution run needs, and safe because a partial download lives on
    a ``.part`` and is only renamed into place once complete. The default stays
    "overwrite", so a plain re-fetch is still a deliberate refresh.

    Any download failure is raised as :class:`FetchError` naming the entry, the file and
    the URL.
    """
    import iotbx.pdb.fetch as F

    if isinstance(entities, (str, bytes, Mapping)):
        raise ValueError("entities must be a sequence of entity names")
    try:
        entities = list(entities)
    except TypeError as exc:
        raise ValueError("entities must be a sequence of entity names") from exc
    unknown = [e for e in entities if not isinstance(e, str) or e not in _ENTITIES]
    if unknown:
        raise ValueError(f"unknown fetch entities: {unknown}")
    if not entities:
        raise ValueError("nothing selected to fetch")
    if not isinstance(reuse_existing, bool):
        raise ValueError(f"reuse_existing must be a bool, got {reuse_existing!r}")
    if progress is not None and not callable(progress):
        raise ValueError(f"progress must be callable, got {progress!r}")
    if log is not None and not callable(getattr(log, "write", None)):
        raise ValueError(f"log must provide a write method, got {log!r}")
    if not isinstance(mirror, str) or not mirror.strip() or any(
            c.isspace() or c == "\0" for c in mirror):
        raise ValueError(f"mirror must be a non-empty mirror name, got {mirror!r}")
    mirror = mirror.strip()
    pdb_id = _normalized_pdb_id(pdb_id)
    emdb_number = _normalized_emdb_number(emdb_number)
    work_dir = _normalized_work_dir(work_dir)

    wants_pdb = any(e not in _EM_ENTITIES for e in entities)
    wants_em = any(e in _EM_ENTITIES for e in entities)
    if wants_pdb and not pdb_id:
        raise ValueError("a PDB id is needed for the model or reflections")

    # A requested entity can be nonsensical for the entry: a crystal structure has no
    # EMDB map, a cryo-EM structure deposits no structure factors. Say that up front,
    # naming the method, instead of letting the download 404 with generic advice. The
    # probe is one metadata request, made lazily and only when a mismatch is possible;
    # when it cannot answer (offline, schema drift) the checks are skipped and the
    # download's own failure message stands.
    _methods_cache: list = []

    def _methods() -> list:
        if not _methods_cache:
            _methods_cache.append(experiment_methods(pdb_id) if pdb_id else None)
        return _methods_cache[0] or []

    if "reflections" in entities and pdb_id:
        probed = _methods()
        if probed and not any("DIFFRACTION" in m.upper() or "CRYSTALLOGRAPHY" in m.upper()
                              for m in probed):
            raise FetchError(
                "%s was solved by %s — no structure factors are deposited for it. "
                "Untick reflections, or fetch its map instead."
                % (pdb_id, probed[0].lower()))
    if wants_em:
        if not emdb_number and pdb_id:
            emdb_number = emdb_for_pdb(pdb_id)
            if not emdb_number:
                probed = _methods()
                if probed and not any("MICROSCOPY" in m.upper() for m in probed):
                    raise FetchError(
                        "%s was solved by %s — the EMDB has no map for it. "
                        "Untick the map, or fetch its reflections instead."
                        % (pdb_id, probed[0].lower()))
        if not emdb_number:
            raise ValueError(
                "an EMDB number is needed for the map or half-maps "
                "(none is associated with this PDB id — enter it directly)")

    work_dir.mkdir(parents=True, exist_ok=True)

    out: Dict[str, Path] = {}
    for entity in entities:
        iotbx_name, filename_tpl = _ENTITIES[entity]
        filename = filename_tpl.format(pdb=pdb_id, emdb=emdb_number)
        path = work_dir / filename

        if reuse_existing and path.is_file() and not path.is_symlink() \
                and path.stat().st_size > 0:
            if progress:
                size = path.stat().st_size
                progress(entity, "cached", size, size)
            if log is not None:
                print(f"reusing {entity} <- {path}", file=log)
            out[entity] = path
            continue
        if os.path.lexists(path) and not path.is_file() and not path.is_symlink():
            raise ValueError(f"download destination is not a regular file: {path}")

        url = None
        try:
            url = F.get_link(mirror, iotbx_name,
                             pdb_id=pdb_id or _EMDB_ONLY_PDB_ID,
                             emdb_number=emdb_number)
        except Exception:
            pass  # only used to make an error message better

        part = _staging_path(path.with_name(path.name + ".part"))
        unpacked = path.with_name(path.name + ".part2")
        if entity in _EM_ENTITIES:
            unpacked = _staging_path(unpacked)
        try:
            response = F.fetch(pdb_id or _EMDB_ONLY_PDB_ID, entity=iotbx_name,
                               mirror=mirror, emdb_number=emdb_number)
            _stream_to_file(response, part, entity=entity, progress=progress)
            # fetch() decompresses model/sf but leaves maps gzipped (see its source), so
            # the maps are the only thing we gunzip here. Streamed rather than held in
            # memory: a 256^3 map is ~64 MB decompressed and there are three of them.
            if entity in _EM_ENTITIES:
                if progress:
                    progress(entity, "decompressing", 0, None)
                try:
                    with gzip.open(part, "rb") as src, open(unpacked, "wb") as dst:
                        shutil.copyfileobj(src, dst, _CHUNK)
                finally:
                    part.unlink(missing_ok=True)
                part = unpacked
            part.replace(path)   # atomic: a .part is never mistaken for a finished file
        except Exception as exc:   # network, HTTP, gzip and cctbx's Sorry all land here
            part.unlink(missing_ok=True)
            path.with_name(path.name + ".part2").unlink(missing_ok=True)
            if isinstance(exc, FetchError):
                raise
            raise FetchError(_failure_message(entity, exc, url=url, pdb_id=pdb_id,
                                              emdb_number=emdb_number)) from exc

        if progress:
            size = path.stat().st_size
            progress(entity, "done", size, size)
        if log is not None:
            print(f"fetched {entity} -> {path}", file=log)
        out[entity] = path
    return out


def _failure_message(entity, exc, *, url=None, pdb_id=None, emdb_number=None) -> str:
    """Turn whatever the network raised into something with a next step in it."""
    what = describe(entity)
    where = f"{pdb_id.upper()}" if pdb_id and entity not in _EM_ENTITIES else (
        f"EMD-{emdb_number}" if emdb_number else "the entry")
    detail = str(exc).strip() or exc.__class__.__name__

    hint = "check the id and your network connection, then try again"
    code = getattr(exc, "code", None)
    if code in (403, 404):
        hint = (f"the server has no {what} for {where} — check the id, or that this entry "
                f"really has one (half-maps are only deposited for some cryo-EM entries)")
    elif isinstance(exc, urllib.error.URLError) or isinstance(exc, TimeoutError):
        hint = "the download could not reach the server — check your network and retry"
    elif isinstance(exc, OSError):
        hint = "the file could not be written — check free space and the working directory"

    return (f"could not fetch the {what} for {where}: {detail}\n"
            + (f"  url: {url}\n" if url else "") + f"  {hint}")
