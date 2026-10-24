"""Recover readable observations from gzip files truncated by a killed process.

Needed because of the append-across-restarts bug described in ``figure_data._paths``: a
SIGKILLed shard leaves a truncated gzip member, the next shard appends a fresh member after
it, and a normal reader stops dead at the junction — losing everything past the first kill
even though most of it is intact.

A gzip file is a *sequence* of independent members, so the data after a break is still
decompressable if you find where the next member starts. This scans for member headers,
decompresses each independently, and keeps whatever survives.

    libtbx.python corpus/salvage_observations.py OUT_DIR

Writes ``observations.salvaged.jsonl.gz`` (one clean stream, deduplicated by structure and
observation) and reports what was recovered against what the results files say should exist.
This is a repair tool for data already on disk; new runs do not need it.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import tempfile
import zlib
from collections.abc import Mapping

from events import ALL_METRICS, _finite_number, _nonempty_text
from figure_data import _input_dir, _output_file, _pdb_id

GZIP_MAGIC = b"\x1f\x8b\x08"


CHUNK = 1 << 20


def members(blob: bytes):
    """Yield decompressed bytes for every gzip member that can be read from ``blob``.

    Decompression is fed in chunks rather than one call on purpose. ``decompressobj`` raises
    when it reaches the truncation, and an exception discards the function's return value --
    so decompressing a whole member in one call throws away everything that *did* decode
    before the break. On a file whose first member is the big intact one, that loses almost
    all the recoverable data. Chunking yields each piece as it decodes, so a mid-member error
    costs only the final chunk.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError(f"gzip stream must be bytes, got {blob!r}")
    blob = bytes(blob)
    pos, n = 0, len(blob)
    while pos < n:
        start = blob.find(GZIP_MAGIC, pos)
        if start < 0:
            return
        dec = zlib.decompressobj(31)
        i, ok = start, False
        try:
            while i < n and not dec.eof:
                out = dec.decompress(blob[i:i + CHUNK])
                i += CHUNK
                if out:
                    ok = True
                    yield out
        except zlib.error:
            pass                       # truncated member, or a false header in packed bytes
        if dec.eof and dec.unused_data:
            pos = n - len(dec.unused_data)      # clean end: next member starts exactly here
        else:
            pos = start + 1            # rescan forward for the next plausible header
        del ok


def _observation_record(rec, path):
    """Return the observation's PDB id after checking its on-disk schema."""
    label = f"observation in {path!r}"
    if not isinstance(rec, Mapping):
        raise ValueError(f"{label} is not a mapping")
    try:
        rec_id = _pdb_id(rec.get("id"))
    except ValueError as exc:
        raise ValueError(f"{label} has an invalid id") from exc
    metric = rec.get("metric")
    if metric not in ALL_METRICS:
        raise ValueError(f"{label} has an unknown metric: {metric!r}")
    for name in ("chain", "icode"):
        if not isinstance(rec.get(name), str) or "\0" in rec[name]:
            raise ValueError(f"{label}.{name} must be text")
    resseq = rec.get("resseq")
    if isinstance(resseq, bool) or not isinstance(resseq, int):
        raise ValueError(f"{label}.resseq must be an integer")
    _nonempty_text(rec.get("units"), f"{label}.units")
    if not isinstance(rec.get("outlier"), bool):
        raise ValueError(f"{label}.outlier must be a boolean")
    n_heavy = rec.get("n_heavy")
    if isinstance(n_heavy, bool) or not isinstance(n_heavy, int) or n_heavy < 1:
        raise ValueError(f"{label}.n_heavy must be a positive integer")
    sampled_min = _finite_number(rec.get("sampled_min"), f"{label}.sampled_min")
    sampled_max = _finite_number(rec.get("sampled_max"), f"{label}.sampled_max")
    if sampled_min > sampled_max:
        raise ValueError(f"{label} has sampled_min above sampled_max")
    _finite_number(rec.get("value"), f"{label}.value")
    return rec_id


def _observations(blob, path):
    """Yield ``(raw_line, record)`` pairs, skipping only torn non-JSON lines."""
    tail = b""
    for chunk in members(blob):
        data = tail + chunk
        lines = data.split(b"\n")
        tail = lines.pop()                  # last element is an incomplete line
        for raw in lines:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue                    # a torn line at a member boundary
            yield raw, _observation_record(rec, path)


def _scan(sources):
    """Validate all recoverable records before the output file is touched."""
    seen, ids_seen, recovered = set(), set(), {}
    for path in sources:
        if not os.path.isfile(path):
            raise ValueError(f"observation source is not a file: {path!r}")
        with open(path, "rb") as handle:
            blob = handle.read()
        count = 0
        for raw, rec_id in _observations(blob, path):
            if raw in seen:
                continue
            seen.add(raw)
            ids_seen.add(rec_id)
            count += 1
        recovered[path] = count
    return seen, ids_seen, recovered


def _expected_ids(out_dir):
    expected = set()
    for path in glob.glob(os.path.join(out_dir, "results*.jsonl")):
        if not os.path.isfile(path):
            raise ValueError(f"result source is not a file: {path!r}")
        with open(path) as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid JSON in {path}:{lineno}: {exc.msg}") from exc
                if not isinstance(rec, Mapping):
                    raise ValueError(f"result in {path}:{lineno} is not a mapping")
                try:
                    rec_id = _pdb_id(rec.get("id"))
                except ValueError as exc:
                    raise ValueError(
                        f"result in {path}:{lineno} has an invalid id") from exc
                status = rec.get("status")
                if not isinstance(status, str) or not status:
                    raise ValueError(
                        f"result in {path}:{lineno} has an invalid status")
                if status == "ok":
                    expected.add(rec_id)
    return expected


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    args = ap.parse_args()

    try:
        out_dir = _input_dir(args.out_dir, "corpus directory")
        dst = _output_file(os.path.join(out_dir, "observations.salvaged.jsonl.gz"))
        sources = sorted(
            p for p in glob.glob(os.path.join(out_dir, "observations*.gz"))
            if not p.endswith("observations.salvaged.jsonl.gz"))
        _seen, ids, recovered = _scan(sources)
        expected = _expected_ids(out_dir)
    except ValueError as exc:
        ap.error(str(exc))

    fd, staged = tempfile.mkstemp(prefix="observations.salvaged.",
                                suffix=".tmp", dir=out_dir)
    os.close(fd)
    try:
        seen, kept = set(), 0
        with gzip.open(staged, "wt") as out:
            for path in sources:
                with open(path, "rb") as handle:
                    blob = handle.read()
                for raw, rec_id in _observations(blob, path):
                    # Dedupe on the exact line, not on (id, metric, residue): a residue with
                    # alternate conformations legitimately produces two observations sharing
                    # chain/resseq/icode, and the record carries no altloc field to tell them
                    # apart. Keying on the residue would silently drop one of every altloc
                    # pair; an identical line is the only safe definition of "duplicate".
                    if raw in seen:
                        continue
                    seen.add(raw)
                    out.write(raw.decode("utf-8", "replace") + "\n")
                    kept += 1
        os.replace(staged, dst)
    except Exception:
        try:
            os.remove(staged)
        except OSError:
            pass
        raise

    for path in sources:
        print(f"  {os.path.basename(path):55s} {recovered[path]:>9,d} observations")
    print(f"\nsalvaged {kept:,d} observations over {len(ids)} structures -> {dst}")
    print(f"results report {len(expected)} ok structures; "
          f"still missing observations for {len(expected - ids)}")


if __name__ == "__main__":
    main()
