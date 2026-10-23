"""Draw a seeded sample from the screened population, and freeze it to a file.

A seed only makes a draw reproducible if the *population* is reproducible too, which is why
`pdb_population.txt` is committed and never regenerated in place (see README.md). Given
that, a plain seeded `random.sample` is exactly reproducible and nothing cleverer is needed.

The drawn list is written out and committed alongside the figure data, so a reader can check
the sample without re-running the draw, and so a later re-draw with a changed population
cannot silently pretend to be the same corpus.

    libtbx.python corpus/draw_sample.py --n 2000 --seed 20260802
"""
from __future__ import annotations

import argparse
import hashlib
import json
import operator
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = "/root/data/pdb_mmcif"


def _integer(value, label: str, *, minimum=None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be an integer, got {value!r}") from exc
    if minimum is not None and number < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value!r}")
    return number


def _path(value, label: str) -> str:
    try:
        path = os.fspath(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a filesystem path, got {value!r}") from exc
    if not isinstance(path, str) or not path or "\0" in path:
        raise ValueError(f"{label} must be a filesystem path, got {value!r}")
    return path


def _input_file(value, label: str) -> str:
    path = _path(value, label)
    if not os.path.isfile(path):
        raise ValueError(f"{label} does not name an existing file: {value!r}")
    return path


def _output_file(value, label: str) -> str:
    path = _path(value, label)
    parent = os.path.dirname(path) or os.curdir
    if not os.path.isdir(parent):
        raise ValueError(f"{label} parent directory does not exist: {path!r}")
    if os.path.isdir(path):
        raise ValueError(f"{label} must name a file, got {path!r}")
    return path


def _pdb_id(value) -> str:
    if not isinstance(value, str) or len(value) != 4 or \
            not value[0].isdigit() or not value.isalnum():
        raise ValueError(f"PDB id must be four alphanumeric characters, got {value!r}")
    return value.lower()


def _read_ids(path: str):
    ids = []
    with open(_input_file(path, "population list")) as handle:
        for lineno, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            try:
                ids.append(_pdb_id(stripped))
            except ValueError as exc:
                raise ValueError(
                    f"invalid PDB id on line {lineno}: {stripped!r}") from exc
    return ids


def sha256_of(path: str) -> str:
    path = _input_file(path, "checksum input")
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--population", default=os.path.join(HERE, "protein_population.txt"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260802)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    try:
        n = _integer(args.n, "sample size", minimum=0)
        seed = _integer(args.seed, "sample seed")
        population = _input_file(args.population, "population list")
        out = (os.path.join(HERE, "sample_%d_seed%d.txt" % (n, seed))
               if args.out is None else _output_file(args.out, "sample output"))
        out = _output_file(out, "sample output")
        meta_path = (os.path.splitext(out)[0] + ".json"
                     if out.lower().endswith(".txt") else out + ".json")
        meta_path = _output_file(meta_path, "sample metadata")
        if os.path.abspath(meta_path) == os.path.abspath(out):
            raise ValueError("sample metadata path must differ from the sample path")

        ids = _read_ids(population)
        if n > len(ids):
            raise ValueError(
                f"sample size {n} exceeds population size {len(ids)}")
    except ValueError as exc:
        ap.error(str(exc))
    drawn = sorted(random.Random(seed).sample(ids, n))
    with open(out, "w") as handle:
        handle.write("".join(i + "\n" for i in drawn))

    meta = {
        "population": os.path.abspath(population),
        "population_n": len(ids),
        "population_sha256": sha256_of(population),
        "seed": seed,
        "n": n,
        "sample": os.path.abspath(out),
        "sample_sha256": sha256_of(out),
        "mirror": MIRROR,
    }
    with open(meta_path, "w") as handle:
        json.dump(meta, handle, indent=1, sort_keys=True)
    print(json.dumps(meta, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
