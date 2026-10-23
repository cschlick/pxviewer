"""Ablation test on the planted-error corpus.

For each structure and perturbation, compare the change from its own baseline at
the deliberately altered region with changes at spatially remote control
residues. Report AUROC for clash-only, rama-only, rotamer-only, non-clash, and
the combined hotspot field.

Usage:
  libtbx.python analyze_planted.py /root/map_model_validation/corpus/specificity
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from collections.abc import Mapping
from numbers import Real

from events import (_finite_vec3, _input_file_path, _strict_integer,
                    extract_all, load_model)
from field import Field, compute_field


CHANNELS = ("clash", "rama", "rota", "nonclash", "combined")
SEGMENT_LENGTH = {"displacement": 3, "register": 4, "overbuild": 1, "rotamer": 1}


def _hierarchy_interface(hierarchy):
    if not callable(getattr(hierarchy, "models", None)) or \
            not callable(getattr(hierarchy, "atoms", None)):
        raise ValueError(f"hierarchy must be a PDB hierarchy, got {hierarchy!r}")
    try:
        models = list(hierarchy.models())
        hierarchy.atoms()
    except Exception as exc:
        raise ValueError("hierarchy could not provide models and atoms") from exc
    for model in models:
        if not callable(getattr(model, "chains", None)):
            raise ValueError("hierarchy model does not provide chains")
    return hierarchy


def _residue_key(value, label: str = "residue key"):
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a (chain, resseq) pair, got {value!r}")
    try:
        chain, resseq = tuple(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a (chain, resseq) pair") from exc
    if not isinstance(chain, str) or not chain.strip() or \
            not isinstance(resseq, str) or not resseq.strip():
        raise ValueError(f"{label} must contain non-empty text, got {value!r}")
    return (chain, resseq)


def _key_sequence(value, label: str):
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a sequence of residue keys")
    try:
        values = list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence of residue keys") from exc
    return [_residue_key(item, label) for item in values]


def _fields_mapping(value, label: str = "fields"):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping, got {value!r}")
    for name, field in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{label} keys must be non-empty metric names")
        if not isinstance(field, Field):
            raise ValueError(f"{label}[{name!r}] must be a Field")
    return value


def _atom_mapping(value, label: str = "atoms"):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping, got {value!r}")
    out = {}
    for key, xyzs in value.items():
        key = _residue_key(key)
        if isinstance(xyzs, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"{label}[{key!r}] must be a sequence of 3-vectors")
        try:
            rows = list(xyzs)
        except TypeError as exc:
            raise ValueError(
                f"{label}[{key!r}] must be a sequence of 3-vectors") from exc
        out[key] = [np.asarray(_finite_vec3(xyz, "atom position"), dtype=float)
                    for xyz in rows]
    return out


def _order_mapping(value):
    if not isinstance(value, Mapping):
        raise ValueError(f"order must be a mapping, got {value!r}")
    out = {}
    for chain, keys in value.items():
        if not isinstance(chain, str) or not chain.strip():
            raise ValueError(f"order keys must be non-empty chain IDs, got {chain!r}")
        out[chain] = _key_sequence(keys, f"order[{chain!r}]")
    return out


def _site_keys(path):
    path = _input_file_path(path, "sites path")
    try:
        with open(path) as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"sites file is not valid JSON: {path!r}") from exc
    if not isinstance(payload, Mapping) or "sites" not in payload:
        raise ValueError("sites file must contain a 'sites' array")
    return set(_key_sequence(payload["sites"], "sites"))


def residue_atoms(hierarchy):
    hierarchy = _hierarchy_interface(hierarchy)
    result = {}
    order = {}
    for model in hierarchy.models():
        for chain in model.chains():
            chain_keys = []
            for rg in chain.residue_groups():
                key = (chain.id.strip(), rg.resseq.strip())
                result[key] = [np.asarray(a.xyz, float) for a in rg.atoms()
                               if not a.name.strip().startswith("H")]
                chain_keys.append(key)
            order.setdefault(chain.id.strip(), []).extend(chain_keys)
    return result, order


def fields(path):
    path = _input_file_path(path, "model path")
    model = load_model(path)
    hierarchy = model.get_hierarchy()
    events = extract_all(model, use_hydrogens=True)["events"]
    by = {name: [e for e in events if e.metric == name]
          for name in ("clash", "rama", "rota")}
    by["nonclash"] = by["rama"] + by["rota"]
    by["combined"] = events
    return hierarchy, {name: compute_field(by[name]) for name in CHANNELS}


def residue_scores(field_set, atoms):
    field_set = _fields_mapping(field_set)
    atoms = _atom_mapping(atoms)
    return {
        name: {key: max(field.sample(xyz) for xyz in xyzs)
               for key, xyzs in atoms.items() if xyzs}
        for name, field in field_set.items()
    }


def affected_keys(site_keys, order, length):
    site_keys = _key_sequence(site_keys, "site keys")
    order = _order_mapping(order)
    length = _strict_integer(length, "segment length", minimum=1)
    affected = set()
    for key in site_keys:
        chain_keys = order.get(key[0], [])
        if key not in chain_keys:
            continue
        pos = chain_keys.index(key)
        affected.update(chain_keys[pos:pos + length])
    return affected


def _roc_auc_score(labels, scores):
    """Rank-based AUROC, including deterministic midranks for tied scores."""
    try:
        label_values = list(labels)
        score_values = list(scores)
    except TypeError as exc:
        raise ValueError("AUROC labels and scores must be sequences") from exc
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in label_values) or \
            any(isinstance(x, bool) or not isinstance(x, Real)
                for x in score_values):
        raise ValueError("AUROC labels and scores must be numeric")
    labels = np.asarray(label_values, dtype=float)
    scores = np.asarray(score_values, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("AUROC labels and scores must be equal-length vectors")
    if not labels.size or not np.isfinite(labels).all() or \
            not np.isfinite(scores).all() or not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("AUROC needs finite scores and binary labels")
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if not n_pos or not n_neg:
        raise ValueError("AUROC needs both positive and control labels")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.size, dtype=float)
    ranks[order] = np.arange(1, scores.size + 1, dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < scores.size:
        j = i + 1
        while j < scores.size and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[labels == 1.0].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def run(root):
    try:
        root = os.fspath(root)
    except TypeError as exc:
        raise ValueError(f"corpus root must be a filesystem path, got {root!r}") from exc
    if not isinstance(root, str) or not os.path.isdir(root):
        raise ValueError(f"corpus root must be an existing directory, got {root!r}")
    records = []
    for pdb_id in sorted(os.listdir(root)):
        directory = os.path.join(root, pdb_id)
        site_path = os.path.join(directory, "sites.json")
        baseline_path = os.path.join(directory, "baseline.cif")
        if not os.path.isfile(site_path) or not os.path.isfile(baseline_path):
            continue
        sites = _site_keys(site_path)
        pert_paths = {name: _input_file_path(
            os.path.join(directory, name + ".cif"), "perturbed model path")
            for name in SEGMENT_LENGTH}
        base_h, base_fields = fields(baseline_path)
        base_atoms, order = residue_atoms(base_h)
        base_scores = residue_scores(base_fields, base_atoms)

        for perturbation, seglen in SEGMENT_LENGTH.items():
            pert_path = pert_paths[perturbation]
            pert_h, pert_fields = fields(pert_path)
            pert_atoms, _ = residue_atoms(pert_h)
            pert_scores = residue_scores(pert_fields, pert_atoms)
            affected = affected_keys(sites, order, seglen)

            affected_xyz = [xyz for key in affected for xyz in base_atoms.get(key, [])]
            for key in sorted(set(base_atoms) & set(pert_atoms)):
                if key in affected:
                    label = 1
                else:
                    # Avoid calling Gaussian spillover around a planted region a
                    # false positive: controls must be at least 8 A away.
                    if affected_xyz and min(
                            np.linalg.norm(x - y)
                            for x in base_atoms[key] for y in affected_xyz) < 8.0:
                        continue
                    label = 0
                rec = {"pdb": pdb_id, "perturbation": perturbation,
                       "chain": key[0], "resseq": key[1], "label": label}
                for name in CHANNELS:
                    rec[name] = pert_scores[name][key] - base_scores[name][key]
                records.append(rec)
        print("finished", pdb_id, file=sys.stderr)

    report = {"n_records": len(records), "results": {}}
    for perturbation in SEGMENT_LENGTH:
        subset = [r for r in records if r["perturbation"] == perturbation]
        y = [r["label"] for r in subset]
        report["results"][perturbation] = {
            name: {
                "auroc": float(_roc_auc_score(y, [r[name] for r in subset])),
                "positive_median_delta":
                    float(np.median([r[name] for r in subset if r["label"]])),
                "positive_fraction_delta_gt_0_5":
                    float(np.mean([r[name] > 0.5 for r in subset if r["label"]])),
            }
            for name in CHANNELS
        }
        report["results"][perturbation]["counts"] = {
            "positive": sum(y), "control": len(y) - sum(y)
        }
    return report


if __name__ == "__main__":
    corpus = (sys.argv[1] if len(sys.argv) > 1
              else "/root/map_model_validation/corpus/specificity")
    print(json.dumps(run(corpus), indent=2, sort_keys=True))
