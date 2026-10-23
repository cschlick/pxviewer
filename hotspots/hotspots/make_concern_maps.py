"""Write bounded per-metric hotspot maps and a maximum-combined map."""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, MutableMapping

from concern import (build_concern_fields, molprobity_concern_events,
                     qscore_concern_events, QSCORE_SATURATION_DEFICIT)
from events import (
    ALL_METRICS, CORE_METRICS, _input_file_path, _nonempty_text,
    _positive_finite, extract_all, load_model)
from field import write_ccp4
from color_scale import display_contract, empirical_percentile_field


def _output_directory(value):
    try:
        path = os.fspath(value)
    except TypeError as exc:
        raise ValueError(f"output directory must be a path, got {value!r}") from exc
    if not isinstance(path, str) or not path or "\0" in path:
        raise ValueError(f"output directory must be a path, got {value!r}")
    if os.path.exists(path) and not os.path.isdir(path):
        raise ValueError(f"output directory names an existing file: {value!r}")
    parent = os.path.dirname(path) or os.curdir
    if not os.path.isdir(parent):
        raise ValueError(f"output directory has no parent directory: {value!r}")
    return path


def _read_qscore_json(path):
    path = _input_file_path(path, "Q-score JSON path")
    try:
        with open(path) as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Q-score JSON is malformed: {path}") from exc
    if isinstance(payload, Mapping):
        if "flat_results" in payload:
            return payload["flat_results"]
        if "qscore_records" in payload:
            return payload["qscore_records"]
    if isinstance(payload, list):
        return payload
    raise ValueError("Q-score JSON needs flat_results, qscore_records, or a row list")


def main():
    parser = argparse.ArgumentParser(
        description="Generate bounded MolProbity/Q-score hotspot maps, a "
                    "maximum-combined map, and optional percentile outputs.")
    parser.add_argument("model", help="input PDB/mmCIF model, optionally .gz")
    parser.add_argument("out_dir", help="directory for CCP4 maps and manifest")
    parser.add_argument("--qscore-json",
                        help="cctbx Q-score JSON containing per-atom flat_results")
    parser.add_argument("--resolution", type=float,
                        help="map resolution in A for protein expected-Q calibration")
    parser.add_argument("--expected-q", type=float,
                        help="explicit expected Q; overrides resolution regression")
    parser.add_argument("--sigma", type=float, default=2.0,
                        help="Gaussian width in A (default: 2.0)")
    parser.add_argument("--output-pixel-size", "--spacing", dest="spacing",
                        type=float, default=1.0, metavar="ANGSTROM",
                        help="output voxel/pixel size in A (default: 1.0; "
                             "--spacing is a compatibility alias)")
    parser.add_argument("--heavy-atom-clashes", action="store_true",
                        help="skip H addition; labeled preview, not calibrated default")
    parser.add_argument("--metrics", default=",".join(CORE_METRICS),
                        help="comma-separated channels, or 'all'. Default: %(default)s. "
                             "Available: " + ",".join(ALL_METRICS))
    args = parser.parse_args()
    if args.spacing <= 0:
        parser.error("--output-pixel-size must be positive")
    if args.sigma <= 0:
        parser.error("--sigma must be positive")
    metrics = (ALL_METRICS if args.metrics.strip().lower() == "all"
               else tuple(m.strip() for m in args.metrics.split(",") if m.strip()))
    manifest = generate(
        args.model, args.out_dir, sigma=args.sigma, spacing=args.spacing,
        heavy_atom_clashes=args.heavy_atom_clashes, qscore_json=args.qscore_json,
        resolution=args.resolution, expected_q=args.expected_q, metrics=metrics)
    print(json.dumps(manifest, indent=2, sort_keys=True))


def generate(model_path, out_dir, *, sigma=2.0, spacing=1.0, heavy_atom_clashes=False,
             qscore_json=None, resolution=None, expected_q=None, fields_out=None,
             metrics=CORE_METRICS, combine="max", norm_p=1.0):
    """Generate every map and the manifest for one model, and return the manifest.

    The same code path the CLI runs, exposed so a batch driver (see run_corpus.py) does not
    have to reimplement it. ``fields_out``, if given a dict, receives the in-memory
    :class:`Field` objects, which lets a caller check the field against the events it was
    built from without re-reading the CCP4s.
    """
    model_path = _input_file_path(model_path, "model path")
    out_dir = _output_directory(out_dir)
    sigma = _positive_finite(sigma, "sigma")
    spacing = _positive_finite(spacing, "output pixel size")
    if not isinstance(heavy_atom_clashes, bool):
        raise ValueError(
            f"heavy_atom_clashes must be a bool, got {heavy_atom_clashes!r}")
    combine = _nonempty_text(combine, "combination mode")
    if combine not in ("max", "family"):
        raise ValueError("unknown combination mode %r" % (combine,))
    norm_p = _positive_finite(norm_p, "combination p")
    if fields_out is not None and not isinstance(fields_out, MutableMapping):
        raise ValueError(f"fields_out must be a mutable mapping, got {fields_out!r}")
    if isinstance(metrics, (str, bytes, bytearray, Mapping)):
        raise ValueError("metrics must be a sequence of metric names")
    try:
        metrics = tuple(_nonempty_text(m, "metric name") for m in metrics)
    except TypeError as exc:
        raise ValueError("metrics must be a sequence of metric names") from exc
    if not metrics:
        raise ValueError("at least one metric is required")
    unknown = [m for m in metrics if m not in ALL_METRICS]
    if unknown:
        raise ValueError(f"unknown metric(s) {unknown}; known: {list(ALL_METRICS)}")
    q_events = None
    if qscore_json is not None:
        q_records = _read_qscore_json(qscore_json)
        if expected_q is None:
            resolution = _positive_finite(resolution, "resolution")
        else:
            expected_q = _positive_finite(expected_q, "expected Q-score")
        q_events = qscore_concern_events(
            q_records, resolution=resolution, expected_q=expected_q)

    class _Args:
        pass
    args = _Args()
    args.model, args.out_dir, args.sigma, args.spacing = model_path, out_dir, sigma, spacing
    args.heavy_atom_clashes = heavy_atom_clashes
    args.qscore_json, args.resolution, args.expected_q = qscore_json, resolution, expected_q

    model = load_model(args.model)
    extracted = extract_all(
        model, use_hydrogens=not args.heavy_atom_clashes, metrics=metrics)
    mp_events = molprobity_concern_events(extracted["events"])
    # Keep only channels that produced something: an empty field would be written as a
    # uniform zero map, which reads as "checked and clean" rather than "not measured".
    by_metric = {}
    for metric in metrics:
        picked = [e for e in mp_events if e.metric == metric]
        if picked:
            by_metric[metric] = picked
    q_manifest = None
    if q_events is not None:
        by_metric["qscore"] = q_events
        q_manifest = {
            "input": os.path.abspath(args.qscore_json),
            "resolution": args.resolution,
            "expected_q": (q_events[0].meta["expected_q"] if q_events else None),
            "saturation_deficit": QSCORE_SATURATION_DEFICIT,
        }

    fields = build_concern_fields(
        by_metric, spacing=args.spacing, sigma=args.sigma, combine=combine, p=norm_p)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.basename(args.model).split(".")[0]
    outputs = {}
    color_scaling = {}
    for metric, field in fields.items():
        path = os.path.join(args.out_dir, "%s_%s_hotspot.ccp4" % (stem, metric))
        write_ccp4(field, path)
        percentile, color_metadata = empirical_percentile_field(field.data)
        percentile_field = type(field)(
            percentile, field.origin.copy(), field.spacing, field.sigma,
            field.reference_level)
        percentile_path = os.path.join(
            args.out_dir, "%s_%s_hotspot_percentile.ccp4" % (stem, metric))
        write_ccp4(percentile_field, percentile_path)
        outputs[metric] = {"concern": path, "color_percentile": percentile_path}
        color_scaling[metric] = color_metadata

    manifest = {
        **display_contract(),
        "model": os.path.abspath(args.model),
        "field_semantics": "bounded concern; 0=reassuring, 1=saturated concern",
        "combination": ("voxel-wise maximum of capped metric fields" if combine == "max"
                        else "max within family, p-norm (p=%g) across families" % norm_p),
        "combination_mode": combine,
        "color_scaling": color_scaling,
        "sigma_angstrom": args.sigma,
        "spacing_angstrom": args.spacing,
        "output_pixel_size_angstrom": args.spacing,
        "output_grid": list(fields["combined"].data.shape),
        "calibration": {
            "rama": {
                "transform": "log-low-is-bad",
                "good_percent": 2.0,
                "bad_percent_by_class": {
                    "general": 0.05, "cis_pro": 0.20, "other": 0.10,
                },
            },
            "rota": {
                "transform": "log-low-is-bad",
                "good_percent": 2.0,
                "bad_percent": 0.30,
            },
            "clash": {
                "transform": "linear-high-is-bad",
                "good_overlap_angstrom": 0.0,
                "saturation_overlap_angstrom": 0.80,
            },
        },
        "molprobity": extracted["manifest"],
        "qscore": q_manifest,
        "event_counts": {k: len(v) for k, v in by_metric.items()},
        "outputs": outputs,
    }
    manifest_path = os.path.join(args.out_dir, "%s_hotspots.json" % stem)
    with open(manifest_path, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    manifest["manifest_path"] = manifest_path
    if fields_out is not None:
        fields_out.update(fields)
        fields_out["_events"] = extracted["events"]
    return manifest


if __name__ == "__main__":
    main()
