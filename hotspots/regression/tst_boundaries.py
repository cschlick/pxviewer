"""Malformed-input boundaries for the separable hotspot pipeline.

These exercises deliberately stop at the public boundary. The expensive collaborators --
model extraction, FFT work, map writes, reduce2/probe2, and generated maps -- must not run
when an argument is malformed.
"""
from __future__ import absolute_import, division, print_function

import gzip
import json
import math
import os
import sys
import tempfile

_HOTSPOTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                         "hotspots")
_CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir,
                       "corpus")
sys.path.insert(0, _HOTSPOTS)
sys.path.insert(0, _CORPUS)

try:
    import numpy as np
except ImportError as exc:                                    # pragma: no cover
    print("  skipping: %s" % exc)
    print("OK")
    sys.exit(0)

import accumulation                                         # noqa: E402
import alpha_accumulation                                   # noqa: E402
import analyze_channels                                      # noqa: E402
import analyze_planted                                       # noqa: E402
import calibration_cuts                                      # noqa: E402
import channel_survey                                        # noqa: E402
import check_consistency                                     # noqa: E402
import clustering                                            # noqa: E402
import coincidence_radius                                    # noqa: E402
import color_scale                                           # noqa: E402
import concern                                               # noqa: E402
import density                                               # noqa: E402
import draw_sample                                           # noqa: E402
import events                                                # noqa: E402
import field                                                 # noqa: E402
import figure_data                                           # noqa: E402
import local_cc                                              # noqa: E402
import make_concern_maps                                     # noqa: E402
import make_figures                                          # noqa: E402
import make_local_cc_map                                     # noqa: E402
import novel_regions                                         # noqa: E402
import outlier_neighborhood                                  # noqa: E402
import packing_bias                                          # noqa: E402
import run_corpus                                            # noqa: E402
import salvage_observations                                  # noqa: E402
import screen_population                                     # noqa: E402
import subthreshold_value                                    # noqa: E402
import subthreshold_visibility                               # noqa: E402
import synthetic_control                                     # noqa: E402


def _raises_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("expected ValueError from %r" % (fn,))


def _raises_system_exit(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except SystemExit:
        return
    raise AssertionError("expected SystemExit from %r" % (fn,))


def _fake_model():
    class Hierarchy:
        def atoms(self):
            return []

    class Model:
        def get_hierarchy(self):
            return Hierarchy()
    return Model()


def exercise_event_and_extraction_boundaries():
    for value in (3, object(), None):
        _raises_value_error(events.load_model, value)
    _raises_value_error(events.load_model, "/definitely/not/a/model.cif")
    _raises_value_error(events.model_has_hydrogens, object())
    _raises_value_error(events.add_hydrogens, object())
    _raises_value_error(events.add_hydrogens, _fake_model())
    for value in ("rama", {"rama": True}, 3, ()):
        _raises_value_error(events.extract_all, _fake_model(), metrics=value)
    for value in (1, "yes", None):
        _raises_value_error(
            events.extract_all, _fake_model(), use_hydrogens=value,
            metrics=("rama",))
    _raises_value_error(
        events.extract_all, _fake_model(), metrics=("rama",), extras_out=1)
    for dots in (3, "bad", [3], [{"src": 3}], [{"gap": "bad"}],
                 [{"loc": (0.0, float("nan"), 0.0)}]):
        _raises_value_error(
            events.extract_all, _fake_model(), metrics=("clash",), dots=dots)
        _raises_value_error(events.extract_clash, _fake_model(), dots=dots)

    for args in (
            ("", 1.0, [(0.0, 0.0, 0.0)]),
            ("rama", "bad", [(0.0, 0.0, 0.0)]),
            ("rama", True, [(0.0, 0.0, 0.0)]),
            ("rama", float("nan"), [(0.0, 0.0, 0.0)]),
            ("rama", -1.0, [(0.0, 0.0, 0.0)]),
            ("rama", 1.0, [float("nan")]),
            ("rama", 1.0, [(0.0, 0.0)]),
            ):
        _raises_value_error(events.Event, *args)
    _raises_value_error(events.Event, "rama", 1.0, [(0.0, 0.0, 0.0)], meta=3)


def exercise_calibration_boundaries():
    _raises_value_error(concern.linear_concern, "bad", 0.0, 1.0)
    _raises_value_error(concern.linear_concern, 0.5, float("nan"), 1.0)
    _raises_value_error(concern.linear_concern, 0.5, 1.0, 1.0)
    _raises_value_error(concern.log_low_concern, 0.1, 2.0, 0.5, floor=0.0)
    _raises_value_error(concern.qscore_expected, "2.0")
    _raises_value_error(concern.qscore_expected, float("nan"))

    missing_meta = events.Event(
        "rama", 1.0, [(0.0, 0.0, 0.0)], meta={})
    _raises_value_error(concern.molprobity_concern_events, [missing_meta])
    bad_meta = events.Event(
        "bond", 1.0, [(0.0, 0.0, 0.0)], meta={"z": "bad"})
    _raises_value_error(concern.molprobity_concern_events, [bad_meta])

    _raises_value_error(
        concern.qscore_concern_events, {"Q-score": [0.5], "x": []},
        expected_q=1.0)
    _raises_value_error(
        concern.qscore_concern_events, [{"Q-score": "bad", "x": 0, "y": 0, "z": 0}],
        expected_q=1.0)
    _raises_value_error(
        concern.qscore_concern_events, [{"Q-score": 0.5, "x": 0, "y": 0}],
        expected_q=1.0)
    _raises_value_error(
        concern.qscore_concern_events, [{"Q-score": 0.5, "x": 0, "y": 0, "z": 0,
                                         "id": 3}], expected_q=1.0)
    rows = concern.qscore_concern_events(
        [{"Q-score": float("nan"), "x": 0, "y": 0, "z": 0},
         {"Q-score": 0.9, "x": 1.0, "y": 0.0, "z": 0.0, "id": "A 1 CA"}],
        expected_q=1.0)
    assert len(rows) == 1 and rows[0].metric == "qscore"

    good = np.zeros((2, 2, 2), dtype=float)
    for value in ("bad", [], {3: good},
                  {"a": np.full((2, 2, 2), np.nan)}):
        _raises_value_error(concern.combine_arrays, value)
    _raises_value_error(
        concern.combine_arrays,
        {"a": good, "b": np.zeros((3, 3, 3))})
    _raises_value_error(concern.combine_arrays, {"a": good}, mode="bogus")
    _raises_value_error(concern.combine_arrays, {"a": good}, p=0.0)
    _raises_value_error(
        concern.combine_arrays, {"a": good}, mode="family",
        families={"family": "rama"})
    combined = concern.combine_arrays(
        {"a": good, "b": np.ones((2, 2, 2))}, mode="max")
    assert np.isfinite(combined).all() and combined.max() == 1.0

    event = events.Event("rama", 0.5, [(0.0, 0.0, 0.0)])
    calls = []
    old_compute = concern.compute_field
    concern.compute_field = lambda *args, **kwargs: calls.append((args, kwargs))
    try:
        _raises_value_error(concern.build_concern_fields, "bad")
        _raises_value_error(concern.build_concern_fields, {3: [event]})
        _raises_value_error(concern.build_concern_fields, {"rama": "bad"})
        _raises_value_error(concern.build_concern_fields, {"rama": [event]}, combine="bogus")
        _raises_value_error(concern.build_concern_fields, {"rama": [event]}, p=float("nan"))
        assert calls == [], "malformed fields reached expensive field computation"
    finally:
        concern.compute_field = old_compute


def exercise_field_and_density_boundaries():
    event = events.Event("rama", 0.5, [(0.0, 0.0, 0.0)])
    _raises_value_error(field.compute_field, "bad")
    _raises_value_error(field.compute_field, [object()])
    _raises_value_error(field.compute_field, [])
    _raises_value_error(field.compute_field, [events.Event("rama", 1.0, [])])
    for kwargs in ({"spacing": 0.0}, {"spacing": True}, {"sigma": 0.0},
                   {"padding": float("nan")}, {"padding": -1.0}):
        _raises_value_error(field.compute_field, [event], **kwargs)

    valid = field.compute_field([event])
    for xyz in (float("nan"), [0.0, 0.0], "0,0,0"):
        _raises_value_error(valid.sample, xyz)
    _raises_value_error(field.contributions_near, [event], [float("nan")] * 3, 1.0)
    _raises_value_error(field.contributions_near, [event], [0.0] * 3, -1.0)
    with tempfile.TemporaryDirectory() as tmp:
        _raises_value_error(field.write_ccp4, valid, tmp)
        _raises_value_error(field.write_ccp4, valid, os.path.join(tmp, "missing", "x.ccp4"))
        _raises_value_error(field.write_ccp4, object(), os.path.join(tmp, "x.ccp4"))

    _raises_value_error(density.epanechnikov_stencil, 0.0, 1.0)
    _raises_value_error(density.epanechnikov_stencil, 1.0, True)
    _raises_value_error(density.compute_density, "bad")
    _raises_value_error(density.compute_density, [event], spacing=0.0)
    _raises_value_error(density.compute_density, [event], radius=float("nan"))
    _raises_value_error(density.compute_density, [event], weight=3)
    _raises_value_error(density.compute_density, [event], weight=lambda e: "bad")
    _raises_value_error(density.compute_density, [event], grid_events=[])
    _raises_value_error(
        density.atom_density, [[float("nan"), 0.0, 0.0]],
        origin=(0.0, 0.0, 0.0), shape=(2, 2, 2))
    _raises_value_error(
        density.atom_density, [(0.0, 0.0, 0.0)], origin=(0.0, 0.0),
        shape=(2, 2, 2))
    _raises_value_error(
        density.atom_density, [(0.0, 0.0, 0.0)], origin=(0.0, 0.0, 0.0),
        shape=(2, 2, 0))
    _raises_value_error(density.build_density_fields, "bad")
    _raises_value_error(density.build_density_fields, {3: [event]})
    _raises_value_error(density.build_density_fields, {"rama": "bad"})
    density_field = density.compute_density([event])
    assert isinstance(density_field, field.Field)
    atom_grid = density.atom_density(
        [(0.0, 0.0, 0.0)], origin=(-1.0, -1.0, -1.0),
        shape=(3, 3, 3))
    assert atom_grid.shape == (3, 3, 3) and np.isfinite(atom_grid).all()


def exercise_display_and_local_cc_boundaries():
    concern_map = np.zeros((2, 2, 2), dtype=float)
    _raises_value_error(color_scale.empirical_percentile_field, 1.0)
    _raises_value_error(
        color_scale.empirical_percentile_field, [[1.0], ["bad"]])
    _raises_value_error(color_scale.empirical_percentile_field, np.full((2, 2, 2), np.nan))
    for gate in ("0.05", True, float("nan"), float("inf"), -0.1, 1.1):
        _raises_value_error(
            color_scale.empirical_percentile_field, concern_map,
            concern_gate=gate)
    _raises_value_error(
        color_scale.empirical_percentile_field, concern_map,
        support_mask=np.ones((2, 2, 2)))
    percentile, metadata = color_scale.empirical_percentile_field(concern_map)
    assert percentile.shape == concern_map.shape
    assert metadata["determines_visibility"] is False

    _raises_value_error(local_cc.correlation_radius, "2.0")
    _raises_value_error(local_cc.correlation_radius, True)
    _raises_value_error(local_cc.correlation_radius, float("nan"))
    _raises_value_error(local_cc.sphere_kernel, object(), (4, 4, 4), 2.0)
    _raises_value_error(local_cc.rolling_local_cc, object(), object(), object(), 1.0)

    class Map:
        def __init__(self, data):
            self.data = data

        def as_numpy_array(self):
            return self.data

    good_map = Map(np.ones((4, 4, 4), dtype=float))
    _raises_value_error(
        local_cc.rolling_local_cc, good_map, Map(np.ones((3, 3, 3))), object(), 1.0)
    _raises_value_error(
        local_cc.rolling_local_cc, good_map, good_map, object(), 1.0,
        valid_mask=np.ones((4, 4, 4)))
    _raises_value_error(
        local_cc.model_envelope_mask, object(), (4, 4, 4), [(0.0, 0.0, 0.0)], 1.0)
    _raises_value_error(local_cc.cc_to_concern, np.array([float("inf")]))


def exercise_generation_preflight_boundaries():
    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "model.cif")
        with open(model_path, "w") as handle:
            handle.write("data_model\n")
        existing_file = os.path.join(tmp, "file")
        with open(existing_file, "w") as handle:
            handle.write("occupied")

        calls = []
        old_load = make_concern_maps.load_model
        make_concern_maps.load_model = lambda path: calls.append(path)
        try:
            for kwargs in (
                    {"spacing": True}, {"sigma": float("nan")},
                    {"heavy_atom_clashes": 1}, {"combine": "bogus"},
                    {"norm_p": 0.0}, {"fields_out": []}, {"metrics": ()},
                    {"metrics": ("bogus",)}, {"qscore_json": os.path.join(tmp, "none.json")},
                    {"qscore_json": existing_file},
                    {"qscore_json": model_path, "resolution": "2.0"},
                    ):
                _raises_value_error(
                    make_concern_maps.generate, model_path,
                    os.path.join(tmp, "out"), **kwargs)
            _raises_value_error(
                make_concern_maps.generate, model_path, existing_file)
            _raises_value_error(
                make_concern_maps.generate, model_path,
                os.path.join(tmp, "missing", "out"))
            assert calls == [], "malformed generation reached model loading"
        finally:
            make_concern_maps.load_model = old_load

        _raises_value_error(make_local_cc_map._flex_map, np.zeros((2, 2)))
        _raises_value_error(
            make_local_cc_map._write_like, object(), np.zeros((2, 2, 2)),
            os.path.join(tmp, "x.ccp4"))
        _raises_value_error(
            make_local_cc_map._display_map, object(), np.zeros((2, 2, 2)))
        _raises_value_error(
            make_local_cc_map._display_map, object(), np.zeros((2, 2, 2)),
            target_pixel_size=float("nan"))
        _raises_value_error(
            make_local_cc_map._display_map, object(), np.zeros((2, 2, 2)),
            binary=1)
        _raises_value_error(
            make_local_cc_map._atom_rows, _fake_model(), np.zeros(1))


def exercise_corpus_runner_boundaries():
    with tempfile.TemporaryDirectory() as tmp:
        _raises_value_error(run_corpus.find_models, 3)
        _raises_value_error(run_corpus.find_models,
                            os.path.join(tmp, "missing"))
        _raises_value_error(run_corpus.report, 3)
        _raises_value_error(run_corpus.report,
                            os.path.join(tmp, "missing"))
        _raises_value_error(run_corpus._results_path, tmp, (1, 0))
        _raises_value_error(run_corpus._results_path, tmp, "bad")

        fld = field.Field(np.zeros((2, 2, 2)), (0.0, 0.0, 0.0),
                          1.0, 1.0, 1.0)
        _raises_value_error(run_corpus._sample_field_at, object(),
                            [(0.0, 0.0, 0.0)])
        _raises_value_error(run_corpus._sample_field_at, fld, "bad")
        _raises_value_error(
            run_corpus._sample_field_at, fld,
            [(0.0, 0.0, float("nan"))])
        _raises_value_error(run_corpus.check_model, object(), [], _fake_model())
        _raises_value_error(run_corpus.check_model, {"rama": object()}, [],
                            _fake_model())
        _raises_value_error(run_corpus.check_model, {}, None, _fake_model())
        _raises_value_error(run_corpus.check_model, {}, [], object())

        model_path = os.path.join(tmp, "missing.cif")
        _raises_value_error(
            run_corpus.run_one, 3, tmp, spacing=1.0, sigma=2.0,
            heavy_atom_clashes=True, check=False, hot=0.5)
        _raises_value_error(
            run_corpus.run_one, model_path, tmp, spacing=float("nan"),
            sigma=2.0, heavy_atom_clashes=True, check=False, hot=0.5)
        _raises_value_error(
            run_corpus.run_one, model_path, tmp, spacing=1.0, sigma=2.0,
            heavy_atom_clashes=1, check=False, hot=0.5)
        _raises_value_error(
            run_corpus.run_one, model_path, tmp, spacing=1.0, sigma=2.0,
            heavy_atom_clashes=True, check=0, hot=0.5)
        _raises_value_error(
            run_corpus.run_one, model_path, tmp, spacing=1.0, sigma=2.0,
            heavy_atom_clashes=True, check=False, hot=-0.1)

        out_dir = os.path.join(tmp, "out")
        argv = sys.argv
        sys.argv = ["run_corpus.py", os.path.join(tmp, "missing"), out_dir,
                    "--spacing", "nan"]
        try:
            _raises_system_exit(run_corpus.main)
        finally:
            sys.argv = argv
        assert not os.path.exists(out_dir)


def exercise_calibration_and_consistency_boundaries():
    _raises_value_error(calibration_cuts.check, 1)
    _raises_value_error(calibration_cuts.check, "yes")
    _raises_value_error(
        calibration_cuts.swamping, "/definitely/missing.cif", spacing=0.0)
    _raises_value_error(
        calibration_cuts.swamping, "/definitely/missing.cif", sigma=float("nan"))
    _raises_value_error(check_consistency.check, object())

    calls = []
    old_rama = check_consistency.ve.extract_ramachandran
    check_consistency.ve.extract_ramachandran = lambda *a, **k: calls.append((a, k))
    try:
        _raises_value_error(check_consistency.check, object())
        assert calls == [], "malformed hierarchy reached Ramachandran extraction"
    finally:
        check_consistency.ve.extract_ramachandran = old_rama


def exercise_channel_and_planted_boundaries():
    fld = field.Field(np.zeros((2, 2, 2)), (0.0, 0.0, 0.0),
                      1.0, 1.0, 1.0)
    event = events.Event("rama", 1.0, [(0.0, 0.0, 0.0)])
    _raises_value_error(analyze_channels._on_grid, object(), fld)
    _raises_value_error(analyze_channels._on_grid, fld, object())
    _raises_value_error(analyze_channels._site_peak, object(), event)
    _raises_value_error(analyze_channels._site_peak, fld, object())

    with tempfile.TemporaryDirectory() as tmp:
        model_path = os.path.join(tmp, "model.cif")
        with open(model_path, "w") as handle:
            handle.write("data_model\n")
        calls = []
        old_load = analyze_channels.load_model
        analyze_channels.load_model = lambda path: calls.append(path) or _fake_model()
        try:
            _raises_value_error(analyze_channels.analyze, model_path, sigma=0.0)
            _raises_value_error(analyze_channels.analyze, model_path,
                                spacing=float("nan"))
            assert calls == [], "malformed analysis reached model loading"
        finally:
            analyze_channels.load_model = old_load

        root = os.path.join(tmp, "corpus")
        case = os.path.join(root, "1abc")
        os.makedirs(case)
        with open(os.path.join(case, "baseline.cif"), "w") as handle:
            handle.write("data_model\n")
        with open(os.path.join(case, "sites.json"), "w") as handle:
            json.dump({"sites": "bad"}, handle)
        calls = []
        old_fields = analyze_planted.fields
        analyze_planted.fields = lambda path: calls.append(path)
        try:
            _raises_value_error(analyze_planted.run, root)
            assert calls == [], "malformed sites reached model field work"
        finally:
            analyze_planted.fields = old_fields

    _raises_value_error(analyze_planted.residue_atoms, object())
    _raises_value_error(analyze_planted.fields, 3)
    _raises_value_error(analyze_planted.residue_scores, object(), {})
    _raises_value_error(analyze_planted.residue_scores, {"rama": fld}, object())
    _raises_value_error(
        analyze_planted.affected_keys, "abc", {"A": [("A", "1")]}, 1)
    _raises_value_error(
        analyze_planted.affected_keys, [("A", "1")], object(), 1)
    _raises_value_error(
        analyze_planted.affected_keys, [("A", "1")], {"A": [("A", "1")]}, 0)
    _raises_value_error(analyze_planted._roc_auc_score, [0], [0.5])
    _raises_value_error(analyze_planted._roc_auc_score, [0, 1], [0.5, "bad"])
    _raises_value_error(analyze_planted._roc_auc_score, [1, 1], [0.5, 0.6])
    assert analyze_planted._roc_auc_score([0, 1], [0.2, 0.8]) == 1.0


def exercise_figure_data_boundaries():
    with tempfile.TemporaryDirectory() as tmp:
        for value in (3, "", "x", "../abcd", "ab/cd", "abcde", "abc!"):
            _raises_value_error(figure_data.model_path, value)

        ids_path = os.path.join(tmp, "ids.txt")
        with open(ids_path, "w") as handle:
            handle.write("1abc\n")
        assert figure_data.read_ids(ids_path) == ["1abc"]
        bad_ids = os.path.join(tmp, "bad.txt")
        with open(bad_ids, "w") as handle:
            handle.write("../x\n")
        _raises_value_error(figure_data.read_ids, bad_ids)
        _raises_value_error(figure_data.read_ids, 3)

        fld = field.Field(np.zeros((2, 2, 2)), (0.0, 0.0, 0.0),
                          1.0, 1.0, 1.0)
        _raises_value_error(figure_data.sample_field, object(), [(0.0, 0.0, 0.0)])
        _raises_value_error(figure_data.sample_field, fld, "bad")
        _raises_value_error(figure_data.heavy_mask, object())
        _raises_value_error(figure_data.hot_voxel_xyz, object())
        _raises_value_error(figure_data.hot_voxel_xyz, fld, float("nan"))
        _raises_value_error(figure_data.wait_for_memory, "x", 0)
        _raises_value_error(figure_data.wait_for_memory, 1.0, -1)
        _raises_value_error(figure_data._arm_timeout, -1)
        _raises_value_error(figure_data._random_rotation, object())

        _raises_value_error(figure_data.figure_a, object(), [], np.array([], bool),
                            "rama")
        _raises_value_error(figure_data.figure_a, [], [float("nan")],
                            np.array([True]), "rama")
        _raises_value_error(figure_data.figure_b, object(), [],
                            np.zeros((0, 3)), np.array([], bool), "rama")
        _raises_value_error(figure_data.figure_b, fld, [],
                            np.zeros((1, 3)), np.array([True]), "bogus")
        _raises_value_error(figure_data.figure_c, object(), [], np.zeros((0, 3)),
                            np.array([], bool), 0)
        _raises_value_error(figure_data.figure_c, {"combined": fld}, [],
                            np.zeros((1, 3)), np.array([1]), 0)

        calls = []
        old_wait = figure_data.wait_for_memory
        figure_data.wait_for_memory = lambda *a, **k: calls.append((a, k))
        try:
            _raises_value_error(figure_data.run_one, 3)
            _raises_value_error(figure_data.run_one, "../abcd")
            _raises_value_error(figure_data.run_one, "1abc", spacing=0.0)
            _raises_value_error(figure_data.run_one, "1abc", metrics="rama")
            _raises_value_error(figure_data.run_one, "1abc", metrics=("bogus",))
            _raises_value_error(figure_data.run_one, "1abc", combine="sum")
            _raises_value_error(figure_data.run_one, "1abc", field="x")
            _raises_value_error(figure_data.run_one, "1abc", want_dump=1)
            assert calls == [], "malformed run reached the memory wait"
        finally:
            figure_data.wait_for_memory = old_wait

        _raises_value_error(figure_data._paths, tmp, (1, 0))
        _raises_value_error(figure_data.report, os.path.join(tmp, "missing"))

        out_dir = os.path.join(tmp, "out")
        argv = sys.argv
        sys.argv = ["figure_data.py", ids_path, out_dir,
                    "--output-pixel-size", "nan"]
        try:
            _raises_system_exit(figure_data.main)
        finally:
            sys.argv = argv
        assert not os.path.exists(out_dir)


def exercise_corpus_utility_boundaries():
    key = ("A", 1, "")
    neighbor = ("A", 2, "")
    ca = {key: (0.0, 0.0, 0.0), neighbor: (4.0, 0.0, 0.0)}
    concern_map = {key: 1.0, neighbor: 0.25}
    _raises_value_error(outlier_neighborhood._residue_ca, object())
    for args in (
            (object(), ca, [key], {key}),
            (concern_map, object(), [key], {key}),
            (concern_map, ca, object(), {key}),
            (concern_map, ca, [key], object()),
            (concern_map, ca, [key], {key}, "6"),
            (concern_map, ca, [key], {key}, -1),
            ):
        _raises_value_error(outlier_neighborhood._dist_profile_seqfar, *args)
    _raises_value_error(
        outlier_neighborhood._cross_profile,
        object(), ca, [key], {key})
    _raises_value_error(
        outlier_neighborhood._cross_profile,
        {"rama": concern_map}, ca, [key], {key}, -1)
    _raises_value_error(
        outlier_neighborhood._profiles,
        concern_map, {"A": ["bad"]}, ca, [key], {key})
    seq, dist = outlier_neighborhood._profiles(
        concern_map, {"A": [1, 2]}, ca, [key], {key}, offsets=(0, 1))
    assert seq[1] == (0.25, 1) and dist[0] == (None, 0)

    calls = []
    old_hydrogens = outlier_neighborhood.add_hydrogens
    outlier_neighborhood.add_hydrogens = lambda model: calls.append(model)
    try:
        _raises_value_error(
            outlier_neighborhood._clash_by_residue, object(), ca)
        _raises_value_error(
            outlier_neighborhood._clash_by_residue, _fake_model(), object())
        assert calls == [], "malformed clash inputs reached hydrogen placement"
    finally:
        outlier_neighborhood.add_hydrogens = old_hydrogens
    _raises_value_error(outlier_neighborhood.run_one, 3)
    _raises_value_error(outlier_neighborhood.run_one, "../x")
    _raises_value_error(outlier_neighborhood.run_one, "1abc", seed=True)
    _raises_value_error(outlier_neighborhood.run_one, "1abc", with_clash=1)

    _raises_value_error(channel_survey.model_path, "../x")
    _raises_value_error(channel_survey.residue_key, object())
    bad_residue = events.Event(
        "rama", 1.0, [(0.0, 0.0, 0.0)], meta={"residue": "A1"})
    _raises_value_error(channel_survey.residue_key, bad_residue)
    _raises_value_error(channel_survey.survey_one, 3)
    _raises_value_error(channel_survey.survey_one, "../x")

    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert clustering._nn_mean(points) == 1.0
    _raises_value_error(clustering._nn_mean, "bad")
    _raises_value_error(
        clustering._nn_mean, points, groups=["one"], cross_family=True)
    _raises_value_error(
        clustering._nn_mean, points, groups=["a", "b"], cross_family=1)
    rng = np.random.default_rng(0)
    _raises_value_error(
        clustering._clark_evans, points, ["a", "b"], [], rng)
    _raises_value_error(
        clustering._clark_evans, points, ["a", "b"], points, object())
    _raises_value_error(clustering.run_one, 3)
    _raises_value_error(clustering.run_one, "../x")

    fld = field.Field(np.ones((2, 2, 2)), (0.0, 0.0, 0.0),
                      1.0, 1.0, 1.0)
    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[0, 0, 0] = True
    masked = novel_regions._masked(fld, mask)
    assert masked.data.shape == fld.data.shape and masked.data.sum() == 1.0
    _raises_value_error(novel_regions._masked, object(), mask)
    _raises_value_error(novel_regions._masked, fld, np.ones((2, 2, 2)))
    _raises_value_error(novel_regions.run_one, 3)
    _raises_value_error(novel_regions.run_one, "../x")
    _raises_value_error(novel_regions.run_one, "1abc", concern_hot=float("nan"))
    _raises_value_error(novel_regions.run_one, "1abc", radius=0.0)
    _raises_value_error(novel_regions.run_one, "1abc", seed=True)

    _raises_value_error(coincidence_radius.peak_of_pair, "x", 1.0, 1.0, 1.0)
    _raises_value_error(coincidence_radius.peak_of_pair, 0.5, 0.5, -1.0, 1.0)
    _raises_value_error(coincidence_radius.peak_of_pair, 0.5, 0.5, 1.0, 0.0)
    _raises_value_error(coincidence_radius.peak_of_pair, 0.5, 0.5, 1.0, 1.0, n=2)
    _raises_value_error(coincidence_radius.coincidence_radius, "x", 0.5, 1.0)
    _raises_value_error(coincidence_radius.coincidence_radius, 0.5, 0.5, 0.0)
    _raises_value_error(
        coincidence_radius.coincidence_radius, 0.5, 0.5, 1.0, hot=float("nan"))
    _raises_value_error(
        coincidence_radius.coincidence_radius, 0.5, 0.5, 1.0, hi=0.0)
    _raises_value_error(coincidence_radius.collect, "1abc")
    _raises_value_error(coincidence_radius.collect, ["../x"])
    _raises_value_error(coincidence_radius.collect, [object()])
    assert coincidence_radius.collect([]) == []
    assert coincidence_radius.coincidence_radius(0.5, 0.5, 2.0) > 0.0

    _raises_value_error(draw_sample.sha256_of, 3)
    with tempfile.TemporaryDirectory() as tmp:
        population = os.path.join(tmp, "population.txt")
        with open(population, "w") as handle:
            handle.write("1abc\n2def\n3ghi\n")
        argv = sys.argv
        try:
            sys.argv = ["draw_sample.py", "--population", population,
                        "--n", "-1", "--out", os.path.join(tmp, "sample.txt")]
            _raises_system_exit(draw_sample.main)
            assert not os.path.exists(os.path.join(tmp, "sample.txt"))

            sample = os.path.join(tmp, "sample")
            sys.argv = ["draw_sample.py", "--population", population,
                        "--n", "2", "--seed", "7", "--out", sample]
            draw_sample.main()
            with open(sample) as handle:
                drawn = [line.strip() for line in handle if line.strip()]
            assert len(drawn) == 2
            with open(sample + ".json") as handle:
                meta = json.load(handle)
            assert meta["n"] == 2 and meta["sample"] == sample
        finally:
            sys.argv = argv


def exercise_analysis_utility_boundaries():
    event = events.Event("rama", 0.5, [(0.0, 0.0, 0.0)])
    fld = field.Field(np.ones((2, 2, 2)), (0.0, 0.0, 0.0),
                      1.0, 1.0, 1.0)

    _raises_value_error(accumulation._fields_from, object(), 1.0, 2.0,
                        "family", 1.0, [event])
    _raises_value_error(accumulation._fields_from, [], 0.0, 2.0,
                        "family", 1.0, [event])
    _raises_value_error(accumulation._fields_from, [], 1.0, float("nan"),
                        "family", 1.0, [event])
    _raises_value_error(accumulation._fields_from, [], 1.0, 2.0,
                        "bogus", 1.0, [event])
    _raises_value_error(accumulation._fields_from, [], 1.0, 2.0,
                        "family", True, [event])
    _raises_value_error(accumulation._fields_from, [], 1.0, 2.0,
                        "family", 1.0, object())
    assert accumulation._fields_from([], 1.0, 2.0, "family", 1.0,
                                     [event]) is None
    mask = np.zeros((2, 2, 2), dtype=bool)
    _raises_value_error(
        accumulation._heldout_enrichment, object(), mask, {}, 0)
    _raises_value_error(
        accumulation._heldout_enrichment, fld, np.ones((2, 2, 2)), {}, 0)
    _raises_value_error(
        accumulation._heldout_enrichment, fld, mask, object(), 0)
    _raises_value_error(
        accumulation._heldout_enrichment, fld, mask, {}, True)
    _raises_value_error(
        accumulation._heldout_enrichment, fld, mask,
        {"shared_clash": object(), "clash_model": object()}, 0)
    shared = figure_data.ve.ValidationEvent(
        "clash", 1.0, "overlap", True, atom_indices=(0,))
    _raises_value_error(
        accumulation._heldout_enrichment, fld, mask,
        {"shared_clash": [shared], "clash_model": object()}, 0)
    assert accumulation._heldout_enrichment(fld, mask, {}, 0) is None
    for kwargs in (
            {"pdb_id": 3}, {"pdb_id": "../x"}, {"spacing": 0.0},
            {"sigma": float("nan")}, {"combine": "bogus"}, {"p": 0.0},
            {"seed": True}):
        if "pdb_id" in kwargs:
            _raises_value_error(accumulation.run_one, kwargs.pop("pdb_id"))
        else:
            _raises_value_error(accumulation.run_one, "1abc", **kwargs)

    _raises_value_error(alpha_accumulation.alpha_of, "bad")
    _raises_value_error(alpha_accumulation.alpha_of, "1")
    _raises_value_error(alpha_accumulation.alpha_of, ["1"])
    _raises_value_error(alpha_accumulation.alpha_of, True)
    _raises_value_error(alpha_accumulation.alpha_of, [True])
    _raises_value_error(alpha_accumulation.alpha_of, [1.0 + 0.0j])
    _raises_value_error(alpha_accumulation.alpha_of, [float("nan")])
    _raises_value_error(alpha_accumulation.alpha_of, [1.0], 0.0)
    assert np.allclose(alpha_accumulation.alpha_of([0.0, 1.0], 0.1),
                       [0.0, 1.0 - np.exp(-0.1)])
    _raises_value_error(alpha_accumulation.run_one, 3)
    _raises_value_error(alpha_accumulation.run_one, "../x")
    _raises_value_error(alpha_accumulation.run_one, "1abc", spacing=0.0)
    _raises_value_error(alpha_accumulation.run_one, "1abc", sigma=float("nan"))

    _raises_value_error(packing_bias.run_one, 3)
    _raises_value_error(packing_bias.run_one, "../x")
    _raises_value_error(packing_bias.run_one, "1abc", spacing=0.0)
    _raises_value_error(packing_bias.run_one, "1abc", radius=float("nan"))

    _raises_value_error(subthreshold_value._binary, object(), mask)
    _raises_value_error(subthreshold_value._binary, fld, np.ones((2, 2, 2)))
    binary = subthreshold_value._binary(fld, mask)
    assert binary.data.sum() == 0.0
    _raises_value_error(subthreshold_value.run_one, 3)
    _raises_value_error(subthreshold_value.run_one, "../x")
    _raises_value_error(subthreshold_value.run_one, "1abc", seed=True)
    _raises_value_error(subthreshold_value.run_one, "1abc", spacing=0.0)

    key = ("A", 1, "")
    ca = {key: (0.0, 0.0, 0.0), ("A", 4, ""): (5.0, 0.0, 0.0)}
    conc = {key: 1.0, ("A", 4, ""): 0.6}
    _raises_value_error(subthreshold_visibility._frac_above, object(), [key], 0.5)
    _raises_value_error(subthreshold_visibility._frac_above, conc, object(), 0.5)
    _raises_value_error(subthreshold_visibility._frac_above, conc, [key], float("nan"))
    _raises_value_error(subthreshold_visibility._frac_above, conc, [key], 1.1)
    assert subthreshold_visibility._frac_above(conc, [("A", 4, "")], 0.5) == (1.0, 1)
    _raises_value_error(subthreshold_visibility._near_seq, object(), [key], {key})
    _raises_value_error(subthreshold_visibility._near_seq, ca, object(), {key})
    _raises_value_error(subthreshold_visibility._near_seq, ca, [key], object())
    _raises_value_error(
        subthreshold_visibility._near_space, ca, [key], {key}, "6")
    _raises_value_error(
        subthreshold_visibility._near_space, ca, [key], {key}, -1)
    _raises_value_error(subthreshold_visibility.run_one, 3)
    _raises_value_error(subthreshold_visibility.run_one, "../x")
    _raises_value_error(subthreshold_visibility.run_one, "1abc", seed=True)

    _raises_value_error(synthetic_control.plant, object(), np.random.default_rng(0))
    _raises_value_error(synthetic_control.plant, {}, np.random.default_rng(0))
    _raises_value_error(synthetic_control.plant, ca, object())
    planted, centers = synthetic_control.plant(ca, np.random.default_rng(0))
    assert len(planted) == len(ca) and centers and all(
        planted[c] == 1.0 for c in centers)
    _raises_value_error(synthetic_control.run_one, 3)
    _raises_value_error(synthetic_control.run_one, "../x")
    _raises_value_error(synthetic_control.run_one, "1abc", seed=True)

    with tempfile.TemporaryDirectory() as tmp:
        missing = os.path.join(tmp, "missing")
        for module in (
                accumulation, alpha_accumulation, packing_bias,
                subthreshold_value, subthreshold_visibility):
            _raises_value_error(module.report, missing)
            for shard in ("1/0", "2/2", "x/y", "1/2/3", object()):
                _raises_value_error(module._shard, shard)

        ids = os.path.join(tmp, "ids.txt")
        with open(ids, "w") as handle:
            handle.write("1abc\n")
        argv = sys.argv
        try:
            sys.argv = ["synthetic_control.py", ids, "--n", "-1"]
            _raises_system_exit(synthetic_control.main)
        finally:
            sys.argv = argv


def exercise_repair_and_screening_boundaries():
    _raises_value_error(make_figures.load, 3)
    _raises_value_error(make_figures._quantiles_from_hist,
                        "bad", make_figures.B_EDGES)
    _raises_value_error(make_figures._quantiles_from_hist,
                        [1], make_figures.B_EDGES)
    _raises_value_error(make_figures.figure_a, object())
    _raises_value_error(make_figures.figure_b, object())
    _raises_value_error(make_figures.figure_c, object())
    bad_a = {"id": "1abc", "status": "ok",
             "A": {"rama": {"recall": 1.2, "n_hit": 1,
                            "n_flagged": 1, "n_marked": 1}}}
    _raises_value_error(make_figures.figure_a, [bad_a])
    bad_b = {"id": "1abc", "status": "ok",
             "B": {"rama": {"hist": [1], "max": 0.0}}}
    _raises_value_error(make_figures.figure_b, [bad_b])
    bad_c = {"id": "1abc", "status": "ok", "C": "bad"}
    _raises_value_error(make_figures.figure_c, [bad_c])

    with tempfile.TemporaryDirectory() as tmp:
        _raises_value_error(make_figures.load, os.path.join(tmp, "missing"))
        result = os.path.join(tmp, "results.bad.jsonl")
        with open(result, "w") as handle:
            handle.write("{bad json\n")
        _raises_value_error(make_figures.load, tmp)
        with open(result, "w") as handle:
            handle.write(json.dumps({"id": "1abc", "status": "failed"}) + "\n")
        _raises_value_error(make_figures.load, tmp)
        with open(result, "w") as handle:
            handle.write(json.dumps({"id": "1abc", "status": "ok"}) + "\n")
        assert make_figures.load(tmp)[0]["id"] == "1abc"

        calls = []
        old_load = make_figures.load
        make_figures.load = lambda path: calls.append(path) or []
        argv = sys.argv
        try:
            missing_out = os.path.join(tmp, "missing", "figures.json")
            sys.argv = ["make_figures.py", tmp, "--out", missing_out]
            _raises_system_exit(make_figures.main)
            assert calls == [], "bad output path reached result loading"
            out = os.path.join(tmp, "figures.json")
            sys.argv = ["make_figures.py", tmp, "--out", out]
            make_figures.main()
            assert os.path.exists(out)
        finally:
            make_figures.load = old_load
            sys.argv = argv

    _raises_value_error(lambda: list(salvage_observations.members(3)))
    _raises_value_error(lambda: list(salvage_observations.members("x")))
    argv = sys.argv
    with tempfile.TemporaryDirectory() as tmp:
        bad = os.path.join(tmp, "observations.bad.gz")
        with gzip.open(bad, "wt") as handle:
            handle.write(json.dumps({"metric": "rama"}) + "\n")
        try:
            sys.argv = ["salvage_observations.py", tmp]
            _raises_system_exit(salvage_observations.main)
            with gzip.open(bad, "wt") as handle:
                handle.write(json.dumps({"id": "1abc", "metric": "rama"}) + "\n")
            _raises_system_exit(salvage_observations.main)
            assert not os.path.exists(
                os.path.join(tmp, "observations.salvaged.jsonl.gz"))
        finally:
            sys.argv = argv

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "observations.good.gz")
        observation = {"id": "1abc", "metric": "rama", "chain": "A",
                       "resseq": 10, "icode": "", "value": 2.0,
                       "units": "z", "outlier": True, "n_heavy": 3,
                       "sampled_min": 0.5, "sampled_max": 0.75}
        with gzip.open(src, "wt") as handle:
            handle.write(json.dumps(observation) + "\n")
        try:
            sys.argv = ["salvage_observations.py", tmp]
            salvage_observations.main()
            dst = os.path.join(tmp, "observations.salvaged.jsonl.gz")
            with gzip.open(dst, "rt") as handle:
                assert json.loads(handle.readline())["id"] == "1abc"
        finally:
            sys.argv = argv

    _raises_value_error(screen_population.model_path, 3)
    _raises_value_error(screen_population.model_path, "../x")
    _raises_value_error(screen_population.classify, 3)

    class Pool:
        calls = []
        results = None

        def __init__(self, n):
            Pool.calls.append(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def map(self, fn, ids, chunksize=1):
            if Pool.results is not None:
                return Pool.results
            return [{"id": pdb_id, "ok": True} for pdb_id in ids]

    old_pool = screen_population.Pool
    screen_population.Pool = Pool
    argv = sys.argv
    try:
        with tempfile.TemporaryDirectory() as tmp:
            population = os.path.join(tmp, "ids.txt")
            with open(population, "w") as handle:
                handle.write("1abc\n")
            bad_population = os.path.join(tmp, "bad_ids.txt")
            with open(bad_population, "w") as handle:
                handle.write("../x\n")
            out = os.path.join(tmp, "eligible.txt")
            rejected = os.path.join(tmp, "rejected.jsonl")
            cases = [
                [population, "--limit", "-1", "--out", out,
                 "--rejected", rejected],
                [population, "--procs", "0", "--out", out,
                 "--rejected", rejected],
                [bad_population, "--out", out, "--rejected", rejected],
                [population, "--out", os.path.join(tmp, "missing", "out"),
                 "--rejected", rejected],
                [population, "--out", out,
                 "--rejected", os.path.join(tmp, "missing", "rejected")],
            ]
            for args in cases:
                Pool.calls[:] = []
                sys.argv = ["screen_population.py", "--population"] + args
                _raises_system_exit(screen_population.main)
                assert Pool.calls == []
                assert not os.path.exists(out)
                assert not os.path.exists(rejected)

            Pool.results = [{"id": "1abc", "ok": False}]
            sys.argv = ["screen_population.py", "--population", population,
                        "--out", out, "--rejected", rejected]
            _raises_system_exit(screen_population.main)
            assert not os.path.exists(out) and not os.path.exists(rejected)
            Pool.results = None
            Pool.calls[:] = []

            sys.argv = ["screen_population.py", "--population", population,
                        "--procs", "2", "--out", out,
                        "--rejected", rejected]
            screen_population.main()
            assert Pool.calls == [2]
            with open(out) as handle:
                assert handle.read().strip() == "1abc"
            with open(rejected) as handle:
                assert handle.read() == ""
    finally:
        Pool.results = None
        screen_population.Pool = old_pool
        sys.argv = argv


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise"):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
