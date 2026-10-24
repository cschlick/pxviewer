"""Boundary checks for the standalone repository tools.

These scripts are development harnesses, not app APIs, but malformed input must still be
honest: it must fail before opening an MCP client, allocating staged maps, rewriting an
environment, or starting a desktop process.
"""

from __future__ import absolute_import, division, print_function

import asyncio
import importlib.util
import struct
import sys
import tempfile
from pathlib import Path

from libtbx.test_utils import raises

from pxviewer.regression.tst_utils import _exercise_selected, have

REPO = Path(__file__).resolve().parents[3]
FIGFUZZ = REPO / "scripts" / "figfuzz"
sys.path.insert(0, str(FIGFUZZ))

import critic                                             # noqa: E402
import mcpio                                              # noqa: E402
import run as figfuzz_run                                 # noqa: E402


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _system_exit(fn, *args):
    with raises(SystemExit):
        fn(*args)


def exercise_figfuzz_client_and_critic_boundaries():
    with raises(ValueError):
        mcpio.McpClient(3)
    with raises(ValueError):
        mcpio.McpClient("not-a-url")
    client = mcpio.McpClient("http://127.0.0.1:8753/mcp")
    with raises(ValueError):
        client.call("")
    with raises(ValueError):
        client.call("status", arguments=[])
    with raises(ValueError):
        client.call("status", arguments={3: "bad"})
    with raises(ValueError):
        client.call("status", arguments={"bad": object()})
    with raises(ValueError):
        client.call("status", timeout=0)

    class Result:
        structuredContent = []
        content = []

    with raises(ValueError):
        mcpio._payload(Result())

    class Image:
        type = "image"
        data = "not base64"

    class ImageResult:
        structuredContent = None
        content = [Image()]

    with raises(ValueError):
        mcpio._payload(ImageResult())

    class Client:
        def __init__(self):
            self.calls = []

        def call(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return {"alive": True}

    bad_client = Client()
    with raises(ValueError):
        critic.evaluate(bad_client, {}, b"png")
    assert bad_client.calls == []
    with raises(ValueError):
        critic.evaluate(bad_client, {"expect": {"nonblank": True}}, 3)
    assert bad_client.calls == []
    with raises(ValueError):
        critic.evaluate(object(), {"expect": {}}, None)
    with raises(ValueError):
        critic._drawn_fraction(3)
    with raises(ValueError):
        critic._drawn_fraction(b"not a png")
    with raises(ValueError):
        critic.judge_prompt({"task": "draw"}, None, None, [3], "")
    with raises(ValueError):
        critic.judge_prompt({"task": "draw"}, 3, None, [], "")
    with raises(ValueError):
        critic.parse_verdict(3)


def exercise_figfuzz_runner_boundaries():
    spec = {"id": "af-test", "title": "boundary", "task": "probe",
            "stage": [], "expect": {}, "fetch": False, "anchor": None}
    assert figfuzz_run._validated_spec(spec)["id"] == "af-test"
    for bad in ({"id": "../bad", "title": "t", "task": "x", "stage": [],
                 "expect": {}, "fetch": False},
                {"id": "bad", "title": "t", "task": "x", "stage": {},
                 "expect": {}, "fetch": False},
                {"id": "bad", "title": "t", "task": "x", "stage": [],
                 "expect": [], "fetch": False},
                {"id": "bad", "title": "t", "task": "x", "stage": [],
                 "expect": {"unknown": True}, "fetch": False}):
        with raises(ValueError):
            figfuzz_run._validated_spec(bad)

    with tempfile.TemporaryDirectory() as tmp:
        rundir = Path(tmp) / "run"
        rundir.mkdir()
        with raises(ValueError):
            figfuzz_run._stage_files(
                rundir, [{"kind": "blob", "path": "../evil.mrc",
                          "shape": (4, 4, 4)}])
        assert not (Path(tmp) / "evil.mrc").exists()
        with raises(ValueError):
            figfuzz_run._stage_files(
                rundir, [{"kind": "blob", "path": "map.mrc",
                          "shape": (-1, 4, 4)}])
        assert not (rundir / "map.mrc").exists()
        figfuzz_run._stage_files(
            rundir, [{"kind": "blob", "path": "map.mrc",
                      "shape": (4, 4, 4), "seed": 1}])
        assert (rundir / "map.mrc").is_file()

        bad_run = Path(tmp) / "bad-run"
        run_args = type("Args", (), {
            "app_timeout": 1.0,
            "maker_timeout": 1.0,
            "judge_timeout": 1.0,
            "permission_mode": "dangerous",
            "no_judge": True})()
        with raises(ValueError):
            figfuzz_run.run_spec(spec, bad_run, 70000, ["agent"],
                                 args=run_args)
        assert not bad_run.exists()

        bad_source = Path(tmp) / "bad.pdb"
        bad_source.write_text("not a PDB\n")
        bad_stage_spec = dict(spec)
        bad_stage_spec["stage"] = [{
            "kind": "multiconf", "path": "multiconf.pdb",
            "from": str(bad_source)}]
        with raises(ValueError):
            figfuzz_run.run_spec(bad_stage_spec, bad_run, 28760,
                                 ["agent"], args=run_args)
        assert not bad_run.exists()

    calls = []
    old_generate = figfuzz_run.specmod.generate
    figfuzz_run.specmod.generate = lambda *args: calls.append(args) or []
    argv = sys.argv
    try:
        for args in (["--count", "0"], ["--count", "-1"],
                     ["--count", "1", "--base-port", "70000"],
                     ["--count", "1", "--app-timeout", "0"],
                     ["--count", "1", "--permission-mode", "bogus"],
                     ["--count", "1", "--only", ""]):
            sys.argv = ["figfuzz-run"] + args
            _system_exit(figfuzz_run.main)
        assert calls == []
    finally:
        figfuzz_run.specmod.generate = old_generate
        sys.argv = argv


def exercise_prefix_and_figure_driver_boundaries():
    prefix = _module("prefix_fixup", REPO / "packaging" / "windows" / "prefix_fixup.py")
    _system_exit(prefix.main, [])
    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp)
        _system_exit(prefix.main, ["", str(env), "--write-list"])
        _system_exit(prefix.main, ["old", str(env), "--write-list"])
        _system_exit(prefix.main, ["/", str(env), "--write-list"])
        assert not (env / prefix.LIST_NAME).exists()
        _system_exit(prefix.main, ["/old", str(env / "missing"), "--write-list"])
        with raises(ValueError):
            prefix._scan(str(env), [])
        (env / "inside.txt").write_text("/old value")
        (env / prefix.LIST_NAME).write_text("../outside.txt\n")
        _system_exit(prefix.main, ["/old", str(env)])
        assert not (env.parent / "outside.txt").exists()

    regen = _module("regen_figure", REPO / "paper" / "regen_figure.py")
    calls = []
    old_make_app = regen.make_app
    regen.make_app = lambda: calls.append("app") or object()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            with raises(ValueError):
                regen.capture(str(Path(tmp) / "missing.pxview.json"),
                              str(Path(tmp) / "out.png"))
            assert calls == []
            view = Path(tmp) / "view.pxview.json"
            view.write_text("not json")
            with raises(ValueError):
                regen.capture(str(view), str(Path(tmp) / "out.png"))
            assert calls == []
            view.write_text("{}")
            with raises(ValueError):
                regen.capture(str(view), str(Path(tmp) / "missing" / "out.png"))
            assert calls == []
            with raises(ValueError):
                regen.capture(str(view), str(Path(tmp) / "out.png"), settle_s=-1)
            assert calls == []
            with raises(ValueError):
                regen._png_bytes(b"not a png")
            with raises(ValueError):
                regen._composite(object(), 3)
            _system_exit(regen.main, [str(view), "out.png", "--bogus"])
    finally:
        regen.make_app = old_make_app

    dev_snap = _module("dev_snap", REPO / "scripts" / "dev_snap.py")
    with raises(ValueError):
        dev_snap._png("not png")
    with tempfile.TemporaryDirectory() as tmp:
        _system_exit(dev_snap.main, [str(Path(tmp) / "missing.pdb")])
        model = Path(tmp) / "model.pdb"
        model.write_text("ATOM\n")
        _system_exit(dev_snap.main,
                     [str(model), "", str(Path(tmp) / "missing" / "snap.png")])
        _system_exit(dev_snap.main, [str(model), "", "snap.png", "--bogus"])


def exercise_visual_harness_boundaries():
    if not have("PySide6.QtWebEngineWidgets", "websockets", "PIL"):
        print("SKIP: visual harness dependencies unavailable")
        return
    from pxviewer.regression.visual import harness

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        old_out = harness.OUT_DIR
        harness.OUT_DIR = out
        try:
            class Grab:
                def save(self, path):
                    Path(path).write_bytes(b"png")
                    return True

            class Widget:
                def grab(self):
                    return Grab()

            assert harness.shot(Widget(), "ok") == str(out / "ok.png")
            with raises(ValueError):
                harness.shot(Widget(), "../escaped")
            assert not (Path(tmp) / "escaped.png").exists()
            with raises(ValueError):
                harness._png(b"not png")
            not_dir = Path(tmp) / "file"
            not_dir.write_text("file")
            with raises(ValueError):
                harness._output_dir(not_dir)
            with raises(ValueError):
                harness.pump(until=3, timeout=0)
            with raises(ValueError):
                harness.pump(timeout=0, interval=0)
            with raises(ValueError):
                harness.settle(-1)

            class Session:
                def screenshot(self, timeout=None):
                    return b"png"

            class App:
                def _control_session(self):
                    return Session()

            with raises(ValueError):
                harness._call_session(App(), 3, 1)
            with raises(ValueError):
                harness._call_session(App(), "missing", 1)
            with raises(ValueError):
                harness._call_session(App(), "screenshot", 0)
            with raises(ValueError):
                harness.run_js(App(), 3)
            with raises(ValueError):
                harness.img_diff(3, out / "ok.png", 8)
            with raises(ValueError):
                harness.img_diff(out / "ok.png", out / "ok.png", -1)
        finally:
            harness.OUT_DIR = old_out


def exercise_validation_figure_boundaries():
    if not have("PySide6.QtWebEngineWidgets", "websockets", "PIL"):
        print("SKIP: validation figure dependencies unavailable")
        return
    fig = _module("fig_validation", REPO / "paper" / "fig_validation.py")
    from pxviewer.live import PROBE_CLASHES
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        old_out = fig.OUT
        fig.OUT = out
        try:
            with raises(ValueError):
                fig.shot(object(), "../escaped")
            assert not (Path(tmp) / "escaped.png").exists()
            with raises(ValueError):
                fig._png(b"not png")
            for value in (3, {"probe_dots": 3},
                          {"probe_dots": {PROBE_CLASHES: 3}},
                          {"probe_dots": {PROBE_CLASHES: [
                              ((0, 0, 0), (1, "x", 0), (0, 0, 0))]}}):
                with raises(ValueError):
                    fig.clash_center(value)
            with raises(ValueError):
                fig.markups(object(), "rotamers")
            with raises(ValueError):
                fig.wait_jobs(object(), timeout=0)
            with raises(ValueError):
                fig.compose({"overview": Path(tmp) / "missing.png"})
            bad = Path(tmp) / "bad.png"
            bad.write_text("not an image")
            shots = {name: bad for name in fig.PANEL_NAMES}
            with raises(ValueError):
                fig.compose(shots)
            _system_exit(fig.main, ["--bogus"])
            assert out.is_dir() and not (out / "report.txt").exists()
        finally:
            fig.OUT = old_out


def exercise_license_generator_boundaries():
    gen = _module("gen_licenses", REPO / "scripts" /
                  "gen_third_party_licenses.py")
    with raises(ValueError):
        gen.classify(3)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old_prefix, old_out = gen.PREFIX, gen.OUT_DIR
        old_text = gen.TEXT_DIR
        gen.PREFIX = root / "env"
        gen.OUT_DIR = root / "out"
        gen.TEXT_DIR = gen.OUT_DIR / "licenses"
        try:
            gen.OUT_DIR.mkdir(parents=True)
            gen.TEXT_DIR.mkdir()
            keep = gen.TEXT_DIR / "keep.txt"
            keep.write_text("old")
            for names in ("x", ["../evil"], [3], ["ok\0name"]):
                with raises(ValueError):
                    gen.collect_license_texts(names)
                assert keep.read_text() == "old"
            with raises(ValueError):
                gen.conda_packages(root / "missing")

            (gen.PREFIX / "conda-meta").mkdir(parents=True)
            (gen.PREFIX / "conda-meta" / "bad.json").write_text("[]")
            with raises(ValueError):
                gen.conda_packages(gen.PREFIX)
            (gen.PREFIX / "conda-meta" / "bad.json").write_text(
                '{"name":"ok","version":"1","license":"MIT","channel":"conda-forge"}')
            assert gen.conda_packages(gen.PREFIX)["ok"]["license"] == "MIT"

            (gen.PREFIX / "share" / "licenses" / "ok").mkdir(parents=True)
            (gen.PREFIX / "share" / "licenses" / "ok" / "LICENSE").write_text(
                "license")
            found = gen.collect_license_texts(["ok"])
            assert found == {"ok": ["LICENSE"]}
            assert (gen.TEXT_DIR / "ok" / "LICENSE").read_text() == "license"
            _system_exit(gen.main, ["--bogus"])
        finally:
            gen.PREFIX, gen.OUT_DIR, gen.TEXT_DIR = old_prefix, old_out, old_text


def exercise_live_harness_boundaries():
    from pxviewer.regression import live_harness

    assert live_harness.sites(2) == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    for value in (False, -1, 0, "4", 1.5):
        with raises(ValueError):
            live_harness.sites(value)
    for value in (False, -1, 0, "4", 1.5):
        with raises(ValueError):
            with live_harness.session(value):
                pass

    class Live:
        host = "localhost"
        port = 0

    assert live_harness.url_for(Live()) == "ws://localhost:0"
    for host, port in ((None, 0), ("", 0), ("bad host", 0), ("a/b", 0),
                       ("localhost", -1), ("localhost", 65536),
                       ("localhost", False)):
        live = Live()
        live.host, live.port = host, port
        with raises(ValueError):
            live_harness.url_for(live)

    class WS:
        def __init__(self, messages=()):
            self.messages = list(messages)
            self.calls = 0

        async def recv(self):
            self.calls += 1
            return self.messages.pop(0)

    async def checks():
        ws = WS(["{}"])
        with raises(ValueError):
            await live_harness.next_text(ws, timeout=-1)
        assert ws.calls == 0
        with raises(ValueError):
            await live_harness.next_text(ws, type=3)
        assert ws.calls == 0
        with raises(ValueError):
            await live_harness.next_text(WS(["not-json"]))
        with raises(ValueError):
            await live_harness.next_text(WS(["[]"]))
        assert await live_harness.next_text(
            WS([b"binary", '{"type":"x","value":3}']), "x") == {
                "type": "x", "value": 3}
        with raises(ValueError):
            await live_harness.next_binary(WS([b"1"]))
        payload = struct.pack("<I", live_harness.TAG_FRAME)
        assert await live_harness.next_binary(
            WS(["text", payload]), tag=live_harness.TAG_FRAME) == payload
        with raises(ValueError):
            await live_harness.eventually(3)
        assert await live_harness.eventually(lambda: True, timeout=0)
    asyncio.run(checks())

    assert live_harness.frame_coords(
        struct.pack("<II", 1, 0) + struct.pack("<fff", 1, 2, 3)
    ).tolist() == [[1.0, 2.0, 3.0]]
    for payload in ("bad", b"123", struct.pack("<II", 1, 0) + b"123"):
        with raises(ValueError):
            live_harness.frame_coords(payload)
    delta = struct.pack("<III", 5, 0, 1) + struct.pack("<I", 2) + \
        struct.pack("<fff", 4, 5, 6)
    indices, coords = live_harness.delta_frame(delta)
    assert indices.tolist() == [2] and coords.tolist() == [[4.0, 5.0, 6.0]]
    with raises(ValueError):
        live_harness.delta_frame(delta[:-1])
    assert live_harness.decode_index_set({"runs": [[1, 2], [4, 4]]}) == [1, 2, 4]
    assert live_harness.decode_index_set({"list": [0, 3]}) == [0, 3]
    for atoms in ("x", {}, {"runs": [], "list": []}, {"runs": [[2, 1]]},
                  {"list": [-1]}, {"list": "12"}):
        with raises(ValueError):
            live_harness.decode_index_set(atoms)
    with raises(ValueError):
        live_harness.run_client(3)
    with raises(ValueError):
        live_harness.run_client(lambda: 3)

    async def scenario():
        return 7
    assert live_harness.run_client(scenario) == 7


def exercise_gui_invariant_boundaries():
    from pxviewer.regression import gui_invariants

    with raises(AssertionError):
        gui_invariants.assert_viewer_consistent(object(), check_windows=False)
    with raises(ValueError):
        gui_invariants.assert_viewer_consistent(object(), check_windows="no")
    assert not gui_invariants._well_formed_clip((0.2, "bad"))
    assert gui_invariants._well_formed_clip((0.0, 1.0))
    if have("PySide6.QtWidgets"):
        with raises(AssertionError):
            gui_invariants.stray_windows(None)


def exercise_dev_fixture_boundaries():
    fixtures = _module("make_dev_fixtures", REPO / "python" / "scripts" /
                       "make_dev_fixtures.py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "out"
        old_out, old_sample = fixtures.OUT, fixtures.sample_structure_path
        old_model = fixtures._model
        try:
            fixtures.OUT = Path(tmp) / "file"
            fixtures.OUT.write_text("x")
            with raises(ValueError):
                fixtures.main([])
            fixtures.OUT = Path("relative-fixtures")
            with raises(ValueError):
                fixtures.main([])
            fixtures.OUT = root
            fixtures.sample_structure_path = lambda: None
            with raises(SystemExit):
                fixtures.main([])
            assert not root.exists()
            _system_exit(fixtures.main, ["--bogus"])
            assert not root.exists()

            sample = Path(tmp) / "sample.pdb"
            sample.write_text("MODEL\n")
            class Manager:
                def write_map(self, path):
                    Path(path).write_bytes(b"map")
            fixtures.sample_structure_path = lambda: sample
            fixtures._model = lambda _sample: Manager()
            fixtures.main([])
            assert (root / "sample.pdb").read_text() == "MODEL\n"
            assert (root / "sample_map.mrc").read_bytes() == b"map"
        finally:
            fixtures.OUT = old_out
            fixtures.sample_structure_path = old_sample
            fixtures._model = old_model


def exercise_zn_site_boundaries():
    import numpy as np

    zn = _module("make_zn_site", REPO / "scripts" / "make_zn_site.py")
    for value in (np.zeros(3), [1, 2], "x", [0, 0, np.nan]):
        with raises(ValueError):
            zn._unit(value)
    rotation = zn._rotation([1, 0, 0], [-1, 0, 0])
    assert np.allclose(rotation @ np.array([1.0, 0.0, 0.0]),
                       [-1.0, 0.0, 0.0], atol=1e-7)
    coord = {"CE1": np.zeros(3), "CD2": np.array([1.0, 0.0, 0.0]),
             "NE2": np.array([0.0, 0.0, 1.0])}
    for row in ("bad", ([], np.zeros((0, 3)), coord),
                    (["N"], np.zeros((2, 3)), coord),
                    (["N"], np.zeros((1, 3)), {})):
        with raises(ValueError):
            zn._histidine_schema(row)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with raises(ValueError):
            zn._real_histidine(root / "missing")
        with raises(ValueError):
            zn.build(out_path=root / "missing" / "zn.pdb", data_dir=root)
        assert not (root / "missing").exists()
        _system_exit(zn.main, ["--bogus"])

        old_histidine = zn._real_histidine
        old_model = zn.cctbx_io.model_from_sites
        try:
            zn._real_histidine = lambda _root: (
                ["N"], np.array([[0.0, 0.0, 0.0]]),
                {"N": np.zeros(3), "CE1": np.array([0.0, 1.0, 0.0]),
                 "CD2": np.array([1.0, 0.0, 0.0]),
                 "NE2": np.array([0.0, 0.0, 1.0])})
            class Model:
                def model_as_pdb(self):
                    return "MODEL\n"
            zn.cctbx_io.model_from_sites = lambda *args, **kwargs: Model()
            out = root / "zn.pdb"
            zn.build(out_path=out, data_dir=root)
            assert out.read_text() == "MODEL\n"
        finally:
            zn._real_histidine = old_histidine
            zn.cctbx_io.model_from_sites = old_model


def exercise_benchmark_boundaries():
    bench = _module("bench_live_maps", REPO / "python" / "scripts" /
                    "bench_live_maps.py")
    for fn, reps in ((3, 1), (lambda: None, 0), (lambda: None, False),
                     (lambda: None, "6")):
        with raises(ValueError):
            bench._time(fn, reps)

    class Model:
        def get_xray_structure(self):
            raise AssertionError("malformed arguments must fail first")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with raises(ValueError):
            bench._synthetic_mtz(object(), 2.0, root / "data.mtz")
        for d_min in (0, -1, "2"):
            with raises(ValueError):
                bench._synthetic_mtz(Model(), d_min, root / "data.mtz")
        with raises(ValueError):
            bench._synthetic_mtz(Model(), 2.0, root / "missing" / "data.mtz")
        with raises(ValueError):
            bench._synthetic_mtz(Model(), 2.0, root)
        assert not (root / "data.mtz").exists()
        _system_exit(bench.main, ["--bogus"])


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
