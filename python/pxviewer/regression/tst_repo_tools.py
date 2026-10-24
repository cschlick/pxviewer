"""Boundary checks for the standalone repository tools.

These scripts are development harnesses, not app APIs, but malformed input must still be
honest: it must fail before opening an MCP client, allocating staged maps, rewriting an
environment, or starting a desktop process.
"""

from __future__ import absolute_import, division, print_function

import importlib.util
import sys
import tempfile
from pathlib import Path

from libtbx.test_utils import raises

from pxviewer.regression.tst_utils import _exercise_selected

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


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
