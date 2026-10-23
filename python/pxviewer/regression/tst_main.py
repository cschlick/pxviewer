"""CLI dispatch boundaries.

The commands that do real work are probed with recording stand-ins: a bad argument
must be rejected before a session, server or output directory exists.
"""

from __future__ import absolute_import, division, print_function

import contextlib
import os
import sys

from libtbx.test_utils import raises

from pxviewer import __main__ as cli
from pxviewer.regression.tst_utils import _exercise_selected, tmp_dir


@contextlib.contextmanager
def argv(*args):
    saved = sys.argv
    sys.argv = ["pxviewer", *args]
    try:
        yield
    finally:
        sys.argv = saved


@contextlib.contextmanager
def replaced(name, value):
    saved = getattr(cli, name)
    setattr(cli, name, value)
    try:
        yield
    finally:
        setattr(cli, name, saved)


def exercise_serve_demo_numbers_validate_before_a_session():
    calls = []

    class FakeSession:
        @classmethod
        def from_sites(cls, sites):
            calls.append(sites)
            return cls()

    with replaced("LiveSession", FakeSession):
        for args in (
                ("serve-demo", "--atoms", "0"),
                ("serve-demo", "--atoms", "-2"),
                ("serve-demo", "--fps", "nan"),
                ("serve-demo", "--fps", "0"),
                ("serve-demo", "--host", ""),
                ("serve-demo", "--port", "-1"),
                ("serve-demo", "--http-port", "65536")):
            with argv(*args):
                with raises(ValueError):
                    cli.main()
    assert calls == []


def exercise_output_paths_validate_before_work():
    calls = []
    with tmp_dir() as directory:
        output = os.path.join(directory, "scene.mvsj")
        with replaced("create_example_view", lambda url: calls.append(url) or "{}"):
            with argv("create-example-view", "--output", directory):
                with raises(ValueError):
                    cli.main()
        assert calls == []

        mrc = os.path.join(directory, "map.mrc")
        with replaced("create_volume_view_from_data",
                      lambda *a, **k: calls.append((a, k)) or "{}"):
            with argv("create-volume-view", "--output-mrc", mrc,
                      "--output-mvsj", directory):
                with raises(ValueError):
                    cli.main()
        assert calls == []

        target = os.path.join(directory, "not-made")
        for args in (
                ("volume-demo", "not-a-demo", "--output-dir", target),
                ("volume-demo", "gaussian", "--shape", "4", "4", "0",
                 "--output-dir", target),
                ("volume-demo", "gaussian", "--voxel-size", "nan",
                 "--output-dir", target)):
            with argv(*args):
                with raises((SystemExit, ValueError)):
                    cli.main()
            assert not os.path.exists(target)


def exercise_model_endpoint_validates_before_file_loading():
    calls = []

    class FakeSession:
        @classmethod
        def from_model_file(cls, path):
            calls.append(path)
            return cls()

    with replaced("LiveSession", FakeSession):
        with argv("model", "missing.pdb", "--host", ""):
            with raises(ValueError):
                cli.main()
    assert calls == []


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
