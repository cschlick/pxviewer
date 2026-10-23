"""The optional headless-Chromium viewport.

Playwright may be absent on a cctbx-only host; the boundary is still real because the
constructor validates before it imports or launches anything.
"""

from __future__ import absolute_import, division, print_function

import queue
import sys
import threading

from libtbx.test_utils import raises

from pxviewer.browser import BrowserViewport, try_browser_viewport
from pxviewer.regression.tst_utils import _exercise_selected


def exercise_constructor_and_load_validate_before_browser_work():
    for kwargs in (
            {"width": True}, {"width": 0}, {"width": 1.5},
            {"height": 0}, {"timeout": True}, {"timeout": "1"},
            {"timeout": 0}, {"timeout": float("nan")}):
        with raises(ValueError):
            BrowserViewport(**kwargs)

    viewport = BrowserViewport.__new__(BrowserViewport)
    viewport._dead = threading.Event()
    viewport._jobs = queue.Queue()
    for url in (None, True, "", " javascript:alert(1)", "javascript:alert(1)",
                "ws://localhost/", "http://", "http://localhost:99999/",
                "file://remote/tmp/x"):
        with raises(ValueError):
            viewport.load(url)
    assert viewport._jobs.empty()

    viewport.load("http://127.0.0.1:8000/index.html?ws=ws%3A%2F%2F127.0.0.1%3A1")
    assert viewport._jobs.get_nowait().startswith("http://")
    viewport.load("file:///tmp/index.html")
    assert viewport._jobs.get_nowait().startswith("file://")
    viewport.load("about:blank")
    assert viewport._jobs.get_nowait() == "about:blank"

    viewport._dead.set()
    with raises(ValueError):
        viewport.load(None)


def exercise_try_helper_does_not_swallow_caller_errors():
    with raises(ValueError):
        try_browser_viewport(width=0)
    with raises(TypeError):
        try_browser_viewport(bogus=1)


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
