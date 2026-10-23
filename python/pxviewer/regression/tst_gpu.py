"""The WebGL-backend chooser.

The QtWebEngine half cannot be exercised headlessly, but the decision logic can, and it
is what actually governs behavior: mode precedence, leaving hand-set flags alone,
remembering a verdict across launches, and the one-shot restart that must not loop.

Everything here is real -- real environment variables, a real cache file under a real
temporary ``XDG_CACHE_HOME``. The single exception is ``os.execv``, which is passed in as
``restart`` because it does not return: a test that let it fire would be replaced by the
process it launched, and would never reach its assertions.
"""

from __future__ import absolute_import, division, print_function

import contextlib
import os
import sys

from libtbx.test_utils import raises

from pxviewer import gpu
from pxviewer.regression.tst_utils import _exercise_selected, tmp_dir

#: Everything the chooser reads. Cleared per exercise so one cannot leak into the next --
#: the module decides from the environment, so a stale variable is a wrong answer.
GPU_ENV = ("QTWEBENGINE_CHROMIUM_FLAGS", "QTWEBENGINE_DISABLE_SANDBOX",
           "PXVIEWER_GPU", "_PXVIEWER_GL_RETRIED", "_PXVIEWER_SANDBOX_RETRIED",
           "XDG_CACHE_HOME", "DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM",
           "LIBGL_ALWAYS_SOFTWARE", "CONDA_PREFIX")


def quiet(*args):
    """A log sink: these functions narrate to the user, which is not under test."""


@contextlib.contextmanager
def clean_environment():
    """A cleared environment and a throwaway cache directory, restored afterwards.

    The cache is a real file in a real directory rather than a stubbed reader, so the
    round trip through ``_remember`` and ``_cached_verdict`` -- including the machine
    signature that keys it -- is part of what these exercises cover.
    """
    saved = dict((name, os.environ.get(name)) for name in GPU_ENV)
    for name in GPU_ENV:
        os.environ.pop(name, None)
    try:
        with tmp_dir() as cache:
            os.environ["XDG_CACHE_HOME"] = cache
            gpu._STATE["autofix"] = False
            gpu._STATE["sandbox_autofix"] = False
            yield cache
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        gpu._STATE["autofix"] = False
        gpu._STATE["sandbox_autofix"] = False


def flags():
    return os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS")


class Recording_restart(object):
    """Stands in for ``os.execv``, which would replace this process."""

    def __init__(self):
        self.calls = []

    def __call__(self, path, argv):
        self.calls.append((path, argv))


# -- choosing a mode ----------------------------------------------------------


def exercise_resolve_mode_precedence():
    """An explicit choice beats the environment, which beats the default."""
    with clean_environment():
        assert gpu.resolve_mode("software") == "software"
        os.environ["PXVIEWER_GPU"] = "hardware"
        assert gpu.resolve_mode(None) == "hardware"
        assert gpu.resolve_mode("software") == "software"      # explicit still wins
        del os.environ["PXVIEWER_GPU"]
        assert gpu.resolve_mode(None) == "auto"


def exercise_resolve_mode_rejects_garbage():
    with clean_environment():
        with raises(ValueError):
            gpu.resolve_mode("turbo")


def exercise_custom_flags_are_left_alone():
    """A hand-set QTWEBENGINE_CHROMIUM_FLAGS means the user has taken the wheel."""
    with clean_environment():
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--my-own-flags"

        assert gpu.configure("auto", log=quiet) == "custom"
        assert flags() == "--my-own-flags"                     # not appended to, not replaced
        assert not gpu.autofix_enabled()                       # and no second-guessing later


def exercise_software_mode_sets_the_flags():
    with clean_environment():
        assert gpu.configure("software", log=quiet) == "software"
        assert flags() == f"{gpu.SOFTWARE_FLAGS} {gpu.KEEP_AWAKE_FLAGS}"
        assert not gpu.autofix_enabled()                       # the decision is final


def exercise_hardware_mode_sets_nothing_and_does_not_arm():
    """The debugging path: trust the GPU and show its raw errors if it fails.
    Only the first-party keep-awake flags are written — the GPU is untouched."""
    with clean_environment():
        assert gpu.configure("hardware", log=quiet) == "hardware"
        assert flags() == gpu.KEEP_AWAKE_FLAGS
        assert not gpu.autofix_enabled()


def exercise_auto_without_a_cached_verdict_arms_the_check():
    """The optimistic default: start on hardware, and verify once the page has loaded."""
    with clean_environment():
        assert gpu.configure("auto", log=quiet) == "hardware"
        assert flags() == gpu.KEEP_AWAKE_FLAGS
        assert gpu.autofix_enabled()


def exercise_our_own_flags_on_reexec_are_not_custom():
    """A restarted child inherits the flags its parent wrote — they must read as
    ours, not as a user's custom choice, or the software fallback would re-exec
    and never apply its own flags."""
    with clean_environment():
        # Inherited keep-awake flags plus a software mode request: still ours.
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = gpu.KEEP_AWAKE_FLAGS
        os.environ["PXVIEWER_GPU"] = "software"
        assert gpu.configure(None, log=quiet) == "software"
        assert flags() == f"{gpu.SOFTWARE_FLAGS} {gpu.KEEP_AWAKE_FLAGS}"

        # Inherited software+keep-awake flags: recognized, recomposed identically.
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = f"{gpu.SOFTWARE_FLAGS} {gpu.KEEP_AWAKE_FLAGS}"
        del os.environ["PXVIEWER_GPU"]
        assert gpu.configure("hardware", log=quiet) == "hardware"
        assert flags() == f"{gpu.SOFTWARE_FLAGS} {gpu.KEEP_AWAKE_FLAGS}"


def exercise_auto_does_not_arm_after_a_retry():
    """The sentinel the re-exec sets. Without it the child would arm the check again,
    fail it again, and restart forever."""
    with clean_environment():
        os.environ["_PXVIEWER_GL_RETRIED"] = "1"
        assert gpu.configure("auto", log=quiet) == "hardware"
        assert not gpu.autofix_enabled()


# -- remembering the verdict --------------------------------------------------


def exercise_marking_hardware_ok_is_remembered_across_launches():
    """A success is written to the cache, so neither the check nor a probe runs again."""
    with clean_environment():
        gpu.configure("auto", log=quiet)
        assert gpu.autofix_enabled()

        gpu.mark_hardware_ok()
        assert not gpu.autofix_enabled()

        # A fresh configure trusts the remembered verdict: no check, no GPU flags
        # (the first-party keep-awake flags always apply).
        assert gpu.configure("auto", log=quiet) == "hardware"
        assert not gpu.autofix_enabled()
        assert flags() == gpu.KEEP_AWAKE_FLAGS


def exercise_marking_hardware_ok_does_nothing_when_not_armed():
    """Only an armed check has an outcome to record. Writing one from a forced hardware
    run would remember a verdict that was never tested."""
    with clean_environment() as cache:
        gpu.configure("hardware", log=quiet)
        gpu.mark_hardware_ok()
        assert not os.path.exists(os.path.join(cache, "pxviewer", "gpu.json"))


def exercise_missing_webgl_remembers_software_and_restarts():
    """The fallback in full: remember the verdict, mark the child so it cannot loop,
    force software for the relaunch, and re-exec."""
    with clean_environment():
        restart = Recording_restart()
        gpu.configure("auto", log=quiet)
        gpu.on_webgl_missing(log=quiet, restart=restart)

        assert len(restart.calls) == 1
        path, argv = restart.calls[0]
        assert path == sys.executable
        assert argv and argv[0] == sys.executable

        assert os.environ["_PXVIEWER_GL_RETRIED"] == "1"       # the child cannot loop
        assert os.environ["PXVIEWER_GPU"] == "software"        # and starts on software

        # And the verdict outlives the process: the *next* launch goes straight there.
        del os.environ["PXVIEWER_GPU"]
        del os.environ["_PXVIEWER_GL_RETRIED"]
        assert gpu.configure("auto", log=quiet) == "software"
        assert flags() == f"{gpu.SOFTWARE_FLAGS} {gpu.KEEP_AWAKE_FLAGS}"


def exercise_missing_webgl_is_a_noop_when_not_armed():
    """A forced hardware run reports its own errors; it must not restart behind them."""
    with clean_environment():
        restart = Recording_restart()
        gpu.configure("hardware", log=quiet)
        gpu.on_webgl_missing(log=quiet, restart=restart)
        assert restart.calls == []


def exercise_the_restart_happens_at_most_once_per_process():
    """``on_webgl_missing`` disarms before it re-execs, so a second call is inert even if
    the viewport reports the failure twice."""
    with clean_environment():
        restart = Recording_restart()
        gpu.configure("auto", log=quiet)
        gpu.on_webgl_missing(log=quiet, restart=restart)
        gpu.on_webgl_missing(log=quiet, restart=restart)
        assert len(restart.calls) == 1


def exercise_a_cache_from_another_machine_is_ignored():
    """The verdict is keyed to a GPU signature, so a cache directory carried to a
    different machine -- an NFS home, a copied image -- is not trusted."""
    import json

    with clean_environment() as cache:
        gpu.configure("auto", log=quiet)
        gpu.mark_hardware_ok()

        path = os.path.join(cache, "pxviewer", "gpu.json")
        data = json.loads(open(path).read())
        assert data["verdict"] == "hardware"
        data["signature"] = "not-this-machine"
        open(path, "w").write(json.dumps(data))

        # Unrecognized: fall back to arming the check rather than trusting it.
        assert gpu.configure("auto", log=quiet) == "hardware"
        assert gpu.autofix_enabled()


def exercise_a_cache_from_an_older_version_is_ignored():
    """``_CACHE_VERSION`` is bumped when SOFTWARE_FLAGS changes, which invalidates every
    remembered verdict -- the flags that were tested are no longer the flags that run."""
    import json

    with clean_environment() as cache:
        gpu.configure("auto", log=quiet)
        gpu.mark_hardware_ok()

        path = os.path.join(cache, "pxviewer", "gpu.json")
        data = json.loads(open(path).read())
        data["version"] = "0"
        open(path, "w").write(json.dumps(data))

        assert gpu.configure("auto", log=quiet) == "hardware"
        assert gpu.autofix_enabled()


def exercise_an_unreadable_cache_is_not_fatal():
    """Remembering is best-effort: garbage in the file must not stop the app starting."""
    with clean_environment() as cache:
        directory = os.path.join(cache, "pxviewer")
        os.makedirs(directory)
        open(os.path.join(directory, "gpu.json"), "w").write("{not json")

        assert gpu.configure("auto", log=quiet) == "hardware"
        assert gpu.autofix_enabled()


# -- the renderer-that-never-spawns path --------------------------------------
#
# A renderer the Chromium sandbox refuses to create never delivers loadFinished, so
# none of the WebGL logic above can see it. The viewport watches for a stalled load
# instead, and on_renderer_unavailable applies the same remember-and-restart shape.


def exercise_auto_arms_the_sandbox_watch():
    """Until a page finishes loading, a dead renderer is indistinguishable from a slow
    one -- so the watch is armed on every start that has not already settled it."""
    with clean_environment():
        gpu.configure("auto", log=quiet)
        assert gpu.sandbox_autofix_enabled()
        gpu.mark_sandbox_ok()                      # a load finished; renderer exists
        assert not gpu.sandbox_autofix_enabled()


def exercise_dead_renderer_disables_sandbox_and_restarts():
    """Same shape as the WebGL fallback: remember, mark the child, set the escape
    hatch, re-exec -- and the next launch disables the sandbox up front."""
    with clean_environment():
        restart = Recording_restart()
        gpu.configure("auto", log=quiet)
        gpu.on_renderer_unavailable(log=quiet, restart=restart)

        assert len(restart.calls) == 1
        path, argv = restart.calls[0]
        assert path == sys.executable

        assert os.environ["QTWEBENGINE_DISABLE_SANDBOX"] == "1"
        assert os.environ["_PXVIEWER_SANDBOX_RETRIED"] == "1"   # the child cannot loop

        # Remembered: the next launch sets it before WebEngine init, no watch needed.
        del os.environ["QTWEBENGINE_DISABLE_SANDBOX"]
        del os.environ["_PXVIEWER_SANDBOX_RETRIED"]
        gpu.configure("auto", log=quiet)
        assert os.environ["QTWEBENGINE_DISABLE_SANDBOX"] == "1"
        assert not gpu.sandbox_autofix_enabled()


def exercise_dead_renderer_restart_happens_at_most_once():
    with clean_environment():
        restart = Recording_restart()
        gpu.configure("auto", log=quiet)
        gpu.on_renderer_unavailable(log=quiet, restart=restart)
        gpu.on_renderer_unavailable(log=quiet, restart=restart)
        assert len(restart.calls) == 1


def exercise_sandbox_watch_stays_off_after_its_own_retry():
    """The re-exec'd child must not arm the watch again — if the renderer still cannot
    start without the sandbox, restarting again would loop forever."""
    with clean_environment():
        os.environ["_PXVIEWER_SANDBOX_RETRIED"] = "1"
        gpu.configure("auto", log=quiet)
        assert not gpu.sandbox_autofix_enabled()


def exercise_user_disabled_sandbox_is_left_alone():
    """QTWEBENGINE_DISABLE_SANDBOX set by hand: nothing to fix, nothing to watch."""
    with clean_environment():
        os.environ["QTWEBENGINE_DISABLE_SANDBOX"] = "1"
        gpu.configure("auto", log=quiet)
        assert not gpu.sandbox_autofix_enabled()


def exercise_sandbox_verdict_survives_a_later_gpu_verdict():
    """The cache merges: a hardware verdict written after a sandbox failure must not
    drop the sandbox verdict, or the next launch loses the fix that let it run."""
    import json

    with clean_environment() as cache:
        restart = Recording_restart()
        gpu.configure("auto", log=quiet)
        gpu.on_renderer_unavailable(log=quiet, restart=restart)
        del os.environ["QTWEBENGINE_DISABLE_SANDBOX"]
        del os.environ["_PXVIEWER_SANDBOX_RETRIED"]

        gpu.configure("auto", log=quiet)
        gpu.mark_sandbox_ok()
        gpu._STATE["autofix"] = True               # the relaunched child still probes
        gpu.mark_hardware_ok()

        data = json.loads(open(os.path.join(cache, "pxviewer", "gpu.json")).read())
        assert data["verdict"] == "hardware"
        assert data["disable_sandbox"] is True

        # And the merged record drives the next start: no flags, but sandbox off.
        del os.environ["QTWEBENGINE_DISABLE_SANDBOX"]
        gpu.configure("auto", log=quiet)
        assert os.environ["QTWEBENGINE_DISABLE_SANDBOX"] == "1"
        assert flags() == gpu.KEEP_AWAKE_FLAGS     # hardware verdict trusted too


# -- display provisioning -----------------------------------------------------

class _FakeProc(object):
    """A Popen stand-in: alive until killed, so readiness polling can proceed."""
    def poll(self):
        return None

    def kill(self):
        pass

    def terminate(self):
        pass


def _spawn_that_claims_ready(calls):
    """A spawn that immediately 'creates' the X socket the wait loop looks for."""
    def spawn(argv):
        n = argv[1].lstrip(":")
        d = "/tmp/.X11-unix"
        if not os.path.isdir(d):
            os.mkdir(d)
        sock = os.path.join(d, "X%s" % n)
        open(sock, "w").close()
        calls.append((argv, sock))
        return _FakeProc()
    return spawn


def _linux_platform():
    """Pretend to be Linux: sys.platform is just a string, and assigning it is
    narrower than teaching ensure_display a parameter for one word."""
    saved = sys.platform
    sys.platform = "linux"
    return saved


def exercise_ensure_display_needs_nothing_when_a_display_exists():
    """DISPLAY/WAYLAND_DISPLAY set means a display exists — nothing to do."""
    with clean_environment():
        os.environ["DISPLAY"] = ":0"
        assert gpu.ensure_display(log=quiet) is True


def exercise_ensure_display_respects_an_explicit_platform():
    """A set QT_QPA_PLATFORM is the caller driving — even offscreen."""
    with clean_environment():
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        assert gpu.ensure_display(log=quiet) is True


def exercise_ensure_display_fails_loudly_without_xvfb():
    """Headless with no Xvfb to spawn: False, and the log says how to get one."""
    with clean_environment():
        saved = _linux_platform()
        try:
            msgs = []
            assert gpu.ensure_display(log=msgs.append, find_xvfb=lambda: None) is False
            assert any("xvfb" in m.lower() for m in msgs)
            assert "DISPLAY" not in os.environ
        finally:
            sys.platform = saved


def exercise_ensure_display_spawns_xvfb_when_headless():
    """No display + Xvfb present: spawn it, point DISPLAY at it, and pin the
    software-WebGL/sandbox defaults so configure() never exec-restarts — which
    would kill a stdio MCP handshake mid-flight."""
    with clean_environment():
        saved = _linux_platform()
        calls = []
        try:
            assert gpu.ensure_display(
                log=quiet, find_xvfb=lambda: "/sbin/Xvfb",
                spawn=_spawn_that_claims_ready(calls)) is True
            display = os.environ["DISPLAY"]
            assert display.startswith(":")
            assert calls and calls[0][0][1] == display
            assert os.environ["PXVIEWER_GPU"] == "software"
            assert os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1"
            assert os.environ["QTWEBENGINE_DISABLE_SANDBOX"] == "1"
            # the next call sees the display it just made — a no-op
            assert gpu.ensure_display(log=quiet, find_xvfb=lambda: None) is True
        finally:
            sys.platform = saved
            for _argv, sock in calls:
                os.unlink(sock)


def exercise_ensure_display_env_defaults_do_not_clobber_user_choice():
    """setdefault, not assignment: an explicit environment always wins."""
    with clean_environment():
        saved = _linux_platform()
        calls = []
        try:
            os.environ["PXVIEWER_GPU"] = "hardware"
            assert gpu.ensure_display(
                log=quiet, find_xvfb=lambda: "/sbin/Xvfb",
                spawn=_spawn_that_claims_ready(calls)) is True
            assert os.environ["PXVIEWER_GPU"] == "hardware"
        finally:
            sys.platform = saved
            for _argv, sock in calls:
                os.unlink(sock)


def exercise_process_hook_boundaries_are_transactional():
    """Bad modes/callbacks must not write Chromium flags, disarm retries, write
    the cache, or spawn Xvfb first."""
    with clean_environment() as cache:
        for mode in (3, True, "", "turbo"):
            with raises(ValueError):
                gpu.resolve_mode(mode)

        with raises(ValueError):
            gpu.configure(3, log=quiet)
        assert flags() is None
        assert not gpu.autofix_enabled()

        restart = Recording_restart()
        gpu._STATE["autofix"] = True
        with raises(ValueError):
            gpu.on_webgl_missing(log=3, restart=restart)
        assert gpu._STATE["autofix"]
        assert restart.calls == []
        assert not os.path.exists(os.path.join(cache, "pxviewer", "gpu.json"))

        gpu._STATE["sandbox_autofix"] = True
        with raises(ValueError):
            gpu.on_renderer_unavailable(log=quiet, restart=3)
        assert gpu._STATE["sandbox_autofix"]
        assert "QTWEBENGINE_DISABLE_SANDBOX" not in os.environ

        saved = _linux_platform()
        calls = []
        try:
            for timeout in ("3", True, -1, float("nan"), "x"):
                with raises(ValueError):
                    gpu.ensure_display(
                        log=quiet, find_xvfb=lambda: "/sbin/Xvfb",
                        spawn=_spawn_that_claims_ready(calls),
                        ready_timeout=timeout)
            assert calls == []
        finally:
            sys.platform = saved
            for _argv, sock in calls:
                os.unlink(sock)


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
