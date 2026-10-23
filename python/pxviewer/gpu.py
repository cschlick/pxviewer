"""Pick a working WebGL backend for the QtWebEngine viewport, gracefully.

The viewport is Chromium (QtWebEngine), which needs a WebGL context to draw. On many
VMs the only GPU is a virtual adapter whose WebGL Chromium blocklists, so the context
fails — and it fails *late*, in Chromium's render process, as an unrecoverable error;
the flags that fix it must be set before ``QApplication`` starts. So the choice has to
be made up front, before we know whether it will work.

The strategy:

  - :func:`configure` runs before ``QApplication`` and decides the backend from an
    explicit choice (``--gpu`` / ``PXVIEWER_GPU``), a remembered verdict, or — by
    default — optimistically starts on hardware with an auto-fix armed.
  - Once the page has loaded, the app asks the *real* viewport whether it got a WebGL
    context (:func:`autofix_enabled` gates the check). If not, :func:`on_webgl_missing`
    remembers the verdict and re-execs the process once with the software flags, so the
    second start renders on SwiftShader (Chromium's CPU WebGL). :func:`mark_hardware_ok`
    remembers a success, so neither the check nor a probe runs next time.
  - A renderer that cannot *spawn* at all — the Chromium sandbox refuses on some
    Linux kernels (seen on aarch64) — fails one layer below the probe: no renderer,
    no page, no ``loadFinished``, no check. So the viewport additionally watches for
    a load that never completes, and :func:`on_renderer_unavailable` re-execs once
    with ``QTWEBENGINE_DISABLE_SANDBOX`` set, remembering that verdict too.

The upshot: it just works — hardware where hardware works, software (slower, but
universal) where it doesn't — with one restart the first time on a bad GPU and none
after. A hand-set ``QTWEBENGINE_CHROMIUM_FLAGS`` is always left alone.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = [
    "SOFTWARE_FLAGS", "KEEP_AWAKE_FLAGS", "configure", "autofix_enabled",
    "on_webgl_missing", "mark_hardware_ok", "webgl_probe_js",
    "sandbox_autofix_enabled", "mark_sandbox_ok", "on_renderer_unavailable",
    "ensure_display",
]

#: Chromium flags that route WebGL to the bundled SwiftShader (pure CPU), bypassing the
#: GPU and its blocklist entirely. This exact combination is what renders on VMs whose
#: virtual GPU has WebGL blocklisted.
SOFTWARE_FLAGS = ("--enable-unsafe-swiftshader --disable-gpu --ignore-gpu-blocklist "
                  "--use-gl=angle --use-angle=swiftshader")

#: Chromium flags that keep the page's renderer running while the window is occluded
#: or minimized. The viewport is a first-party desktop surface that also answers
#: wire-driven commands (live bridge, MCP screenshots) — not a browser tab whose
#: frames may pause with visibility. An occluded window suspends rAF, and every
#: screenshot waits on a rendered frame, so a parked window read as a dead page.
KEEP_AWAKE_FLAGS = ("--disable-backgrounding-occluded-windows "
                    "--disable-renderer-backgrounding")

#: JS returning whether a WebGL context can be created in the page — the real check,
#: run in the actual viewport once it has loaded.
webgl_probe_js = (
    "(function(){try{var c=document.createElement('canvas');"
    "return !!(c.getContext('webgl2')||c.getContext('webgl'));}"
    "catch(e){return false;}})()"
)

_MODES = ("auto", "hardware", "software")
_RETRY_ENV = "_PXVIEWER_GL_RETRIED"   # sentinel: set on the re-exec, so we never loop
_CACHE_VERSION = "1"                   # bump if SOFTWARE_FLAGS changes, to invalidate

#: Qt reads this before WebEngine init and skips the Chromium sandbox — the escape
#: hatch for kernels where the sandbox keeps the render process from spawning.
_SANDBOX_ENV = "QTWEBENGINE_DISABLE_SANDBOX"
_SANDBOX_RETRY_ENV = "_PXVIEWER_SANDBOX_RETRIED"  # like _RETRY_ENV, for that path

#: The flag values this module itself writes — recognized as ours on re-exec so a
#: restarted child does not misread its own inherited environment as user-chosen.
_OWN_FLAG_SETS = (
    KEEP_AWAKE_FLAGS,
    SOFTWARE_FLAGS,
    f"{SOFTWARE_FLAGS} {KEEP_AWAKE_FLAGS}",
)

# Module state, set by configure(): whether the app should check WebGL after load and
# fall back. False once a decision is final (custom flags, forced mode, cached verdict).
_STATE = {"autofix": False, "sandbox_autofix": False}


def _callable(value, label: str):
    if not callable(value):
        raise ValueError(f"{label} must be callable, got {value!r}")
    return value


def _positive_timeout(value, label: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive number, got {value!r}") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    return seconds


def resolve_mode(mode: Optional[str]) -> str:
    """The effective mode: explicit argument, else ``PXVIEWER_GPU``, else ``auto``."""
    if mode is not None and not isinstance(mode, str):
        raise ValueError(f"gpu mode must be one of {_MODES}, got {mode!r}")
    supplied = os.environ.get("PXVIEWER_GPU") if mode is None else mode
    if supplied is None or (mode is None and not supplied):
        return "auto"
    chosen = supplied.strip().lower()
    if chosen not in _MODES:
        raise ValueError(f"gpu mode must be one of {_MODES}, not {chosen!r}")
    return chosen


def configure(mode: Optional[str] = None, *, log: Callable[[str], None] = print) -> str:
    """Decide the WebEngine backend before ``QApplication`` starts.

    Returns what was chosen — ``"hardware"``, ``"software"``, or ``"custom"`` (the user
    set ``QTWEBENGINE_CHROMIUM_FLAGS`` themselves). Sets the software flags when falling
    back, and arms the post-load check when the outcome is not yet known.
    """
    chosen = resolve_mode(mode)
    log = _callable(log, "GPU log callback")
    _STATE["autofix"] = False
    _STATE["sandbox_autofix"] = False

    # Only *foreign* flags mean the user took the wheel. Our own composed sets
    # (a re-exec sees what the parent wrote) must not trigger the custom branch,
    # or the software fallback would restart and never apply its own flags.
    existing = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    if existing and existing not in _OWN_FLAG_SETS:
        return "custom"  # the user has taken the wheel; do not second-guess them

    # Keep the renderer awake under occlusion; a later software fallback adds its
    # own flags on top (see _enable_software). An inherited set stays verbatim.
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = existing or KEEP_AWAKE_FLAGS

    # The sandbox is an axis separate from the GL backend, and its failure is
    # invisible to the WebGL probe — a render process that never spawns never
    # delivers loadFinished. Same handling: disable once, restart, remember.
    if os.environ.get(_SANDBOX_ENV):
        pass  # already off — by the user's hand, or by our own re-exec
    elif _cached_disable_sandbox():
        _disable_sandbox()
        log("pxviewer: running QtWebEngine with its sandbox disabled — the render "
            "process could not start inside it on this machine last time.")
    else:
        _STATE["sandbox_autofix"] = os.environ.get(_SANDBOX_RETRY_ENV) is None

    if chosen == "software":
        _enable_software()
        log("pxviewer: using software WebGL (SwiftShader), as requested.")
        return "software"
    if chosen == "hardware":
        # Trust the GPU and show its raw errors if it fails — the debugging path.
        return "hardware"

    # auto: trust a remembered verdict, else start on hardware with the check armed.
    remembered = _cached_verdict()
    if remembered == "software":
        _enable_software()
        log("pxviewer: using software WebGL (SwiftShader) — this machine had no usable "
            "hardware WebGL last time. Override with PXVIEWER_GPU=hardware.")
        return "software"
    if remembered == "hardware":
        return "hardware"
    _STATE["autofix"] = os.environ.get(_RETRY_ENV) is None
    return "hardware"


def autofix_enabled() -> bool:
    """Whether the app should verify WebGL after load (only when the outcome is unknown
    and we have not already retried)."""
    return _STATE["autofix"]


def mark_hardware_ok() -> None:
    """The viewport got a WebGL context: remember it, so no check runs next time."""
    if not _STATE["autofix"]:
        return
    _STATE["autofix"] = False
    _remember(verdict="hardware")


def on_webgl_missing(
    *,
    log: Callable[[str], None] = print,
    restart: Optional[Callable[[str, list], None]] = None,
) -> None:
    """The viewport could not get WebGL: remember it and restart on software rendering.

    Re-execs the same command with the software flags set (via ``PXVIEWER_GPU`` and a
    sentinel so the restart cannot loop). Called at most once per process.

    ``restart`` is the boundary, injectable for the same reason ``log`` is: it does not
    return, so a test that could not substitute it would have to fork to observe what was
    decided before it fired.
    """
    log = _callable(log, "GPU log callback")
    restart = _restart if restart is None else _callable(restart, "GPU restart callback")
    if not _STATE["autofix"]:
        return
    _STATE["autofix"] = False
    _remember(verdict="software")
    log("pxviewer: the GPU could not provide WebGL (common on VMs) — restarting with "
        "software rendering (SwiftShader). Slower, but it works anywhere.")
    log("          Remembered for next time. To see the raw GPU errors instead, run "
        "with PXVIEWER_GPU=hardware.")
    sys.stdout.flush()
    os.environ[_RETRY_ENV] = "1"
    os.environ["PXVIEWER_GPU"] = "software"
    restart(sys.executable, _relaunch_argv())


def sandbox_autofix_enabled() -> bool:
    """Whether the app should watch for a renderer that never comes up (auto mode,
    sandbox not already handled, not already retried)."""
    return _STATE["sandbox_autofix"]


def mark_sandbox_ok() -> None:
    """A page load finished, so a render process is running inside the sandbox:
    stop watching for one that never spawns. Unlike the WebGL verdict this is not
    remembered — 'the sandbox works' is the default the cache falls back to."""
    _STATE["sandbox_autofix"] = False


def on_renderer_unavailable(
    *,
    log: Callable[[str], None] = print,
    restart: Optional[Callable[[str, list], None]] = None,
) -> None:
    """The render process never came up or died abnormally: drop the Chromium
    sandbox, remember it, and restart — once, guarded by the same sentinel idea as
    :func:`on_webgl_missing`. The viewport stays usable WebGL-wise either way; this
    only trades process isolation the app never relied on (it serves local content
    to itself) for a renderer that exists."""
    log = _callable(log, "GPU log callback")
    restart = _restart if restart is None else _callable(restart, "GPU restart callback")
    if not _STATE["sandbox_autofix"]:
        return
    _STATE["sandbox_autofix"] = False
    _remember(disable_sandbox=True)
    log("pxviewer: the viewport's render process could not start — the Chromium "
        "sandbox fails to spawn it on some Linux kernels (seen on aarch64). "
        "Restarting with the sandbox disabled.")
    log("          Remembered for next time.")
    sys.stdout.flush()
    os.environ[_SANDBOX_RETRY_ENV] = "1"
    _disable_sandbox()
    restart(sys.executable, _relaunch_argv())


# -- display provisioning ------------------------------------------------------

_XVFB_SCREEN = ("-screen", "0", "1600x1200x24")


def ensure_display(
    *,
    log: Callable[[str], None] = print,
    find_xvfb: Optional[Callable[[], Optional[str]]] = None,
    spawn: Optional[Callable[[list], Any]] = None,
    ready_timeout: float = 5.0,
) -> bool:
    """Provide a display when the platform needs one and none exists: spawn Xvfb
    on the first free display number and point ``DISPLAY`` at it, so
    ``python -m pxviewer mcp``/``desktop`` just work on a headless Linux box.

    Returns True when a display is available afterwards (native windowing, an
    existing ``DISPLAY``/``WAYLAND_DISPLAY``, an explicit ``QT_QPA_PLATFORM``
    choice, or a spawned Xvfb that came up), False when headless and no Xvfb
    could be found — the caller proceeds so Qt's own error also shows.

    A headless spawn also defaults the process to software WebGL
    (``PXVIEWER_GPU``, ``LIBGL_ALWAYS_SOFTWARE``) and off the Chromium sandbox
    (``QTWEBENGINE_DISABLE_SANDBOX``, which cannot spawn renderers inside
    containers — the app never relied on that isolation; it serves only its own
    loopback content). Every default is a setdefault: an explicit environment
    always wins.
    """
    log = _callable(log, "display log callback")
    find_xvfb = (_find_xvfb if find_xvfb is None else
                 _callable(find_xvfb, "Xvfb finder"))
    spawn = _spawn if spawn is None else _callable(spawn, "Xvfb spawn callback")
    ready_timeout = _positive_timeout(ready_timeout, "Xvfb readiness timeout")

    if sys.platform in ("darwin", "win32"):
        return True
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return True
    if os.environ.get("QT_QPA_PLATFORM"):  # an explicit platform choice wins
        return True

    xvfb = find_xvfb()
    if xvfb is None:
        log("pxviewer: no display (DISPLAY unset) and no Xvfb found — this run "
            "cannot show or render a viewport.")
        log("          install it:  sudo apt install xvfb")
        log("          or conda:    conda install -n pxviewer -c conda-forge "
            "xorg-x11-server-xvfb-cos7-x86_64")
        return False
    try:
        xvfb = os.fspath(xvfb)
    except TypeError as exc:
        raise ValueError(f"Xvfb finder must return a filesystem path or None, got {xvfb!r}") from exc
    if not isinstance(xvfb, str) or not xvfb or "\0" in xvfb:
        raise ValueError(f"Xvfb finder must return a filesystem path or None, got {xvfb!r}")

    for n in range(99, 200):
        if not Path(f"/tmp/.X{n}-lock").exists() \
                and not Path(f"/tmp/.X11-unix/X{n}").exists():
            break
    else:
        log("pxviewer: no free X display number in :99–:199")
        return False

    proc = spawn([xvfb, f":{n}", "-nolisten", "tcp", *_XVFB_SCREEN])
    if not callable(getattr(proc, "poll", None)):
        raise ValueError("Xvfb spawn callback must return a process-like object")
    sock = Path(f"/tmp/.X11-unix/X{n}")
    deadline = time.time() + ready_timeout
    while time.time() < deadline and proc.poll() is None:
        if sock.exists():
            break
        time.sleep(0.05)
    if not sock.exists():
        rc = proc.poll()
        if rc is None:
            proc.kill()
        why = f"exited with code {rc}" if rc is not None else \
            f"did not create its socket within {ready_timeout:.0f}s"
        log(f"pxviewer: Xvfb on :{n} failed — {why}")
        return False

    atexit.register(lambda p=proc: p.poll() is None and p.terminate())

    os.environ["DISPLAY"] = f":{n}"
    os.environ.setdefault("PXVIEWER_GPU", "software")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    os.environ.setdefault(_SANDBOX_ENV, "1")
    log(f"pxviewer: headless — spawned Xvfb on :{n} (software WebGL, "
        "Chromium sandbox off).")
    return True


def _find_xvfb() -> Optional[str]:
    """The Xvfb binary: on PATH, or inside the active conda env (the CDT package
    lands under the env's sysroot rather than ``bin/``)."""
    import glob
    import shutil

    found = shutil.which("Xvfb")
    if found:
        return found
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        return None
    for pat in ("bin/Xvfb", "*/sysroot/*/bin/Xvfb", "*/sysroot/usr/bin/Xvfb"):
        for hit in sorted(glob.glob(os.path.join(prefix, pat))):
            if os.access(hit, os.X_OK):
                return hit
    return None


def _spawn(argv: list):
    # Xvfb is silent when healthy; its errors go to stderr — inherit it so a
    # failed spawn reports the real reason instead of dying quietly.
    return subprocess.Popen(argv, stdout=subprocess.DEVNULL)


# -- internals ---------------------------------------------------------------

def _enable_software() -> None:
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = f"{SOFTWARE_FLAGS} {KEEP_AWAKE_FLAGS}"


def _disable_sandbox() -> None:
    os.environ[_SANDBOX_ENV] = "1"


def _restart(executable: str, argv: list) -> None:
    """Replace this process with ``argv``: :func:`os.execv`, made to mean that on Windows.

    Windows has no exec. Its ``os.execv`` starts a new process and exits this one with
    status 0, so whoever launched the app sees a clean exit at once while the restarted
    app runs detached -- a test or script that started pxviewer reads success for a run
    that has not happened. Run the restart as a child instead and leave with its status.
    """
    if sys.platform != "win32":
        os.execv(executable, argv)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(subprocess.call([executable, *argv[1:]]))


def _relaunch_argv() -> list:
    """Reconstruct the command that started us, for :func:`_restart`."""
    if os.path.basename(sys.argv[0]) == "__main__.py":  # `python -m pxviewer …`
        return [sys.executable, "-m", "pxviewer", *sys.argv[1:]]
    return [sys.executable, *sys.argv]


def _signature() -> str:
    """A cheap, stable fingerprint of this machine's GPU, to key the remembered verdict.

    The GPU as the OS enumerates it — no GL init needed — plus OS/arch. If it cannot be
    read (non-Linux, no lspci) it falls back to OS/arch, which is fine: WebGL almost
    always works there, so the verdict is remembered as hardware after one success.
    """
    parts = [platform.system(), platform.machine()]
    try:
        out = subprocess.run(["lspci"], capture_output=True, text=True, timeout=3).stdout
        parts += sorted(line for line in out.splitlines()
                        if re.search(r"VGA|3D controller|Display controller", line, re.I))
    except Exception:  # pragma: no cover - lspci absent / not Linux
        pass
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def _cache_file() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "pxviewer" / "gpu.json"


def _cached() -> Optional[dict]:
    """The remembered record for this machine, or None (absent, unreadable, or
    keyed to a different GPU/OS signature)."""
    try:
        data = json.loads(_cache_file().read_text())
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("version") == _CACHE_VERSION and data.get("signature") == _signature():
        return data
    return None


def _cached_verdict() -> Optional[str]:
    """The remembered ``"hardware"``/``"software"`` verdict for this machine, or None."""
    data = _cached()
    if data and data.get("verdict") in ("hardware", "software"):
        return data["verdict"]
    return None


def _cached_disable_sandbox() -> bool:
    """Whether this machine's renderer could not spawn inside the sandbox last time."""
    data = _cached()
    return bool(data and data.get("disable_sandbox"))


def _remember(**fields) -> None:
    """Merge ``fields`` into the cached record. Merging — not overwriting — so a later
    WebGL verdict does not drop a remembered sandbox failure, or vice versa."""
    try:
        path = _cache_file()
        try:
            data = json.loads(path.read_text())
        except Exception:
            data = {}
        data.update(fields)
        data["version"] = _CACHE_VERSION
        data["signature"] = _signature()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    except Exception:  # pragma: no cover - cache is best-effort
        pass
