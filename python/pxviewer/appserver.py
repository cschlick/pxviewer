"""A tiny static file server for the pxviewer frontend.

Serving the built frontend and the `LiveSession` WebSocket from a single command
avoids the classic trap of pointing a browser straight at the WebSocket port. The
server redirects the root URL to `index.html?ws=<ws_url>`, so opening the printed
http:// address just works — the page's JavaScript connects the WebSocket itself.
"""

from __future__ import annotations

import functools
import http.server
import operator
import os
import socketserver
import threading
import urllib.parse
from pathlib import Path
from typing import Optional, Tuple


def find_frontend_dir() -> Optional[Path]:
    """Locate the frontend directory: bundled inside the installed package first, then
    the sibling ``frontend/`` of an editable source checkout.

    A conda/pip install ships the built frontend at ``pxviewer/frontend/`` (see the
    packaging recipe), so the installed package is self-contained. In a source checkout
    that directory does not exist, and the repo's top-level ``frontend/`` is used instead.
    """
    packaged = Path(__file__).resolve().parent / "frontend"
    if (packaged / "index.html").exists():
        return packaged
    checkout = Path(__file__).resolve().parents[2] / "frontend"
    if (checkout / "index.html").exists():
        return checkout
    return None


def frontend_is_built(frontend_dir: Path) -> bool:
    return (frontend_dir / "build" / "index.js").exists()


def _normalized_frontend_dir(frontend_dir) -> Path:
    try:
        raw = os.fspath(frontend_dir)
    except TypeError as exc:
        raise ValueError(
            f"frontend directory must be a filesystem path, got {frontend_dir!r}") from exc
    if not isinstance(raw, str):
        raise ValueError(
            f"frontend directory must be a text filesystem path, got {frontend_dir!r}")
    if not raw:
        raise ValueError("frontend directory must not be empty")
    if "\0" in raw:
        raise ValueError("frontend directory contains an embedded NUL byte")
    path = Path(raw).expanduser()
    if not path.is_dir():
        raise ValueError(f"frontend directory does not exist: {path}")
    return path


def _validated_ws_url(ws_url: str) -> str:
    if (not isinstance(ws_url, str) or not ws_url
            or any(c.isspace() or ord(c) < 32 for c in ws_url)):
        raise ValueError(f"websocket URL must be text, got {ws_url!r}")
    try:
        parsed = urllib.parse.urlsplit(ws_url)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"websocket URL is malformed: {ws_url!r}") from exc
    if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
        raise ValueError(f"websocket URL must be a ws:// or wss:// URL, got {ws_url!r}")
    if port is not None and not (0 <= port <= 65535):
        raise ValueError(f"websocket URL port is out of range: {ws_url!r}")
    return ws_url


def _validated_endpoint(host: str, port: int) -> tuple:
    if (not isinstance(host, str) or not host.strip() or "\0" in host
            or any(c.isspace() for c in host)):
        raise ValueError(f"host must be a non-empty host name or address, got {host!r}")
    if isinstance(port, bool):
        raise ValueError("port must be an integer, got a bool")
    try:
        port = operator.index(port)
    except TypeError as exc:
        raise ValueError(f"port must be an integer, got {port!r}") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"port must be in [0, 65535], got {port}")
    return host, port


class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, ws_url: str = "", **kwargs):
        self._ws_url = ws_url
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 (name required by base class)
        # Send visitors of the bare root to the viewer page wired to the WS URL.
        if self.path in ("/", "/index.html"):
            self.send_response(302)
            ws = urllib.parse.quote(self._ws_url, safe="")
            self.send_header("Location", f"/index.html?ws={ws}")
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self) -> None:
        # Never cache: the frontend bundle is rebuilt in place during development, and
        # SimpleHTTPRequestHandler's Last-Modified otherwise lets a viewer keep running
        # a stale build/index.js after a rebuild.
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, *args) -> None:  # keep the console focused on the demo
        pass


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve_frontend(
    frontend_dir: Path,
    ws_url: str,
    *,
    host: str = "127.0.0.1",
    port: int = 5173,
) -> Tuple[_Server, int]:
    """Serve ``frontend_dir`` in a background thread. Returns (server, actual_port).

    Falls back to an ephemeral port if the requested one is taken.
    """
    frontend_path = _normalized_frontend_dir(frontend_dir)
    ws_url = _validated_ws_url(ws_url)
    host, port = _validated_endpoint(host, port)
    handler = functools.partial(_Handler, directory=str(frontend_path), ws_url=ws_url)
    try:
        httpd = _Server((host, port), handler)
    except OSError:
        httpd = _Server((host, 0), handler)
    actual_port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, name="pxviewer-http", daemon=True)
    thread.start()
    return httpd, actual_port


def stop_all(*steps) -> None:
    """Run each teardown step, retrying so a repeated Ctrl-C can't abort cleanup.

    Steps must be idempotent (they may run more than once if interrupted).
    """
    if not all(callable(step) for step in steps):
        raise ValueError("teardown steps must be callable")
    while True:
        try:
            for step in steps:
                step()
            return
        except KeyboardInterrupt:
            continue


def stop_frontend(httpd) -> None:
    """Stop a server from `serve_frontend`/`announce_viewer`, ignoring errors."""
    if httpd is None:
        return
    try:
        httpd.shutdown()
    except Exception:
        pass
    try:
        httpd.server_close()
    except Exception:
        pass


def announce_viewer(host: str, ws_url: str, *, http_port: int = 5173, serve: bool = True):
    """Serve the frontend if possible and print how to open the viewer.

    Returns the http server (call ``.shutdown()`` to stop it) or None.
    """
    if not isinstance(serve, bool):
        raise ValueError(f"serve must be a bool, got {serve!r}")
    ws_url = _validated_ws_url(ws_url)
    host, http_port = _validated_endpoint(host, http_port)
    frontend_dir = find_frontend_dir() if serve else None
    if frontend_dir is not None and frontend_is_built(frontend_dir):
        httpd, actual = serve_frontend(frontend_dir, ws_url, host=host, port=http_port)
        print(f"Open the viewer in your browser:  http://{host}:{actual}/", flush=True)
        return httpd

    if serve and frontend_dir is not None:
        print("(frontend found but not built — run `cd frontend && npm run build`)", flush=True)
    print(f"Then point the frontend page at:  ?ws={ws_url}", flush=True)
    return None
