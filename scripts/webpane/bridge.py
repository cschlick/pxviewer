"""Browser pane spike: Jupyter-wire WS bridge to pxviewer's live kernel.

Serves pane.html plus the two endpoints @jupyterlab/services needs:
  GET  /api/kernels           -> the one live kernel (the app's IPython kernel)
  WS   /api/kernels/<id>/channels -> Jupyter wire protocol relayed over ZMQ

Usage: python bridge.py <connection_file> [port]
"""
import json, sys, threading, time
import tornado.ioloop, tornado.web, tornado.websocket
from jupyter_client import BlockingKernelClient
from pathlib import Path

CLIENT = None          # BlockingKernelClient
KID = "kernel"         # single kernel id
REPLAY = []            # recent iopub comm traffic, replayed to new sockets
IPCAP = []             # last N iopub messages, for kernel_exec correlation
OPEN = set()           # live websocket handlers, broadcast targets
LOOP = None            # main IOLoop, for thread-safe ws writes

class Kernels(tornado.web.RequestHandler):
    def get(self):
        self.write(json.dumps([{"id": KID, "name": "python3",
                                "last_activity": None, "execution_state": "idle",
                                "connections": 1}]))

class Channels(tornado.websocket.WebSocketHandler):
    def check_origin(self, origin):
        return True
    def open(self, kid):
        OPEN.add(self)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        for ch, getter in (("shell", CLIENT.get_shell_msg),
                           ("stdin", CLIENT.get_stdin_msg)):
            threading.Thread(target=self._relay, args=(ch, getter),
                             daemon=True).start()
        # Late connections never saw the comm_open that made the widgets —
        # replay the buffered iopub comm traffic so the pane populates.
        for cached in list(REPLAY):
            with self._lock:
                self.write_message(cached)
    def _relay(self, channel, getter):
        while not self._stop.is_set():
            try:
                msg = getter(timeout=1)
            except Exception:
                continue
            try:
                out = {"channel": channel, "header": msg["header"],
                       "parent_header": msg.get("parent_header") or {},
                       "metadata": msg.get("metadata") or {},
                       "content": msg.get("content") or {},
                       "buffers": [b.decode("latin1") if isinstance(b, (bytes, bytearray))
                                   else b for b in msg.get("buffers") or []]}
                raw = json.dumps(out, default=str)
                if channel == "iopub":
                    IPCAP.append(out)
                    del IPCAP[:-2000]
                if channel == "iopub" and                         out["header"].get("msg_type") in (
                            "comm_open", "comm_msg", "comm_close"):
                    REPLAY.append(raw)
                    del REPLAY[:-500]
                with self._lock:
                    self.write_message(raw)
            except Exception:
                continue
    def on_message(self, raw):
        try:
            m = json.loads(raw)
        except ValueError:
            return
        ch = m.get("channel", "shell")
        sock = CLIENT.shell_channel.socket if ch != "stdin" \
            else CLIENT.stdin_channel.socket
        CLIENT.session.send(
            sock, m.get("header", {}).get("msg_type", "kernel_info_request"),
            content=m.get("content") or {}, parent=m.get("parent_header") or {},
            metadata=m.get("metadata") or {})
    def on_close(self):
        self._stop.set()
        OPEN.discard(self)


def _drain_iopub():
    """One global drainer: kernel_exec correlation (IPCAP), ws replay
    (REPLAY), and broadcast to every connected pane. Runs whether or not
    a browser is attached — the per-socket relay only covers shell/stdin."""
    while True:
        try:
            msg = CLIENT.get_iopub_msg(timeout=1)
        except Exception:
            continue
        try:
            out = {"channel": "iopub", "header": msg["header"],
                   "parent_header": msg.get("parent_header") or {},
                   "metadata": msg.get("metadata") or {},
                   "content": msg.get("content") or {},
                   "buffers": []}
            IPCAP.append(out)
            del IPCAP[:-2000]
            raw = json.dumps(out, default=str)
            if out["header"].get("msg_type") in (
                    "comm_open", "comm_msg", "comm_close"):
                REPLAY.append(raw)
                del REPLAY[:-500]
            for ws in list(OPEN):
                LOOP.add_callback(ws.write_message, raw)
        except Exception:
            continue

def kernel_exec(code, timeout=15.0):
    """Run code in the app kernel, return stdout text."""
    msg_id = CLIENT.execute(code)
    deadline = time.time() + timeout
    out = []
    while time.time() < deadline:
        for m in IPCAP:
            if m.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            t = m["header"]["msg_type"]
            if t == "stream":
                out.append(m["content"]["text"])
            elif t == "error":
                out.append("\n".join(m["content"].get("traceback", [])))
            elif t == "status" and m["content"].get("execution_state") == "idle":
                return "".join(out)
        time.sleep(0.05)
    return "".join(out)


class Objects(tornado.web.RequestHandler):
    """The Loaded pane's object list as JSON."""
    def get(self):
        self.set_header("Content-Type", "application/json")
        self.write(kernel_exec(
            "import json\nfrom pxviewer import panespec\n"
            "print(json.dumps(panespec.objects_list(app)))"))


class PaneSpec(tornado.web.RequestHandler):
    """The Appearance pane spec for one object — kind dispatch kernel-side."""
    def get(self):
        oid = self.get_argument("id", "")
        code = (
            "import json\nfrom pxviewer import panespec\n"
            "def _spec(oid):\n"
            "    for m in app._models:\n"
            "        if m['id'] == oid:\n"
            "            return panespec.pane_rows('model', oid,"
            " {**m, **app.model_appearance(oid)})\n"
            "    for v in app._volumes:\n"
            "        if v['id'] == oid:\n"
            "            return panespec.pane_rows('volume', oid,"
            " {**v, **app.volume_appearance(oid)})\n"
            "    return []\n"
            "print(json.dumps(_spec(%r)))" % oid)
        self.set_header("Content-Type", "application/json")
        self.write(kernel_exec(code))


class Verb(tornado.web.RequestHandler):
    _SAFE = ("set_", "fit_", "reset_")

    def post(self):
        try:
            body = json.loads(self.request.body)
        except ValueError:
            self.set_status(400); return
        verb = str(body.get("verb", ""))
        vid = str(body.get("vid", ""))
        args = body.get("args") or []
        if not verb.startswith(self._SAFE):
            self.set_status(403)
            self.write(json.dumps({"error": "verb not allowed"}))
            return
        # "{camera}" resolves to the camera target kernel-side — the pane can
        # ask for a box around what the viewer is looking at.
        argexpr = ", ".join(
            "app.camera_state().get('target')" if a == "{camera}"
            else repr(a) for a in args)
        code = "app.invoke_on_gui(lambda: app.%s(%r, %s))" % (verb, vid, argexpr)
        self.write(json.dumps({"out": kernel_exec(code)}))


def main(connection_file, port=8877, ws_url=""):
    global CLIENT
    CLIENT = BlockingKernelClient()
    CLIENT.load_connection_file(connection_file)
    CLIENT.start_channels()
    CLIENT.wait_for_ready(timeout=20)
    threading.Thread(target=_drain_iopub, daemon=True).start()
    here = Path(__file__).parent
    app = tornado.web.Application([
        (r"/api/kernels", Kernels),
        (r"/api/kernels/([^/]+)/channels", Channels),
        (r"/objects", Objects),
        (r"/pane-spec", PaneSpec),
        (r"/verb", Verb),
        (r"/(.*)", tornado.web.StaticFileHandler,
         {"path": str(here), "default_filename": "pane.html"}),
    ])
    global LOOP
    LOOP = tornado.ioloop.IOLoop.current()
    app.listen(port)
    print(f"pane bridge on http://127.0.0.1:{port}  (kernel: {connection_file})")
    tornado.ioloop.IOLoop.current().start()

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8877)
