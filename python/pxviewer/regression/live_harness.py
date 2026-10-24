"""Connecting to a ``LiveSession`` and reading its wire, for the ``tst_live_*`` scripts.

Every exercise in those files has the same shape: start a session, connect a websocket,
consume the topology frame that always arrives first, then provoke something and read what
comes back. Written out each time that is six lines of asyncio scaffolding around one
assertion, sixty times over, which buries the assertion.

Two details this encodes, both of which were open-coded inconsistently before:

- **Text and binary messages interleave.** A coordinate frame can arrive between a command
  and its echo, so waiting for "the next message" is a race. :func:`next_text` and
  :func:`next_binary` skip what they are not looking for.
- **The topology always comes first.** :func:`client` consumes it, so an exercise that is
  not about topology never mentions it.
"""

from __future__ import absolute_import, division, print_function

import asyncio
import contextlib
import inspect
import json
import math
import struct
from collections.abc import Mapping

#: Wire tags, mirrored from ``pxviewer.live``. Repeated rather than imported so an
#: accidental renumbering there is caught here rather than silently agreed with.
TAG_TOPOLOGY = 0
TAG_FRAME = 1
TAG_DOTS = 3
TAG_MAP = 4
TAG_FRAME_DELTA = 5

TIMEOUT_S = 5.0

#: How long to keep looking for the message an exercise wants. Generous: the session
#: replays its state on connect, so several may precede the one being waited for.
MAX_MESSAGES = 40


def _positive_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("%s must be a positive integer, got %r" % (label, value))
    return value


def _nonnegative_seconds(value, label):
    if isinstance(value, (bool, str, bytes, bytearray, complex)):
        raise ValueError("%s must be a non-negative number, got %r" %
                         (label, value))
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("%s must be a non-negative number, got %r" %
                         (label, value)) from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("%s must be a non-negative number, got %r" %
                         (label, value))
    return seconds


def _positive_seconds(value, label):
    seconds = _nonnegative_seconds(value, label)
    if seconds <= 0:
        raise ValueError("%s must be positive, got %r" % (label, value))
    return seconds


def _binary(value, label, minimum=0):
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise ValueError("%s must be binary payload data, got %r" %
                         (label, value))
    payload = bytes(value)
    if len(payload) < minimum:
        raise ValueError("%s is too short: %d bytes" % (label, len(payload)))
    return payload


def _atom_index(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("%s must be a non-negative integer, got %r" %
                         (label, value))
    return value


def _recv(ws):
    recv = getattr(ws, "recv", None)
    if not callable(recv):
        raise ValueError("websocket must provide recv()")
    return recv


def _host_port(live):
    host = getattr(live, "host", None)
    port = getattr(live, "port", None)
    if not isinstance(host, str) or not host.strip() or \
            host != host.strip() or any(c.isspace() for c in host) or \
            any(c in host for c in "\0/?#@\\"):
        raise ValueError("live session must provide a host name")
    if isinstance(port, bool) or not isinstance(port, int) or \
            not 0 <= port <= 65535:
        raise ValueError("live session port must be 0..65535, got %r" % port)
    return host, port


def sites(n=4):
    """``n`` atoms in a line, which is all most of these exercises need of a structure."""
    return [[float(i), 0.0, 0.0] for i in range(_positive_int(n, "atom count"))]


@contextlib.contextmanager
def session(n=4):
    """A started ``LiveSession`` over :func:`sites`, stopped afterwards.

    A **fresh** one per exercise: a session accumulates the state it replays to late
    clients -- interactions, clashes, primitives, click mode -- so a shared one would let
    an earlier exercise's leftovers arrive in a later one's stream.
    """
    from pxviewer import LiveSession

    live = LiveSession.from_sites(sites(n))
    live.start(port=0)
    try:
        yield live
    finally:
        live.stop()


def url_for(live):
    host, port = _host_port(live)
    return "ws://%s:%d" % (host, port)


@contextlib.asynccontextmanager
async def client(live, expect_topology=True):
    """A connected websocket, with the topology frame already consumed."""
    import websockets

    url = url_for(live)
    if not isinstance(expect_topology, bool):
        raise ValueError("expect_topology must be bool, got %r" %
                         (expect_topology,))

    async with websockets.connect(url) as ws:
        if expect_topology:
            recv = _recv(ws)
            topology = _binary(await asyncio.wait_for(recv(), TIMEOUT_S),
                               "topology frame", 4)
            tag = struct.unpack_from("<I", topology, 0)[0]
            if tag != TAG_TOPOLOGY:
                raise ValueError("first wire frame must be topology, got tag %r"
                                 % tag)
        yield ws


async def next_text(ws, type=None, timeout=TIMEOUT_S, **fields):
    """The next JSON control message, optionally the next one of a given ``type``.

    Extra keyword arguments narrow it further -- ``next_text(ws, "click-mode",
    mode="off")`` skips a duplicate that a coinciding connect handshake can produce.
    Binary frames in between are skipped.
    """
    recv = _recv(ws)
    if type is not None and (not isinstance(type, str) or not type or
                             "\0" in type):
        raise ValueError("message type must be non-empty text, got %r" % type)
    timeout = _positive_seconds(timeout, "message timeout")
    for _ in range(MAX_MESSAGES):
        message = await asyncio.wait_for(recv(), timeout)
        if not isinstance(message, str):
            continue
        try:
            event = json.loads(message)
        except json.JSONDecodeError as exc:
            raise ValueError("text wire message is not JSON") from exc
        if not isinstance(event, Mapping):
            raise ValueError("text wire message must decode to an object")
        if type is not None and event.get("type") != type:
            continue
        if any(event.get(k) != v for k, v in fields.items()):
            continue
        return dict(event)
    raise AssertionError(
        "no %s message arrived" % (type or "control"))


async def next_binary(ws, tag=None, timeout=TIMEOUT_S):
    """The next binary payload, optionally the next one carrying a given tag."""
    recv = _recv(ws)
    if tag is not None:
        tag = _atom_index(tag, "wire tag")
        if tag > 0xffffffff:
            raise ValueError("wire tag must fit in 32 bits, got %r" % tag)
    timeout = _positive_seconds(timeout, "binary timeout")
    for _ in range(MAX_MESSAGES):
        message = await asyncio.wait_for(recv(), timeout)
        if isinstance(message, str):
            continue
        payload = _binary(message, "binary wire payload", 4)
        if tag is not None and struct.unpack_from("<I", payload, 0)[0] != tag:
            continue
        return payload
    raise AssertionError("no binary message with tag %r arrived" % tag)


async def eventually(predicate, timeout=TIMEOUT_S):
    """Wait for something the server does on its own loop, off the wire.

    A handler runs on the session's loop rather than this one, so its effect is not
    ordered against anything received here.
    """
    if not callable(predicate):
        raise ValueError("predicate must be callable, got %r" % predicate)
    timeout = _nonnegative_seconds(timeout, "wait timeout")
    deadline = 0.0
    while deadline < timeout:
        if predicate():
            return True
        await asyncio.sleep(0.05)
        deadline += 0.05
    return predicate()


def frame_coords(payload):
    """The (N, 3) conformation in a whole-frame payload."""
    import numpy as np

    payload = _binary(payload, "whole-frame payload", 8)
    coords = payload[8:]
    if len(coords) % 12:
        raise ValueError("whole-frame payload has a partial coordinate")
    return np.frombuffer(coords, dtype="<f4").reshape(-1, 3)


def delta_frame(payload):
    """``(indices, coords)`` from a delta payload -- absolute positions, not offsets."""
    import numpy as np

    payload = _binary(payload, "delta-frame payload", 12)
    _tag, _index, n = struct.unpack_from("<III", payload, 0)
    expected = 12 + 4 * n + 12 * n
    if len(payload) != expected:
        raise ValueError("delta-frame payload has %d bytes for %d atoms" %
                         (len(payload), n))
    indices = np.frombuffer(payload[12:12 + 4 * n], dtype="<u4")
    coords = np.frombuffer(payload[12 + 4 * n:], dtype="<f4").reshape(-1, 3)
    return indices, coords


def decode_index_set(atoms):
    """A wire index set -- ``{"runs": ...}`` or ``{"list": ...}`` -- as a flat list."""
    if not isinstance(atoms, Mapping):
        raise ValueError("atom index set must be a mapping")
    if ("runs" in atoms) == ("list" in atoms):
        raise ValueError("atom index set must contain exactly one of runs/list")
    if "runs" in atoms:
        runs = atoms["runs"]
        if isinstance(runs, (str, bytes, bytearray, Mapping)):
            raise ValueError("index runs must be a sequence")
        try:
            runs = list(runs)
        except TypeError as exc:
            raise ValueError("index runs must be a sequence") from exc
        out = []
        for i, run in enumerate(runs):
            if isinstance(run, (str, bytes, bytearray, Mapping)):
                raise ValueError("index run %d must be a two-index row" % i)
            try:
                start, end = run
            except (TypeError, ValueError) as exc:
                raise ValueError("index run %d must be a two-index row" % i) from exc
            start = _atom_index(start, "index run start")
            end = _atom_index(end, "index run end")
            if end < start:
                raise ValueError("index run %d ends before it starts" % i)
            out.extend(range(start, end + 1))
        return out
    values = atoms["list"]
    if isinstance(values, (str, bytes, bytearray, Mapping)):
        raise ValueError("atom index list must be a sequence")
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError("atom index list must be a sequence") from exc
    return [_atom_index(value, "atom index") for value in values]


def run_client(coro_fn):
    """Run one client scenario to completion.

    Not called ``run``: every ``tst_*.py`` defines its own ``run()`` as the entry point,
    and shadowing it here would be a quiet way to break the convention.
    """
    if not callable(coro_fn):
        raise ValueError("client scenario must be callable, got %r" % coro_fn)
    coroutine = coro_fn()
    if not inspect.iscoroutine(coroutine):
        raise ValueError("client scenario must return a coroutine")
    return asyncio.run(coroutine)
