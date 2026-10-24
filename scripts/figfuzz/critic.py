"""The two-tier critic.

The programmatic tier asks the live app what it actually drew — the checks an
agent "did not think to run" made mechanical: is the page still alive, did the
objects land, is the rendered grid the deliberate one, does the frame have
pixels in it. The agentic tier then judges the screenshot against the spec:
the semantic failures (wrong region, invisible density, model occluded) that
no state check can see.

Both feed one verdict per spec in the run report.
"""

from __future__ import absolute_import, division, print_function

import json
import os
import re
from collections.abc import Mapping


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping, got {value!r}")
    return value


def _nonnegative_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    return value


_COUNT_EXPECTATIONS = {
    "models", "volumes", "models_exact", "volumes_exact", "reflections",
    "markers", "edits", "volume_hidden", "primitives",
}
_BOOL_EXPECTATIONS = {
    "kernel", "selection_nonempty", "grid_deliberate", "regioned",
    "negative_visible", "model_clipped", "conformer_set", "no_job_errors",
    "nonblank",
}


def _expect(spec):
    _mapping(spec, "spec")
    expect = _mapping(spec.get("expect"), "spec.expect")
    for key, value in expect.items():
        if key in _COUNT_EXPECTATIONS:
            _nonnegative_int(value, f"spec.expect.{key}")
        elif key in _BOOL_EXPECTATIONS:
            if not isinstance(value, bool):
                raise ValueError(f"spec.expect.{key} must be a boolean")
        elif key == "background":
            _text(value, "spec.expect.background")
        elif key == "volume_props":
            props = _mapping(value, "spec.expect.volume_props")
            for prop in props:
                _text(prop, "spec.expect.volume_props key")
        else:
            raise ValueError(f"unknown spec.expect key: {key!r}")
    return spec, expect


def _png(value):
    if value is None:
        return None
    if not isinstance(value, (bytes, bytearray, memoryview)) or not value:
        raise ValueError(f"critic screenshot must be PNG bytes, got {value!r}")
    data = bytes(value)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("critic screenshot is not PNG data")
    return data


def _sequence(value, label):
    if value is None:
        return []
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{label} must be a sequence, got {value!r}")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a sequence, got {value!r}") from exc


def _client(value):
    if not callable(getattr(value, "call", None)):
        raise ValueError("critic client must provide call(tool, arguments, timeout)")
    return value


# -- programmatic tier -----------------------------------------------------

def evaluate(client, spec, png_bytes):
    """Run the spec's ``expect`` against the live app. ``client`` is an
    McpClient; ``png_bytes`` the frame captured through screenshot() (may be
    None when the page never answered). Returns a list of findings:
    ``(name, ok, detail)`` — ok None means the check could not run."""
    client = _client(client)
    spec, expect = _expect(spec)
    png_bytes = _png(png_bytes)
    findings = []

    def find(name, ok, detail=""):
        findings.append((name, ok, detail))
        return ok

    try:
        pong = client.call("ping", timeout=20.0)
    except Exception as exc:
        find("mcp_endpoint", False, f"endpoint did not answer: {exc!r}")
        return findings   # a dead endpoint makes every later check noise
    find("mcp_endpoint", True)

    alive = isinstance(pong, dict) and pong.get("alive")
    detail = "" if alive else (pong.get("detail") if isinstance(pong, dict)
                             else repr(pong)[:200])
    if not find("page_alive", bool(alive), detail):
        # A dead render process is the headline failure — the remaining state
        # is unreached, not untested.
        return findings
    if isinstance(pong, dict) and pong.get("lastStall"):
        findings.append(("apply_chain_stalled", None,
                         str(pong["lastStall"])[:200]))

    try:
        state = client.call("status")
    except Exception as exc:
        find("status", False, repr(exc)[:200])
        state = {}
    if not isinstance(state, Mapping):
        find("status", False, f"status returned {type(state).__name__}")
        state = {}

    def state_sequence(key):
        try:
            return _sequence(state.get(key), f"status.{key}")
        except ValueError as exc:
            find("status", False, str(exc))
            return []

    models = state_sequence("models")
    volumes = state_sequence("volumes")
    if "models" in expect:
        find("models", len(models) >= expect["models"],
             f"{len(models)} loaded")
    if "volumes" in expect:
        find("volumes", len(volumes) >= expect["volumes"],
             f"{len(volumes)} loaded")
    if "models_exact" in expect:
        find("models_exact", len(models) == expect["models_exact"],
             f"{len(models)} loaded")
    if "volumes_exact" in expect:
        find("volumes_exact", len(volumes) == expect["volumes_exact"],
             f"{len(volumes)} loaded")
    if "reflections" in expect:
        refl = state_sequence("reflections")
        find("reflections", len(refl) >= expect["reflections"],
             f"{len(refl)} loaded")
    if "markers" in expect:
        markers = state_sequence("markers")
        find("markers", len(markers) >= expect["markers"],
             f"{len(markers)} placed")
    if expect.get("kernel"):
        kernel = state.get("kernel")
        find("kernel", bool(kernel), f"{kernel!r}"[:120])
    if "edits" in expect:
        try:
            out = client.call("python", {
                "code": "import json; print(json.dumps("
                        "[len(app.model_edits(m['id'])) "
                        "for m in app._models]))"})
            counts = _python_stdout_json(out) or []
            find("edits", sum(counts) >= expect["edits"], str(counts))
        except Exception as exc:
            findings.append(("edits", None, repr(exc)[:120]))
    if expect.get("selection_nonempty"):
        sel = state.get("selection") or {}
        if not isinstance(sel, Mapping):
            sel = {}
        ok = any(isinstance(n, (int, float)) and n > 0
                 for n in sel.values())
        detail = str(sel)[:120]
        if not ok:
            # A representation restricted to a subset is the other honest way
            # to use the selection machinery — ``select_by`` returning a
            # Selection that then scopes an ``add_representation``.
            try:
                out = client.call("python", {
                    "code": "import json; print(json.dumps("
                            "[bool(r.get('on')) for m in app._models "
                            "for r in "
                            "m['session']._representations.values()]))"})
                on_subsets = _python_stdout_json(out) or []
                ok = any(on_subsets)
                detail += f"; rep-subsets {on_subsets}"
            except Exception:
                pass
        find("selection_nonempty", ok, detail)
    if "background" in expect:
        bg = (state.get("background") or "").lower()
        find("background", bg == expect["background"].lower(),
             f"actual {bg or 'unset'}")

    looks = []
    for v in volumes:
        try:
            out = client.call("python", {
                "code": "import json; "
                        f"print(json.dumps(app.volume_appearance({v['id']!r})))"})
            look = _python_stdout_json(out)
            if not isinstance(look, Mapping):
                raise ValueError(
                    f"volume_appearance returned {type(look).__name__}")
            looks.append(look)
        except Exception as exc:
            looks.append({"_error": repr(exc)[:120]})

    props = expect.get("volume_props") or {}
    for key, want in props.items():
        ok = bool(looks) and all(l.get(key) == want for l in looks)
        find(f"volume.{key}", ok,
             "; ".join(f"{l.get(key)!r}" for l in looks) or "no volumes")

    if expect.get("grid_deliberate"):
        # The rendered grid must be a choice, not inherited decimation. The
        # tell is whether the factor differs from what load-time auto-decimate
        # handed out: a caller who checked picks 1, a box, or a factor of
        # their own — a caller who didn't leaves the auto value in place.
        try:
            out = client.call("python", {
                "code": "import json; print(json.dumps("
                        "[app._auto_downsample_factor(v['data']) "
                        "for v in app._volumes]))"})
            autos = _sequence(_python_stdout_json(out),
                              "auto-downsample result")
        except Exception:
            autos = []
        def deliberate(l, auto):
            if l.get("box"):
                return True
            if l.get("downsample_source") == "user":
                return True   # the caller set it — a kept auto factor still counts
            if auto is None:   # auto factor unreadable — fall back to full-res
                return (l.get("downsample") or 1) == 1
            return (l.get("downsample") or 1) != auto
        pairs = list(zip(looks, (autos + [None] * len(looks))[:len(looks)]))
        ok = bool(looks) and all(deliberate(l, a) for l, a in pairs)
        find("grid_deliberate", ok,
             "; ".join(f"d{l.get('downsample')}/{l.get('downsample_source') or 'unset'}"
                       f"/auto{a} box={bool(l.get('box'))}"
                       for l, a in pairs) or "no volumes")

    if expect.get("regioned"):
        ok = bool(looks) and all(
            l.get("clip") or l.get("box") or l.get("mask_radius")
            or (l.get("sphere") or {}).get("mode") not in (None, "off")
            for l in looks)
        find("regioned", ok, json.dumps(
            [{k: l.get(k) for k in ("clip", "box", "mask_radius", "sphere")}
             for l in looks])[:200])

    if expect.get("negative_visible"):
        ok = bool(looks) and any(l.get("negative_visible") for l in looks)
        find("negative_visible", ok)

    if "volume_hidden" in expect:
        hidden = sum(1 for l in looks if l.get("visible") is False)
        find("volume_hidden", hidden >= expect["volume_hidden"],
             "; ".join(f"{l.get('name') or '?'} visible={l.get('visible')}"
                       for l in looks) or "no volumes")

    if expect.get("model_clipped"):
        ok = False
        try:
            out = client.call("python", {
                "code": "import json; print(json.dumps("
                        "[len(s._clips) for m in app._models "
                        "for s in [m['session']]]))"})
            counts = _python_stdout_json(out)
            ok = bool(counts) and any(c > 0 for c in counts)
        except Exception as exc:
            findings.append(("model_clipped", None, repr(exc)[:120]))
        else:
            find("model_clipped", ok, str(counts))

    if expect.get("primitives"):
        try:
            out = client.call("python", {
                "code": "import json; print(json.dumps("
                        "[len(s._primitives) for m in app._models "
                        "for s in [m['session']]]))"})
            counts = _python_stdout_json(out)
            ok = bool(counts) and sum(counts) >= expect["primitives"]
            find("primitives", ok, str(counts))
        except Exception as exc:
            findings.append(("primitives", None, repr(exc)[:120]))

    if expect.get("conformer_set"):
        try:
            out = client.call("python", {
                "code": "import json; print(json.dumps("
                        "[m.get('conformer') for m in app._models]))"})
            labels = _python_stdout_json(out)
            ok = bool(labels) and any(c for c in labels)
            find("conformer_set", ok, str(labels))
        except Exception as exc:
            findings.append(("conformer_set", None, repr(exc)[:120]))

    if expect.get("no_job_errors"):
        errors = state_sequence("job_errors")
        find("no_job_errors", not errors,
             "; ".join(str(e)[:80] for e in errors[:3]))

    if expect.get("nonblank"):
        if png_bytes is None:
            find("nonblank", False, "screenshot() returned nothing")
        else:
            frac = _drawn_fraction(png_bytes)
            if frac is None:
                findings.append(("nonblank", None, "PIL unavailable"))
            else:
                # 1%, not 2 — a legitimately drawn thin slab or sparse wireframe
                # can sit under 2% coverage and still be a valid figure.
                find("nonblank", frac > 0.01,
                     f"{frac * 100:.1f}% of pixels differ from the border")

    return findings


def _python_stdout_json(payload):
    """``python(code)`` returns {stdout, ...}; pull the last stdout line and
    parse it."""
    if isinstance(payload, Mapping):
        stdout = payload.get("stdout") or ""
        if not isinstance(stdout, str):
            raise ValueError(f"python stdout must be text, got {stdout!r}")
        for line in reversed(stdout.strip().splitlines()):
            line = line.strip()
            if line:
                return json.loads(line)
    return json.loads(payload) if isinstance(payload, str) else payload


def _drawn_fraction(png_bytes):
    """Fraction of pixels that differ from the dominant border color — a
    cheap "did anything draw" without a second model call."""
    png_bytes = _png(png_bytes)
    try:
        import io

        from PIL import Image
    except ImportError:
        return None
    import numpy as np

    try:
        image = Image.open(io.BytesIO(png_bytes))
        img = np.asarray(image.convert("RGB"), dtype=np.int16)
    except (OSError, ValueError) as exc:
        raise ValueError("critic screenshot is not a readable image") from exc
    border = np.concatenate([img[0].reshape(-1, 3), img[-1].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    return float((np.abs(img - bg).max(axis=2) > 12).mean())


# -- agentic tier ----------------------------------------------------------

JUDGE_PROMPT = """You are judging a figure produced by another agent driving a \
molecular viewer (pxviewer) over MCP.

THE TASK IT WAS GIVEN:
{task}

EVIDENCE:
- The frame the viewer reports now: {critique_png}
- The image the maker itself saved: {figure_png}
- Deterministic checks run against the live app after the maker finished:
{checks}
- The tail of the maker's transcript:
{transcript}

Look at the image and decide whether the figure shows what the task asked \
for. Then say where any failure lies: a defect in the software itself, or \
the maker's own choices.

Answer with EXACTLY these three lines, nothing else:
VERDICT: pass | fail
FAULT: app-bug | agent-error | none
NOTES: <at most two sentences — what the image shows, and what is wrong if anything>"""


def _checks(value):
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError("checks must be a sequence of (name, ok, detail) rows")
    try:
        checks = list(value)
    except TypeError as exc:
        raise ValueError(
            "checks must be a sequence of (name, ok, detail) rows") from exc
    out = []
    for i, row in enumerate(checks):
        if isinstance(row, (str, bytes, bytearray, Mapping)):
            raise ValueError(f"check {i} must be a (name, ok, detail) row")
        try:
            name, ok, detail = row
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"check {i} must be a (name, ok, detail) row") from exc
        if not isinstance(name, str) or not name or "\0" in name:
            raise ValueError(f"check {i} has an invalid name")
        if ok is not None and not isinstance(ok, bool):
            raise ValueError(f"check {i} has an invalid result")
        if not isinstance(detail, str) or "\0" in detail:
            raise ValueError(f"check {i} has invalid detail")
        out.append((name, ok, detail))
    return out


def judge_prompt(spec, critique_png, figure_png, checks, transcript_tail):
    spec = _mapping(spec, "spec")
    task = _text(spec.get("task"), "spec.task")
    checks = _checks(checks)
    for label, path in (("critique image", critique_png),
                        ("figure image", figure_png)):
        if path is not None and (
                not isinstance(path, (str, os.PathLike)) or
                (isinstance(path, str) and "\0" in path)):
            raise ValueError(f"{label} must be a path, got {path!r}")
    transcript_tail = transcript_tail if transcript_tail is not None else ""
    if not isinstance(transcript_tail, str) or "\0" in transcript_tail:
        raise ValueError("judge transcript must be text")
    checks_text = "\n".join(
        f"  {name}: {'PASS' if ok else ('n/a' if ok is None else 'FAIL')} {detail}"
        for name, ok, detail in checks)
    return JUDGE_PROMPT.format(
        task=task, critique_png=critique_png, figure_png=figure_png,
        checks=checks_text, transcript=transcript_tail)


VERDICT_RE = re.compile(r"VERDICT:\s*(pass|fail)", re.I)
FAULT_RE = re.compile(r"FAULT:\s*(app-bug|agent-error|none)", re.I)
NOTES_RE = re.compile(r"NOTES:\s*(.+)", re.I | re.S)


def parse_verdict(text):
    """Pull the three verdict lines out of the judge's reply."""
    if not isinstance(text, str):
        raise ValueError(f"judge verdict text must be a string, got {text!r}")
    verdict = VERDICT_RE.search(text)
    fault = FAULT_RE.search(text)
    notes = NOTES_RE.search(text)
    return {
        "verdict": verdict.group(1).lower() if verdict else "unparsed",
        "fault": fault.group(1).lower() if fault else "unknown",
        "notes": " ".join(notes.group(1).split())[:500] if notes else "",
        "raw": (text or "")[-2000:],
    }
