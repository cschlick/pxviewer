#!/usr/bin/env python
"""The figfuzz orchestrator: spec -> maker agent -> critic -> verdict.

For each figure spec this spins up a real pxviewer desktop with an MCP
endpoint, hands the spec to an agent that must produce the figure through
MCP alone, then evaluates the result twice: deterministically against the
live app state (critic.evaluate) and by a second agent reading the frame
against the task (critic.judge). The whole loop is what makes it fuzzing
rather than scripting — the maker finds its own path, so it hits the API in
the orders and combinations a real agent chooses, and the critic judges the
outcome rather than the transcript.

    python scripts/figfuzz/run.py --all
    python scripts/figfuzz/run.py --count 6 --seed 3 --no-fetch
    python scripts/figfuzz/run.py --only bigmap --agent devin

Each run gets a disposable directory under --out holding the staged inputs,
the MCP config, the maker and judge transcripts, the screenshot the critic
took, and report.json. The app is terminated after the critic finishes.
"""

from __future__ import absolute_import, division, print_function

import argparse
import json
import math
import operator
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "python"))

import critic  # noqa: E402
import specs as specmod  # noqa: E402
from mcpio import McpClient  # noqa: E402

REPO = HERE.parent.parent
DATA = REPO / "python" / "pxviewer" / "data"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_STAGE_KINDS = {"blob", "big", "diff", "multiconf"}
_STAGE_KEYS = {"path", "kind", "shape", "seed", "from", "copies", "alt_residues"}
_PERMISSION_MODES = {"auto", "accept-edits", "smart", "dangerous"}
_MAX_STAGE_AXIS = 512
_MAX_STAGE_VOXELS = 32_000_000


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{label} must be non-empty text, got {value!r}")
    return value


def _integer(value, label, *, minimum=None):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be an integer, got {value!r}") from exc
    if minimum is not None and number < minimum:
        raise ValueError(f"{label} must be at least {minimum}, got {value!r}")
    return int(number)


def _positive_finite(value, label):
    if isinstance(value, (bool, str, bytes, bytearray, complex)):
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    return number


def _port(value, label="port", *, maximum=65535):
    port = _integer(value, label, minimum=1)
    if port > maximum:
        raise ValueError(f"{label} must be at most {maximum}, got {value!r}")
    return port


def _path(value, label):
    if not isinstance(value, (str, os.PathLike)) or (
            isinstance(value, str) and (not value.strip() or "\0" in value)):
        raise ValueError(f"{label} must be a path, got {value!r}")
    try:
        return Path(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a path, got {value!r}") from exc


def _existing_file(value, label):
    path = _path(value, label)
    if not path.is_file():
        raise ValueError(f"{label} is not a file: {value!r}")
    return path


def _output_dir(value, label="output directory"):
    path = _path(value, label)
    if path.exists() and not path.is_dir():
        raise ValueError(f"{label} is not a directory: {value!r}")
    return path


def _safe_file_name(value, label="output file"):
    name = _text(value, label)
    if name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"{label} must stay inside the run directory: {value!r}")
    return name


def _spec_id(value):
    text = _text(value, "spec id")
    if text in (".", "..") or not _ID_RE.fullmatch(text):
        raise ValueError(f"spec id must be a safe run-directory name: {value!r}")
    return text


def _stage_item(value, index):
    item = value if isinstance(value, Mapping) else None
    if item is None:
        raise ValueError(f"stage item {index} must be a mapping")
    unknown = set(item) - _STAGE_KEYS
    if unknown:
        raise ValueError(f"stage item {index} has unknown keys: {sorted(unknown)!r}")
    kind = _text(item.get("kind"), f"stage item {index} kind")
    if kind not in _STAGE_KINDS:
        raise ValueError(f"stage item {index} has unknown kind: {kind!r}")
    normalized = {
        "kind": kind,
        "path": _safe_file_name(item.get("path"), f"stage item {index} path"),
    }
    if "seed" in item:
        normalized["seed"] = _integer(item["seed"], f"stage item {index} seed",
                                      minimum=0)
    if kind == "multiconf":
        normalized["from"] = _existing_file(item.get("from"),
                                            f"stage item {index} source")
        if "copies" in item:
            normalized["copies"] = _integer(
                item["copies"], f"stage item {index} copies", minimum=1)
        if "alt_residues" in item:
            normalized["alt_residues"] = _integer(
                item["alt_residues"], f"stage item {index} alt_residues",
                minimum=1)
        return normalized
    shape = item.get("shape")
    if isinstance(shape, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"stage item {index} shape must be three dimensions")
    try:
        shape = tuple(shape)
    except TypeError as exc:
        raise ValueError(
            f"stage item {index} shape must be three dimensions") from exc
    if len(shape) != 3:
        raise ValueError(f"stage item {index} shape must be three dimensions")
    shape = tuple(_integer(v, f"stage item {index} shape", minimum=1)
                  for v in shape)
    if max(shape) > _MAX_STAGE_AXIS or math.prod(shape) > _MAX_STAGE_VOXELS:
        raise ValueError(f"stage item {index} shape is too large: {shape!r}")
    normalized["shape"] = shape
    return normalized


def _validated_spec(value):
    spec = value if isinstance(value, Mapping) else None
    if spec is None:
        raise ValueError(f"spec must be a mapping, got {value!r}")
    normalized = dict(spec)
    normalized["id"] = _spec_id(spec.get("id"))
    normalized["title"] = _text(spec.get("title"), "spec title")
    normalized["task"] = _text(spec.get("task"), "spec task")
    stage = spec.get("stage")
    if isinstance(stage, (str, bytes, bytearray, Mapping)) or stage is None:
        raise ValueError("spec stage must be a sequence of stage mappings")
    try:
        stage = list(stage)
    except TypeError as exc:
        raise ValueError(
            "spec stage must be a sequence of stage mappings") from exc
    normalized["stage"] = [_stage_item(item, i) for i, item in enumerate(stage)]
    try:
        critic._expect(normalized)
    except ValueError as exc:
        raise ValueError(f"invalid spec expectations: {exc}") from exc
    if not isinstance(spec.get("fetch"), bool):
        raise ValueError("spec fetch must be a boolean")
    if spec.get("anchor") is not None:
        normalized["anchor"] = _existing_file(spec.get("anchor"), "spec anchor")
    return normalized


def _agent_argv(value):
    if isinstance(value, (str, bytes, bytearray, Mapping)) or value is None:
        raise ValueError("agent argv must be a sequence of command arguments")
    try:
        argv = list(value)
    except TypeError as exc:
        raise ValueError(
            "agent argv must be a sequence of command arguments") from exc
    if not argv:
        raise ValueError("agent argv must not be empty")
    for i, arg in enumerate(argv):
        if not isinstance(arg, (str, os.PathLike)) or (
                isinstance(arg, str) and (not arg or "\0" in arg)):
            raise ValueError(f"agent argv[{i}] must be a command argument")
    return argv


def _run_options(args):
    for name in ("app_timeout", "maker_timeout", "judge_timeout"):
        _positive_finite(getattr(args, name, None), name.replace("_", " "))
    mode = _text(getattr(args, "permission_mode", None), "permission mode")
    if mode not in _PERMISSION_MODES:
        raise ValueError(f"unknown permission mode: {mode!r}")
    if not isinstance(getattr(args, "no_judge", None), bool):
        raise ValueError("no_judge must be a boolean")
    return args


MAKER_PROMPT = """You are producing ONE figure inside pxviewer — a molecular \
viewer you drive through its MCP server. The server (named "pxviewer") is \
configured for this directory; call its tools directly. Start with the \
status tool to see what is loaded, and prefer the python(code) tool for real \
work — the objects it exposes are the API.

TASK
{task}

CONTRACT
- Save the final image to {figure_png} using the viewer's save_screenshot \
tool — not a screen capture of anything else.
- The figure must be legible on its own: the subject framed and filling the \
view, a sensible level for the data, nothing irrelevant cluttering the frame.
- Do not work around the viewer: no edited copies of the inputs, no \
pre-clipped map files. Region, clipping, level and rendering controls exist \
— find and use them.
- Verify before you finish: take a screenshot through the tools and look at \
it; adjust until the frame is right.
- When the saved image is right, end with a line: DONE <what it shows>"""

#: Candidate locations for the devin CLI when it is not on PATH.
_DEVIN_CANDIDATES = [
    "/Applications/Devin.app/Contents/Resources/app/extensions/windsurf/devin/bin/devin",
]


def _agent_bin(requested):
    if requested and shutil.which(requested):
        return requested
    for path in _DEVIN_CANDIDATES:
        if Path(path).exists():
            return path
    return requested or "devin"


def _wait_port(port, timeout=120.0):
    """TCP-connectable as the readiness signal — the MCP endpoint only binds
    once Qt and the server are both up."""
    port = _port(port)
    timeout = _positive_finite(timeout, "port wait timeout")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def _prepare_stage(stage, anchor=None):
    """Validate stage inputs and build all outputs before any file is written."""
    import numpy as np

    from pxviewer.volume_io import VolumeData

    if isinstance(stage, (str, bytes, bytearray, Mapping)) or stage is None:
        raise ValueError("stage must be a sequence of stage mappings")
    try:
        stage = list(stage)
    except TypeError as exc:
        raise ValueError("stage must be a sequence of stage mappings") from exc
    items = [_stage_item(item, i) for i, item in enumerate(stage)]
    anchor_path = (None if anchor is None
                   else _existing_file(anchor, "stage anchor"))

    centroid = None
    if anchor_path is not None:
        from iotbx.pdb import input as pdb_input
        xyz = np.asarray(pdb_input(str(anchor_path)).atoms().extract_xyz())
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.size \
                or not np.isfinite(xyz).all():
            raise ValueError("stage anchor did not yield finite atom coordinates")
        centroid = xyz.mean(axis=0)

    prepared = []
    for item in items:
        if item["kind"] == "multiconf":
            # True alternate conformers (altlocs) — what pxviewer's
            # conformer machinery acts on (model_conformers/set_model_conformer
            # address altloc labels; MODEL records are collapsed at load).
            # A stretch of residues gets a second side-chain pose at occupancy
            # 0.5, so "show only conformer A" has atoms to hide.
            lines = []
            try:
                src = item["from"].read_text().splitlines()
            except (OSError, UnicodeError) as exc:
                raise ValueError(
                    f"stage source is not readable text: {item['from']!r}") from exc
            atoms = [l for l in src if l.startswith(("ATOM", "HETATM"))]
            if not atoms:
                raise ValueError(f"stage source has no atom records: {item['from']!r}")
            rng = np.random.default_rng(11)
            n_alt = item.get("alt_residues", 8)
            try:
                resseqs = sorted({int(l[22:26]) for l in atoms
                                  if l[17:20].strip() not in ("HOH", "WAT")})
            except ValueError as exc:
                raise ValueError(
                    f"stage source has a malformed residue id: {item['from']!r}") from exc
            if not resseqs:
                raise ValueError(f"stage source has no protein residues: {item['from']!r}")
            if n_alt > len(resseqs):
                raise ValueError("stage alt_residues exceeds the source residue count")
            run = resseqs[len(resseqs) // 3: len(resseqs) // 3 + n_alt]
            for l in atoms:
                try:
                    resseq = int(l[22:26])
                except ValueError as exc:
                    raise ValueError(
                        f"stage source has a malformed residue id: {l!r}") from exc
                atom = l[12:16].strip()
                is_protein = l[17:20].strip() not in ("HOH", "WAT")
                if resseq in run and is_protein and atom not in ("N", "CA", "C", "O"):
                    try:
                        xyz = np.array([float(l[30:38]), float(l[38:46]),
                                        float(l[46:54])])
                    except ValueError as exc:
                        raise ValueError(
                            f"stage source has malformed coordinates: {l!r}") from exc
                    if not np.isfinite(xyz).all():
                        raise ValueError(
                            f"stage source has non-finite coordinates: {l!r}")
                    jit = rng.normal(0, 0.6, 3)
                    lines.append(f"{l[:16]}A{l[17:22]}{l[22:30]}"
                                 f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                                 f"  0.50{l[60:]}")
                    xyz2 = xyz + jit
                    lines.append(f"{l[:16]}B{l[17:22]}{l[22:30]}"
                                 f"{xyz2[0]:8.3f}{xyz2[1]:8.3f}{xyz2[2]:8.3f}"
                                 f"  0.50{l[60:]}")
                else:
                    lines.append(l)
            prepared.append(("text", item["path"], "\n".join(lines) + "\n"))
            continue
        shape = item["shape"]
        rng = np.random.default_rng(item.get("seed", 7))
        grid = np.indices(shape, dtype=np.float32)
        center = np.array(shape, dtype=np.float32)[:, None, None, None] / 2
        r2 = ((grid - center) ** 2).sum(axis=0)
        width = min(shape) / 6.0
        if item["kind"] == "diff":
            off = np.array([min(shape) / 4, 0, 0])[:, None, None, None]
            arr = np.exp(-((grid - center - off) ** 2).sum(axis=0) / width ** 2)
            arr -= np.exp(-((grid - center + off) ** 2).sum(axis=0) / width ** 2)
        else:
            arr = np.exp(-r2 / (2 * width ** 2)) * 5.0
        arr = arr.astype(np.float32) + rng.normal(
            0, 0.02, shape).astype(np.float32)
        origin = (0, 0, 0)
        if centroid is not None:
            origin = tuple(int(round(c - s / 2.0))
                           for c, s in zip(centroid, shape))
        vol = VolumeData.from_numpy(arr, name=item["path"], origin=origin)
        prepared.append(("map", item["path"], vol))
    return prepared


def _write_stage_files(rundir, prepared):
    rundir = _path(rundir, "stage directory")
    if not rundir.is_dir():
        raise ValueError(f"stage directory is not a directory: {rundir!r}")
    for kind, name, payload in prepared:
        path = rundir / name
        if kind == "text":
            path.write_text(payload)
        else:
            payload.write_map(path)


def _stage_files(rundir, stage, anchor=None):
    """Materialize a spec's synthetic maps. Shapes are deliberately padded off
    perfect powers of two so a decimated grid is visibly decimated.

    ``anchor`` is a model path the map should land on: the blob's box center is
    shifted to the model's centroid, so "density near the site" tasks actually
    have the density at the site rather than ~70 Å away in the map's own frame.
    """
    _write_stage_files(rundir, _prepare_stage(stage, anchor=anchor))


def _write_mcp_config(rundir, url):
    rundir = _path(rundir, "run directory")
    if not rundir.is_dir():
        raise ValueError(f"run directory is not a directory: {rundir!r}")
    url = _text(url, "MCP endpoint")
    cfg_dir = rundir / ".devin"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "mcp_config.local.json").write_text(json.dumps(
        {"mcpServers": {"pxviewer": {"url": url}}}, indent=2))


def _run_agent(agent_argv, prompt, cwd, timeout, log_path, permission_mode):
    """One agent run: print mode, disposable workspace, transcript to log."""
    agent_argv = _agent_argv(agent_argv)
    prompt = _text(prompt, "agent prompt")
    cwd = _path(cwd, "agent working directory")
    if not cwd.is_dir():
        raise ValueError(f"agent working directory is not a directory: {cwd!r}")
    timeout = _positive_finite(timeout, "agent timeout")
    log_path = _path(log_path, "agent log path")
    if log_path.is_dir() or not log_path.parent.is_dir():
        raise ValueError(f"agent log path is not writable: {log_path!r}")
    permission_mode = _text(permission_mode, "permission mode")
    if permission_mode not in _PERMISSION_MODES:
        raise ValueError(f"unknown permission mode: {permission_mode!r}")
    argv = agent_argv + ["--permission-mode", permission_mode,
                         "--respect-workspace-trust", "false",
                         "-p", prompt]
    with open(log_path, "wb") as log:
        try:
            proc = subprocess.run(argv, cwd=str(cwd), stdout=log,
                                  stderr=subprocess.STDOUT, timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    return code


def _tail(path, lines=60):
    path = _path(path, "log path")
    lines = _integer(lines, "log tail line count", minimum=1)
    try:
        return "\n".join(path.read_text(errors="replace")
                         .splitlines()[-lines:])
    except OSError:
        return ""


def run_spec(spec, rundir, port, agent_argv, args):
    """One spec end to end; returns the report dict."""
    spec = _validated_spec(spec)
    rundir = _path(rundir, "run directory")
    if rundir.exists() and not rundir.is_dir():
        raise ValueError(f"run directory is not a directory: {rundir!r}")
    port = _port(port, maximum=64535)
    agent_argv = _agent_argv(agent_argv)
    args = _run_options(args)
    report = {"id": spec["id"], "title": spec["title"], "task": spec["task"],
              "checks": [], "verdict": None}
    prepared_stage = _prepare_stage(spec["stage"], anchor=spec.get("anchor"))
    rundir.mkdir(parents=True, exist_ok=True)
    figure_png = rundir / "figure.png"
    critique_png = rundir / "critique.png"

    _write_stage_files(rundir, prepared_stage)
    url = f"http://127.0.0.1:{port}/mcp"
    _write_mcp_config(rundir, url)

    app = subprocess.Popen(
        [sys.executable, "-m", "pxviewer", "desktop",
         "--port", str(port + 1000), "--mcp-port", str(port)],
        stdout=open(rundir / "app.log", "wb"), stderr=subprocess.STDOUT)
    report["app_log"] = "app.log"
    try:
        if not _wait_port(port, timeout=args.app_timeout):
            report["verdict"] = {"verdict": "fail", "fault": "app-bug",
                                 "notes": "the app never served its MCP endpoint"}
            return report

        prompt = MAKER_PROMPT.format(task=spec["task"], figure_png=figure_png)
        (rundir / "prompt.md").write_text(prompt)
        report["maker_exit"] = _run_agent(
            agent_argv, prompt, rundir, args.maker_timeout,
            rundir / "maker.log", args.permission_mode)

        # The critic's own frame — what the page draws *now*, not the file the
        # maker claims it wrote.
        png_bytes = None
        client = McpClient(url)
        try:
            shot = client.call("screenshot", timeout=60.0)
            if isinstance(shot, dict) and shot.get("images"):
                png_bytes = shot["images"][0]
                critique_png.write_bytes(png_bytes)
        except Exception as exc:
            report.setdefault("checks", []).append(
                ["screenshot", False, repr(exc)[:200]])

        checks = critic.evaluate(client, spec, png_bytes)
        report["checks"] = [list(f) for f in checks]
        report["figure_saved"] = figure_png.is_file()

        if not args.no_judge:
            judge_dir = rundir / "judge"
            judge_dir.mkdir(exist_ok=True)
            prompt = critic.judge_prompt(
                spec, critique_png, figure_png, checks,
                _tail(rundir / "maker.log"))
            (judge_dir / "prompt.md").write_text(prompt)
            _run_agent(agent_argv, prompt, judge_dir, args.judge_timeout,
                       judge_dir / "judge.log", args.permission_mode)
            report["verdict"] = critic.parse_verdict(
                _tail(judge_dir / "judge.log", lines=200))
        else:
            failed = [n for n, ok, _ in checks if ok is False]
            report["verdict"] = {
                "verdict": "fail" if failed else "pass",
                "fault": "unknown" if failed else "none",
                "notes": "deterministic checks only: " + (
                    ", ".join(failed) if failed else "all passed")}
    finally:
        app.terminate()
        try:
            app.wait(timeout=15)
        except subprocess.TimeoutExpired:
            app.kill()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--all", action="store_true",
                     help="run the whole corpus once")
    src.add_argument("--count", type=int, default=6,
                     help="specs to draw (default 6)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--only", metavar="SUBSTR",
                        help="run only specs whose id/title match")
    parser.add_argument("--out", type=Path,
                        default=REPO / "build" / "figfuzz")
    parser.add_argument("--agent", default="devin",
                        help="agent CLI (default: devin, or the app-bundle binary)")
    parser.add_argument("--base-port", type=int, default=28760,
                        help="MCP port for the first spec; each run adds one")
    parser.add_argument("--app-timeout", type=float, default=120.0)
    parser.add_argument("--maker-timeout", type=float, default=900.0)
    parser.add_argument("--judge-timeout", type=float, default=300.0)
    parser.add_argument("--no-fetch", action="store_true",
                        help="skip specs that need the network")
    parser.add_argument("--no-judge", action="store_true",
                        help="deterministic checks only, no judge agent")
    parser.add_argument("--permission-mode", default="dangerous",
                        help="agent permission mode (default dangerous: MCP "
                             "calls must not prompt; the run dir is disposable)")
    parser.add_argument("--list", action="store_true",
                        help="print the resolved specs and exit")
    args = parser.parse_args()
    try:
        args.count = _integer(args.count, "spec count", minimum=1)
        args.seed = _integer(args.seed, "spec seed")
        if args.only is not None:
            args.only = _text(args.only, "spec selector")
        args.out = _output_dir(args.out)
        args.agent = _text(args.agent, "agent command")
        args.base_port = _port(args.base_port, "base port", maximum=64535)
        args.app_timeout = _positive_finite(args.app_timeout, "app timeout")
        args.maker_timeout = _positive_finite(args.maker_timeout, "maker timeout")
        args.judge_timeout = _positive_finite(args.judge_timeout, "judge timeout")
        args.permission_mode = _text(args.permission_mode, "permission mode")
        if args.permission_mode not in _PERMISSION_MODES:
            raise ValueError(
                f"unknown permission mode: {args.permission_mode!r}")
    except ValueError as exc:
        parser.error(str(exc))

    try:
        chosen = (specmod.corpus(str(DATA), seed=args.seed)
                  if args.all or args.only
                  else specmod.generate(str(DATA), args.count, args.seed))
        chosen = [_validated_spec(spec) for spec in chosen]
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.no_fetch:
        chosen = [s for s in chosen if not s["fetch"]]
    if args.only:
        chosen = [s for s in chosen
                  if args.only in s["id"] or args.only in s["title"]]
    if not chosen:
        sys.exit("no specs matched")
    if args.list:
        for s in chosen:
            print(f"{s['id']}: {s['title']}\n    {s['task'][:140]}")
        return 0

    agent_argv = [_agent_bin(args.agent)]
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    runroot = args.out / f"run-{stamp}"
    for suffix in range(1000):
        candidate = runroot if suffix == 0 else args.out / f"run-{stamp}-{suffix}"
        try:
            candidate.mkdir()
            runroot = candidate
            break
        except FileExistsError:
            continue
    else:
        parser.error("could not create a unique figfuzz run directory")
    print(f"figfuzz: {len(chosen)} spec(s) -> {runroot}")

    reports = []
    for i, spec in enumerate(chosen):
        rundir = runroot / spec["id"]
        print(f"[{i + 1}/{len(chosen)}] {spec['id']}: {spec['title']}", flush=True)
        try:
            report = run_spec(spec, rundir, args.base_port + i, agent_argv, args)
        except Exception as exc:  # a harness failure is a finding too
            report = {"id": spec["id"], "title": spec["title"],
                      "verdict": {"verdict": "fail", "fault": "unknown",
                                  "notes": f"harness error: {exc!r}"},
                      "checks": []}
        (rundir / "report.json").parent.mkdir(parents=True, exist_ok=True)
        (rundir / "report.json").write_text(json.dumps(report, indent=2))
        verdict = report["verdict"]
        print(f"    -> {verdict['verdict']} ({verdict['fault']}) {verdict['notes'][:120]}",
              flush=True)
        reports.append(report)

    (runroot / "summary.json").write_text(json.dumps(reports, indent=2))
    lines = ["# figfuzz summary", ""]
    for r in reports:
        v = r["verdict"]
        failed = [n for n, ok, _ in (r.get("checks") or []) if ok is False]
        lines.append(f"- **{r['id']}** {r['title']}: {v['verdict']}"
                     f" ({v['fault']}) {v['notes']}"
                     + (f" — checks: {', '.join(failed)}" if failed else ""))
    (runroot / "summary.md").write_text("\n".join(lines) + "\n")
    n_bad = sum(1 for r in reports if r["verdict"]["verdict"] != "pass")
    print(f"\n{len(reports) - n_bad}/{len(reports)} passed — {runroot}/summary.md")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
