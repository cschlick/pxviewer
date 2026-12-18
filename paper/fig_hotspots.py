"""Drive the hotspots figure through a REAL MCP client.

Spawns `python -m pxviewer mcp` (fresh process, current code, headless) and
talks MCP/stdio — only the `python` + `save_screenshot`/`status` tool surface,
exactly what an external MCP client sees.

Panel A: the bundled 1TEC demonstration model as a cartoon with the computed
per-atom severity field shown as the volumetric "cloud" style — transparent
where clean, yellow to red where the validators agree a region is bad.
Panel B: the same view dollied into the most *convergent* localized hotspot —
the blob whose severity is most evenly produced by several different checks,
not a single metric's spike — with the cloud off and every validator's
MolProbity markup enabled, so the convergent problems are individually
visible.
Prints progress.
"""
import asyncio
import json
import os
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PY = "/opt/homebrew/Caskroom/miniforge/base/envs/pxviewer/bin/python"
ROOT = "/Users/user/software/pxviewer"
PDB = f"{ROOT}/python/pxviewer/data/1tec.pdb"
OUT_A = "/tmp/hotspots_overview.png"
OUT_B = "/tmp/hotspots_zoom.png"
OUT_FIG = f"{ROOT}/paper/fig_hotspots.png"
RADIUS_B = 7.5   # panel-B camera radius, in Angstrom

MARK = "JSON::"


def unwrap(r):
    if r.isError:
        return "", f"tool error: {r.content}"
    text = r.content[0].text if r.content else ""
    try:
        payload = json.loads(text)
    except Exception:
        payload = {}
    if payload.get("error"):
        return payload.get("stdout", ""), payload["error"]
    return payload.get("stdout", ""), None


async def py(sess, code, timeout=300):
    t0 = time.time()
    r = await asyncio.wait_for(
        sess.call_tool("python", {"code": code, "timeout": timeout}),
        timeout=timeout + 30)
    out, err = unwrap(r)
    if out.strip():
        print(out.rstrip())
    if err:
        raise RuntimeError(f"kernel exec failed: {err}")
    print(f"  [{time.time() - t0:.0f}s]")
    return out


def marked(out):
    for line in out.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    return {}


# Panel-B residue labels: text offset from the residue's CA, in pixels of the
# raw 1600x1200 capture. Placed by eye against the render — label placement
# over 3-D markup is a look-and-adjust job, not a solvable one.
LABEL_OFFSETS = {"Asp57": (115, -80), "Val59": (120, -140),
                 "Asn61": (320, 30), "Ser63": (180, -45),
                 "Gln66": (-310, 180)}
LABEL_DEFAULT_REACH = 120   # px, radially away from the labels' centroid


def label_panel(path, labels):
    """Typeset residue names over the panel-B capture: one font size, a
    hairline leader to a dot on the CA, a white halo so text survives markup."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
    except Exception:
        font = ImageFont.load_default()
    pts = {k: np.array([x * im.width, y * im.height]) for k, (x, y) in labels.items()}
    mid = np.mean(list(pts.values()), axis=0)
    ink = (40, 40, 40)
    for name, a in pts.items():
        off = LABEL_OFFSETS.get(name)
        if off is None:
            v = a - mid
            off = v / (np.linalg.norm(v) or 1.0) * LABEL_DEFAULT_REACH
        c = a + np.asarray(off, float)
        l, t, r, b = d.textbbox(tuple(c), name, font=font, anchor="mm")
        # Leader stops at the text box edge nearest the anchor.
        e = np.array([min(max(a[0], l - 6), r + 6), min(max(a[1], t - 6), b + 6)])
        d.line([tuple(a), tuple(e)], fill="white", width=6)
        d.line([tuple(a), tuple(e)], fill=ink, width=2)
        d.ellipse([a[0] - 6, a[1] - 6, a[0] + 6, a[1] + 6], fill=ink,
                  outline="white", width=2)
        d.text(tuple(c), name, font=font, anchor="mm", fill=ink,
               stroke_width=5, stroke_fill="white")
    im.save(path)


def compose():
    """Whitespace-crop both panels, match heights, letter (a)/(b), join."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def trim(p):
        im = Image.open(p).convert("RGB")
        a = np.asarray(im)
        mask = (a < 245).any(axis=-1)
        rs, cs = np.where(mask.any(axis=0))[0], np.where(mask.any(axis=1))[0]
        pad = 28   # breathing room: nothing may touch the panel edge
        return im.crop((max(rs[0] - pad, 0), max(cs[0] - pad, 0),
                        min(rs[-1] + 1 + pad, im.width),
                        min(cs[-1] + 1 + pad, im.height)))

    pa, pb = trim(OUT_A), trim(OUT_B)
    h = max(pa.height, pb.height)

    def fit(im):
        w = round(im.width * h / im.height)
        return im.resize((w, h), Image.LANCZOS)

    pa, pb = fit(pa), fit(pb)
    gap = 24
    fig = Image.new("RGB", (pa.width + pb.width + gap, h), "white")
    fig.paste(pa, (0, 0))
    fig.paste(pb, (pa.width + gap, 0))
    d = ImageDraw.Draw(fig)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
    except Exception:
        f = ImageFont.load_default()
    d.text((18, 14), "(a)", fill="black", font=f)
    d.text((pa.width + gap + 18, 14), "(b)", fill="black", font=f)
    fig.save(OUT_FIG)
    print(f"wrote {OUT_FIG} ({fig.width}x{fig.height})")


async def main():
    env = dict(os.environ, PXVIEWER_HEADLESS="1", QT_QPA_PLATFORM="offscreen")
    params = StdioServerParameters(command=PY, args=["-m", "pxviewer", "mcp"],
                                   env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as sess:
            await sess.initialize()

            print("== load 1TEC")
            await py(sess, f"""
app.load_file({PDB!r})
import time, json
session = None
for _ in range(180):
    session = app.active_model_session()
    if session is not None: break
    time.sleep(0.5)
session.wait_for_client(timeout=60)
print({MARK!r} + json.dumps({{'loaded': session is not None}}))
""")

            print("== compute hotspots (runs the validators too)")
            out = await py(sess, f"""
import json, time
mid = app._models[0]["id"]
app.compute_hotspots(mid)
t0 = time.time()
while time.time() - t0 < 600:
    if not app.job_state().get("busy"):
        break
    time.sleep(1.0)
hs = app._models[0].get("hotspots")
import numpy as np
vals = np.asarray(hs.values) if hs is not None else np.array([])
print({MARK!r} + json.dumps({{
    'computed': hs is not None,
    'n_values': int(vals.size),
    'max': float(vals.max()) if vals.size else None}}))
""")
            print("hotspots:", marked(out))

            print("== panel A: whole model + severity cloud")
            out = await py(sess, f"""
import json
session.set_background("#ffffff")
session.set_representation("cartoon", color="#d8d8d8")
app.show_hotspot_field(mid, style="cloud")
session.wait_camera_settled(timeout=30)
session.reset_view()
session.wait_camera_settled(timeout=30)
import numpy as np
cam = session.camera_state()
direction = (np.asarray(cam["position"]) - np.asarray(cam["target"])).tolist()
print({MARK!r} + json.dumps({{'cam_up': cam["up"], 'cam_dir': direction}}))
""")
            info_a = marked(out)
            UP, DIR = info_a["cam_up"], info_a["cam_dir"]
            r = await sess.call_tool("save_screenshot", {"path": OUT_A})
            print("saved A:", (r.content[0].text if r.content else r)[:120])

            print("== panel B: zoom the most convergent blob, all markups on")
            out = await py(sess, f"""
import json, numpy as np
mid = app._models[0]["id"]
entry = app._model_entry(mid)
hs = entry["hotspots"]
vals = np.asarray(hs.values, dtype=float)
xyz = session.model.get_sites_cart().as_numpy_array()
comp = {{k: np.asarray(v, dtype=float) for k, v in hs.components.items()}}
# Localized blobs: cluster the hot atoms by 8 A linkage.
hot = [int(i) for i in np.argsort(-vals) if vals[i] >= 1.0]
clusters, assigned = [], set()
for i in hot:
    if i in assigned: continue
    members, frontier = {{i}}, [i]
    while frontier:
        j = frontier.pop()
        d = np.linalg.norm(xyz[hot] - xyz[j], axis=1)
        for k, idx in enumerate(hot):
            if idx not in members and d[k] < 8.0:
                members.add(idx); frontier.append(idx)
    assigned |= members
    clusters.append(sorted(members))
clusters.sort(key=lambda c: -sum(vals[i] for i in c))
# Convergence = how evenly the blob's severity splits across checks: a blob
# one metric makes hot alone is the poor example.
def balance(c):
    shares = np.array([comp[k][c].sum() for k in sorted(comp)])
    f = shares / shares.sum()
    return float(-(f * np.log(f)).sum() / np.log(len(f)))
top = clusters[:3]
best = max(top, key=balance)
centroid = xyz[best].mean(axis=0).tolist()
hier = session.model.get_hierarchy()
atoms = list(hier.atoms())
residues = sorted({{(a.parent().parent().parent().id.strip(),
                     a.parent().parent().resid().strip())
                   for a in (atoms[i] for i in best)}})
shares = {{k: round(float(comp[k][best].sum()), 1) for k in sorted(comp)}}
# Panel B is a diagram of the blob, so ink means one thing: the model is a
# neutral-gray stick trace of the CONTIGUOUS loop spanning the flagged
# residues (a molecule the eye can follow), and every saturated color in the
# frame is validation markup. One rep on the loop only — nothing else of the
# model is drawn, so no clip sphere is needed.
chain = residues[0][0]
nums = [int(r) for c, r in residues if c == chain]
loop = session.select_by(
    selection=f"chain {{chain}} and resseq {{min(nums)}}:{{max(nums)}}")
loop_xyz = xyz[np.asarray(loop.indices)]
session.set_representation("ball_and_stick", color="#c4c4c4", on=loop)
app.set_model_sphere(mid, "off")
app.show_hotspot_field(mid, on=False)   # cloud is panel A's job
# Same orientation as panel A, dollied into the loop: readers see the same
# view, closer.
center = loop_xyz.mean(axis=0).tolist()
direction = (-np.asarray({DIR})); direction = (direction / np.linalg.norm(direction)).tolist()
for _ in range(2):
    session.orient_camera(center, {UP}, direction, {RADIUS_B})
    session.wait_camera_settled(timeout=30)
cam = session.camera_state(timeout=30)
# Markup restricted to the loop: the validators mark the whole model, and a
# marker whose residue is not drawn is an orphan shape hanging in white space.
def near(pts, r):
    pts = np.asarray(pts, float).reshape(-1, 3)
    return np.linalg.norm(pts[:, None] - loop_xyz[None], axis=2).min(axis=1) < r
def on_loop(p):
    q, k = dict(p), p["kind"]
    if k == "vectors":
        q["segments"] = [s for s in p["segments"] if near(s, 1.6).all()]
    elif k == "dots":
        q["points"] = [x for x in p["points"] if near([x], 1.6)[0]]
    elif k == "balls":
        q["balls"] = [b for b in p["balls"] if near([b[0]], 1.6)[0]]
    elif k == "triangles":
        q["triangles"] = [t for t in p["triangles"] if near(t, 3.0).all()]
    return q if any(q.get(f) for f in ("segments", "points", "balls", "triangles")) else None
from pxviewer import validation
from pxviewer.live import PROBE_CLASHES
CLASH_BEADS_CHANNEL = 60   # clear of the validators' channels (10+)
drawn = {{}}
for key, res in (entry.get("validation") or {{}}).items():
    prims = [q for q in map(on_loop, res.markup) if q]
    session.show_markup(validation.channel_for(key), prims)
    if prims:
        drawn[key] = sorted({{q.get("name") or key for q in prims}})
# Probe clash dots only (channel 1) — the contacts channel is a dense dot
# surface that would bury the panel. Memoized by the hotspot run.
analysis = entry.get("analysis")
if analysis is not None:
    _contacts, clashes = analysis.probe_dots_split(use_hydrogens=False)
    clashes = [c for c in clashes if near([c[0]], 2.0)[0]]
    # Drawn as markup beads, not on the probe point-cloud channel: a clash is
    # a few dozen dots in under an Angstrom, and at point size it is too faint
    # to find among the other markup.
    session.clear_probe_dots(channel=PROBE_CLASHES)
    session.show_markup(CLASH_BEADS_CHANNEL, [{{
        "kind": "dots", "name": "clash", "color": [255, 60, 150],
        "points": [list(c[0]) for c in clashes]}}] if clashes else [])
    drawn["clash_dots"] = len(clashes)
session.wait_camera_settled(timeout=30)
# Residue names are typeset in 2-D by compose(): an in-scene label is a 3-D
# object — it shrinks with depth and hides behind nearer geometry. Hand over
# each flagged residue's CA in normalized viewport coordinates.
pos, tgt = np.asarray(cam["position"], float), np.asarray(cam["target"], float)
f = (tgt - pos) / np.linalg.norm(tgt - pos)
rt = np.cross(f, np.asarray(cam["up"], float)); rt /= np.linalg.norm(rt)
up = np.cross(rt, f)
t = np.tan(cam["fov"] / 2.0)
aspect = cam["viewport"]["width"] / cam["viewport"]["height"]
labels = {{}}
for c, r in residues:
    ca = session.select_by(selection=f"chain {{c}} and resseq {{r}} and name CA")
    i = ca.indices[0]
    d = xyz[i] - pos
    z = float(d @ f)
    name = atoms[i].parent().resname.strip().capitalize() + r
    labels[name] = [0.5 + float(d @ rt) / (z * t * aspect) / 2,
                    0.5 - float(d @ up) / (z * t) / 2]
print({MARK!r} + json.dumps({{'residues': residues, 'shares': shares,
    'sum_severity': round(float(vals[best].sum()), 1), 'drawn': drawn,
    'labels': labels}}))
""")
            info_b = marked(out)
            print("panel B:", info_b)
            r = await sess.call_tool("save_screenshot", {"path": OUT_B})
            print("saved B:", (r.content[0].text if r.content else r)[:120])

    label_panel(OUT_B, info_b.get("labels") or {})
    compose()


asyncio.run(main())
