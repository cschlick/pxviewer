"""Drive the 1YCC Met80-Fe manual-bond figure through a REAL MCP client.

Spawns `python -m pxviewer mcp` (fresh process, current code, headless) and
talks MCP/stdio — only the `python` + `save_screenshot`/`status` tool surface,
exactly what an external MCP client sees.

Panel A: the cytochrome c distal axial site — Met80 SD sits 2.35 A from the
heme iron and cctbx default interpretation leaves it a *nonbonded* contact
(no bond proxy). Panel B: the same site after authoring a bond edit
(`app.add_edit_from_selection(mid, "bond", atoms=[...])` — the call the
Restraint-edits Bond button makes): both atoms selected (green) and the
custom restraint drawn as a dashed line. Prints progress; ~2-4 min.
"""
import asyncio
import json
import os
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PY = "/opt/homebrew/Caskroom/miniforge/base/envs/pxviewer/bin/python"
ROOT = "/Users/user/software/pxviewer"
PDB = f"{ROOT}/paper/fig_metfe/1ycc.pdb"
OUT_A = "/tmp/metfe_nobond.png"
OUT_B = "/tmp/metfe_bond.png"
OUT_FIG = f"{ROOT}/paper/fig_metfe.png"

MARK = "JSON::"


def unwrap(r):
    """Tool result -> (stdout, error or None). python() returns a dict-ish text."""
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


async def py(sess, code, timeout=180):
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


async def main():
    env = dict(os.environ, PXVIEWER_HEADLESS="1", QT_QPA_PLATFORM="offscreen")
    params = StdioServerParameters(command=PY, args=["-m", "pxviewer", "mcp"],
                                   env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as sess:
            await sess.initialize()
            tools = await sess.list_tools()
            print("tools:", sorted(t.name for t in tools.tools))

            print("== load 1YCC")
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

            print("== site + style + panel A (no bond)")
            out = await py(sess, f"""
import json, numpy as np
model = session.model
xyz = model.get_sites_cart().as_numpy_array()
fe_i = session.select_by(selection="resname HEC and name FE").indices[0]
sd_i = session.select_by(selection="resseq 80 and resname MET and name SD").indices[0]
fe = xyz[fe_i].tolist()
sd = xyz[sd_i].tolist()
# Pre-edit sanity: the pair is a nonbonded contact, not a bond proxy.
geom = model.get_restraints_manager().geometry
pp = geom.pair_proxies(model.get_sites_cart())
pair = frozenset((fe_i, sd_i))
bonded = any(frozenset(map(int, p.i_seqs)) == pair for p in pp.bond_proxies.simple)
nbed = any(frozenset(map(int, p.i_seqs)) == pair for p in pp.nonbonded_proxies.simple)
session.set_background("#ffffff")
session.set_representation("ball_and_stick", opacity=0.35)
site = session.select_by(
    selection="residues_within(6, resname HEC) or resname HEC")
session.add_representation("ball_and_stick", on=site)
session.add_representation("spacefill",
    on=session.select_by(selection="element FE"), color="#8c564b",
    params={{"sizeFactor": 0.45}})
session.add_representation("spacefill",
    on=session.select_by(selection="resseq 80 and name SD"), color="#e6c23a",
    params={{"sizeFactor": 0.45}})
mid = app._models[0]["id"]
# Fe centered, up-vector along SD->Fe so the gap reads horizontally.
up = np.asarray(sd) - np.asarray(fe)
up = (up / np.linalg.norm(up)).tolist()
session.wait_camera_settled(timeout=20)
session.orient_camera(fe, up, [0.0, 0.0, 1.0], 8.0)
session.wait_camera_settled(timeout=20)
session.orient_camera(fe, up, [0.0, 0.0, 1.0], 8.0)
session.wait_camera_settled(timeout=20)
app.set_model_sphere(mid, "view", 10.0)
session.wait_camera_settled(timeout=20)
cam = session.camera_state()    # stashed; restored verbatim for panel B
print({MARK!r} + json.dumps({{'fe_i': int(fe_i), 'sd_i': int(sd_i),
    'fe': fe, 'sd': sd,
    'dist': float(np.linalg.norm(xyz[sd_i]-xyz[fe_i])),
    'bonded': bonded, 'nonbonded': nbed}}))
""")
            info = marked(out)
            fe, sd = info["fe"], info["sd"]
            fe_i, sd_i = info["fe_i"], info["sd_i"]
            print("panel A:", info)
            r = await sess.call_tool("save_screenshot", {"path": OUT_A})
            print("saved A:", r.content[0].text if r.content else r)

            print("== select the pair + author the bond edit + panel B")
            out = await py(sess, f"""
import json, time, numpy as np
# The two-atom pick the Bond button reads: same result as click + shift-click.
app.select_by_expression(
    "(resseq 80 and resname MET and name SD) or (resname HEC and name FE)")
out = app.add_edit_from_selection(mid, "bond", atoms=[{sd_i}, {fe_i}])
for _ in range(120):
    if not session.reloading: break
    time.sleep(0.5)
session.wait_for_client(timeout=90)
# Restyle AFTER the reload — the retopologize replays the rep spec and the
# pre-edit layering (dim base + context rep) doesn't come back legibly.
# Re-asserting the selection rebuilds highlight + context rep on the fresh
# structure — the same state the GUI shows once the reload settles.
app.select_by_expression(
    "(resseq 80 and resname MET and name SD) or (resname HEC and name FE)",
    focus=False, clip=False)   # highlight only — camera restore comes after
session.set_representation("ball_and_stick", opacity=0.35)
site = session.select_by(
    selection="residues_within(6, resname HEC) or resname HEC")
session.add_representation("ball_and_stick", on=site)
session.add_representation("spacefill",
    on=session.select_by(selection="element FE"), color="#8c564b",
    params={{"sizeFactor": 0.45}})
session.add_representation("spacefill",
    on=session.select_by(selection="resseq 80 and name SD"), color="#e6c23a",
    params={{"sizeFactor": 0.45}})
# Restore panel A's exact camera — matched framing across the reload.
session.wait_camera_settled(timeout=20)
session.set_camera(cam)
session.wait_camera_settled(timeout=20)
session.set_camera(cam)         # re-assert if the page's post-build fit ate it
session.wait_camera_settled(timeout=20)
app.set_model_sphere(mid, "view", 10.0)
session.wait_camera_settled(timeout=20)
print({MARK!r} + json.dumps({{'edit': out, 'reloaded': True}}))
""")
            info_b = marked(out)
            print("panel B:", info_b)
            r = await sess.call_tool("save_screenshot", {"path": OUT_B})
            print("saved B:", r.content[0].text if r.content else r)

            print("== compose")
            await py(sess, f"""
from PIL import Image, ImageDraw, ImageFont
import numpy as np
def trim(p):
    im = Image.open(p).convert("RGB")
    a = np.asarray(im)
    m = (a < 245).any(axis=-1)
    if not m.any(): return im
    rs, cs = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
    return im.crop((cs[0], rs[0], cs[-1] + 1, rs[-1] + 1))
pa, pb = trim({OUT_A!r}), trim({OUT_B!r})
h = max(pa.height, pb.height)
def fit(im):
    if im.height == h: return im
    w = int(im.width * h / im.height)
    return im.resize((w, h), Image.LANCZOS)
pa, pb = fit(pa), fit(pb)
gap = 16
fig = Image.new("RGB", (pa.width + pb.width + gap, h), "white")
fig.paste(pa, (0, 0)); fig.paste(pb, (pa.width + gap, 0))
d = ImageDraw.Draw(fig)
try:
    f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
except Exception:
    f = ImageFont.load_default()
d.text((pa.width // 2 - 12, 8), "A", fill="black", font=f)
d.text((pa.width + gap + pb.width // 2 - 12, 8), "B", fill="black", font=f)
fig.save({OUT_FIG!r})
print({MARK!r} + json.dumps({{'fig': {OUT_FIG!r}, 'size': fig.size}}))
""")
            print("done:", OUT_FIG)


if __name__ == "__main__":
    asyncio.run(main())
