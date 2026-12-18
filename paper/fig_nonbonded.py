"""Drive the 4INS cross-symmetry nonbonded figure through a REAL MCP client.

Spawns `python -m pxviewer mcp` (fresh process, current code, headless) and
talks MCP/stdio — only the `python` + `save_screenshot`/`status` tool surface,
exactly what an external MCP client sees. Prints progress; ~2-4 min.
"""
import asyncio
import json
import os
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PY = "/opt/homebrew/Caskroom/miniforge/base/envs/pxviewer/bin/python"
ROOT = "/Users/user/software/pxviewer"
PDB = f"{ROOT}/paper/fig_xsym/4ins.pdb"
OUT_A = "/tmp/nb_asu.png"
OUT_B = "/tmp/nb_xsym.png"
OUT_FIG = f"{ROOT}/paper/fig_nonbonded.png"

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

            print("== load 4INS")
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

            print("== site + style + panel A")
            out = await py(sess, f"""
import json, numpy as np
model = session.model
xyz = model.get_sites_cart().as_numpy_array()
zn_i = session.select_by(selection="chain B and resseq 101 and element ZN").indices[0]
zn = xyz[zn_i].tolist()
session.set_background("#ffffff")
session.set_representation("ball_and_stick", opacity=0.5)
sel_zn = session.select_by(selection="element ZN")
session.add_representation("spacefill", on=sel_zn, color="#9c8bd4",
                           params={{"sizeFactor": 0.55}})
session.add_representation("ball_and_stick",
    on=session.select_by(selection="chain B and resseq 10 and resname HIS"))
mid = app._models[0]["id"]          # observational: the loaded tree's id
# Down the threefold axis, up-vector toward the ASU His NE2 (fig_xsym's frame).
ne2_b = xyz[session.select_by(
    selection="chain B and resseq 10 and name NE2").indices[0]]
up = ne2_b - np.asarray(zn)
up[2] = 0.0
up = (up / np.linalg.norm(up)).tolist()
# The page's own post-build fit can still be in flight — settle, orient, settle
# again, then anchor the view sphere on the confirmed target.
session.wait_camera_settled(timeout=20)
session.orient_camera(zn, up, [0.0, 0.0, 1.0], 7.5)
session.wait_camera_settled(timeout=20)
session.orient_camera(zn, up, [0.0, 0.0, 1.0], 7.5)  # re-assert if the fit ate it
session.wait_camera_settled(timeout=20)
app.set_model_sphere(mid, "view", 9.0)    # sphere follows the camera target
rows = session.set_nonbonded(selection=[int(zn_i)])
cross = [r for r in rows if r["op"]]
print({MARK!r} + json.dumps({{'zn_i': int(zn_i), 'zn': zn, 'rows': len(rows),
                             'cross': len(cross)}}))
""")
            info = marked(out)
            zn, zn_i = info["zn"], info["zn_i"]
            print("panel A:", info)
            r = await sess.call_tool("save_screenshot", {"path": OUT_A})
            print("saved A:", r.content[0].text if r.content else r)

            print("== materialize mates + panel B")
            out = await py(sess, f"""
import json, time
out = app.show_symmetry_mates(around=[{zn_i}])
for _ in range(120):
    if not session.reloading: break
    time.sleep(0.5)
session.wait_for_client(timeout=90)
# The ghost residues draw like ASU atoms under the base rep — restyle them so
# "which atoms are symmetry copies" is legible (fig_xsym's steel-gray).
session.add_representation("ball_and_stick",
    on=session.select_by(selection="symmetry_mate"),
    color="#8b98a9", opacity=0.9)
_ne2 = xyz[session.select_by(
    selection="chain B and resseq 10 and name NE2").indices[0]]
_up = _ne2 - np.asarray(zn); _up[2] = 0.0
_up = (_up / np.linalg.norm(_up)).tolist()
# The reload's own post-build fit can still be in flight — settle first, then
# orient, then re-anchor the view sphere on the recovered target.
session.wait_camera_settled(timeout=20)
session.orient_camera(zn, _up, [0.0, 0.0, 1.0], 7.5)
session.wait_camera_settled(timeout=20)
app.set_model_sphere(mid, "view", 9.0)
rows = session.set_nonbonded(selection=[{zn_i}])
session.wait_camera_settled(timeout=20)
cross = [r for r in rows if r["op"]]
session.wait_camera_settled(timeout=20)
print({MARK!r} + json.dumps({{'mates': out["ghosts"], 'rows': len(rows),
                             'cross': cross, 'nonbonded': len(session.nonbonded())}}))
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
cw, ch, pad, lh = 900, 700, 18, 46
canvas = Image.new("RGB", (2 * cw + 3 * pad, ch + lh + 2 * pad), "white")
d = ImageDraw.Draw(canvas)
try: font = ImageFont.truetype("Helvetica.ttc", 30)
except OSError: font = ImageFont.load_default()
for i, (im, lab) in enumerate((
        (pa, "(a) nonbonded contacts — asymmetric unit"),
        (pb, "(b) + threefold mates — cross-symmetry contacts"))):
    im.thumbnail((cw, ch))
    x = pad + i * (cw + pad)
    d.text((x, pad), lab, fill="black", font=font)
    canvas.paste(im, (x + (cw - im.width) // 2,
                      pad + lh + (ch - im.height) // 2))
canvas.save({OUT_FIG!r})
print("composed ->", {OUT_FIG!r})
""")
    print("done:", OUT_FIG)


asyncio.run(main())
