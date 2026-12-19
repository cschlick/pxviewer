"""Drive the map-model agreement / local resolution figure through a REAL MCP client.

Spawns `python -m pxviewer mcp` (fresh process, current code) and
talks MCP/stdio — only the `python` + `save_screenshot` tool surface, exactly
what an external MCP client sees.

The worked example is the local-resolution tutorial's: p53 bound to the
nucleosome (PDB 9R04, EMD-53478), a reconstruction quoted at 4.2 A whose
periphery is markedly softer than its core.

Panel A: the model as a cartoon colored by per-residue map-model correlation
(cctbx's mmtbx.maps.correlation, computed against the paired map).
Panel B: the same view of the map itself, its surface colored by local
resolution computed from the two deposited half-maps.
The two color bars are typeset in 2-D by compose() from the ranges the app
reports, so the legend cannot drift from what was drawn.
Prints progress.

Unlike the model-only figures this one runs the real desktop windows, not the
headless page: software WebGL takes longer than the capture timeout to draw a
256^3 isosurface, so the headless screenshot of the map never comes back.
Set PXVIEWER_FIG_HEADLESS=1 to try it anyway.
"""
import asyncio
import json
import os
import tempfile
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PY = "/opt/homebrew/Caskroom/miniforge/base/envs/pxviewer/bin/python"
ROOT = "/Users/user/software/pxviewer"
PDB_ID, EMDB = "9r04", "53478"
TMP = os.environ.get("PXVIEWER_FIG_TMP", tempfile.gettempdir())
OUT_A = f"{TMP}/mapmodel_cc.png"
OUT_B = f"{TMP}/mapmodel_localres.png"
OUT_FIG = f"{ROOT}/paper/fig_mapmodel.png"

MARK = "JSON::"

# Must match the app's own ramps (appcore._CC_MODEL_PALETTE, _VALUE_PALETTE):
# the bars below are drawn from these, the surfaces from the app's copies.
CC_PALETTE = ["#ec4899", "#a855f7", "#6366f1", "#3b82f6", "#2dd4bf"]
RES_PALETTE = ["#2166ac", "#67a9cf", "#d1e5f0", "#fddbc7", "#ef8a62", "#b2182b"]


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


WAIT_IDLE = """
import time
def wait_idle(limit=600):
    t0 = time.time()
    time.sleep(2.0)
    while time.time() - t0 < limit:
        if not app.job_state().get("busy") and not app.job_state().get("pending"):
            return
        time.sleep(1.0)
    raise RuntimeError("background jobs did not finish: %r" % (app.job_state(),))
"""


def _ramp(palette, n):
    """n RGB tuples linearly interpolated along a list of hex stops."""
    import numpy as np
    stops = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in palette], float)
    x = np.linspace(0, len(stops) - 1, n)
    i = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
    f = (x - i)[:, None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).round().astype("uint8")


def compose(bars):
    """Whitespace-crop both panels, match heights, add a color bar under each,
    letter (a)/(b), join."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    def font(size):
        try:
            return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
        except Exception:
            return ImageFont.load_default()

    # One crop box for both panels (the union of their ink): they were taken
    # through the same camera, and cropping each to its own content would
    # shift and rescale one against the other.
    ims = [Image.open(p).convert("RGB") for p in (OUT_A, OUT_B)]
    ink = np.zeros((ims[0].height, ims[0].width), bool)
    for im in ims:
        ink |= (np.asarray(im) < 245).any(axis=-1)
    xs, ys = np.where(ink.any(axis=0))[0], np.where(ink.any(axis=1))[0]
    pad = 28
    box = (max(xs[0] - pad, 0), max(ys[0] - pad, 0),
           min(xs[-1] + 1 + pad, ims[0].width), min(ys[-1] + 1 + pad, ims[0].height))
    panels = [im.crop(box) for im in ims]
    h = panels[0].height
    gap, bar_h, bar_w, foot = 24, 26, 520, 130
    fig = Image.new("RGB", (sum(p.width for p in panels) + gap, h + foot), "white")
    d = ImageDraw.Draw(fig)
    f_letter, f_tick, f_title = font(34), font(26), font(28)
    x = 0
    for panel, letter, bar in zip(panels, "ab", bars):
        fig.paste(panel, (x, 0))
        d.text((x + 18, 14), f"({letter})", fill="black", font=f_letter)
        bx, by = x + (panel.width - bar_w) // 2, h + 8
        strip = np.repeat(_ramp(bar["palette"], bar_w)[None], bar_h, axis=0)
        fig.paste(Image.fromarray(strip, "RGB"), (bx, by))
        d.rectangle([bx, by, bx + bar_w - 1, by + bar_h - 1], outline=(60, 60, 60))
        lo, hi = bar["domain"]
        for t in bar["ticks"]:
            tx = bx + (t - lo) / (hi - lo) * (bar_w - 1)
            d.line([tx, by + bar_h, tx, by + bar_h + 7], fill=(60, 60, 60), width=2)
            d.text((tx, by + bar_h + 10), bar["fmt"].format(t), fill=(40, 40, 40),
                   font=f_tick, anchor="ma")
        d.text((bx + bar_w / 2, by + bar_h + 46), bar["title"], fill=(40, 40, 40),
               font=f_title, anchor="ma")
        x += panel.width + gap
    fig.save(OUT_FIG)
    print(f"wrote {OUT_FIG} ({fig.width}x{fig.height})")


async def main():
    if os.environ.get("PXVIEWER_FIG_HEADLESS"):
        env = dict(os.environ, PXVIEWER_HEADLESS="1", QT_QPA_PLATFORM="offscreen")
    else:
        env = dict(os.environ, QT_QPA_PLATFORM="cocoa")
    params = StdioServerParameters(command=PY, args=["-m", "pxviewer", "mcp"],
                                   env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as sess:
            await sess.initialize()

            print("== fetch 9R04 + EMD-53478, compute local resolution")
            out = await py(sess, WAIT_IDLE + f"""
import json
app.fetch_and_compute_resolution(pdb_id={PDB_ID!r}, emdb_number={EMDB!r},
                                 with_model=True, color=True, reuse_existing=True)
wait_idle()
mid = app._models[0]["id"]
full = next(v for v in app._volumes if v.get("resolution_map"))
vid = full["id"]
# Pair before anything is photographed: pairing rebuilds the model's session,
# and both panels must be taken through one camera to be comparable.
app.pair_model_with_map(mid, vid)
wait_idle()
session = app.session_for(mid)
session.set_background("#ffffff")
app.set_model_representation(mid, "cartoon")
app.reset_view()
session.wait_camera_settled(timeout=30)
cam = session.camera_state(timeout=30)
print({MARK!r} + json.dumps({{'model': mid, 'map': vid, 'cam': cam,
    'volumes': [(v['id'], v['name']) for v in app._volumes]}}))
""", timeout=900)
            info = marked(out)
            cam_literal = json.dumps(info.pop("cam"))
            print("loaded:", info)

            print("== panel B: map surface colored by local resolution")
            out = await py(sess, f"""
import json, numpy as np
cam = json.loads({cam_literal!r})
app.set_model_visible(mid, False)
# The default range is fitted to the whole box, solvent included; fit it to
# what the contour actually shows so the ramp spans the visible particle.
app.fit_localres_domain(vid)
wait_idle()
session.set_camera(cam)
session.wait_camera_settled(timeout=30)
ap = app.volume_appearance(vid)
print({MARK!r} + json.dumps({{'domain': list(app._volume_entry(vid)["localres_domain"]),
    'iso': ap['iso'], 'downsample': ap['downsample']}}))
""", timeout=600)
            info_b = marked(out)
            print("panel B:", info_b)
            r = await sess.call_tool("save_screenshot", {"path": OUT_B})
            print("saved B:", (r.content[0].text if r.content else r)[:120])

            print("== panel A: model colored by map-model CC, same camera")
            out = await py(sess, f"""
import json, numpy as np
cam = json.loads({cam_literal!r})
# Model back first, map off second. Hiding the map while the model is hidden
# does not stick: the hide lands on the placeholder session, and re-showing the
# model replays its own (still visible) colored surface.
app.set_model_visible(mid, True)
app.set_volume_visible(vid, False)
app.set_model_color(mid, "mapcc")
wait_idle()
session.set_camera(cam)
session.wait_camera_settled(timeout=30)
attr = app._model_entry(mid).get("attribute") or {{}}
vals = np.asarray(attr.get("values", []), float)
fin = vals[np.isfinite(vals)]
print({MARK!r} + json.dumps({{'domain': list(attr.get("domain") or []),
    'n': int(fin.size), 'mean': float(fin.mean()) if fin.size else None,
    'pct': np.percentile(fin, [2, 25, 50, 75, 98]).round(3).tolist() if fin.size else None}}))
""", timeout=900)
            info_a = marked(out)
            print("panel A:", info_a)
            r = await sess.call_tool("save_screenshot", {"path": OUT_A})
            print("saved A:", (r.content[0].text if r.content else r)[:120])

    lo, hi = info_b["domain"]
    # End values plus the whole Angstroms between, dropping any that would
    # collide with an end label.
    room = 0.12 * (hi - lo)
    res_ticks = [lo] + [float(t) for t in range(int(lo) + 1, int(hi) + 1)
                        if t - lo > room and hi - t > room] + [hi]
    compose([
        dict(palette=CC_PALETTE, domain=tuple(info_a["domain"]),
             ticks=[0.0, 0.25, 0.5, 0.75, 1.0], fmt="{:.2f}",
             title="map-model correlation"),
        dict(palette=RES_PALETTE, domain=(lo, hi), ticks=res_ticks,
             fmt="{:.1f}", title="local resolution (Å)"),
    ])


if __name__ == "__main__":
    asyncio.run(main())
