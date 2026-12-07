"""Material files against each other at 1,024 px: quality, time, and a lit picture.

Usage: python scripts/compare_files.py IMAGE OUT.jpg [--maps NORMAL ROUGH] "Label=FILE.nca" ...

Each file is grown as a decoder grows it (nca.render.grow_material and grow_maps: any one-pass decoders in the
file are used), three seeds. Printed: the six measures of nca.metric.report_fine for the colour (1.0 = as far from
the photo as the photo's parts are from each other), and the seconds for colour and for maps in PyTorch on this
machine (best of three after a warm-up). With --maps and the photo's own normal and roughness maps, also how far
each file's maps are from them as textures (256-px tiles, over the same among the photo's own tiles), on the file's
own grown colour. Picture, a 384-px window at 1:1: colour above, lit below.
"""
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from nca import export
from nca.data import load_image
from nca.loss import Features
from nca.metric import ResFeatures, dist, report_fine
from nca.render import grow_maps, grow_material, lit, native_grid

dev = os.environ.get("NCA_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
sync = (lambda: torch.mps.synchronize()) if dev == "mps" else (lambda: None)
image, out, items = sys.argv[1], sys.argv[2], sys.argv[3:]
feats, res = Features().to(dev), ResFeatures().to(dev)
ref_n = ref_r = None
if items[0] == "--maps":
    ref_n, ref_r, items = load_image(items[1], 1024).to(dev), load_image(items[2], 1024)[:1].to(dev).expand(3, -1, -1), items[3:]
tiles = lambda t: [t[:, y : y + 256, x : x + 256] for y in (0, 512) for x in (0, 512)]


def score(a, ref):
    pp = [dist(feats, x, y) for x, y in itertools.combinations(tiles(ref), 2)]
    gp = [dist(feats, x, y) for x in tiles(a) for y in tiles(ref)]
    return (sum(gp) / len(gp)) / (sum(pp) / len(pp))


font, pad, head, C, O = ImageFont.load_default(size=16), 8, 30, 384, 300
pil = lambda t: Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8))
cut = lambda t: t[:, O : O + C, O : O + C]
cols, numbers = [("Photo", cut(load_image(image, 1024)), None)], {}
for item in items:
    label, path = item.split("=", 1)
    blob = open(path, "rb").read()
    rules = export.unpack_all(blob, dev)
    grid = native_grid(rules)
    grow_maps(rules, grow_material(rules, grid, 0, dev, quality=4)[0], 4, 0); sync()   # warm-up
    grown, t_c, t_m, s_n, s_r = [], [], [], [], []
    for s in (1, 2, 3):
        sync(); t0 = time.time(); g = grow_material(rules, grid, s, dev, quality=4)[0]; sync(); t_c.append(time.time() - t0)
        t0 = time.time(); m = grow_maps(rules, g, 4, s); sync(); t_m.append(time.time() - t0)
        grown.append(g)
        if ref_n is not None and m:
            s_n.append(score(m[0], ref_n)); s_r.append(score(m[1].expand(3, -1, -1), ref_r))
        if s == 1:
            first = (g, m)
    numbers[label] = {"bytes": len(blob), "colour_s": min(t_c), "maps_s": min(t_m), "grown": report_fine(grown, image, feats, res, dev)}
    if s_n:
        numbers[label]["maps"] = {"normal": float(np.mean(s_n)), "rough": float(np.mean(s_r))}
    print(f"{label:12s} {len(blob):6d} bytes  colour {min(t_c):.3f} s  maps {min(t_m):.3f} s  " + "  ".join(f"{k} {v:5.2f}" for k, v in numbers[label]["grown"].items())
          + (f"  | normal {np.mean(s_n):.2f}  rough {np.mean(s_r):.2f}" if s_n else ""), flush=True)
    cols.append((f"{label}: {len(blob):,} bytes, {min(t_c) + min(t_m):.2f} s", cut(first[0]), cut(lit(first[0], *first[1])) if first[1] else None))
fig = Image.new("RGB", (len(cols) * (C + pad) + pad, head + 2 * (C + pad)), (24, 24, 24))
d = ImageDraw.Draw(fig)
for i, (label, a, b) in enumerate(cols):
    x = pad + i * (C + pad)
    d.text((x, 6), label, fill=(255, 255, 255), font=font)
    fig.paste(pil(a), (x, head))
    if b is not None:
        fig.paste(pil(b), (x, head + C + pad))
fig.save(out, quality=92)
json.dump(numbers, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
print("wrote", out)
