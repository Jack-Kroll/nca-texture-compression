"""Experiment (2026-12-06): a material whose rules were told where the outlines of the photo's things are
(train.py and train_refine.py --paths cells), grown with those outlines moved to new places. The same for a
material told where the lines between its slabs are (--paths slabs; nca/slabs.py): the script reads which of
the two it is from the material's rules.

    python scripts/layout_picture.py NAME [--seeds 3]

Reads runs/NAME_layout and runs/NAME_refine; writes results/NAME_cells.jpg: the photo, then textures grown from
layouts the layout rule made for the photo's own outlines shifted by a random whole number of layout cells (so
the things are where the photo's were, moved; the colours, the variation map and everything else are new). This
is the best case for the idea: real outlines. Laying outlines out afresh by formula is the next step, only worth
taking if this looks right.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from PIL import Image, ImageDraw

from nca import export
from nca.cells import cell_channels, find_cells, measure_cells
from nca.data import load_image, looks_tileable
from nca.paths import Guide
from nca.render import grow_layout, refine_batch

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--formula", action="store_true", help="outlines laid out afresh by formula (nca.cells.cell_channels) instead of the photo's own, moved")
p.add_argument("--wide", type=int, default=1, help="with --formula: grow a surface this many photos wide (shown shrunk)")
p.add_argument("--round", type=float, default=0.2, help="with --formula, for outlines: how far corners are rounded off, in squares of the grid (0.2 = as trained files are decoded)")
p.add_argument("--spread", type=float, default=None, help="with --formula, for outlines: use this spread of sizes instead of the photo's")
p.add_argument("--tag", default="", help="added to the picture's name")
a = p.parse_args()
dev = os.environ.get("NCA_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
load = lambda kind: export.unpack(open(f"runs/{a.name}_{kind}/{a.name}_{kind}.nca", "rb").read(), device=dev)[0]
lrule, rrule = load("layout"), load("refine")
info = json.load(open(f"runs/{a.name}_refine/run.json"))["info"]
image, top, levels, steps = info["image"], info["top"], info["levels"], info["steps_out"]
base = top >> levels
tiles = info["tileable"]
slabs, blobs = getattr(rrule["model"], "slabs", None), getattr(rrule["model"], "blobs", None)
if blobs:
    from nca.blobs import blob_channels, find_blobs
    segs, laid = find_blobs(image)
    marks = Guide(image, base, tiles, paths=segs, extra=laid["inside"], given=laid["within"])
elif slabs:
    from nca.slabs import find_slabs, slab_channels
    segs, laid = find_slabs(image)
    marks = Guide(image, base, tiles, paths=segs, extra=laid["shade"])
else:
    pts, laid = find_cells(image)
    marks = Guide(image, base, tiles, paths=[np.stack([q, q]) for q in pts], extra=laid["shade"])
    cells = measure_cells(laid)
lrule["model"].rare = rrule["model"].rare = marks.channels
kind = "blobs" if blobs else "slabs" if slabs else "cells"
tag = (f"{kind}_formula" + (f"_{a.wide}wide" if a.wide > 1 else "") if a.formula else kind) + a.tag
rrule["model"].period = base
out = [load_image(image, top)]
with torch.no_grad():
    for s in range(1, a.seeds + 1):
        sp = marks.new(torch.Generator().manual_seed(s))
        grid = base * a.wide
        formula = (lambda size, scale: blob_channels(blobs, size, base, scale, salt=s, wrap=a.wide)) if blobs else (lambda size, scale: slab_channels(slabs, size, base, scale, salt=s, wrap=a.wide)) if slabs else (lambda size, scale: cell_channels(cells if a.spread is None else (cells[0], a.spread), size, base, scale, salt=s, wrap=a.wide, round_=a.round))
        chan = formula if a.formula else (lambda size, scale: marks.at(sp, size, scale, (0, 0), tiles))
        img = grow_layout(lrule, grid, s, dev, extra=chan(grid, 1))[None]
        below = None
        for k in range(levels):
            torch.manual_seed(s + 1000 * k)
            ex = chan(img.shape[-1] * 2, 2 << k)[None]
            img, below = refine_batch(rrule["model"], img, k, steps, below, state=True, depth=k, extra=ex)
        out.append(img[0].cpu())
V, pad = 512, 8
sheet = Image.new("RGB", (len(out) * (V + pad) + pad, V + 30 + pad), (22, 22, 22))
d = ImageDraw.Draw(sheet)
for i, t in enumerate(out):
    im = Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).resize((V, V), Image.LANCZOS)
    sheet.paste(im, (pad + i * (V + pad), 30))
    what = f"things laid out by formula {tuple(blobs)}" if blobs else f"lines laid out by formula {tuple(slabs)}" if slabs else f"outlines laid out by formula ({cells[0]} across a photo, size spread {cells[1] if a.spread is None else a.spread:.2f}, corners rounded {a.round})"
    how = what + (f", {a.wide} photos wide" if a.wide > 1 else "") if a.formula else f"the photo's {'things' if blobs else 'lines' if slabs else 'outlines'} moved"
    d.text((pad + i * (V + pad), 8), "Photo" if i == 0 else f"Grown, {how}, seed {i}", fill=(235, 235, 235))
    if i == 1:
        Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(f"results/{a.name}_{tag}_1.jpg", quality=90)
sheet.save(f"results/{a.name}_{tag}.jpg", quality=90)
print(f"wrote results/{a.name}_{tag}.jpg (" + (f"{laid['count']} things" if blobs else f"{laid['lines']} course lines, {laid['joints']} joints" if slabs else f"{laid['count']} things about {laid['width']:.0f} px across") + ")")
