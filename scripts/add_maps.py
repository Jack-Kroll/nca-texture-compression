"""Attach a trained maps rule to a material file and show the result lit.

Usage: python scripts/add_maps.py NAME MAPS_RUN
Rewrites materials/NAME.nca as layout + refine + maps, and writes
results/NAME_maps.jpg: top row the reference (colour, normal, roughness, lit),
bottom row the grown material.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from nca import export
from nca.data import load_image
from nca.render import grow_maps, grow_material, lit, native_grid, quality_for

name, run = sys.argv[1], sys.argv[2]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
blob = open(f"materials/{name}.nca", "rb").read()
rules = export.unpack_all(blob, dev)
keep = len(blob)
if any(r["scale"] == 1 for r in rules[1:]):  # replace an existing maps rule
    off = 0
    for r in rules:
        nxt = export.unpack(blob, off)[1]
        if r["scale"] == 1 and off:
            keep = off
            break
        off = nxt
blob = blob[:keep] + open(f"runs/{run}/{run}.nca", "rb").read()
open(f"materials/{name}.nca", "wb").write(blob)
rules = export.unpack_all(blob, dev)
info = json.load(open(f"runs/{run}/run.json"))["info"]


def pil(t):
    t = t.expand(3, -1, -1) if t.shape[0] == 1 else t
    return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8))


S = 512
ref = [load_image(info[k], S).to(dev) for k in ("image", "normal", "rough")]
ref[2] = ref[2][:1]
q = quality_for(rules, S)
albedo, _ = grow_material(rules, native_grid(rules), 1, dev, quality=q)
normal, rough = grow_maps(rules, albedo, q, seed=1)
estimated = "pbr_estimated" in info["normal"]  # no real maps: the top row shows the guess the rule learned from
ref_label = "Estimated" if estimated else "Reference"
rows = [(ref_label, ref + [lit(*ref)]), (f"Grown from {len(blob):,} bytes", [albedo, normal, rough, lit(albedo, normal, rough)])]
pad, head, D = 8, 28, 384
font = ImageFont.load_default(size=18)
fig = Image.new("RGB", (4 * (D + pad) + pad, 2 * (D + head + pad) + pad), (24, 24, 24))
d = ImageDraw.Draw(fig)
for r, (label, maps) in enumerate(rows):
    for c, (m, what) in enumerate(zip(maps, ("colour", "normal", "roughness", "lit from the upper left"))):
        x, y = pad + c * (D + pad), pad + r * (D + head + pad)
        title = "Photo: colour" if estimated and r == 0 and c == 0 else f"{label}: {what}"
        d.text((x, y), title, fill=(255, 255, 255), font=font)
        fig.paste(pil(m).resize((D, D), Image.LANCZOS), (x, y + head))
fig.save(f"results/{name}_maps.jpg", quality=90)
print(f"materials/{name}.nca: {len(blob)} bytes; wrote results/{name}_maps.jpg")
