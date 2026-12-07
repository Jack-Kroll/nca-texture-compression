"""Join a layout rule and a refine (or detail) rule into one material file, and show it.

Usage: python scripts/make_material.py NAME LAYOUT_RUN SECOND_RUN [--grid 64]
Writes materials/NAME.nca and two figures:
  results/NAME_material.jpg  original | three seeds
  results/NAME_quality.jpg   one seed at every quality level, same spot zoomed in
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from nca import export
from nca.render import grow_material, native_grid, quality_for

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("layout_run")
p.add_argument("second_run")
p.add_argument("--grid", type=int, default=None, help="layout size; default: the size that covers the photo's area")
a = p.parse_args()

blob = b"".join(open(f"runs/{r}/{r}.nca", "rb").read() for r in (a.layout_run, a.second_run))
os.makedirs("materials", exist_ok=True)
open(f"materials/{a.name}.nca", "wb").write(blob)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
rules = export.unpack_all(blob, dev)
info = json.load(open(f"runs/{a.second_run}/run.json"))["info"]
levels = rules[1]["model"].levels  # 0 for a one-jump detail rule
a.grid = a.grid or native_grid(rules)
font, small = ImageFont.load_default(size=18), ImageFont.load_default(size=14)
pad, head = 8, 44


def pil(t):
    return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8))


def sheet(panels, out):
    w, h = panels[0][2].size
    fig = Image.new("RGB", (len(panels) * (w + pad) + pad, head + h + pad), (24, 24, 24))
    d = ImageDraw.Draw(fig)
    for i, (label, sub, im) in enumerate(panels):
        x = pad + i * (w + pad)
        fig.paste(im, (x, head))
        d.text((x, 4), label, fill=(255, 255, 255), font=font)
        d.text((x, 25), sub, fill=(170, 170, 170), font=small)
    fig.save(out, quality=92)
    print("wrote", out)


# --- figure 1: original next to three seeds, at 512 px
q512 = quality_for(rules, 512, a.grid)
S = 512
panels = [("Original", f"{S * S * 3 // 1024} KB raw", Image.open(info["image"]).convert("RGB").resize((S, S), Image.LANCZOS))]
for seed in (1, 2, 3):
    img, _ = grow_material(rules, a.grid, seed, dev, quality=q512)
    panels.append((f"Grown, seed {seed}", f"{len(blob)} bytes", pil(img)))
sheet(panels, f"results/{a.name}_material.jpg")

# --- figure 2: the same spot at each quality level
if levels:
    img, lay = grow_material(rules, a.grid, 1, dev, quality=0)
    panels = [("Layout", f"{a.grid} px", pil(lay))]
    for q in range(1, levels + 1):
        img, _ = grow_material(rules, a.grid, 1, dev, quality=q)
        panels.append((f"Quality {q}", f"{img.shape[-1]} px", pil(img)))
    zoomed = []
    for label, sub, im in panels:
        n = im.size[0] // 4  # top-left sixteenth of the texture, shown at the same size
        zoomed.append((label, sub + ", same spot enlarged", im.crop((0, 0, n, n)).resize((384, 384), Image.NEAREST)))
    sheet(zoomed, f"results/{a.name}_quality.jpg")
    pil(img).save(f"results/{a.name}_{img.shape[-1]}.jpg", quality=90)
refs = json.load(open("materials/refs.json")) if os.path.exists("materials/refs.json") else {}
refs[a.name] = info["image"]
json.dump(refs, open("materials/refs.json", "w"), indent=1, sort_keys=True)
print(f"materials/{a.name}.nca: {len(blob)} bytes")
