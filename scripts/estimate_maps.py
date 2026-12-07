"""Guess normal and roughness maps for a photo that has none (see nca.data.estimate_maps).

Usage: python scripts/estimate_maps.py IMAGE [IMAGE ...]
Writes data/pbr_estimated/STEM_normal.png and STEM_rough.png at up to 1024 px.
If the real maps exist in data/pbr/, also writes results/STEM_estimated_maps.jpg,
real against estimated, and prints how well the two agree.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from nca.data import estimate_maps, load_image, plan_sizes, save_image
from nca.render import lit

font, pad, head, S = ImageFont.load_default(size=18), 8, 30, 384


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def pil(t):
    t = t.expand(3, -1, -1) if t.shape[0] == 1 else t
    return Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).resize((S, S), Image.LANCZOS)


os.makedirs("data/pbr_estimated", exist_ok=True)
for path in sys.argv[1:]:
    stem = os.path.splitext(os.path.basename(path))[0]
    size = plan_sizes(path)[0]
    img = load_image(path, size)
    normal, rough = estimate_maps(img)
    save_image(normal, f"data/pbr_estimated/{stem}_normal.png")
    save_image(rough.expand(3, -1, -1), f"data/pbr_estimated/{stem}_rough.png")
    real_n, real_r = f"data/pbr/{stem}_normal.jpg", f"data/pbr/{stem}_rough.jpg"
    if not (os.path.exists(real_n) and os.path.exists(real_r)):
        print(f"{stem}: estimated maps written ({size}px)")
        continue
    rn, rr = load_image(real_n, size), load_image(real_r, size)[:1]
    print(f"{stem:24s} normal x {corr(normal[0], rn[0]):+.2f}  y {corr(normal[1], rn[1]):+.2f}  roughness {corr(rough, rr):+.2f}")
    rows = [("Real", rn, rr), ("Estimated from colour", normal, rough)]
    fig = Image.new("RGB", (4 * (S + pad) + pad, 2 * (head + S) + pad), (24, 24, 24))
    d = ImageDraw.Draw(fig)
    for j, (label, n, r) in enumerate(rows):
        y = j * (head + S)
        for i, (what, im) in enumerate([("colour photo", img), ("normal", n), ("roughness", r), ("lit from the upper left", lit(img, n, r))]):
            x = pad + i * (S + pad)
            d.text((x, y + 4), f"{label}: {what}" if i else "Colour photo", fill=(255, 255, 255), font=font)
            fig.paste(pil(im), (x, y + head))
    fig.save(f"results/{stem}_estimated_maps.jpg", quality=90)
    print("wrote", f"results/{stem}_estimated_maps.jpg")
