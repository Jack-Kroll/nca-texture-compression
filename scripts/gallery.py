"""One picture of every material the explorer lists, each grown from its file and lit: docs/gallery.jpg.

    NCA_DEVICE=cpu python scripts/gallery.py            (the list and the names are read from scripts/build_site.sh)
"""
import os
import re
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nca import export
from nca.render import grow_maps, grow_material, lit, quality_for

site = open("scripts/build_site.sh").read()
names = re.search(r"^for n in (.*?); do", site, re.M).group(1).split()
renamed = dict(re.findall(r"s/\^(\w+)\$/(\w+)/", site))
label = lambda n: renamed.get(n, n).replace("_", " ").capitalize()
dev = os.environ.get("NCA_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
PX, COLS, PAD, TEXT = 256, 8, 6, 22
font = next((ImageFont.truetype(f, 15) for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if os.path.exists(f)), ImageFont.load_default())
names = [n for n in names if os.path.exists(f"materials/{n}.nca")]
rows = -(-len(names) // COLS)
sheet = Image.new("RGB", (COLS * (PX + PAD) + PAD, rows * (PX + TEXT + PAD) + PAD), (22, 22, 22))
draw = ImageDraw.Draw(sheet)
for i, n in enumerate(names):
    blob = open(f"materials/{n}.nca", "rb").read()
    rules = export.unpack_all(blob, dev)
    q = min(3, quality_for(rules, 512) or 3)                     # 512 px, shown at half that
    with torch.no_grad():
        img = grow_material(rules, seed=1, device=dev, quality=q)[0]
        img = (img[0] if img.dim() == 4 else img)[:3].clamp(0, 1)
        maps = grow_maps(rules, img, q, seed=1)
        if maps:
            img = lit(img, maps[0], maps[1])
    a = Image.fromarray((img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).resize((PX, PX), Image.LANCZOS)
    x, y = PAD + (i % COLS) * (PX + PAD), PAD + (i // COLS) * (PX + TEXT + PAD)
    sheet.paste(a, (x, y + TEXT))
    draw.text((x + 2, y + 2), f"{label(n)}  {len(blob) / 1000:.1f} KB", fill=(230, 230, 230), font=font)
    print(i + 1, len(names), n, flush=True)
sheet.save("docs/gallery.jpg", quality=88)
print(f"wrote docs/gallery.jpg: {len(names)} materials, {sum(os.path.getsize(f'materials/{n}.nca') for n in names) / 1000:.0f} KB of files in all")
