"""Which part of an ordinary photograph to learn a material from.

A scanned texture is one surface, seen square on, evenly lit, edge to edge. A photograph often is not: grass
beside the road, a shadow across the wall, a tree trunk bright on one side and dark on the other. Trained on
the whole picture the rules learn the grass, the shadow and the bright side as parts of the material.

find_region measures how much a square of the photo differs from part to part, and where the photo's centre
square differs too much it looks for the largest square that does not. It knows nothing about what the surface
is; it only asks that the nine parts of the square (3 x 3) look alike in brightness, colour, contrast and
direction. Numpy and Pillow only; a second or two a photo.

Measured 2026-12-05 on 98 Poly Haven scans (centre square: 0.60 at most, snow with smooth and rough patches)
and 12 photographs from Wikimedia Commons (eight 0.22 to 0.35; a trunk lit from one side 1.57, a floor of four
huge tiles 1.24, a road with grass beside it 1.10, a wall with a shadow 0.91).
"""
import numpy as np
from PIL import Image, ImageOps

BLOCKS = 16     # blocks across the photo's short side
PX = 24         # pixels a block, after shrinking
# how much one unit of each number counts: brightness, two colour differences, log fine contrast, log coarse
# contrast, direction (two numbers)
WEIGHT = np.array([4, 6, 6, 1.5, 1.0, 1.0, 1.0], np.float32)
TRIGGER = 0.75  # a centre square more uneven than this is not used as it is
FINE = 0.6      # a picked square's finer parts (5 x 5) have to stay under this (scans: 0.61 for nine in ten, 1.13 at most; at 0.75 a
                # pick kept grass in two corners and the grown rock had patches of grass: the boulder, 2026-12-06)
BAR = 0.35      # what a picked square has to stay under: stricter than the trigger, so that what is cut out is clean
                # (at 0.6 the picks kept a tyre's edge, a strip of shadow, a forest; at 0.35 they are the surface
                # alone, and scenes with no surface to pick get none: 18 uneven photographs, 2026-12-05)


def describe(path):
    """Seven numbers for every block of the whole photo (short side: BLOCKS blocks): (rows, columns, 7), and the
    photo's size in pixels the right way up."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = BLOCKS * PX / min(w, h)
    W, H = int(w * s + 1e-6) // PX * PX, int(h * s + 1e-6) // PX * PX
    a = np.asarray(im.resize((round(w * s), round(h * s)), Image.LANCZOS).crop((0, 0, W, H)), np.float32) / 255
    L = a.mean(2)
    c1, c2 = a[..., 0] - a[..., 1], (a[..., 0] + a[..., 1]) / 2 - a[..., 2]
    gy, gx = np.gradient(L)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) * 2          # doubled: an edge and the same edge the other way round agree
    cut = lambda x: x.reshape(H // PX, PX, W // PX, PX)
    mean = lambda x: cut(x).mean((1, 3))
    m = mean(mag) + 1e-3
    d = np.stack([mean(L), mean(c1), mean(c2), np.log(np.sqrt(mean(mag ** 2) + 1e-8) + 0.01), np.log(cut(L).std((1, 3)) + 0.01),
                  mean(mag * np.cos(ang)) / m, mean(mag * np.sin(ang)) / m], -1)
    return d, (w, h)


def uneven(d, cells=3):
    """How far the most different of cells x cells parts of a square of blocks is from the square's average."""
    n = d.shape[0]
    e = np.linspace(0, n, cells + 1).round().astype(int)
    whole = d.reshape(-1, d.shape[-1]).mean(0)
    part = np.array([d[e[i]:e[i + 1], e[j]:e[j + 1]].reshape(-1, d.shape[-1]).mean(0) for i in range(cells) for j in range(cells)])
    return float(np.sqrt((((part - whole) * WEIGHT) ** 2).sum(1)).max())


def find_region(path, least=0.4, min_px=256, bar=BAR):
    """{"uneven": the centre square's score, "box": None or (left, top, side) in the photo's pixels, "picked": the
    score of that box}. box is None when the centre square is even enough to use, and also when no square at
    least `least` of the short side and min_px pixels wide is: the caller then uses the centre square as before
    and can say that the photo is uneven."""
    d, (w, h) = describe(path)
    H, W = d.shape[:2]
    n = min(H, W)
    px = min(w, h) / BLOCKS               # photo pixels a block
    s0 = uneven(d[(H - n) // 2:(H - n) // 2 + n, (W - n) // 2:(W - n) // 2 + n])
    out = {"uneven": s0, "box": None, "picked": None}
    if s0 <= TRIGGER:
        return out
    for m in range(n, int(np.ceil(least * n)) - 1, -1):          # largest first; of one size, the most even
        if m * px < min_px:
            break
        # 3 x 3 parts first; then, of the squares that pass, 5 x 5 parts (4 x 4 in a small square) must agree too:
        # a tyre in one corner is a ninth of one part's average and passes the first test, a quarter of a part's
        # and fails the second (the gravel photograph, 2026-12-06)
        ok = [(uneven(d[y:y + m, x:x + m]), y, x) for y in range(H - m + 1) for x in range(W - m + 1)]
        ok = [(s + f, s, y, x) for s, y, x in ok if s <= bar for f in [uneven(d[y:y + m, x:x + m], 5 if m >= 10 else 4)] if f <= FINE]
        if ok:
            _, s, y, x = min(ok)
            side = min(int(m * px), w - int(x * px), h - int(y * px))
            return {"uneven": s0, "box": (int(x * px), int(y * px), side), "picked": s}
    return out


def crop_region(path, box, out):
    """The box of the photo (the right way up) as a file of its own."""
    x, y, s = box
    ImageOps.exif_transpose(Image.open(path)).convert("RGB").crop((x, y, x + s, y + s)).save(out)
    return out
