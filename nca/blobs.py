"""A few large things with a shape of their own on a plain ground (the scars on aspen bark): where they are.

AN EXPERIMENT (2026-12-07). The aspen photo holds some fifteen dark oval scars, a tenth of the picture across at
most, on pale bark. The rules learned them as "dark stuff of about this size" and grew two or three times as many
lumps of no particular shape; the path built for a single knot (nca/rare.py) added a few blurred one-offs on top
(2026-12-05). They are neither rare (they are the surface's main large feature) nor packed
(nca/cells.py: there every pixel belongs to a thing). So, as for joints, outlines and slabs: the things are found
in the photo, both rules are told about them, and a decoder lays things out afresh by formula.

What the rules are told (second version, 2026-12-07). First they were told how close each cell is to the nearest
rim and whether it is inside a thing. Trained, that gave the right number of things in the right places, as flat
blots with a drawn outline: the rule drew the rim it was shown and had nothing to tell one part of a thing's
inside from another. Now a cell is told where it lies within the nearest thing: how far along it and how far
across it (two channels, 0.5 at the thing's middle, fading back to 0.5 a little way outside it, so that what
lies just outside, a lip or a shadow, has a place too), and as before whether it is inside one.

find_blobs: the ground is the middle brightness over a wide neighbourhood; a thing is a connected shape that is
much darker (or much lighter) than its ground and at least a thirty-second of the photo across.
"""
import numpy as np
import torch
from PIL import Image

N = 512  # the photo is searched at this size
REACH = 1.3  # a thing's own coordinates are given out to this many times its size, fading from its rim on


def _within(lx, ly, a, b, q):
    """Where a place lies along and across a thing with half axes a and b (0.5 at its middle), fading to 0.5
    between the thing's rim and REACH times its size. q: the place's distance from the middle in units of the
    thing's size along that line. With the first reach of 1.5 and no fading, a rule could tell the ground near a
    thing from the ground far from any, and did: a white halo round every scar and grey bark elsewhere, because
    that is how the one photo happened to be (2026-12-07)."""
    fade = np.clip((REACH - q) / (REACH - 1), 0, 1)
    return 0.5 + lx / (2 * REACH * a) * fade, 0.5 + ly / (2 * REACH * b) * fade
WAVES = (2, 3, 4, 5, 6)  # a formula thing's rim is pushed in and out by waves of this many to a turn, each 1 / k as strong
WAVE = float(np.sqrt(2 / sum(1 / k**2 for k in WAVES)))  # ... sized so that together they have unit spread


def _axis(ay, ax):
    """A thing's long axis as (down, across) with its sign settled: pointing right if it lies more across than
    down, else pointing down. The photo's things and the formula's are measured against the same axis, and two
    things lying nearly level, one tipped a little up and one a little down, do not come out mirrored."""
    flip = np.where(np.abs(ax) >= np.abs(ay), ax < 0, ay < 0)
    return np.where(flip, -ay, ay), np.where(flip, -ax, ax)


def find_blobs(image, size=1024, least=3.0):
    """(outlines, stats) or ([], None). outlines: for each thing, its rim as an (n, 2) array of (down, across)
    points in pixels of a `size`-pixel photo, closed, for nca.paths.Guide. stats: "count"; "sign" (-1: darker
    than the ground); "cover" (share of the photo inside a thing); "radius", "aspect", "angle", "wobble" (one of
    each per thing: the radius of a disc of its area in pixels of `size`; how many times longer than wide; which
    way its long side lies, in radians from across, turning towards down; how far its rim strays from an oval,
    as a share of its radius); "inside": a (size, size) tensor, 0 on the ground and 0.5..1 inside a thing (where
    its average brightness ranks among the photo's things); "within": a (2, size, size) tensor, where each pixel
    lies along and across the nearest thing (see the top of this file; 0.5 away from all of them)."""
    from scipy import ndimage
    from skimage.measure import find_contours

    from .data import open_square

    grey = np.asarray(open_square(image).convert("L").resize((N, N), Image.LANCZOS), np.float32) / 255
    ground = ndimage.zoom(ndimage.median_filter(ndimage.zoom(grey, 0.25, order=1), size=41, mode="reflect"), 4, order=1)[:N, :N]
    d = ndimage.gaussian_filter(grey - ground, 2.0)
    spread = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-4            # what the ground itself does
    best = None
    for sign in (-1, 1):
        lab, n = ndimage.label(ndimage.binary_fill_holes(ndimage.binary_opening(sign * d > least * spread, iterations=2)))
        if not n:
            continue
        area = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        big = [i + 1 for i in range(n) if area[i] >= (N / 32) ** 2]
        cover = sum(area[i - 1] for i in big) / N**2
        if big and (best is None or cover > best[0]):
            best = (cover, sign, lab, big)
    if best is None:
        return [], None
    cover, sign, lab, big = best
    k = size / N
    outlines, radius, aspect, angle, wobble, mean = [], [], [], [], [], []
    py, px_ = np.mgrid[0:N, 0:N].astype(np.float64)
    nearest, within = np.full((N, N), REACH), np.full((2, N, N), 0.5, np.float32)
    for i in big:
        m = lab == i
        c = max(find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1
        yx = np.argwhere(m).astype(float)
        mid = yx.mean(0)
        cov = np.cov((yx - mid).T) + 1e-6 * np.eye(2)
        val, vec = np.linalg.eigh(cov)                                      # smallest first
        a, b = 2 * np.sqrt(val[1]), 2 * np.sqrt(val[0])                     # an oval's half axes from its pixels' spread
        along = vec[:, 1]                                                   # (down, across) of the long side
        q = (c - mid) @ vec
        outlines.append(c * k)
        radius.append(float(np.sqrt(m.sum() / np.pi)) * k)
        aspect.append(float(a / b))
        angle.append(float(np.arctan2(along[0], along[1]) % np.pi))
        wobble.append(float(np.std(np.hypot(q[:, 1] / a, q[:, 0] / b))))
        mean.append(float(grey[m].mean()))
        ay, ax = _axis(along[0], along[1])
        dy, dx = py - mid[0], px_ - mid[1]
        lx, ly = dx * ax + dy * ay, -dx * ay + dy * ax                        # along the thing, across it
        q = np.hypot(lx / a, ly / b)
        mine = q < nearest
        nearest = np.where(mine, q, nearest)
        wu, wv = _within(lx, ly, a, b, q)
        within[0], within[1] = np.where(mine, wu, within[0]), np.where(mine, wv, within[1])
    rank = np.argsort(np.argsort(mean))
    inside = np.zeros((N, N), np.float32)
    for j, i in enumerate(big):
        inside[lab == i] = 0.5 + 0.5 * (rank[j] + 0.5) / len(big)
    inside = np.asarray(Image.fromarray(inside).resize((size, size), Image.NEAREST))
    within = np.stack([np.asarray(Image.fromarray(w).resize((size, size), Image.BILINEAR)) for w in within.clip(0, 1)])
    return outlines, {"within": torch.from_numpy(within.copy()), "count": len(big), "sign": int(sign), "cover": float(cover), "radius": radius, "aspect": aspect, "angle": angle,
                      "wobble": wobble, "inside": torch.from_numpy(inside.copy()), "size": size}


def measure_blobs(stats):
    """What laying out more needs: (things to a photo, the middle radius in pixels of a 1,024-pixel photo, the
    spread of the logarithm of the radii, how many times longer than wide, which way they lie in radians or None
    where they lie any way, how far a rim strays from an oval)."""
    r = np.array(stats["radius"]) * 1024 / stats["size"]
    e = np.array(stats["aspect"])
    turn = np.mean((e - 1) * np.exp(2j * np.array(stats["angle"]))) / max(float(np.mean(e - 1)), 1e-6)   # long things count for more
    way = float(np.angle(turn) / 2 % np.pi) if abs(turn) > 0.5 else None
    return stats["count"], float(np.median(r)), float(np.clip(np.std(np.log(r)), 0, 0.8)), float(np.median(e)), way, float(np.median(stats["wobble"]))


def stored_blobs(stats):
    """measure_blobs' numbers as the six bytes a material file keeps (see nca.model.NCA.blobs): things to a photo;
    middle radius in quarter layout cells (4 px of a 1,024-pixel photo); spread of the radii x 200; length over
    width x 50; which way they lie in 254ths of a half turn, or 255 for any way; rim wobble x 400."""
    n, r, s, e, way, w = measure_blobs(stats)
    return (min(255, n), min(255, max(1, round(r / 4))), min(255, round(s * 200)), min(255, round(e * 50)),
            255 if way is None else round(way / np.pi * 254) % 254, min(255, round(w * 400)))


def blob_channels(blobs, size, period=64, scale=1, at=(0, 0), salt=0, wrap=None, which=False):
    """(3, size, size) in 0..1, as nca.paths.Guide gives for the photo's own things (where a cell lies along and
    across the nearest thing, and 0 on the ground or 0.5..1 inside a thing), for things laid out by formula: what
    a decoder computes. blobs: the six bytes of stored_blobs. A cell of the grid is `scale` to a layout cell and the grid's
    first cell sits at `at` on the whole surface; wrap: the surface repeats after this many photos each way.

    The surface is divided into squares, as many across a photo as it takes for every thing to have one; a square
    holds a thing or not (a hash of its number, so that a photo's worth of squares holds the photo's count on
    average), anywhere in the middle 0.7 of the square. A thing is an oval of the file's proportions, its size drawn with the file's
    spread, lying the file's way (or any way), its rim pushed in and out by five waves round it (2 to 6 to a
    turn, the slow ones strongest: an uneven oval, neither lobed nor spiked); its length over width is drawn
    between 0.4 and 1.6 of the way from round to twice the file's."""
    from .paths import _wobble
    from .rare import hash_array

    n, r0, sp, e0, way, wb = blobs
    r0, sp, e0, wb = r0 * 4.0, sp / 200, max(e0 / 50, 1.0), wb / 400
    g = int(np.ceil(np.sqrt(n)))                                            # squares across a photo
    share = n / g**2
    pitch = 1024 / g
    px = 1024 / (period * scale)                                            # everything in pixels of a 1,024-pixel photo
    y, x = np.meshgrid((np.arange(size) + int(at[0]) + 0.5) * px, (np.arange(size) + int(at[1]) + 0.5) * px, indexing="ij")
    gi, gj = np.floor(y / pitch).astype(np.int64), np.floor(x / pitch).astype(np.int64)
    nearest, inside = np.full(y.shape, REACH), np.zeros(y.shape, np.float32)
    along, across = np.full(y.shape, 0.5), np.full(y.shape, 0.5)
    reach = int(np.ceil(r0 * np.exp(2 * sp) * np.sqrt(1 + 1.6 * (e0 - 1)) * max(REACH, 1 + 2 * wb) / pitch + 0.5))   # squares a thing can reach into
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            i, j = gi + di, gj + dj
            iw, jw = (i % (g * wrap), j % (g * wrap)) if wrap else (i, j)
            u = lambda k: (hash_array(iw, jw, salt + k) >> np.uint32(8)).astype(np.float64) / (1 << 24)   # 0..1
            there = u(31) < share
            cy, cx = (i + 0.15 + 0.7 * u(32)) * pitch, (j + 0.15 + 0.7 * u(33)) * pitch   # not at the square's very edge: fewer things run into each other
            r = r0 * np.exp(sp * np.clip(_wobble(iw, jw, salt + 34), -2, 2))
            turn = np.pi * u(35) if way == 255 else way / 254 * np.pi + 0.2 * np.clip(_wobble(iw, jw, salt + 36), -2, 2)
            dy, dx = y - cy, x - cx
            ay, ax = _axis(np.sin(turn), np.cos(turn))
            lx, ly = dx * ax + dy * ay, -dx * ay + dy * ax                    # along the thing, across it
            e = 1 + (e0 - 1) * (0.4 + 1.2 * u(45))                            # some nearly round, some half as long again as the middle one
            a, b = r * np.sqrt(e), r / np.sqrt(e)
            q = np.where(there, np.hypot(lx / a, ly / b), 1e9)
            th = np.arctan2(ly, lx)
            rim = 1 + wb * WAVE * sum(np.cos(k * th + 2 * np.pi * u(50 + k)) / k for k in WAVES)   # slow waves strongest, together `wb` in spread
            mine = q < nearest
            nearest = np.where(mine, q, nearest)
            wu, wv = _within(lx, ly, a, b, q)
            along, across = np.where(mine, wu, along), np.where(mine, wv, across)
            shade = 0.5 + 0.5 * (hash_array(iw, jw, salt + 44) >> np.uint32(24)).astype(np.float32) / 255
            inside = np.where(q < rim, shade, inside)
    if which:
        return inside
    out = np.stack([np.clip(along, 0, 1), np.clip(across, 0, 1), inside])
    return torch.from_numpy(out.astype(np.float32))


def show(image, out, size=1024):
    """The photo with the rims found drawn over it, beside what the rules are told about it (red: along a thing,
    green: across it, blue: inside one), beside the same for a layout by formula."""
    from .data import open_square

    outlines, st = find_blobs(image, size)
    a = np.asarray(open_square(image).convert("RGB").resize((size, size), Image.LANCZOS)).copy()
    if st is None:
        return None
    for c in outlines:
        p = np.clip(c.astype(int), 0, size - 1)
        for o in ((0, 0), (0, 1), (1, 0)):
            a[np.clip(p[:, 0] + o[0], 0, size - 1), np.clip(p[:, 1] + o[1], 0, size - 1)] = (255, 230, 0)
    b = (np.concatenate([st["within"].numpy(), st["inside"].numpy()[None]]).transpose(1, 2, 0) * 255).astype(np.uint8)
    f = (blob_channels(stored_blobs(st), size, 64, 16, salt=1, wrap=1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(np.concatenate([a, b, f], 1)).resize((size * 3 // 2, size // 2), Image.LANCZOS).save(out, quality=88)
    return st
