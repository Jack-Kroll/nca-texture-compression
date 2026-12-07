"""A surface made of separate things packed side by side (pebbles, cobbles): where each one's outline is.

AN EXPERIMENT (2026-12-06). A cellular rule sees only its neighbours. It can make "pale stuff with dark gaps"
but not a pebble: something with one outline that closes on itself, ten or twenty layout cells round. Held-out
pebbles, cobblestones and aspen scars all came out ragged for that reason. For brick walls the answer was to tell
the rules where the joints are (nca/paths.py); this does the same for things of any shape: the outlines between
the photo's things are found and handed to both rules as paths, with a number for each thing.

find_cells: the photo is smoothed to about a third of a thing's width, each brightest spot is taken as the middle
of a thing, and the picture is flooded from those (a watershed) so that every pixel belongs to one; where two
meet is an outline. How wide a thing is comes from the photo itself (the spacing at which its dark gaps repeat).
"""
import numpy as np
import torch
from PIL import Image


def thing_width(grey, scan=False):
    """About how many pixels across the photo's things are: the size at which cutting the photo into things puts the
    cuts on dark gaps. For a run of sizes (each 1.4 times the last) the photo, shrunk to 512 px, is flooded from
    its brightest spots as find_cells does it, and the borders that come out are compared with the insides: how
    much darker, in units of the photo's own contrast. Too small a size and the borders cut through things; too
    large and they are few and miss gaps; at the things' own size the score peaks (pebbles 1.55, cobbles 1.80,
    large paving stones 1.27; a surface without things has no peak: asphalt 0.5 at every size).
    A first version took the gaps to be whatever is clearly darker than its surroundings; marks inside the things
    counted, and large stones were cut into five each (2026-12-06).
    scan: return the whole list of (width in pixels of the photo as given, things, score)."""
    from scipy import ndimage
    from skimage.feature import peak_local_max
    from skimage.segmentation import find_boundaries, watershed

    n = grey.shape[0]
    small = np.asarray(Image.fromarray((grey * 255).astype(np.uint8)).resize((512, 512), Image.LANCZOS), np.float32) / 255 if n != 512 else grey
    out = []
    for w in (12, 17, 24, 34, 48, 68, 96, 136):
        smooth = ndimage.gaussian_filter(small, w / 6, mode="wrap")
        peaks = peak_local_max(smooth, min_distance=max(2, int(w * 0.35)), exclude_border=False)
        if len(peaks) < 4:
            break
        markers = np.zeros(small.shape, np.int32)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
        fine = ndimage.gaussian_filter(small, max(1.0, w / 20), mode="wrap")
        border = find_boundaries(watershed(-fine, markers), mode="inner")
        inside = ndimage.distance_transform_edt(~border) > w / 5
        if not inside.any():
            continue
        out.append((w * n / 512, len(peaks), float((fine[inside].mean() - fine[border].mean()) / (small.std() + 1e-6))))
    if scan:
        return out
    return max(out, key=lambda r: r[2])[0] if out else n / 16


def find_cells(image, size=1024, width=None):
    """(outline points, stats). Outline points: an (m, 2) array of (down, across) pixels of a `size`-pixel photo
    lying between two things; as paths for nca.paths.Guide, each a path of one point. stats: "count" things,
    "width" in pixels, "labels" (size, size) int array (which thing each pixel is in), "shade" (size, size) tensor
    in 0..1: where each thing's average brightness ranks among the photo's things, filled in over it."""
    from scipy import ndimage
    from skimage.feature import peak_local_max
    from skimage.segmentation import find_boundaries, watershed

    from .data import open_square

    grey = np.asarray(open_square(image).convert("L").resize((size, size), Image.LANCZOS), np.float32) / 255
    width = width or thing_width(grey)
    smooth = ndimage.gaussian_filter(grey, width / 6, mode="wrap")
    peaks = peak_local_max(smooth, min_distance=max(2, int(width * 0.35)), exclude_border=False)
    markers = np.zeros((size, size), np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    fine = ndimage.gaussian_filter(grey, max(1.0, width / 20), mode="wrap")
    labels = watershed(-fine, markers)
    edge = find_boundaries(labels, mode="inner") & (fine < ndimage.gaussian_filter(fine, width / 2, mode="wrap"))   # only where it is a dark gap
    means = ndimage.mean(grey, labels, np.arange(1, len(peaks) + 1))
    rank = np.argsort(np.argsort(means))
    shade = ((rank + 0.5) / len(peaks))[labels - 1].astype(np.float32)
    pts = np.argwhere(edge).astype(float)
    return pts, {"count": len(peaks), "width": float(width), "labels": labels, "shade": torch.from_numpy(shade)}


def show(image, out, size=1024):
    """The photo with the outlines found drawn over it, beside the number given to each thing."""
    from .data import open_square

    pts, st = find_cells(image, size)
    a = np.asarray(open_square(image).convert("RGB").resize((size, size), Image.LANCZOS)).copy()
    a[tuple(pts.astype(int).T)] = (255, 230, 0)
    b = (st["shade"].numpy() * 255).astype(np.uint8)
    Image.fromarray(np.concatenate([a, np.stack([b] * 3, -1)], 1)).resize((size, size // 2), Image.LANCZOS).save(out, quality=88)
    return st


def measure_cells(stats):
    """What laying out more of the photo's things needs: (things across one photo, spread of their sizes).
    Things across: the square root of how many the photo holds, as a whole number, so that a wide surface can
    repeat without a seam. Spread: of the logarithm of each thing's radius (the radius of a disc of its area),
    times 0.7 (things found split in two or run together make the photo's spread look wider than it is) and held
    under 0.35: beyond that a laid-out surface has small things sitting inside large ones like bubbles."""
    area = np.bincount(stats["labels"].ravel())[1:]
    r = np.sqrt(area[area > 0] / np.pi)
    return max(2, int(round(np.sqrt(stats["count"])))), float(np.clip(0.7 * np.std(np.log(r)), 0.0, 0.35))


def stored_cells(stats):
    """measure_cells' two numbers as the two whole numbers a material file keeps (see nca.model.NCA.cells)."""
    across, spread = measure_cells(stats)
    return min(255, across), round(spread * 100)


def cell_channels(cells, size, period=64, scale=1, at=(0, 0), salt=0, wrap=None, jitter=0.42, reach=40.0, which=False, round_=0.2, grow=0.6, drop=0.0):
    """(3, size, size) in 0..1, as nca.paths.Guide gives for the photo's own outlines (closeness to the nearest
    outline on two scales, and a number for the thing a cell is in), for outlines laid out by formula: what a
    decoder would compute. cells: (things across one photo, spread of their sizes), as measure_cells gives.
    A cell of the grid is `scale` to a layout cell and the grid's first cell sits at `at` on the whole surface,
    as in nca.paths.joint_channels; wrap: the surface repeats after this many photos each way.

    One thing to every square of a grid with `across` squares to the photo, its middle moved off the square's
    middle by up to `jitter` of a square each way and its size drawn with the photo's spread, both from a hash of
    the square's number. A point belongs to the thing whose edge it is nearest to (its distance from the thing's
    middle less the thing's own allowance, `grow` of a square times its size draw), so large things take more
    room and the border between a large and a small one bends round the small one, without ever closing into a
    ring. How far a point is from its thing's outline is worked out from the nearest three: the distance to the
    border with the second, and with the third, joined smoothly (`round_` of a square), so that where three
    things meet the corner of each is rounded off and the gap between them widens, as between pebbles."""
    from .paths import _wobble
    from .rare import hash_array

    across, spread = cells
    px = 1024 / (period * scale)                              # everything in pixels of a 1,024-pixel photo
    pitch = 1024 / across
    y, x = np.meshgrid(((np.arange(size) + int(at[0]) + 0.5) * px).astype(np.float32), ((np.arange(size) + int(at[1]) + 0.5) * px).astype(np.float32), indexing="ij")
    gi, gj = np.floor(y / pitch).astype(np.int64), np.floor(x / pitch).astype(np.int64)
    ds, us, ids = [], [], []
    for di in range(-2, 3):
        for dj in range(-2, 3):
            i, j = gi + di, gj + dj
            iw, jw = (i % (across * wrap), j % (across * wrap)) if wrap else (i, j)
            u = lambda k: (hash_array(iw, jw, salt + k) >> np.uint32(8)).astype(np.float32) / (1 << 24)   # 0..1
            cy, cx = (i + 0.5 + (2 * u(11) - 1) * jitter) * pitch, (j + 0.5 + (2 * u(12) - 1) * jitter) * pitch
            w = grow * pitch * spread * np.clip(_wobble(iw, jw, salt + 13), -2, 2).astype(np.float32)
            dy, dx = y - cy, x - cx
            dist = np.hypot(dy, dx) + 1e-4
            ds.append(np.where(u(15) < drop, 1e9, dist - w))   # a square in `drop` of the squares holds nothing: its neighbours take the room
            us.append(np.stack([dy / dist, dx / dist], -1))
            ids.append(hash_array(iw, jw, salt + 14))
    ds, us, ids = np.stack(ds), np.stack(us), np.stack(ids)
    order = np.argsort(ds, 0)[:3]
    take = lambda a, k: np.take_along_axis(a, order[k][None], 0)[0]
    d = [take(ds, k) for k in range(3)]
    g = [np.take_along_axis(us, order[k][None, ..., None], 0)[0] for k in range(3)]
    if which:
        return take(ids, 0)
    to = lambda k: (d[k] - d[0]) / (np.linalg.norm(g[k] - g[0], axis=-1) + 1e-4)   # pixels to the border with the k-th nearest
    e2, e3 = to(1), to(2)
    k = round_ * pitch
    h = np.clip(k - np.abs(e2 - e3), 0, None) / k
    edge = np.clip(np.minimum(e2, e3) - h * h * k / 4, 0, reach)                    # the two borders, the corner between them rounded
    shade = ((take(ids, 0) >> np.uint32(8)) & np.uint32(0xFFFF)).astype(np.float32) / 65535.0
    out = np.stack([np.clip(1 - edge / 16, 0, 1), np.clip(1 - edge / (2 * px), 0, 1), shade])
    return torch.from_numpy(out.astype(np.float32))
