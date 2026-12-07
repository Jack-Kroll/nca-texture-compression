"""Find the parts of a photo that are unlike the rest of it (a knot in bark, a stain, a chip).

A texture rule learns what recurs. Something that occurs once is a rounding error in every
statistic it is trained on, so it never appears in what is grown. To give such a feature a
chance the rule has to be told where one goes; this module says where they are in the photo.
"""
import torch
import torch.nn.functional as F

from .data import load_image
from .loss import Features

CHANNELS = 5  # what spot_channels gives a rule to read


@torch.no_grad()
def rarity(path, res=16, feats=None):
    """(res, res): how unlike every other part of the photo each block is. Each block is
    described by the mean and spread of two feature layers over it; its score is the
    distance to the third most similar block that is not a neighbour (a feature spanning
    two blocks would otherwise vouch for itself), divided by the median score. About 1
    for ordinary blocks; the bark photo's two knots score 1.8 to 1.95."""
    feats = feats or Features()
    f = feats(load_image(path, 1024)[None])
    desc = []
    for layer in (2, 3):  # relu2_1, relu3_1
        x = f[layer][0]
        m = F.adaptive_avg_pool2d(x[None], res)[0]
        sd = (F.adaptive_avg_pool2d((x * x)[None], res)[0] - m * m).clamp(min=0).sqrt()
        d = torch.cat([m, sd]).flatten(1).T
        desc.append((d - d.mean(0)) / (d.std(0) + 1e-6))
    d = torch.cat(desc, 1)
    dist = torch.cdist(d, d)
    ys, xs = torch.meshgrid(torch.arange(res), torch.arange(res), indexing="ij")
    pos = torch.stack([ys.flatten(), xs.flatten()], 1).float()
    dist[torch.cdist(pos, pos) < 1.5] = 1e9
    k3 = dist.sort(1)[0][:, 2]
    return (k3 / k3.median()).reshape(res, res)


def rare_map(path, n, res=16, feats=None):
    """(res, res) of 0 and 1: the n blocks least like the rest of the photo."""
    r = rarity(path, res, feats).flatten()
    out = torch.zeros_like(r)
    out[r.argsort(descending=True)[:n]] = 1.0
    return out.reshape(res, res)


def long_lines(path, size=1024, thr=0.25, min_len=60):
    """(size, size) of 0 and 1: the photo's thin dark lines that go somewhere (cracks, fissures), one pixel wide.
    The coherent line map (nca.loss.line_map), thresholded, thinned to its centre line, keeping only connected
    pieces at least `min_len` pixels long. Experimental: needs scipy and scikit-image."""
    import numpy as np
    from scipy import ndimage
    from skimage.morphology import skeletonize

    from .loss import line_map

    full = load_image(path, size)[None]
    w = line_map(full, 9, 4 * full.mean(1).std().item())[0, 0].numpy()
    sk = skeletonize(w > thr)
    lab, n = ndimage.label(sk, structure=np.ones((3, 3)))
    sizes = ndimage.sum(sk, lab, range(1, n + 1))
    return torch.from_numpy(np.isin(lab, 1 + np.nonzero(sizes >= min_len)[0])).float()


def find_spots(path, n=4, res=16, period=64, feats=None):
    """The photo's rare features as spots: [(down, across, radius, kind)] in layout cells (`period` cells = the
    photo). The n rarest blocks, neighbours merged into one spot; the radius reaches a block and a half past the
    outermost block centre, so the whole feature and some of its surroundings are inside. kind: which of the
    photo's spots this is, in (0, 1]: a knot and a hollow are different things and must not be averaged."""
    label = rare_map(path, n, res, feats)
    todo = {(int(y), int(x)) for y, x in label.nonzero().tolist()}
    cell, spots = period / res, []
    while todo:
        group, edge = [], [todo.pop()]
        while edge:
            y, x = edge.pop()
            group.append((y, x))
            for q in [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]:
                if q in todo:
                    todo.remove(q)
                    edge.append(q)
        cy = sum(y for y, _ in group) / len(group)
        cx = sum(x for _, x in group) / len(group)
        far = max(((y - cy) ** 2 + (x - cx) ** 2) ** 0.5 for y, x in group)
        spots.append(((cy + 0.5) * cell - 0.5, (cx + 0.5) * cell - 0.5, (far + 1.5) * cell))
    spots.sort()
    return [(y, x, r, (i + 1) / len(spots)) for i, (y, x, r) in enumerate(spots)]


def spot_channels(spots, size, period=64, scale=1, at=(0, 0), wrap=None):
    """(5, size, size) in 0..1 for a grid `scale` times finer than the layout, its first cell at `at` (in its own
    cells): how deep inside the nearest spot each cell is (1 at the centre, 0 at the rim and outside), where
    in the spot it is, down and across (0.5 at the centre and outside), and which of the photo's spots it is
    (two channels: the kind as a direction, 0.5 outside). With these a rule can tell the left of a knot from its
    right and a knot from a hollow, and features are paired place for place inside a spot.
    Nothing jumps at the rim: the depth eases in, and the other four fade to their outside value over the outer
    third of the spot. With a jump there (2026-12-04, third version) the rules drew the rim: a disc of different
    bark with a sharp edge.
    wrap: the surface repeats every this many layout cells (a spot near an edge continues on the other side)."""
    y, x = torch.meshgrid(torch.arange(size) + int(at[0]), torch.arange(size) + int(at[1]), indexing="ij")
    y, x = (y + 0.5) / scale - 0.5, (x + 0.5) / scale - 0.5        # in layout cells
    ease = lambda v: v * v * (3 - 2 * v)
    depth, down, across, kind = [torch.zeros(size, size) for _ in range(4)]
    for cy, cx, r, k in spots:
        dy, dx = y - cy, x - cx
        if wrap:
            dy, dx = dy - wrap * torch.round(dy / wrap), dx - wrap * torch.round(dx / wrap)
        d = (1 - (dy * dy + dx * dx).sqrt() / r).clamp(0, 1)
        nearer = d > depth
        depth = torch.where(nearer, d, depth)
        down, across = torch.where(nearer, dy / r, down), torch.where(nearer, dx / r, across)
        kind = torch.where(nearer, torch.full_like(kind, k), kind)
    f, turn = 0.5 * ease((3 * depth).clamp(0, 1)), 2 * torch.pi * kind
    return torch.stack([ease(depth), 0.5 + f * down, 0.5 + f * across, 0.5 + f * torch.cos(turn), 0.5 + f * torch.sin(turn)])


def same_place(a, b):
    """(b, 1, h, w): where two sets of spot channels (b, c, h, w) say the same thing about a cell inside a spot:
    the same kind of spot and the same place in it. There the two surfaces can be compared place for place.
    Weighed by depth, so the comparison is firm at a spot's centre and fades out towards its rim."""
    same = ((a - b).abs().amax(1, keepdim=True) < 0.02).float()
    return same * a[:, :1]


def _hash(x, y, k):
    """A 32-bit number that depends only on three whole numbers (the same sum the web page does)."""
    m = 0xFFFFFFFF
    mul = lambda a, b: (a * b) & m
    h = mul(x & m, 374761393) ^ mul(y & m, 668265263) ^ mul(k & m, 1274126177)
    h = mul(h ^ (h >> 13), 2246822519)
    h = mul(h ^ (h >> 15), 3266489917)
    return h ^ (h >> 16)


def hash_array(x, y, k):
    """_hash for whole arrays of numbers at once (numpy, same values)."""
    import numpy as np

    u = lambda v: (np.asarray(v, np.int64) & 0xFFFFFFFF).astype(np.uint32)
    with np.errstate(over="ignore"):
        h = u(x) * np.uint32(374761393) ^ u(y) * np.uint32(668265263) ^ u(k) * np.uint32(1274126177)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(2246822519)
        h = (h ^ (h >> np.uint32(15))) * np.uint32(3266489917)
    return h ^ (h >> np.uint32(16))


def place(radii, period, cells, seed=0, share=256):
    """Where rare spots go on a square surface `cells` layout cells across that repeats: one of each kind in every
    area the size of the photo (`period` cells), as the photo had, at a place that depends only on which area it
    is and on the seed (area_spots). [(down, across, radius, kind)] as spot_channels reads them; centres sit
    half-way between cells, as they did in training."""
    out, n = [], max(1, -(-cells // period))
    for j in range(n):
        for i in range(n):
            out += [s for s in area_spots(radii, period, i, j, seed, share) if s[0] < cells and s[1] < cells]
    return out


def area_spots(radii, period, i, j, seed=0, share=256):
    """The spots of the photo-sized area `i` across and `j` down on an endless surface (whole numbers, either
    sign). Each kind is there in `share` 256ths of the areas. A spot that would overlap one already placed in
    the same area is given up to three other places."""
    out = []
    for k, r in enumerate(radii):
        if _hash(i, j, 7919 * seed + 101 + 1015 + k) >> 24 >= share:
            continue
        for attempt in range(4):
            salt = 7919 * seed + 2 * k + 101 + 20 * attempt
            # a cell of the area picked by the hash's upper 24 bits: whole-number sums only, the same in a shader
            x = (((_hash(i, j, salt) >> 8) * period) >> 24) + i * period + 0.5
            y = (((_hash(i, j, salt + 1) >> 8) * period) >> 24) + j * period + 0.5
            if all((x - s[1]) ** 2 + (y - s[0]) ** 2 >= (r + s[2]) ** 2 for s in out):
                break
        out.append((y, x, r, (k + 1) / len(radii)))
    return out


class Guide:
    """The photo's rare spots as something both training scripts can read (same interface as nca.paths.Guide).
    A `where` is a list of spots; a grown layout gets the photo's, each moved by a whole number of layout cells,
    so that the photo's spot can be laid exactly under a grown one."""

    channels = CHANNELS

    def __init__(self, image, n, base, feats=None):
        self.base = base
        self.photo = find_spots(image, n, period=base, feats=feats)

    def new(self, gen=None):
        move = lambda: int(torch.randint(0, self.base, (), generator=gen))
        return [((y + move()) % self.base, (x + move()) % self.base, r, k) for y, x, r, k in self.photo]

    def move(self):
        """A whole number of layout cells (down, across) by which what the photo has may be moved."""
        return torch.randint(0, self.base, (2,)).tolist()

    def at(self, where, size, scale, origin=(0, 0), wrap=True):
        """Channels for a grid `scale` times finer than the layout, `size` cells from `origin` (in its own cells)."""
        return spot_channels(where, size, self.base, scale, origin, wrap=self.base if wrap else None)

    def focus(self, where):
        """A place worth looking at (in layout cells): the centre of one of the spots."""
        if not where:
            return None
        return where[int(torch.randint(0, len(where), ()))][:2]

    def target(self, where, scale, origin, size):
        """Where in the photo (in cells of this grid) the window must start so that the photo's spot lies exactly
        under the grown spot of the same kind in a window at `origin`; None if no spot is in that window."""
        if not where:
            return None
        deep = [self.at([s], size, scale, origin)[0].max().item() for s in where]
        j = max(range(len(where)), key=deep.__getitem__)
        if deep[j] <= 0:
            return None
        return tuple(int(round((self.photo[j][c] - where[j][c]) * scale)) + origin[c] for c in (0, 1))
