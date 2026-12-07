"""The score used across the project: how far grown textures are from the photo,
relative to how far the photo's own quarters are from each other."""
import itertools

import torch

from .data import load_image
from .loss import texture_loss
from .render import grow_material, native_grid, quality_for


def quarters(img):
    return [img[:, y : y + 256, x : x + 256] for y in (0, 256) for x in (0, 256)]


@torch.no_grad()
def dist(feats, a, b):
    torch.manual_seed(0)  # same projections every time
    return sum(texture_loss(feats(a[None]), feats(b[None])).item() for _ in range(4)) / 4


@torch.no_grad()
def score(rules, ref_path, feats, dev, seeds=(1, 2, 3)):
    """(photo vs photo, grown vs photo) distances at 512 px."""
    ref = quarters(load_image(ref_path, 512).to(dev))
    floor = [dist(feats, a, b) for a, b in itertools.combinations(ref, 2)]
    grid, q = native_grid(rules), quality_for(rules, 512)
    ours = []
    for seed in seeds:
        grown = quarters(grow_material(rules, grid, seed, dev, quality=q)[0])
        ours += [dist(feats, grown[i], ref[i]) for i in range(4)]
    return sum(floor) / len(floor), sum(ours) / len(ours)


# ---- measurements that do not use the training loss ------------------------------------------
# The score above is the quantity the rules are trained on, so on its own it cannot
# say whether a change to the training really helped. These four are independent of it.

def _lum_chroma(img):
    r, g, b = img[0], img[1], img[2]
    return torch.stack([(r + g + b) / 3, r - g, (r + g) / 2 - b])


def _w1(a, b):
    return (a.flatten().sort()[0] - b.flatten().sort()[0]).abs().mean().item()


def bands(a, b, levels=5):
    """Classic wavelet-style statistics: for five octaves, how the fine detail and
    the two slopes are distributed (brightness and two colour-difference channels)."""
    import torch.nn.functional as F

    k = torch.tensor([1.0, 4, 6, 4, 1]) / 16
    k = (k[:, None] * k[None]).to(a)[None, None]
    blur = lambda v: F.conv2d(F.pad(v[:, None], (2, 2, 2, 2), mode="reflect"), k)[:, 0]
    xa, xb, total = _lum_chroma(a), _lum_chroma(b), 0.0
    for _ in range(levels):
        ba, bb = blur(xa), blur(xb)
        for fa, fb in ((xa - ba, xb - bb), (ba[:, :, 1:] - ba[:, :, :-1], bb[:, :, 1:] - bb[:, :, :-1]),
                       (ba[:, 1:] - ba[:, :-1], bb[:, 1:] - bb[:, :-1])):
            for c in range(3):
                total += _w1(fa[c], fb[c]) / (fb[c].std().item() + 1e-4)
        xa, xb = F.avg_pool2d(ba[None], 2)[0], F.avg_pool2d(bb[None], 2)[0]
    return total


def spectrum(a, b, n_r=20):
    """How much contrast there is at each feature size and in each of four directions
    (log power of the brightness, in rings and wedges of the Fourier transform)."""
    import math

    def rings(img):
        y = img.mean(0).cpu()
        n = y.shape[-1]
        w = torch.hann_window(n, periodic=False)
        p = torch.fft.fftshift(torch.fft.fft2((y - y.mean()) * w[:, None] * w[None]).abs() ** 2)
        fy, fx = torch.meshgrid(torch.arange(n) - n // 2, torch.arange(n) - n // 2, indexing="ij")
        r = (fx ** 2 + fy ** 2).float().sqrt()
        th = torch.atan2(fy.float(), fx.float()) % math.pi
        rb = (torch.log2(r.clamp(1)) / math.log2(n / 2) * n_r).long().clamp(0, n_r - 1)
        tb = ((th + math.pi / 8) / (math.pi / 4)).long() % 4
        idx = (rb * 4 + tb)[r >= 1]
        s = torch.zeros(n_r * 4).index_add_(0, idx, p[r >= 1])
        c = torch.zeros(n_r * 4).index_add_(0, idx, torch.ones(len(idx)))
        return torch.log10(s / c.clamp(1) + 1e-8)[c > 0]

    return (rings(a) - rings(b)).abs().mean().item()


def palette(img, k=6):
    """k representative colours of an image (k-means, fixed start)."""
    px = img.flatten(1).T.cpu()
    g = torch.Generator().manual_seed(0)
    cen = px[torch.randperm(len(px), generator=g)[:k]].clone()
    for _ in range(20):
        lab = torch.cdist(px, cen).argmin(1)
        for j in range(k):
            if (lab == j).any():
                cen[j] = px[lab == j].mean(0)
    return cen


def _runs(lab):
    """For every pixel, the length of the same-colour run it sits in, along rows."""
    h, w = lab.shape
    change = torch.ones(h, w, dtype=torch.long)
    change[:, 1:] = (lab[:, 1:] != lab[:, :-1]).long()
    rid = change.flatten().cumsum(0) - 1
    return torch.bincount(rid)[rid].float()


def shapes(a, b, pal):
    """Patch shape: reduce both images to the photo's few main colours and compare
    how long the same-colour runs are, across and down. Fragmented textures have
    short runs; compact flat patches have long ones."""
    total = 0.0
    la = torch.cdist(a.flatten(1).T.cpu(), pal).argmin(1).reshape(a.shape[1:])
    lb = torch.cdist(b.flatten(1).T.cpu(), pal).argmin(1).reshape(b.shape[1:])
    for t in (lambda v: v, lambda v: v.T):
        total += _w1(torch.log2(_runs(t(la))), torch.log2(_runs(t(lb))))
    return total


def flatness(a, b, w=7):
    """How smooth and how busy areas are shared out: the spread of brightness inside
    every 7 px window, compared as a distribution. A photo with flat areas next to
    busy ones differs here from a texture that is evenly busy everywhere."""
    import torch.nn.functional as F

    def local(img):
        y = img.mean(0)[None, None]
        m = F.avg_pool2d(y, w, 1)
        return torch.log((F.avg_pool2d(y * y, w, 1) - m * m).clamp(0).sqrt() + 0.004)

    return _w1(local(a), local(b))


class ResFeatures(torch.nn.Module):
    """A second, differently built image network (ResNet-34), never used in training."""

    def __init__(self):
        super().__init__()
        import torchvision.models as tvm

        m = tvm.resnet34(weights=tvm.ResNet34_Weights.IMAGENET1K_V1).eval().requires_grad_(False)
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu)
        self.pool, self.layers = m.maxpool, torch.nn.ModuleList([m.layer1, m.layer2, m.layer3])

    def forward(self, img):
        mean = torch.tensor([0.485, 0.456, 0.406]).to(img)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225]).to(img)[:, None, None]
        x = self.stem((img - mean) / std)
        out = [x]
        x = self.pool(x)
        for layer in self.layers:
            x = layer(x)
            out.append(x)
        return out


@torch.no_grad()
def report(grown, ref_path, feats, res, dev, aligned=False, variety=False):
    """Six numbers for a list of grown 512 px textures, each divided by the same
    measurement between the photo's own quarters (1.0 = as different from the photo
    as the photo's quarters are from each other; lower is closer):
    vgg (the training loss), resnet, bands, spectrum, shapes, flat.
    Every grown quarter is compared with every photo quarter; with `aligned` (the
    texture was made from the photo's own layout) the quarter at the same place is
    left out, so that lining up gives no advantage.

    That ratio has a blind spot: a bland texture whose every part looks like the
    photo's average scores well, because an average is close to everything. With
    `variety=True` a second dict is returned that closes it (an energy distance
    between the two sets of quarters): twice the grown-to-photo distance, minus the
    distance among grown quarters, minus the distance among photo quarters, over the
    last. 0 = the grown quarters are distributed like the photo's, variety included;
    a texture with too little variety is no longer rewarded for it."""
    full = load_image(ref_path, 512).to(dev)
    ref, pal = quarters(full), palette(F_small(full))
    fns = {
        "vgg": lambda a, b: dist(feats, a, b),
        "resnet": lambda a, b: dist(res, a, b),
        "bands": bands,
        "spectrum": spectrum,
        "shapes": lambda a, b: shapes(a, b, pal),
        "flat": flatness,
    }
    out, fair = {}, {}
    gq = [(i, q) for g in grown for i, q in enumerate(quarters(g.to(dev)))]
    # pairs of grown quarters from different places (or different seeds), for the variety term
    step = max(1, len(gq) // 4 + 1)
    gg = [(a, (a + step) % len(gq)) for a in range(len(gq))][:12]
    for name, fn in fns.items():
        e_pp = sum(fn(a, b) for a, b in itertools.combinations(ref, 2)) / 6
        gp = [fn(q, ref[j]) for i, q in gq for j in range(4) if not (aligned and i == j)]
        e_gp = sum(gp) / len(gp)
        e_gg = sum(fn(gq[a][1], gq[b][1]) for a, b in gg) / len(gg)
        out[name] = e_gp / e_pp
        fair[name] = (2 * e_gp - e_gg - e_pp) / e_pp
    if variety:
        return out, fair
    return out


def F_small(img):
    import torch.nn.functional as F

    return F.avg_pool2d(img[None], 4)[0]


def report_fine(grown, ref_path, feats, res, dev, aligned=False, size=1024, tile=256):
    """`report` for the finest level: grown textures and the photo at `size` px, both cut into `tile`-px tiles
    (every other one, as on a chessboard: 8 of the 16 at the defaults), so that what the last doubling adds is
    not shrunk away before it is measured. The same six numbers, each divided by the same measurement among
    the photo's own tiles. With `aligned`, a grown tile is not compared with the photo tile at its own place."""
    full = load_image(ref_path, size).to(dev)
    n = size // tile
    at = [(y, x) for y in range(n) for x in range(n) if (x + y) % 2 == 0]
    cut = lambda img: [img[:, y * tile : (y + 1) * tile, x * tile : (x + 1) * tile] for y, x in at]
    ref, pal = cut(full), palette(F_small(full))
    fns = {"vgg": lambda a, b: dist(feats, a, b), "resnet": lambda a, b: dist(res, a, b), "bands": bands, "spectrum": spectrum,
           "shapes": lambda a, b: shapes(a, b, pal), "flat": flatness}
    gq = [(i, q) for g in grown for i, q in enumerate(cut(g.to(dev)))]
    out = {}
    for name, fn in fns.items():
        pp = [fn(a, b) for a, b in itertools.combinations(ref, 2)]
        gp = [fn(q, ref[j]) for i, q in gq for j in range(0, len(ref), 2) if not (aligned and i == j)]
        out[name] = (sum(gp) / len(gp)) / (sum(pp) / len(pp))
    return out
