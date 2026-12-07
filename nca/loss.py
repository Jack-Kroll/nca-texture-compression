"""Texture loss: compare *statistics* of VGG features, not pixels.

Sliced optimal transport (Heitz et al. 2021, as used in later texture-NCA
work): project the features of both images onto random directions, sort, and
compare the sorted lists. Two images match when every feature shows up equally
often in both, wherever it sits. Extra "tag" channels (e.g. a guide image) can
be appended to the features so that statistics are matched *per region*.
"""
import torch
import torch.nn.functional as F
import torchvision.models as tvm

STYLE_LAYERS = (1, 6, 11, 18, 25)  # relu1_1 .. relu5_1 of VGG16
_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
_STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


class Features(torch.nn.Module):
    def __init__(self):
        super().__init__()
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1).features
        self.vgg = vgg[: max(STYLE_LAYERS) + 1].eval().requires_grad_(False)

    def forward(self, img):
        """img: (b, 3, h, w) in 0..1. Returns [image, relu1_1, ...]."""
        x = (img - _MEAN.to(img)) / _STD.to(img)
        feats = [x]
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in STYLE_LAYERS:
                feats.append(x)
        return feats


def _with_tags(f, tags, weight):
    if tags is None:
        return f
    t = F.interpolate(tags, f.shape[-2:], mode="bilinear", align_corners=False, antialias=True)
    scale = weight * f.detach().std()
    return torch.cat([f, t * scale], 1)


def sliced_ot(src, tgt, n_proj=32, tags_src=None, tags_tgt=None, share=1.0):
    """src, tgt: (b, c, n) point clouds with c-dimensional points.
    tags_*: (b, k, n) labels riding along with the points ("balanced" tags): each
    random direction also gets a random direction in label space, scaled so the
    labels spread the sorted values `share` times as much as the features do.
    Points then pair up with points that have similar labels, so the features
    are matched label by label, whatever the number of feature channels."""
    c, n = src.shape[-2:]
    proj = F.normalize(torch.randn(c, n_proj, device=src.device), dim=0)
    s = torch.einsum("bcn,cp->bpn", src, proj)
    t = torch.einsum("bcn,cp->bpn", tgt, proj)
    if tags_src is not None:
        pt = F.normalize(torch.randn(tags_src.shape[1], n_proj, device=src.device), dim=0)
        a = torch.einsum("bcn,cp->bpn", tags_src, pt)
        b = torch.einsum("bcn,cp->bpn", tags_tgt, pt)
        # labels that barely vary (an even material) are not allowed to dominate: floor of 0.05
        k = share * t.detach().std() / b.std().clamp(min=0.05)
        s, t = s + k * a, t + k * b
    s, t = s.sort()[0], t.sort()[0]
    if t.shape[-1] != n:
        t = F.interpolate(t, n, mode="nearest")
    return (s - t).square().sum() / src.shape[0]


def texture_loss(feats_src, feats_tgt, tags_src=None, tags_tgt=None, tag_weight=1.0, color_weight=1.0, n_proj=32,
                 balanced=False):
    """Sum of sliced-OT distances over the feature layers. The first layer is
    the image itself, so `color_weight` sets how much the plain colour palette
    counts next to the VGG layers.
    Tags: by default they are appended to the features as extra channels, scaled
    by `tag_weight` times the features' spread. Three label channels next to
    hundreds of feature channels then hardly affect which points pair up.
    With `balanced`, `tag_weight` is instead the labels' share in every sorted
    direction (see sliced_ot), which makes the matching truly region by region."""
    loss = 0.0
    for i, (fs, ft) in enumerate(zip(feats_src, feats_tgt)):
        w = (32 / n_proj) * (color_weight if i == 0 else 1.0)  # the loss keeps its size whatever n_proj is
        if balanced and tags_src is not None:
            size = lambda t, f: F.interpolate(t, f.shape[-2:], mode="bilinear", align_corners=False, antialias=True).flatten(2)
            loss = loss + sliced_ot(fs.flatten(2), ft.flatten(2), n_proj, size(tags_src, fs), size(tags_tgt, ft), tag_weight) * w
        else:
            fs = _with_tags(fs, tags_src, tag_weight)
            ft = _with_tags(ft, tags_tgt, tag_weight)
            loss = loss + sliced_ot(fs.flatten(2), ft.flatten(2), n_proj) * w
    return loss


def patch_color_loss(img, target, scales=(2, 4, 8, 16)):
    """Match how the *average colour of blocks* is distributed, for several
    block sizes. VGG statistics say little about features wider than a few
    cells; this term is what makes a layout patchy at the right sizes
    (a few big dark areas rather than the same darkness sprinkled evenly)."""
    loss = 0.0
    for s in scales:
        a = F.avg_pool2d(img, s).flatten(2) / 0.225
        b = F.avg_pool2d(target, s).flatten(2) / 0.225
        loss = loss + sliced_ot(a, b.expand(len(a), -1, -1), n_proj=16) * (s * s)
    return loss


def pixel_patch_loss(img, target, tags_src=None, tags_tgt=None, k=7, n_filters=48, n_proj=32):
    """Match how small pieces of the picture itself are distributed (k x k pixel patches,
    after Elnekave & Weiss 2022). The VGG layers summarise a neighbourhood and are
    forgiving about exactly what is in it; a thin dark line and a soft dark smudge
    excite them almost alike. Raw patches are not forgiving: a hairline crack through
    a patch gives responses a smudge cannot. Each of `n_filters` random filters (zero
    mean per colour channel, so plain colour is left to the colour term; unit length)
    turns every patch into one number; the numbers are then compared like any other
    feature layer, region labels included. Sized like one layer of the texture loss."""
    w = torch.randn(n_filters, 3, k, k, device=img.device)
    w = w - w.mean((2, 3), keepdim=True)
    w = w / w.flatten(1).norm(dim=1)[:, None, None, None]
    norm = lambda x: (x - _MEAN.to(x)) / _STD.to(x)
    fs, ft = F.conv2d(norm(img), w), F.conv2d(norm(target), w)
    crop = lambda t: None if t is None else t[..., k // 2 : t.shape[-2] - k // 2, k // 2 : t.shape[-1] - k // 2]
    fs, ft = _with_tags(fs, crop(tags_src), 1.0), _with_tags(ft, crop(tags_tgt), 1.0)
    return sliced_ot(fs.flatten(2), ft.flatten(2), n_proj) * (32 / n_proj)


def path_patch_loss(img, target, on, k=7, n_filters=48):
    """Match how the k x k pieces of picture *centred on a path* are distributed, where the two pictures share the
    path (`on`: (b, 1, h, w), above 0.5 on the path's own pixels, the same in both). pixel_patch_loss for a set of
    places instead of the whole picture: every random filter turns each of those pieces into one number, and the
    sorted numbers of the grown picture are compared with the photo's. It says nothing about which piece sits where
    along the path, so it cannot be met by averaging (a smooth, even line), and it sees the piece as a whole, so a
    row of ticks across the line is not the same as a crack with uneven edges, though both vary as much from point
    to point (measured 2026-12-04: change of brightness between neighbouring points on a path, photo 0.085, ticked
    0.07, smooth 0.02). Summed over the path's points and the filters, averaged over the batch."""
    w = torch.randn(n_filters, 3, k, k, device=img.device)
    w = w - w.mean((2, 3), keepdim=True)
    w = w / w.flatten(1).norm(dim=1)[:, None, None, None]
    norm = lambda x: (x - _MEAN.to(x)) / _STD.to(x)
    fs, ft = F.conv2d(norm(img), w), F.conv2d(norm(target), w)
    r = k // 2
    m = on[:, 0, r : on.shape[-2] - r, r : on.shape[-1] - r] > 0.5
    loss = 0.0
    for i in range(len(img)):
        if m[i].sum() >= 8:
            loss = loss + (fs[i][:, m[i]].sort(1)[0] - ft[i][:, m[i]].sort(1)[0]).square().sum()
    return loss / len(img)


def aligned_loss(feats_src, feats_tgt, keep, layers=(2, 3, 4), where=None):
    """Compare features *in place* (same position in both images), for the samples
    flagged in `keep` (b,): those whose target really is the same piece of surface.
    The texture loss only asks for the right mix of detail; this asks for the
    right detail in the right spot, e.g. a crack continuing where the coarse
    image shows one. Scaled like the sliced comparison (32 directions out of c),
    so the two can be weighed against each other; this one is always the larger.
    where: (b, 1, h, w) weights in 0..1 at image size, to compare only part of each picture (keep is then ignored)."""
    loss = 0.0
    for i in layers:
        fs, ft = feats_src[i], feats_tgt[i]
        d = (fs - ft).square()
        if where is not None:
            d = (d * F.interpolate(where, d.shape[-2:], mode="bilinear", align_corners=False, antialias=True)).sum()
        else:
            d = (d.sum((1, 2, 3)) * keep).sum()
        loss = loss + d * 32 / fs.shape[1] / len(fs)
    return loss


def ridge_map(img, k=9, contrast=0.1):
    """(b, 3, h, w) picture of the thin dark lines in a picture (b, 3, h, w): how much closing gaps of up to
    k pixels would brighten each pixel (a black top-hat of the brightness), relative to `contrast`, which the
    caller sets from the photo so that a clear line comes out near 1. In a photo of cracked plaster the cracks
    are a few percent of the pixels and every statistic of the picture barely feels them; in this picture they
    are all there is, so the same texture comparison applied to it is about how lines run, join and branch.
    Every step is differentiable (max-pooling), so it can be used on what a rule grows."""
    g = img.mean(1, keepdim=True)
    pad = k // 2
    dil = F.max_pool2d(F.pad(g, (pad,) * 4, mode="reflect"), k, 1)
    clo = -F.max_pool2d(F.pad(-dil, (pad,) * 4, mode="reflect"), k, 1)
    return ((clo - g) / contrast).clamp(0, 1).repeat(1, 3, 1, 1)


def _smooth(x, sigma):
    """Gaussian blur of (b, c, h, w), edges reflected."""
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1.0, device=x.device) ** 2 / (2 * sigma**2))
    k = (k / k.sum())[None, None]
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k[:, :, None, :].repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k[:, :, :, None].repeat(c, 1, 1, 1), groups=c)


def line_map(img, k=9, contrast=0.1, sigma=5.0):
    """(b, 1, h, w): thin dark lines that go somewhere. ridge_map also lights up on grit and speckle (most of a
    rough plaster wall); here it is weighed by how much everything within `sigma` pixels runs one way (the
    coherence of the structure tensor: near 1 along a crack, near 0 in speckle). On the test photos this
    leaves cracks and fissures and drops gravel and lichen entirely (2026-12-03)."""
    r = ridge_map(img, k, contrast)[:, :1]
    s = _smooth(r, 1.0)
    gx = F.pad(s, (1, 1, 0, 0), mode="replicate")
    gx = (gx[..., 2:] - gx[..., :-2]) / 2
    gy = F.pad(s, (0, 0, 1, 1), mode="replicate")
    gy = (gy[..., 2:, :] - gy[..., :-2, :]) / 2
    jxx, jyy, jxy = _smooth(gx * gx, sigma), _smooth(gy * gy, sigma), _smooth(gx * gy, sigma)
    coherence = ((jxx - jyy) ** 2 + 4 * jxy**2 + 1e-12).sqrt() / (jxx + jyy + 1e-9)
    return r * coherence


def line_share(path, size=1024):
    """How much of a photo is a network of thin dark lines (cracks, fissures): the share of its pixels where
    line_map is above 0.4. Measured 2026-12-03: cracked mud 3.7%, bark 2.3%, brick 2.3%, cracked plaster 0.7%,
    lichen rock, mossy rock, red ground, gravel, rust and tiles 0.2% or less."""
    from .data import load_image

    full = load_image(path, size)[None]
    return (line_map(full, 9, 4 * full.mean(1).std().item()) > 0.4).float().mean().item()


class Critic(torch.nn.Module):
    """A small network that learns to tell photo windows from grown ones, patch by
    patch (each output looks at about 46 x 46 pixels). The statistics above are met
    by a texture whose lines are broken or whose outlines are soft, as long as the
    mix of features is right; a critic is free to pick on whatever still gives the
    grown texture away. Used only while training; nothing of it is stored."""

    def __init__(self, width=32, bounded=True):
        super().__init__()
        # bounded: spectral norm, which keeps the critic's slope bounded, the usual way to keep this stable. It also
        # makes the critic slow to learn: against a finished mud material it told 61% of unseen windows apart after
        # 600 steps, where the same network without it reached 86% (2026-12-03).
        sn = torch.nn.utils.parametrizations.spectral_norm if bounded else (lambda m: m)
        conv = lambda i, o, stride: sn(torch.nn.Conv2d(i, o, 4, stride, 1 if stride == 2 else 0))
        act = torch.nn.LeakyReLU(0.2)
        self.net = torch.nn.Sequential(conv(3, width, 2), act, conv(width, 2 * width, 2), act,
                                       conv(2 * width, 4 * width, 2), act, conv(4 * width, 1, 1))

    def forward(self, img):
        return self.net((img - _MEAN.to(img)) / _STD.to(img))
