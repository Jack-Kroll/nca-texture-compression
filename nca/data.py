"""Image loading and the low-res guide."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


def open_square(path):
    """Open any image as RGB, the way up a phone or camera meant it to be shown,
    and keep the largest centred square."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def is_heic(head):
    """Whether a file's first bytes are those of an iPhone photo (HEIC/HEIF), which Pillow cannot read."""
    return head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1")


def heic_to_jpeg(src, out):
    """An iPhone photo as a JPEG, by macOS's own converter (sips), so that no extra library is needed. Returns
    `out`; ValueError where there is no converter (not a Mac) or it fails."""
    import shutil
    import subprocess

    if not shutil.which("sips"):
        raise ValueError("this is an iPhone photo (HEIC), which can only be read on a Mac here; save it as JPEG first")
    r = subprocess.run(["sips", "-s", "format", "jpeg", "-s", "formatOptions", "95", src, "--out", out], capture_output=True, text=True)
    if r.returncode or not os.path.exists(out):
        raise ValueError(f"the iPhone photo (HEIC) could not be converted: {(r.stderr or r.stdout).strip()[-200:]}")
    return out


def load_image(path, size):
    im = open_square(path).resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0


def looks_tileable(path, size=256):
    """True when the image's opposite edges continue into each other about as
    smoothly as neighbouring pixels do inside it."""
    a = np.asarray(open_square(path).resize((size, size), Image.LANCZOS), np.float32)
    inside = (np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean()) / 2
    seam = (np.abs(a[0] - a[-1]).mean() + np.abs(a[:, 0] - a[:, -1]).mean()) / 2
    return bool(seam < 1.5 * inside)


def plan_sizes(path, layout=64, max_top=1024):
    """Pick the finest resolution worth training for this image: the largest
    power of two it can fill (enlarging by at most 15%), up to max_top.
    Returns (top, levels)."""
    side = min(Image.open(path).size)
    if side * 1.15 < layout * 2:
        raise ValueError(f"image is {side}px on its short side; need at least {int(layout * 2 / 1.15) + 1}px")
    top = layout * 2
    while top * 2 <= min(side * 1.15, max_top):
        top *= 2
    return top, (top // layout).bit_length() - 1


def save_image(t, path, **kw):
    a = (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    Image.fromarray(a).save(path, **kw)


def make_guide(img, res):
    """Area-average a (3, H, W) image down to (3, res, res)."""
    return F.adaptive_avg_pool2d(img[None], res)[0]


def upsample_guide(guide, size):
    """Enlarge a (b, c, r, r) guide with plain bilinear filtering that wraps at
    the edges. This is exactly what a GPU does when it samples a small texture
    with LINEAR filtering and REPEAT wrapping, so a shader decoder needs no
    extra work to reproduce it."""
    r = guide.shape[-1]
    k = size // r
    g = F.pad(guide, (1, 1, 1, 1), mode="circular")
    g = F.interpolate(g, scale_factor=k, mode="bilinear", align_corners=False)
    return g[..., k : k + size, k : k + size]


def macro_stretch(path, res=8):
    """How stretched the photo's large-scale pattern is, as blur widths (down, across)
    in cells of the res x res variation map. Bark and streaky rust have tall bands,
    so their maps should be smoothed more down than across; an even surface gets
    the minimum both ways.

    Measured from how alike cells 1, 2 and 3 apart are in each direction when the
    photo is shrunk to the map's own size. Noise smoothed by width s has
    correlation exp(-d^2 / (4 s^2)) at distance d, so each distance gives an
    estimate s = d / sqrt(-4 ln r); the estimates are averaged."""
    a = np.asarray(open_square(path).resize((res, res), Image.LANCZOS), np.float32)
    a = a - a.mean((0, 1), keepdims=True)

    def width(axis):
        est = []
        for d in (1, 2, 3):
            x, y = (a[:-d], a[d:]) if axis == 0 else (a[:, :-d], a[:, d:])
            r = float((x * y).mean() / (np.sqrt((x**2).mean() * (y**2).mean()) + 1e-8))
            est.append(d / np.sqrt(-4 * np.log(min(max(r, 0.02), 0.98))))
        return float(np.clip(np.mean(est), 0.6, 4.0))

    return width(0), width(1)


def random_macro(palette, size, seed=0, blur=(1.0, 1.0)):
    """A new large-scale variation map: smooth, tileable random noise recoloured
    with the reference's own macro colours.

    palette: (3, r, r) the reference shrunk to a few pixels (its "macro" look).
    blur: (down, across) smoothing widths in map cells, see macro_stretch.
    Returns (3, size, size). Dark-to-light order of the noise picks dark-to-light
    colours from the palette, so the map uses the same colours in the same
    proportions as the photo, laid out differently every time."""
    g = torch.Generator().manual_seed(int(seed))
    n = torch.randn(size, size, generator=g)
    fy, fx = torch.fft.fftfreq(size)[:, None], torch.fft.fftfreq(size)[None, :]
    gauss = torch.exp(-2 * np.pi**2 * ((blur[0] * fy) ** 2 + (blur[1] * fx) ** 2))  # wraps around by construction
    n = torch.fft.ifft2(torch.fft.fft2(n) * gauss).real.flatten()
    pal = palette.flatten(1).cpu()
    pal = pal[:, pal.sum(0).argsort()]  # dark to light
    rank = n.argsort().argsort().float() / max(1, n.numel() - 1) * (pal.shape[1] - 1)
    lo = rank.floor().long().clamp(0, pal.shape[1] - 1)
    hi = (lo + 1).clamp(max=pal.shape[1] - 1)
    w = (rank - lo.float())[None]
    return (pal[:, lo] * (1 - w) + pal[:, hi] * w).reshape(3, size, size)


def _blur(x, sigma):
    """Gaussian blur of a (1, 1, H, W) image, wrapping at the edges."""
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1.0) ** 2 / (2 * sigma**2))
    k = (k / k.sum()).to(x)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="circular"), k[None, None, None, :])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="circular"), k[None, None, :, None])


def estimate_maps(img, relief=0.11, rough_mean=0.75, rough_spread=0.04):
    """Guess a normal map and a roughness map from a colour photo alone, for
    images that come without them. The old rule of thumb: darker is deeper.
      height    = brightness, split into bands by blur width, wider bands
                  counting for more (big features have more relief than grain)
      normal    = the slope of that height, scaled so the map tilts about as
                  much as real ones typically do (`relief` = spread of its x and y:
                  0.11; over 206 scanned materials the real spread is 0.02 to 0.25,
                  0.10 in the geometric middle. It was 0.22 until 2026-12-05, which made
                  polished stone look pitted and put the guess 18 degrees from the real
                  normals of 27 scans on average; at 0.11 it is 13, a flat map 11)
      roughness = `rough_mean`, a little lower where the photo is brighter
    Measured against 27 real map sets: the slope
    agrees weakly with the real normal map (correlation +0.2 on average, from
    -0.25 to +0.55), so treat the result as plausible, not correct. A network
    trained on 206 scans to do better did not.
    img: (3, H, W) in 0..1. Returns normal (3, H, W) and roughness (1, H, W) in 0..1.
    """
    lum = (img * torch.tensor([0.299, 0.587, 0.114]).to(img)[:, None, None]).sum(0)[None, None]
    unit = img.shape[-1] / 512  # blur widths are fractions of the image, not pixels
    h, prev = 0, lum
    for i in range(6):
        cur = _blur(lum, unit * 2.0**i)
        h, prev = h + 1.25**i * (prev - cur), cur
    dx = (torch.roll(h, -1, 3) - torch.roll(h, 1, 3))[0, 0]
    dy = (torch.roll(h, -1, 2) - torch.roll(h, 1, 2))[0, 0]  # y runs down the image
    k = 1.0
    for _ in range(8):  # pick the slope scale that gives the wanted tilt after normalising
        n = F.normalize(torch.stack([-k * dx, k * dy, torch.ones_like(dx)]), dim=0)  # green points up (OpenGL)
        k = k * relief / n[:2].std().clamp_min(1e-6)
    d = lum[0] - lum.mean()
    rough = rough_mean - rough_spread * d / d.std().clamp_min(1e-6)
    return n * 0.5 + 0.5, rough.clamp(0, 1)


def find_beat(path, period=64, n=256, threshold=60.0, most=2):
    """The regular beat of a man-made pattern, if the picture has one: up to `most`
    frequencies (across, down), in whole cycles per picture. Natural surfaces return [].

    A regular pattern puts sharp, lone spikes in the picture's spectrum. Each
    frequency's power is compared with the power just around it (the 80th
    percentile of the ring two to three steps away): a lone spike stands far above
    its surroundings; streaks, like bark's, raise a whole line of frequencies and
    do not. Measured 2026-12-02: brick courses 423, checkered tiles 141 and 108,
    the strongest frequency of eight natural surfaces 4 to 14.

    Of the spikes that pass, the one whose wave is strongest is taken (not the one
    that stands out most: see _beat_of), and a second in another direction if its
    wave is at least 0.3 times as strong (a checkerboard has two; a wall's courses one). A
    spike that is a multiple of a lower one that also passes is replaced by the
    lower. Half of a frequency is added when it is a whole number of at least 4
    cycles: brick courses alternate, so the pattern really repeats every two; below
    4 cycles the rule could learn where it is in the photo, which would bring the
    photo's repeat back on a wide surface. Frequencies stay below the layout grid's
    limit (period / 2)."""
    return _beat_of(np.asarray(open_square(path).convert("L").resize((n, n), Image.LANCZOS), np.float32), period, threshold, most)[0]


def _spikes(a, lim):
    """For every frequency up to `lim` cycles each way of a square grey picture: how many times its power
    stands above its surroundings (the 80th percentile of the ring two to three steps away), and its power.
    Both as (2 * lim + 1) squares with zero frequency in the middle; [fy + lim, fx + lim]."""
    n = a.shape[0]
    a = a - a.mean()
    power = np.abs(np.fft.fft2(a)) ** 2
    # the part of the spectrum that matters, with room for the rings: rows and columns -(lim + 3) .. lim + 3
    idx = np.arange(-lim - 3, lim + 4) % n
    win = power[np.ix_(idx, idx)].copy()
    c = lim + 3                       # where zero frequency sits in the window
    win[c, c] = np.nan                # the picture's average is not part of any ring
    size = 2 * lim + 1
    cut = lambda dy, dx: win[3 + dy : 3 + dy + size, 3 + dx : 3 + dx + size]
    rings = np.stack([cut(dy, dx) for dy in range(-3, 4) for dx in range(-3, 4) if max(abs(dx), abs(dy)) >= 2])
    # 80th percentile of each ring (39 values where the ring holds the average, which sorts to the end; else 40)
    rings = np.sort(rings, axis=0)
    count = (~np.isnan(rings)).sum(0)
    pos = 0.8 * (count - 1)
    lo_i = np.floor(pos).astype(int)
    take = lambda i: np.take_along_axis(rings, i[None], 0)[0]
    p80 = take(lo_i) + (pos - lo_i) * (take(lo_i + 1) - take(lo_i))
    return cut(0, 0) / (p80 + 1e-12), cut(0, 0)


def _beat_of(a, period=64, threshold=60.0, most=2):
    """find_beat on a square grey picture already in memory. Returns (frequencies, how far the main one
    stands above its surroundings)."""
    lim = period // 2 - 1
    ratio, power = _spikes(a, lim)
    fy, fx = np.mgrid[-lim : lim + 1, -lim : lim + 1]
    ok = ((fy > 0) | ((fy == 0) & (fx > 0))) & (np.hypot(fx, fy) >= 1.5) & (ratio > threshold)
    score = {(int(fx[y, x]), int(fy[y, x])): float(ratio[y, x]) for y, x in zip(*np.nonzero(ok))}
    # Which of the spikes is the pattern itself? Sharp edges put spikes at many multiples of the pattern's own
    # frequency, and the multiples often stand out more cleanly from their surroundings (on a floor of 8 x 8
    # grown tiles the third harmonic scored 1,087 and the tiles' own frequency 462), but the pattern's own
    # wave is by far the strongest (ten times the power there). So: any spike that passes, strongest wave first.
    strength = {(x, y): float(power[y + lim, x + lim]) for x, y in score}
    keep = []
    for x, y in sorted(score, key=lambda k: -strength[k]):
        if keep and strength[(x, y)] < 0.3 * strength[keep[0][2]]:
            break
        lower = [(kx, ky) for kx, ky in score if (kx, ky) != (x, y) and kx * y == ky * x and kx * x + ky * y > 0
                 and kx * kx + ky * ky < x * x + y * y and (x % kx == 0 if kx else True) and (y % ky == 0 if ky else True)]
        fx0, fy0 = min(lower, key=lambda t: t[0] ** 2 + t[1] ** 2) if lower else (x, y)
        if all(fx0 * ky != fy0 * kx for kx, ky, _ in keep) and len(keep) < most:      # a new direction
            keep.append((fx0, fy0, (x, y)))
    out = []
    for x, y, _ in keep:
        out.append((x, y))
        if x % 2 == 0 and y % 2 == 0 and (x * x + y * y) ** 0.5 / 2 >= 4:
            out.append((x // 2, y // 2))
    return out, (score[keep[0][:2]] if keep else 0.0)


def _comb(g, least=3, most=31):
    """Evenly spaced lines in a profile of brightness change (see find_grid): (cycles per picture, where the first
    line sits as a share of the picture, strength of a typical line over the profile's median, the edges each
    line found is made of), or None.

    Places where the change is six times its median size are edges. A dark or pale joint is two edges of
    opposite sign close together (within 6% of the picture: a wide joint between stone tiles) and counts as one
    line between them; an edge without a partner (tiles of two shades) is a line where it is. A spacing and a
    start are accepted when at least 0.8 of the places they predict hold a line (so half the true spacing
    fails: every other place is empty), at least three do, and at least 0.8 of all the line strength there is
    sits on those places (so twice the true spacing fails, and so do boards of all widths, however straight
    their edges). Places within 2% of the picture's edge are not counted either way: a line there is cut by
    the edge."""
    n = len(g) + 1
    e = np.abs(g)
    noise = float(np.median(e)) + 1e-6
    edges = []
    rim = max(4, round(0.02 * n))  # a joint at the picture's edge is cut by it: neither looked for nor missed
    for i in range(rim, len(e) - rim):
        if e[i] > 6 * noise and e[i] == e[i - 3 : i + 4].max() and not (edges and i - edges[-1] < 3):
            edges.append(i)
    pairs = sorted((b - a, a, b) for a, b in zip(edges, edges[1:]) if g[a] * g[b] < 0 and b - a <= 0.06 * n)
    used, pos, w, made = set(), [], [], []
    for _, a, b in pairs:  # closest partners first
        if a not in used and b not in used:
            used |= {a, b}
            pos.append((a * e[a] + b * e[b]) / (e[a] + e[b]))  # nearer the stronger edge: a bevel has one bold edge and one faint
            w.append(max(e[a], e[b]))
            made.append((a, b))
    for i in edges:
        if i not in used:
            pos.append(float(i))
            w.append(e[i])
            made.append((i,))
    if len(pos) < least:
        return None
    pos, w = np.array(pos), np.array(w)
    best = None
    for p in np.arange(n / most, n / (least - 0.5), 0.25):
        tol = max(2.0, 0.05 * p)
        for phi in np.arange(0, p, 1.0):
            teeth = np.arange(phi, n - 1, p)
            teeth = teeth[(teeth >= rim) & (teeth < n - 1 - rim)]
            if len(teeth) < least:
                continue
            d = np.abs(pos[None, :] - teeth[:, None])
            hit = d.min(1) <= tol
            found, on = hit.mean(), w[d.min(0) <= tol].sum() / w.sum()
            if hit.sum() >= least and found >= 0.8 and on >= 0.8 and (best is None or 2 * found * on / (found + on) > best[0] + 1e-9):
                best = (2 * found * on / (found + on), p, phi)
    if best is None:
        return None
    _, p, phi = best
    k = np.round((pos - phi) / p)
    ok = np.abs(pos - (phi + k * p)) <= max(2.0, 0.05 * p)
    line = {}  # the strongest line at each place
    for i in np.nonzero(ok)[0]:
        if int(k[i]) not in line or w[i] > w[line[int(k[i])]]:
            line[int(k[i])] = i
    at = np.array(sorted(line))
    i = np.array([line[j] for j in at])
    if len(at) >= 2:  # spacing and start again, from the lines themselves
        p, phi = (float(v) for v in np.polyfit(at, pos[i], 1))
    return n / p, ((phi + 1) % p) / n, float(np.median(w[i]) / noise), [made[j] for j in i]


def find_grid(path, n=512):
    """Thin straight lines at even spacing that run the whole way across or down the picture (the joints of a
    floor of large tiles, the edges of boards): {"across": ..., "down": ...}, each None or what _comb gives for
    the lines counted in that direction (cycles per picture as a fraction: 3.97 when the picture holds a
    little less than four tiles).

    find_beat looks for a lone spike in the spectrum, which a pattern with bold, wide features gives (brick
    courses, a checkerboard). Hairlines between large plain tiles give none: their power is spread thinly
    over many multiples, each below the bar (a floor of 4 x 4 tiles: 20 to 30 at multiples of 4, the bar
    is 60; survey of 2026-12-05). They are found here in the picture itself: the brightness change across
    a line is averaged along the line with its sign, so texture cancels and a line that runs the whole way
    adds up, and the profile that leaves is searched for an even comb. On 58 photos (the 18 in use and 40
    drawn at random): nothing on any natural surface, tiles and pavers found down to three lines."""
    a = np.asarray(open_square(path).convert("L").resize((n, n), Image.LANCZOS), np.float32)
    out = {}
    for name, axis in (("across", 1), ("down", 0)):
        d = np.diff(a, axis=axis)
        d = d if axis == 1 else d.T  # (along the lines, across them)
        g = d.mean(0)
        found = _comb(g)
        if found:
            # A line has to be there along its whole length. The end joints of blocks laid in a running bond stand
            # one above the other in every second course, and add up to an evenly spaced comb of half-strength
            # "lines" (a wall of large ribbed blocks, oblong pavers, 2026-12-05): cut into 16 pieces along its
            # length, such a line is there in half of them.
            share = []
            for edges in found[3]:
                v = sum(np.sign(g[i]) * d[:, i - 1 : i + 2].mean(1) for i in edges) / len(edges)
                piece = np.abs(v[: len(v) // 16 * 16].reshape(16, -1).mean(1))  # its size: between tiles of two shades the sign turns
                share.append((piece > 0.35 * np.percentile(piece, 75)).mean())
            if np.median(share) < 0.75:
                found = None
        out[name] = found[:3] if found else None
    return out


def _grid_cycles(path, lo=0.65, slack=0.04):
    """whole_cycles for a picture whose pattern only find_grid sees: the largest centred square part holding a
    whole number of tiles each way the lines run (within `slack` of a cycle over the whole part, so a line is
    never more than half that off at an edge), and its counts as frequencies."""
    ways = [(k, v[0]) for k, v in find_grid(path).items() if v]
    for a in np.arange(1.0, lo - 1e-9, -0.002):
        m = [round(a * c) for _, c in ways]
        if ways and all(3 <= k <= 31 and abs(a * c - k) <= slack for k, (_, c) in zip(m, ways)):
            return round(float(a), 3), [(k, 0) if way == "across" else (0, k) for k, (way, _) in zip(m, ways)]
    return 1.0, []


def _lines_there(a, freq, least=0.2):
    """Whether a beat found in a square grey picture is a pattern's own, or the overtone of something sparser.
    Four rows of large slabs with hairline joints put a clean spike at thirty cycles in the spectrum (sharp lines
    ring at every multiple of their spacing, and below four cycles a beat is not taken), and a material told
    "thirty rows" draws thirty broken joints (held-out marble, 2026-12-06). A real beat of k cycles straight
    across or down has a line, an edge or a ridge at every one of its k places; an overtone has one at a few.
    The picture's edge strength, averaged along the lines, is read at the comb of k places that fits best; a
    place counts if it is at least a quarter as strong as the three strongest; fewer than `least` of the places
    counting means an overtone. Measured on the 52 surveyed photos with such a beat: false readings 0.09 to
    0.18 (marble, two slab floors, a panelled wall, a scanned map), real patterns 0.21 to 1.0.
    A beat that runs at a slant is not tested."""
    fx, fy = freq
    if fx and fy:
        return True
    axis, k, n = (0, abs(fy), a.shape[0]) if fx == 0 else (1, abs(fx), a.shape[0])
    g = np.abs(np.diff(a, axis=axis).mean(axis=1 - axis))
    g = np.maximum.reduce([np.roll(g, d) for d in (-1, 0, 1)])
    best = None
    for phi in np.arange(0, n / k, 0.5):
        at = np.round(np.arange(phi, n - 1, n / k)).astype(int)
        v = g[at[at < len(g)]]
        if best is None or v.sum() > best.sum():
            best = v
    if (best >= 0.25 * np.sort(best)[-3:].mean()).mean() < least:
        return False
    # ... and an overtone of the simplest kind: every second place holds nearly all the strength, so the pattern's
    # own spacing is twice this one, and the count is odd, so it cannot be halved (an even count is: _beat_of adds
    # the half, and the two edges of every board or joint are then what the stronger places are). Eight and a
    # half boards in a crop ring at seventeen, and the material has boards half as wide as the photo's (deck
    # planks, 2026-12-06).
    # The same for every third place, whatever the count: a third is never added. (Every fourth and fifth were
    # tried too and changed readings that could not be checked by eye; left out.)
    for step in ((2, 3) if k % 2 else (3,)):
        if len(best) >= 3 * step and max(best[r::step].sum() for r in range(step)) >= 0.85 * best.sum():
            return False
    return True


def whole_cycles(path, lo=0.65, n=256, threshold=60.0):
    """A regular pattern is only found, and only useful, when the picture holds a whole
    number of its cycles: the waves given to the rule must run on unbroken where the
    texture repeats. A photo of a wall rarely obliges. This looks for the largest centred
    square part of the picture that does: (share of the side kept, frequencies found in
    it), or (1, []) when no part shows a usable regular beat (natural surfaces).

    Crops from the whole square down to `lo` of its side, in steps of 1%, are shrunk to
    n x n and given to the same detector as find_beat. The detector fires for crops within
    about a third of a cycle of a whole count, clearest at the exact one (measured on
    brick, 2026-12-03), so the crops are grouped by the main frequency found and each
    group is represented by its clearest crop. Groups less than half as clear as the
    clearest are dropped, and so are harmonics: a crop holding 13.5 courses shows a clear
    spike at 27, but what it found is half as long, in the photo, as what the 13-course
    crop found. Of the groups left, the one keeping most of the photo wins.

    Only square crops are tried, so nothing is stretched. A pattern regular in one
    direction along an edge of the picture (courses, planks, stripes) can always be
    fitted this way. A pattern regular in two directions needs a whole count both ways
    at once; if no square crop gives that, or only one of its two directions shows,
    the photo is treated as having no beat rather than a half-right one."""
    side = int(1.5 * n)
    full = open_square(path).convert("L").resize((side, side), Image.LANCZOS)

    def look(a):
        h = round(a * side)
        top = (side - h) // 2
        crop = np.asarray(full.crop((top, top, top + h, top + h)).resize((n, n), Image.LANCZOS), np.float32)
        freqs, score = _beat_of(crop, threshold=threshold)
        if freqs and not _lines_there(crop, freqs[0]):   # an overtone of something sparser, not a pattern of its own
            return [], 0.0
        return freqs, score

    def usable(freqs):  # along an edge, or two directions
        ways = {(fx, fy) for fx, fy in freqs if not any(fx * oy == fy * ox and (ox, oy) != (fx, fy) and ox * ox + oy * oy > fx * fx + fy * fy
                                                         for ox, oy in freqs)}
        return bool(freqs) and (len(ways) > 1 or all(fx == 0 for fx, _ in freqs) or all(fy == 0 for _, fy in freqs))

    steps = [round(1 - 0.01 * i, 2) for i in range(int(round((1 - lo) / 0.01)) + 1)]
    groups = {}  # main frequency -> (score, share kept, frequencies) of its clearest crop
    for a in steps:
        freqs, score = look(a)
        if usable(freqs) and (freqs[0] not in groups or score > groups[freqs[0]][0]):
            groups[freqs[0]] = (score, a, freqs)
    if not groups:
        return _grid_cycles(path, lo)  # no bold regular beat: hairlines between large tiles are looked for another way
    whole = look(1.0)
    for main, g in list(groups.items()):  # the uncropped photo stands for its group unless a crop is clearly better
        if usable(whole[0]) and whole[0][0] == main and whole[1] >= 0.9 * g[0]:
            groups[main] = (g[0], 1.0, whole[0])
    best = max(g[0] for g in groups.values())
    groups = {m: g for m, g in groups.items() if g[0] >= 0.5 * best}
    length = {m: g[1] / np.hypot(*m) for m, g in groups.items()}  # of one cycle, in widths of the whole photo
    harmonic = lambda m: any(abs(length[o] / length[m] - k) < 0.06 * k for o in groups if o != m for k in (2, 3, 4))
    left = {m: g for m, g in groups.items() if not harmonic(m)} or groups
    main, (_, a, freqs) = max(left.items(), key=lambda t: (t[1][1], t[1][0]))
    if a != 1.0:  # finer steps around the clearest crop
        fine = {a: look(a)}
        for da in np.arange(-0.008, 0.0081, 0.002):
            if a + da <= 1:
                v = look(a + da)
                if usable(v[0]) and v[0][0] == main:
                    fine[a + da] = v
        a = max(fine, key=lambda k: fine[k][1])
        freqs = fine[a][0]
    return round(float(a), 3), freqs


def find_lines(path, beat, n=512, threshold=10.0, most=2):
    """Where the lines of a regular pattern run (mortar joints, tile edges), exactly: up to `most`
    (across, down, offset) triples. Lines of one family lie where across * u + down * v = offset
    (mod 1), u and v being the position in the photo from 0 to 1, and offset is stored in 256ths.

    The waves of the beat say roughly where a cell is in the pattern; they change too slowly from
    one pixel to the next to mark a line. But the lines themselves are regular too: the picture's
    *edges* (how fast brightness changes across a line) repeat with the pattern, so their spectrum
    has spikes at whole-number mixes of the beat's frequencies (a checkerboard's waves run along
    the diagonals, its edges along the axes: the sum and the difference of the two). For each such
    frequency the change in brightness *in its own direction* is taken, and its spike tested like
    a beat, but against a lower bar (`threshold` times its surroundings: only frequencies the
    pattern can have are looked at, and thin lines spread their power evenly over many multiples,
    so the lowest one does not stand out as a beat does: 32 on the tiles photo). The strongest
    are kept, one per direction and the lowest multiple that passes, and the phase of each says
    where its lines sit. Returns [] when there is no beat or no clear line."""
    if not beat:
        return []
    a = np.asarray(open_square(path).convert("L").resize((n, n), Image.LANCZOS), np.float32)
    down, across = np.gradient(a)
    lim = 63
    mixes = {(0, 0)}
    for fx, fy in beat:
        mixes = {(x + k * fx, y + k * fy) for x, y in mixes for k in range(-2, 3)}
    mixes = {(-x, -y) if (y < 0 or (y == 0 and x < 0)) else (x, y) for x, y in mixes}
    seen, cand = {}, {}  # direction -> (spike ratios, powers, spectrum) of the brightness change that way
    for x, y in mixes:
        if (x, y) == (0, 0) or max(abs(x), abs(y)) > lim:
            continue
        g = int(np.gcd(x, y))
        way = (x // g, y // g)
        if way not in seen:
            change = np.abs(across * way[0] + down * way[1]) / np.hypot(*way)
            seen[way] = (*_spikes(change, lim), np.fft.fft2(change - change.mean()))
        ratio, power, coef = seen[way]
        if ratio[y + lim, x + lim] > threshold:
            cand[(x, y)] = (float(power[y + lim, x + lim]), coef[y % n, x % n])
    keep = []
    for x, y in sorted(cand, key=lambda k: -cand[k][0]):
        if keep and cand[(x, y)][0] < 0.2 * cand[keep[0][2]][0]:
            break
        lower = [k for k in cand if k != (x, y) and k[0] * y == k[1] * x and k[0] ** 2 + k[1] ** 2 < x * x + y * y
                 and (x % k[0] == 0 if k[0] else True) and (y % k[1] == 0 if k[1] else True)]
        fx0, fy0 = min(lower, key=lambda t: t[0] ** 2 + t[1] ** 2) if lower else (x, y)
        if all(fx0 * ky != fy0 * kx for kx, ky, _ in keep) and len(keep) < most:
            keep.append((fx0, fy0, (x, y)))
    # A beat straight across or down that no spike stands for, where find_grid sees evenly spaced hairlines at that
    # count (courses of large blocks: too few lines for a spike to stand out): the lines are there, take them.
    grid = None
    for fx, fy in beat:
        if (fx == 0) != (fy == 0) and len(keep) < most and all(fx * ky != fy * kx for kx, ky, _ in keep):
            grid = grid or find_grid(path)
            g, f = grid["across" if fy == 0 else "down"], abs(fx or fy)
            if g and abs(g[0] - f) < 0.1 and f <= lim:
                x, y = (f, 0) if fy == 0 else (0, f)
                cand[(x, y)] = (0.0, seen[(1, 0) if fy == 0 else (0, 1)][2][y % n, x % n])
                keep.append((x, y, (x, y)))
    out = []
    for x, y, _ in keep:
        # the change ~ cos(2 pi (x i + y j) / n + arg c) at pixel (j, i): largest where that is 0; pixel i sits at u = (i + 0.5) / n
        offset = -np.angle(cand[(x, y)][1]) / (2 * np.pi) + (x + y) / (2 * n)
        out.append((x, y, int(round((offset % 1) * 256)) % 256))
    return out


def line_channels(lines, size, period=64, scale=1, at=(0, 0)):
    """(2 * len(lines), size, size) in 0..1: for each family of lines, how close every cell is to the
    nearest one. First within one layout cell (1 on the line, falling to 0 a layout cell away), then
    within two cells of this grid: a ramp steep enough at every level to place the line to a fraction
    of a pixel. Positions as in beat_channels (`scale` grid cells across a layout cell, `at` the
    grid's place on the whole surface); whole numbers until the last moment."""
    y, x = torch.meshgrid(torch.arange(size) + int(at[0]), torch.arange(size) + int(at[1]), indexing="ij")
    den, out = 2 * scale * period, []
    for fx, fy, off in lines:
        cyc = ((fx * (2 * x + 1) + fy * (2 * y + 1)) % den).float() / den - off / 256   # cycles from the line
        cyc = cyc - torch.round(cyc)
        d = cyc.abs() * (period * scale / float(np.hypot(fx, fy)))                      # in cells of this grid
        out += [(1 - d / scale).clamp(0, 1), (1 - d / 2).clamp(0, 1)]
    return torch.stack(out)


def pattern_channels(beat, lines, size, period=64, scale=1, at=(0, 0)):
    """Everything a rule for a regular pattern reads about where it is: the beat's waves, then the
    closeness to the pattern's lines. None when the material has neither."""
    parts = ([beat_channels(beat, size, period, scale, at)] if beat else []) + ([line_channels(lines, size, period, scale, at)] if lines else [])
    return torch.cat(parts) if parts else None


def without_beat(img, freqs):
    """Take a regular pattern's own beat out of a small picture (..., r, r) that spans one
    photo: zero every frequency the pattern can produce (whole-number mixes of `freqs`)
    that an r x r picture can hold. What is left is how the surface varies apart from the
    pattern. Used for the variation map and for the block colours compared with it: on
    checkered tiles the photo shrunk to 8 x 8 is the checkerboard itself, and a random
    map in those colours then asks for light where the pattern wants dark. Patterns too
    fine for r x r (brick courses) are left alone."""
    r = img.shape[-1]
    seen, todo = {(0, 0)}, [(0, 0)]
    while todo:
        x, y = todo.pop()
        for fx, fy in freqs:
            for q in ((x + fx, y + fy), (x - fx, y - fy)):
                if q not in seen and max(abs(q[0]), abs(q[1])) <= 64:
                    seen.add(q)
                    todo.append(q)
    bins = [(y % r, x % r) for x, y in seen if (x, y) != (0, 0) and max(abs(x), abs(y)) <= r // 2]
    if not bins:
        return img
    spec = torch.fft.fft2(img)
    keep = torch.ones(r, r, device=img.device)
    for y, x in bins:
        keep[y, x] = 0
    return torch.fft.ifft2(spec * keep).real


def beat_channels(freqs, size, period=64, scale=1, at=(0, 0)):
    """(2 * len(freqs), size, size): for each frequency a cosine and a sine wave
    across the grid, in 0..1 like colour. `period` layout cells are one picture, so
    the waves tile and simply continue over a larger grid.

    `scale`: how many of this grid's cells lie across one layout cell (a refine level
    works at 2, 4, 8, ...); a fine cell gets the phase of its own centre, so the waves
    mean the same place on the surface at every level. `at`: (down, across) position
    of the grid's first cell on the whole surface, in its own cells, when the grid is
    a window of it."""
    y, x = torch.meshgrid(torch.arange(size) + int(at[0]), torch.arange(size) + int(at[1]), indexing="ij")
    den, out = 2 * scale * period, []
    for fx, fy in freqs:  # whole numbers until the last moment: no drift far from the origin
        ph = 2 * np.pi * ((fx * (2 * x + 1 - scale) + fy * (2 * y + 1 - scale)) % den).float() / den
        out += [torch.cos(ph), torch.sin(ph)]
    return torch.stack(out) * 0.5 + 0.5
