"""Straight joints at uneven spacing (stone slabs, a wall whose courses are not quite even): where they are.

AN EXPERIMENT (2026-12-06/07). The brick machinery (nca.data.find_lines, nca.paths.find_joints) needs a beat: the
same course height all the way down the photo, read off its spectrum. Slabs of marble have courses of different
heights; a pale brick wall has even courses whose lines run slightly off level, and averaged across the whole
photo they are too faint to be a beat (2026-12-06). Neither is found, and both come out as a rule
alone draws them: freehand.

find_slabs does not ask for a beat. It follows each course line across the photo strip by strip (a line may
drift a little from strip to strip), then finds the short joints that cross each course as find_joints does.
slab_channels lays such a pattern out afresh by formula, for a decoder.
"""
import numpy as np
import torch
from PIL import Image

N = 512        # the photo is searched at this size
STRIPS = 16    # ... in this many upright strips; a line may move DRIFT pixels from one strip to the next
DRIFT = 2
LEVEL = 1.0    # what a pixel of drift costs a line, in units of a strip's strength: a line stays level unless the photo says otherwise
CAP = 6.0      # see _lines


def _lines(grey, least=3.0, apart=7, weak=0.4, whole=0.75, drift=DRIFT, level=LEVEL):
    """Lines running across `grey` (N x N, 0..1), darker or lighter than what is above and below them.
    ([(STRIPS,) array of the line's height in each strip], [strength], sign, total, busy). A line's strength: how
    surely its strips differ from their surroundings, on average (see below; 6 at most). total: strength times
    depth, added up over the lines. busy: see below."""
    from scipy import ndimage

    # Against the middle value of the 21 rows around, not their average: an average is pulled down by a dark
    # joint, and the rows either side of the joint then stand out as two light lines of their own.
    v = grey - ndimage.median_filter(grey, size=(21, 1), mode="reflect")
    v = ndimage.uniform_filter1d(v, 3, axis=0, mode="reflect")                # a joint is a few rows thick
    # How surely each row of each strip differs: its average over the strip against how much it varies along the
    # strip (a joint is off by the same amount all along; a dark spot on a brick is not), held to CAP either way
    # so that no one strip can carry a line.
    w = v.reshape(N, STRIPS, N // STRIPS)
    amount = w.mean(2).T                                                      # (strip, row)
    S = (amount / (w.std(2).T / np.sqrt(N // STRIPS) + 0.002)).clip(-CAP, CAP)
    best = ([], [], -1, 0.0)
    for sign in (-1, 1):
        Z = sign * S
        pad = lambda a: np.pad(a, drift, constant_values=-1e9)
        shifts = lambda a: np.stack([pad(a)[k : k + N] - level * abs(k - drift) for k in range(2 * drift + 1)])   # a[y + k - DRIFT], less what moving costs
        F, B = Z.copy(), Z.copy()
        for s in range(1, STRIPS):
            F[s] += shifts(F[s - 1]).max(0)
        for s in range(STRIPS - 2, -1, -1):
            B[s] += shifts(B[s + 1]).max(0)
        through = (F + B - Z) / STRIPS                                        # the best line through each (strip, row)
        mid = STRIPS // 2
        T = through[mid]
        lines, strengths, amounts = [], [], []
        for y in np.argsort(-T):
            if T[y] < least:
                break
            if any(abs(y - l[mid]) < apart for l in lines):
                continue
            line = np.zeros(STRIPS, int)
            line[mid] = y
            for s in range(mid + 1, STRIPS):                                  # follow it to the right ...
                c = np.arange(max(0, line[s - 1] - drift), min(N, line[s - 1] + drift + 1))
                line[s] = c[np.argmax(B[s][c] - level * np.abs(c - line[s - 1]))]
            for s in range(mid - 1, -1, -1):                                  # ... and to the left
                c = np.arange(max(0, line[s + 1] - drift), min(N, line[s + 1] + drift + 1))
                line[s] = c[np.argmax(F[s][c] - level * np.abs(c - line[s + 1]))]
            if any(np.mean(np.abs(line - l) < apart) > 0.3 for l in lines):   # runs into one already found
                continue
            if np.mean(Z[np.arange(STRIPS), line] >= 2.0) < whole:            # a course line is there all the way across
                continue
            lines.append(line)
            strengths.append(float(T[y]))
            amounts.append(float(sign * amount[np.arange(STRIPS), line].mean()))
        # a mark that runs along the middle of every brick is as sure as a joint and much fainter: only lines at
        # least `weak` times as deep as the photo's deeper lines are joints
        if lines:
            bar = weak * np.percentile(amounts, 75)
            keep = [i for i in range(len(lines)) if amounts[i] >= bar]
            lines, strengths, amounts = [lines[i] for i in keep], [strengths[i] for i in keep], [amounts[i] for i in keep]
        total = float(np.dot(strengths, amounts))
        if total > best[3]:
            # how much else in the photo runs the same way: of the rows of all strips that are not on a line found,
            # the share that differ from their surroundings as surely as a line does. Slabs are quiet between
            # their joints; the grain of wood or bark is lines all the way.
            off = np.ones((STRIPS, N), bool)
            for l in lines:
                for k in range(-4, 5):
                    off[np.arange(STRIPS), np.clip(l + k, 0, N - 1)] = False
            busy = float((np.abs(S[off]) >= 3.0).mean()) if off.any() else 1.0
            best = (lines, strengths, sign, total, busy)
    if not best[0]:
        return [], [], 1, 0.0, 1.0
    order = np.argsort([l.mean() for l in best[0]])
    return [best[0][i] for i in order], [best[1][i] for i in order], best[2], best[3], best[4]


def _height(line, size):
    """A line's height at every pixel column of a `size`-pixel photo (it is known in the middle of each strip)."""
    xs = (np.arange(STRIPS) + 0.5) * size / STRIPS
    return np.interp(np.arange(size) + 0.5, xs, (line + 0.5) * size / N)


def find_slabs(image, size=1024, weak=0.4):
    """(paths, stats) or ([], None). paths: the course lines and the joints that cross the courses, each an
    (n, 2) array of (down, across) points in pixels of a `size`-pixel photo, for nca.paths.Guide. stats: what
    `measure_slabs` needs, "shade" (a (size, size) tensor with a number in 0..1 for every slab: where its average
    brightness ranks among the photo's slabs), and what was found: "lines", "strength" (of the course lines, see
    _lines), "joints", "upright" (the courses run down the photo)."""
    from .data import load_image

    img = load_image(image, size).permute(1, 2, 0).numpy()
    small = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((N, N), Image.LANCZOS), np.float32) / 255

    def search(field):
        flat, tall = _lines(field), _lines(field.T)
        return (True, *tall) if tall[3] > flat[3] else (False, *flat)

    upright, lines, strength, sign, total, busy = search(small.mean(2))
    # Mortar is often no darker than the bricks, only greyer. So the lines found by brightness say what colour a
    # line is and what colour a slab is, and the photo is searched again by where each pixel lies between the two.
    for _ in range(2):
        if len(lines) < 2:
            break
        s = small.transpose(1, 0, 2) if upright else small
        hs = np.stack([np.interp(np.arange(N) + 0.5, (np.arange(STRIPS) + 0.5) * N / STRIPS, l + 0.5) for l in lines])
        near = np.abs(np.arange(N)[None, :, None] + 0.5 - hs[:, None, :]).min(0)
        line_c, slab_c = s[near < 1.5].mean(0), s[near > 5].mean(0)
        axis = (line_c - slab_c) / max(float(np.linalg.norm(line_c - slab_c)), 1e-6)
        again = search((small - slab_c) @ axis)
        if again[4] <= total:
            break
        upright, lines, strength, sign, total, busy = again
    if len(lines) < 3:
        return [], None
    if upright:
        img = img.transpose(1, 0, 2)
    ys = np.stack([_height(l, size) for l in lines])                          # (lines, size)
    ys = np.sort(ys, 0)
    # The joints across each course, found as the course lines were: the photo by where each pixel's colour lies
    # between the average slab and the average course line; in every course, a column that stands out from the
    # columns around it, by the same amount all the way up the course, and at least `weak` times as far as the
    # course lines themselves do.
    from scipy import ndimage

    rows = np.arange(size)[:, None] + 0.5
    near = np.abs(rows[None] - ys[:, None, :]).min(0)                         # (size, size): pixels to the nearest course line
    line_c, slab_c = img[near < 1.5].mean(0), img[near > 8].mean(0)
    depth = max(float(np.linalg.norm(line_c - slab_c)), 1e-6)
    field = (img - slab_c) @ ((line_c - slab_c) / depth)
    cols = np.arange(size)
    found, heights = {}, []
    for c in range(len(ys) - 1):
        top, bottom = ys[c], ys[c + 1]
        h = float((bottom - top).mean())
        heights.append(h)
        if h < 10:
            continue
        band = np.stack([field[np.clip((top + f * (bottom - top)).astype(int), 0, size - 1), cols] for f in np.linspace(0.2, 0.8, max(4, int(h * 0.6)))])
        band = band - ndimage.median_filter(band, size=(1, 41), mode="wrap")
        band = ndimage.uniform_filter1d(band, 5, axis=1, mode="wrap")
        amount = band.mean(0)
        sure = amount / (band.std(0) / np.sqrt(len(band) / 4) + 0.004)       # neighbouring rows say much the same: count a quarter
        gap = max(8, int(0.6 * h))                                            # no slab is much shorter than it is high
        ok = (sure >= 3.0) & (amount >= weak * depth)
        top_of = lambda x: ok[x] and amount[x] >= amount[np.arange(x + 1, x + gap + 1) % size].max() and amount[x] > amount[np.arange(x - gap, x) % size].max()
        found[c] = sorted(int(x) for x in np.where(ok)[0] if top_of(x))
    paths = [np.stack([y, cols + 0.5], 1) for y in ys]
    for c, xs in found.items():
        paths += [np.array([[ys[c][x], x + 0.5], [ys[c + 1][x], x + 0.5]]) for x in xs]
    grey_full, slabs, shade = img.mean(2), [], np.full((size, size), 0.5, np.float32)
    which = (rows[None] >= ys[:, None, :]).sum(0) - 1                         # the course every pixel is in (-1 above the first line)
    for c, xs in found.items():
        ends = [0] + xs + [size]
        for a, b in zip(ends[:-1], ends[1:]):
            if b - a >= 4:
                m = which[:, a:b] == c
                slabs.append((c, a, b, float(grey_full[:, a:b][m].mean()) if m.any() else 0.5))
    for (c, a, b, _), rank in zip(slabs, np.argsort(np.argsort([s[3] for s in slabs]))):
        shade[:, a:b][which[:, a:b] == c] = (rank + 0.5) / len(slabs)
    stats = {"lines": len(lines), "strength": float(np.mean(strength)), "sign": int(sign), "busy": busy, "upright": bool(upright), "size": size,
             "heights": heights, "found": found, "joints": sum(len(v) for v in found.values()),
             "shade": torch.from_numpy(shade.T.copy() if upright else shade)}
    if upright:
        paths = [p[:, ::-1].copy() for p in paths]
    return paths, stats


def measure_slabs(stats):
    """What laying out more needs: (courses to a photo, spread of their heights, slabs along a photo, spread of
    their lengths, step). Counts are whole numbers so that a wide surface can repeat without a seam; spreads are
    the standard deviation over the mean. step: how far along each course starts after the one above, in slabs
    (0.5 in a running bond), or None where the photo's courses start anywhere.

    Where the joints of every course sit on one comb (nca.paths.find_joints: 0.97 on a brick wall, 0.6 at least)
    the slabs have a length that goes with it and the spread is how far joints are off the comb. A wall that
    mixes whole bricks and halves has its best comb at half a brick: the length is then as many teeth as lie
    between two joints on average (two there). Where there is no comb the length is the photo's width over the
    joints in a course, and the spread is that of the distances between joints."""
    S = stats["size"]
    h = np.array(stats["heights"])
    h = h[h > 0.4 * np.median(h)]                                             # a line found twice makes a sliver
    f = {c: np.array(v) for c, v in stats["found"].items() if len(v) > 1}
    if not f:
        return max(2, round(S / float(h.mean()))), float(h.std() / h.mean()), 1, 0.0, None
    gaps = np.concatenate([np.diff(v) for v in f.values()])
    per = stats["joints"] / max(1, len(stats["found"]))                       # joints in a course
    turn = lambda v, L: np.exp(2j * np.pi * v / L).mean()
    comb = lambda L: float(np.mean([abs(turn(v, L)) for v in f.values()]))
    cand = np.arange(0.6 * np.median(gaps), min(3.0 * np.median(gaps), S / 2), 0.25)
    fit = np.array([comb(L) for L in cand])
    step = None
    if len(cand) and fit.max() >= 0.6:
        tops = [i for i in range(len(cand)) if fit[i] == fit[max(0, i - 8) : i + 9].max()]
        tooth = float(cand[max(i for i in tops if fit[i] >= 0.93 * fit.max())])   # the longest that fits: half a length fits as well
        L = tooth * max(1, round(S / tooth / per))
        off = np.concatenate([(v / tooth - np.angle(turn(v, tooth)) / (2 * np.pi) + 0.5) % 1 - 0.5 for v in f.values()])
        spread = float(np.std(off)) * tooth / L
        start = {c: np.angle(turn(v, L)) / (2 * np.pi) for c, v in f.items()}
        steps = np.array([(start[c + 1] - start[c]) % 1 for c in f if c + 1 in f])
        r = np.exp(2j * np.pi * steps).mean() if len(steps) else 0
        step = float(np.angle(r) / (2 * np.pi) % 1) if abs(r) > 0.6 and len(steps) >= 4 else None   # three courses do not make a bond
    else:
        L = S / per
        spread = float(gaps.std() / gaps.mean())
    return max(2, round(S / float(h.mean()))), float(h.std() / h.mean()), max(1, round(S / L)), min(spread, 0.5), step


def halves(stats):
    """The share of a wall's slabs that are laid as two halves (0..1): a wall that mixes whole bricks with half
    bricks and headers. Read off the distances between neighbouring joints in units of measure_slabs' length:
    those near a half against those near one. 0 where fewer than six in ten distances are one or the other (slabs
    of any length, as in the marble), and where halves are too few to tell from a joint found by mistake.

    Measured 2026-12-07: a pale brick wall 0.48 (48 halves and 26 wholes among 109 distances), a mossy wall 0.52,
    rectangular paving 0.29; three walls in running bond 0.00 to 0.02; marble slabs 0."""
    S = stats["size"]
    f = [np.array(v) for v in stats["found"].values() if len(v) > 1]
    if not f:
        return 0.0
    g = np.concatenate([np.diff(v) for v in f]) / (S / measure_slabs(stats)[2])
    half, whole = int(((g >= 0.35) & (g < 0.65)).sum()), int(((g >= 0.85) & (g < 1.15)).sum())
    if half + whole < 0.6 * len(g) or half < 0.1 * (half + whole):
        return 0.0
    return (half / 2) / (whole + half / 2)


def stored_slabs(stats):
    """measure_slabs' numbers as the six bytes a material file keeps (see nca.model.NCA.slabs): courses to a
    photo; spread of their heights x 200; slabs along a photo; spread of their lengths x 200; the step in 254ths,
    or 255 where courses start anywhere; in the last byte, bit 0: the courses run down the photo, bits 1 to 7:
    the share of slabs laid as two halves, in 127ths (see halves)."""
    n, hs, m, ls, step = measure_slabs(stats)
    return (min(255, n), min(255, round(hs * 200)), min(255, m), min(255, round(ls * 200)), 255 if step is None else round(step * 254) % 254,
            int(stats["upright"]) | round(halves(stats) * 127) << 1)


def slab_channels(slabs, size, period=64, scale=1, at=(0, 0), salt=0, wrap=None):
    """(3, size, size) in 0..1, as nca.paths.Guide gives for the photo's own lines (closeness to the nearest line
    on two scales, and a number for the slab a cell is in), for slabs laid out by formula: what a decoder
    computes. slabs: the six bytes of stored_slabs. A cell of the grid is `scale` to a layout cell and the grid's
    first cell sits at `at` on the whole surface; wrap: the surface repeats after this many photos each way.

    Course line c lies at (c + its own wobble) course heights; joint j of course c at (j + the course's start +
    its own wobble) slab lengths. The wobbles are hashes of the numbers, sized so that heights and lengths vary
    as the photo's do, and never more than 0.4 either way, so lines keep their order. A course's start is the
    step times its number, or where there is no step a hash of it. Where the file says that a share of the slabs
    are laid as two halves, a slab is one of those by a hash of its numbers, and has one more joint halfway
    between its two; each half is a slab of its own."""
    from .paths import _wobble
    from .rare import hash_array

    n, hs, m, ls, step, last = slabs
    if last & 1:
        return slab_channels((n, hs, m, ls, step, last & ~1), size, period, scale, at[::-1], salt, wrap).transpose(1, 2)
    cut = (last >> 1) / 127                                                   # the share of slabs laid as two halves
    hs, ls = hs / 200 / np.sqrt(2), ls / 200 / np.sqrt(2)                     # a height lies between two wobbling lines
    px = 1024 / (period * scale)                                              # everything in pixels of a 1,024-pixel photo
    H, L = 1024 / n, 1024 / m
    y, x = np.meshgrid((np.arange(size) + int(at[0]) + 0.5) * px, (np.arange(size) + int(at[1]) + 0.5) * px, indexing="ij")
    wc = lambda c: c % (n * wrap) if wrap else c
    wj = lambda j: j % (m * wrap) if wrap else j
    edge = lambda c: H * (c + np.clip(_wobble(wc(c), 0 * c, salt + 21) * hs, -0.4, 0.4))
    c = np.floor(y / H).astype(np.int64)
    c = np.where(y < edge(c), c - 1, np.where(y >= edge(c + 1), c + 1, c))
    best = np.minimum(y - edge(c), edge(c + 1) - y)
    cw = wc(c)
    start = (cw * (step / 254)) % 1 if step != 255 else (hash_array(cw, 0 * cw, salt + 22) >> np.uint32(8)).astype(np.float64) / (1 << 24)
    j0 = np.floor(x / L - start).astype(np.int64)
    left, mine, second = np.full(y.shape, -1e9), np.zeros(y.shape, np.int64), np.zeros(y.shape, bool)
    joint = lambda j: L * (j + start + np.clip(_wobble(cw, wj(j), salt + 23) * ls, -0.4, 0.4))
    for dj in (-1, 0, 1, 2):
        j = j0 + dj
        xj = joint(j)
        best = np.minimum(best, np.abs(x - xj))
        nearer = (xj <= x) & (xj > left)
        left, mine = np.where(nearer, xj, left), np.where(nearer, wj(j), mine)
        if cut:
            two = (hash_array(cw, wj(j), salt + 25) >> np.uint32(8)).astype(np.float64) / (1 << 24) < cut
            mid = (xj + joint(j + 1)) / 2
            best = np.where(two, np.minimum(best, np.abs(x - mid)), best)
            second = np.where(nearer, two & (x >= mid), second)
    shade = (np.where(second, hash_array(cw, mine, salt + 26), hash_array(cw, mine, salt + 24)) >> np.uint32(24)).astype(np.float32) / 255
    out = np.stack([np.clip(1 - best / 16, 0, 1), np.clip(1 - best / (2 * px), 0, 1), shade])
    return torch.from_numpy(out.astype(np.float32))


def show(image, out, size=1024):
    """The photo with the lines found drawn over it, beside the number given to each slab, beside a layout by formula."""
    from .data import open_square

    paths, st = find_slabs(image, size)
    a = np.asarray(open_square(image).convert("RGB").resize((size, size), Image.LANCZOS)).copy()
    if st is None:
        Image.fromarray(a).resize((size // 2, size // 2)).save(out, quality=88)
        return None
    for p in paths:
        k = int(max(abs(p[-1] - p[0]).max(), 1)) * 2
        pts = np.stack([np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(p)), p[:, d]) for d in (0, 1)], 1)
        a[np.clip(pts[:, 0].astype(int), 0, size - 1), np.clip(pts[:, 1].astype(int), 0, size - 1)] = (255, 230, 0)
    b = (st["shade"].numpy() * 255).astype(np.uint8)
    f = slab_channels(stored_slabs(st), size, 64, 16, salt=1, wrap=1)
    f = ((1 - f[1].numpy()) * (0.35 + 0.65 * f[2].numpy()) * 255).astype(np.uint8)
    Image.fromarray(np.concatenate([a, np.stack([b] * 3, -1), np.stack([f] * 3, -1)], 1)).resize((size * 3 // 2, size // 2), Image.LANCZOS).save(out, quality=88)
    return st
