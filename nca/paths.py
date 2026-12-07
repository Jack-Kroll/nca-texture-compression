"""Long thin cracks as paths (experimental; needs scipy and scikit-image).

A crack a photo wide is a few hundred pixels out of a million: no statistic a rule is trained on feels it, and a
rule that only sees its neighbours cannot decide to run one across the picture. So the path is not left to the
rule. Where cracks run is drawn by a few lines of ordinary code (a wandering line, with the photo's own lengths,
headings and wiggle), the rules are told how close each cell is to the nearest path, and what they learn is
what a crack looks like along one. The same division of labour as the brick courses (nca.data.find_lines).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

CHANNELS = 2  # what `closeness` gives a rule to read
STEP = 24.0   # pixels (of 1,024 across the photo) over which a path's course is measured and laid out


def _longest(pixels):
    """The longest path through a set of connected skeleton pixels {(y, x)}: its pixels in order."""
    nb = lambda p: [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (p[0] + dy, p[1] + dx) in pixels]

    def far(start):
        seen, order = {start: None}, [start]
        for p in order:
            for q in nb(p):
                if q not in seen:
                    seen[q] = p
                    order.append(q)
        path, p = [], order[-1]
        while p is not None:
            path.append(p)
            p = seen[p]
        return path

    return far(far(next(iter(pixels)))[0])


def find_paths(image, thr=0.15, min_len=60, straight=0.5, gap=64, size=1024, faint=0.08, sure=0.7):
    """The photo's long cracks as paths: a list of (n, 2) arrays of (down, across) points, every pixel of the
    crack's centre line in order, in pixels of a `size`-pixel photo. (The first version smoothed them: the rules
    were then taught with paths a pixel or two off the crack, and drew a soft brown line. It also stopped where
    a crack turned faint: on the concrete photo 22 pieces, the longest 280 px; followed through, 50 and 288,
    with more of the real cracks and a few tangles in rough plaster; lower than 0.08 the tangles take over.)
    Only paths that are darker than both their sides along at least `sure` of their length are kept (_is_crack). The coherent thin-line map (nca.loss.line_map) above `thr`, thinned to its
    centre line; from every connected piece the longest path through it is taken, then the longest through what
    is left (its branches), while they are at least `min_len` long. A path whose ends are closer than `straight`
    times its length is a tangle in rough plaster, not a crack, and is dropped. Pieces of one crack are joined."""
    from scipy import ndimage
    from skimage.morphology import skeletonize

    from .data import load_image
    from .loss import line_map

    from skimage.filters import apply_hysteresis_threshold

    full = load_image(image, size)[None]
    # a crack is followed through its faint stretches: anything above `faint` that is joined to something above `thr`
    sk = skeletonize(apply_hysteresis_threshold(line_map(full, 9, 4 * full.mean(1).std().item())[0, 0].numpy(), faint, thr))
    lab, n = ndimage.label(sk, structure=np.ones((3, 3)))
    paths = []
    for i in range(1, n + 1):
        todo = [set(map(tuple, np.argwhere(lab == i)))]
        while todo:
            px = todo.pop()
            if len(px) < min_len:
                continue
            p = _longest(px)
            if len(p) < min_len:
                continue
            a = np.array(p, float)
            if np.linalg.norm(a[0] - a[-1]) >= straight * len(p):
                paths.append(a)
            near = {(y + dy, x + dx) for y, x in p for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)}
            rest = px - near
            while rest:  # split what is left into connected pieces
                seed = rest.pop()
                piece, edge = {seed}, [seed]
                while edge:
                    y, x = edge.pop()
                    for q in [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]:
                        if q in rest:
                            rest.remove(q)
                            piece.add(q)
                            edge.append(q)
                todo.append(piece)
    grey = full[0].mean(0).numpy()
    # ... and evened out over 5 points: a path stepped from pixel to pixel zigzags, the generator copied the zigzag
    # as if it were the crack's own (1.2 px to and fro with little memory) and the rules drew it: a row of stitches
    paths = [_course(_on_the_dark(p, grey), 5) for p in _joined(paths, gap)]
    return [p for p in paths if _is_crack(p, grey) >= sure]


def _is_crack(path, grey):
    """In what share of its points a path is darker than BOTH of its sides (3 to 5 pixels out) by 0.05 or more.
    A crack is, nearly all the way (0.7 to 1.0 on the concrete photo); a chain of dark specks in rough plaster
    that the tracer has strung together is not (0.3 to 0.65), and rules taught that such a chain is a crack draw
    cracks as chains of specks (the "stitches" of 2026-12-04)."""
    from scipy import ndimage

    soft = ndimage.gaussian_filter(grey, 0.7)
    along = np.gradient(_course(path, 15), axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
    side = np.stack([along[:, 1], -along[:, 0]], 1)
    read = lambda o: ndimage.map_coordinates(soft, [path[:, 0] + o * side[:, 0], path[:, 1] + o * side[:, 1]], order=1, mode="wrap")
    left, right = np.mean([read(o) for o in (3, 4, 5)], 0), np.mean([read(-o) for o in (3, 4, 5)], 0)
    return float(np.mean(np.minimum(left, right) - read(0) > 0.05))



def _on_the_dark(path, grey, reach=3, stiff=0.06):
    """A traced path moved onto the crack itself. The centre line of the thresholded line map runs beside the
    photo's darkest line as often as on it (concrete, 2026-12-04: on it at 49% of points, two or more pixels off
    at 22%), and rules taught "the crack is here" a pixel or two off the crack learn a soft band. For every point
    the brightness is read across the path, `reach` pixels to either side, and the darkest continuous line through
    those readings is taken (a step sideways from one point to the next costs `stiff` per pixel)."""
    from scipy import ndimage

    soft = ndimage.gaussian_filter(grey, 0.7)
    along = np.gradient(_course(path, 9), axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
    side = np.stack([along[:, 1], -along[:, 0]], 1)
    steps = np.arange(-reach, reach + 1)
    seen = np.stack([ndimage.map_coordinates(soft, [path[:, 0] + o * side[:, 0], path[:, 1] + o * side[:, 1]], order=1, mode="wrap") for o in steps], 1)
    move = stiff * np.abs(steps[:, None] - steps[None, :])
    cost, back = seen[0].copy(), np.zeros((len(path), len(steps)), int)
    for i in range(1, len(path)):
        total = cost[None, :] + move
        back[i], cost = total.argmin(1), total.min(1) + seen[i]
    k, picks = int(cost.argmin()), []
    for i in range(len(path) - 1, -1, -1):
        picks.append(k)
        k = back[i][k]
    off = steps[np.array(picks[::-1])]
    return path + off[:, None] * side


def _joined(paths, gap, bend=0.7):
    """A crack that fades for a stretch comes out of the line map in pieces. Two ends are joined when they are
    within `gap` pixels of each other and each piece, carried on the way it was heading, points at the other
    (within `bend` radians); nearest pairs first, each end used once."""
    paths = [p for p in paths]
    while True:
        best = None
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                for a in (paths[i], paths[i][::-1]):      # a ends where the join would be
                    for b in (paths[j], paths[j][::-1]):  # b starts there
                        v = b[0] - a[-1]
                        d = float(np.linalg.norm(v))
                        if d > gap or d < 1e-6:
                            continue
                        turn = lambda u, w: abs((math.atan2(u[0], u[1]) - math.atan2(w[0], w[1]) + math.pi) % (2 * math.pi) - math.pi)
                        k = min(24, len(a) - 1, len(b) - 1)
                        if turn(a[-1] - a[-1 - k], v) < bend and turn(v, b[k] - b[0]) < bend and (best is None or d < best[0]):
                            best = (d, i, j, a, b)
        if best is None:
            return paths
        _, i, j, a, b = best
        paths = [p for n, p in enumerate(paths) if n not in (i, j)] + [np.vstack([a, b])]


def _course(p, width=15):
    """A path's own course: its points averaged over `width` of them (the ends held), so the pixel-to-pixel
    jaggedness is gone and what is left is where the crack is heading."""
    h = width // 2
    e = np.vstack([p[:1].repeat(h, 0), p, p[-1:].repeat(h, 0)])
    return np.stack([np.convolve(e[:, c], np.ones(width) / width, "valid") for c in (0, 1)], 1)


def measure(paths, size=1024):
    """What a generator needs to know to draw more paths like these: how many per photo, how long, which way
    they head; how far the course swings away from the path's overall heading from one STEP to the next, and
    how much a swing remembers the last (a crack wanders but keeps going the way it was going: with turns that
    simply add up, the first version drew loops); and how far the centre line strays from its course from pixel
    to pixel, and how much that remembers the pixel before (a crack is jagged)."""
    lengths, heads, turns, pairs, stray, stray_pairs = [], [], [], [], [], []
    for p in paths:
        q = _course(p)
        lengths.append(float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()))
        heads.append(float(np.arctan2(p[-1, 0] - p[0, 0], p[-1, 1] - p[0, 1])))
        d = np.diff(q[:: int(STEP)], axis=0)
        t = (np.arctan2(d[:, 0], d[:, 1]) - heads[-1] + math.pi) % (2 * math.pi) - math.pi
        turns += list(t)
        pairs += list(zip(t[:-1], t[1:]))
        along = np.gradient(q, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
        side = ((p - q) * np.stack([along[:, 1], -along[:, 0]], 1)).sum(1)  # to one side of the course (+) or the other
        stray += list(side)
        stray_pairs += list(zip(side[:-1], side[1:]))
    sd = float(np.std(turns)) if turns else 0.0
    memory = float(np.clip(np.mean([a * b for a, b in pairs]) / (sd * sd + 1e-9), 0.0, 0.9)) if pairs else 0.0
    jag = float(np.std(stray)) if stray else 0.0
    jag_memory = float(np.clip(np.mean([a * b for a, b in stray_pairs]) / (jag * jag + 1e-9), 0.0, 0.98)) if stray_pairs else 0.0
    return {"count": len(paths), "lengths": lengths, "headings": heads, "swing": sd, "memory": memory,
            "jag": jag, "jag_memory": jag_memory, "size": size}


def generate(stats, seed, across=1, down=1, count=None):
    """New paths for a surface `across` x `down` photos in size: as many per photo as the photo had (give or take),
    each with one of the photo's lengths and one of its headings (either way along it). Its course is laid out
    in steps of STEP pixels, each swinging away from that heading as much as the photo's do and remembering the
    swing before as much as theirs; then every pixel along it is pushed to one side or the other as the photo's centre lines stray
    from their courses. In pixels of the photo at stats["size"], a point per pixel. count: exactly this many."""
    g = np.random.default_rng(seed)
    S, out = stats["size"], []
    m, jm = stats["memory"], stats["jag_memory"]
    for _ in range(g.poisson(stats["count"] * across * down) if count is None else count):
        n = max(1, round(g.choice(stats["lengths"]) / STEP))
        h = g.choice(stats["headings"]) + (math.pi if g.random() < 0.5 else 0.0)
        q, swing = [np.array([g.random() * S * down, g.random() * S * across])], g.normal(0, stats["swing"])
        for _ in range(n):
            q.append(q[-1] + STEP * np.array([math.sin(h + swing), math.cos(h + swing)]))
            swing = m * swing + g.normal(0, stats["swing"] * math.sqrt(1 - m * m))  # the spread of a swing stays what was measured
        q = np.array(q)
        t = np.linspace(0, n, int(n * STEP) + 1)                                # a point per pixel along the course
        q = _course(np.stack([np.interp(t, np.arange(n + 1), q[:, c]) for c in (0, 1)], 1), int(STEP) | 1)  # corners rounded off
        along = np.gradient(q, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
        side, v = np.zeros(len(q)), 0.0
        for i in range(len(q)):
            v = jm * v + g.normal(0, stats["jag"] * math.sqrt(1 - jm * jm))
            side[i] = v
        out.append(q + side[:, None] * np.stack([along[:, 1], -along[:, 0]], 1))
    return out


def stored_paths(stats):
    """measure()'s statistics as the twelve whole numbers a material file keeps: paths per photo; five lengths
    (in 4-pixel units: the middles of the first three quarters of the photo's lengths, of the next fifth, and of
    the longest twentieth, so that the few long ones are not lost); the heading they favour (256ths
    of a half turn) and how strongly (0 = none .. 255 = all one way); swing (128ths of a radian) and its memory
    (256ths); jaggedness (32nds of a pixel) and its memory (256ths)."""
    q = np.quantile(stats["lengths"], [0.125, 0.375, 0.625, 0.85, 0.975]) if stats["lengths"] else np.zeros(5)
    both = np.exp(2j * np.array(stats["headings"])).mean() if stats["headings"] else 0j   # a heading and its opposite are the same line
    byte = lambda v: int(min(255, max(0, round(v))))
    return (byte(stats["count"]), *[byte(v / 4) for v in q], byte((np.angle(both) / 2 % math.pi) / math.pi * 256) % 256, byte(abs(both) * 255),
            byte(stats["swing"] * 128), byte(stats["memory"] * 256), byte(stats["jag"] * 32), byte(stats["jag_memory"] * 256))


def area_paths(stored, i, j, salt=0, size=1024):
    """The paths that start in the photo-sized area `i` across and `j` down of an endless surface, as a decoder
    lays them out: everything is drawn from a hash of the area's number, the path's and the draw's, so any piece
    of the surface agrees with its neighbours. The same walk as `generate`. Points in pixels (down, across) of
    the whole surface, `size` to an area."""
    from .rare import _hash

    count, q1, q2, q3, q4, q5, favour, strength, swing, memory, jag, jag_memory = stored
    swing, m, jag, jm = swing / 128, memory / 256, jag / 32, min(jag_memory / 256, 0.98)
    area = _hash(i, j, salt)
    u = lambda k, n: (_hash(area, k, n) + 0.5) / 4294967296
    bell = lambda k, n: math.sqrt(-2 * math.log(u(k, n))) * math.cos(2 * math.pi * u(k, n + 1))
    n_paths, p, cum, r = 0, math.exp(-count), math.exp(-count), u(-1, 0)   # how many: as chance would have it, about `count`
    while r > cum and n_paths < 4 * count + 8:
        n_paths += 1
        p *= count / n_paths
        cum += p
    out = []
    for k in range(n_paths):
        steps = max(1, int((q1, q1, q1, q1, q1, q2, q2, q2, q2, q2, q3, q3, q3, q3, q3, q4, q4, q4, q4, q5)[int(u(k, 0) * 20)] * 4 / STEP + 0.5))
        if strength < 26:
            h = 2 * math.pi * u(k, 1)
        else:  # about the favoured heading, either way along it
            h = favour / 256 * math.pi + bell(k, 20) * math.sqrt(-2 * math.log(strength / 255)) / 2 + (math.pi if u(k, 1) < 0.5 else 0.0)
        q, s = [np.array([(j + u(k, 2)) * size, (i + u(k, 3)) * size])], bell(k, 4) * swing
        for t in range(steps):
            q.append(q[-1] + STEP * np.array([math.sin(h + s), math.cos(h + s)]))
            s = m * s + bell(k, 30 + 2 * t) * swing * math.sqrt(1 - m * m)
        q = np.array(q)
        t = np.linspace(0, steps, int(steps * STEP) + 1)
        q = _course(np.stack([np.interp(t, np.arange(steps + 1), q[:, c]) for c in (0, 1)], 1), int(STEP) | 1)
        along = np.gradient(q, axis=0)
        along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
        side, v = np.zeros(len(q)), 0.0
        for t in range(len(q)):
            v = jm * v + bell(k, 100000 + 2 * t) * jag * math.sqrt(1 - jm * jm)
            side[t] = v
        out.append(q + side[:, None] * np.stack([along[:, 1], -along[:, 0]], 1))
    return out


def path_channels(stored, size, period=64, scale=1, at=(0, 0), salt=0, wrap=None):
    """(2, size, size) in 0..1, as `closeness` gives, for paths laid out by `area_paths`: what a decoder computes
    (the same sums as pathField in the web page). The grid is `scale` times finer than the layout and its first
    cell is at `at` (down, across) on the whole surface. The paths are drawn into squares of `texel` pixels (1
    pixel, or a quarter of a cell if that is more), distances measured there and averaged over each cell.
    wrap: the surface repeats after this many photos each way."""
    from scipy import ndimage

    px = 1024 / (period * scale)
    texel = max(1.0, px / 4)
    per, reach = round(px / texel), 40
    edge = math.ceil(reach / texel)
    n = size * per + 2 * edge
    mark = np.zeros((n, n), bool)
    y0, x0 = at[0] * px - edge * texel, at[1] * px - edge * texel
    far = 4 * max(stored[1:6]) + STEP + reach
    lo, hi = (lambda v: math.floor((v - far) / 1024)), (lambda v: math.floor((v + n * texel + far) / 1024))
    for j in range(lo(y0), hi(y0) + 1):
        for i in range(lo(x0), hi(x0) + 1):
            wi, wj = (i % wrap, j % wrap) if wrap else (i, j)
            for p in area_paths(stored, wi, wj, salt):
                p = p + np.array([(j - wj) * 1024.0, (i - wi) * 1024.0])
                pts = np.vstack([p, (p[1:] + p[:-1]) / 2])  # every point, and the ones half-way between, so the line has no gaps
                r, c = np.floor((pts[:, 0] - y0) / texel).astype(int), np.floor((pts[:, 1] - x0) / texel).astype(int)
                ok = (r >= 0) & (r < n) & (c >= 0) & (c < n)
                mark[r[ok], c[ok]] = True
    d = np.minimum(ndimage.distance_transform_edt(~mark), edge) if mark.any() else np.full((n, n), float(edge))
    d = torch.from_numpy(d[edge : n - edge, edge : n - edge]).float()
    d = (F.avg_pool2d(d[None, None], per)[0, 0] if per > 1 else d) * texel
    return torch.stack([(1 - d / 16).clamp(0, 1), (1 - d / (2 * px)).clamp(0, 1)])


def find_joints(image, lines, size=1024):
    """The short joints that cross a course of a regular pattern (the head joints of a brick wall): (segments,
    stats). `lines`: the pattern's line families from nca.data.find_lines; the first one that runs straight
    across or straight down is used (its lines are the bed joints), and nothing is found without one or with
    two (tiles: every edge is already an exact line).

    A brick is as long as the mason cut it, so these joints are not on any lattice and no wave or line input
    can say where they are. They are found one course at a time: a pixel is scored by where its colour lies
    between the average brick (0) and the average bed joint (1); a joint is a place where the score is high all
    the way up the course (the lowest of the three thirds counts, so a pale blotch on one brick is not one),
    the strongest first, none closer to another than half a typical brick.
    segments: [(2, 2) arrays] from bed joint to bed joint, (down, across) in pixels of a `size`-pixel photo,
    usable wherever paths are. stats: what `generate_joints` needs to lay out more, and "shade": a (size, size)
    map with one number per brick (see below)."""
    from .data import load_image

    flat = [l for l in lines if l[0] == 0 or l[1] == 0]
    if len(flat) != 1:
        return [], None
    fx, fy, off = flat[0]
    img = load_image(image, size).permute(1, 2, 0).numpy()
    upright = fy == 0  # the lines run down the photo: turn it, so that courses are rows
    if upright:
        img, fy = img.transpose(1, 0, 2), fx
    cyc = (np.arange(size) + 0.5) / size * fy - off / 256
    course, frac = np.floor(cyc).astype(int), cyc - np.floor(cyc)
    height = size / abs(fy)
    near = np.minimum(frac, 1 - frac) * height
    mortar, brick = img[near < 1.5].reshape(-1, 3).mean(0), img[near > height / 6].reshape(-1, 3).mean(0)
    axis = (mortar - brick) / max(float((mortar - brick) @ (mortar - brick)), 1e-6)
    score = ((img - brick) @ axis).clip(0, 1.5)
    rows_of = {c: np.where((course == c) & (frac > 0.2) & (frac < 0.8))[0] for c in np.unique(course)}
    rows_of = {c: r for c, r in rows_of.items() if len(r) >= 0.5 * height}  # a course cut by the photo's edge is left out
    profile = {}
    for c, r in rows_of.items():
        p = np.min([score[t].mean(0) for t in np.array_split(r, 3)], 0)
        profile[c] = np.convolve(np.r_[p[-2:], p, p[:2]], np.ones(5) / 5, "valid")
    def peaks(p, gap):  # the highest point within `gap` either side; of a flat top (the score is cut off at 1.5), its first pixel only
        top = lambda x: p[x] > 0.5 and p[x] >= p[np.arange(x + 1, x + gap + 1) % size].max() and p[x] > p[np.arange(x - gap, x) % size].max()
        return [x for x in np.argsort(-p) if top(x)]

    first = {c: sorted(peaks(p, 20)) for c, p in profile.items()}
    gaps = [np.diff(v) for v in first.values() if len(v) > 1]
    if sum(len(d) for d in gaps) < 4:
        return [], None
    # How long is a brick? The middle gap between first-pass peaks is too short wherever marks inside bricks pass
    # as joints (an ordinary photo of a wall, 2026-12-05: 102 px for bricks of 137). Better: the length that puts
    # the joints of every course on one comb. A course's joints, as turns of a brick length, point the same way
    # when the length is right (`comb`: 1 = exactly, about 1 / sqrt(joints) for joints at random); among lengths
    # that fit about as well as the best, the longest, since a half or a third of the right length fits as well.
    def comb(rows, L):
        fits = [abs(np.mean(np.exp(2j * np.pi * np.array(v) / L))) for v in rows.values() if len(v) > 1]
        return float(np.mean(fits)) if fits else 0.0

    def best_length(rows, lo, hi):
        cand = np.arange(lo, hi, 0.25)
        fit = np.array([comb(rows, L) for L in cand])
        if fit.max() <= 0:              # no course with two joints: nothing to fit, keep the middle of the range
            return float((lo + hi) / 2)
        tops = [i for i in range(len(cand)) if fit[i] == fit[max(0, i - 8) : i + 9].max()]   # the best within 2 px either side
        return float(cand[max(i for i in tops if fit[i] >= 0.93 * fit.max())])

    middle = float(np.median(np.concatenate(gaps)))
    length = best_length(first, 0.6 * middle, min(3.0 * middle, size / 2))
    found = {c: sorted(peaks(p, int(length / 2))) for c, p in profile.items()}
    length = best_length(found, 0.9 * length, 1.1 * length)   # once more on the joints kept: the photo's own brick length
    # how regular: every joint as a count of bricks from the photo's edge, less the course's own start, with the
    # photo's own brick length (a photo that holds seven and a half bricks is as regular as one that holds eight)
    turn = lambda c: np.angle(np.mean(np.exp(2j * np.pi * np.array(found[c]) / length))) / (2 * np.pi) if found[c] else 0.0
    start = {c: turn(c) % 1 for c in found}
    steps = [(start[c + 1] - start[c]) % 1 for c in found if c + 1 in found]
    step = float(np.angle(np.mean(np.exp(2j * np.pi * np.array(steps)))) / (2 * np.pi) % 1) if steps else 0.5
    off_by = [(x / length - start[c] + 0.5) % 1 - 0.5 for c in found for x in found[c]]   # in brick lengths
    own = length
    n = max(1, round(size / length))
    length = size / n  # for laying out: a whole number of bricks across the photo, so that a wide surface can go on without a seam
    stats = {"length": length, "step": step, "start": float(start[min(found)] - min(found) * step) % 1, "spread": float(np.std(off_by)) * length,
             "own_length": own, "comb": comb(found, own),
             "courses": abs(fy), "offset": off, "size": size, "upright": bool(upright),
             # found joints for every joint a wall of this bond would have (one a brick length in every whole course):
             # 1.0 on the brick wall, 0.15 on boards with a butt joint here and there (see make.py)
             "share": sum(len(v) for v in found.values()) / max(1, len(found) * size / own)}
    stats["long"], stats["by_course"] = _long_bricks(found, profile, own)
    edge = lambda c: (c + off / 256) / fy * size - 0.5
    segs = [np.array([[edge(c), x], [edge(c + 1), x]], float) for c in found for x in found[c]]
    # A number for every brick: where its average brightness ranks among the photo's bricks (0 darkest .. 1 lightest),
    # filled in over the brick. A rule that reads it can learn that bricks differ from each other, each as a whole.
    grey, bricks, shade = img.mean(2), [], np.full((size, size), 0.5, np.float32)
    for c in found:
        ends = [0] + list(found[c]) + [size]
        bricks += [(c, a, b, float(grey[rows_of[c]][:, a + 2 : max(a + 3, b - 2)].mean())) for a, b in zip(ends[:-1], ends[1:]) if b - a >= 4]
    for (c, a, b, _), rank in zip(bricks, np.argsort(np.argsort([v[3] for v in bricks]))):
        shade[max(int(round(edge(c) + 0.5)), 0) : min(int(round(edge(c + 1) + 0.5)), size), a:b] = (rank + 0.5) / len(bricks)
    stats["shade"] = torch.from_numpy(shade.T.copy() if upright else shade)
    if upright:
        segs = [s[:, ::-1].copy() for s in segs]
    return segs, stats


def _long_bricks(found, profile, length):
    """(share, by course): how many of a wall's pairs of bricks are laid as one brick twice as long (0..1), and
    whether that goes by course (courses of long bricks between courses of short ones: an English bond).

    Two joints two brick lengths apart are either a long brick or a joint the finder missed, and the distance
    does not say which. The place between them does: under a missed joint the score a joint is found by is
    raised though not enough to count; in the middle of a long brick it is what it is in the middle of any
    brick. So a pair counts as one long brick where the score halfway is no higher than it is halfway along
    nine in ten of the ordinary bricks. Measured 2026-12-07: a mossy wall in English bond 0.43 of pairs by the
    distances alone; square cobblestones 0.37, there all missed joints.
    0 where fewer than eight pairs pass or they are under a tenth of the wall: a few are as likely mistakes."""
    at = lambda c, x: float(profile[c][(int(round(x)) + np.arange(-4, 5)) % len(profile[c])].max())
    ones, twos = [], {}
    for c, v in found.items():
        for a, b in zip(v[:-1], v[1:]):
            g = (b - a) / length
            if 0.7 < g < 1.3:
                ones.append((c, at(c, (a + b) / 2)))
            elif 1.7 < g < 2.3:
                twos.setdefault(c, []).append(at(c, (a + b) / 2))
    if len(ones) < 8 or not twos:
        return 0.0, False
    bar = float(np.quantile([v for _, v in ones], 0.9))
    long_in = {c: sum(v <= bar for v in vs) for c, vs in twos.items()}
    short_in = {c: sum(1 for cc, _ in ones if cc == c) for c in found}
    n_long, n_short = sum(long_in.values()), len(ones)
    share = n_long / max(1e-9, n_long + n_short / 2)
    if n_long < 8 or share < 0.1:
        return 0.0, False
    # by course: a course's own share against its number's parity
    per = {c: long_in.get(c, 0) / max(1e-9, long_in.get(c, 0) + short_in[c] / 2) for c in found if long_in.get(c, 0) + short_in[c] >= 3}
    cs = sorted(per)
    even, odd = [per[c] for c in cs if c % 2 == 0], [per[c] for c in cs if c % 2]
    by_course = bool(len(even) >= 2 and len(odd) >= 2 and abs(np.mean(even) - np.mean(odd)) >= 0.6)
    return float(share), by_course


def generate_joints(stats, seed, across=1, down=1):
    """Joints for a surface `across` x `down` photos in size, laid out as the photo's are: in every course one per
    brick length, each course starting `step` of a brick further along than the one above (half, in a running
    bond), every joint off its place by a random amount with the photo's spread. Segments as find_joints gives."""
    g = np.random.default_rng(seed)
    S, L, n = stats["size"], stats["length"], stats["courses"]
    wide, tall = (down, across) if stats["upright"] else (across, down)
    edge = lambda c: (c + stats["offset"] / 256) / n * S - 0.5
    segs = []
    for c in range(-1, n * tall + 1):
        for j in range(round(S * wide / L)):
            x = (L * (j + stats["start"] + c * stats["step"]) + g.normal(0, stats["spread"])) % (S * wide)
            segs.append(np.array([[edge(c), x], [edge(c + 1), x]], float))
    return [s[:, ::-1].copy() for s in segs] if stats["upright"] else segs


def _wobble(c, j, salt):
    """About -2..2 with unit spread, from a course and a joint number alone (numbers or arrays of them): the four
    bytes of a hash, added up."""
    from .rare import hash_array

    h = hash_array(c, j, salt).astype(np.int64)
    return (sum((h >> s) & 255 for s in (0, 8, 16, 24)) - 510) / 147.224


def stored_joints(stats, lines, shades=1):
    """find_joints' statistics as the six whole numbers a material file keeps (see nca.model.NCA.joints).
    shades: 1 if the rule also reads a number per brick. The last number holds that in bit 0, the share of pairs
    of bricks laid as one long brick in bits 1 to 6 (63rds), and in bit 7 whether that goes by course."""
    family = next(i for i, l in enumerate(lines) if l[0] == 0 or l[1] == 0)
    last = int(bool(shades)) | round(stats.get("long", 0.0) * 63) << 1 | int(bool(stats.get("by_course"))) << 7
    return (family, round(stats["size"] / stats["length"]), round(stats["start"] * 256) % 256, round(stats["step"] * 256) % 256,
            min(255, round(stats["spread"] / (stats["size"] / 64) * 32)), last)


def model_joints(model, size, period=64, scale=1, at=(0, 0), salt=0, wrap=None):
    """The joint channels a rule with `joints` reads (two, or three with a number per brick), for a grid as in joint_channels."""
    family, bricks, start, step, spread, last = model.joints
    shades, long, by_course = last & 1, ((last >> 1) & 63) / 63, bool(last >> 7)
    fx, fy, off = model.lines[family]
    if fy == 0:  # the courses run down the picture: work it out turned, and turn the answer back
        return joint_channels((abs(fx), off, bricks, start / 256, step / 256, spread / 32), size, period, scale, at[::-1], salt, wrap, shades, long, by_course).transpose(1, 2)
    return joint_channels((abs(fy), off, bricks, start / 256, step / 256, spread / 32), size, period, scale, at, salt, wrap, shades, long, by_course)


def joint_channels(joints, size, period=64, scale=1, at=(0, 0), salt=0, wrap=None, shades=0, long=0.0, by_course=False):
    """(2, size, size) in 0..1, as `closeness` gives, for joints laid out by formula instead of drawn: what a
    decoder computes. joints: (courses per photo, line offset in 256ths, bricks per photo, start, step, spread)
    with start and step in bricks and spread in layout cells. A cell is `scale` to a layout cell and the grid's
    first cell sits at `at` on the whole surface, as in nca.data.line_channels.
    Joint j of course c is at (j + start + c * step) bricks along, off by its own wobble; a cell's distance is
    to the nearest joint of its own course, or to the end of one in the course above or below.
    wrap: the surface repeats after this many photos each way; courses and joints are then numbered round it,
    so the layout repeats with it.
    shades: also give a third channel, a number in 0..1 for the brick a cell is in (the one whose left joint is
    the nearest joint to its left), any value equally likely: a hash of its course and joint number.
    long: this share of the pairs of bricks are laid as one brick twice as long: the joint between the two is
    left out, by a hash of the course and the pair, or with by_course in every pair of every second course and
    in none of the others (an English bond). Which joints are between a pair's two bricks goes by a hash of the
    course, so that long bricks do not line up from course to course."""
    from .rare import hash_array

    n, off, bricks, start, step, spread = joints
    y, x = torch.meshgrid(torch.arange(size) + int(at[0]), torch.arange(size) + int(at[1]), indexing="ij")
    px = 1024 / (period * scale)                              # everything in pixels of a 1,024-pixel photo
    yc, xc = (y + 0.5) * px, (x + 0.5) * px
    cyc = yc / 1024 * n - off / 256
    course = torch.floor(cyc).long()
    length, best = 1024 / bricks, torch.full((size, size), 1e9)
    left, mine = torch.full((size, size), -1e9), torch.zeros(size, size, dtype=torch.long)
    edge = lambda c: (c + off / 256) / n * 1024
    for dc in (-1, 0, 1):
        c = course + dc
        away = torch.zeros_like(yc) if dc == 0 else (yc - edge(c + 1)).clamp(min=0) if dc < 0 else (edge(c) - yc).clamp(min=0)
        cw = c % (n * wrap) if wrap else c
        j0 = torch.floor(xc / length - start - cw * step + 0.5).long()
        if long:
            par = torch.from_numpy((hash_array(cw.numpy(), 0 * cw.numpy(), salt + 3) & np.uint32(1)).astype(np.int64))
            whole_course = cw % 2 == 0
        for dj in ((-2, -1, 0, 1) if long else (-1, 0, 1)):
            j = j0 + dj
            jw = j % (bricks * wrap) if wrap else j
            w = torch.from_numpy(_wobble(cw.numpy(), jw.numpy(), salt)).float()
            xj = torch.floor(length * (j + start + cw * step) + w * spread * 1024 / period) + 0.5  # on a whole pixel, as the photo's are
            if long:  # is this the joint between the two bricks of a pair laid as one?
                inner = (jw + par) % 2 == 1
                if wrap and (bricks * wrap) % 2:
                    inner &= jw != bricks * wrap - 1                      # an odd count round the surface: its last joint stays
                pair = torch.div(jw + par, 2, rounding_mode="floor")
                drawn = torch.from_numpy((hash_array(cw.numpy(), pair.numpy(), salt + 2) >> np.uint32(8)).astype(np.float64) / (1 << 24)) < long
                gone = inner & (whole_course if by_course else drawn)
                xj = torch.where(gone, torch.full_like(xj, 1e9), xj)
            best = torch.minimum(best, torch.hypot(xc - xj, away))
            if dc == 0:  # the brick this cell is in starts at the nearest joint to its left
                nearer = (xj <= xc) & (xj > left)
                left, mine = torch.where(nearer, xj, left), torch.where(nearer, jw, mine)
    out = [(1 - best / 16).clamp(0, 1), (1 - best / (2 * px)).clamp(0, 1)]
    if shades:
        cw = course % (n * wrap) if wrap else course
        out.append(torch.from_numpy((hash_array(cw.numpy(), mine.numpy(), salt + 1) >> np.uint32(24)).astype(np.float32)) / 255)
    return torch.stack(out)


def distance(paths, size=1024, wrap=True, reach=40):
    """(size, size): how far each pixel is from the nearest path, in pixels, at most `reach`. wrap: the surface
    repeats (a path leaving one edge comes back in at the other)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    if not len(paths):
        return torch.full((size, size), float(reach))
    pad = reach if wrap else 0
    im = Image.new("L", (size + 2 * pad, size + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    for p in paths:
        for oy in ((-size, 0, size) if wrap else (0,)):
            for ox in ((-size, 0, size) if wrap else (0,)):
                d.line([(x + ox + pad, y + oy + pad) for y, x in p], fill=255, width=1)
    dist = ndimage.distance_transform_edt(np.asarray(im) == 0)
    return torch.from_numpy(dist[pad : pad + size, pad : pad + size]).float().clamp(max=reach)


def closeness(dist, cells, wide=16.0):
    """(2, cells, cells) in 0..1 for a grid of `cells` across the distance map: how close each cell is to the
    nearest path, on two scales. The first reaches `wide` pixels (one layout cell of a 64-cell layout on a
    1,024-pixel photo): "a crack runs near here". The second reaches two cells of this grid: exactly where."""
    px = dist.shape[-1] / cells
    d = F.avg_pool2d(dist[None, None], int(px))[0, 0] if px > 1 else dist
    return torch.stack([(1 - d / wide).clamp(0, 1), (1 - d / (2 * px)).clamp(0, 1)])


class Guide:
    """The photo's paths as something both training scripts can read (same interface as nca.rare.Guide).
    A grown layout gets the photo's paths moved by a whole number of layout cells: a `where` is that move."""

    channels = CHANNELS

    def __init__(self, image, base, tiles=True, top=1024, paths=None, move=(True, True), extra=None, given=None):
        """paths: use these instead of looking for cracks. move: whether a grown layout's paths may be moved down
        and across (the joints of a brick wall have to stay in their courses: across only). extra: a (top, top)
        map in 0..1 that goes along as one more channel (a number per brick). given: a (2, top, top) map in 0..1
        that takes the place of the two closeness channels (where a cell lies within a thing: nca.blobs); the
        paths are then only used to say where there is something to look at."""
        self.base, self.top, self.free, self.extra, self.given = base, top, move, extra, given
        self.near = {}  # cells across the photo -> (cells, cells): closeness to the paths, whatever the channels are
        self.channels = CHANNELS + (extra is not None)
        self.paths = find_paths(image, size=top) if paths is None else paths
        self.dist = distance(self.paths, top, wrap=tiles)
        self.maps = {}  # cells across the photo -> (2, cells, cells)
        self.on = np.vstack(self.paths) / (top / base) if self.paths else np.zeros((0, 2))  # path points, in layout cells
        self.photo = (0, 0)

    def new(self, gen=None):
        return tuple(int(torch.randint(0, self.base, (), generator=gen)) * int(ok) for ok in self.free)

    def move(self):
        """A whole number of layout cells (down, across) by which what the photo has may be moved."""
        return [int(torch.randint(0, self.base, ())) * int(ok) for ok in self.free]

    def at(self, where, size, scale, origin=(0, 0), wrap=True):
        """Channels for a grid `scale` times finer than the layout, `size` cells from `origin` (in its own cells)."""
        cells = self.base * scale
        if cells not in self.maps:
            px = self.top // cells
            self.maps[cells] = closeness(self.dist, cells)
            self.near[cells] = self.maps[cells][0]
            if self.given is not None:
                self.maps[cells] = F.avg_pool2d(self.given[None], px)[0] if px > 1 else self.given
            if self.extra is not None:
                self.maps[cells] = torch.cat([self.maps[cells], F.avg_pool2d(self.extra[None, None], px)[0] if px > 1 else self.extra[None]])
        m = torch.roll(self.maps[cells], (where[0] * scale - int(origin[0]), where[1] * scale - int(origin[1])), (1, 2))
        return m[:, :size, :size]

    def focus(self, where):
        """A place worth looking at (in layout cells): somewhere on a path."""
        if not len(self.on):
            return None
        y, x = self.on[int(torch.randint(0, len(self.on), ()))]
        return (y + where[0]) % self.base, (x + where[1]) % self.base

    def target(self, where, scale, origin, size):
        """Where in the photo (in cells of this grid) the window must start so that the photo's paths lie exactly
        under the ones in a grown window at `origin`; None if there is no path in that window."""
        self.at(where, size, scale, origin)
        near = torch.roll(self.near[self.base * scale], (where[0] * scale - int(origin[0]), where[1] * scale - int(origin[1])), (0, 1))
        if near[:size, :size].max() <= 0:
            return None
        return origin[0] - where[0] * scale, origin[1] - where[1] * scale
