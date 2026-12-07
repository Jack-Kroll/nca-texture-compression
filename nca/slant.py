"""A wall, a floor or boards photographed at a slant: seen from the lines that should be parallel, and undone.

AN EXPERIMENT (2026-12-07). Reading a slant off how fine the texture is from one end of the photo to the other
does not work (tried 2026-12-05). Lines do: the course lines of a wall seen square on all have the same
slope; seen from one side, each line's slope changes steadily with its height, because they run towards one
point. find_slant measures that with the line finder of nca/slabs.py; straighten redraws the photo so that the
lines are parallel and level.

Only surfaces with lines can be read this way. A slanted photo of gravel or bark stays as it is.
"""
import numpy as np
from PIL import Image

from .slabs import STRIPS, N, _lines

LINES, FIT, CHANGE = 6, 0.9, 0.03   # when a photo counts as slanted: see find_slant


def find_slant(image):
    """None, or what the photo's lines say: {"down": the lines run down the photo, "lines": how many straight
    ones, "level": their slope in the middle of the photo, "change": how much the slope changes from one edge of
    the photo to the other (0 for parallel lines; 0.05 = three degrees), "fit": how much of the slopes' variation
    that steady change explains (0..1), "squeeze": the second lean, read off the lines' spacing (0 where that is
    not regular enough to say; see below), "slanted": there is something to undo: enough straight lines (6) with
    a steady enough change (0.9) that is large enough (0.03; scans seen square on stay under 0.02), or a squeeze.
    Where the change does not pass, "level" and "change" are given as 0. A photo is best measured again after
    straightening: lines missed in the slanted view are found in the straightened one, and only then does their
    spacing say anything (make.py does up to three rounds). Of the two ways lines can run, the one with
    the larger change that fits is given."""
    from .data import open_square

    grey = np.asarray(open_square(image).convert("L").resize((N, N), Image.LANCZOS), np.float32) / 255
    xs = (np.arange(STRIPS) + 0.5) * N / STRIPS - N / 2
    best = None
    for down, g in ((False, grey), (True, grey.T)):
        lines = _lines(g, least=3.5, drift=6, level=0.4)[0]                 # a slanted line may climb a third of a strip's width
        fits = [np.polyfit(xs, l, 1) for l in lines]
        keep = [(k, c - N / 2) for (k, c), l in zip(fits, lines) if np.abs(l - (k * xs + c)).max() <= 3]   # straight ones
        if len(keep) < 5:
            continue
        m, y0 = np.array(keep).T
        b, a = np.polyfit(y0, m, 1)
        fit = 1 - (m - (a + b * y0)).var() / max(m.var(), 1e-12)
        got = {"down": down, "lines": len(m), "level": float(a), "change": float(b * N), "fit": float(fit)}
        lean = bool(len(m) >= LINES and fit >= FIT and abs(got["change"]) >= CHANGE)
        # The other way of leaning shows in how far apart the lines are: evenly spaced lines (courses, ribs, boards
        # of one width) seen from below get closer together towards the top. The squeeze that spaces them most
        # evenly is taken, if it then is even (spacings within 0.12 of each other) and was clearly less so before.
        h = np.sort(y0)
        uneven = lambda q: float(np.std(np.diff(h / (1 + q * h))) / np.mean(np.diff(h / (1 + q * h))))
        tries = np.linspace(-1.0, 1.0, 201) / N                              # up to a doubling of the spacing across the photo
        q = float(tries[int(np.argmin([uneven(t) for t in tries]))])
        got["spacing"], got["spacing_evened"] = uneven(0.0), uneven(q)
        got["squeeze"] = q * N if len(h) >= LINES and uneven(q) <= 0.12 and uneven(0.0) - uneven(q) >= 0.05 else 0.0
        if not lean:
            got["level"] = got["change"] = 0.0                               # nothing to undo that way
        got["slanted"] = lean or got["squeeze"] != 0.0
        if best is None or (got["slanted"], abs(got["change"]) * got["fit"]) > (best["slanted"], abs(best["change"]) * best["fit"]):
            best = got
    return best


def straighten(image, out, slant):
    """Redraw the photo's middle square so that the lines find_slant measured are parallel and level, keep the
    largest centred square that has photo everywhere, and save it as `out`. Returns the share of the square's
    side that is kept.

    Lines that meet at one point are made parallel by sending that point infinitely far away; for lines running
    across, a point at x = -1 / b (b: the slope's change per pixel of height) and the map
    x' = x / (1 + b x), y' = y / (1 + b x) - a x' (a: the slope left over, taken out by sliding columns).
    Lines running the other way are taken as parallel already. Then the second lean, if any: y'' = y' / (1 + q y'),
    x'' = x' / (1 + q y'), which keeps the lines level and spaces them evenly."""
    from .data import open_square

    im = open_square(image)
    S = im.size[0]
    src = np.asarray(im, np.float32)
    if slant["down"]:
        src = src.transpose(1, 0, 2)
    a, b = slant["level"], slant["change"] / S                              # per pixel of this photo
    xo, yo = np.meshgrid(np.arange(S) - S / 2 + 0.5, np.arange(S) - S / 2 + 0.5)   # where each pixel of the new picture is
    q = slant.get("squeeze", 0.0) / S
    y1 = yo / (1 - q * yo)                                                  # back through the second lean ...
    x1 = xo * (1 + q * y1)
    x = x1 / (1 - b * x1)                                                   # ... and the first
    y = (y1 + a * x1) * (1 + b * x)
    u, v = x + S / 2 - 0.5, y + S / 2 - 0.5                                 # where it comes from
    ok = (u >= 0) & (u <= S - 1) & (v >= 0) & (v <= S - 1)
    from scipy import ndimage

    new = np.stack([ndimage.map_coordinates(src[..., c], [v, u], order=1, mode="nearest") for c in range(3)], -1)
    half = S // 2
    while half > 8 and not ok[S // 2 - half : S // 2 + half, S // 2 - half : S // 2 + half].all():
        half -= 1
    new = new[S // 2 - half : S // 2 + half, S // 2 - half : S // 2 + half]
    if slant["down"]:
        new = new.transpose(1, 0, 2)
    Image.fromarray(new.clip(0, 255).astype(np.uint8)).save(out)
    return 2 * half / S
