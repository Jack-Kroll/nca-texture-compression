"""Turn any texture-like image into a material file, in one command.

    python make.py path/to/image.jpg [--name my_material]

Steps: check the image (size, whether it tiles), train the layout rule, train
the refine rule, join them into materials/NAME.nca and write preview figures.
A third rule grows a normal map and a roughness map from the colour, so the
material can be lit. It learns from real maps of the same surface if they are
given (or found in data/pbr/); otherwise from maps guessed from the photo.
Works best on surfaces (ground, walls, bark, fabric, metal); a picture with one
subject, like a face, has no repeating look to learn.
"""
import argparse
import os
import re
import subprocess
import sys
import time

from nca.data import find_lines, heic_to_jpeg, is_heic, looks_tileable, open_square, plan_sizes, whole_cycles

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--name", default=None)
p.add_argument("--layout-iters", type=int, default=4000)
p.add_argument("--refine-iters", type=int, default=3000)
p.add_argument("--hidden", type=int, default=96, help="size of the colour rules (32 is the small setting)")
p.add_argument("--maps-hidden", type=int, default=48, help="size of the maps rule (24 is the small setting)")
p.add_argument("--bits", type=int, default=8, help="bits per stored weight (5 is the small setting)")
p.add_argument("--init", default=None, help="name of an existing material to start the training from")
p.add_argument("--fast", action="store_true",
               help="about a third of the training, started from the existing material closest in colour")
p.add_argument("--normal", default=None, help="normal map of the same surface (found automatically in data/pbr/)")
p.add_argument("--rough", default=None, help="roughness map of the same surface")
p.add_argument("--maps-iters", type=int, default=3000)
p.add_argument("--no-maps", action="store_true", help="colour only, even if maps could be estimated")
p.add_argument("--spots", action="store_true", help="experimental: find the few things unlike the rest of the photo (a knot, a scar) and teach the rules to draw them where asked")
p.add_argument("--no-joints", action="store_true", help="for comparison: leave a wall's head joints to the rules even where they are found")
p.add_argument("--maps-pattern", action="store_true", help="now the default, kept so that older commands still run: a regular pattern's waves and lines are given to the maps rule too "
               "(train_maps.py --pattern), so that ridges and joints in the normal map run as straight as in the colour")
p.add_argument("--slabs", action="store_true", help="use the slab layout even where the rule would not: for slabs or bricks in courses that are not found as a regular pattern (uneven heights, lines that "
               "drift), tell both rules where the course lines and the joints across them are; a decoder lays them out afresh by formula "
               "(nca/slabs.py). Also writes results/NAME_slabs.jpg: grown for the photo's own lines, moved")
p.add_argument("--blobs", action="store_true", help="experimental: for a few large things on a plain ground (scars on aspen bark), tell both rules where each "
               "one's rim is and which cells are inside one; a decoder lays things out afresh by formula (nca/blobs.py). Also writes "
               "results/NAME_blobs.jpg: grown for the photo's own things, moved")
p.add_argument("--cells", action="store_true", help="experimental: for packed things (pebbles), tell both rules where each one's outline is; a decoder "
               "lays outlines out afresh by formula (nca/cells.py). Also writes results/NAME_cells.jpg: grown for the photo's own outlines, moved")
p.add_argument("--soften", action="store_true", help="experimental: a photo taken in hard light (a wider range of light than any scan has) is trained on "
               "with that range narrowed to a scan's (nca/light.py)")
p.add_argument("--no-straighten", action="store_true", help="leave a photo taken at a slant as it is (by default a wall, floor or boards whose lines "
               "run towards one point are redrawn with the lines parallel: nca/slant.py)")
p.add_argument("--whole", action="store_true", help="use the middle of the photo as it is, even where it is uneven from part to part")
p.add_argument("--decoders", action="store_true",
                help="also make materials/NAME_fast.nca, which grows in about a third of the time for about 6 KB more "
                     "(scripts/make_fast.sh; about 45 more minutes; look at results/fast_NAME.jpg before using it)")
p.add_argument("--beats", default=None, help="experiment: give the rules these waves, 'across,down across,down ...' in whole "
                "cycles to the photo, instead of looking for a regular pattern; no lines or joints are looked for")
p.add_argument("--plan", action="store_true", help="say what would be done with this photo (what is found in it, what is prepared) and stop before any training")
a = p.parse_args()

def closest_material(image, hidden):
    """The already-trained material whose photo has the nearest average colour."""
    import json

    import numpy as np
    from PIL import Image

    mean = lambda p: np.asarray(Image.open(p).convert("RGB").resize((16, 16)), np.float32).mean((0, 1))
    refs = json.load(open("materials/refs.json")) if os.path.exists("materials/refs.json") else {}
    best, target = None, mean(image)
    for m, ref in refs.items():
        runs_ok = all(os.path.exists(f"runs/{m}_{k}/model.pt") for k in ("layout", "refine"))
        if not runs_ok or not os.path.exists(ref) or os.path.abspath(ref) == os.path.abspath(image):
            continue
        info = json.load(open(f"runs/{m}_refine/run.json"))["info"]
        if info["hidden"] != hidden or info.get("bits", 8) != 8:
            continue
        d = float(np.abs(mean(ref) - target).sum())
        if best is None or d < best[0]:
            best = (d, m)
    return best[1] if best else None


name = a.name or re.sub(r"[^a-z0-9]+", "_", os.path.splitext(os.path.basename(a.image))[0].lower()).strip("_")
if is_heic(open(a.image, "rb").read(16)):  # an iPhone photo: Pillow cannot read it, macOS can convert it
    os.makedirs("data/prepared", exist_ok=True)
    a.image = heic_to_jpeg(a.image, f"data/prepared/{name}_photo.jpg")
    print(f"[make] iPhone photo (HEIC) converted to {a.image}", flush=True)
if not a.no_straighten:
    # A wall, a floor or boards photographed from one side or from below: its lines run towards a point instead of
    # side by side, and no pattern is found in it. Seen from the lines themselves and undone (nca/slant.py). Up to
    # three rounds: lines missed in the slanted view are found in the straightened one. A photo without lines, and
    # every scan tried (164 photos, 2026-12-07), is left as it is.
    from nca.slant import find_slant, straighten
    kept, stem0 = 1.0, os.path.splitext(os.path.basename(a.image))[0]
    maps0 = [a.normal or f"data/pbr/{stem0}_normal.jpg", a.rough or f"data/pbr/{stem0}_rough.jpg"]
    for _ in range(3):
        lean = find_slant(a.image)
        if not lean or not lean["slanted"]:
            break
        os.makedirs("data/prepared", exist_ok=True)
        if all(os.path.exists(m) for m in maps0):  # its real maps, if it has any, the same way
            maps0 = [f"data/prepared/{name}_straight_{tag}.png" for tag in ("normal", "rough")]
            for m, out in zip([a.normal or f"data/pbr/{stem0}_normal.jpg", a.rough or f"data/pbr/{stem0}_rough.jpg"] if kept == 1.0 else maps0, maps0):
                straighten(m, out, lean)
            a.normal, a.rough = maps0
        kept *= straighten(a.image, f"data/prepared/{name}_straight.png", lean)
        a.image = f"data/prepared/{name}_straight.png"
        print(f"[make] the photo was taken at a slant: {lean['lines']} lines running {'down' if lean['down'] else 'across'} it "
              + (f"turn by {abs(lean['change']) * 57.3:.1f} degrees from one edge to the other" if lean["change"] else "")
              + (" and " if lean["change"] and lean["squeeze"] else "")
              + (f"get {abs(lean['squeeze']):.2f} closer together across it" if lean["squeeze"] else "")
              + f": redrawn with the lines parallel{' and evenly spaced' if lean['squeeze'] else ''}, the middle {kept:.0%} kept ({a.image})", flush=True)
if a.fast:
    a.layout_iters, a.refine_iters, a.maps_iters = 1000, 1500, 1200
    a.init = a.init or closest_material(a.image, a.hidden)
    print(f"[make] fast: starting from {a.init or 'nothing (no trained material to start from)'}", flush=True)

MAPS_PATTERN = True  # 2026-12-07: the maps rule told where a pattern's lines are: corrugated iron's ridges ruled where they swayed; a brick wall and tiles unchanged; 200 to 400 bytes
SLABS = True  # 2026-12-07: slabs in courses that are no beat (nca/slabs.py): whole slabs and bricks on marble and a pale brick wall, freehand strokes and no courses without
JOINTS = True  # 2026-12-04: head joints of the brick wall straight and whole with it, tapered and slanted without
SPOTS = False  # one-off features (a knot): built, but the rules that can draw them are not yet as good on the rest of the surface
CRACKS = False  # long cracks along laid-out paths: built, not yet convincing
# A regular pattern (brick courses, tiles) can only be kept straight if the picture holds a whole number of
# its cycles. If a square part of the photo does and the whole does not, train on that part.
def lines_overrule(image, keep, found):
    """Whether the course lines of a wall say something else than the regular pattern found in its spectrum, and
    are to be believed. The spectrum of a wall of large blocks often has its strongest beat at an overtone (a
    sandstone wall of 6 courses read as 20, 2026-12-07; trained both ways); the line finder follows the course
    lines themselves. It overrules where it takes the photo for slabs in courses (the rule further down) and the
    pattern's courses are not its number of courses (the pattern's: its fastest beat straight across the courses,
    or twice a slanted one, a running bond's lattice, where it has no straight one; taken to the whole photo). Returns the line
    finder's courses, or None."""
    from nca.slabs import find_slabs, measure_slabs
    segs, laid = find_slabs(image)
    if not laid:
        return None
    n, hs, m, ls, st = measure_slabs(laid)
    if not (laid["strength"] >= 4.5 and hs <= 0.35 and laid["joints"] / max(1, laid["lines"] - 1) >= 1.5):
        return None
    along = [(abs(fx), fy) if laid["upright"] else (abs(fy), fx) for fx, fy in found]   # (cycles across the courses, cycles along them)
    straight = [k / keep for k, other in along if k and not other]
    # the pattern's courses are its fastest beat straight across them (the lines and joints are laid on that one;
    # a slower one is the bond's two-course repeat, and agreeing with that is not agreeing: a grey brick wall of
    # 20 courses read as 40 with a second beat of 20), or twice a slanted beat where it has no straight one
    said = [max(straight)] if straight else [2 * k / keep for k, other in along if k]
    return None if any(abs(c - n) <= max(1.0, 0.12 * n) for c in said) else n


def repeats_unlike(image, keep, found):
    """For a regular pattern of three cycles or fewer straight across or down the photo: how unlike each other
    its repeats are (the measure of nca/region.py: the most different repeat against the average of all, in
    brightness, colour, contrast and direction), or None for any other pattern. Two or three repeats are little
    to call a pattern on, and the spectrum also gives two "cycles" to a landscape (sky above, ground below) and
    to a surface with a shadow across it. Real ones: two plaster panels 0.05, three 0.21; a horizon 0.38 (three photos: the bar of 0.3 is a guess between them)."""
    import numpy as np

    from nca.region import WEIGHT, describe
    down = max([abs(fy) for fx, fy in found if fx == 0] or [0])
    across = max([abs(fx) for fx, fy in found if fy == 0] or [0])
    if not 0 < max(down, across) <= 3 or any(fx and fy for fx, fy in found):
        return None
    d, _ = describe(image)
    H, W = d.shape[:2]
    n = max(2, round(keep * min(H, W)))
    d = d[(H - n) // 2 : (H - n) // 2 + n, (W - n) // 2 : (W - n) // 2 + n]
    ey, ex = (np.linspace(0, n, (k or 3) + 1).round().astype(int) for k in (down, across))
    whole = d.reshape(-1, d.shape[-1]).mean(0)
    parts = np.array([d[ey[i] : ey[i + 1], ex[j] : ex[j + 1]].reshape(-1, d.shape[-1]).mean(0) for i in range(len(ey) - 1) for j in range(len(ex) - 1)])
    return float(np.sqrt((((parts - whole) * WEIGHT) ** 2).sum(1)).max())


keep, found = whole_cycles(a.image)
if a.beats:
    keep, found = 1.0, [tuple(int(v) for v in t.split(",")) for t in a.beats.split()]
    print(f"[make] --beats: the rules are given the waves {found}", flush=True)
unlike = repeats_unlike(a.image, keep, found) if found and not a.beats else None
if unlike is not None and unlike > 0.3:
    print(f"[make] the regular pattern {found} is set aside: its repeats are not alike ({unlike:.2f}; a pattern's stay under 0.3), "
          f"so this is more likely two things in view than one pattern", flush=True)
    keep, found = 1.0, []
if a.slabs and found:  # asked for: the slab layout in place of a pattern the spectrum reads (it reads an overtone of some block walls)
    print(f"[make] --slabs: the regular pattern {found} is set aside", flush=True)
    keep, found = 1.0, []
if found and SLABS and not a.cells and not a.beats:
    n = lines_overrule(a.image, keep, found)
    if n:
        print(f"[make] the regular pattern {found} is set aside: the photo's course lines make {n} courses of it", flush=True)
        keep, found = 1.0, []
if not found and not a.whole:
    # An ordinary photograph is often not one evenly seen surface (grass beside the road, a shadow, a trunk lit
    # from one side). Where the middle of the photo differs too much from part to part, the largest square that
    # does not is used instead (nca/region.py). A photo with a regular pattern is left alone: there the parts
    # differ because of the pattern (a floor of large dark and light tiles).
    from PIL import Image, ImageOps

    from nca.region import crop_region, find_region
    region = find_region(a.image)
    if region["box"]:
        x, y, side = region["box"]
        stem = os.path.splitext(os.path.basename(a.image))[0]
        os.makedirs("data/prepared", exist_ok=True)
        w = ImageOps.exif_transpose(Image.open(a.image)).size[0]
        maps = [a.normal or f"data/pbr/{stem}_normal.jpg", a.rough or f"data/pbr/{stem}_rough.jpg"]
        if all(os.path.exists(m) for m in maps):  # the same part of its real maps, if it has any
            k = [Image.open(m).size[0] / w for m in maps]
            a.normal, a.rough = (crop_region(m, tuple(round(v * f) for v in (x, y, side)), f"data/prepared/{name}_{tag}.png")
                                 for m, f, tag in zip(maps, k, ("normal", "rough")))
        print(f"[make] the photo is uneven from part to part ({region['uneven']:.2f}; scans stay under 0.6): using the largest "
              f"even square, {side} px at ({x}, {y}) ({region['picked']:.2f})", flush=True)
        a.image = crop_region(a.image, region["box"], f"data/prepared/{name}.png")
        keep, found = whole_cycles(a.image)
        if found and SLABS and not a.cells:
            n = lines_overrule(a.image, keep, found)
            if n:
                print(f"[make] the regular pattern {found} is set aside: the photo's course lines make {n} courses of it", flush=True)
                keep, found = 1.0, []
    elif region["uneven"] > 0.75:
        print(f"[make] the photo is uneven from part to part ({region['uneven']:.2f}; scans stay under 0.6) and no square "
              f"of at least 0.4 of its width is even: using the middle as it is"
              + (" (this may not be a picture of one surface at all)" if region["uneven"] > 1.5 else ""), flush=True)
beat = [f"f{fx},{fy}" for fx, fy in found]  # "f": a value starting with a minus sign would be read as an option
if keep != 1.0:
    stem = os.path.splitext(os.path.basename(a.image))[0]
    os.makedirs("data/prepared", exist_ok=True)

    def part(path, tag=""):
        im = open_square(path)
        s = im.size[0]
        h = round(keep * s)
        edge = (s - h) // 2
        out = f"data/prepared/{name}{tag}.png"
        im.crop((edge, edge, edge + h, edge + h)).save(out)
        return out

    maps = [a.normal or f"data/pbr/{stem}_normal.jpg", a.rough or f"data/pbr/{stem}_rough.jpg"]
    if all(os.path.exists(m) for m in maps):  # the same part of its real maps, if it has any
        a.normal, a.rough = part(maps[0], "_normal"), part(maps[1], "_rough")
    a.image = part(a.image)
    print(f"[make] regular pattern {found}: using the middle {keep:.1%} of the photo, which holds a whole number "
          f"of its cycles ({a.image})", flush=True)
# Hard light. Reported for every photo beyond what scans have; narrowed only on request, until a trained result says it helps.
from nca.light import MOST, light_range, soften
spans = light_range(a.image)
if spans > MOST:
    if a.soften:
        os.makedirs("data/prepared", exist_ok=True)
        _, power = soften(a.image, f"data/prepared/{name}_soft.png")
        a.image = f"data/prepared/{name}_soft.png"
        print(f"[make] hard light: the photo's light parts are {spans:.0f} times its dark parts (scans: {MOST:.0f} at most); "
              f"trained on with that narrowed (every brightness to the power {power:.2f} about the middle; {a.image})", flush=True)
    else:
        print(f"[make] hard light: the photo's light parts are {spans:.0f} times its dark parts (scans: {MOST:.0f} at most); "
              f"shadows will be learned as part of the surface (--soften narrows the range)", flush=True)
exact = find_lines(a.image, found) if not a.beats else []
if found and keep == 1.0:
    print(f"[make] regular pattern {found}, {len(exact)} famil{'y' if len(exact) == 1 else 'ies'} of exact lines", flush=True)
lines = [f"f{x},{y},{off}" for x, y, off in exact]  # where its joints or edges sit, to the fraction of a pixel
# Courses with short joints across them that are on no lattice (the head joints of a brick wall): found one by one
# in the photo and given to both rules, which otherwise draw them tapered and slanted.
joints = []
if JOINTS and exact and not a.no_joints:
    from nca.paths import find_joints
    segs, stats = find_joints(a.image, exact)
    n = len(segs)
    # The rules lay out a joint every brick length in every course. Where the photo has far fewer (long boards with
    # a butt joint here and there: 20 found where a wall would have 130, held-out planks 2026-12-05) that layout
    # is not the photo's, and the surface comes out as a wall of short blocks: leave the joints to the rules.
    if n and stats["share"] < 0.5:
        print(f"[make] {n} joints found across the pattern's courses, {stats['share']:.0%} of what a wall with a joint "
              f"every {stats['length']:.0f} px would have: too few to lay out by formula, not used", flush=True)
    # Joints that are there but on no comb (cobbles a third to twice the middle length; rubble; random ashlar): the
    # formula can only lay them as an even row with each joint nudged, and rules told that draw ragged, smeared
    # stones; left alone they draw clean ones (cobblestones with and without, 2026-12-06). `comb` is 0.89 to 1.0
    # on brick walls and tiles, 0.71 on large ashlar blocks, 0.25 to 0.51 on the irregular ones.
    elif n and stats["comb"] < 0.6:
        print(f"[make] {n} joints found across the pattern's courses, but the things between them have no common length "
              f"(comb {stats['comb']:.2f}): left to the rules", flush=True)
    elif n:
        joints = ["--paths", "joints"]
        print(f"[make] {n} joints found across the pattern's courses ({stats['size'] / stats['own_length']:.1f} bricks across the photo, "
              f"each off its place by {stats['spread'] / stats['length']:.2f} of a brick): both rules are told where they are", flush=True)
if a.cells:  # experiment: outlines of packed things in place of anything found above
    joints = ["--paths", "cells"]
# Slabs or bricks in courses that are not a beat (nca/slabs.py). What it finds is reported for every photo without
# a pattern, and used where the rule below takes it for slabs (of 156 photos it takes 28, all walls, tiles and
# paving, no bark, cloth or rock; four of them have no pattern) or where asked for (--slabs).
if not found and not a.cells:
    from nca.slabs import find_slabs, measure_slabs
    segs, laid = find_slabs(a.image)
    if laid:
        n, hs, m, ls, st = measure_slabs(laid)
        per = laid["joints"] / max(1, laid["lines"] - 1)
        are = laid["strength"] >= 4.5 and hs <= 0.35 and per >= 1.5
        print(f"[make] no regular pattern, but {laid['lines']} lines run {'down' if laid['upright'] else 'across'} the photo (how surely: "
              f"{laid['strength']:.1f} of 6; heights vary by {hs:.2f}) with {per:.1f} joints across each course: "
              f"{'slabs in courses' if are else 'not taken for slabs (needs 4.5, 0.35 or less, 1.5)'}"
              f"{'' if a.slabs or SLABS or not are else '; not used (--slabs would)'}", flush=True)
        if a.slabs or (SLABS and are):
            joints = ["--paths", "slabs"]
            print(f"[make] slabs: {n} courses to the photo, {m} slabs along it (lengths vary by {ls:.2f}), "
                  f"{'courses start anywhere' if st is None else f'each course starts {st:.2f} of a slab after the one above'}: "
                  f"both rules are told where the lines are", flush=True)
    elif a.slabs:
        sys.exit("[make] --slabs: no course lines found in this photo")
if a.blobs:  # experiment: a few large things on a plain ground, in place of anything found above
    from nca.blobs import find_blobs, measure_blobs
    segs, laid = find_blobs(a.image)
    if not laid:
        sys.exit("[make] --blobs: nothing stands out from the ground in this photo")
    n, r, sp, e, way, wb = measure_blobs(laid)
    joints = ["--paths", "blobs"]
    print(f"[make] things on a plain ground: {n} {'darker' if laid['sign'] < 0 else 'lighter'} than it, covering {laid['cover']:.1%} of the photo, "
          f"about {2 * r:.0f} px across (of 1,024), {e:.1f} times as long as wide, "
          f"{'lying any way' if way is None else f'lying {way * 57.3:.0f} degrees from across'}: both rules are told where each one is", flush=True)
# One-off features and long cracks (both switched off above until a result supports them; a natural photo only).
marks_layout, marks_refine = [], []
if (SPOTS or a.spots) and not found:
    from nca.loss import Features
    from nca.rare import rarity
    n = int((rarity(a.image, feats=Features()) >= 1.7).sum())  # blocks unlike the rest of the photo: bark 4 (a knot and a hollow), gravel and mud 0
    if n:
        marks_layout = ["--rare", str(min(n, 6)), "--rare-tags", "plain"]
        marks_refine = marks_layout + ["--rare-place", "1", "1", "0.5", "0"]
        print(f"[make] {n} blocks of the photo are unlike the rest: the rules are taught to draw them where they are asked for", flush=True)
if CRACKS and not found and not marks_layout:
    from nca.paths import find_paths
    n = len(find_paths(a.image))
    if 8 <= n <= 60:  # concrete 50; mud and bark, which are all cracks, 84 and 89; gravel 2
        marks_layout = marks_refine = ["--paths"]
        print(f"[make] {n} long cracks found: the rules are told where paths run and draw the cracks along them", flush=True)
top, levels = plan_sizes(a.image)
tile = looks_tileable(a.image)
print(f"[make] {name}: finest level {top}px ({levels} quality levels), tileable={tile}", flush=True)
if a.plan:
    sys.exit(0)
os.makedirs("runs/logs", exist_ok=True)
py, t0 = sys.executable, time.time()


def step(label, cmd):
    print(f"[make] {label} ...", flush=True)
    with open(f"runs/logs/{name}_{label}.log", "w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"[make] {label} done at {time.time() - t0:.0f}s", flush=True)


init = lambda kind: ["--init", f"runs/{a.init}_{kind}/model.pt"] if a.init else []
small = a.bits < 8  # low-precision rules train in two passes: full precision first, then a short fine-tune
first = "8" if small else ""
tune = ["--bits", str(a.bits), "--iters", "1200", "--lr", "5e-4"]
rows = ["--row-scales"]  # store each output row of a weight matrix with its own scale: 5 bits are then enough

layout = [py, "train.py", "--image", a.image, "--size", "64", "--crop", "64", "--out-size", "64",
          "--hidden", str(a.hidden), "--patches", "3", "--guide-res", "8",
          "--beat", *beat, "--lines", *lines, *joints, *marks_layout]  # a regular pattern (brick courses, tiles) found in the photo: its beat is given to the rule
step("layout", layout + ["--name", f"{name}_layout{first}", "--iters", str(a.layout_iters)] + init("layout"))
if small:
    step("layout_small", layout + ["--name", f"{name}_layout", "--init", f"runs/{name}_layout8/model.pt"] + tune + rows)

refine = [py, "train_refine.py", "--image", a.image, "--top", str(top), "--levels", str(levels), "--hidden", str(a.hidden),
          "--tile", "yes" if tile else "no", "--color", "10", "--rate", "1.0", "--noise", "0.2",
          "--match", "16",  # grown inputs learn from the photo patch most like them, not from any patch
          "--ema", "0.99",  # keep an average of the last hundred or so steps, not wherever the last step landed
          "--even", "10",   # no trace of the doubling grid: sibling pixels differ as much as any neighbours
          "--adv", "0.5",   # a critic trained alongside picks on what the statistics miss (crisper bark, gravel, mossy rock)
          "--beat", "layout", *joints, *marks_refine]  # a regular pattern's waves go to this rule too, so edges come out straight (nothing changes without a beat)
if not found:
    from nca.loss import line_share
    share = line_share(a.image)
    if share >= 0.03:  # a surface that is mostly a network of cracks (mud 3.7%; bark, at 2.3%, gained nothing from it)
        refine += ["--ridge", "1"]
        print(f"[make] thin lines cover {share:.1%} of the photo: the refine rule is also trained on how its lines run", flush=True)
step("refine", refine + ["--name", f"{name}_refine{first}", "--layout", f"{name}_layout{first}",
                         "--iters", str(a.refine_iters)] + init("refine"))
if small:
    step("refine_small", refine + ["--name", f"{name}_refine", "--layout", f"{name}_layout",
                                   "--init", f"runs/{name}_refine8/model.pt"] + tune + rows)
if a.cells or joints in (["--paths", "slabs"], ["--paths", "blobs"]):  # also a picture with the photo's own outlines moved: what the rules do with real outlines, beside the formula's
    step("cells_picture", [py, "scripts/layout_picture.py", name])
step("material", [py, "scripts/make_material.py", name, f"{name}_layout", f"{name}_refine"])

stem = os.path.splitext(os.path.basename(a.image))[0]
normal = a.normal or f"data/pbr/{stem}_normal.jpg"
rough = a.rough or f"data/pbr/{stem}_rough.jpg"
if not (os.path.exists(normal) and os.path.exists(rough)) and not a.no_maps:
    # no real maps: guess them from the colour photo (darker = deeper), good enough to light the surface
    step("estimate_maps", [py, "scripts/estimate_maps.py", a.image])
    normal, rough = (f"data/pbr_estimated/{stem}_{k}.png" for k in ("normal", "rough"))
    print("[make] no normal/roughness maps given: using maps estimated from the colour", flush=True)
if os.path.exists(normal) and os.path.exists(rough):  # a third rule grows normal and roughness from the colour
    maps = [py, "train_maps.py", "--image", a.image, "--normal", normal, "--rough", rough,
            "--material", f"materials/{name}.nca", "--top", str(top), "--levels", str(levels), "--hidden", str(a.maps_hidden),
            "--cascade"]  # build the maps coarse to fine, so relief larger than a few pixels can form
    if found and (a.maps_pattern or MAPS_PATTERN):
        maps += ["--pattern"]
    step("maps", maps + ["--name", f"{name}_maps{first}", "--iters", str(a.maps_iters)])
    if small:
        step("maps_small", maps + ["--name", f"{name}_maps", "--init", f"runs/{name}_maps8/model.pt"] + tune + rows)
    step("lit", [py, "scripts/add_maps.py", name, f"{name}_maps"])
else:
    print("[make] colour only", flush=True)
made = f"materials/{name}.nca: {os.path.getsize(f'materials/{name}.nca')} bytes"
if a.decoders:
    # The one-pass stages are trained for the last doubling to 1,024 px, on full-size rules with a maps rule.
    if small or top != 1024 or not (os.path.exists(normal) and os.path.exists(rough)):
        print("[make] no fast file: it needs full-size rules, a finest level of 1,024 px and maps", flush=True)
    else:
        step("fast_file", ["sh", "scripts/make_fast.sh", name, "0" if joints else "0.5"])
        made += f", materials/{name}_fast.nca: {os.path.getsize(f'materials/{name}_fast.nca')} bytes (compare results/fast_{name}.jpg)"
print(f"[make] {made}, {time.time() - t0:.0f}s total", flush=True)
