"""Train one refine rule: double the resolution of a texture and add the detail
that belongs at the new scale.

The same rule is used at every level (64 -> 128 -> 256 -> ...); a one-hot
"level" input tells it which scale it is working at. Quality is then just how
many times the rule is applied on top of a fixed layout.

Each training step trains one level, but its input is made the way it will be
made in use: start from a 64px layout (the real texture shrunk, or one grown by
the layout rule) and run the rule itself up through all the levels below. So
the rule learns on its own imperfect output, at full depth.

Two things keep those imperfections from piling up level after level:
- the output only has to agree with its input over blocks of `--window` pixels,
  so the rule keeps the pattern in place but may redraw the finest detail it
  was handed;
- the texture loss is also applied to a half-size copy of the output, so each
  level has to look right at more than one scale.
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
import torch.nn.functional as F

from nca import export
from nca.data import load_image, looks_tileable, save_image, upsample_guide
from nca.loss import Critic, Features, aligned_loss, line_map, pixel_patch_loss, ridge_map, texture_loss
from nca.model import NCA, load_weights, to_rgb
from nca.render import grow_layout as layout_from
from nca.render import refine_batch, refine_inputs, refine_seed

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--name", required=True)
p.add_argument("--top", type=int, default=1024, help="finest resolution (the reference is resized to this)")
p.add_argument("--levels", type=int, default=4)
p.add_argument("--below", nargs="*", default=[],
               help="refine runs that make the coarser levels, coarsest first; this rule then covers the "
                    "next --levels levels up to --top (several small rules sharing out the levels)")
p.add_argument("--layout", default=None, help="run name of the layout rule; half the training inputs are grown by it")
p.add_argument("--chn", type=int, default=12)
p.add_argument("--hidden", type=int, default=96)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--below-levels", type=int, nargs="*", default=[],
               help="how many of its levels each --below rule is used for (default: all of them). With one number less "
                    "than a rule has, the rule being trained takes over its last level: a cheaper rule for the finest "
                    "level, which is three quarters of the work")
p.add_argument("--steps", type=int, nargs=2, default=(20, 28))
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--consist", type=float, default=1.0, help="weight of agree-with-your-input")
p.add_argument("--window", type=int, default=8, help="block size, in output pixels, over which output must match input")
p.add_argument("--color", type=float, default=1.0, help="weight of the plain colour palette in the texture loss")
p.add_argument("--rate", type=float, default=0.5, help="chance a cell updates each step")
p.add_argument("--noise", type=float, default=0.0, help="random start values for hidden channels")
p.add_argument("--bits", type=int, default=8, help="bits per stored weight; below 8 the rule trains with its stored values")
p.add_argument("--row-scales", action="store_true", help="store one scale per output row of each weight matrix")
p.add_argument("--pixel", type=float, default=0.0, help="weight of matching the photo pixel for pixel, where a lined-up photo region exists")
p.add_argument("--tags", choices=("own", "input"), default="own",
               help="what labels the photo patch in the per-region comparison: its own coarse colours (own), "
                    "or the coarse colours of the texture being refined (input, the behaviour before 2026-12-02)")
p.add_argument("--tag-share", type=float, default=0.0,
               help="make the region labels count this much against the features when detail is matched "
                    "(1 = equally); 0 = the old way, labels as three extra feature channels")
p.add_argument("--match", type=int, default=0,
               help="for a grown input, try this many random photo patches and compare with the one whose "
                    "coarse colours are most like the input's (0 = any patch, the behaviour before 2026-12-02)")
p.add_argument("--aligned", type=float, default=0.0,
               help="weight of comparing features in place with the photo, where a lined-up photo region exists")
p.add_argument("--carry", action="store_true", help="hidden channels continue from one level to the next")
p.add_argument("--patch", type=float, default=0.0,
               help="weight of matching the distribution of raw pixel patches (thin lines, crisp outlines), at full and half size")
p.add_argument("--patch-size", type=int, default=7)
p.add_argument("--even", type=float, default=0.0,
               help="weight of evening out the doubling grid: neighbouring pixels that share a parent must differ as "
                    "much, on average, as neighbours that do not (measured on the grown surface)")
p.add_argument("--rare", type=int, default=0,
               help="experiment: the layout rule was trained with train.py --rare N; this rule is told about the rare spots "
                    "too (where they are and where each pixel is inside one), and grown spots are compared with the photo's")
p.add_argument("--paths", nargs="?", const="cracks", default=None, choices=["cracks", "joints", "cells", "slabs", "blobs"],
               help="experiment: the layout rule was trained with train.py --paths (cracks or joints); this rule is told how close "
                    "each pixel is to the nearest path too, and a grown crack or joint is compared with the photo's under it")
p.add_argument("--rare-tags", default="balanced", choices=["balanced", "plain", "spots"],
               help="with --rare or --paths: 'balanced' makes the place inside a spot (or the closeness to a path) a label that "
                    "counts as much as the features when they are paired; 'plain' pairs features as the standard recipe does "
                    "and relies on the place-for-place comparison alone; 'spots' uses the labels only for the samples that "
                    "look at a spot the photo window shares, and the standard pairing for all the others")
p.add_argument("--rare-pixel", type=float, default=0.0,
               help="with --paths: weight of comparing the picture itself, pixel for pixel, within two cells of a path that "
                    "input and target share. The feature comparison is forgiving about a thin dark line against a soft "
                    "dark smudge (2026-12-04: cracks came out as soft veins); pixels are not")
p.add_argument("--rare-place", type=float, nargs="+", default=[1.0],
               help="with --rare or --paths: weight of comparing features place for place wherever input and target show the "
                    "same place in the same kind of spot (or beside the same path), firm at the centre, fading to nothing at the "
                    "rim. One value per level, coarsest first; the last is used for the levels after it")
p.add_argument("--ridge", type=float, default=0.0,
               help="weight of comparing the *thin dark lines* of the output with the photo's (nca.loss.ridge_map), "
                    "with the same texture comparison as the picture itself: how cracks run, join and branch")
p.add_argument("--ridge-coherent", action="store_true",
               help="compare the map of lines that run one way (nca.loss.line_map) instead of the plain thin-line map. "
                    "Tried 2026-12-03 and rejected: worse than the plain map on mud and much worse on red ground")
p.add_argument("--adv", type=float, default=0.0,
               help="weight of a critic's opinion (a small network trained alongside to tell photo windows from grown "
                    "ones, one per level): its pull on the picture is this fraction of the texture term's")
p.add_argument("--adv-start", type=int, default=400, help="iteration from which the critic's opinion counts (it trains from the start)")
p.add_argument("--adv-lr", type=float, default=1e-3, help="the critic's learning rate")
p.add_argument("--adv-bounded", action="store_true",
               help="spectral norm on the critic (the first test, 2026-12-03, with --adv-lr 2e-4: the critic learned too slowly to matter)")
p.add_argument("--beat", choices=("none", "layout"), default="none",
               help="layout: if the layout rule follows a regular pattern's beat (brick courses, tiles), this rule "
                    "reads the same waves, at every level, so it knows where the pattern's lines run")
p.add_argument("--proj", type=int, default=32, help="random directions per feature layer in the texture comparison")
p.add_argument("--ema", type=float, default=0.0, help="export a running average of the weights (e.g. 0.99) instead of the last step's")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init", default=None, help="model.pt of an already trained rule to start from")
p.add_argument("--tile", choices=("auto", "yes", "no"), default="auto", help="does the reference repeat seamlessly?")
args = p.parse_args()

torch.manual_seed(args.seed)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
run = f"runs/{args.name}"
os.makedirs(run, exist_ok=True)
L, B, C = args.levels, args.batch, 128  # C: size of the grid being trained
lower = [export.unpack(open(f"runs/{r}/{r}.nca", "rb").read(), device=dev)[0] for r in args.below]
lower = [(r["model"], k, r["steps"]) for i, r in enumerate(lower)
         for k in range(args.below_levels[i] if i < len(args.below_levels) else r["model"].levels)]  # one entry per level
L0 = len(lower)  # levels made by other rules before this one starts
base = args.top >> (L0 + L)  # layout resolution, normally 64
steps_out = sum(args.steps) // 2
tiles = looks_tileable(args.image) if args.tile == "auto" else args.tile == "yes"

# truth[0] is the reference at layout size; truth[l + 1] is what level l should produce
truth = [load_image(args.image, base << l).to(dev) for l in range(L0 + L + 1)]
feats = Features().to(dev)
lrule = export.unpack(open(f"runs/{args.layout}/{args.layout}.nca", "rb").read(), device=dev)[0] if args.layout else None
beat = list(lrule["model"].beat) if lrule and args.beat == "layout" else []
lines = list(lrule["model"].lines) if beat else []  # and where its lines run, if the layout rule was told
marks = None  # one-off things the rules are told about (experiments): rare spots, or the paths of long cracks
if args.rare:
    from nca.rare import Guide, same_place
    marks = Guide(args.image, args.rare, base, feats.cpu())
    feats.to(dev)
elif args.paths:
    from nca.paths import Guide, find_joints
    from nca.rare import same_place
    if args.paths == "joints":  # they stay in their courses: moved across only
        segs, laid = find_joints(args.image, lines)  # ... and every brick has a number of its own, if the layout rule reads one
        shade = not lrule["model"].joints or lrule["model"].joints[5] & 1
        marks = Guide(args.image, base, tiles, paths=segs, move=(False, True), extra=laid["shade"] if shade else None)
    elif args.paths == "cells":  # experiment: the outlines between packed things, and a number for each thing
        from nca.cells import find_cells
        pts, laid = find_cells(args.image)
        marks = Guide(args.image, base, tiles, paths=[np.stack([p, p]) for p in pts], extra=laid["shade"])
    elif args.paths == "slabs":  # experiment: slabs in courses that are not a beat
        from nca.slabs import find_slabs
        segs, laid = find_slabs(args.image)
        marks = Guide(args.image, base, tiles, paths=segs, extra=laid["shade"])
    elif args.paths == "blobs":  # experiment: a few large things on a plain ground
        from nca.blobs import find_blobs
        segs, laid = find_blobs(args.image)
        marks = Guide(args.image, base, tiles, paths=segs, extra=laid["inside"], given=laid["within"])
    else:
        marks = Guide(args.image, base, tiles)
RC = marks.channels if marks else 0
if RC:
    lrule["model"].rare = RC
model = NCA(args.chn, args.hidden, 3 + L + 2 * len(beat) + 2 * len(lines) + RC, args.rate, args.noise).to(dev)
model.carry, model.beat, model.lines, model.period, model.rare = args.carry, beat, lines, base, RC
for m, _, _ in lower:
    m.period = base
if args.init:
    load_weights(model, args.init, dev)
opt = torch.optim.Adam(model.parameters(), args.lr)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.iters * f) for f in (0.5, 0.8)], 0.3)

layouts = None  # a small, slowly refreshed stock of layouts grown by the layout rule
if args.layout:
    def grow_layout(s):
        """A layout grown by the layout rule, and the spots or paths it was asked for (the photo's, moved to new places)."""
        if not RC:
            return layout_from(lrule, base, s, dev), None
        sp = marks.new(torch.Generator().manual_seed(s))
        return layout_from(lrule, base, s, dev, extra=marks.at(sp, base, 1)), sp

    layouts = [grow_layout(s) for s in range(8)]
print(f"{args.name}: {model.n_params()} params, levels {L0}-{L0 + L - 1} up to {args.top}px, tileable={tiles}, "
      f"layout={'yes' if layouts else 'no'}, beat={beat}, lines={lines}, device {dev}", flush=True)


def window(img, y, x, size, wrap):
    if wrap:
        return torch.roll(img, (-y, -x), (1, 2))[:, :size, :size]
    return img[:, y : y + size, x : x + size]


def offset(full, size, wrap):
    hi = full if wrap else full - size + 1
    return torch.randint(0, hi, (2,)).tolist()


def coarse(x):
    """A patch's coarse colours as three sorted lists: what it is made of, wherever things sit."""
    return F.adaptive_avg_pool2d(x[None], 16)[0].flatten(1).sort(1)[0]


@torch.no_grad()
def below_level(img, k, state, at, extra=None):
    """Level k (counted from the layout) as it will be made in use: by a coarser
    rule if one covers it, otherwise by the rule being trained. `at`: where each
    item's output grid sits on the whole surface."""
    if k < L0:
        m, local, steps = lower[k]
        return refine_batch(m, img, local, steps, depth=k, at=at), None
    return refine_batch(model, img, k - L0, steps_out, state, state=True, depth=k, at=at, extra=extra)


def spots_at(sp, size, k, origin, wrap):
    """The spot or path channels for a grid of level k's output (2 << k cells per layout cell) whose first cell is at `origin`."""
    return marks.at(sp, size, 2 << k, origin, wrap)


@torch.no_grad()
def sample(l):
    """B training pairs for this rule's level l: (input, target, lined_up flags,
    state of the level below, where each output grid sits on the whole surface).
    The trained grid is the whole texture while that is at most C pixels, and a
    C-pixel window of it after that."""
    l = L0 + l  # counted from the layout
    out = base << (l + 1)  # resolution this level produces
    full = out <= C
    size = out if full else C
    w0 = base if full else max(8, C >> l)  # context window at layout size
    starts, meta = [], []
    for _ in range(B):
        grown = layouts is not None and torch.rand(()) < 0.5
        src, sp = layouts[int(torch.randint(0, len(layouts), ()))] if grown else (truth[0], marks.photo if marks else None)
        wrap = grown or tiles
        y, x = offset(base, w0, wrap)
        look = marks.focus(sp) if marks and torch.rand(()) < 0.3 else None  # look at a spot or path more often than chance would
        if look:
            y, x = [int(c - w0 / 2 + float(torch.randint(-2, 3, ()))) for c in look]
            y, x = (y % base, x % base) if wrap else (min(max(y, 0), base - w0), min(max(x, 0), base - w0))
        starts.append(window(src, y, x, w0, wrap))
        meta.append((grown, y, x, sp))
    img, state = torch.stack(starts), None
    for k in range(l):  # the levels below, all the way up
        ex = torch.stack([spots_at(sp, w0 << (k + 1), k, (y << (k + 1), x << (k + 1)), grown or tiles) for grown, y, x, sp in meta]) if RC else None
        img, state = below_level(img, k, state, [(y << (k + 1), x << (k + 1)) for _, y, x, _ in meta], ex)
    half = size // 2
    inp, tgt, below, at, ex_in, ex_tgt = [], [], [], [], [], []
    for b, (grown, y, x, sp) in enumerate(meta):
        if full:
            cy = cx = 0
        else:  # take the middle half of the context, away from its wrapped edges
            cy, cx = [half // 2 + int(v) for v in torch.randint(-8, 9, (2,))]
        inp.append(img[b, :, cy : cy + half, cx : cx + half])
        at.append(((y << (l + 1)) + 2 * cy, (x << (l + 1)) + 2 * cx))
        if state is not None:
            below.append(state[b, :, cy : cy + half, cx : cx + half])
        mine = spots_at(sp, size, l, at[-1], grown or tiles) if RC else None
        under = marks.target(sp, 2 << l, at[-1], size) if RC and grown else None
        if under is not None and not tiles and not all(0 <= v <= out - size for v in under):
            under = None  # the photo does not repeat and has nothing there: fall back on a similar patch
        if under is not None:
            # A grown spot (or path) is in view. Compare it with the photo's own, lined up place for place: the
            # target window puts the photo's spot exactly where the grown one is in the input window.
            ty, tx = under
            ty, tx = (ty % out, tx % out) if tiles else (min(max(ty, 0), out - size), min(max(tx, 0), out - size))
        elif grown and args.match:
            # No matching photo region exists. A random patch can be made of quite different things
            # than the input (all plaster against all bare wall), and matching its statistics then
            # pulls every region towards the average mix. Take the most similar of several patches.
            want, best = coarse(inp[-1]), None
            for _ in range(args.match):
                ty, tx = offset(out, size, tiles)
                d = (coarse(window(truth[l + 1], ty, tx, size, tiles)) - want).abs().mean().item()
                if best is None or d < best[0]:
                    best = (d, ty, tx)
            _, ty, tx = best
        elif grown:  # any real patch gives the statistics
            ty, tx = offset(out, size, tiles)
        else:
            ty, tx = (y << (l + 1)) + cy * 2, (x << (l + 1)) + cx * 2
        tgt.append(window(truth[l + 1], ty, tx, size, tiles or full))
        if RC:
            ex_in.append(mine)
            ex_tgt.append(spots_at(marks.photo, size, l, (ty, tx), tiles))
    lined_up = torch.tensor([not grown for grown, _, _, _ in meta], device=dev).float()
    extras = (torch.stack(ex_in).to(dev), torch.stack(ex_tgt).to(dev)) if RC else (None, None)
    return torch.stack(inp), torch.stack(tgt), lined_up, (torch.stack(below) if below else None), at, extras


# thin lines: gaps of up to 9 px at 1,024 px, narrower in step at the coarser levels; a clear line is 4 spreads of the photo's brightness
ridge_k = [max(3, (9 * (base << (L0 + l + 1)) // 1024) | 1) for l in range(L)]
ridge_c = [4 * truth[L0 + l + 1].mean(0).std().item() for l in range(L)]
critics = [Critic(bounded=args.adv_bounded).to(dev) for _ in range(L)] if args.adv else []
c_opts = [torch.optim.Adam(c.parameters(), args.adv_lr, betas=(0.5, 0.9)) for c in critics]
avg = {k: v.clone() for k, v in model.state_dict().items()}
log, t0, W = [], time.time(), args.window
for it in range(args.iters + 1):
    stored = export.as_stored(model, args.bits, args.row_scales) if args.bits < 8 else None
    if stored:
        stored.__enter__()
    l = it % L
    inp, tgt, lined_up, below, at, (ex, ex_t) = sample(l)
    n = inp.shape[-1] * 2
    g = upsample_guide(inp, n)
    g_in = refine_inputs(model, g, l, L0 + l, at, ex)
    x = refine_seed(model, g, below)
    for _ in range(int(torch.randint(args.steps[0], args.steps[1] + 1, ()))):
        x = model(x, g_in)
    img = to_rgb(x)
    overflow = (x - x.clamp(-1, 1)).abs().sum()
    with torch.no_grad():
        tf, tf2 = feats(tgt), feats(F.avg_pool2d(tgt, 2))
        # Detail is matched region by region: every feature is labelled with the coarse colour under
        # it. The photo patch must carry its *own* coarse colours. When the input is a grown layout
        # the patch is a different piece of surface, and labelling it with the input's colours would
        # teach the rule that detail has nothing to do with the region it sits in.
        g_t = upsample_guide(F.avg_pool2d(tgt, 2), n) if args.tags == "own" else g
    f_img = feats(img)
    tw, bal = (args.tag_share, True) if args.tag_share else (1.0, False)
    if RC and args.rare_tags == "balanced":  # the place inside a rare spot is a label too, and has to count: a knot's left with the knot's left
        lab, lab_t = torch.cat([g, ex], 1), torch.cat([g_t, ex_t], 1)
        tex = (texture_loss(f_img, tf, lab, lab_t, 1.0, args.color, args.proj, True)
               + texture_loss(feats(F.avg_pool2d(img, 2)), tf2, lab, lab_t, 1.0, args.color, args.proj, True))
    elif RC and args.rare_tags == "spots":
        # The labels drew the knot's ring (v4) and spoilt ordinary bark, because they changed the comparison on every
        # sample. Here only the samples that look at a spot (a tenth of the window or more, depth counted) get them.
        looking = same_place(ex, ex_t).flatten(1).mean(1) > 0.05
        f_half, lab, lab_t, tex = feats(F.avg_pool2d(img, 2)), torch.cat([g, ex], 1), torch.cat([g_t, ex_t], 1), 0.0
        for pick, labelled in ((looking, True), (~looking, False)):
            if pick.any():
                sub = lambda fs: [f[pick] for f in fs]
                a, b, w, how = (lab[pick], lab_t[pick], 1.0, True) if labelled else (g[pick], g_t[pick], tw, bal)
                part = (texture_loss(sub(f_img), sub(tf), a, b, w, args.color, args.proj, how)
                        + texture_loss(sub(f_half), sub(tf2), a, b, w, args.color, args.proj, how))
                tex = tex + part * pick.sum() / B  # each part is an average over its own samples
    else:
        tex = (texture_loss(f_img, tf, g, g_t, tw, args.color, args.proj, bal)
               + texture_loss(feats(F.avg_pool2d(img, 2)), tf2, g, g_t, tw, args.color, args.proj, bal))
    place = args.aligned * aligned_loss(f_img, tf, lined_up) if args.aligned else torch.zeros((), device=dev)
    there = args.rare_place[min(l, len(args.rare_place) - 1)]
    if RC and there:  # a spot is one of a kind: where input and target show the same place in it, compare in place
        # ... with the photo's piece recoloured to the surface it is now on (as in train.py): the shape is what is
        # one of a kind, not the colour of the bark it happened to sit in
        b = min(16 << (L0 + l), n)
        tone = lambda v: F.interpolate(F.avg_pool2d(v, b), n, mode="bilinear", align_corners=False)
        with torch.no_grad():
            like = tgt + tone(img) - tone(tgt)
            tf_there = feats(like)
            shared = same_place(ex, ex_t)
        place = place + there * aligned_loss(f_img, tf_there, None, (1, 2, 3, 4), shared)
        if args.rare_pixel and args.paths:  # the second path channel is 1 on the path and 0 two cells from it
            on_path = (shared > 0).float() * ex[:, 1:2]
            place = place + args.rare_pixel * (on_path * (img - like).abs()).sum() / B
    if args.patch:
        half = lambda t: F.avg_pool2d(t, 2)
        patch = args.patch * (pixel_patch_loss(img, tgt, g, g_t, args.patch_size, n_proj=args.proj)
                              + pixel_patch_loss(half(img), half(tgt), half(g), half(g_t), args.patch_size, n_proj=args.proj))
    else:
        patch = torch.zeros((), device=dev)
    agree = (F.avg_pool2d(img, W) - F.avg_pool2d(inp, W // 2)).div(0.225).square().sum() / B * (W * W * 32) * args.consist
    if args.even:
        # Pixel 2k and 2k+1 come from the same input pixel. Enlarging smoothly makes such pairs more alike than
        # pairs from different parents, and the rule does not fully hide it: a faint grid at every level.
        dx = (img[..., 1:] - img[..., :-1]).abs().mean((0, 1, 2))
        dy = (img[..., 1:, :] - img[..., :-1, :]).abs().mean((0, 1, 3))
        same, edge = dx[0::2].mean() + dy[0::2].mean(), dx[1::2].mean() + dy[1::2].mean()
        even = args.even * 1e6 * ((edge - same) / (edge + same).detach()) ** 2
    else:
        even = torch.zeros((), device=dev)
    if args.ridge:
        if args.ridge_coherent:  # coherence over 5 px at 1,024 px, narrower in step below; doubled so a clear crack is near 1
            lines_of = lambda v: (2 * line_map(v, ridge_k[l], ridge_c[l], max(1.5, 5 * n / 1024))).clamp(0, 1).repeat(1, 3, 1, 1)
        else:
            lines_of = lambda v: ridge_map(v, ridge_k[l], ridge_c[l])
        r_img, r_tgt = lines_of(img), lines_of(tgt)
        with torch.no_grad():
            rf = feats(r_tgt)
        ridge = args.ridge * texture_loss(feats(r_img), rf, g, g_t, tw, 1.0, args.proj, bal)
    else:
        ridge = torch.zeros((), device=dev)
    adv, told = torch.zeros((), device=dev), 0.0
    if args.adv:
        # The critic first: real windows of this level (the targets, and as many again from anywhere in the
        # photo) against what the rule just made. Then the rule is asked to make what the critic takes for real.
        D, out_px = critics[l], base << (L0 + l + 1)
        more = [window(truth[L0 + l + 1], *offset(out_px, n, tiles), n, tiles) for _ in range(B)]
        real = torch.cat([tgt, torch.stack(more)])
        c_loss = F.relu(1 - D(real)).mean() + F.relu(1 + D(img.detach())).mean()
        c_opts[l].zero_grad()
        c_loss.backward()
        c_opts[l].step()
        told = c_loss.item()  # 2.0 = cannot tell them apart, 0 = always can
        if it >= args.adv_start:
            fool = -D(img).mean()
            # weighed at the picture: the critic pulls on the pixels `--adv` times as hard as the texture term does
            pull = lambda v: torch.autograd.grad(v, img, retain_graph=True)[0].norm()
            adv = args.adv * (pull(tex) / (pull(fool) + 1e-8)).detach() * fool
    loss = tex + agree + overflow + place + patch + even + adv + ridge
    if args.pixel:  # only where the target really is the same patch of surface
        loss = loss + args.pixel * ((img - tgt).abs().sum((1, 2, 3)) * lined_up).sum() / B
    opt.zero_grad()
    loss.backward()
    if stored:
        stored.__exit__()
    with torch.no_grad():
        for q in model.parameters():
            q.grad /= q.grad.norm() + 1e-8
    opt.step()
    sched.step()
    if args.ema:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                avg[k].mul_(args.ema).add_(v, alpha=1 - args.ema)
    if layouts is not None and it % 40 == 0:
        layouts[(it // 40) % len(layouts)] = grow_layout(1000 + it)
    if it % 50 < L:
        log.append({"it": it, "level": l, "tex": tex.item(), "agree": agree.item(), "overflow": overflow.item(), "place": place.item(), "patch": patch.item(), "even": even.item(), "adv": adv.item(), "critic": told, "ridge": ridge.item()})
    if it % 500 < L:
        print(f"it {it:5d} L{l}  tex {tex.item():10.1f}  agree {agree.item():9.1f}  place {place.item():9.1f}  patch {patch.item():9.1f}  even {even.item():8.1f}  adv {adv.item():9.1f}  critic {told:4.2f}  ridge {ridge.item():9.1f}  ovf {overflow.item():7.2f}  {time.time() - t0:6.0f}s", flush=True)
        row = [img.detach().clamp(0, 1), tgt, g.clamp(0, 1)]
        save_image(torch.cat([torch.cat(list(r), 2) for r in row], 1), f"{run}/it{it:05d}_L{l}.jpg", quality=90)

# ---- export, reload from bytes, and run the whole chain from the layout-size reference
if args.ema:
    model.load_state_dict(avg)
torch.save(model.state_dict(), f"{run}/model.pt")
if args.rare:  # the file says which kinds of spot the rule can draw, and how large each is
    model.spots = [s[2] for s in marks.photo]
if args.paths == "cracks":  # ... and what its long cracks' paths are like, so that a decoder can lay out more
    from nca.paths import measure, stored_paths
    model.paths = stored_paths(measure(marks.paths))
if args.paths == "joints":  # ... and how a brick wall's head joints are laid out
    from nca.paths import stored_joints
    model.joints = stored_joints(laid, lines, int(bool(shade)))
if args.paths == "cells":  # ... and how many things a photo holds and how their sizes vary
    from nca.cells import stored_cells
    model.cells = stored_cells(laid)
if args.paths == "slabs":  # ... and how its slabs are laid out
    from nca.slabs import stored_slabs
    model.slabs = stored_slabs(laid)
if args.paths == "blobs":  # ... and what its things are like
    from nca.blobs import stored_blobs
    model.blobs = stored_blobs(laid)
blob = export.pack(model, steps=steps_out, scale=2, bits=args.bits, rows=args.row_scales)
open(f"{run}/{args.name}.nca", "wb").write(blob)
rule, _ = export.unpack(blob, device=dev)
img, below = truth[0][None], None
with torch.no_grad():
    for k in range(L0 + L):
        torch.manual_seed(1 + 1000 * k)
        if k < L0:
            img = refine_batch(lower[k][0], img, lower[k][1], lower[k][2], depth=k)
        else:
            rule["model"].period, rule["model"].rare = base, RC
            ex = spots_at(marks.photo, img.shape[-1] * 2, k, (0, 0), tiles)[None] if RC else None
            img, below = refine_batch(rule["model"], img, k - L0, steps_out, below, state=True, depth=k, extra=ex)
        save_image(img[0], f"{run}/chain_{img.shape[-1]}.png")
info = vars(args) | {"tileable": tiles, "params": model.n_params(), "steps_out": steps_out,
                     "train_seconds": round(time.time() - t0), "torch": torch.__version__, "device": dev} | export.sizes(blob)
json.dump({"info": info, "log": log}, open(f"{run}/run.json", "w"), indent=1)
print("done", info, flush=True)
