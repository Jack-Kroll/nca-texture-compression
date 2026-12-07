"""Train a layout rule: grow the large features of a material on a coarse grid.

Plain (default): the rule starts from nothing and invents everything.
Macro-guided (--guide-res N): the rule is also shown a very blurred N x N
"variation map" and learns how the material differs where the map differs
(more moss where it is greener, and so on). Half the time the map is the
reference's own, half the time a random one in the same colours, so a new
map at generation time gives a surface whose areas really differ.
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
from nca.data import (find_beat, load_image, looks_tileable, macro_stretch, make_guide, pattern_channels, random_macro,
                      save_image, upsample_guide, without_beat)
from nca.loss import Features, aligned_loss, patch_color_loss, texture_loss
from nca.model import NCA, load_weights, to_rgb
from nca.render import render

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--name", required=True)
p.add_argument("--size", type=int, default=256, help="resolution the reference is resized to")
p.add_argument("--crop", type=int, default=128, help="training grid size")
p.add_argument("--guide-res", type=int, default=0)
p.add_argument("--chn", type=int, default=12)
p.add_argument("--hidden", type=int, default=96)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--steps", type=int, nargs=2, default=None, help="min max NCA steps per iteration")
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--lowfreq", type=float, default=0.3, help="how strongly block colours must follow the variation map")
p.add_argument("--tag", type=float, default=1.0, help="weight of guide tags in the texture loss")
p.add_argument("--patches", type=float, default=0.0, help="weight of the block-colour term (layout rules)")
p.add_argument("--rate", type=float, default=0.5, help="chance a cell updates each step")
p.add_argument("--noise", type=float, default=0.0, help="random start values for hidden channels")
p.add_argument("--bits", type=int, default=8, help="bits per stored weight; below 8 the rule trains with its stored values")
p.add_argument("--row-scales", action="store_true", help="store one scale per output row of each weight matrix")
p.add_argument("--loss-scale", type=int, default=1, help="also compare textures enlarged this many times, so small shapes register")
p.add_argument("--tag-share", type=float, default=0.0,
               help="make the variation-map labels count this much against the features when the look is "
                    "matched (1 = equally); 0 = the old way, labels as three extra feature channels (--tag)")
p.add_argument("--tags", choices=("own", "input"), default="own",
               help="what labels the photo in the per-region comparison: its own variation map (own), or the "
                    "map the grown texture follows, even when that one is made up (input, before 2026-12-02)")
p.add_argument("--beat", nargs="*", default=None,
               help="regular pattern: 'auto' to look for its beat in the photo, or fx,fy pairs (whole cycles per "
                    "photo, across and down); the rule then also reads waves at those frequencies. Needs --guide-res.")
p.add_argument("--lines", nargs="*", default=[],
               help="where the pattern's lines run: across,down,offset triples from nca.data.find_lines (needs --beat). "
                    "Like --beat's pairs, each may start with the letter f, so that one beginning with a minus sign is not read as an option")
p.add_argument("--linemap", type=float, default=0.0,
               help="experiment: the rule's fourth channel is trained to be a map of the surface's thin dark lines "
                    "(the photo's line map, shrunk so that lines survive), with this weight; long cracks too thin to "
                    "show in the shrunk colour photo then have somewhere to be drawn. Needs --guide-res.")
p.add_argument("--rare", type=int, default=0,
               help="experiment: mark the N blocks (of 16 x 16) least like the rest of the photo and tell the rule where "
                    "they are, so that one-off features (a knot) can be learned and placed. Needs --guide-res.")
p.add_argument("--paths", nargs="?", const="cracks", default=None, choices=["cracks", "joints", "cells", "slabs", "blobs"],
               help="experiment: find the photo's long thin cracks (nca.paths) and tell the rule how close each cell is to "
                    "one, so that it learns what a crack looks like along a path that is drawn for it. Needs --guide-res. "
                    "'joints': the short joints across each course of a regular pattern instead (a brick wall's head "
                    "joints; needs --lines)")
p.add_argument("--rare-tags", default="balanced", choices=["balanced", "plain"],
               help="with --rare or --paths: 'balanced' makes the place inside a spot (or the closeness to a path) count as "
                    "much as the features when they are paired; 'plain' leaves the pairing as it is without them and "
                    "relies on the place-for-place comparison alone")
p.add_argument("--rare-place", type=float, default=1.0,
               help="with --rare or --paths: weight of comparing the grown surface with the photo place for place inside a "
                    "spot or next to a path (colour and features), firm at the centre and fading to nothing at the rim")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init", default=None, help="model.pt of an already trained rule to start from")
p.add_argument("--out-size", type=int, default=512)
args = p.parse_args()

torch.manual_seed(args.seed)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
guided = args.guide_res > 0
steps_lo, steps_hi = args.steps or (32, 96)
run = f"runs/{args.name}"
os.makedirs(run, exist_ok=True)

target = load_image(args.image, args.size).to(dev)  # (3, S, S)
feats = Features().to(dev)
beat = []
if guided and args.beat:
    beat = find_beat(args.image, args.size) if args.beat == ["auto"] else [tuple(int(v) for v in f.lstrip("f").split(",")) for f in args.beat]
lines = [tuple(int(v) for v in f.lstrip("f").split(",")) for f in args.lines] if beat else []
# rare spots: depth inside the nearest, where in it (down, across), which kind. Paths: closeness to the nearest, on two scales
rare = (5 if args.rare else 3 if args.paths in ("joints", "cells", "slabs", "blobs") else 2 if args.paths else 0) if guided else 0
model = NCA(args.chn, args.hidden, (3 + 2 * len(beat) + 2 * len(lines) + rare) if guided else 0, args.rate, args.noise).to(dev)
model.beat, model.lines, model.rare = beat, lines, rare
if args.init:
    load_weights(model, args.init, dev)
opt = torch.optim.Adam(model.parameters(), args.lr)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.iters * f) for f in (0.5, 0.8)], 0.3)
print(f"{args.name}: {model.n_params()} params, device {dev}, guided={guided}, beat={beat or 'none'}, lines={lines or 'none'}", flush=True)

S, C, k = args.size, args.crop, (args.size // args.guide_res if guided else 0)
if guided:
    guide = make_guide(target, args.guide_res)
    if beat:  # the variation map says how the surface varies apart from its regular pattern
        guide = without_beat(guide, beat).clamp(0, 1)
    guide = (guide * 255).round() / 255  # as stored: 8-bit
    model.blur = macro_stretch(args.image)
    print(f"variation map smoothing (down, across): {model.blur[0]:.1f}, {model.blur[1]:.1f}", flush=True)
    g_full = upsample_guide(guide[None], S)[0]  # (3, S, S)
    waves = pattern_channels(beat, lines, S, S).to(dev) if beat else None  # waves, then closeness to the lines; lined up with the photo
    if args.linemap:  # the photo's thin dark lines at full size, shrunk by taking the strongest in each cell: a crack stays a line
        from nca.rare import long_lines
        line_t = F.adaptive_max_pool2d(long_lines(args.image)[None, None], S)[0].to(dev)  # (1, S, S): the cells a long line passes through
        print(f"line cells: {line_t.mean().item():.1%} of the layout", flush=True)
    if args.rare:  # where the photo's rare features are, and where each cell is inside one
        from nca.rare import Guide
        marks = Guide(args.image, args.rare, S, feats.cpu())
        feats.to(dev)
        print(f"rare spots (down, across, radius in cells, kind): {[tuple(round(v, 2) for v in s) for s in marks.photo]}", flush=True)
    elif args.paths:  # where the photo's long cracks run
        from nca.paths import Guide, find_joints
        wraps = looks_tileable(args.image) or bool(beat)
        if args.paths == "joints":  # they stay in their courses: moved across only
            segs, laid = find_joints(args.image, lines)  # ... and every brick has a number of its own
            marks = Guide(args.image, S, wraps, paths=segs, move=(False, True), extra=laid["shade"])
        elif args.paths == "cells":  # experiment: the outlines between packed things (pebbles, cobbles), and a number for each thing
            from nca.cells import find_cells
            pts, laid = find_cells(args.image)
            marks = Guide(args.image, S, wraps, paths=[np.stack([p, p]) for p in pts], extra=laid["shade"])
            print(f"cells: {laid['count']} things about {laid['width']:.0f} px across", flush=True)
        elif args.paths == "slabs":  # experiment: slabs in courses that are not a beat: the course lines, the joints across them, and a number for each slab
            from nca.slabs import find_slabs, stored_slabs
            segs, laid = find_slabs(args.image)
            marks = Guide(args.image, S, wraps, paths=segs, extra=laid["shade"])
            print(f"slabs: {laid['lines']} course lines, {laid['joints']} joints across them; stored {stored_slabs(laid)}", flush=True)
        elif args.paths == "blobs":  # experiment: a few large things on a plain ground: each one's rim, and which cells are inside one
            from nca.blobs import find_blobs, stored_blobs
            segs, laid = find_blobs(args.image)
            marks = Guide(args.image, S, wraps, paths=segs, extra=laid["inside"], given=laid["within"])
            print(f"blobs: {laid['count']} things covering {laid['cover']:.1%} of the photo; stored {stored_blobs(laid)}", flush=True)
        else:
            marks = Guide(args.image, S, wraps)
        print(f"paths: {len(marks.paths)}, {(marks.at(marks.photo, S, 1)[0] > 0).float().mean().item():.1%} of the layout within a cell of one", flush=True)
    if rare:
        spots = marks.at(marks.photo, S, 1).to(dev)  # (rare, S, S)
else:
    with torch.no_grad():
        target_feats = [f.repeat(args.batch, 1, 1, 1) for f in feats(target[None])]


# With a beat the photo is treated as repeating even if its edges do not quite meet: every sample is the
# photo shifted by a random amount with the waves shifted along, so the rule meets every phase of the beat.
tiles = looks_tileable(args.image) or bool(beat)


def window(img, y, x):
    return torch.roll(img, (-y, -x), (1, 2))[:, :C, :C] if tiles else img[:, y : y + C, x : x + C]


@torch.no_grad()
def fresh(n):
    """n of (target, variation map to follow, the target's own variation map, the target moved so that its
    rare spots sit where they were asked for)."""
    tgt, gs, own, moved = [], [], [], []
    for _ in range(n):
        y, x = torch.randint(0, S if tiles else S - C + 1, (2,)).tolist()
        tgt.append(torch.cat([window(target, y, x), window(line_t, y, x)]) if args.linemap else window(target, y, x))
        own.append(window(g_full, y, x))
        if torch.rand(()) < 0.5:
            gs.append(window(g_full, y, x))  # the photo's own map, lined up with the target
        else:  # a made-up map: the target then only supplies statistics
            m = random_macro(guide, C // k, int(torch.randint(0, 1 << 30, ())), model.blur).to(dev)
            gs.append(upsample_guide(m[None], C)[0])
        if beat:  # the waves always sit where the photo's pattern is, whichever map is followed
            w = window(waves, y, x)
            own[-1], gs[-1] = torch.cat([own[-1], w]), torch.cat([gs[-1], w])
        if rare:  # the photo's spots where they are; the texture being grown gets them there too, or moved somewhere else
            mine = window(spots, y, x)
            lined_up = gs[-1][:3].equal(own[-1][:3])
            shift = (0, 0) if lined_up else [v % C for v in marks.move()]
            asked = torch.roll(mine, shift, (1, 2))
            own[-1], gs[-1] = torch.cat([own[-1], mine]), torch.cat([gs[-1], asked])
            moved.append(torch.roll(tgt[-1][:3], shift, (1, 2)))  # the photo's spots under the asked-for ones
        else:
            moved.append(tgt[-1][:3])
    return torch.stack(tgt), torch.stack(gs), torch.stack(own), torch.stack(moved)


POOL = 256
with torch.no_grad():
    if guided:
        pool_t, pool_g, pool_o, pool_m = fresh(POOL)
        pool = model.seed(POOL, C, guide=pool_g, device=dev)
    else:
        pool = model.seed(POOL, C, device=dev)

log, t0 = [], time.time()
for it in range(args.iters + 1):
    stored = export.as_stored(model, args.bits, args.row_scales) if args.bits < 8 else None
    if stored:
        stored.__enter__()
    idx = torch.randperm(POOL)[: args.batch]
    with torch.no_grad():
        x = pool[idx]
        if guided:
            tgt, g, own, moved = pool_t[idx], pool_g[idx], pool_o[idx], pool_m[idx]
            tgt[0], g[0], own[0], moved[0] = [v[0] for v in fresh(1)]  # always one brand-new sample
            x[0] = model.seed(1, C, guide=g[:1], device=dev)[0]
        elif it % 8 == 0:
            x[0] = model.seed(1, C, device=dev)[0]
    g_in = (g - 0.5) if guided else None
    for _ in range(int(torch.randint(steps_lo, steps_hi + 1, ()))):
        x = model(x, g_in)
    img = to_rgb(x)
    overflow = (x - x.clamp(-1, 1)).abs().sum()
    if guided:
        lines_t, tgt = (tgt[:, 3:], tgt[:, :3]) if args.linemap else (None, tgt)
        with torch.no_grad():
            tf = feats(tgt)
        # the photo is labelled with its own map: with a made-up map the two are different surfaces,
        # and what is learned is "this is what the material looks like where the map has this colour"
        g_t = own if args.tags == "own" else g
        tw, bal = (args.tag_share, True) if args.tag_share else (args.tag, False)
        if (beat or (rare and args.rare_tags == "balanced")) and not args.tag_share:  # the waves must count when features are paired: mortar with mortar; a knot with the knot
            tw, bal = 1.0, True
        f_img = feats(img)
        tex = texture_loss(f_img, tf, g, g_t, tw, balanced=bal)
        if rare and args.rare_place:
            # Inside a spot the photo has exactly one example of what belongs there. Statistics alone give a blend
            # of whatever is roughly there (a rim, crackle); compared place for place the knot's own parts appear.
            deep = g[:, g.shape[1] - rare :][:, :1]  # 1 at a spot's centre or on a path, 0 at the rim and outside
            # ... recoloured to where it now is: the photo's hollow sits in pale bark, and compared as it is the rule
            # paints a pale patch round every hollow. What is one of a kind is the shape, not the bark it happened to be in.
            tone = lambda v: F.interpolate(F.avg_pool2d(v, k), v.shape[-2:], mode="bilinear", align_corners=False)
            with torch.no_grad():
                like = moved + tone(img) - tone(moved)
                mf = feats(like)
            there = aligned_loss(f_img, mf, None, (1, 2), deep)
            there = there + (deep * (img - like).div(0.225).square()).sum() / args.batch * (32 / 3)
            tex = tex + args.rare_place * there
        if args.loss_scale > 1:  # the feature network sees a 5-pixel patch poorly; enlarged, its outline counts
            big = lambda v: F.interpolate(v, scale_factor=args.loss_scale, mode="bilinear", align_corners=False)
            with torch.no_grad():
                tf_big = feats(big(tgt))
            tex = tex + texture_loss(feats(big(img)), tf_big, big(g), big(g_t), tw, balanced=bal)
        if args.patches:
            tex = tex + args.patches * patch_color_loss(img, tgt)
        blocks = F.avg_pool2d(img, k)
        if beat:  # the pattern itself is not the map's business
            blocks = without_beat(blocks, beat)
        low = (blocks - F.avg_pool2d(g[:, :3], k)).div(0.225).square().sum() / args.batch
        low = low * (k * k * 32) * args.lowfreq  # stay near the map's colours, block by block
        if args.linemap:  # the fourth channel as a picture of lines, compared like any texture, region by region
            grey = lambda v: v.clamp(0, 1).repeat(1, 3, 1, 1)
            with torch.no_grad():
                lf = feats(grey(lines_t))
            tex = tex + args.linemap * texture_loss(feats(grey(x[:, 3:4] + 0.5)), lf, g, g_t, tw, balanced=bal)
            tgt = torch.cat([tgt, lines_t], 1)
        loss = tex + low + overflow
    else:
        tex = texture_loss(feats(img), target_feats)
        low = args.patches * patch_color_loss(img, target[None]) if args.patches else torch.zeros(())
        loss = tex + low + overflow
    opt.zero_grad()
    loss.backward()
    if stored:
        stored.__exit__()
    with torch.no_grad():
        for q in model.parameters():
            q.grad /= q.grad.norm() + 1e-8
    opt.step()
    sched.step()
    with torch.no_grad():
        pool[idx] = x.detach()
        if guided:
            pool_t[idx], pool_g[idx], pool_o[idx], pool_m[idx] = tgt, g, own, moved
    if it % 50 == 0:
        log.append({"it": it, "tex": tex.item(), "low": low.item(), "overflow": overflow.item()})
    if it % 250 == 0:
        el = time.time() - t0
        print(f"it {it:5d}  tex {tex.item():10.1f}  low {low.item():9.1f}  ovf {overflow.item():7.2f}  {el:6.0f}s", flush=True)
        row = [img[:4].detach().clamp(0, 1)] + ([tgt[:4, :3], g[:4, :3].clamp(0, 1)] if guided else [])
        if guided and args.linemap:
            row += [(x[:4, 3:4].detach() + 0.5).clamp(0, 1).repeat(1, 3, 1, 1), tgt[:4, 3:].repeat(1, 3, 1, 1)]
        save_image(torch.cat([torch.cat(list(r), 2) for r in row], 1), f"{run}/it{it:05d}.jpg", quality=90)

# ---- export: quantise to 8 bits, reload, and render from the packed bytes only
steps_out = steps_hi
torch.save(model.state_dict(), f"{run}/model.pt")
if args.rare:  # the file says which kinds of spot the rule can draw, and how large each is
    model.spots = [s[2] for s in marks.photo]
if args.paths == "cracks":  # ... and what its long cracks' paths are like, so that a decoder can lay out more
    from nca.paths import measure, stored_paths
    model.paths = stored_paths(measure(marks.paths))
if args.paths == "joints":  # ... and how a brick wall's head joints are laid out
    from nca.paths import stored_joints
    model.joints = stored_joints(laid, lines)
if args.paths == "cells":  # ... and how many things a photo holds and how their sizes vary
    from nca.cells import stored_cells
    model.cells = stored_cells(laid)
if args.paths == "slabs":  # ... and how its slabs are laid out
    from nca.slabs import stored_slabs
    model.slabs = stored_slabs(laid)
if args.paths == "blobs":  # ... and what its things are like
    from nca.blobs import stored_blobs
    model.blobs = stored_blobs(laid)
blob = export.pack(model, guide if guided else None, steps=steps_out, scale=k, bits=args.bits, rows=args.row_scales)
open(f"{run}/{args.name}.nca", "wb").write(blob)
rule, _ = export.unpack(blob, device=dev)
g_out = guide if guided else None
rule["model"].rare = rare
out = render(rule["model"], args.out_size, steps_out, g_out, seed=1, device=dev, period=S,
             extra=(spots if args.out_size == S else upsample_guide(spots[None], args.out_size)[0]) if rare else None)
save_image(out, f"{run}/render_{args.out_size}.png")
save_image(out.repeat(1, 2, 2), f"{run}/render_tiled2x2.jpg", quality=92)
info = vars(args) | {"params": model.n_params(), "steps_out": steps_out, "train_seconds": round(time.time() - t0),
                     "torch": torch.__version__, "device": dev} | export.sizes(blob)
json.dump({"info": info, "log": log}, open(f"{run}/run.json", "w"), indent=1)
print("done", info, flush=True)
