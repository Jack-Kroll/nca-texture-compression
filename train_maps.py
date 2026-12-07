"""Train a maps rule: from a material's colour texture, grow its normal map and
roughness map, so the material can be lit in a game.

The rule looks at the finished colour (at any quality level) and runs a few
steps; it never changes the colour. Training uses the reference's real maps:
- half the steps use the real photo, with its real maps lined up pixel for
  pixel, so the rule learns what a crack or a ridge does to the surface;
- half use colour textures grown by the material's own rules, where no
  lined-up answer exists, so only statistics are matched ("dark crack colours
  go with dented normals") and the rule learns to cope with grown colour.
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import torch
import torch.nn.functional as F

from nca import export
from nca.data import load_image, looks_tileable, save_image
from nca.loss import Features, texture_loss
from nca.model import NCA, load_weights
from nca.render import FLAT, enlarge_state, grow_material, maps_cascade_state, maps_state, native_grid

p = argparse.ArgumentParser()
p.add_argument("--image", required=True, help="colour reference")
p.add_argument("--normal", required=True)
p.add_argument("--rough", required=True)
p.add_argument("--material", required=True, help="materials/NAME.nca whose colour this rule will read")
p.add_argument("--name", required=True)
p.add_argument("--top", type=int, default=1024)
p.add_argument("--levels", type=int, default=4)
p.add_argument("--chn", type=int, default=8)
p.add_argument("--hidden", type=int, default=48)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--steps", type=int, nargs=2, default=(12, 20))
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--pixel", type=float, default=5.0, help="weight of matching the real maps pixel for pixel")
p.add_argument("--bits", type=int, default=8, help="bits per stored weight; below 8 the rule trains with its stored values")
p.add_argument("--row-scales", action="store_true", help="store one scale per output row of each weight matrix")
p.add_argument("--init", default=None, help="model.pt of an already trained maps rule to start from")
p.add_argument("--cascade", action="store_true", help="build the maps up through the quality levels, coarse relief first")
p.add_argument("--match", type=int, default=16,
               help="for grown colour, try this many random photo patches and learn from the one whose coarse "
                    "colours are most like it (0 = any patch, the behaviour before 2026-12-02)")
p.add_argument("--pattern", action="store_true",
               help="experimental: a material with a regular pattern tells this rule too where the pattern's waves and lines are "
                    "(as its refine rule is told), so that ridges and joints in the maps are as straight as in the colour")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
dev = os.environ.get("NCA_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
run = f"runs/{args.name}"
os.makedirs(run, exist_ok=True)
L, B, C = args.levels, args.batch, 128
base = args.top >> L
steps_out = sum(args.steps) // 2
tiles = looks_tileable(args.image)

sizes = [base << (l + 1) for l in range(L)]
colour = [load_image(args.image, s).to(dev) for s in sizes]
normal = [load_image(args.normal, s).to(dev) for s in sizes]
rough = [load_image(args.rough, s)[:1].to(dev) for s in sizes]
feats = Features().to(dev)
rules = export.unpack_all(open(args.material, "rb").read(), dev)
pattern = rules[0]["model"] if args.pattern else None
beat, lines = (list(pattern.beat), list(pattern.lines)) if pattern else ([], [])
model = NCA(args.chn, args.hidden, 3 + L + 2 * len(beat) + 2 * len(lines), rate=1.0, noise=0.1).to(dev)
model.cascade, model.beat, model.lines, model.period = args.cascade, beat, lines, native_grid(rules)
if args.init:
    load_weights(model, args.init, dev)
opt = torch.optim.Adam(model.parameters(), args.lr)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.iters * f) for f in (0.5, 0.8)], 0.3)
with torch.no_grad():  # a small stock of grown colour textures per level, refreshed as training goes
    G = native_grid(rules)
    stock = [[grow_material(rules, G, s, dev, quality=l + 1)[0] for s in range(3)] for l in range(L)]
print(f"{args.name}: {model.n_params()} params, {L} levels, tileable={tiles}, device {dev}"
      + (f", told where the pattern is ({len(beat)} waves, {len(lines)} families of lines)" if beat or lines else ""), flush=True)


def window(img, wrap, where=None):
    """The same random window of each picture in `img`. where: a list its (down, across) place is added to."""
    r = img[0].shape[-1]
    y, x = torch.randint(0, r if wrap else r - C + 1, (2,)).tolist()
    if where is not None:
        where.append((y, x))
    if wrap:
        return [torch.roll(i, (-y, -x), (1, 2))[:, :C, :C] for i in img]
    return [i[:, y : y + C, x : x + C] for i in img]


def coarse(x):
    return F.adaptive_avg_pool2d(x[None], 16)[0].flatten(1).sort(1)[0]


def matched(a, l):
    """A photo patch (colour, normal, roughness) to go with the grown colour patch `a`:
    the one, out of a few random ones, made of the most similar colours."""
    if not args.match:
        return window((colour[l], normal[l], rough[l]), tiles)
    want, best = coarse(a), None
    for _ in range(args.match):
        w = window((colour[l], normal[l], rough[l]), tiles)
        d = (coarse(w[0]) - want).abs().mean().item()
        if best is None or d < best[0]:
            best = (d, w)
    return best[1]


def grey3(x):
    return x.expand(-1, 3, -1, -1)


log, t0 = [], time.time()
for it in range(args.iters + 1):
    stored = export.as_stored(model, args.bits, args.row_scales) if args.bits < 8 else None
    if stored:
        stored.__enter__()
    l, grown = it % L, (it // L) % 2 == 1
    n_steps = int(torch.randint(args.steps[0], args.steps[1] + 1, ()))
    if args.cascade and l > 0:
        # One source image per step. The rule's own coarser levels run on the whole image (no
        # gradient), then B windows of the enlarged state continue at this level.
        with torch.no_grad():
            src = stock[l][int(torch.randint(0, 3, ()))] if grown else colour[l]
            below = maps_cascade_state(model, F.avg_pool2d(src[None], 2), l - 1, steps_out)
            wrap = grown or tiles
            a_in, start, real, at = [], [], [], []
            for _ in range(B):
                r = src.shape[-1]
                y, x = (torch.randint(0, (r if wrap else r - C + 1) // 2, (2,)) * 2).tolist()
                cut = lambda i, s=1: torch.roll(i, (-y // s, -x // s), (-2, -1))[..., : C // s, : C // s] if wrap else i[..., y // s : (y + C) // s, x // s : (x + C) // s]
                a_in.append(cut(src))
                at.append((y, x))
                start.append(cut(below[0], 2))
                real.append(matched(a_in[-1], l) if grown else [cut(colour[l]), cut(normal[l]), cut(rough[l])])
            a_in = torch.stack(a_in)
            start = enlarge_state(model, torch.stack(start))
            a_t, n_t, r_t = [torch.stack(v) for v in zip(*real)]
            tf_n, tf_r = feats(n_t), feats(grey3(r_t))
        x = maps_state(model, a_in, l, n_steps, start, at)
    else:
        with torch.no_grad():
            at = []
            if grown:
                a_in = torch.stack([window((stock[l][int(torch.randint(0, 3, ()))],), True, at)[0] for _ in range(B)])
                real = [matched(a, l) for a in a_in]
            else:
                real = [window((colour[l], normal[l], rough[l]), tiles, at) for _ in range(B)]
            a_t, n_t, r_t = [torch.stack(v) for v in zip(*real)]
            if not grown:
                a_in = a_t
            tf_n, tf_r = feats(n_t), feats(grey3(r_t))
        x = maps_state(model, a_in, l, n_steps, at=at)
    n_out, r_out = x[:, :3] + FLAT.to(x), x[:, 3:4] + 0.5
    tex = texture_loss(feats(n_out), tf_n, a_in, a_t) + texture_loss(feats(grey3(r_out)), tf_r, a_in, a_t)
    pix = torch.zeros((), device=dev)
    if not grown:
        pix = ((n_out - n_t).abs().sum() + (r_out - r_t).abs().sum()) / B * args.pixel
    loss = tex + pix
    opt.zero_grad()
    loss.backward()
    if stored:
        stored.__exit__()
    with torch.no_grad():
        for q in model.parameters():
            q.grad /= q.grad.norm() + 1e-8
    opt.step()
    sched.step()
    if it % 200 == 0:
        with torch.no_grad():
            k = (it // 200) % 3
            stock[l][k] = grow_material(rules, G, 100 + it, dev, quality=l + 1)[0]
    if it % 50 < L * 2:
        log.append({"it": it, "level": l, "grown": grown, "tex": tex.item(), "pix": pix.item()})
    if it % 500 < L * 2:
        print(f"it {it:5d} L{l} {'grown' if grown else 'real '}  tex {tex.item():10.1f}  pix {pix.item():9.1f}  {time.time() - t0:6.0f}s", flush=True)
        row = [a_in, n_out.detach().clamp(0, 1), grey3(r_out.detach().clamp(0, 1)), n_t, grey3(r_t)]
        save_image(torch.cat([torch.cat(list(r), 2) for r in row], 1), f"{run}/it{it:05d}_L{l}{'g' if grown else 'r'}.jpg", quality=90)

torch.save(model.state_dict(), f"{run}/model.pt")
blob = export.pack(model, steps=steps_out, scale=1, bits=args.bits, rows=args.row_scales)
open(f"{run}/{args.name}.nca", "wb").write(blob)
info = vars(args) | {"params": model.n_params(), "steps_out": steps_out, "train_seconds": round(time.time() - t0),
                     "torch": torch.__version__, "device": dev} | export.sizes(blob)
json.dump({"info": info, "log": log}, open(f"{run}/run.json", "w"), indent=1)
print("done", info, flush=True)
