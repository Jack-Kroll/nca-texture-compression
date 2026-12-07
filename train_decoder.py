"""Train a one-pass decoder (nca/decoder.py) on top of a material's layout and refine rules, which stay as they are.

    python train_decoder.py --image PHOTO --layout LAYOUT_RUN --refine REFINE_RUN --levels 2 --scale 4 --name NAME

The refine rule is run for `--levels` doublings (64 -> 256 cells with 2) and the decoder takes its state the
rest of the way in one pass (x4 -> 1,024 px). Trained like a refine level: its output is compared with the
photo as a texture, region by region (features labelled with the coarse colour under them), must keep the
coarse colours it was given, must not show the grid of coarse cells, and has a critic to fool. Half the grids
come from the photo's own layout (the photo window at the same place is the target) and half from layouts the
layout rule grows (the target is the photo window most like it, of 16 tried).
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
from nca.decoder import Decoder
from nca.loss import Critic, Features, texture_loss
from nca.rare import place
from nca.render import extras, grow_layout, refine_batch

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--layout", required=True)
p.add_argument("--refine", required=True)
p.add_argument("--name", required=True)
p.add_argument("--levels", type=int, default=2, help="doublings done by the refine rule before the decoder takes over")
p.add_argument("--scale", type=int, default=4, help="how many pixels across the decoder makes of one cell")
p.add_argument("--kind", default="pixel", choices=["pixel", "cell"], help="see nca.decoder.Decoder")
p.add_argument("--hidden", type=int, default=48)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--noise", type=int, default=4)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--window", type=int, default=128, help="output pixels across a training window")
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--color", type=float, default=10.0)
p.add_argument("--consist", type=float, default=1.0)
p.add_argument("--even", type=float, default=10.0)
p.add_argument("--adv", type=float, default=0.5)
p.add_argument("--adv-start", type=int, default=400)
p.add_argument("--match", type=int, default=16)
p.add_argument("--own", type=float, default=0.5,
               help="share of the training grids grown from the photo's own layout (0 for a wall whose joints the decoder lays "
                    "out by formula: over the photo's layout they would not be where the photo's bricks are)")
p.add_argument("--bits", type=int, default=8, help="bits per stored weight; below 8 the decoder trains with its stored values")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
dev = os.environ.get("NCA_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")  # NCA_DEVICE=cpu: a dry run beside a training job
run = f"runs/{args.name}"
os.makedirs(run, exist_ok=True)
load = lambda n: export.unpack(open(f"runs/{n}/{n}.nca", "rb").read(), device=dev)[0]
lay, ref = load(args.layout), load(args.refine)
base = lay["guide"].shape[-1] * lay["scale"]          # layout cells across the photo
R = base << args.levels                               # cells across the grid the decoder reads
S, B, W = args.scale, args.batch, args.window
out = R * S
photo, small = load_image(args.image, out).to(dev), load_image(args.image, base).to(dev)
tiles = looks_tileable(args.image)
feats = Features().to(dev)
model = Decoder(ref["model"].chn, args.hidden, S, args.noise, args.layers, args.kind).to(dev)
opt = torch.optim.Adam(model.parameters(), args.lr)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.iters * f) for f in (0.5, 0.8)], 0.3)
critic = Critic(bounded=False).to(dev)
c_opt = torch.optim.Adam(critic.parameters(), 1e-3, betas=(0.5, 0.9))
print(f"{args.name}: {sum(q.numel() for q in model.parameters())} weights, {model.cost():.0f} multiply-adds a pixel; "
      f"grid {R} -> {out} px, tileable={tiles}, device {dev}", flush=True)


@torch.no_grad()
def grid(seed, own):
    """The refine rule's whole state at the decoder's level: from the photo's own layout, or from a grown one,
    with whatever the rules are told about as a decoder lays it out (rare spots by the seed on grown layouts and
    none on the photo's; head joints and crack paths by formula)."""
    radii = lay["model"].spots
    spots = place(radii, base, base, seed, lay["model"].spot_share) if radii and not own else []
    told = lambda m, scale: extras(m, base * scale, base, scale, (0, 0), spots, 7919 * seed + 211, base)
    img = (small if own else grow_layout(lay, base, seed, dev, extra=told(lay["model"], 1)))[None]
    below, m = None, ref["model"]
    m.period = base
    for level in range(args.levels):
        torch.manual_seed(seed + 1000 * level)
        e = told(m, 2 << level)
        img, below = refine_batch(m, img, level, ref["steps"], below, state=True, depth=level, extra=None if e is None else e[None])
    return below[0]


coarse = lambda x: F.adaptive_avg_pool2d(x[None], 16)[0].flatten(1).sort(1)[0]


def cut(t, y, x, n):
    return torch.roll(t, (-y, -x), (1, 2))[:, :n, :n]


@torch.no_grad()
def sample():
    """B windows: (grid state with a cell's margin, target, the coarse colours under the target)."""
    n = W // S
    states, targets = [], []
    for _ in range(B):
        own, state = stock[int(torch.randint(0, len(stock), ()))]
        y, x = torch.randint(0, R, (2,)).tolist() if (tiles or not own) else torch.randint(0, R - n + 1, (2,)).tolist()
        states.append(cut(state, y, x, n) if (tiles or not own) else state[:, y : y + n, x : x + n])
        if own:
            ty, tx = y * S, x * S
        else:  # no photo window is the same piece of surface: take the most similar of several
            want, best = coarse(states[-1][:3] + 0.5), None
            for _ in range(args.match):
                ty, tx = torch.randint(0, out if tiles else out - W + 1, (2,)).tolist()
                d = (coarse(cut(photo, ty, tx, W) if tiles else photo[:, ty : ty + W, tx : tx + W]) - want).abs().mean().item()
                if best is None or d < best[0]:
                    best = (d, ty, tx)
            _, ty, tx = best
        targets.append(cut(photo, ty, tx, W) if tiles else photo[:, ty : ty + W, tx : tx + W])
    return torch.stack(states), torch.stack(targets)


n_own = round(8 * args.own)
stock = [(True, grid(s, True)) for s in range(n_own)] + [(False, grid(100 + s, False)) for s in range(8 - n_own)]
avg = {k: v.clone() for k, v in model.state_dict().items()}
log, t0 = [], time.time()
for it in range(args.iters + 1):
    state, tgt = sample()
    stored = export.as_stored(model, args.bits, True) if args.bits < 8 else None
    if stored:
        stored.__enter__()
    img = model(state, wrap=False)
    low = state[:, :3] + 0.5
    g = F.interpolate(low, W, mode="bilinear", align_corners=False)                               # the coarse colours under each pixel
    g_t = F.interpolate(F.avg_pool2d(tgt, S), W, mode="bilinear", align_corners=False)           # ... and the target's own
    with torch.no_grad():
        tf, tf2 = feats(tgt), feats(F.avg_pool2d(tgt, 2))
    tex = (texture_loss(feats(img), tf, g, g_t, 1.0, args.color) + texture_loss(feats(F.avg_pool2d(img, 2)), tf2, g, g_t, 1.0, args.color))
    agree = (F.avg_pool2d(img, 2 * S) - F.avg_pool2d(low, 2)).div(0.225).square().sum() / B * (4 * S * S * 32) * args.consist
    # no trace of the coarse cells: neighbours across a cell's edge differ as much as neighbours inside a cell
    dx = (img[..., 1:] - img[..., :-1]).abs().mean((0, 1, 2))
    dy = (img[..., 1:, :] - img[..., :-1, :]).abs().mean((0, 1, 3))
    edge = torch.arange(W - 1, device=dev) % S == S - 1
    inside, across = dx[~edge].mean() + dy[~edge].mean(), dx[edge].mean() + dy[edge].mean()
    even = args.even * 1e6 * ((across - inside) / (across + inside).detach()) ** 2
    adv, told = torch.zeros((), device=dev), 0.0
    if args.adv:
        more = torch.stack([cut(photo, *torch.randint(0, out - W + 1, (2,)).tolist(), W) if tiles else
                            photo[:, (o := torch.randint(0, out - W + 1, (2,)).tolist())[0] : o[0] + W, o[1] : o[1] + W] for _ in range(B)])
        c_loss = F.relu(1 - critic(torch.cat([tgt, more]))).mean() + F.relu(1 + critic(img.detach())).mean()
        c_opt.zero_grad()
        c_loss.backward()
        c_opt.step()
        told = c_loss.item()
        if it >= args.adv_start:
            fool = -critic(img).mean()
            pull = lambda v: torch.autograd.grad(v, img, retain_graph=True)[0].norm()
            adv = args.adv * (pull(tex) / (pull(fool) + 1e-8)).detach() * fool
    loss = tex + agree + even + adv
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
        for k, v in model.state_dict().items():
            avg[k].mul_(0.99).add_(v, alpha=0.01)
    if it % 100 == 0:
        i = (it // 100) % len(stock)
        stock[i] = (stock[i][0], grid(1000 + it, stock[i][0]))
    if it % 50 == 0:
        log.append({"it": it, "tex": tex.item(), "agree": agree.item(), "even": even.item(), "adv": adv.item(), "critic": told})
    if it % 500 == 0:
        print(f"it {it:5d}  tex {tex.item():10.1f}  agree {agree.item():9.1f}  even {even.item():8.1f}  adv {adv.item():9.1f}  critic {told:4.2f}  {time.time() - t0:6.0f}s", flush=True)
        save_image(torch.cat([torch.cat(list(r), 2) for r in (img.detach().clamp(0, 1), tgt, g.clamp(0, 1))], 1), f"{run}/it{it:05d}.jpg", quality=90)

model.load_state_dict(avg)
torch.save(model.state_dict(), f"{run}/model.pt")
if args.bits < 8:
    export.stored_decoder(model, args.bits)   # the picture below is of what the file will hold
with torch.no_grad():
    whole = model(grid(1, args.own > 0)[None], wrap=tiles or args.own == 0, seed=1)[0].clamp(0, 1)
save_image(whole, f"{run}/chain_{out}.png")
info = vars(args) | {"weights": sum(q.numel() for q in model.parameters()), "cost": model.cost(), "grid": R, "out": out,
                     "bytes": len(export.pack_decoder(model, args.levels, args.bits)),
                     "train_seconds": round(time.time() - t0), "torch": torch.__version__, "device": dev}
json.dump({"info": info, "log": log}, open(f"{run}/run.json", "w"), indent=1)
print("done", info, flush=True)
