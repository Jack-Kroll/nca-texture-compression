"""Train a one-pass decoder for the last level of a material's maps rule (nca.decoder.MapsDecoder).

    python train_maps_decoder.py --image PHOTO --normal N --rough R --material FILE.nca --name NAME

The maps rule, which stays as it is, is run on the colour up to half the final size; the decoder takes its state
and the full-size colour to the full-size normal and roughness in one pass. Trained as the maps rule's own top
level is (train_maps.py): on the photo's colour with the real maps at the same place (compared as textures and
pixel for pixel), and on grown colour with the maps of the photo patch most like it (as textures only).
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
from nca.decoder import MapsDecoder
from nca.loss import Features, texture_loss
from nca.render import FLAT, grow_material, maps_cascade_state, native_grid

p = argparse.ArgumentParser()
p.add_argument("--image", required=True)
p.add_argument("--normal", required=True)
p.add_argument("--rough", required=True)
p.add_argument("--material", required=True, help="a material file with a cascading maps rule")
p.add_argument("--name", required=True)
p.add_argument("--top", type=int, default=1024)
p.add_argument("--hidden", type=int, default=48)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--pixel", type=float, default=5.0)
p.add_argument("--match", type=int, default=16)
p.add_argument("--bits", type=int, default=8, help="bits per stored weight; below 8 the decoder trains with its stored values")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

torch.manual_seed(args.seed)
dev = os.environ.get("NCA_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
run = f"runs/{args.name}"
os.makedirs(run, exist_ok=True)
rules = export.unpack_all(open(args.material, "rb").read(), dev)
rule = next(r for r in rules[1:] if r["scale"] == 1)
maps, steps = rule["model"], rule["steps"]
G = native_grid(rules)
quality = (args.top // G).bit_length() - 1       # doublings from the layout to the top
below = quality - 2                              # the maps rule's level at half the top size
B, C = args.batch, 128
tiles = looks_tileable(args.image)
colour, normal = load_image(args.image, args.top).to(dev), load_image(args.normal, args.top).to(dev)
rough = load_image(args.rough, args.top)[:1].to(dev)
feats = Features().to(dev)
model = MapsDecoder(maps.chn, args.hidden, args.layers).to(dev)
opt = torch.optim.Adam(model.parameters(), args.lr)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(args.iters * f) for f in (0.5, 0.8)], 0.3)
with torch.no_grad():
    stock = [grow_material(rules, G, s, dev, quality=quality)[0] for s in range(3)]
print(f"{args.name}: {sum(q.numel() for q in model.parameters())} weights, {model.cost()} multiply-adds a pixel, tileable={tiles}, device {dev}", flush=True)

coarse = lambda x: F.adaptive_avg_pool2d(x[None], 16)[0].flatten(1).sort(1)[0]
grey3 = lambda x: x.expand(-1, 3, -1, -1)


def window(img, wrap):
    r = img[0].shape[-1]
    y, x = torch.randint(0, r if wrap else r - C + 1, (2,)).tolist()
    return [torch.roll(i, (-y, -x), (1, 2))[:, :C, :C] if wrap else i[:, y : y + C, x : x + C] for i in img]


def matched(a):
    want, best = coarse(a), None
    for _ in range(args.match):
        w = window((colour, normal, rough), tiles)
        d = (coarse(w[0]) - want).abs().mean().item()
        if best is None or d < best[0]:
            best = (d, w)
    return best[1]


avg = {k: v.clone() for k, v in model.state_dict().items()}
log, t0 = [], time.time()
for it in range(args.iters + 1):
    grown = it % 2 == 1
    with torch.no_grad():
        src = stock[int(torch.randint(0, 3, ()))] if grown else colour
        state = maps_cascade_state(maps, F.avg_pool2d(src[None], 2), below, steps)[0]   # the maps rule's state at half size, whole image
        wrap = grown or tiles
        a_in, start, real = [], [], []
        for _ in range(B):
            r = src.shape[-1]
            y, x = (torch.randint(0, (r if wrap else r - C + 1) // 2, (2,)) * 2).tolist()
            cut = lambda i, s=1: torch.roll(i, (-y // s, -x // s), (-2, -1))[..., : C // s, : C // s] if wrap else i[..., y // s : (y + C) // s, x // s : (x + C) // s]
            a_in.append(cut(src))
            start.append(cut(state, 2))
            real.append(matched(a_in[-1]) if grown else [cut(colour), cut(normal), cut(rough)])
        a_in, start = torch.stack(a_in), torch.stack(start)
        a_t, n_t, r_t = [torch.stack(v) for v in zip(*real)]
        tf_n, tf_r = feats(n_t), feats(grey3(r_t))
    stored = export.as_stored(model, args.bits, True) if args.bits < 8 else None
    if stored:
        stored.__enter__()
    out = model(start, a_in, wrap=False)
    n_out, r_out = out[:, :3] + FLAT.to(out), out[:, 3:4] + 0.5
    tex = texture_loss(feats(n_out), tf_n, a_in, a_t) + texture_loss(feats(grey3(r_out)), tf_r, a_in, a_t)
    pix = torch.zeros((), device=dev) if grown else ((n_out - n_t).abs().sum() + (r_out - r_t).abs().sum()) / B * args.pixel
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
    with torch.no_grad():
        for k, v in model.state_dict().items():
            avg[k].mul_(0.99).add_(v, alpha=0.01)
        if it % 200 == 0:
            stock[(it // 200) % 3] = grow_material(rules, G, 100 + it, dev, quality=quality)[0]
    if it % 50 < 2:
        log.append({"it": it, "grown": grown, "tex": tex.item(), "pix": pix.item()})
    if it % 500 < 2:
        print(f"it {it:5d} {'grown' if grown else 'real '}  tex {tex.item():10.1f}  pix {pix.item():9.1f}  {time.time() - t0:6.0f}s", flush=True)
        row = [a_in, n_out.detach().clamp(0, 1), grey3(r_out.detach().clamp(0, 1)), n_t, grey3(r_t)]
        save_image(torch.cat([torch.cat(list(r), 2) for r in row], 1), f"{run}/it{it:05d}{'g' if grown else 'r'}.jpg", quality=90)

model.load_state_dict(avg)
torch.save(model.state_dict(), f"{run}/model.pt")
info = vars(args) | {"weights": sum(q.numel() for q in model.parameters()), "cost": model.cost(), "chn": maps.chn,
                     "train_seconds": round(time.time() - t0), "torch": torch.__version__, "device": dev}
json.dump({"info": info, "log": log}, open(f"{run}/run.json", "w"), indent=1)
print("done", info, flush=True)
