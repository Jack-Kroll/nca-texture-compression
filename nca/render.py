"""Grow a texture from a rule."""
import torch
import torch.nn.functional as F

from .data import pattern_channels, random_macro, upsample_guide
from .model import to_rgb


@torch.no_grad()
def render(model, size, steps, guide=None, seed=0, device="cpu", return_state=False, period=64, extra=None):
    """guide: (3, r, r) low-res image or None. Returns a (3, size, size) image.
    A rule with a beat also gets its waves; `period` cells are one picture.
    extra: (c, size, size) further guide channels in 0..1, appended last."""
    torch.manual_seed(seed)
    g_up = None
    if guide is not None:
        g_up = upsample_guide(guide[None].to(device), size)
        where = pattern_channels(model.beat, model.lines, size, period)  # a regular pattern: its waves and lines
        if where is not None:
            g_up = torch.cat([g_up, where[None].to(device)], 1)
    if extra is None and g_up is not None and getattr(model, "rare", 0):
        extra = _nothing_there(model, size, period)
    if extra is not None:
        g_up = torch.cat([g_up, extra[None].to(device)], 1)
    x = model.seed(1, size, guide=g_up, device=device)
    g_in = None if g_up is None else g_up - 0.5
    for _ in range(steps):
        x = model(x, g_in)
    return x if return_state else to_rgb(x)[0].clamp(0, 1)


def _nothing_there(model, size, period=64, scale=1, at=(0, 0)):
    """The extra channels of a rule when nobody says what goes in them: no rare spot in view; head joints laid
    out as for variation 0; nothing for an experiment's channels."""
    return extras(model, size, period, scale, at, [], 0)


def extras(model, size, period=64, scale=1, at=(0, 0), spots=(), salt=0, wrap=None):
    """A rule's last guide channels (c, size, size) in 0..1, or None if it has none: the rare spots given
    (nca.rare.spot_channels), then head joints by formula (nca.paths.joint_channels; `salt` picks the layout),
    then long cracks' paths (nca.paths.path_channels).
    The grid is `scale` times finer than the layout and its first cell is at `at` on the whole surface."""
    from .paths import model_joints, path_channels
    from .rare import spot_channels

    parts = []
    if model.spots:
        parts.append(spot_channels(list(spots), size, period, scale, at, wrap))
    if model.joints:
        parts.append(model_joints(model, size, period, scale, at, salt, max(1, round(wrap / period)) if wrap else None))
    if model.paths:
        parts.append(path_channels(model.paths, size, period, scale, at, salt + 100, max(1, round(wrap / period)) if wrap else None))
    if getattr(model, "cells", None):
        from .cells import cell_channels

        parts.append(cell_channels((model.cells[0], model.cells[1] / 100), size, period, scale, at, salt + 300, max(1, round(wrap / period)) if wrap else None))
    if getattr(model, "slabs", None):
        from .slabs import slab_channels

        parts.append(slab_channels(model.slabs, size, period, scale, at, salt + 400, max(1, round(wrap / period)) if wrap else None))
    if getattr(model, "blobs", None):
        from .blobs import blob_channels

        parts.append(blob_channels(model.blobs, size, period, scale, at, salt + 500, max(1, round(wrap / period)) if wrap else None))
    known = sum(len(p) for p in parts)
    if model.rare > known:
        parts.append(torch.zeros(model.rare - known, size, size))
    return torch.cat(parts) if parts else None


@torch.no_grad()
def refine_inputs(model, g, level, depth=None, at=None, extra=None):
    """What a refine rule reads beside its own state, for a batch of enlarged inputs
    g (b, 3, n, n): the colours, which level this is, and for a regular pattern the
    waves of its beat. `depth`: the level counted from the layout (default `level`;
    they differ when several rules share out the levels), which sets how fine the
    grid is against the pattern. `at`: for each item, the (down, across) position of
    its first cell on the whole surface, when the grids are windows of it."""
    planes = torch.zeros(len(g), model.levels, *g.shape[-2:], device=g.device)
    planes[:, min(level, model.levels - 1)] = 1.0
    parts = [g - 0.5, planes]
    if model.beat or model.lines:
        scale = 2 << (level if depth is None else depth)
        at = [(0, 0)] * len(g) if at is None else at
        where = [pattern_channels(model.beat, model.lines, g.shape[-1], model.period, scale, a) for a in at]
        parts.append(torch.stack(where).to(g.device) - 0.5)
    if extra is None and getattr(model, "rare", 0):
        scale = 2 << (level if depth is None else depth)
        extra = torch.stack([_nothing_there(model, g.shape[-1], model.period, scale, a) for a in (at or [(0, 0)] * len(g))])
    if extra is not None:  # further read-only channels in 0..1 (b, c, n, n), e.g. where a rare feature goes
        parts.append(extra.to(g.device) - 0.5)
    return torch.cat(parts, 1)


def refine_batch(model, img, level, steps, below=None, state=False, depth=None, at=None, extra=None):
    """One refine step on a batch: (b, 3, n, n) in 0..1 -> (b, 3, 2n, 2n).
    Levels beyond the ones the rule was trained on reuse the finest one.
    `below`: the rule's full state at the end of the level before; a rule with
    `carry` set continues from its hidden channels (enlarged) instead of starting
    them from noise alone. `state=True` also returns the final state.
    `depth`, `at`: see refine_inputs."""
    g = upsample_guide(img, img.shape[-1] * 2)
    x = refine_seed(model, g, below)
    g_in = refine_inputs(model, g, level, depth, at, extra)
    for _ in range(steps):
        x = model(x, g_in)
    out = to_rgb(x).clamp(0, 1)
    return (out, x) if state else out


def refine_seed(model, g, below=None):
    """Starting state of a refine level: colour = the enlarged input, hidden
    channels = noise, plus (carry) the enlarged hidden channels of the level before."""
    x = model.seed(len(g), g.shape[-1], guide=g, device=g.device)
    if below is not None and getattr(model, "carry", False):
        x[:, 3:] = x[:, 3:] + upsample_guide(below[:, 3:], g.shape[-1])
    return x


def refine(model, img, level, steps, seed=0, device="cpu", below=None, state=False):
    """One refine step on a single (3, n, n) image."""
    torch.manual_seed(seed + 1000 * level)
    r = refine_batch(model, img[None].to(device), level, steps, below, state)
    return (r[0][0], r[1]) if state else r[0]


def grow_layout(rule, grid, seed=0, device="cpu", macro=None, extra=None):
    """Grow the layout. A plain layout rule starts from nothing. A macro-guided
    one follows a small variation map (`macro`, default: a new random one in the
    reference's colours), which gives large surfaces areas that differ."""
    m = rule["model"]
    if not m.guide_chn:
        return render(m, grid, rule["steps"], seed=seed, device=device)
    if macro is None:
        macro = random_macro(rule["guide"], max(1, grid // rule["scale"]), seed, m.blur)
    return render(m, macro.shape[-1] * rule["scale"], rule["steps"], macro, seed=seed, device=device,
                  period=rule["guide"].shape[-1] * rule["scale"], extra=extra)


@torch.no_grad()
def grow_material(rules, grid=64, seed=0, device="cpu", guide=None, quality=None, macro=None, spots=None):
    """Run a material file's rules in order: rules[0] grows the layout on a
    grid x grid lattice, then a refine rule (guide_chn > 3) is applied `quality`
    times, each doubling the resolution (default: every level it was trained for).
    An older one-jump detail rule (guide_chn == 3) enlarges by its `scale` instead.
    Pass `guide` to replace the layout, or `macro` to set the variation map.
    spots: for a material that can draw rare spots, where they go, as nca.rare.place gives them (default: as
    many per photo area as the photo had, at places that depend on the seed; none when `guide` is given).
    Returns (image, layout)."""
    from .rare import place

    radii, period = rules[0]["model"].spots, native_grid(rules)
    if spots is None:
        spots = place(radii, period, grid, seed, rules[0]["model"].spot_share) if radii and guide is None else []
    # a supplied layout is the photo's: its joints are wherever they are, and the formula's are the best guess (salt 0)
    here = lambda m, scale: extras(m, grid * scale, period, scale, (0, 0), spots, 0 if guide is not None else 7919 * seed + 211, grid)
    layout = guide if guide is not None else grow_layout(rules[0], grid, seed, device, macro, extra=here(rules[0]["model"], 1))
    img = layout
    refs = [r for r in rules[1:] if r["scale"] != 1]  # a maps rule (scale 1) reads the finished colour, see grow_maps
    if refs and refs[0]["model"].levels == 0:  # an older one-jump detail rule
        r = refs[0]
        return render(r["model"], layout.shape[-1] * r["scale"], r["steps"], layout, seed=seed, device=device), layout
    # One refine rule may serve every level, or several rules may share them out
    # (each covers as many levels as it has level inputs, coarsest first).
    n = sum(r["model"].levels for r in refs) if quality is None else quality
    # a one-pass decoder does the last doubling(s) when exactly the size it was trained for is asked for
    dec = refs[0].get("decoder") if refs else None
    if dec and n != dec["level"] + dec["decoder"].scale.bit_length() - 1:
        dec = None
    if dec:
        n = dec["level"]
    level = 0
    for j, rule in enumerate(refs):
        m = rule["model"]
        count = n - level if j == len(refs) - 1 else min(m.levels, n - level)
        below, m.period = None, native_grid(rules)
        for local in range(count):
            torch.manual_seed(seed + 1000 * level)
            extra = here(m, 2 << level)
            extra = None if extra is None else extra[None]
            img, below = refine_batch(m, img[None].to(device), local, rule["steps"], below, state=True, depth=level, extra=extra)
            img, level = img[0], level + 1
    if dec:
        img = dec["decoder"](below, wrap=True, seed=seed)[0].clamp(0, 1)
    return img, layout


FLAT = torch.tensor([0.5, 0.5, 1.0])[:, None, None]  # a normal map's "no bump" colour


def _level_planes(model, albedo, level, at=None):
    planes = torch.zeros(len(albedo), model.levels, *albedo.shape[-2:], device=albedo.device)
    planes[:, min(level, model.levels - 1)] = 1.0
    parts = [albedo - 0.5, planes]
    if model.beat or model.lines:  # a maps rule that is told where a regular pattern's waves and lines are, as a refine rule is
        at = [(0, 0)] * len(albedo) if at is None else at
        where = [pattern_channels(model.beat, model.lines, albedo.shape[-1], model.period, 2 << level, a) for a in at]
        parts.append(torch.stack(where).to(albedo.device) - 0.5)
    return torch.cat(parts, 1)


def maps_state(model, albedo, level, steps, start=None, at=None):
    """Run a maps rule on a batch of colour textures (b, 3, n, n) and return its
    whole state. `start`: the state to begin from (default: a fresh seed). `at`: for each
    item, the (down, across) position of its first cell on the whole surface, when the
    textures are windows of it (it matters only to a rule that reads a pattern's lines)."""
    g_in = _level_planes(model, albedo, level, at)
    x = model.seed(len(albedo), albedo.shape[-1], device=albedo.device) if start is None else start
    for _ in range(steps):
        x = model(x, g_in)
    return x


def enlarge_state(model, x):
    """A maps state at twice the resolution, ready for the next level: smooth
    enlargement, plus fresh noise in the hidden channels only."""
    up = upsample_guide(x, x.shape[-1] * 2)
    up[:, 4:] += model.seed(len(up), up.shape[-1], device=up.device)[:, 4:]
    return up


def maps_cascade_state(model, albedo, level, steps, at=None):
    """A cascading maps rule: start on the colour shrunk to the coarsest level,
    where a few steps reach across large features, then enlarge the state and
    continue at each finer level up to `level`. The shrunk colours are plain
    2x2 averages (a GPU's mipmaps)."""
    x = None
    for k in range(level + 1):
        a = F.avg_pool2d(albedo, 1 << (level - k)) if k < level else albedo
        here = None if at is None else [(int(p[0]) >> (level - k), int(p[1]) >> (level - k)) for p in at]
        x = maps_state(model, a, k, steps, None if x is None else enlarge_state(model, x), here)
    return x


def maps_forward(model, albedo, level, steps):
    """Normal map (as an image in 0..1) and roughness (0..1) for a batch of
    colour textures (b, 3, n, n) made with `level + 1` refine steps."""
    run = maps_cascade_state if getattr(model, "cascade", False) else maps_state
    x = run(model, albedo, level, steps)
    return x[:, :3] + FLAT.to(x), x[:, 3:4] + 0.5


@torch.no_grad()
def grow_maps(rules, albedo, quality, seed=0):
    """Normal and roughness for a grown colour texture (3, n, n), from the
    material's maps rule. `quality` is how many refine steps made the texture.
    Returns (normal (3, n, n), roughness (1, n, n)) or None if there is no maps rule."""
    rule = next((r for r in rules[1:] if r["scale"] == 1), None)
    if rule is None:
        return None
    torch.manual_seed(seed)
    rule["model"].period = native_grid(rules)
    dec = rule.get("decoder")
    if dec and dec["level"] == quality and getattr(rule["model"], "cascade", False):
        # the maps rule up to half the size, then its one-pass decoder for the last level
        state = maps_cascade_state(rule["model"], F.avg_pool2d(albedo[None], 2), quality - 2, rule["steps"])
        o = dec["maps_decoder"](state, albedo[None], wrap=True)[0]
        return (o[:3] + FLAT.to(o)).clamp(0, 1), (o[3:4] + 0.5).clamp(0, 1)
    n, r = maps_forward(rule["model"], albedo[None], quality - 1, rule["steps"])
    return n[0].clamp(0, 1), r[0].clamp(0, 1)


def native_grid(rules):
    """The layout size at which a material covers the same area as its photo."""
    r = rules[0]
    return r["guide"].shape[-1] * r["scale"] if r["guide"] is not None else 64


def quality_for(rules, px, grid=None):
    """How many refine steps turn a layout of `grid` cells into about `px` pixels
    (None for materials whose second rule is not a refine rule)."""
    if len(rules) < 2 or rules[1]["model"].levels == 0 or rules[1]["scale"] == 1:
        return None
    grid = grid or native_grid(rules)
    return max(1, round(torch.log2(torch.tensor(px / grid)).item()))


def lit(albedo, normal, rough, light=(-0.5, 0.6, 0.62)):
    """A plain lit preview: one slanted light, matte plus a roughness-dependent shine."""
    n = F.normalize(normal * 2 - 1, dim=0)
    l = F.normalize(torch.tensor(light), dim=0).to(n)[:, None, None]
    h = F.normalize(l + torch.tensor([0.0, 0.0, 1.0]).to(n)[:, None, None], dim=0)
    diff = (n * l).sum(0, keepdim=True).clamp(0)
    shine = (n * h).sum(0, keepdim=True).clamp(0) ** (2 + 60 * (1 - rough)) * (1 - rough) * 0.5
    return (albedo * (0.25 + 1.1 * diff) + shine).clamp(0, 1)
