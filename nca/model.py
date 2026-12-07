"""The cellular automaton: one small update rule shared by every pixel.

Each cell holds `chn` numbers (the first three are RGB). Every step, a cell
looks at its 3x3 neighbourhood through four fixed filters, feeds what it sees
to a tiny network, and adds the result to its own state. The grid wraps at the
edges, so whatever grows on it tiles seamlessly.

An optional *guide* (a few extra read-only channels, e.g. a blurry low-res
copy of the texture) can be shown to every cell. The rule then learns to add
detail that agrees with the guide instead of inventing its own layout.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_IDENT = torch.tensor([[0.0, 0, 0], [0, 1, 0], [0, 0, 0]])
_SOBEL = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8.0
_LAP = torch.tensor([[1.0, 2, 1], [2, -12, 2], [1, 2, 1]]) / 16.0
FILTERS = torch.stack([_IDENT, _SOBEL, _SOBEL.T, _LAP])  # (4, 3, 3)


def perceive(x):
    """Apply the four fixed filters to every channel, wrapping at the edges."""
    b, c, h, w = x.shape
    y = F.pad(x.reshape(b * c, 1, h, w), (1, 1, 1, 1), mode="circular")
    y = F.conv2d(y, FILTERS.to(x)[:, None])
    return y.reshape(b, c * 4, h, w)


class NCA(nn.Module):
    """`hidden > 0`: perception -> ReLU layer -> update (the 2021 texture NCA).
    `hidden == 0`: the muNCA form, one linear map of [p, |p|] and nothing else.
    """

    def __init__(self, chn=12, hidden=96, guide_chn=0, rate=0.5, noise=0.0):
        super().__init__()
        self.chn, self.hidden, self.guide_chn = chn, hidden, guide_chn
        # rate: chance that a cell updates on a given step (1.0 = all cells, every step)
        # noise: random values the hidden channels start from (0 = start blank)
        self.rate, self.noise = rate, noise
        # blur: (down, across) smoothing of the random variation map a guided layout rule follows
        self.blur = (1.0, 1.0)
        # cascade: a maps rule that works its way up through the quality levels (see nca.render)
        self.cascade = False
        # carry: a refine rule whose hidden channels continue from one quality level to the next
        self.carry = False
        # beat: a rule for a regular pattern also reads waves at these (across, down) frequencies,
        # whole cycles per picture (see nca.data.find_beat); its last 2 * len(beat) guide channels.
        # period: how many layout cells one picture is (set from the layout rule when a material is grown)
        self.beat, self.period = [], 64
        # lines: where the pattern's lines run, as (across, down, offset in 256ths) per family (nca.data.find_lines);
        # the rule reads how close each cell is to the nearest line, two channels per family, after the waves
        self.lines = []
        # rare: how many of the last guide channels describe rare spots (an experiment, see nca.rare.spot_channels)
        self.rare = 0
        # spots: the radius (in layout cells) of each kind of rare spot the rule can draw; stored in the file
        self.spots = []
        # spot_share: how often each kind appears, in 256ths of the photo-sized areas of a surface. The photo shows
        # one of each; one of each in every area reads as a pattern of dots over a wide surface, so by default half.
        self.spot_share = 128
        # joints: the short joints across the courses of a regular pattern (a brick wall's head joints), as whole
        # numbers: (which of `lines` the courses are, bricks per photo, where the first course starts and how much
        # further each next one starts, both in 256ths of a brick, how far a joint may be off its place in 32nds
        # of a layout cell, and a last number whose bit 0 says that the rule also reads a number per brick, bits 1 to 6
        # the share of pairs of bricks laid as one long brick in 63rds, bit 7 that this goes by course). The rule reads how close each cell is to
        # the nearest one, two channels, and then that number if it has one; last of all.
        self.joints = None
        # paths: a rule that draws long cracks along paths laid out for it: the twelve whole numbers that say what
        # the photo's paths are like (nca.paths.stored_paths). It reads how close each cell is to the nearest path:
        # two channels, after any others.
        self.paths = None
        # cells: a rule for a surface of separate things packed side by side (pebbles) that is told where each one's
        # outline is: (things across one photo, spread of their sizes in 100ths), from which a decoder lays the
        # outlines out (nca.cells.cell_channels). The rule reads how close each cell is to the nearest outline, two
        # channels, and a number for the thing it is in; last of all.
        self.cells = None
        # slabs: a rule for slabs or bricks whose courses the pattern finder cannot read as a beat (uneven heights, or
        # lines that drift), told where the course lines and the joints across the courses are: (courses to a photo,
        # spread of their heights in 200ths, slabs along a photo, spread of their lengths in 200ths, how far along
        # each course starts after the one above in 254ths of a slab or 255 for anywhere, and a last byte whose
        # bit 0 says that the courses run down the photo and whose bits 1 to 7 give the share of slabs laid as two
        # halves in 127ths), from which a decoder lays the lines out (nca.slabs.slab_channels). The rule reads how close
        # each cell is to the nearest line, two channels, and a number for the slab it is in; last of all.
        self.slabs = None
        # blobs: a rule for a surface with a few large things on a plain ground (scars on aspen bark) that is told
        # where each cell lies within the nearest one: (things to a photo, middle radius in quarter layout
        # cells, spread of the radii in 200ths, length over width in 50ths, which way they lie in 254ths of a half
        # turn or 255 for any way, rim wobble in 400ths), from which a decoder lays things out
        # (nca.blobs.blob_channels). The rule reads how far along and how far across the nearest thing each cell
        # lies, two channels (0.5 at its middle and away from all of them), and 0 on the ground or 0.5..1 inside a
        # thing; last of all. (Until 2026-12-07 the first two were closeness to the rim; no file of that kind is kept.)
        self.blobs = None
        n_in = chn * 4 + guide_chn
        if hidden > 0:
            self.w1 = nn.Conv2d(n_in, hidden, 1)
            self.w2 = nn.Conv2d(hidden, chn, 1, bias=False)
            nn.init.zeros_(self.w2.weight)
        else:
            self.w = nn.Conv2d(n_in * 2, chn, 1)
            nn.init.normal_(self.w.weight, std=1e-3)

    @property
    def levels(self):
        """How many quality levels a refine or maps rule has an input for (0 for a layout rule)."""
        return max(0, self.guide_chn - 3 - 2 * len(self.beat) - 2 * len(self.lines) - self.rare)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, guide=None, update_rate=None):
        update_rate = self.rate if update_rate is None else update_rate
        y = perceive(x)
        if self.guide_chn:
            y = torch.cat([y, guide], 1)
        if self.hidden > 0:
            dx = self.w2(F.relu(self.w1(y)))
        else:
            dx = self.w(torch.cat([y, y.abs()], 1))
        if update_rate < 1.0:
            b, _, h, w = x.shape
            dx = dx * (torch.rand(b, 1, h, w, device=x.device) < update_rate)
        return x + dx

    def seed(self, n, size, guide=None, device="cpu"):
        """Starting grid. With a guide, RGB starts as the guide itself."""
        h, w = (size, size) if isinstance(size, int) else size
        x = torch.zeros(n, self.chn, h, w, device=device)
        if self.noise:
            x += self.noise * (torch.rand(x.shape, device=device) - 0.5)
        if guide is not None:
            x[:, :3] = guide[:, :3] - 0.5
        return x


def to_rgb(x):
    return x[:, :3] + 0.5


def load_weights(model, path, device="cpu"):
    """Start a rule from another rule's trained weights. If the other rule was
    trained for a different number of quality levels, its extra level inputs
    are dropped (or the missing ones start at zero); levels count up from the
    coarsest, so the ones both rules have mean the same thing."""
    sd = torch.load(path, map_location=device)
    w, n = sd["w1.weight"], model.w1.weight.shape[1]
    if w.shape[1] != n:
        fitted = torch.zeros(w.shape[0], n, 1, 1, device=w.device)
        k = min(n, w.shape[1])
        fitted[:, :k] = w[:, :k]
        sd["w1.weight"] = fitted
    model.load_state_dict(sd)
