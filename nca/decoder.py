"""A one-pass decoder: from a coarse grown grid straight to pixels (an experiment in decode speed).

A refine rule doubles the resolution by running some twenty steps on the finer grid, and three quarters of all
the work of a 1,024-pixel texture is its last doubling. Here the rule is stopped one or two levels early and a
small network that looks at each output pixel once does the rest (after Pajouheshgar et al. 2025, "Neural
Cellular Automata: From Cells to Pixels"): for a pixel it reads the grown grid's whole state (colour and hidden
channels) smoothly enlarged to that pixel, where the pixel sits inside its coarse cell, and a little noise, and
gives the colour. A smooth field put through a threshold has a sharp edge wherever the threshold is crossed, so
the hidden channels can carry edges finer than the cells they are stored in.
"""
import math

import torch
import torch.nn.functional as F


class Decoder(torch.nn.Module):
    """kind "pixel": every output pixel on its own, from the grid enlarged smoothly to it (the description above).
    kind "cell": every coarse cell at once: the cell and its eight neighbours as they are (so the network sees
    which way an edge runs through the cell), a little noise per cell, and out come all scale x scale pixels of
    the cell together. Added 2026-12-04 after "pixel" drew swirls of contour lines at four pixels to a cell: a
    pixel that sees only a smooth field can do no more than put thresholds through it."""

    def __init__(self, chn=12, hidden=48, scale=4, noise=4, layers=2, kind="pixel"):
        super().__init__()
        self.chn, self.hidden, self.scale, self.noise, self.kind = chn, hidden, scale, noise, kind
        if kind == "cell":
            net = [torch.nn.Conv2d(chn + noise, hidden, 3), torch.nn.ReLU()]
            for _ in range(layers - 1):
                net += [torch.nn.Conv2d(hidden, hidden, 1), torch.nn.ReLU()]
            self.net = torch.nn.Sequential(*net, torch.nn.Conv2d(hidden, 3 * scale * scale, 1))
        else:
            n_in, net = chn + 6 + noise, []
            for i in range(layers):
                net += [torch.nn.Conv2d(n_in if i == 0 else hidden, hidden, 1), torch.nn.ReLU()]
            self.net = torch.nn.Sequential(*net, torch.nn.Conv2d(hidden, 3, 1))
        torch.nn.init.zeros_(self.net[-1].weight)  # starts as the smooth enlargement of the grid's colour
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, state, wrap=True, seed=None):
        """state: (b, chn, n, n), a rule's state (colour less a half in the first three channels).
        Returns (b, 3, n * scale, n * scale) in 0..1 (not clamped). wrap: the grid repeats."""
        s, (b, _, h, w) = self.scale, state.shape
        x = F.pad(state, (1, 1, 1, 1), mode="circular" if wrap else "replicate")
        up = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)[..., s:-s, s:-s]
        gen = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
        if self.kind == "cell":
            grain = torch.rand(b, self.noise, h + 2, w + 2, generator=gen).to(state.device) - 0.5
            return up[:, :3] + 0.5 + F.pixel_shuffle(self.net(torch.cat([x, grain], 1)), s)
        pos = (torch.arange(h * s, device=state.device) + 0.5) / s % 1  # where a pixel sits in its coarse cell, 0..1
        v, u = torch.meshgrid(pos, pos, indexing="ij")
        where = torch.stack([torch.sin(2 * math.pi * u), torch.cos(2 * math.pi * u), torch.sin(2 * math.pi * v),
                             torch.cos(2 * math.pi * v), u - 0.5, v - 0.5])[None].expand(b, -1, -1, -1)
        grain = torch.rand(b, self.noise, h * s, w * s, generator=gen).to(state.device) - 0.5
        return up[:, :3] + 0.5 + self.net(torch.cat([up, where, grain], 1))

    def cost(self):
        """Multiply-adds per output pixel."""
        n = sum(m.weight.numel() for m in self.net if isinstance(m, torch.nn.Conv2d))
        return n / (self.scale * self.scale) if self.kind == "cell" else n


class MapsDecoder(torch.nn.Module):
    """The same idea for the maps rule (normal and roughness), whose last level became the largest single cost once
    the colour's last level was done in one pass: the maps rule is stopped one level early, and for every output
    pixel a small network reads the maps rule's state smoothly enlarged to it (the relief of everything larger than
    a few pixels), the finished colour at the pixel and its eight neighbours (fine relief shows as fine shading),
    and where the pixel sits in its coarse cell, and gives the correction to the enlarged normal and roughness."""

    def __init__(self, chn=8, hidden=48, layers=2):
        super().__init__()
        self.chn, self.hidden, self.scale = chn, hidden, 2
        n_in, net = chn + 27 + 6, []
        for i in range(layers):
            net += [torch.nn.Conv2d(n_in if i == 0 else hidden, hidden, 1), torch.nn.ReLU()]
        self.net = torch.nn.Sequential(*net, torch.nn.Conv2d(hidden, 4, 1))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, state, colour, wrap=True):
        """state: (b, chn, n, n), the maps rule's state one level down; colour: (b, 3, 2n, 2n) in 0..1.
        Returns the state's first four channels at 2n (normal less its flat value, roughness less a half), corrected."""
        mode = "circular" if wrap else "replicate"
        up = F.interpolate(F.pad(state, (1, 1, 1, 1), mode=mode), scale_factor=2, mode="bilinear", align_corners=False)[..., 2:-2, 2:-2]
        b, _, h, w = up.shape
        near = F.unfold(F.pad(colour - 0.5, (1, 1, 1, 1), mode=mode), 3).reshape(b, 27, h, w)  # channel, then row, then column
        pos = (torch.arange(h, device=state.device) + 0.5) / 2 % 1
        v, u = torch.meshgrid(pos, pos, indexing="ij")
        where = torch.stack([torch.sin(2 * math.pi * u), torch.cos(2 * math.pi * u), torch.sin(2 * math.pi * v),
                             torch.cos(2 * math.pi * v), u - 0.5, v - 0.5])[None].expand(b, -1, -1, -1)
        return up[:, :4] + self.net(torch.cat([up, near, where], 1))

    def cost(self):
        return sum(m.weight.numel() for m in self.net if isinstance(m, torch.nn.Conv2d))
