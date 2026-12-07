"""Pack a trained rule (and its guide, if any) into bytes, and count them.

One rule (little-endian), deliberately minimal for now:
  magic "NCA4", then u8: chn, hidden, guide_chn, guide_res, steps, bits, scale,
                         rate (percent of cells updated per step), noise (x100),
                         blur down, blur across (x10; variation-map smoothing),
                         flags (bit 0: weight matrices carry one scale per row;
                                bit 1: a maps rule that cascades through the quality levels;
                                bit 2: a refine rule whose hidden channels carry over between levels;
                                bit 3: a layout rule for a regular pattern: one more byte follows with a
                                       count, then that many (across, down) frequencies as signed bytes;
                                       the rule's guide channels after colour and levels are waves at them;
                                bit 4: such a rule also knows where the pattern's lines run: one more byte
                                       with a count, then that many (across, down, offset) triples, two signed
                                       bytes and an unsigned one (offset in 256ths of a cycle); two more guide
                                       channels per triple, after the waves: closeness to the nearest line;
                                bit 5: a rule that can draw the photo's rare spots (a knot) where it is told: one
                                       more byte with a count, then one byte per kind of spot, its radius in quarter
                                       layout cells, then one byte: in how many 256ths of a surface's photo-sized
                                       areas each kind appears; five more guide channels, last (nca.rare.spot_channels);
                                bit 6: a rule for a regular pattern that also knows where the short joints across
                                       its courses are (a brick wall's head joints): six more bytes (which line
                                       family the courses are, bricks per photo, start and step in 256ths of a
                                       brick, spread in 32nds of a layout cell, and a last byte: bit 0, it also
                                       reads a number per brick; bits 1 to 6, the share of pairs of bricks laid
                                       as one long brick, in 63rds; bit 7, that goes by course); two or three
                                       more guide channels after everything else
                                       (nca.paths.joint_channels);
                                bit 7: a rule that draws long cracks along paths laid out for it: twelve more
                                       bytes saying what the photo's paths are like (nca.paths.stored_paths); two
                                       more guide channels, last of all (nca.paths.path_channels))
  "NCA5" has one more header byte, a second set of flags (a file without any of them is written as "NCA4"):
                                bit 0: a rule for separate things packed side by side (pebbles) that is told where
                                       each one's outline is: two more bytes after all the records above (things
                                       across one photo; spread of their sizes in 100ths); three more guide
                                       channels, last of all (nca.cells.cell_channels)
                                bit 1: a rule for slabs in courses that is told where the lines between them are:
                                       six more bytes after those (courses to a photo; spread of their heights in
                                       200ths; slabs along a photo; spread of their lengths in 200ths; how far
                                       along each course starts after the one above in 254ths of a slab, 255 =
                                       anywhere; bit 0: the courses run down the photo, bits 1 to 7: the share of
                                       slabs laid as two halves, in 127ths); three more guide channels,
                                       last of all (nca.slabs.slab_channels)
                                bit 2: a rule for a few large things on a plain ground that is told where they
                                       are: six more bytes after those (things to a photo; middle radius in
                                       quarter layout cells; spread of the radii in 200ths; length over width in
                                       50ths; which way they lie in 254ths of a half turn, 255 = any way; rim
                                       wobble in 400ths); three more guide channels, last of all
                                       (nca.blobs.blob_channels)
  ("NCA3" lacks flags, meaning 0; "NCA2" also lacks the two blur bytes, meaning
   1.0 and 1.0; "NCA1" also lacks rate and noise, meaning rate 50 and noise 0)
  per weight tensor: its scale(s), then the values: one signed byte each at
    8 bits; below 8 bits, bit-packed (value + qmax, most significant bit first,
    padded to a whole byte per tensor). The scale is one float32, or with
    flag bit 0 and a weight matrix, one float16 per output row: a few bits per
    weight are then not wasted on rows whose values are all small (the colour
    outputs of a refine rule are about a tenth the size of the others).
  guide: guide_res * guide_res * 3 bytes of RGB, only if a guide is stored
`scale` is how many output pixels one guide pixel covers (0 for unguided rules).

A one-pass decoder (nca/decoder.py), if the material has one, is one more record at the very end:
  magic "NCD1", then u8: chn, hidden, scale, noise channels, hidden layers, kind (0 = per pixel, 1 = per cell),
                         level (how many doublings the refine rule does before the decoder takes over)
  per layer, in order: the weights (one float32 scale, then one signed byte each), then the biases the same way
It replaces the refine rule's last doubling(s) when a texture is asked for at exactly level + log2(scale) doublings.
"NCD2" is the same with one more header byte, bits per weight (below 8), and its tensors stored as a rule's are below
8 bits: bit-packed, a weight matrix with one float16 scale per output row, a bias vector with one float32 scale.
A one-pass decoder for the maps rule's last level (nca.decoder.MapsDecoder) is a record of the same shape:
  magic "NCM1", then u8: the maps rule's channels, hidden, hidden layers, level (the number of doublings of the
                         texture it is for), then the layers as above ("NCM2": one more header byte, bits, as "NCD2")

A material file is one or more rules back to back. With two, the first is the
layout rule (grows the large features on a small grid) and the second is the
detail rule (reads that grid as its guide). Everything needed to rebuild the
texture is in the file, so its length is the honest size of the material.
"""
import struct
import zlib

import numpy as np
import torch

MAGIC = b"NCA4"


def _tensors(model):
    return [p for _, p in sorted(model.named_parameters())]


def _levels(bits):
    return 2 ** (bits - 1) - 1


def _scale(p, bits, rows):
    """Step size per tensor, or per output row of a weight matrix, as it is stored."""
    if rows and p.dim() > 1:
        m = p.detach().abs().amax(dim=tuple(range(1, p.dim())), keepdim=True)
        s = (m.clamp_min(1e-12) / _levels(bits)).cpu().numpy().astype(np.float16).astype(np.float32)
        return torch.from_numpy(np.maximum(s, 1e-7)).to(p.device)
    return p.detach().abs().max().clamp_min(1e-12) / _levels(bits)


def quantized(p, bits, rows=False):
    """The values a tensor will have after being stored at `bits` bits."""
    qmax, scale = _levels(bits), _scale(p, bits, rows)
    return torch.clamp(torch.round(p.detach() / scale), -qmax, qmax) * scale


class as_stored:
    """Run a block with the model's weights replaced by their stored values, then
    put the full-precision weights back. Used during training so the rule learns
    with the weights it will really have; gradients computed inside are applied
    to the full-precision weights afterwards (the straight-through trick)."""

    def __init__(self, model, bits, rows=False):
        self.params, self.bits, self.rows = list(model.parameters()), bits, rows

    def __enter__(self):
        with torch.no_grad():
            self.saved = [p.detach().clone() for p in self.params]
            for p in self.params:
                p.copy_(quantized(p, self.bits, self.rows))

    def __exit__(self, *a):
        with torch.no_grad():
            for p, s in zip(self.params, self.saved):
                p.copy_(s)


def pack(model, guide=None, steps=0, bits=8, scale=0, rows=False):
    cells, slabs, blobs = getattr(model, "cells", None), getattr(model, "slabs", None), getattr(model, "blobs", None)
    out = bytearray(b"NCA5" if cells or slabs or blobs else MAGIC)   # "NCA5": one more header byte of flags, written only when one is set
    gres = 0 if guide is None else guide.shape[-1]
    out += struct.pack("<12B", model.chn, model.hidden, model.guide_chn, gres, steps, bits, scale,
                       round(model.rate * 100), round(model.noise * 100),
                       round(model.blur[0] * 10), round(model.blur[1] * 10),
                       int(rows) | 2 * int(getattr(model, "cascade", False)) | 4 * int(getattr(model, "carry", False))
                       | 8 * int(bool(getattr(model, "beat", None))) | 16 * int(bool(getattr(model, "lines", None)))
                       | 32 * int(bool(getattr(model, "spots", None))) | 64 * int(bool(getattr(model, "joints", None)))
                       | 128 * int(bool(getattr(model, "paths", None))))
    if cells or slabs or blobs:
        # second flags byte. bit 0: a rule told where the outlines of packed things are; two bytes follow the other
        # records. bit 1: a rule told where the lines between slabs are; six bytes follow those. bit 2: a rule told
        # where a few large things on a plain ground are; six bytes follow those
        out += struct.pack("<B", int(bool(cells)) | 2 * int(bool(slabs)) | 4 * int(bool(blobs)))
    if getattr(model, "beat", None):
        out += struct.pack(f"<B{2 * len(model.beat)}b", len(model.beat), *[v for f in model.beat for v in f])
    if getattr(model, "lines", None):
        out += struct.pack("<B", len(model.lines)) + b"".join(struct.pack("<bbB", *l) for l in model.lines)
    if getattr(model, "spots", None):
        out += struct.pack(f"<{2 + len(model.spots)}B", len(model.spots), *[round(4 * r) for r in model.spots], model.spot_share)
    if getattr(model, "joints", None):
        out += struct.pack("<6B", *model.joints)
    if getattr(model, "paths", None):
        out += struct.pack("<12B", *model.paths)
    if cells:
        out += struct.pack("<2B", *cells)
    if slabs:
        out += struct.pack("<6B", *slabs)
    if blobs:
        out += struct.pack("<6B", *blobs)
    qmax = _levels(bits)
    for p in _tensors(model):
        s = _scale(p, bits, rows).cpu().numpy().astype(np.float32)
        a = p.detach().cpu().numpy()
        q = np.clip(np.round(a / s), -qmax, qmax).astype(np.int64).ravel()
        out += s.astype(np.float16).tobytes() if s.ndim else struct.pack("<f", float(s))
        if bits == 8:
            out += q.astype(np.int8).tobytes()
        else:
            u = (q + qmax).astype(np.uint16)
            bitrows = ((u[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
            out += np.packbits(bitrows.ravel()).tobytes()
    if guide is not None:
        g = (guide.detach().clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        out += g.tobytes()
    return bytes(out)


def _pack_layers(net, bits):
    """A decoder's layers as bytes: weights then biases, layer by layer. At 8 bits one float32 scale and one signed
    byte a value; below, as a rule's tensors are (one float16 scale per output row of a weight matrix, bit-packed)."""
    out, qmax = bytearray(), _levels(bits)
    for m in net:
        if isinstance(m, torch.nn.Conv2d):
            for t in (m.weight, m.bias):
                s = _scale(t, bits, bits < 8).cpu().numpy().astype(np.float32)
                q = np.clip(np.round(t.detach().cpu().numpy() / s), -qmax, qmax).astype(np.int64).ravel()
                out += s.astype(np.float16).tobytes() if s.ndim else struct.pack("<f", float(s))
                if bits == 8:
                    out += q.astype(np.int8).tobytes()
                else:
                    u = (q + qmax).astype(np.uint16)
                    out += np.packbits(((u[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8).ravel()).tobytes()
    return bytes(out)


def _read_layers(net, blob, off, bits):
    qmax = _levels(bits)
    for m in net:
        if isinstance(m, torch.nn.Conv2d):
            for t in (m.weight, m.bias):
                n = t.numel()
                if bits < 8 and t.dim() > 1:
                    s = np.frombuffer(blob[off : off + 2 * t.shape[0]], dtype=np.float16).astype(np.float32).reshape(-1, *[1] * (t.dim() - 1))
                    off += 2 * t.shape[0]
                else:
                    s = np.float32(struct.unpack("<f", blob[off : off + 4])[0])
                    off += 4
                if bits == 8:
                    q = np.frombuffer(blob[off : off + n], dtype=np.int8).astype(np.float32)
                    off += n
                else:
                    k = (n * bits + 7) // 8
                    packed = np.unpackbits(np.frombuffer(blob[off : off + k], dtype=np.uint8))[: n * bits].reshape(-1, bits)
                    q = (packed * (1 << np.arange(bits - 1, -1, -1))).sum(1).astype(np.float32) - qmax
                    off += k
                t.data.copy_(torch.from_numpy(q.reshape(t.shape) * s))
    return off


def stored_decoder(dec, bits):
    """Set a decoder's weights to the values they will have in the file at `bits` bits (in place); returns it."""
    with torch.no_grad():
        for m in dec.net:
            if isinstance(m, torch.nn.Conv2d):
                for t in (m.weight, m.bias):
                    t.copy_(quantized(t, bits, bits < 8))
    return dec


def pack_decoder(dec, level, bits=8):
    """A trained nca.decoder.Decoder as bytes; `level`: the refine doublings done before it."""
    layers = sum(isinstance(m, torch.nn.Conv2d) for m in dec.net) - 1
    head = struct.pack("<7B", dec.chn, dec.hidden, dec.scale, dec.noise, layers, int(dec.kind == "cell"), level)
    return (b"NCD1" + head if bits == 8 else b"NCD2" + head + struct.pack("<B", bits)) + _pack_layers(dec.net, bits)


def pack_maps_decoder(dec, level, bits=8):
    """A trained nca.decoder.MapsDecoder as bytes; `level`: the doublings of the texture it finishes the maps of."""
    head = struct.pack("<4B", dec.chn, dec.hidden, sum(isinstance(m, torch.nn.Conv2d) for m in dec.net) - 1, level)
    return (b"NCM1" + head if bits == 8 else b"NCM2" + head + struct.pack("<B", bits)) + _pack_layers(dec.net, bits)


def _unpack_maps_decoder(blob, off, device):
    from .decoder import MapsDecoder

    chn, hidden, layers, level = struct.unpack("<4B", blob[off + 4 : off + 8])
    bits = blob[off + 8] if blob[off + 3 : off + 4] == b"2" else 8
    dec = MapsDecoder(chn, hidden, layers)
    off = _read_layers(dec.net, blob, off + (9 if bits != 8 else 8), bits)
    return {"maps_decoder": dec.to(device).eval(), "level": level, "scale": 0, "model": None, "guide": None, "steps": 0, "bits": bits}, off


def _unpack_decoder(blob, off, device):
    from .decoder import Decoder

    chn, hidden, scale, noise, layers, kind, level = struct.unpack("<7B", blob[off + 4 : off + 11])
    bits = blob[off + 11] if blob[off + 3 : off + 4] == b"2" else 8
    dec = Decoder(chn, hidden, scale, noise, layers, "cell" if kind else "pixel")
    off = _read_layers(dec.net, blob, off + (12 if bits != 8 else 11), bits)
    return {"decoder": dec.to(device).eval(), "level": level, "scale": 0, "model": None, "guide": None, "steps": 0, "bits": bits}, off


def unpack(blob, off=0, device="cpu"):
    """Read one rule (or a one-pass decoder's record) starting at `off`. Returns (dict, next offset)."""
    from .model import NCA

    if blob[off : off + 4] in (b"NCD1", b"NCD2"):
        return _unpack_decoder(blob, off, device)
    if blob[off : off + 4] in (b"NCM1", b"NCM2"):
        return _unpack_maps_decoder(blob, off, device)

    n_head = {b"NCA1": 7, b"NCA2": 9, b"NCA3": 11, b"NCA4": 12, b"NCA5": 13}[blob[off : off + 4]]
    head = struct.unpack(f"<{n_head}B", blob[off + 4 : off + 4 + n_head])
    head = head + (50, 0, 10, 10, 0, 0)[n_head - 7 :]
    chn, hidden, gchn, gres, steps, bits, scale, rate, noise, blur_y, blur_x, flags, flags2 = head
    rows = flags & 1
    model = NCA(chn, hidden, gchn, rate / 100, noise / 100)
    model.blur, model.cascade, model.carry = (blur_y / 10, blur_x / 10), bool(flags & 2), bool(flags & 4)
    off, qmax = off + 4 + n_head, _levels(bits)
    if flags & 8:
        k = blob[off]
        v = struct.unpack(f"<{2 * k}b", blob[off + 1 : off + 1 + 2 * k])
        model.beat, off = [(v[2 * i], v[2 * i + 1]) for i in range(k)], off + 1 + 2 * k
    if flags & 16:
        k = blob[off]
        model.lines, off = [struct.unpack("<bbB", blob[off + 1 + 3 * i : off + 4 + 3 * i]) for i in range(k)], off + 1 + 3 * k
    if flags & 32:
        k = blob[off]
        model.spots, model.spot_share, model.rare, off = [b / 4 for b in blob[off + 1 : off + 1 + k]], blob[off + 1 + k], 5, off + 2 + k
    if flags & 64:
        model.joints, model.rare, off = tuple(blob[off : off + 6]), model.rare + 2 + (blob[off + 5] & 1), off + 6
    if flags & 128:
        model.paths, model.rare, off = tuple(blob[off : off + 12]), model.rare + 2, off + 12
    if flags2 & 1:
        model.cells, model.rare, off = tuple(blob[off : off + 2]), model.rare + 3, off + 2
    if flags2 & 2:
        model.slabs, model.rare, off = tuple(blob[off : off + 6]), model.rare + 3, off + 6
    if flags2 & 4:
        model.blobs, model.rare, off = tuple(blob[off : off + 6]), model.rare + 3, off + 6
    for p in _tensors(model):
        if rows and p.dim() > 1:
            sc = np.frombuffer(blob[off : off + 2 * p.shape[0]], dtype=np.float16).astype(np.float32)
            sc = np.repeat(sc, p.numel() // p.shape[0])
            off += 2 * p.shape[0]
        else:
            (sc,) = struct.unpack("<f", blob[off : off + 4])
            off += 4
        if bits == 8:
            n = p.numel()
            q = np.frombuffer(blob[off : off + n], dtype=np.int8).astype(np.float32)
        else:
            n = (p.numel() * bits + 7) // 8
            packed = np.unpackbits(np.frombuffer(blob[off : off + n], dtype=np.uint8))[: p.numel() * bits].reshape(-1, bits)
            q = (packed * (1 << np.arange(bits - 1, -1, -1))).sum(1).astype(np.float32) - qmax
        off += n
        p.data.copy_(torch.from_numpy(q * sc).reshape(p.shape))
    guide = None
    if gres:
        g = np.frombuffer(blob[off : off + gres * gres * 3], dtype=np.uint8)
        guide = torch.from_numpy(g.astype(np.float32) / 255).reshape(3, gres, gres)
        off += gres * gres * 3
    rule = {"model": model.to(device).eval(), "guide": guide, "steps": steps, "scale": scale}
    return rule, off


def unpack_all(blob, device="cpu"):
    rules, off = [], 0
    while off < len(blob):
        rule, off = unpack(blob, off, device)
        if "decoder" in rule:  # not a rule of its own: it belongs to the refine rule, whose last doubling(s) it can replace
            rules[1]["decoder"] = rule
        elif "maps_decoder" in rule:  # ... and this one to the maps rule
            next(r for r in rules[1:] if r["scale"] == 1)["decoder"] = rule
        else:
            rules.append(rule)
    return rules


def sizes(blob):
    return {"bytes": len(blob), "bytes_zlib": len(zlib.compress(blob, 9))}
