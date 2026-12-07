"""Checks that need no training and no photos: every material file in materials/ reads, a few of them grow, and
the layouts worked out by formula (joints, slabs, things) behave as the decoders rely on.

    python tests/test_materials.py          (a minute or so on a CPU; also runs under pytest)
"""
import glob
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from nca import export
from nca.blobs import blob_channels
from nca.paths import joint_channels
from nca.render import grow_maps, grow_material
from nca.slabs import slab_channels

FILES = sorted(glob.glob("materials/*.nca"))


def test_every_file_reads():
    assert len(FILES) >= 30
    for f in FILES:
        blob = open(f, "rb").read()
        rules = export.unpack_all(blob)
        assert rules and all(r["model"] is not None for r in rules), f
        assert 2_000 < len(blob) < 40_000, (f, len(blob))        # a material is a few kilobytes, never an image


def test_a_few_grow():
    for name in ("gravel", "brick", "marble_slabs", "aspen_bark"):
        rules = export.unpack_all(open(f"materials/{name}.nca", "rb").read())
        with torch.no_grad():
            img = grow_material(rules, seed=1, quality=1)[0]
            img = (img[0] if img.dim() == 4 else img)[:3]
            maps = grow_maps(rules, img.clamp(0, 1), 1, seed=1)
        assert img.shape == (3, 128, 128) and torch.isfinite(img).all(), name
        assert 0.02 < float(img.clamp(0, 1).std()), name            # not one flat colour
        assert maps is not None and maps[0].shape == (3, 128, 128) and maps[1].shape == (1, 128, 128), name


def test_growing_is_repeatable():
    rules = export.unpack_all(open("materials/gravel.nca", "rb").read())
    with torch.no_grad():
        a, b, c = (grow_material(rules, seed=s, quality=1)[0] for s in (3, 3, 4))
    assert torch.equal(a, b) and not torch.equal(a, c)


def _same_round(make, period=64):
    """A layout that repeats after one photo is the same a photo further on, down and across."""
    here = make((0, 0))
    assert here.min() >= 0 and here.max() <= 1
    for at in ((period, 0), (0, period), (-period, period)):
        assert torch.allclose(here, make(at), atol=1e-5), at
    return here


def test_slabs_by_formula():
    for record in ((4, 29, 3, 26, 255, 0), (20, 11, 7, 15, 255, 122), (6, 7, 3, 0, 127, 1)):   # marble, pale brick with halves, slabs running down
        out = _same_round(lambda at: slab_channels(record, 64, 64, 1, at, salt=7, wrap=1))
        assert out.shape == (3, 64, 64) and out[0].max() > 0.9      # some cell is on a line
    whole = slab_channels((20, 11, 7, 15, 255, 0), 256, 64, 4, salt=7, wrap=1)[1]
    halves = slab_channels((20, 11, 7, 15, 255, 122), 256, 64, 4, salt=7, wrap=1)[1]
    assert (halves > 0).sum() > 1.05 * (whole > 0).sum()            # laying slabs as two halves adds joints (course lines are most of the count)
    down = slab_channels((6, 7, 3, 0, 127, 1), 64, 64, 1, salt=7, wrap=1)
    across = slab_channels((6, 7, 3, 0, 127, 0), 64, 64, 1, salt=7, wrap=1)
    assert torch.allclose(down, across.transpose(1, 2))             # the same wall, turned


def test_joints_by_formula():
    plain = (14, 0, 5, 0.3, 0.5, 0.2)
    out = _same_round(lambda at: joint_channels(plain, 64, 64, 1, at, salt=3, wrap=1, shades=1))
    assert out.shape == (3, 64, 64)
    every = joint_channels(plain, 256, 64, 4, salt=3, wrap=1)[1]
    some = joint_channels(plain, 256, 64, 4, salt=3, wrap=1, long=0.5)[1]
    courses = joint_channels(plain, 256, 64, 4, salt=3, wrap=1, long=0.5, by_course=True)[1]
    assert (some > 0).sum() < 0.9 * (every > 0).sum()               # long bricks: joints left out
    assert (courses > 0).sum() < 0.9 * (every > 0).sum()
    old = joint_channels((16, 0, 11, 0.67, 0.53, 0.56), 128, 64, 2, salt=3, wrap=1, shades=1, long=0.0)
    assert torch.equal(old, joint_channels((16, 0, 11, 0.67, 0.53, 0.56), 128, 64, 2, salt=3, wrap=1, shades=1))   # a file from before: unchanged


def test_things_by_formula():
    record = (17, 9, 96, 90, 250, 65)                               # the aspen's scars
    out = _same_round(lambda at: blob_channels(record, 64, 64, 1, at, salt=5, wrap=1))
    assert out.shape == (3, 64, 64)
    big = blob_channels(record, 512, 64, 8, salt=5, wrap=1)
    inside = big[2] > 0
    assert 0.03 < float(inside.float().mean()) < 0.4                # things cover some of the surface, not most
    assert float((big[:2][:, ~inside] - 0.5).abs().max()) < 0.5 and float((big[:2] - 0.5).abs()[:, inside].mean()) > 0.02   # they know where in a thing they are


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
