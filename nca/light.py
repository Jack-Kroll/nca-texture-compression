"""A photo taken in hard light: how wide its range of light is, and a blunt way of narrowing it.

AN EXPERIMENT (2026-12-07). A scan is lit evenly: what is dark in it is dark material. In a photograph taken in
low sun every stone has a lit face and a black shadow beside it, and the rules learn the shadows as part of the
surface (a gravel photograph, 2026-12-05). Nothing here knows which dark pixel is a shadow. What
can be measured is the range of light in the photo, and scans give a bar for it: between the darkest and the
lightest twentieth, the 39 scans tried span a factor of 19 at most (most under 5); the gravel photograph spans
104. `soften` narrows a photo's range to that bar, around its middle brightness, keeping every pixel's colour.
"""
import numpy as np
from PIL import Image

MOST = 20.0   # the widest range of light a scan has, about
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def light_range(image):
    """How many times lighter the photo's 95th percentile is than its 5th, in linear light (its centre square)."""
    from .data import open_square

    a = (np.asarray(open_square(image).convert("RGB").resize((256, 256), Image.LANCZOS), np.float32) / 255) ** 2.2
    lo, hi = np.percentile(a @ LUMA, [5, 95])
    return float(hi / max(lo, 1e-4))


def soften(image, out, most=MOST):
    """Save `image` as `out` with its range of light narrowed to `most`: every pixel's brightness is moved towards
    the photo's middle brightness by one power (in linear light), and its colour kept. Returns (range before,
    the power; 1.0 = nothing was done and nothing was saved)."""
    rng = light_range(image)
    if rng <= most:
        return rng, 1.0
    power = float(np.log(most) / np.log(rng))
    a = (np.asarray(Image.open(image).convert("RGB"), np.float32) / 255) ** 2.2
    L = a @ LUMA + 1e-4
    mid = float(np.median(L))
    new = a * ((mid * (L / mid) ** power) / L)[..., None]
    Image.fromarray(((new.clip(0, 1) ** (1 / 2.2)) * 255 + 0.5).astype(np.uint8)).save(out)
    return rng, power
