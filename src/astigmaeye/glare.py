"""Light scattered inside the eye, by the CIE glare functions (Vos and van den Berg 1999)."""

import numpy as np
from scipy.signal import fftconvolve

from .optics import WAVELENGTHS


def scatter_psf(angle, age, pigment):
    """Scattered light per steradian at an angle in degrees from a source.

    pigment: 0 for very dark eyes, 0.5 for brown and 1 for blue-green.
    """
    wide = 1 + (angle / 0.1) ** 2
    ageing = 1 + 1.6 * (age / 70) ** 4
    body = 400 / wide + 3e-8 * angle**2
    colour = 1300 / wide**1.5 + 0.8 / wide**0.5
    return ageing * (body + pigment * colour) + 2.5e-3 * pigment


def total_psf(angle, age, pigment):
    """The CIE's whole spread function: the scatter and an average eye's own blur."""
    core = 9.2e6 / (1 + (angle / 0.0046) ** 2) ** 1.5 + 1.5e5 / (1 + (angle / 0.045) ** 2) ** 1.5
    return (1 - 0.08 * (age / 70) ** 4) * core + scatter_psf(angle, age, pigment)


def add_glare(image, pixel, age, pigment, source=None, needles=None):
    """Spread scattered light over a linear-light image.

    source: the scene before the eye blurred it, if that is not the image itself. Needles
    do not get wider when the eye is out of focus, so the glow is made from this.
    needles: a pattern from needles.py that breaks up the smooth glow.

    Light from outside the photo is unknown. Each pixel is taken to receive as much from
    there as it loses to there.
    """
    source = image if source is None else source
    rows, columns = image.shape[:2]
    half = max(rows, columns) - 1
    y, x = np.ogrid[-half : half + 1, -half : half + 1]
    angle = np.degrees(np.arctan(np.hypot(x, y) * pixel))
    glow = scatter_psf(angle, age, pigment) * pixel**2
    # Only the part of the kernel that can reach from one side of the photo to the other.
    part = np.s_[half - rows + 1 : half + rows, half - columns + 1 : half + columns]
    result = np.empty_like(image)
    for channel, wavelength in enumerate(WAVELENGTHS):
        kernel = glow[part]
        if needles is not None:
            kernel = (glow * needles(pixel, wavelength, half))[part]
        kernel = kernel.astype(image.dtype)
        if channel == 0 or needles is not None:
            lost = fftconvolve(np.ones((rows, columns), image.dtype), kernel, mode="same")
        received = fftconvolve(source[..., channel], kernel, mode="same")
        result[..., channel] = image[..., channel] * (1 - lost) + received
    return result.clip(0)
