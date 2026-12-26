"""Rays around lights, from a drawing."""

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

RAY_LIGHT = 0.1  # share of a lamp's light that goes into drawn rays, unless told otherwise


def read_drawing(path):
    """Read a drawing of light around a lamp, as a square array from 0 to 1.

    The lamp is at the centre. Dark on light and light on dark both work.
    """
    with Image.open(path) as picture:
        picture = picture.convert("RGBA")
        paper = Image.new("RGBA", picture.size, "white")
        grey = np.asarray(Image.alpha_composite(paper, picture).convert("L"), float) / 255
    border = np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])
    background = np.median(border)
    ink = np.abs(grey - background) / max(background, 1 - background)
    ink[ink < 0.1] = 0  # paper grain and compression noise
    if not ink.any():
        raise ValueError(f"the drawing {path} is empty")
    side = max(ink.shape)
    square = np.zeros((side, side))
    top, left = (side - ink.shape[0]) // 2, (side - ink.shape[1]) // 2
    square[top : top + ink.shape[0], left : left + ink.shape[1]] = ink
    return square


def fit_drawing(drawing, width_degrees, pixel):
    """Resize a drawing to the pixels of a photo. Returns an odd-sized square."""
    if not 0 < width_degrees <= 60:
        raise ValueError("the width of a drawing must be between 0 and 60 degrees")
    half = max(1, round(np.radians(width_degrees) / pixel / 2))
    size = 2 * half + 1
    picture = Image.fromarray(drawing.astype(np.float32))
    return np.asarray(picture.resize((size, size), Image.Resampling.BOX), float)


def ray_kernel(drawing, width_degrees, pixel):
    """Turn a drawing into a kernel. Rays fade with the square of the distance."""
    ink = fit_drawing(drawing, width_degrees, pixel)
    half = len(ink) // 2
    r = np.arange(-half, half + 1) / half
    x, y = np.meshgrid(r, r)
    kernel = ink / (x**2 + y**2 + 0.05**2)
    return kernel / kernel.sum()


def add_drawn_rays(blurred, source, drawing, width_degrees, share, pixel):
    """Move a share of the light of the sharp source into the drawn rays.

    The rays are drawn as seen without glasses, so the eye's blur is already in them.
    """
    if not 0 < share < 1:
        raise ValueError("the share of light in drawn rays must be between 0 and 1")
    kernel = ray_kernel(drawing, width_degrees, pixel).astype(source.dtype)
    half = len(kernel) // 2
    result = np.empty_like(blurred)
    for channel in range(source.shape[2]):
        padded = np.pad(source[..., channel], half, mode="symmetric")
        rays = fftconvolve(padded, kernel, mode="valid")
        result[..., channel] = (1 - share) * blurred[..., channel] + share * rays
    return result
