"""Rays around lights, from a drawing."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter1d,
    map_coordinates,
    maximum_filter,
    maximum_filter1d,
)

from .image import convolve

LARGEST = 1000  # pixels; larger drawings are shrunk
RAY_LIGHT = 0.1  # share of a lamp's light that goes into drawn rays, unless told otherwise


@dataclass(frozen=True)
class DrawnRays:
    ink: np.ndarray  # square, from 0 to 1, with the light at its centre
    width: float  # degrees


def _read_ink(path):
    """Where a picture is drawn on, from 0 to 1, and where it is drawn on in red."""
    with Image.open(path) as picture:
        picture = picture.convert("RGBA")
        picture.thumbnail((LARGEST, LARGEST))
        pixels = np.asarray(picture, float) / 255
    colour, alpha = pixels[..., :3], pixels[..., 3]
    border = np.concatenate([part.reshape(-1, 4) for part in (pixels[[0, -1]], pixels[:, [0, -1]])])
    if np.median(border[:, 3]) < 0.5:
        ink = alpha.copy()  # transparent paper: any colour counts, white too
    else:
        paper = np.median(border[:, :3], axis=0)
        ink = np.abs(colour - paper).max(axis=2) / np.maximum(paper, 1 - paper).max() * alpha
    ink[ink < 0.1] = 0  # paper grain and compression noise
    red = (ink > 0.5) & (colour[..., 0] > 0.7) & (colour[..., 1:].max(axis=2) < 0.35)
    return ink, red


def _refine(ink, hidden):
    """Turn hand-drawn strokes, a square with the light at its centre, into fine rays.

    Real rays are straight lines away from the light. So the drawing is unrolled into
    distance and direction, wobbles are averaged out along the distance, and each stroke is
    narrowed around its middle. hidden is where the mark for the light covers the strokes.
    """
    # Brightest along the middle of each stroke.
    depth = distance_transform_edt(ink > 0)
    nearby = 2 * int(np.ceil(depth.max())) + 1
    ink = ink * depth / np.maximum(maximum_filter(depth, nearby), 1)

    half = len(ink) // 2
    steps, turns = 400, 1440
    distance = np.linspace(0, half * np.sqrt(2), steps)[:, None]
    direction = np.arange(turns) * 2 * np.pi / turns
    at = [half + distance * np.sin(direction), half + distance * np.cos(direction)]
    rolled = map_coordinates(ink, at, order=1)

    known = 1 - map_coordinates(hidden.astype(float), at, order=1)

    def average(values):
        return gaussian_filter1d(values, 0.07 * steps, axis=0, mode="nearest")

    smooth = average(rolled * known) / np.maximum(average(known), 1e-9)
    peak = maximum_filter1d(smooth, turns // 24, axis=1, mode="wrap")
    # The tip is the furthest ink in about the same direction. Rays get narrower and fade
    # out towards it.
    tips = np.where(rolled > 0.1, distance, 0).max(axis=0)
    tips = maximum_filter1d(tips, turns // 60, mode="wrap")
    along = (distance / np.maximum(tips, 1)).clip(0, 1)
    fine = smooth * (smooth / np.maximum(peak, 1e-9)) ** (2 + 6 * along) * (1 - along**4)

    r = np.arange(-half, half + 1)
    x, y = np.meshgrid(r, r)
    at = [
        np.hypot(x, y) / (half * np.sqrt(2)) * (steps - 1),
        np.arctan2(y, x) % (2 * np.pi) / (2 * np.pi) * turns,
    ]
    padded = np.concatenate([fine, fine[:, :1]], axis=1)  # the last direction meets the first
    return map_coordinates(padded, at, order=1)


def read_drawing(path, width_degrees):
    """Read a simple drawing of the rays around a light.

    The drawing can have a transparent background or plain paper, and any colour of ink. The
    light is at the centre of the picture, or at a red dot if there is one among ink of
    another colour. width_degrees is the angle that the whole picture covers from left to
    right.
    """
    if not 0 < width_degrees <= 60:
        raise ValueError("the width of a drawing must be between 0 and 60 degrees")
    ink, red = _read_ink(path)
    rows, columns = ink.shape
    row, column = (rows - 1) / 2, (columns - 1) / 2
    hidden = np.zeros(ink.shape, bool)
    if red.any() and red.sum() < 0.5 * (ink > 0).sum():
        row, column = (part.mean() for part in np.nonzero(red))
        hidden = maximum_filter(red, 5)
        ink = np.where(hidden, 0, ink)
    if not ink.any():
        raise ValueError(f"the drawing {path} is empty")
    # Extend the picture to a square around the light.
    row, column = round(row), round(column)
    half = max(row, rows - 1 - row, column, columns - 1 - column)
    space = ((half - row, half - rows + 1 + row), (half - column, half - columns + 1 + column))
    rays = _refine(np.pad(ink, space), np.pad(hidden, space))
    return DrawnRays(rays, width_degrees * len(rays) / columns)


def ray_kernel(rays, pixel):
    """Turn drawn rays into a kernel. Their light falls with the square of the distance."""
    half = max(1, round(np.radians(rays.width) / pixel / 2))
    size = 2 * half + 1
    picture = Image.fromarray(rays.ink.astype(np.float32))
    ink = np.asarray(picture.resize((size, size), Image.Resampling.BOX), float)
    r = np.arange(-half, half + 1) / half
    x, y = np.meshgrid(r, r)
    kernel = ink / (x**2 + y**2 + 0.05**2)
    return kernel / kernel.sum()


def add_drawn_rays(blurred, source, rays, share, pixel):
    """Move a share of the light of the sharp source into the drawn rays.

    The rays are drawn as seen without glasses, so the eye's blur is already in them.
    """
    if not 0 < share < 1:
        raise ValueError("the share of light in drawn rays must be between 0 and 1")
    kernel = ray_kernel(rays, pixel)
    result = np.empty_like(blurred)
    for channel in range(source.shape[2]):
        rays = convolve(source[..., channel], kernel)
        result[..., channel] = (1 - share) * blurred[..., channel] + share * rays
    return result
