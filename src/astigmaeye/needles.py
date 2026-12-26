"""The fine needles of light around a lamp (the ciliary corona).

Scattered light comes from many tiny particles in the lens of the eye. Their waves
interfere, which breaks the glow into fine speckles. The pattern grows with wavelength, so
the mix of wavelengths in ordinary light smears every speckle into a line that points away
from the lamp. Van den Berg, Hagenouw and Coppens (2005), "The ciliary corona".

A pattern is a function of (pixel, wavelength in nm, half size). It returns a square of
factors, one per pixel, that rearrange the smooth glow without changing its amount.
"""

import numpy as np
from scipy import fft
from scipy.ndimage import convolve1d, map_coordinates

from .rays import fit_drawing

REACH = 5.0  # degrees from the lamp, beyond which the glow is left smooth
PARTICLES = 500
REFERENCE_NM = 550
BANDWIDTH = 0.09  # half width of a colour's band of wavelengths, as a share of its middle
GRID = 4096


def _polar(half, pixel, finer):
    """Angle from the lamp in radians, and direction, of points inside each pixel."""
    r = (np.arange((2 * half + 1) * finer) + 0.5) / finer - half - 0.5
    x, y = np.meshgrid(r * pixel, r * pixel)
    return np.hypot(x, y), np.arctan2(y, x)


def _even_out(factors, half):
    """Divide by the average at each distance, so that the glow keeps its amount of light."""
    r = np.arange(-half, half + 1)
    ring = np.hypot(*np.meshgrid(r, r)).round().astype(int)
    count = np.bincount(ring.ravel())
    mean = np.bincount(ring.ravel(), factors.ravel()) / count
    safe = np.where(mean > 0, mean, 1)
    return np.where(mean[ring] > 0, factors / safe[ring], 1)


def typical_needles(number, pupil_mm, strength=1.0):
    """A made-up but realistic pattern. Each number places the particles differently.

    strength: 1 is what the physics gives. Real needles are finer than the pixels of most
    photos, which averages them out, so a higher value can bring them closer to what the
    eye notices.
    """
    rng = np.random.default_rng(number)
    # Particles that fill less of the pupil give coarser needles, and an uneven spread
    # makes needles in one direction finer than in the other.
    spread = np.exp(rng.uniform(np.log(0.15), 0, 2)) * pupil_mm * 1e-3 / 2
    turn = rng.uniform(0, np.pi)
    radius, angle = np.sqrt(rng.uniform(0, 1, PARTICLES)), rng.uniform(0, 2 * np.pi, PARTICLES)
    a, b = spread[0] * radius * np.cos(angle), spread[1] * radius * np.sin(angle)
    x, y = a * np.cos(turn) - b * np.sin(turn), a * np.sin(turn) + b * np.cos(turn)

    wavelength = REFERENCE_NM * 1e-9
    step = wavelength / (2.4 * np.radians(REACH))
    field = np.zeros((GRID, GRID), np.complex64)
    phase = np.exp(2j * np.pi * rng.uniform(0, 1, PARTICLES))
    np.add.at(field, (np.round(y / step).astype(int), np.round(x / step).astype(int)), phase)
    speckle = np.abs(fft.fftshift(fft.fft2(field, workers=-1))) ** 2
    angle_step = wavelength / (GRID * step)

    # In terms of the logarithm of the angle, a change of wavelength is a shift, so the mix
    # of wavelengths is a plain average along that axis.
    finest = wavelength / (pupil_mm * 1e-3)
    outer = np.radians(REACH)
    inner = 2 * finest
    turns = int(np.ceil(2 * np.pi * outer / finest * 1.5))
    log_step = 0.01
    logs = np.arange(np.log(inner) - 0.5, np.log(outer) + 0.1, log_step / 8)
    directions = np.arange(turns) * 2 * np.pi / turns
    rays = np.empty((len(logs) // 8, turns), np.float32)
    for index in range(len(rays)):
        distance = np.exp(logs[index * 8 : index * 8 + 8])[:, None] / angle_step
        at = [GRID // 2 + distance * np.sin(directions), GRID // 2 + distance * np.cos(directions)]
        rays[index] = map_coordinates(speckle, at, order=1).mean(axis=0)
    band = np.hanning(int(2 * BANDWIDTH / log_step) + 3)[1:-1]
    rays = convolve1d(rays, band / band.sum(), axis=0, mode="nearest")
    first = logs[0] + 3.5 * log_step / 8

    def pattern(pixel, wavelength_nm, half):
        finer = int(np.clip(np.ceil(pixel / finest * 1.5), 1, 8))
        total = np.ones((2 * half + 1, 2 * half + 1))
        inside = min(half, int(outer / pixel))
        distance, direction = _polar(inside, pixel, finer)
        shift = np.log(wavelength_nm / REFERENCE_NM)
        row = (np.log(distance.clip(1e-12)) - shift - first) / log_step
        column = (direction % (2 * np.pi)) / (2 * np.pi) * turns
        factors = map_coordinates(rays, [row, column], order=1, mode="grid-wrap")
        # Fade to a smooth glow close to the lamp and at the edge of the pattern.
        weight = np.clip(distance / inner - 1, 0, 1) * np.clip(5 * (1 - distance / outer), 0, 1)
        side = 2 * inside + 1
        cells = (side, finer, side, finer)
        factors = factors.reshape(cells).mean(axis=(1, 3))
        weight = weight.reshape(cells).mean(axis=(1, 3))
        middle = slice(half - inside, half + inside + 1)
        contrast = strength * weight * (_even_out(factors, inside) - 1)
        total[middle, middle] = _even_out(np.maximum(1 + contrast, 0), inside)
        return total

    return pattern


def drawn_needles(drawing, width_degrees):
    """Needles from a drawing with the lamp at its centre. The glow goes where the ink is."""

    def pattern(pixel, wavelength_nm, half):
        ink = fit_drawing(drawing, width_degrees, pixel)
        drawn = len(ink) // 2
        r = np.arange(-drawn, drawn + 1)
        ink[np.hypot(*np.meshgrid(r, r)) > drawn] = 0
        factors = _even_out(ink, drawn)
        factors[np.hypot(*np.meshgrid(r, r)) > drawn] = 1
        total = np.ones((2 * half + 1, 2 * half + 1))
        keep = min(half, drawn)
        inner = slice(drawn - keep, drawn + keep + 1)
        outer = slice(half - keep, half + keep + 1)
        total[outer, outer] = factors[inner, inner]
        return total

    return pattern
