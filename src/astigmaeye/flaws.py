"""Small flaws of an eye that glasses do not correct (higher-order aberrations)."""

import re
from math import factorial

import numpy as np

# (n, m): mean size in microns over a 6 mm pupil, from 196 eyes. J. Clin. Med. 2025, 14,
# 6981 (PMC12524689), table 1. Only the proportions between them are used.
MEAN_SIZE = {
    (3, -3): 0.176,
    (3, -1): 0.208,
    (3, 1): 0.137,
    (3, 3): 0.117,
    (4, -4): 0.063,
    (4, -2): 0.053,
    (4, 0): 0.200,
    (4, 2): 0.094,
    (4, 4): 0.079,
    (5, -5): 0.043,
    (5, -3): 0.042,
    (5, -1): 0.049,
    (5, 1): 0.026,
    (5, 3): 0.027,
    (5, 5): 0.038,
}
SPHERICAL_SPREAD = 0.161
# The overall size comes from a larger study: a mean RMS of 0.33 microns in 2560 eyes
# (Salmon and van de Pol 2006), against 0.51 in the study above.
SCALE = 0.33 / 0.51
RADIUS = 3e-3
DAYLIGHT_RADIUS = 2e-3


def _zernike(n, m, rho, theta):
    k = abs(m)
    radial = sum(
        (-1) ** s
        * factorial(n - s)
        / (factorial(s) * factorial((n + k) // 2 - s) * factorial((n - k) // 2 - s))
        * rho ** (n - 2 * s)
        for s in range((n - k) // 2 + 1)
    )
    size = np.sqrt((n + 1) * (2 if m else 1))
    return size * radial * (np.sin(k * theta) if m < 0 else np.cos(k * theta))


def _quadratic(x, y):
    return np.stack([np.ones_like(x), x, y, x**2, x * y, y**2], axis=-1)


class Flaws:
    """Wavefront error in metres at points of the pupil, from Zernike terms in microns.

    A prescription is measured with a daylight pupil and already includes the best
    correction there, so the part of the flaws that acts like a lens or prism over that
    pupil is taken out. In the dark, the wider pupil can then leave a focus error.
    """

    def __init__(self, coefficients, radius=RADIUS):
        self.coefficients = coefficients
        self.radius = radius
        self.rms = 1e-6 * np.sqrt(sum(c**2 for c in coefficients.values()))
        daylight = min(DAYLIGHT_RADIUS, radius)
        r = np.linspace(-daylight, daylight, 101)
        x, y = np.meshgrid(r, r)
        inside = np.hypot(x, y) <= daylight
        x, y = x[inside], y[inside]
        # Scaled to the pupil, so that the terms of the fit are of similar size.
        terms = _quadratic(x / self.radius, y / self.radius)
        self._lens = np.linalg.lstsq(terms, self._raw(x, y), rcond=None)[0]

    def _raw(self, x, y):
        rho, theta = np.hypot(x, y) / self.radius, np.arctan2(y, x)
        total = sum(c * _zernike(n, m, rho, theta) for (n, m), c in self.coefficients.items())
        return 1e-6 * total

    def __call__(self, x, y):
        return self._raw(x, y) - _quadratic(x / self.radius, y / self.radius) @ self._lens


def typical_eye(number):
    """A made-up but realistic eye. Each number gives a different one."""
    rng = np.random.default_rng(number)
    coefficients = {}
    for (n, m), size in MEAN_SIZE.items():
        if (n, m) == (4, 0):  # the only one that leans to one sign in most eyes
            value = rng.normal(size, SPHERICAL_SPREAD)
        else:
            value = rng.normal(0, size * np.sqrt(np.pi / 2))
        coefficients[n, m] = value * SCALE
    return Flaws(coefficients)


def _osa_term(index):
    """(n, m) of a term's number in the OSA order: 0 is piston, 4 is defocus."""
    n = int(np.ceil((-3 + np.sqrt(9 + 8 * index)) / 2))
    return n, 2 * index - n * (n + 2)


def read_scan(path, pupil_mm):
    """Read the Zernike terms of a wavefront scan (aberrometry) from a text file.

    Each line is "n, m, microns" or "number, microns" with OSA/ANSI numbers. pupil_mm is the
    pupil diameter that the terms were calculated for. Terms below the third order are left
    out, because the prescription covers them.
    """
    if not pupil_mm or not 2 <= pupil_mm <= 10:
        raise ValueError("a scan needs the pupil diameter it was made for, from 2 to 10 mm")
    with open(path, encoding="utf-8-sig") as file:
        lines = [line.strip() for line in file]
    coefficients = {}
    for number, line in enumerate(lines, 1):
        if not line or line.startswith("#"):
            continue
        if ";" in line or "\t" in line:  # these files may use decimal commas
            parts = re.split(r"[;\t]", line.replace(",", "."))
        else:
            parts = line.split(",")
        try:
            *term, value = (float(part) for part in parts)
        except ValueError:
            if not coefficients and number == 1:
                continue  # a heading
            raise ValueError(f"line {number} of the scan is not numbers: {line}") from None
        if len(term) not in (1, 2) or any(t != int(t) for t in term) or not np.isfinite(value):
            raise ValueError(f"line {number} of the scan is not a Zernike term: {line}")
        if len(term) == 1:
            if term[0] < 0:
                raise ValueError(f"line {number} of the scan has a negative number: {line}")
            term = _osa_term(int(term[0]))
        n, m = (int(t) for t in term)
        if not 0 <= n <= 12 or abs(m) > n or (n - m) % 2:
            raise ValueError(f"line {number} of the scan is not a Zernike term: {line}")
        # A scan is seen from the examiner's side, so left and right change places. That
        # flips the terms that are odd from left to right.
        flips = m > 0 and m % 2 == 1 or m < 0 and m % 2 == 0
        if n > 2:
            coefficients[n, m] = -value if flips else value
    if not coefficients:
        raise ValueError("the scan has no terms of the third order or higher")
    return Flaws(coefficients, pupil_mm * 1e-3 / 2)
