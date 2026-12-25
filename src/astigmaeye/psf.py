"""Blur kernel (point spread function) of an eye, by Fourier optics."""

import numpy as np
from scipy import fft

STILES_CRAWFORD = 0.05  # per mm^2, log10 fall in light efficiency from the pupil centre
MIN_PUPIL_SAMPLES = 256


def _focus_wavefront(error, x, y):
    return (error[0, 0] * x**2 + 2 * error[0, 1] * x * y + error[1, 1] * y**2) / 2


def _pupil_field(shape, radius, step, wavelength, stiles_crawford):
    half = int(np.ceil(radius / step)) + 1
    r = np.arange(-half, half + 1) * step
    x, y = np.meshgrid(r, r)
    distance = np.hypot(x, y)
    # Samples on the rim count by the share of them that is inside the pupil.
    amplitude = np.clip((radius - distance) / step + 0.5, 0, 1)
    if stiles_crawford:
        amplitude *= 10 ** (-STILES_CRAWFORD / 2 * (distance * 1e3) ** 2)
    return amplitude * np.exp(2j * np.pi / wavelength * shape(x, y))


def _steepest(shape, radius):
    """Largest slope of the wavefront, which is the furthest that light is thrown."""
    r = np.linspace(-radius, radius, 129)
    x, y = np.meshgrid(r, r)
    slope = np.hypot(*np.gradient(shape(x, y), r[1] - r[0]))
    return slope[np.hypot(x, y) <= radius].max()


def blur_kernel(
    error, pupil_mm, wavelength_nm, pixel, stiles_crawford=True, wavefront=None, brightest=1.0
):
    """Return the kernel that blurs an image the way the eye does.

    error: focus error matrix from optics.focus_error, in dioptres.
    pixel: angle that one image pixel covers, in radians.
    wavefront: further flaws, as a function of pupil position. All in metres.
    brightest: highest value in the image. Bright lights need more room for their rays.

    Rows run downwards, as in an image.
    """
    pupil, wavelength = pupil_mm * 1e-3, wavelength_nm * 1e-9

    def shape(x, y):
        return _focus_wavefront(error, x, y) + (wavefront(x, y) if wavefront else 0)

    # The blur, plus room for diffraction rings, which fade with the cube of the angle.
    rings = 40 * wavelength / pupil * max(brightest, 1) ** (1 / 3)
    extent = 2.6 * _steepest(shape, pupil / 2) + rings
    half = int(np.ceil(extent / pixel / 2))
    size = 2 * half + 1

    # The transfer function at frequency f is the pupil's overlap with a copy of itself
    # shifted by wavelength * f. The pupil step is chosen so that every frequency of the
    # kernel falls on a whole number of steps.
    shift = wavelength / (size * pixel)
    per_shift = int(np.ceil(shift * MIN_PUPIL_SAMPLES / pupil))
    field = _pupil_field(shape, pupil / 2, shift / per_shift, wavelength, stiles_crawford)
    n = fft.next_fast_len(2 * len(field))
    overlap = fft.ifft2(np.abs(fft.fft2(field, (n, n))) ** 2).conj()

    # Each pixel adds up the light over its whole area, which multiplies the transfer
    # function by a sinc. Frequencies too fine for the pixels fold onto coarser ones.
    # Cutting them off instead would put a false cross of ripples around bright lights.
    reach = (len(field) - 1) // per_shift
    order = np.arange(-reach, reach + 1)
    lags = order * per_shift % n
    area = np.sinc(order / size)
    fine = overlap[np.ix_(lags, lags)] / overlap[0, 0] * np.outer(area, area)
    transfer = np.zeros((size, size), complex)
    np.add.at(transfer, np.ix_(order % size, order % size), fine)
    kernel = fft.fftshift(fft.ifft2(transfer)).real
    return kernel[::-1]  # y up to rows down
