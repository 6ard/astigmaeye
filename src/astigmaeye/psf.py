"""Blur kernel (point spread function) of an eye, by Fourier optics."""

import numpy as np
from scipy import fft

STILES_CRAWFORD = 0.05  # per mm^2, log10 fall in light efficiency from the pupil centre
MIN_PUPIL_SAMPLES = 256


def _pupil_field(error, radius, step, wavelength, stiles_crawford):
    half = int(np.ceil(radius / step)) + 1
    r = np.arange(-half, half + 1) * step
    x, y = np.meshgrid(r, r)
    distance = np.hypot(x, y)
    # Samples on the rim count by the share of them that is inside the pupil.
    amplitude = np.clip((radius - distance) / step + 0.5, 0, 1)
    if stiles_crawford:
        amplitude *= 10 ** (-STILES_CRAWFORD / 2 * (distance * 1e3) ** 2)
    wavefront = (error[0, 0] * x**2 + 2 * error[0, 1] * x * y + error[1, 1] * y**2) / 2
    return amplitude * np.exp(2j * np.pi / wavelength * wavefront)


def blur_kernel(error, pupil_mm, wavelength_nm, pixel, stiles_crawford=True):
    """Return the kernel that blurs an image the way the eye does.

    error: focus error matrix from optics.focus_error, in dioptres.
    pixel: angle that one image pixel covers, in radians.

    Rows run downwards, as in an image. The kernel is computed from the optical transfer
    function at exactly the frequencies the image can hold, so it can have small negative
    values when the blur is finer than the pixels.
    """
    pupil, wavelength = pupil_mm * 1e-3, wavelength_nm * 1e-9
    blur = np.abs(np.linalg.eigvalsh(error)).max() * pupil
    extent = 1.3 * blur + 40 * wavelength / pupil  # blur, plus room for diffraction rings
    half = int(np.ceil(extent / pixel / 2))
    size = 2 * half + 1

    # The transfer function at frequency f is the pupil's overlap with a copy of itself
    # shifted by wavelength * f. The pupil step is chosen so that every frequency of the
    # kernel falls on a whole number of steps.
    shift = wavelength / (size * pixel)
    per_shift = int(np.ceil(shift * MIN_PUPIL_SAMPLES / pupil))
    field = _pupil_field(error, pupil / 2, shift / per_shift, wavelength, stiles_crawford)
    n = fft.next_fast_len(2 * len(field))
    overlap = fft.ifft2(np.abs(fft.fft2(field, (n, n))) ** 2)

    shifts = np.arange(-half, half + 1) * per_shift
    inside = np.abs(shifts) < len(field)
    transfer = np.zeros((size, size), complex)
    transfer[np.ix_(inside, inside)] = overlap[np.ix_(shifts[inside] % n, shifts[inside] % n)]
    transfer /= overlap[0, 0]
    kernel = fft.fftshift(fft.ifft2(fft.ifftshift(transfer))).real
    return kernel[::-1]  # y up to rows down
