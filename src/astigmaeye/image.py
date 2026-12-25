"""Applying an eye's blur to an image."""

import numpy as np
from scipy.signal import oaconvolve

from .optics import accommodation, chromatic_shift, focus_error
from .psf import blur_kernel

# Dominant wavelengths of the sRGB primaries, in nm.
WAVELENGTHS = (611, 549, 464)

EXIF_IFD = 0x8769
FOCAL_LENGTH_35MM = 0xA405
FULL_FRAME_DIAGONAL_MM = np.hypot(36, 24)


def srgb_to_linear(values):
    values = np.asarray(values)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)


def field_of_view(image):
    """Horizontal field of view in degrees from the photo's EXIF data, or None.

    It is wrong for a photo that was cropped after it was taken.
    """
    focal = image.getexif().get_ifd(EXIF_IFD).get(FOCAL_LENGTH_35MM)
    if not focal:
        return None
    width = FULL_FRAME_DIAGONAL_MM * image.width / np.hypot(image.width, image.height)
    return float(np.degrees(2 * np.arctan(width / 2 / focal)))


def pixel_angle(width, fov):
    """Angle in radians that one pixel covers at the centre of the image."""
    return 2 * np.tan(np.radians(fov) / 2) / width


def simulate(image, rx, pupil_mm, distance, pixel, max_accommodation=8.0, chromatic=False):
    """Blur a linear-light RGB image as the eye would, with everything at one distance.

    rx: the prescription at the cornea.
    pixel: angle that one pixel covers, in radians.
    """
    effort = accommodation(rx, distance, max_accommodation)
    error = focus_error(rx, distance, effort)
    channels = []
    for channel, wavelength in zip(np.moveaxis(image, 2, 0), WAVELENGTHS, strict=True):
        shift = chromatic_shift(wavelength) if chromatic else 0.0
        kernel = blur_kernel(error + shift * np.eye(2), pupil_mm, wavelength, pixel)
        padded = np.pad(channel, len(kernel) // 2, mode="symmetric")
        channels.append(oaconvolve(padded, kernel.astype(channel.dtype), mode="valid"))
    return np.stack(channels, axis=2)
