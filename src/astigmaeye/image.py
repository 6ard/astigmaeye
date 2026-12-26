"""Applying an eye's blur to an image."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import oaconvolve

from .optics import WAVELENGTHS, accommodation, chromatic_shift, focus_error
from .psf import blur_kernel

# Each colour is a band of light, sampled at these offsets with these weights.
BAND = ((-24, 1 / 9), (-12, 2 / 9), (0, 3 / 9), (12, 2 / 9), (24, 1 / 9))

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


def ray_length(depth, pixel):
    """Distance along the line of sight, from depth measured straight ahead."""
    rows, columns = depth.shape
    y = (np.arange(rows) - (rows - 1) / 2) * pixel
    x = (np.arange(columns) - (columns - 1) / 2) * pixel
    return depth * np.sqrt(1 + x**2 + y[:, None] ** 2)


def _slices(distance, pupil_mm, pixel):
    """Group pixels by distance, finely enough that blur within a group varies by a pixel.

    Returns each pixel's group, numbered from far to near, and each group's distance.
    """
    vergence = 1 / distance
    step = pixel / (pupil_mm * 1e-3)
    number = np.floor((vergence - vergence.min()) / step).astype(int)
    _, groups = np.unique(number, return_inverse=True)
    groups = groups.reshape(distance.shape)
    means = np.bincount(groups.ravel(), vergence.ravel()) / np.bincount(groups.ravel())
    with np.errstate(divide="ignore"):
        return groups, 1 / means


def convolve(channel, kernel):
    """Apply an odd-sized kernel to one colour.

    The scene outside the photo is taken to mirror the inside, except for lights brighter
    than white, which would otherwise shine in from places where there are none.
    """
    half = len(kernel) // 2
    padded = np.pad(np.minimum(channel, 1), half, mode="symmetric")
    padded[half : half + channel.shape[0], half : half + channel.shape[1]] = channel
    return oaconvolve(padded, kernel.astype(channel.dtype), mode="valid")


def simulate(
    image,
    rx,
    pupil_mm,
    distance,
    pixel,
    focus=None,
    max_accommodation=8.0,
    chromatic=False,
    stiles_crawford=True,
    flaws=None,
):
    """Blur a linear-light RGB image as the eye would.

    rx: the prescription at the cornea.
    distance: metres to the scene, as one number or as one per pixel.
    pixel: angle that one pixel covers, in radians.
    focus: distance the eye looks at. It can be left out when distance is one number.
    flaws: what glasses do not correct, such as flaws.typical_eye(1).
    """
    if focus is None:
        if np.ndim(distance):
            raise ValueError("focus is needed when distances vary")
        focus = distance
    if not np.all(np.asarray(distance) > 0):
        raise ValueError("distances must be greater than zero")
    effort = accommodation(rx, focus, max_accommodation)

    brightest = float(image.max())

    def kernels(metres):
        error = focus_error(rx, metres, effort)
        for middle in WAVELENGTHS:
            band = []
            for offset, weight in BAND:
                wavelength = middle + offset
                shift = chromatic_shift(wavelength) if chromatic else 0.0
                kernel = blur_kernel(
                    error + shift * np.eye(2),
                    pupil_mm,
                    wavelength,
                    pixel,
                    stiles_crawford,
                    flaws,
                    brightest,
                )
                band.append(weight * kernel)
            size = max(len(kernel) for kernel in band)
            yield sum(np.pad(kernel, (size - len(kernel)) // 2) for kernel in band)

    def blur(picture, metres):
        for channel, kernel in enumerate(kernels(metres)):
            yield channel, kernel, convolve(picture[..., channel], kernel)

    groups, metres = _slices(np.broadcast_to(distance, image.shape[:2]), pupil_mm, pixel)
    result = np.zeros_like(image)
    # Paint from far to near. Each layer is the scene with everything nearer taken away.
    # The holes that leaves are filled from the closest pixel, since a photo does not show
    # what is behind an object. The layer covers its own pixels and those holes, so a
    # sloping surface stays solid where it passes from one layer to the next.
    for group, layer_distance in enumerate(metres):
        nearer = groups > group
        covered = groups >= group
        picture = image
        if nearer.any():
            rows, columns = distance_transform_edt(
                nearer, return_distances=False, return_indices=True
            )
            picture = image[rows, columns]
        if group == 0:
            for channel, _, blurred in blur(picture, layer_distance):
                result[..., channel] = blurred
            continue
        mask = covered.astype(image.dtype)
        for channel, kernel, blurred in blur(picture * mask[..., None], layer_distance):
            result[..., channel] *= 1 - convolve(mask, kernel)
            result[..., channel] += blurred
    return result
