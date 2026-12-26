"""Restoring the brightness of lights that were too bright for the photo.

Images are in linear light, where 1 is the brightest the photo can hold.
"""

import numpy as np

# Linear values between which a pixel goes from ordinary to clipped.
CLIP_START, CLIP_END = 0.85, 0.97
# The same for overall brightness, between which a pixel goes from a surface to a light.
LIGHT_START, LIGHT_END = 0.8, 0.89
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # of the sRGB primaries


def _clipped(image):
    level = (image.max(axis=2, keepdims=True) - CLIP_START) / (CLIP_END - CLIP_START)
    return np.clip(level, 0, 1)


def _light(image):
    """How surely each pixel is a light, from 0 to 1.

    This goes by overall brightness. A single clipped colour is often a vivid surface near
    a lamp, while the lamp itself is close to white even when its light is coloured.
    """
    brightness = (image @ LUMINANCE)[..., None].astype(image.dtype)
    return np.clip((brightness - LIGHT_START) / (LIGHT_END - LIGHT_START), 0, 1)


def light_share(image):
    """Share of the pixels that count as lights."""
    return float(np.mean(_light(image) >= 1))


def brighten_lights(image, times):
    """Make the lights in a photo a number of times brighter."""
    return image * times ** _light(image)


def merge_darker(image, darker, stops):
    """Fill in clipped pixels from a photo of the same view, taken this many stops darker."""
    clipped = _clipped(image)
    return image * (1 - clipped) + darker * 2.0**stops * clipped
