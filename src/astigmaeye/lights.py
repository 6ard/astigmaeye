"""Restoring the brightness of lights that were too bright for the photo.

Images are in linear light, where 1 is the brightest the photo can hold.
"""

import numpy as np

# Linear values between which a pixel goes from ordinary to clipped.
CLIP_START, CLIP_END = 0.85, 0.97


def _clipped(image):
    level = (image.max(axis=2, keepdims=True) - CLIP_START) / (CLIP_END - CLIP_START)
    return np.clip(level, 0, 1)


def light_share(image):
    """Share of the pixels that are clipped."""
    return float(np.mean(_clipped(image) >= 1))


def brighten_lights(image, times):
    """Make clipped pixels a number of times brighter."""
    return image * times ** _clipped(image)


def merge_darker(image, darker, stops):
    """Fill in clipped pixels from a photo of the same view, taken this many stops darker."""
    clipped = _clipped(image)
    return image * (1 - clipped) + darker * 2.0**stops * clipped
