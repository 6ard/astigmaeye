"""Estimating distances from a single photo, with Depth Anything 3 (metric, large)."""

import numpy as np
from PIL import Image

MODEL_REPO = "Heliosoph/da3metric-large-onnx"
MODEL_FILE = "model_fp16.onnx"
MODEL_REVISION = "159aa982e543db46b672e196d3658f1d39a258b6"

INPUT_SIZE = 504
CANONICAL_FOCAL = 300  # the network's depth is for a camera with this focal length
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_network():
    """Download the model (670 MB, once) and return a function that runs it."""
    import onnxruntime
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION)
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])

    def network(batch):
        depth, sky = session.run(["depth", "sky"], {"image": batch})
        return depth[0, 0], sky[0, 0]

    return network


def upsample(small, small_image, image):
    """Enlarge a depth map, keeping its edges on the edges in the photo.

    Each pixel takes the depth of whichever nearby small pixel is most like it in colour.
    """
    rows, columns = image.shape[:2]
    row = np.minimum(np.arange(rows) * small.shape[0] // rows, small.shape[0] - 1)
    column = np.minimum(np.arange(columns) * small.shape[1] // columns, small.shape[1] - 1)
    best = np.full((rows, columns), np.inf, np.float32)
    result = np.empty((rows, columns), small.dtype)
    offsets = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
    for dy, dx in sorted(offsets, key=lambda offset: np.hypot(*offset)):
        at = np.ix_(
            np.clip(row + dy, 0, small.shape[0] - 1), np.clip(column + dx, 0, small.shape[1] - 1)
        )
        difference = np.abs(small_image[at].astype(np.float32) - image).sum(axis=2)
        difference += 6 * np.hypot(dy, dx)  # prefer the closest when colours are alike
        closer = difference < best
        best[closer] = difference[closer]
        result[closer] = small[at][closer]
    return result


def estimate_depth(image, pixel, network):
    """Metres straight ahead for each pixel of an RGB photo. Sky is infinitely far away.

    pixel: angle that one pixel of the photo covers, in radians.
    """
    scale = INPUT_SIZE / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    small = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))
    # The network takes a square. Padding keeps the photo's proportions, which the
    # conversion to metres depends on.
    top, left = (INPUT_SIZE - height) // 2, (INPUT_SIZE - width) // 2
    padding = ((top, INPUT_SIZE - height - top), (left, INPUT_SIZE - width - left), (0, 0))
    square = np.pad(small, padding, mode="symmetric").astype(np.float32) / 255
    batch = ((square - MEAN) / STD).transpose(2, 0, 1)[None]

    depth, sky = (part[top : top + height, left : left + width] for part in network(batch))
    metres = np.maximum(depth, 1e-3) * scale / pixel / CANONICAL_FOCAL
    metres = np.where(sky >= 0.5, np.inf, metres)
    return upsample(metres, small, np.asarray(image))


def scale_to_known(depth, column, row, metres):
    """Rescale a depth map so that one pixel is at a distance that was measured."""
    rows, columns = depth.shape
    if not (0 <= row < rows and 0 <= column < columns):
        raise ValueError("the known point is outside the photo")
    if not (metres > 0 and np.isfinite(metres) and np.isfinite(depth[row, column])):
        raise ValueError("the known distance must be positive, and its point cannot be sky")
    return depth * (metres / depth[row, column])
