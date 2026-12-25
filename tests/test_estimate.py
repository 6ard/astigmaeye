import numpy as np
import pytest
from PIL import Image

from astigmaeye.estimate import INPUT_SIZE, estimate_depth, scale_to_known, upsample


def test_estimate_converts_to_metres_and_ignores_the_padding():
    seen = {}

    def network(batch):
        seen["shape"] = batch.shape
        depth = np.full((INPUT_SIZE, INPUT_SIZE), 99.0)  # the padding must not leak out
        depth[126:378] = 2.0
        depth[126:378, 252:] = 6.0
        sky = np.zeros_like(depth)
        sky[126:200] = 1.0
        return depth, sky

    image = Image.new("RGB", (200, 100), "gray")
    pixel = 1 / 300  # so the focal length is 300 pixels in the photo, 756 in the network
    depth = estimate_depth(image, pixel, network)
    assert seen["shape"] == (1, 3, INPUT_SIZE, INPUT_SIZE)
    assert depth.shape == (100, 200)
    assert depth[80, 20] == pytest.approx(2.0 * 756 / 300)
    assert depth[80, 180] == pytest.approx(6.0 * 756 / 300)
    assert np.isinf(depth[5]).all()


def test_upsampling_puts_depth_edges_on_colour_edges():
    small = np.where(np.arange(20) < 9, 1.0, 5.0) * np.ones((10, 1))
    small_image = np.where(np.arange(20) < 9, 0, 255)[None, :, None] * np.ones((10, 1, 3))
    large_image = np.where(np.arange(200) < 86, 0, 255)[None, :, None] * np.ones((100, 1, 3))
    depth = upsample(small, small_image, large_image)
    expected = np.where(np.arange(200) < 86, 1.0, 5.0) * np.ones((100, 1))
    np.testing.assert_array_equal(depth, expected)


def test_known_distance_rescales_the_whole_map():
    depth = np.array([[1.0, 2.0], [4.0, np.inf]])
    np.testing.assert_allclose(scale_to_known(depth, 1, 0, 3.0), [[1.5, 3.0], [6.0, np.inf]])


@pytest.mark.parametrize("point", [(5, 0, 1.0), (1, 1, 1.0), (0, 0, -1.0)])
def test_known_distance_must_be_usable(point):
    with pytest.raises(ValueError):
        scale_to_known(np.array([[1.0, 2.0], [4.0, np.inf]]), *point)
