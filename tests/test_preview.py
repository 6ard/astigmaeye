from dataclasses import replace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from astigmaeye.image import linear_to_srgb, srgb_to_linear
from astigmaeye.render import Eye, Scene, prepare, render, show

EYE = Eye(sphere=-0.5, cylinder=-1, axis=20, pupil=6, rays=3, age=35)


def night(width=600, height=360):
    photo = Image.new("RGB", (width, height), (12, 14, 24))
    pen = ImageDraw.Draw(photo)
    pen.rectangle([0, 240, width, height], fill=(60, 58, 55))
    for x, y in ((100, 90), (301, 121), (451, 62), (503, 200)):
        pen.rectangle([x, y, x + 1, y + 1], fill="white")  # smaller than a preview pixel
    return photo


def shrink(picture, times):
    linear = srgb_to_linear(np.asarray(picture) / 255)
    rows, columns = linear.shape[0] // times, linear.shape[1] // times
    return linear_to_srgb(linear.reshape(rows, times, columns, times, 3).mean(axis=(1, 3)))


@pytest.mark.parametrize(
    "eye, lights", [(EYE, 300), (replace(EYE, rays=None, age=None, pupil=4), None)]
)
def test_preview_looks_like_the_full_result_made_smaller(eye, lights):
    photo, scene = night(), Scene(fov=20, lights=lights)
    preview = show(prepare(photo, scene, max_width=200), eye).image
    assert preview.size == (200, 120)
    difference = np.abs(np.asarray(preview) / 255 - shrink(render(photo, eye, scene).image, 3))
    assert difference.mean() < 0.004
    assert np.percentile(difference, 99) < 0.03


def test_preview_uses_the_distances_and_known_point_of_the_full_photo():
    depth = np.full((360, 600), 4.0)
    depth[:, :300] = 1.0
    scene = Scene(fov=20, depth=depth, known_distance=(450, 100, 8.0))
    view = prepare(night(), scene, max_width=200)
    assert view.distance.shape == (120, 200)
    assert view.distance[60, 20] == pytest.approx(2, rel=0.03)
    assert view.distance[60, 180] == pytest.approx(8, rel=0.03)
    assert view.focus == prepare(night(), scene).focus


def test_a_photo_smaller_than_the_preview_keeps_its_size():
    assert prepare(night(), Scene(fov=20), max_width=5000).linear.shape == (360, 600, 3)
