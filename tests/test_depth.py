import numpy as np
import pytest
from PIL import Image

from astigmaeye.cli import main
from astigmaeye.image import ray_length, simulate
from astigmaeye.optics import Prescription, focus_error

ARCMIN = np.pi / 180 / 60
SIZE = 121


def texture(seed):
    """Smooth random pattern with values between 0.1 and 0.9."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:SIZE, :SIZE] / SIZE
    waves = [
        np.sin(2 * np.pi * (rng.integers(-5, 6) * x + rng.integers(-5, 6) * y) + k)
        for k in rng.uniform(0, 6, 8)
    ]
    total = np.sum(waves, axis=0)
    return 0.5 + 0.4 * total / np.abs(total).max()


def ray_traced(layers, errors, pupil_mm):
    """Average of the views from points across the pupil, by ray optics.

    layers: far to near (picture, mask) pairs. This knows what the near layer hides.
    """
    from scipy.ndimage import map_coordinates

    radius = pupil_mm * 1e-3 / 2
    grid = np.linspace(-radius, radius, 41)
    points = [(px, py) for px in grid for py in grid if np.hypot(px, py) <= radius]
    rows, columns = np.mgrid[:SIZE, :SIZE].astype(float)
    total = np.zeros((SIZE, SIZE))
    for point in points:
        view = np.zeros((SIZE, SIZE))
        for (picture, mask), error in zip(layers, errors, strict=True):
            dx, dy = error @ point / ARCMIN
            at = [rows - dy, columns + dx]  # y is up in the eye's coordinates
            seen = map_coordinates(mask.astype(float), at, order=1, mode="nearest")
            view = view * (1 - seen) + seen * map_coordinates(picture, at, order=1, mode="nearest")
        total += view
    return total / len(points)


@pytest.mark.parametrize("focus", [np.inf, 0.6])
@pytest.mark.parametrize("rx", [Prescription(0), Prescription(-0.5, -1.0, 30)])
def test_near_object_over_far_scene_matches_ray_tracing(rx, focus):
    near = np.zeros((SIZE, SIZE), bool)
    near[:, 60:] = True
    far_picture, near_picture = texture(1), texture(2)
    distance = np.where(near, 0.6, 1e6)
    photo = np.where(near, near_picture, far_picture)
    effort = np.clip(1 / focus + rx.sphere + rx.cylinder / 2, 0, 8)
    errors = [focus_error(rx, d, effort) for d in (1e6, 0.6)]
    truth = ray_traced([(far_picture, np.ones_like(near)), (near_picture, near)], errors, 4.0)
    out = simulate(
        np.repeat(photo[..., None], 3, axis=2),
        rx,
        4.0,
        distance,
        ARCMIN,
        focus=focus,
        stiles_crawford=False,
    )[..., 1]
    middle = slice(20, -20)
    difference = np.abs(out - truth)[middle, middle]
    assert difference.mean() < 0.01
    assert difference.max() < 0.12


def test_sloping_surface_of_one_colour_stays_one_colour():
    distance = np.broadcast_to(np.linspace(0.3, 5, SIZE), (SIZE, SIZE))
    image = np.full((SIZE, SIZE, 3), 0.4)
    out = simulate(image, Prescription(-1, -1, 10), 4.0, distance, ARCMIN, focus=1.0)
    np.testing.assert_allclose(out, 0.4, atol=1e-3)


def test_object_at_the_focus_distance_stays_sharp():
    lines = np.repeat((np.arange(SIZE) % 12 < 6)[None, :, None], SIZE, axis=0) * np.ones(3)
    distance = np.full((SIZE, SIZE), 0.5)
    distance[60:] = 5.0
    out = simulate(lines, Prescription(0), 4.0, distance, ARCMIN, focus=0.5)
    contrast = np.ptp(out[:, 30:90, 1], axis=1)
    assert contrast[30] > 0.8
    assert contrast[100] < 0.3


def test_ray_length_grows_away_from_the_centre():
    length = ray_length(np.full((101, 101), 2.0), 0.01)
    assert length[50, 50] == pytest.approx(2.0)
    assert length[50, 100] == pytest.approx(2 * np.sqrt(1.25))


def test_cli_reads_a_depth_map(tmp_path, capsys):
    source, depth, target = (tmp_path / n for n in ("in.png", "depth.npy", "out.png"))
    pixels = np.zeros((80, 120, 3), np.uint8)
    pixels[:, ::8] = 255
    Image.fromarray(pixels).save(source)
    metres = np.full((40, 60), 0.4)
    metres[:, 30:] = np.inf
    np.save(depth, metres)
    main(
        [
            str(source),
            str(target),
            "--sphere",
            "0",
            "--pupil",
            "4",
            "--fov",
            "2",
            "--depth",
            str(depth),
            "--focus",
            "0.4",
        ]
    )
    out = np.asarray(Image.open(target))[40, :, 1].astype(int)
    assert np.ptp(out[20:40]) > 2 * np.ptp(out[80:100])
    assert "0.40 m" in capsys.readouterr().out


def test_cli_scales_the_depth_map_to_a_known_distance(tmp_path, capsys):
    source, depth = tmp_path / "in.png", tmp_path / "depth.npy"
    Image.new("RGB", (30, 20)).save(source)
    np.save(depth, np.full((20, 30), 2.0))
    main(
        [
            str(source),
            str(tmp_path / "out.png"),
            "--sphere",
            "0",
            "--pupil",
            "4",
            "--fov",
            "2",
            "--depth",
            str(depth),
            "--known-distance",
            "15",
            "10",
            "0.5",
        ]
    )
    assert "0.50 m" in capsys.readouterr().out
