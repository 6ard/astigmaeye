import itertools

import numpy as np
import pytest
from PIL import Image, ImageDraw

from astigmaeye.cli import main
from astigmaeye.flaws import read_scan
from astigmaeye.gallery import main as gallery
from astigmaeye.rays import add_drawn_rays, ray_kernel, read_drawing
from astigmaeye.render import Eye, Scene, render

ARCMIN = np.pi / 180 / 60


def test_scan_reads_both_ways_of_naming_terms(tmp_path):
    pairs, single = tmp_path / "pairs.csv", tmp_path / "single.csv"
    pairs.write_text("n,m,microns\n3,-1,0.2\n4,0,-0.1\n2,0,3.5\n")
    single.write_text("7;0,2\n12;-0,1\n4;3,5\n")  # OSA numbers and decimal commas
    x, y = np.array([1e-3, -2e-3]), np.array([2e-3, 0.5e-3])
    a, b = read_scan(pairs, 6.0), read_scan(single, 6.0)
    np.testing.assert_allclose(a(x, y), b(x, y))
    assert a.rms == pytest.approx(np.hypot(0.2, 0.1) * 1e-6)  # glasses handle defocus


def test_scan_is_mirrored_into_the_patients_view(tmp_path):
    scan = tmp_path / "scan.csv"
    scan.write_text("3,1,0.3\n")
    x = np.array([2.9e-3])
    # Horizontal coma is positive at the examiner's right edge, the patient's left.
    assert read_scan(scan, 6.0)(-x, 0 * x) > 0 > read_scan(scan, 6.0)(x, 0 * x)


@pytest.mark.parametrize("text", ["", "3,-1\n5,2,0.1\n", "3,0,0.1\n", "a,b\nc,d\n", "3,1,nan\n"])
def test_scan_rejects_what_it_cannot_read(tmp_path, text):
    scan = tmp_path / "scan.csv"
    scan.write_text(text)
    with pytest.raises(ValueError):
        read_scan(scan, 6.0)


def draw(path, strokes, ink=(0, 0, 0, 255), paper=(0, 0, 0, 0), size=(400, 400), dot=None):
    """Save a drawing. Strokes are ((x, y), (x, y), thickness)."""
    image = Image.new("RGBA", size, paper)
    pen = ImageDraw.Draw(image)
    for start, end, thickness in strokes:
        pen.line([start, end], fill=ink, width=thickness)
    if dot:
        pen.ellipse([dot[0] - 6, dot[1] - 6, dot[0] + 6, dot[1] + 6], fill=(255, 0, 0, 255))
    image.save(path)
    return path


RIGHT = [((200, 200), (390, 200), 9)]


@pytest.mark.parametrize(
    "ink, paper",
    [
        ((0, 0, 0, 255), (0, 0, 0, 0)),
        ((255, 255, 255, 255), (255, 255, 255, 0)),
        ((255, 240, 180, 255), (0, 0, 0, 0)),
        ((255, 0, 0, 255), (0, 0, 0, 0)),
        ((0, 0, 0, 255), (255, 255, 255, 255)),
        ((255, 255, 255, 255), (0, 0, 0, 255)),
    ],
)
def test_ray_points_the_way_it_was_drawn_in_any_colour(tmp_path, ink, paper):
    path = draw(tmp_path / "ray.png", RIGHT, ink, paper)
    kernel = ray_kernel(read_drawing(path, 2), ARCMIN)
    half = len(kernel) // 2
    assert half == pytest.approx(60, abs=1)
    assert kernel.sum() == pytest.approx(1)
    near, far, behind = (kernel[half - 3 : half + 4, half + x].sum() for x in (10, 40, -30))
    assert near > far > 0
    assert behind == pytest.approx(0, abs=1e-9)


def test_red_dot_marks_the_light(tmp_path):
    centred = draw(tmp_path / "a.png", [((200, 200), (300, 200), 9)])
    moved = draw(tmp_path / "b.png", [((100, 320), (200, 320), 9)], dot=(100, 320))
    kernels = [ray_kernel(read_drawing(path, 4), ARCMIN) for path in (centred, moved)]
    rows = [k[len(k) // 2, len(k) // 2 + 12 : len(k) // 2 + 55] for k in kernels]
    np.testing.assert_allclose(rows[0] / rows[0].max(), rows[1] / rows[1].max(), atol=0.1)


def test_width_is_that_of_the_whole_picture(tmp_path):
    tall = draw(tmp_path / "tall.png", [((100, 300), (190, 300), 9)], size=(200, 600))
    kernel = ray_kernel(read_drawing(tall, 1), ARCMIN)
    reach = np.flatnonzero(kernel.sum(axis=0) > 1e-6).max() - len(kernel) // 2
    assert reach == pytest.approx(0.45 * 60, abs=2)


def test_thick_strokes_become_fine_rays(tmp_path):
    path = draw(tmp_path / "ray.png", [((200, 200), (390, 200), 40)])
    kernel = ray_kernel(read_drawing(path, 4), ARCMIN / 2)
    half = len(kernel) // 2
    across = kernel[:, half + 100]
    drawn_width = 40 / 400 * 480
    assert (across > across.max() / 2).sum() < drawn_width / 2


def test_wobbly_strokes_become_straight_rays(tmp_path):
    points = [(200 + 10 * i, 200 + (4 if i % 2 else -4)) for i in range(20)]
    strokes = [(a, b, 9) for a, b in itertools.pairwise(points)]
    kernel = ray_kernel(read_drawing(draw(tmp_path / "ray.png", strokes), 4), ARCMIN)
    half = len(kernel) // 2
    part = kernel[half - 10 : half + 11, half + 30 : half + 90]
    middle = (part * np.arange(-10, 11)[:, None]).sum(axis=0) / part.sum(axis=0)
    assert np.ptp(middle) < 1  # the strokes wobble by 5 pixels at this scale
    along = part.sum(axis=0) * np.arange(30, 90) ** 2
    assert along.min() > 0.5 * along.max()  # and there are no gaps


def test_rays_fade_out_at_the_tip(tmp_path):
    path = draw(tmp_path / "ray.png", RIGHT)
    kernel = ray_kernel(read_drawing(path, 4), ARCMIN)
    half = len(kernel) // 2
    along = kernel[half - 4 : half + 5].sum(axis=0)[half:]
    tip = round(190 / 400 * 240)
    assert along[tip - 3] * (tip - 3) ** 2 < 0.4 * along[tip // 2] * (tip // 2) ** 2


def test_drawn_rays_keep_the_amount_of_light(tmp_path):
    rays = read_drawing(draw(tmp_path / "ray.png", RIGHT), 1)
    photo = np.full((60, 80, 3), 0.25)
    np.testing.assert_allclose(add_drawn_rays(photo, photo, rays, 0.1, ARCMIN), 0.25)


@pytest.mark.parametrize("paper", [(0, 0, 0, 0), (255, 255, 255, 255)])
def test_empty_drawing_is_refused(tmp_path, paper):
    with pytest.raises(ValueError, match="empty"):
        read_drawing(draw(tmp_path / "blank.png", [], paper=paper), 2)


def test_sheet_of_typical_rays(tmp_path):
    path = tmp_path / "sheet.png"
    gallery([str(path), "--count", "2", "--pupil", "6"])
    left, right = np.array_split(np.asarray(Image.open(path)).astype(int), 2, axis=1)
    assert np.abs(left[60:] - right[60:]).max() > 50


def test_preview_of_a_drawing(tmp_path):
    path = tmp_path / "preview.png"
    drawing = draw(tmp_path / "ray.png", RIGHT)
    gallery([str(path), "--drawing", str(drawing), "3"])
    preview = np.asarray(Image.open(path)).astype(int)[..., 1]
    middle = preview.shape[1] // 2
    assert preview[:, middle + 60 :].max() > 60 + preview[:, : middle - 60].max()


def test_render_is_the_same_as_the_command(tmp_path):
    source, target = tmp_path / "in.png", tmp_path / "out.png"
    pixels = np.full((60, 80, 3), 30, np.uint8)
    pixels[28:31, 38:41] = 255
    photo = Image.fromarray(pixels)
    photo.save(source)
    result = render(
        photo,
        Eye(sphere=-1, cylinder=-1, axis=40, pupil=5, rays=2, age=30),
        Scene(fov=2, lights=200),
    )
    main(
        [
            str(source),
            str(target),
            "--sphere",
            "-1",
            "--cylinder",
            "-1",
            "--axis",
            "40",
            "--pupil",
            "5",
            "--rays",
            "2",
            "--age",
            "30",
            "--fov",
            "2",
            "--lights",
            "200",
        ]
    )
    np.testing.assert_array_equal(np.asarray(result.image), np.asarray(Image.open(target)))


@pytest.mark.parametrize(
    "eye",
    [
        {"rays": 1, "scan": "scan.csv", "scan_pupil": 6},
        {"scan": "scan.csv"},
        {"drawn_rays": "a.png", "age": 30},
        {"rays": 1, "pupil": 9},
    ],
)
def test_options_that_do_not_go_together_are_refused(eye):
    with pytest.raises(ValueError):
        render(Image.new("RGB", (20, 20)), Eye(**{"sphere": 0, "pupil": 5, **eye}), Scene(fov=2))
