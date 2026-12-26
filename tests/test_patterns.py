import numpy as np
import pytest
from PIL import Image

from astigmaeye.cli import main
from astigmaeye.flaws import read_scan
from astigmaeye.gallery import main as gallery
from astigmaeye.glare import add_glare
from astigmaeye.needles import drawn_needles, typical_needles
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


def cross_drawing(path, background, ink):
    image = np.full((201, 201), background, np.uint8)
    image[99:102, 100:] = ink  # one ray, to the right
    Image.fromarray(image).save(path)


@pytest.mark.parametrize("background, ink", [(255, 0), (0, 255)])
def test_drawn_ray_points_the_way_it_was_drawn(tmp_path, background, ink):
    path = tmp_path / "ray.png"
    cross_drawing(path, background, ink)
    kernel = ray_kernel(read_drawing(path), width_degrees=2, pixel=ARCMIN)
    half = len(kernel) // 2
    assert half == pytest.approx(60, abs=1)
    assert kernel.sum() == pytest.approx(1)
    assert kernel[half, half + 30] > 0
    assert kernel[half, half - 30] == pytest.approx(0, abs=1e-9)
    assert kernel[half, half + 10] > kernel[half, half + 40]


def test_drawn_rays_keep_the_amount_of_light(tmp_path):
    path = tmp_path / "ray.png"
    cross_drawing(path, 255, 0)
    photo = np.full((60, 80, 3), 0.25)
    out = add_drawn_rays(photo, photo, read_drawing(path), 1.0, 0.1, ARCMIN)
    np.testing.assert_allclose(out, 0.25)


def test_empty_drawing_is_refused(tmp_path):
    path = tmp_path / "blank.png"
    Image.new("L", (50, 50), "white").save(path)
    with pytest.raises(ValueError):
        read_drawing(path)


def lamp(needles):
    pixel = 0.5 * ARCMIN
    image = np.zeros((481, 481, 3))
    image[240, 240] = 1e5
    out = add_glare(image, pixel, 25, 0.5, needles=needles)
    r = np.arange(-240, 241)
    x, y = np.meshgrid(r, r)
    return out[..., 1], np.hypot(x, y) * 0.5 / 60, np.arctan2(y, x)


def test_needles_only_rearrange_the_glow():
    smooth, angle, _ = lamp(None)
    sharp, _, _ = lamp(typical_needles(3, 6.0))
    ring = (angle > 0.5) & (angle < 1.8)
    assert sharp[ring].sum() == pytest.approx(smooth[ring].sum(), rel=0.05)
    assert (sharp[ring] / smooth[ring]).std() > 0.2
    assert sharp.min() >= 0


def test_needles_point_away_from_the_light():
    from scipy.ndimage import map_coordinates

    sharp, _, _ = lamp(typical_needles(2, 6.0))
    smooth, _, _ = lamp(None)
    ratio = sharp / smooth
    degrees = np.linspace(1.0, 1.6, 73)[:, None] * 120  # 120 pixels per degree
    turn = np.arange(0, 2 * np.pi, 1 / 170)[None]  # steps of about a pixel
    polar = map_coordinates(
        ratio, [240 + degrees * np.sin(turn), 240 + degrees * np.cos(turn)], order=1
    )
    along = np.abs(np.diff(polar, axis=0)).mean()
    around = np.abs(np.diff(polar, axis=1)).mean()
    assert around > 2 * along


def test_stronger_needles_have_more_contrast():
    smooth, angle, _ = lamp(None)
    ring = (angle > 0.5) & (angle < 1.8)
    contrast = [
        (lamp(typical_needles(1, 6.0, strength))[0][ring] / smooth[ring]).std()
        for strength in (0, 1, 3)
    ]
    assert contrast[0] < 0.01
    assert contrast[2] > 2 * contrast[1]


def test_drawn_needles_put_the_glow_where_they_were_drawn(tmp_path):
    path = tmp_path / "needles.png"
    cross_drawing(path, 255, 0)
    out, _, _ = lamp(drawn_needles(read_drawing(path), 3.0))
    smooth, _, _ = lamp(None)
    assert out[240, 340] > 5 * smooth[240, 340]
    assert out[240, 140] < 0.5 * smooth[240, 140]


def test_needles_stay_sharp_when_the_picture_is_blurred():
    source = np.zeros((101, 101, 3))
    source[50, 50] = 1000
    blurred = np.full_like(source, source.sum() / source.size)
    out = add_glare(blurred, ARCMIN, 25, 0.5, source=source)
    assert out[50, 55, 1] > out[50, 95, 1]


def test_render_is_the_same_as_the_command(tmp_path):
    source, target = tmp_path / "in.png", tmp_path / "out.png"
    pixels = np.full((60, 80, 3), 30, np.uint8)
    pixels[28:31, 38:41] = 255
    photo = Image.fromarray(pixels)
    photo.save(source)
    result = render(
        photo,
        Eye(sphere=-1, cylinder=-1, axis=40, pupil=5, rays=2, needles=3, age=30),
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
            "--needles",
            "3",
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
        {"needles": 1},
        {"needles": 1, "drawn_needles": "a.png", "drawn_needles_width": 2, "age": 30},
        {"drawn_rays": "a.png", "age": 30},
        {"rays": 1, "pupil": 9},
    ],
)
def test_options_that_do_not_go_together_are_refused(eye):
    with pytest.raises(ValueError):
        render(Image.new("RGB", (20, 20)), Eye(**{"sphere": 0, "pupil": 5, **eye}), Scene(fov=2))


@pytest.mark.parametrize("kind", ["rays", "needles"])
def test_gallery_shows_numbered_patterns(tmp_path, kind):
    path = tmp_path / "sheet.png"
    gallery([kind, str(path), "--count", "2", "--pupil", "6"])
    sheet = np.asarray(Image.open(path)).astype(int)
    left, right = np.array_split(sheet, 2, axis=1)
    assert np.abs(left[60:] - right[60:, : left.shape[1]]).max() > 50
