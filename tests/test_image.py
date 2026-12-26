import numpy as np
import pytest
from PIL import Image, ImageCms

from astigmaeye.cli import load_photo, main
from astigmaeye.image import field_of_view, linear_to_srgb, simulate, srgb_to_linear
from astigmaeye.optics import Prescription

ARCMIN = np.pi / 180 / 60


def test_srgb_round_trip():
    values = np.linspace(0, 1, 256)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(values)), values, atol=1e-6)
    assert srgb_to_linear(np.array(0.5)) == pytest.approx(0.21404, abs=1e-4)


def test_flat_image_is_unchanged_up_to_the_edges():
    image = np.full((40, 60, 3), 0.3)
    out = simulate(image, Prescription(-3, -1, 20), 4.0, np.inf, ARCMIN)
    np.testing.assert_allclose(out, 0.3, atol=1e-6)


def test_vertical_defocus_blurs_horizontal_lines_and_spares_vertical_lines():
    rx = Prescription(0, -2, 180)
    lines = np.zeros((101, 101, 3))
    lines[:, 50] = 1
    vertical = simulate(lines, rx, 3.0, np.inf, ARCMIN)
    horizontal = simulate(lines.transpose(1, 0, 2), rx, 3.0, np.inf, ARCMIN)
    assert vertical[50, 50, 1] > 5 * horizontal[50, 50, 1]


def test_chromatic_option_blurs_blue_more_for_a_myope():
    dot = np.zeros((101, 101, 3))
    dot[50, 50] = 1
    out = simulate(dot, Prescription(-1), 4.0, np.inf, ARCMIN, chromatic=True)
    assert out[50, 50, 0] > out[50, 50, 1] > out[50, 50, 2]


def test_field_of_view_from_exif_focal_length():
    # A 36 mm wide full frame behind a 35 mm-equivalent 50 mm lens. 3:2 frame.
    image = Image.new("RGB", (300, 200))
    exif = image.getexif()
    exif.get_ifd(0x8769)[0xA405] = 50
    assert field_of_view(image) == pytest.approx(np.degrees(2 * np.arctan(36 / 100)), abs=0.01)


def test_field_of_view_is_unknown_without_exif():
    assert field_of_view(Image.new("RGB", (30, 20))) is None


def test_cli_writes_a_blurred_image(tmp_path, capsys):
    source, target = tmp_path / "in.png", tmp_path / "out.png"
    pixels = np.zeros((80, 120, 3), np.uint8)
    pixels[:, 60:] = 255
    Image.fromarray(pixels).save(source)
    main([str(source), str(target), "--sphere", "-3", "--pupil", "4", "--fov", "2"])
    out = np.asarray(Image.open(target))
    assert out.shape == pixels.shape
    assert 0 < out[40, 58, 0] < 255
    assert "accommodation" in capsys.readouterr().out


def test_cli_needs_a_field_of_view(tmp_path):
    source = tmp_path / "in.png"
    Image.new("RGB", (30, 20)).save(source)
    with pytest.raises(SystemExit):
        main([str(source), str(tmp_path / "out.png"), "--sphere", "-1", "--pupil", "4"])


def test_clock_dial_follows_the_opticians_rule_of_30():
    # On a clock dial, the hour of the sharpest line times 30 is the minus-cylinder axis.
    # Axis 30 therefore keeps the 1 o'clock line, 30 degrees right of vertical.
    r = np.arange(-60, 61)
    x, down = np.meshgrid(r, r)
    peaks = {}
    for hour in (1, 2, 4, 5, 11, 12):
        angle = np.radians(30 * hour)
        distance = x * np.cos(angle) + down * np.sin(angle)
        line = np.repeat(np.exp(-(distance**2) / 2)[..., None], 3, axis=2)
        out = simulate(line, Prescription(0, -2, 30), 4.0, np.inf, ARCMIN)
        peaks[hour] = out[60, 60, 1]
    assert max(peaks, key=peaks.get) == 1


def test_field_of_view_survives_a_colour_profile(tmp_path):
    path = tmp_path / "phone.jpg"
    image = Image.new("RGB", (300, 200), "gray")
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA405] = 50
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image.save(path, exif=exif, icc_profile=profile)
    expected = np.degrees(2 * np.arctan(36 / 100))
    assert field_of_view(load_photo(path)) == pytest.approx(expected, abs=0.01)
