import numpy as np
import pytest
from PIL import Image

from astigmaeye.cli import main
from astigmaeye.flaws import typical_eye
from astigmaeye.glare import add_glare, scatter_psf, total_psf
from astigmaeye.image import simulate
from astigmaeye.lights import brighten_lights, merge_darker
from astigmaeye.optics import Prescription
from astigmaeye.psf import blur_kernel

ARCMIN = np.pi / 180 / 60
NO_ERROR = np.zeros((2, 2))


def test_wavefront_slope_moves_light_up_and_right():
    # A slope of (6, 3) arcminutes across the pupil moves the image by just that much.
    kernel = blur_kernel(
        NO_ERROR, 4.0, 550, ARCMIN, wavefront=lambda x, y: (6 * x + 3 * y) * ARCMIN
    )
    middle = len(kernel) // 2
    assert np.unravel_index(kernel.argmax(), kernel.shape) == (middle - 3, middle + 6)


def test_kernel_with_coma_matches_a_direct_fourier_transform():
    def coma(x, y):
        return 0.4e-6 * (3 * (x**2 + y**2) / 9e-6 - 2) * y / 3e-3

    pupil, wavelength, pixel, n = 5e-3, 550e-9, 0.25 * ARCMIN, 1995
    width = wavelength / (pixel / 5)
    r = (np.arange(n) - n // 2) * width / n
    x, y = np.meshgrid(r, r)
    field = (np.hypot(x, y) <= pupil / 2) * np.exp(2j * np.pi / wavelength * coma(x, y))
    psf = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))) ** 2
    psf = (psf / psf.sum())[::-1].reshape(399, 5, 399, 5).sum(axis=(1, 3))
    kernel = blur_kernel(NO_ERROR, 5.0, 550, pixel, stiles_crawford=False, wavefront=coma)
    half = len(kernel) // 2
    middle = slice(199 - half, 199 + half + 1)
    assert np.abs(psf[middle, middle] - kernel).sum() < 0.02


def pupil_points(radius):
    r = np.linspace(-radius, radius, 201)
    x, y = np.meshgrid(r, r)
    inside = np.hypot(x, y) <= radius
    return x[inside], y[inside]


def test_typical_eyes_have_the_published_amount_of_flaws():
    # Salmon and van de Pol 2006: 0.33 microns on average for 2560 eyes, 6 mm pupil.
    rms = [typical_eye(seed).rms for seed in range(300)]
    assert np.mean(rms) == pytest.approx(0.33e-6, rel=0.07)


def test_typical_eye_is_repeatable_and_differs_between_numbers():
    x, y = pupil_points(3e-3)
    np.testing.assert_array_equal(typical_eye(4)(x, y), typical_eye(4)(x, y))
    assert np.abs(typical_eye(4)(x, y) - typical_eye(5)(x, y)).max() > 1e-7


def test_typical_eye_leaves_the_prescription_right_for_a_daylight_pupil():
    x, y = pupil_points(2e-3)
    terms = np.stack([np.ones_like(x), x, y, x**2, x * y, y**2], axis=1)
    fit = np.linalg.lstsq(terms, typical_eye(7)(x, y), rcond=None)[0]
    np.testing.assert_allclose(2 * fit[3:], 0, atol=0.02)  # dioptres


def test_glare_function_accounts_for_all_the_light():
    angle = np.geomspace(1e-5, 90, 200_000)
    ring = 2 * np.pi * np.sin(np.radians(angle)) * np.gradient(np.radians(angle))
    assert np.sum(total_psf(angle, 35, 0.5) * ring) == pytest.approx(1, abs=0.1)


@pytest.mark.parametrize("age", [25, 70])
@pytest.mark.parametrize("angle", [3, 10, 25])
def test_glare_agrees_with_the_simplified_cie_equation(age, angle):
    simplified = 10 / angle**3 + 5 / angle**2 * (1 + (age / 62.5) ** 4)
    assert total_psf(angle, age, 0.0) == pytest.approx(simplified, rel=0.25)


def test_glare_around_a_lamp_follows_the_scatter_function():
    image = np.zeros((101, 101, 3))
    pixel = 6 * ARCMIN
    image[50, 50] = 1000
    out = add_glare(image, pixel, age=30, pigment=0.5)
    expected = 1000 * scatter_psf(30 * 0.1, 30, 0.5) * pixel**2
    assert out[50, 80, 1] == pytest.approx(expected, rel=0.01)
    assert out[50, 50, 1] < 1000


def test_glare_leaves_an_even_scene_alone():
    np.testing.assert_allclose(add_glare(np.full((30, 40, 3), 0.2), ARCMIN, 40, 0.5), 0.2)


def test_lights_get_brighter_and_the_rest_does_not():
    photo = np.full((4, 4, 3), 0.5)
    photo[0, 0] = [1.0, 0.9, 0.6]
    out = brighten_lights(photo, 100)
    np.testing.assert_allclose(out[0, 0], [100, 90, 60])
    np.testing.assert_array_equal(out[1:], photo[1:])


def test_darker_photo_supplies_what_the_first_one_clipped():
    scene = np.array([0.2, 0.7, 3.0, 10.0])[None, :, None] * np.ones(3)
    out = merge_darker(np.clip(scene, 0, 1), np.clip(scene / 16, 0, 1), stops=4)
    np.testing.assert_allclose(out, scene)


def test_flaws_turn_a_lamp_into_an_uneven_star():
    image = np.zeros((151, 151, 3))
    image[75, 75] = 500
    out = simulate(image, Prescription(0), 6.0, np.inf, ARCMIN, flaws=typical_eye(3))[..., 1]
    r = np.arange(-75, 76)
    x, y = np.meshgrid(r, r)
    ring = (np.hypot(x, y) > 5) & (np.hypot(x, y) < 9)
    assert out[ring].std() > 0.3 * out[ring].mean()


def test_cli_night_options(tmp_path, capsys):
    source, plain, night = (tmp_path / n for n in ("in.png", "plain.png", "night.png"))
    pixels = np.full((100, 100, 3), 20, np.uint8)
    pixels[48:52, 48:52] = 255
    Image.fromarray(pixels).save(source)
    options = ["--sphere", "-0.5", "--pupil", "6", "--fov", "3"]
    main([str(source), str(plain), *options])
    main([str(source), str(night), *options, "--lights", "500", "--rays", "1", "--age", "30"])
    plain, night = (np.asarray(Image.open(p))[..., 1].astype(int) for p in (plain, night))
    assert night[5, 5] > plain[5, 5]
    assert (night > 200).sum() > (plain > 200).sum()
    assert "0.16% of the photo" in capsys.readouterr().out


def test_a_vivid_surface_is_not_a_light():
    # Yellow paint next to a lamp clips red but is far from white. A lamp's core is white.
    photo = np.array([[[1.0, 0.55, 0.05], [1.0, 0.95, 0.8]]])
    out = brighten_lights(photo, 100)
    np.testing.assert_array_equal(out[0, 0], photo[0, 0])
    np.testing.assert_allclose(out[0, 1], 100 * photo[0, 1])


def test_a_lamp_near_the_edge_is_not_mirrored_from_outside():
    image = np.zeros((61, 61, 3))
    image[30, 5] = 1000
    out = simulate(image, Prescription(-3), 6.0, np.inf, ARCMIN)[..., 1]
    wide = np.zeros((61, 161, 3))
    wide[30, 55] = 1000
    truth = simulate(wide, Prescription(-3), 6.0, np.inf, ARCMIN)[:, 50:111, 1]
    np.testing.assert_allclose(out, truth, atol=0.01)
