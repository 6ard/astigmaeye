import numpy as np
import pytest

from astigmaeye.optics import Prescription, focus_error
from astigmaeye.psf import blur_kernel

ARCMIN = np.pi / 180 / 60


def study_psf(rx, pupil_mm, wavelength_nm, pixel, n):
    """PSF by the SIBGRAPI 2016 method: Zernike wavefront, then |FFT(pupil)|^2.

    Independent of the package: the wavefront is in microns and the axis is used as
    written on the prescription, so x points to the examiner's right.
    """
    radius = pupil_mm / 2
    width = wavelength_nm * 1e-6 / pixel  # mm; FFT samples are then one pixel apart
    x = (np.arange(n) - n // 2) * width / n / radius
    x, y = np.meshgrid(x, x)
    s, c, phi = rx.sphere, rx.cylinder, np.radians(rx.axis)
    oblique = radius**2 * c * np.sin(2 * phi) / (4 * 6**0.5)
    defocus = -(radius**2) * (s + c / 2) / (4 * 3**0.5)
    vertical = radius**2 * c * np.cos(2 * phi) / (4 * 6**0.5)
    w = (
        oblique * 6**0.5 * 2 * x * y
        + defocus * 3**0.5 * (2 * (x**2 + y**2) - 1)
        + vertical * 6**0.5 * (x**2 - y**2)
    )
    pupil = (x**2 + y**2 <= 1) * np.exp(2j * np.pi * w / (wavelength_nm * 1e-3))
    psf = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil)))) ** 2
    return psf / psf.sum()


@pytest.mark.parametrize(
    "rx",
    [
        Prescription(0),
        Prescription(-1.0),
        Prescription(1.0),
        Prescription(0, -2.0, 90),
        Prescription(-0.5, -1.0, 30),
    ],
)
def test_matches_study_method(rx):
    pixel = 0.2 * ARCMIN
    # Computed 3 times finer, then added up over each pixel.
    fine = study_psf(rx, 3.0, 550, pixel / 3, 3003)
    reference = fine.reshape(1001, 3, 1001, 3).sum(axis=(1, 3))
    reference = reference[:, ::-1][::-1]  # examiner to patient view, then y down
    kernel = blur_kernel(focus_error(rx, np.inf, 0), 3.0, 550, pixel, stiles_crawford=False)
    half = kernel.shape[0] // 2
    middle = slice(500 - half, 501 + half)
    # Total absolute difference as a share of all the light. Up to 1% is faint light that
    # falls outside the kernel in the study's version and is kept inside it in ours.
    # The study's patient view is mirrored left to right relative to the examiner's.
    assert np.abs(reference[middle, middle] - kernel).sum() < 0.012


def test_perfect_eye_follows_the_diffraction_limit():
    pixel, pupil, wavelength = 0.25 * ARCMIN, 3.0, 550
    kernel = blur_kernel(np.zeros((2, 2)), pupil, wavelength, pixel, stiles_crawford=False)
    mtf = np.abs(np.fft.fft(kernel.sum(axis=0)))
    frequency = np.fft.fftfreq(len(mtf), pixel)
    nu = np.minimum(np.abs(frequency) * wavelength * 1e-9 / (pupil * 1e-3), 1)
    expected = 2 / np.pi * (np.arccos(nu) - nu * np.sqrt(1 - nu**2))
    expected *= np.abs(np.sinc(frequency * pixel))  # pixels add up the light they cover
    np.testing.assert_allclose(mtf, expected, atol=0.005)


def test_large_blur_has_the_size_ray_optics_predicts():
    # A uniform ellipse of full width E*pupil has standard deviation E*pupil/4.
    error = np.array([[2.0, 0], [0, 4.0]])
    kernel = blur_kernel(error, 4.0, 550, ARCMIN, stiles_crawford=False)
    r = np.arange(len(kernel)) - len(kernel) // 2
    for axis, power in ((0, 2.0), (1, 4.0)):
        profile = kernel.sum(axis=axis)
        cumulative = np.cumsum(profile)
        inside = power * 4e-3 / 2 / ARCMIN
        assert profile[np.abs(r) <= inside + 1].sum() == pytest.approx(1, abs=0.03)
        assert np.interp(0.5, cumulative, r) == pytest.approx(-0.5, abs=0.1)
        core = np.abs(r) <= inside + 1
        sd = np.sqrt((profile * r**2)[core].sum() / profile[core].sum())
        assert sd == pytest.approx(inside / 2, rel=0.03)


def test_oblique_blur_runs_up_and_right_for_the_patient_at_axis_45():
    kernel = blur_kernel(focus_error(Prescription(0, -3, 45), np.inf, 0), 4.0, 550, ARCMIN)
    r = np.arange(len(kernel)) - len(kernel) // 2
    x, y_down = np.meshgrid(r, r)
    assert (kernel * x * -y_down).sum() > 0


def test_kernel_conserves_light():
    kernel = blur_kernel(np.diag([1.0, -2.0]), 5.0, 550, ARCMIN)
    assert kernel.sum() == pytest.approx(1)


def test_stiles_crawford_dims_light_from_the_pupil_edge():
    error = np.eye(2) * 4.0
    plain = blur_kernel(error, 6.0, 550, ARCMIN, stiles_crawford=False)
    weighted = blur_kernel(error, 6.0, 550, ARCMIN)
    centre = len(plain) // 2
    box = slice(centre - 8, centre + 9)
    assert weighted[box, box].sum() > 1.1 * plain[box, box].sum()


def test_pixels_never_receive_negative_light():
    # Pixels coarser than the finest detail of the blur used to give false crosses.
    for error in (np.zeros((2, 2)), np.diag([0.2, 1.0])):
        assert blur_kernel(error, 6.0, 550, 2 * ARCMIN).min() > -1e-9
