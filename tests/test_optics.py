import numpy as np
import pytest

from astigmaeye.optics import Prescription, accommodation, chromatic_shift, focus_error


def test_vertex_distance_matches_study_table():
    # Table II of the SIBGRAPI 2016 study: +1 D and -1 D lenses 10 mm from the eye.
    assert Prescription(1.0).at_cornea(0.010).sphere == pytest.approx(1.0101, abs=1e-4)
    assert Prescription(-1.0).at_cornea(0.010).sphere == pytest.approx(-0.9901, abs=1e-4)


def test_vertex_distance_applies_to_each_meridian():
    rx = Prescription(-4.0, -2.0, 30).at_cornea(0.012)
    assert rx.sphere == pytest.approx(-4 / 1.048)
    assert rx.sphere + rx.cylinder == pytest.approx(-6 / 1.072)
    assert rx.axis == 30


def test_plus_and_minus_cylinder_notation_describe_the_same_eye():
    a = focus_error(Prescription(-1.0, -2.0, 20), 3.0, 0.0)
    b = focus_error(Prescription(-3.0, 2.0, 110), 3.0, 0.0)
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_myope_is_in_focus_at_the_far_point():
    np.testing.assert_allclose(focus_error(Prescription(-2.0), 0.5, 0.0), 0, atol=1e-12)


def test_with_the_rule_myopic_cylinder_defocuses_only_the_vertical_meridian():
    error = focus_error(Prescription(0, -2.0, 180), np.inf, 0.0)
    np.testing.assert_allclose(error, [[0, 0], [0, 2.0]], atol=1e-12)


def test_oblique_axis_is_mirrored_into_the_patients_view():
    # The examiner faces the patient. For axis 45 they see the power meridian at 135
    # degrees, up and to their left, which is up and to the patient's right.
    error = focus_error(Prescription(0, -2.0, 45), np.inf, 0.0)
    up_right, up_left = np.array([1, 1]) / 2**0.5, np.array([-1, 1]) / 2**0.5
    assert up_right @ error @ up_right == pytest.approx(2.0)
    assert up_left @ error @ up_left == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "rx, distance, limit, expected",
    [
        (Prescription(0), np.inf, 8, 0),
        (Prescription(0), 0.5, 8, 2),
        (Prescription(0), 0.25, 1, 1),  # presbyope: runs out of focusing power
        (Prescription(2), np.inf, 8, 2),  # hyperope focuses through the error
        (Prescription(-3), np.inf, 8, 0),  # myope cannot relax any further
        (Prescription(1, -2, 0), 0.5, 8, 2),  # circle of least confusion
    ],
)
def test_accommodation(rx, distance, limit, expected):
    assert accommodation(rx, distance, limit) == pytest.approx(expected)


def test_chromatic_shift_makes_blue_myopic_and_red_hyperopic():
    # Thibos et al. 1992: about 2 D between 400 and 700 nm.
    assert chromatic_shift(555) == pytest.approx(0)
    assert chromatic_shift(450) > 0 > chromatic_shift(650)
    assert 1.9 < chromatic_shift(400) - chromatic_shift(700) < 2.2


@pytest.mark.parametrize("bad", [{"sphere": np.nan}, {"sphere": 0, "axis": 181}])
def test_rejects_invalid_prescription(bad):
    with pytest.raises(ValueError):
        Prescription(**bad)
