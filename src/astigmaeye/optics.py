"""Focus errors of an eye, from its prescription.

Lens powers are in dioptres and lengths in metres unless a name says otherwise.
"""

from dataclasses import dataclass

import numpy as np

# Dominant wavelengths of the sRGB primaries, in nm.
WAVELENGTHS = (611, 549, 464)


@dataclass(frozen=True)
class Prescription:
    """One eye's prescription. The axis is in degrees, as written by the examiner."""

    sphere: float
    cylinder: float = 0.0
    axis: float = 0.0

    def __post_init__(self):
        if not np.all(np.isfinite([self.sphere, self.cylinder, self.axis])):
            raise ValueError("sphere, cylinder and axis must be finite numbers")
        if not 0 <= self.axis <= 180:
            raise ValueError("axis must be between 0 and 180 degrees")

    def at_cornea(self, vertex_distance):
        """Return the equivalent lens at the cornea for glasses worn at this distance."""

        def move(power):
            return power / (1 - vertex_distance * power)

        sphere = move(self.sphere)
        return Prescription(sphere, move(self.sphere + self.cylinder) - sphere, self.axis)


def _vergence(distance):
    if not distance > 0:
        raise ValueError("distance must be greater than zero")
    return 1 / distance


def accommodation(rx, distance, maximum):
    """Focusing effort that puts the circle of least confusion on the retina.

    The eye can only add power, from zero up to the maximum.
    """
    needed = _vergence(distance) + rx.sphere + rx.cylinder / 2
    return float(np.clip(needed, 0, maximum))


def focus_error(rx, distance, accommodation):
    """Excess power of the eye as a 2x2 matrix, for an object at a distance.

    The prescription must be the one at the cornea. The coordinates are the patient's
    own view: x to their right and y up. Positive values focus in front of the retina.
    """
    # A cylinder has its power across its axis. Axes are written as the examiner sees
    # them when facing the patient, so x changes sign in the patient's view.
    phi = np.radians(rx.axis)
    across = np.array([np.sin(phi), np.cos(phi)])
    correction = rx.sphere * np.eye(2) + rx.cylinder * np.outer(across, across)
    return (accommodation - _vergence(distance)) * np.eye(2) - correction


def chromatic_shift(wavelength_nm, reference_nm=555):
    """Excess power of a typical eye at a wavelength, relative to a reference.

    Thibos et al. (1992), "The chromatic eye".
    """

    def refraction(wavelength):
        return 1.68524 - 633.46 / (wavelength - 214.102)

    return refraction(reference_nm) - refraction(wavelength_nm)
