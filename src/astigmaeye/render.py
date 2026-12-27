"""The whole simulation in one call: a photo, an eye and a scene in, a picture out.

The command line is a thin layer over this, and so can any other interface be. Every
option is a plain field, and every mistake is a ValueError with a message for the user.
"""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .estimate import estimate_depth, load_network, scale_to_known
from .flaws import read_scan, typical_eye
from .glare import add_glare
from .image import field_of_view, linear_to_srgb, pixel_angle, ray_length, simulate, srgb_to_linear
from .lights import brighten_lights, light_share, merge_darker
from .optics import Prescription, accommodation, focus_error
from .rays import RAY_LIGHT, add_drawn_rays, read_drawing


@dataclass
class Eye:
    sphere: float
    pupil: float  # diameter in mm
    cylinder: float = 0.0
    axis: float = 0.0
    vertex: float = 12.0  # mm from glasses to eye
    max_accommodation: float = 8.0
    # Rays around lights, from one of these at most.
    rays: int | None = None  # a numbered typical eye
    scan: str | None = None  # a wavefront scan, with the pupil diameter it is for
    scan_pupil: float | None = None
    drawn_rays: str | None = None  # a drawing, with its width in degrees
    drawn_rays_width: float | None = None
    ray_light: float = RAY_LIGHT  # share of a lamp's light in drawn rays
    # The glow around lights, from the light that an eye of this age scatters.
    age: float | None = None
    eye_colour: float = 0.5
    chromatic: bool = False


@dataclass
class Scene:
    fov: float | None = None  # degrees across the photo; None reads it from the photo
    distance: float = np.inf
    depth: str | np.ndarray | None = None  # "estimate", a .npy file or an array of metres
    known_distance: tuple[float, float, float] | None = None  # column, row, metres
    focus: float | None = None
    lights: float | None = None  # times brighter than white
    darker_photo: Image.Image | None = None
    darker_stops: float | None = None


@dataclass
class View:
    """A photo as light, ready for any eye to look at."""

    linear: np.ndarray
    pixel: float  # radians
    fov: float
    distance: float | np.ndarray  # metres along the line of sight
    focus: float
    light_share: float | None
    depth: np.ndarray | None  # metres straight ahead


@dataclass
class Result:
    image: Image.Image
    fov: float
    accommodation: float
    focus: float
    errors: np.ndarray  # dioptres in the two main directions, at the focus distance
    blur: np.ndarray  # arcminutes, the same
    light_share: float | None
    depth: np.ndarray | None = field(repr=False)  # metres straight ahead


def _check_range(value, low, high, name):
    if value is not None and not low <= value <= high:
        raise ValueError(f"{name} must be between {low:g} and {high:g}")


def _check_eye(eye):
    _check_range(eye.pupil, 1, 10, "the pupil")
    _check_range(eye.vertex, 0, 30, "the distance from glasses to eye")
    _check_range(eye.max_accommodation, 0, 20, "the maximum accommodation")
    _check_range(eye.age, 0, 110, "the age")
    _check_range(eye.eye_colour, 0, 1.2, "the eye colour")
    _check_range(eye.rays, 0, 2**31, "the number of typical rays")
    if sum(option is not None for option in (eye.rays, eye.scan, eye.drawn_rays)) > 1:
        raise ValueError("choose one of typical rays, a scan and drawn rays")
    if eye.drawn_rays is not None and eye.drawn_rays_width is None:
        raise ValueError("drawn rays need the width of the drawing in degrees")
    eye_flaws(eye)


def _check_scene(scene):
    if scene.lights is not None and not scene.lights >= 1:
        raise ValueError("lights must be at least 1 time as bright as white")
    if scene.lights is not None and scene.darker_photo is not None:
        raise ValueError("choose either a brightness for lights or a darker photo")
    if scene.known_distance is not None and scene.depth is None:
        raise ValueError("a known distance needs a depth map to correct")


def eye_flaws(eye):
    """The wavefront flaws an eye was given, or None."""
    if eye.scan is not None:
        flaws, room = read_scan(eye.scan, eye.scan_pupil), 1.02
    elif eye.rays is not None:
        # The typical flaws are known for a 6 mm pupil and hold a little beyond it.
        flaws, room = typical_eye(eye.rays), 1.25
    else:
        return None
    largest = 2000 * flaws.radius * room
    if eye.pupil > largest:
        raise ValueError(f"these rays are only known for pupils up to {largest:.1f} mm")
    return flaws


def see(linear, eye, pixel, distance=np.inf, focus=None):
    """Apply everything the eye does to a linear-light image."""
    rx = Prescription(eye.sphere, eye.cylinder, eye.axis).at_cornea(eye.vertex / 1000)
    result = simulate(
        linear,
        rx,
        eye.pupil,
        distance,
        pixel,
        focus,
        eye.max_accommodation,
        eye.chromatic,
        flaws=eye_flaws(eye),
    )
    if eye.drawn_rays is not None:
        rays = read_drawing(eye.drawn_rays, eye.drawn_rays_width)
        result = add_drawn_rays(result, linear, rays, eye.ray_light, pixel)
    if eye.age is not None:
        result = add_glare(result, pixel, eye.age, eye.eye_colour, linear)
    return result


def _read_depth(depth, photo, pixel):
    if isinstance(depth, str) and depth == "estimate":
        return estimate_depth(photo, pixel, load_network())
    metres = np.load(depth) if isinstance(depth, str) else np.asarray(depth)
    if metres.ndim != 2 or not np.all(metres > 0):
        raise ValueError("the depth map must be a 2D array of positive distances")
    picture = Image.fromarray(metres.astype(np.float32))
    return np.asarray(picture.resize(photo.size, Image.Resampling.NEAREST), float)


def _linear(photo):
    return srgb_to_linear(np.asarray(photo.convert("RGB"), np.float32) / 255).astype(np.float32)


def _shrink(linear, size):
    """Average a linear-light image down to a smaller size, which keeps its light."""
    channels = [
        Image.fromarray(channel).resize(size, Image.Resampling.BOX)
        for channel in np.moveaxis(linear, 2, 0)
    ]
    return np.stack([np.asarray(channel) for channel in channels], axis=2)


def prepare(photo, scene, max_width=None):
    """Turn a photo into the light that reaches the eye.

    With max_width, a wider photo is made smaller, for a quick preview. That is done last,
    since small lights would fade below the level where they are recognised.
    """
    fov = scene.fov or field_of_view(photo)
    if fov is None:
        raise ValueError("the photo does not record its field of view, so it must be given")
    if not 0 < fov < 180:
        raise ValueError("the field of view must be between 0 and 180 degrees")
    _check_scene(scene)
    photo = photo.convert("RGB")
    pixel = pixel_angle(photo.width, fov)

    distance, straight = scene.distance, None
    if scene.depth is not None:
        distance = ray_length(_read_depth(scene.depth, photo, pixel), pixel)
        if scene.known_distance is not None:
            column, row, metres = scene.known_distance
            distance = scale_to_known(distance, int(column), int(row), metres)
        straight = distance / ray_length(np.ones_like(distance), pixel)
    focus = scene.focus
    if focus is None:
        focus = distance if straight is None else distance[photo.height // 2, photo.width // 2]

    linear, share = _linear(photo), None
    if scene.darker_photo is not None:
        if scene.darker_photo.size != photo.size:
            raise ValueError("the darker photo must have the same size as the first one")
        if not scene.darker_stops or not 0 < scene.darker_stops <= 20:
            raise ValueError("the darker photo must be between 0 and 20 stops darker")
        share = light_share(linear)
        linear = merge_darker(linear, _linear(scene.darker_photo), scene.darker_stops)
    elif scene.lights is not None:
        share = light_share(linear)
        linear = brighten_lights(linear, scene.lights)
    linear = linear.astype(np.float32)

    if max_width is not None and photo.width > max_width:
        size = max_width, max(1, round(photo.height * max_width / photo.width))
        linear = _shrink(linear, size)
        pixel = pixel_angle(max_width, fov)
        if straight is not None:
            rows = (np.arange(size[1]) + 0.5) * photo.height / size[1]
            columns = (np.arange(size[0]) + 0.5) * photo.width / size[0]
            nearest = np.ix_(rows.astype(int), columns.astype(int))
            distance, straight = distance[nearest], straight[nearest]
    return View(linear, pixel, fov, distance, float(focus), share, straight)


def show(view, eye):
    """Show how a prepared photo looks to an eye without its glasses."""
    _check_eye(eye)
    seen = see(view.linear, eye, view.pixel, view.distance, view.focus)
    rx = Prescription(eye.sphere, eye.cylinder, eye.axis).at_cornea(eye.vertex / 1000)
    effort = accommodation(rx, view.focus, eye.max_accommodation)
    errors = np.linalg.eigvalsh(focus_error(rx, view.focus, effort)).round(2) + 0.0
    return Result(
        image=Image.fromarray(np.uint8(linear_to_srgb(seen) * 255 + 0.5)),
        fov=view.fov,
        accommodation=effort,
        focus=view.focus,
        errors=errors,
        blur=np.abs(errors) * eye.pupil * 1e-3 / np.radians(1 / 60),
        light_share=view.light_share,
        depth=view.depth,
    )


def render(photo, eye, scene):
    """Show how a photo looks to an eye without its glasses."""
    _check_eye(eye)  # find mistakes in these before the slow work
    return show(prepare(photo, scene), eye)
