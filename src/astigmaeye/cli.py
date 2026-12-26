"""Command line: astigmaeye photo.jpg result.png --sphere -1 --cylinder -2 --axis 20 ..."""

import argparse
import io

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .estimate import estimate_depth, load_network, scale_to_known
from .flaws import typical_eye
from .glare import add_glare
from .image import (
    field_of_view,
    linear_to_srgb,
    pixel_angle,
    ray_length,
    simulate,
    srgb_to_linear,
)
from .lights import brighten_lights, light_share, merge_darker
from .optics import Prescription, accommodation, focus_error


def _load(path):
    image = ImageOps.exif_transpose(Image.open(path))
    fov = field_of_view(image)
    profile = image.info.get("icc_profile")
    if profile and image.mode == "RGB":
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        image = ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"))
    return image.convert("RGB"), fov


def _load_depth(path, size):
    depth = np.load(path)
    if depth.ndim != 2 or not np.all(depth > 0):
        raise ValueError("the depth map must be a 2D array of positive distances")
    resized = Image.fromarray(depth.astype(np.float32)).resize(size, Image.Resampling.NEAREST)
    return np.asarray(resized, float)


def _parser():
    parser = argparse.ArgumentParser(
        prog="astigmaeye", description="Show how a photo looks to an eye without its glasses."
    )
    add = parser.add_argument
    add("input")
    add("output")
    add("--sphere", type=float, required=True, help="SPH on the prescription, in dioptres")
    add("--cylinder", type=float, default=0.0, help="CYL, in dioptres")
    add("--axis", type=float, default=0.0, help="AXIS, in degrees, as written")
    add(
        "--pupil",
        type=float,
        required=True,
        help="pupil diameter in mm; roughly 2-3 in sunlight, 3-5 indoors, 5-8 at night",
    )
    add(
        "--distance",
        type=float,
        default=np.inf,
        help="distance to the scene in metres (default: far away)",
    )
    add(
        "--depth",
        help="use a distance for each pixel instead of --distance: 'estimate' to have an AI "
        "model work them out, or a .npy array of metres straight ahead",
    )
    add(
        "--known-distance",
        nargs=3,
        type=float,
        metavar=("COLUMN", "ROW", "METRES"),
        help="a pixel of the photo and its measured distance, to correct the scale of --depth",
    )
    add("--save-depth", help="write the distances that were used to this .npy file")
    add(
        "--focus",
        type=float,
        help="distance in metres that the eye looks at (default: the centre of the photo)",
    )
    add(
        "--fov",
        type=float,
        help="horizontal field of view of the photo in degrees (default: from its EXIF data)",
    )
    add(
        "--vertex",
        type=float,
        default=12.0,
        help="distance from glasses to eye in mm; 0 for a contact lens prescription (default: 12)",
    )
    add(
        "--max-accommodation",
        type=float,
        default=8.0,
        help="how far the eye can focus up close, in dioptres; falls with age, to about 1 "
        "by 60 (default: 8)",
    )
    add(
        "--lights",
        type=float,
        metavar="TIMES",
        help="treat the nearly white parts of the photo as lights this many times brighter; "
        "street lamps and headlights at night are hundreds to thousands",
    )
    add(
        "--darker-photo",
        nargs=2,
        metavar=("FILE", "STOPS"),
        help="recover the lights from a second photo from a tripod, taken this many stops darker",
    )
    add(
        "--flaws",
        type=int,
        metavar="NUMBER",
        help="add the small flaws of a made-up typical eye, which give lights their rays; "
        "each number is a different eye",
    )
    add(
        "--age",
        type=float,
        help="add the glow around lights from scatter inside an eye of this age",
    )
    add(
        "--eye-colour",
        type=float,
        default=0.5,
        help="for the glow: 0 very dark, 0.5 brown, 1 blue-green (default: 0.5)",
    )
    add(
        "--chromatic",
        action="store_true",
        help="add the eye's colour fringes; leave off for pictures people will look at, "
        "because their own eyes add them again",
    )
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    image, exif_fov = _load(args.input)
    fov = args.fov or exif_fov
    if fov is None:
        parser.error("the photo does not record its field of view, so pass --fov")
    if not 0 < fov < 180:
        parser.error("--fov must be between 0 and 180")
    if not 1 <= args.pupil <= 10:
        parser.error("--pupil must be between 1 and 10 mm")
    if args.vertex < 0 or args.max_accommodation < 0:
        parser.error("--vertex and --max-accommodation cannot be negative")

    pixel = pixel_angle(image.width, fov)
    if args.lights is not None and args.lights < 1:
        parser.error("--lights must be at least 1")
    if args.lights and args.darker_photo:
        parser.error("use either --lights or --darker-photo")
    if args.darker_photo:
        try:
            stops = float(args.darker_photo[1])
        except ValueError:
            parser.error("--darker-photo needs a file and a number of stops")
    if args.flaws is not None and args.flaws < 0:
        parser.error("--flaws must be zero or more")
    if args.age is not None and not 0 <= args.age <= 110:
        parser.error("--age must be between 0 and 110")
    if (args.known_distance or args.save_depth) and not args.depth:
        parser.error("--known-distance and --save-depth need --depth")

    try:
        rx = Prescription(args.sphere, args.cylinder, args.axis).at_cornea(args.vertex / 1000)
        distance = args.distance
        if args.depth:
            if args.depth == "estimate":
                try:
                    network = load_network()
                except ImportError:
                    parser.error("--depth estimate needs: pip install 'astigmaeye[depth]'")
                distance = estimate_depth(image, pixel, network)
            else:
                distance = _load_depth(args.depth, image.size)
            distance = ray_length(distance, pixel)
            if args.known_distance:
                column, row, metres = args.known_distance
                distance = scale_to_known(distance, int(column), int(row), metres)
            if args.save_depth:
                np.save(args.save_depth, distance / ray_length(np.ones_like(distance), pixel))
        focus = args.focus
        if focus is None:
            focus = distance[image.height // 2, image.width // 2] if args.depth else distance
        effort = accommodation(rx, focus, args.max_accommodation)
    except ValueError as problem:
        parser.error(str(problem))
    errors = np.linalg.eigvalsh(focus_error(rx, focus, effort)).round(2) + 0.0

    linear = srgb_to_linear(np.asarray(image, np.float32) / 255).astype(np.float32)
    if args.lights or args.darker_photo:
        print(f"lights cover {light_share(linear):.2%} of the photo")
    if args.darker_photo:
        darker = np.asarray(_load(args.darker_photo[0])[0], np.float32) / 255
        if darker.shape != linear.shape:
            parser.error("the darker photo must have the same size as the first one")
        linear = merge_darker(linear, srgb_to_linear(darker), stops)
    elif args.lights:
        linear = brighten_lights(linear, args.lights)
    linear = linear.astype(np.float32)

    result = simulate(
        linear,
        rx,
        args.pupil,
        distance,
        pixel,
        focus,
        args.max_accommodation,
        args.chromatic,
        flaws=None if args.flaws is None else typical_eye(args.flaws),
    )
    if args.age is not None:
        result = add_glare(result, pixel, args.age, args.eye_colour)
    Image.fromarray(np.uint8(linear_to_srgb(result) * 255 + 0.5)).save(args.output)

    arcmin = np.abs(errors) * args.pupil * 1e-3 / np.radians(1 / 60)
    print(f"field of view {fov:.1f} degrees, accommodation {effort:.2f} D")
    print(f"looking at {focus:.2f} m, where:")
    print(f"focus error {errors[0]:+.2f} D and {errors[1]:+.2f} D in the two main directions")
    print(f"blur {arcmin[0]:.0f} by {arcmin[1]:.0f} arcminutes")
