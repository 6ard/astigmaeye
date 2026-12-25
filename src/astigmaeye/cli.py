"""Command line: astigmaeye photo.jpg result.png --sphere -1 --cylinder -2 --axis 20 ..."""

import argparse
import io

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .image import field_of_view, linear_to_srgb, pixel_angle, simulate, srgb_to_linear
from .optics import Prescription, accommodation, focus_error


def _load(path):
    image = ImageOps.exif_transpose(Image.open(path))
    fov = field_of_view(image)
    profile = image.info.get("icc_profile")
    if profile and image.mode == "RGB":
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        image = ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"))
    return image.convert("RGB"), fov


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

    try:
        rx = Prescription(args.sphere, args.cylinder, args.axis).at_cornea(args.vertex / 1000)
        effort = accommodation(rx, args.distance, args.max_accommodation)
    except ValueError as problem:
        parser.error(str(problem))
    errors = np.linalg.eigvalsh(focus_error(rx, args.distance, effort)).round(2) + 0.0
    pixel = pixel_angle(image.width, fov)

    linear = srgb_to_linear(np.asarray(image, np.float32) / 255).astype(np.float32)
    result = simulate(
        linear, rx, args.pupil, args.distance, pixel, args.max_accommodation, args.chromatic
    )
    Image.fromarray(np.uint8(linear_to_srgb(result) * 255 + 0.5)).save(args.output)

    arcmin = np.abs(errors) * args.pupil * 1e-3 / np.radians(1 / 60)
    print(f"field of view {fov:.1f} degrees, accommodation {effort:.2f} D")
    print(f"focus error {errors[0]:+.2f} D and {errors[1]:+.2f} D in the two main directions")
    print(f"blur {arcmin[0]:.0f} by {arcmin[1]:.0f} arcminutes")
