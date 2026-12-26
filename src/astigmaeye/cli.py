"""Command line: astigmaeye photo.jpg result.png --sphere -1 --cylinder -2 --axis 20 ..."""

import argparse
import io

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .rays import RAY_LIGHT
from .render import Eye, Scene, render


def load_photo(path):
    """Open a photo upright and in sRGB, with its EXIF data."""
    image = ImageOps.exif_transpose(Image.open(path))
    profile = image.info.get("icc_profile")
    if profile and image.mode == "RGB":
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        exif = image.getexif()
        image = ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"))
        image.getexif().update(exif)
        image.getexif().get_ifd(0x8769).update(exif.get_ifd(0x8769))
    return image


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
        "--rays",
        type=int,
        metavar="NUMBER",
        help="add the rays that a made-up typical eye sees around lights; each number is a "
        "different eye, and astigmaeye-gallery draws a sheet to choose from",
    )
    add(
        "--scan",
        nargs=2,
        metavar=("FILE", "MM"),
        help="add your own rays from a wavefront scan: a file of Zernike terms, and the pupil "
        "diameter it is for",
    )
    add(
        "--draw-rays",
        nargs=2,
        metavar=("FILE", "DEGREES"),
        help="add rays from a drawing with the light at its centre, and the width it covers",
    )
    add(
        "--ray-light",
        type=float,
        default=RAY_LIGHT,
        help="share of a light that goes into drawn rays (default: %(default)s)",
    )
    add(
        "--needles",
        type=int,
        metavar="NUMBER",
        help="break the glow of --age up into fine needles; each number is a different pattern",
    )
    add(
        "--needle-strength",
        type=float,
        default=1.0,
        help="contrast of --needles; 1 is realistic, but needles are finer than most photos "
        "can show, so 3 to 5 may look closer to life (default: 1)",
    )
    add(
        "--draw-needles",
        nargs=2,
        metavar=("FILE", "DEGREES"),
        help="shape the glow of --age after a drawing, as for --draw-rays",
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


def _with_number(parser, pair, option):
    """Split a file and number option. Both are None if the option was not used."""
    if pair is None:
        return None, None
    try:
        return pair[0], float(pair[1])
    except ValueError:
        parser.error(f"{option} needs a file and then a number")


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    scan, scan_pupil = _with_number(parser, args.scan, "--scan")
    drawn_rays, drawn_rays_width = _with_number(parser, args.draw_rays, "--draw-rays")
    drawn_needles, drawn_needles_width = _with_number(parser, args.draw_needles, "--draw-needles")
    darker_photo, darker_stops = _with_number(parser, args.darker_photo, "--darker-photo")
    if args.save_depth and not args.depth:
        parser.error("--save-depth needs --depth")

    eye = Eye(
        sphere=args.sphere,
        cylinder=args.cylinder,
        axis=args.axis,
        pupil=args.pupil,
        vertex=args.vertex,
        max_accommodation=args.max_accommodation,
        rays=args.rays,
        scan=scan,
        scan_pupil=scan_pupil,
        drawn_rays=drawn_rays,
        drawn_rays_width=drawn_rays_width,
        ray_light=args.ray_light,
        age=args.age,
        eye_colour=args.eye_colour,
        needles=args.needles,
        needle_strength=args.needle_strength,
        drawn_needles=drawn_needles,
        drawn_needles_width=drawn_needles_width,
        chromatic=args.chromatic,
    )
    try:
        scene = Scene(
            fov=args.fov,
            distance=args.distance,
            depth=args.depth,
            known_distance=args.known_distance,
            focus=args.focus,
            lights=args.lights,
            darker_photo=load_photo(darker_photo) if darker_photo else None,
            darker_stops=darker_stops,
        )
        result = render(load_photo(args.input), eye, scene)
    except ImportError:
        parser.error("--depth estimate needs: pip install 'astigmaeye[depth]'")
    except (ValueError, OSError) as problem:
        parser.error(str(problem))

    result.image.save(args.output)
    if args.save_depth:
        np.save(args.save_depth, result.depth)
    if result.light_share is not None:
        print(f"lights cover {result.light_share:.2%} of the photo")
    print(f"field of view {result.fov:.1f} degrees, accommodation {result.accommodation:.2f} D")
    print(f"looking at {result.focus:.2f} m, where:")
    small, large = result.errors
    print(f"focus error {small:+.2f} D and {large:+.2f} D in the two main directions")
    print(f"blur {result.blur[0]:.0f} by {result.blur[1]:.0f} arcminutes")
