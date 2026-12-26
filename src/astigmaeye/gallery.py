"""Pictures of rays around one bright lamp: numbered ones to choose from, or your own."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .image import linear_to_srgb
from .rays import RAY_LIGHT
from .render import Eye, see

LAMP = 2.0  # arcminutes across
BRIGHTNESS = 3000  # times brighter than white
SHEET_SIDE, SHEET_WIDTH = 260, 1.5  # pixels and degrees of each lamp on a sheet
PREVIEW_SIDE = 700
LABEL = 30
COLUMNS = 6


def lamp_view(eye, side, width):
    """How a small lamp in the dark looks to the eye, as an sRGB picture."""
    pixel = np.radians(width) / side
    finer = 8
    r = (np.arange(side * finer) + 0.5) / finer - side / 2
    disc = np.hypot(r[:, None], r) * pixel <= np.radians(LAMP / 60) / 2
    lamp = disc.reshape(side, finer, side, finer).mean(axis=(1, 3)) * BRIGHTNESS
    linear = np.repeat(lamp[..., None], 3, axis=2).astype(np.float32)
    return Image.fromarray(np.uint8(linear_to_srgb(see(linear, eye, pixel)) * 255 + 0.5))


def sheet(eyes, labels):
    """Arrange one lamp per eye in a grid, with a label above each."""
    columns = min(COLUMNS, len(eyes))
    rows = -(-len(eyes) // columns)
    page = Image.new("RGB", (columns * SHEET_SIDE, rows * (SHEET_SIDE + LABEL)), "black")
    pen = ImageDraw.Draw(page)
    font = ImageFont.load_default(20)
    with ThreadPoolExecutor(4) as pool:
        pictures = list(pool.map(lambda eye: lamp_view(eye, SHEET_SIDE, SHEET_WIDTH), eyes))
    for index, (picture, label) in enumerate(zip(pictures, labels, strict=True)):
        x, y = index % columns * SHEET_SIDE, index // columns * (SHEET_SIDE + LABEL)
        pen.text((x + SHEET_SIDE / 2, y + LABEL / 2), label, "white", font, anchor="mm")
        page.paste(picture, (x, y + LABEL))
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="astigmaeye-rays",
        description="Show the rays around a lamp: a sheet of typical ones to choose from, or a "
        "preview of a drawing.",
    )
    add = parser.add_argument
    add("output")
    add(
        "--drawing",
        nargs=2,
        metavar=("FILE", "DEGREES"),
        help="preview this drawing, whose whole width covers this many degrees",
    )
    add("--ray-light", type=float, default=RAY_LIGHT, help="as for astigmaeye")
    add("--sphere", type=float, default=0.0, help="the prescription, to include its blur")
    add("--cylinder", type=float, default=0.0)
    add("--axis", type=float, default=0.0)
    add("--pupil", type=float, default=6.0, help="pupil diameter in mm (default: 6)")
    add("--first", type=int, default=1, help="number of the first typical eye (default: 1)")
    add("--count", type=int, default=12, help="how many typical eyes to draw (default: 12)")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be at least 1")
    glasses = {
        "sphere": args.sphere,
        "cylinder": args.cylinder,
        "axis": args.axis,
        "pupil": args.pupil,
    }
    try:
        if args.drawing:
            path, width = args.drawing[0], float(args.drawing[1])
            eye = Eye(**glasses, drawn_rays=path, drawn_rays_width=width, ray_light=args.ray_light)
            page = lamp_view(eye, PREVIEW_SIDE, width)
        else:
            numbers = range(args.first, args.first + args.count)
            eyes = [Eye(**glasses, rays=number) for number in numbers]
            page = sheet(eyes, [str(number) for number in numbers])
    except (ValueError, OSError) as problem:
        parser.error(str(problem))
    page.save(args.output)


if __name__ == "__main__":
    main()
