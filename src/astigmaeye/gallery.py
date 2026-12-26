"""Sheets of numbered rays or needles to choose from, each around one bright lamp."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .image import linear_to_srgb
from .render import Eye, see

LABEL = 30


@dataclass(frozen=True)
class View:
    side: int  # pixels
    width: float  # degrees
    lamp: float  # arcminutes across
    brightness: float  # times brighter than white
    columns: int


VIEWS = {
    "rays": View(side=260, width=1.5, lamp=2.0, brightness=3000, columns=6),
    "needles": View(side=400, width=4.0, lamp=0.5, brightness=150_000, columns=4),
}


def lamp_view(eye, view):
    """How a small lamp in the dark looks to the eye, as an sRGB picture."""
    pixel = np.radians(view.width) / view.side
    finer = 8
    r = (np.arange(view.side * finer) + 0.5) / finer - view.side / 2
    disc = np.hypot(r[:, None], r) * pixel <= np.radians(view.lamp / 60) / 2
    lamp = disc.reshape(view.side, finer, view.side, finer).mean(axis=(1, 3)) * view.brightness
    linear = np.repeat(lamp[..., None], 3, axis=2).astype(np.float32)
    return Image.fromarray(np.uint8(linear_to_srgb(see(linear, eye, pixel)) * 255 + 0.5))


def sheet(kind, eyes, labels):
    """Arrange one lamp per eye in a grid, with a label above each."""
    view = VIEWS[kind]
    columns = min(view.columns, len(eyes))
    rows = -(-len(eyes) // columns)
    page = Image.new("RGB", (columns * view.side, rows * (view.side + LABEL)), "black")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(20)
    with ThreadPoolExecutor(4) as pool:
        pictures = list(pool.map(lambda eye: lamp_view(eye, view), eyes))
    for index, (picture, label) in enumerate(zip(pictures, labels, strict=True)):
        x, y = index % columns * view.side, index // columns * (view.side + LABEL)
        draw.text((x + view.side / 2, y + LABEL / 2), label, "white", font, anchor="mm")
        page.paste(picture, (x, y + LABEL))
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="astigmaeye-gallery",
        description="Draw a sheet of numbered rays or needles around a lamp, to choose from.",
    )
    add = parser.add_argument
    add("kind", choices=list(VIEWS))
    add("output")
    add("--sphere", type=float, default=0.0, help="the prescription, to include its blur")
    add("--cylinder", type=float, default=0.0)
    add("--axis", type=float, default=0.0)
    add("--pupil", type=float, default=6.0, help="pupil diameter in mm (default: 6)")
    add("--age", type=float, default=30.0, help="for needles (default: 30)")
    add("--needle-strength", type=float, default=1.0, help="contrast (default: 1)")
    add("--first", type=int, default=1, help="number to start from (default: 1)")
    add("--count", type=int, default=12, help="how many to draw (default: 12)")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be at least 1")
    numbers = range(args.first, args.first + args.count)
    glow = {"age": args.age, "needle_strength": args.needle_strength}
    options = {"rays": lambda n: {"rays": n}, "needles": lambda n: {"needles": n, **glow}}
    eyes = [
        Eye(args.sphere, args.pupil, args.cylinder, args.axis, **options[args.kind](number))
        for number in numbers
    ]
    try:
        page = sheet(args.kind, eyes, [str(number) for number in numbers])
    except ValueError as problem:
        parser.error(str(problem))
    page.save(args.output)
