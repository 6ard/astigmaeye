"""Draw the test chart used in the README: a clock dial and rows of letters.

The chart is 600 pixels wide. View it as 5 degrees wide (--fov 5), so that one pixel
covers half an arcminute.
"""

import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCALE = 4  # draw large, then shrink, for smooth edges


def main(path):
    image = Image.new("RGB", (600 * SCALE, 400 * SCALE), "white")
    draw = ImageDraw.Draw(image)
    centre = np.array([190, 200]) * SCALE
    for degrees in range(0, 180, 15):
        angle = np.radians(degrees)
        direction = np.array([np.cos(angle), -np.sin(angle)])
        for side in (-1, 1):
            ends = [tuple(centre + side * r * SCALE * direction) for r in (50, 165)]
            draw.line(ends, fill="black", width=4 * SCALE)
    y = 40
    for text, height in (("E H N", 60), ("Z O K C", 40), ("D V S R", 28), ("N H E Z K", 20)):
        font = ImageFont.load_default(height * 1.35 * SCALE)
        draw.text((480 * SCALE, y * SCALE), text, "black", font, anchor="mt")
        y += height + 40
    image.resize((600, 400), Image.Resampling.LANCZOS).save(path)


if __name__ == "__main__":
    main(sys.argv[1])
