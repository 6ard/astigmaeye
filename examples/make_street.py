"""Draw the night street used in the README. View it as 25 degrees wide (--fov 25)."""

import sys

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 900, 600


def main(path):
    # Drawn at twice the size, then shrunk, for smooth edges.
    image = Image.new("RGB", (WIDTH * 2, HEIGHT * 2), (9, 11, 20))
    draw = ImageDraw.Draw(image)

    def disc(x, y, radius, colour):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=colour)

    draw.polygon([(0, 1200), (1800, 1200), (1000, 640), (820, 640)], fill=(30, 30, 34))
    for x, y in ((0, 300), (330, 430), (1240, 380), (1530, 250)):
        draw.rectangle((x, y, x + 270, 700), fill=(20, 20, 28))
    for x, y in ((60, 360), (140, 440), (400, 500), (1300, 460), (1600, 330), (1690, 420)):
        draw.rectangle((x, y, x + 34, y + 44), fill=(150, 115, 60))
    for size in (1, 0.6, 0.4, 0.28):
        x, y = 910 - 600 * size, 640 - 460 * size
        draw.line((x, y, x, 640 + 90 * size), fill=(55, 55, 60), width=max(2, int(8 * size)))
        disc(x, y, max(3, int(9 * size)), (255, 236, 190))
    for x in (1010, 1070):
        disc(x, 750, 6, (255, 255, 255))
    for x in (780, 815):
        disc(x, 704, 4, (255, 60, 45))
    image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).save(path)


if __name__ == "__main__":
    main(sys.argv[1])
