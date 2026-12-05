"""Regenerate the Maria ASCII-art logo from a photo of Maria Goeppert Mayer.

Usage:
    python make_ascii_logo.py PHOTO [--width 100] [--light]

The photo is the 491x623 portrait used for the logo. A hand-drawn polygon
masks out the blackboard so only her head and shoulders remain. By default
bright tones map to dense characters (for dark backgrounds); --light flips
that for light backgrounds.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

RAMP = " .:-=+*#%@"
# Head-and-shoulders outline, in pixels of the original photo.
OUTLINE = [(0, 330), (0, 262), (28, 245), (14, 205), (8, 150), (22, 100),
           (55, 42), (105, 10), (165, 4), (212, 28), (238, 68), (250, 110),
           (246, 160), (236, 205), (222, 235), (290, 248), (355, 268),
           (400, 300), (420, 330)]
CROP = (0, 0, 420, 330)


def ascii_logo(photo, width=100, light=False):
    im = Image.open(photo).convert("L").crop(CROP)
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).polygon(OUTLINE, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(3))
    im = ImageOps.autocontrast(im, cutoff=1).filter(
        ImageFilter.UnsharpMask(radius=4, percent=120, threshold=2))
    w, h = im.size
    height = int(h / w * width * 0.5)  # terminal cells are ~2x taller than wide
    a = np.asarray(im.resize((width, height), Image.LANCZOS)) / 255.0
    m = np.asarray(mask.resize((width, height), Image.LANCZOS)) / 255.0
    density = (1 - a if light else a) * (m > 0.5)
    rows = ["".join(" " if v <= 0 else RAMP[min(int(v * len(RAMP)), len(RAMP) - 1)]
                    for v in row).rstrip() for row in density]
    return "\n".join(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("photo")
    p.add_argument("--width", type=int, default=100)
    p.add_argument("--light", action="store_true")
    args = p.parse_args()
    print(ascii_logo(args.photo, args.width, args.light))
