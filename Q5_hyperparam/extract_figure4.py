"""Recover rounded Figure 4 summaries from the published vector drawing."""
import csv
from pathlib import Path
import sys

import pymupdf


def extract(path):
    with pymupdf.open(path) as pdf:
        page = pdf[8]
        if "Figure 4" not in page.get_text():
            raise ValueError("Expected Figure 4 on page 9")
        paths = page.get_drawings()
    # Locate the right-hand figure's white background by its aspect ratio.
    start, = [i for i, item in enumerate(paths) if item["rect"].height > 50
              and abs(item["rect"].width / item["rect"].height - 712.8 / 187.2) < .001]
    # Matplotlib path offsets inside this specific drawing. The first path
    # of each panel is its background. Use the outer labeled ticks for scale.
    for name, offset, bottom, top in [("GF", 1, .8, 2.8), ("LF", 42, .9, 1.7), ("FB", 76, 1., 4.)]:
        panel = paths[start + offset:]
        def y(index):
            return panel[index]["rect"].y0

        def value(index):
            return bottom + (y(11)-y(index)) * (top-bottom) / (y(11)-y(15))

        if abs(value(26)-1) > .0001:
            raise ValueError(f"Unexpected baseline in {name}")
        for i, setting in enumerate(["decrease", "increase"]):
            # First four markers are minima and maxima. The six error-bar
            # caps are ordered by setting (decrease, default, increase).
            lo, hi = value(20+2*i), value(23+2*i)
            mean, std = (hi+lo)/2, (hi-lo)/2
            minimum, maximum = value(1+i), value(3+i)
            marker = panel[27+2*i]["rect"]
            center = (marker.y0+marker.y1)/2
            if not minimum <= mean <= maximum or std < 0 or abs(center-(y(20+2*i)+y(23+2*i))/2) > .001:
                raise ValueError(f"Unexpected marker positions for {name} {setting}")
            yield [name, setting, *(f"{v:.3f}" for v in (minimum, maximum, mean, std))]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["parameter", "setting", "min", "max", "mean", "std"])
    writer.writerows(extract(Path(__file__).resolve().parents[1] / "paper/camera-ready.pdf"))
