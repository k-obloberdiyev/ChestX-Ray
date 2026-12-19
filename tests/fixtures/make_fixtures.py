"""Generate synthetic grayscale chest-X-ray-like PNGs for tests.

Three are 512x512; two are non-square (portrait, landscape) to exercise the center crop.

They contain no patient data: a bright body field with two dark ellipses (lungs) and a
brighter vertical band (mediastinum), plus noise. Run: python tests/fixtures/make_fixtures.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 512
NON_SQUARE = [(640, 512), (512, 640)]  # (height, width)
OUT_DIR = Path(__file__).parent


def make_fixture(seed: int, height: int = SIZE, width: int = SIZE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.full((height, width), 170.0)
    for cx in (width * 0.32, width * 0.68):  # left and right lung
        cx += rng.uniform(-10, 10)
        cy = height * 0.48 + rng.uniform(-10, 10)
        inside = ((xx - cx) / (width * 0.14)) ** 2 + ((yy - cy) / (height * 0.28)) ** 2 < 1
        img[inside] = 60
    img[:, int(width * 0.46):int(width * 0.54)] += 40  # mediastinum
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    for i in range(3):
        Image.fromarray(make_fixture(i), mode="L").save(OUT_DIR / f"synthetic_{i}.png")
    for i, (h, w) in enumerate(NON_SQUARE, start=3):
        Image.fromarray(make_fixture(i, h, w), mode="L").save(OUT_DIR / f"synthetic_{i}.png")
