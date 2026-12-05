"""Generate synthetic 512x512 grayscale chest-X-ray-like PNGs for tests.

They contain no patient data: a bright body field with two dark ellipses (lungs) and a
brighter vertical band (mediastinum), plus noise. Run: python tests/fixtures/make_fixtures.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = 512
OUT_DIR = Path(__file__).parent


def make_fixture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    img = np.full((SIZE, SIZE), 170.0)
    for cx in (SIZE * 0.32, SIZE * 0.68):  # left and right lung
        cx += rng.uniform(-10, 10)
        cy = SIZE * 0.48 + rng.uniform(-10, 10)
        inside = ((xx - cx) / (SIZE * 0.14)) ** 2 + ((yy - cy) / (SIZE * 0.28)) ** 2 < 1
        img[inside] = 60
    img[:, int(SIZE * 0.46):int(SIZE * 0.54)] += 40  # mediastinum
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    for i in range(3):
        Image.fromarray(make_fixture(i), mode="L").save(OUT_DIR / f"synthetic_{i}.png")
