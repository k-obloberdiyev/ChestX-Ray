"""Turning a Series into pictures: display windows, slice PNGs and MedGemma's RGB slices.

A CT voxel spans about -1000..+3000 Hounsfield units but a screen shows 256 grey levels, so a "window"
picks the range that matters (lung, soft tissue, bone) and stretches it to black..white. MR has no
absolute units, so it gets a per-series stretch instead ("auto").
"""
import numpy as np
from PIL import Image

from cxr.volume.series import Series, load_config


def window(pixels: np.ndarray, center: float, width: float) -> np.ndarray:
    """Values in [center - width/2, center + width/2] -> 0..255, clipped outside. Returns uint8."""
    p = np.asarray(pixels, np.float32)
    if width <= 0:
        return np.zeros(p.shape, np.uint8)
    scaled = (p - (center - width / 2)) * (255 / width)
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def presets_for(series: Series, cfg: dict | None = None) -> list[str]:
    """Preset names for this series, the default first. CT: lung, mediastinum, bone (brain first for a head);
    MR: auto."""
    cfg = cfg if cfg is not None else load_config()
    p = cfg["presets"]
    if series.modality == "MR":
        return list(p["mr"])
    return list(p["ct_head"] if series.body_part in cfg["head_body_parts"] else p["ct"])


def preset(series: Series, name: str, cfg: dict | None = None) -> np.ndarray:
    """The whole volume in a named preset -> uint8 (z, y, x)."""
    cfg = cfg if cfg is not None else load_config()
    return window(series.pixels, *_center_width(series, name, cfg))


def render_slice(series: Series, i: int, preset_name: str, size: int | None = None,
                 cfg: dict | None = None) -> Image.Image:
    """Slice i in a preset as a grayscale image. With `size`, the longer side becomes `size` pixels and the
    aspect ratio follows the physical pixel spacing (so non-square pixels are not squashed)."""
    cfg = cfg if cfg is not None else load_config()
    img = Image.fromarray(window(_slice(series, i), *_center_width(series, preset_name, cfg)))
    if size:
        h_mm, w_mm = img.height * series.spacing[1], img.width * series.spacing[2]
        scale = size / max(h_mm, w_mm)
        img = img.resize((max(1, round(w_mm * scale)), max(1, round(h_mm * scale))), Image.Resampling.LANCZOS)
    return img


def medgemma_rgb(series: Series, i: int, cfg: dict | None = None) -> Image.Image:
    """Slice i as MedGemma 1.5 expects it, an RGB image at the slice's own size.

    CT: MedGemma 1.5 was trained on CT slices with a different window in each colour channel (technical
    report, section 2.3.1): red -1024..1024 HU (air to bone), green -135..215 HU (soft tissue), blue 0..80 HU
    (brain). One image then carries what a radiologist sees by switching between three windows, and the input
    matches the training data. MR: the per-series percentile stretch, the same grey in all three channels.
    """
    cfg = cfg if cfg is not None else load_config()
    sl = _slice(series, i)
    if series.modality == "CT":
        rgb = np.stack([window(sl, w["center"], w["width"]) for w in cfg["medgemma"]["ct_rgb"]], axis=-1)
    else:
        rgb = np.repeat(window(sl, *_mr_center_width(series, cfg))[..., None], 3, axis=-1)
    return Image.fromarray(rgb)


def pick_slices(n: int, max_slices: int) -> list[int]:
    """Up to max_slices indices out of n, equally spaced with both ends included, so the model sees the whole
    organ rather than its middle. All n when n <= max_slices."""
    if max_slices < 1:
        raise ValueError("max_slices must be at least 1")
    if n <= max_slices:
        return list(range(n))
    if max_slices == 1:
        return [n // 2]
    # n > max_slices, so the step is above 1 and the rounded indices are all different.
    return [int(k) for k in np.rint(np.linspace(0, n - 1, max_slices))]


def _slice(series: Series, i: int) -> np.ndarray:
    if not 0 <= i < series.n_slices:
        raise IndexError(f"slice {i} is outside 0..{series.n_slices - 1}")
    return series.pixels[i]


def _center_width(series: Series, name: str, cfg: dict) -> tuple[float, float]:
    if name not in presets_for(series, cfg):
        raise ValueError(f"Unknown preset {name!r} for {series.modality}: use one of {presets_for(series, cfg)}.")
    if name == "auto":
        return _mr_center_width(series, cfg)
    w = cfg["windows"][name]
    return w["center"], w["width"]


def _mr_center_width(series: Series, cfg: dict) -> tuple[float, float]:
    # MR intensities depend on scanner, coil and sequence, so no fixed window fits every series. The 0.5-99.5
    # percentile stretch maps the darkest and brightest 0.5% to black and white: those extremes are mostly noise
    # and a few very bright voxels (fat, vessels), which in a min-max stretch would squash the brain into a narrow
    # grey band. One stretch for the whole series keeps the brightness the same from slice to slice.
    s = cfg["mr"]["percentile_stride"]
    lo, hi = (float(v) for v in np.percentile(series.pixels[::s, ::s, ::s], cfg["mr"]["percentiles"]))
    return (lo + hi) / 2, hi - lo

