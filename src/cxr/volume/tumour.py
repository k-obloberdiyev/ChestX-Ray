"""Brain MRI tumour check: an independent finder for one FLAIR or T1-with-contrast series (experimental).

Raidionics' single-sequence Attention U-Nets (BSD-2-Clause; verdict and honesty rules in docs/MRI_CHECKER.md) run
on the CPU with onnxruntime. One fold of each model is used (94 MB), not the five-fold ensemble, and a cheap rim
filter replaces Raidionics' 87 MB brain-mask model, so expect more false positives than the papers report. Both
models were trained partly on BraTS: a hit on a BraTS / UPENN-GBM study is a wiring check, never an accuracy number.

    find(series) -> [{"kind": "tumour", "slice", "slices", "center", "size_mm", "score", "volume_ml"}, ...]

`find` raises TumourUnavailable (message safe to show) when it cannot say anything: switched off, weights or
onnxruntime missing, not MR, or a sequence it was not trained on. It never turns "cannot run" into "no tumour".
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
from scipy import ndimage, special
from scipy.spatial import ConvexHull, QhullError

from cxr.volume.series import Series, load_config

ROOT = Path(__file__).resolve().parents[3]


class TumourUnavailable(RuntimeError):
    """The check cannot run on this series. The message is safe to show to the user."""


def tumour_config(cfg: dict | None = None) -> dict:
    """The `tumour:` section; `cfg` may be the whole volume config or the section itself."""
    cfg = cfg if cfg is not None else load_config()
    return cfg.get("tumour", cfg)


def sequence_of(series: Series, cfg: dict | None = None) -> str | None:
    """"FLAIR" | "T1C" | None from the series description. In doubt None: a wrong sequence gives wrong findings."""
    words = tumour_config(cfg)["sequence_keywords"]
    desc = f" {series.description.lower().replace('_', ' ').replace('-', ' ')} "

    def says(kind: str) -> bool:
        return any(w in desc for w in words[kind])

    if says("T1"):
        return "T1C" if says("contrast") and not says("no_contrast") else None
    return "FLAIR" if says("FLAIR") else None


def missing(cfg: dict | None = None) -> str | None:
    """Why the check cannot run here (a short reason for the log), or None when it can."""
    tcfg = tumour_config(cfg)
    if not tcfg.get("enabled", False):
        return "switched off"
    if importlib.util.find_spec("onnxruntime") is None:
        return "onnxruntime is not installed"
    try:
        for seq in tcfg["sequences"]:
            _model_path(tcfg, seq)
    except TumourUnavailable:
        return "weights not found (run scripts/fetch_mri_model.py)"
    return None


def find(series: Series, cfg: dict | None = None, sequence: str | None = None, session=None) -> list[dict]:
    """Tumour candidates in one brain MRI series, largest first.

    `sequence` overrides the description match ("FLAIR" | "T1C"); `session` replaces the ONNX model (tests).
    """
    tcfg = tumour_config(cfg)
    if not tcfg.get("enabled", False):
        raise TumourUnavailable("The brain tumour check is switched off.")
    if series.modality != "MR":
        raise TumourUnavailable("The brain tumour check runs on MRI only.")
    seq = sequence or sequence_of(series, tcfg)
    if seq not in tcfg["sequences"]:
        raise TumourUnavailable(f"The brain tumour check needs a series named {' or '.join(tcfg['sequences'])}; this one is not.")
    if series.orientation not in ("axial", ""):  # the mapping to the model's layout assumes axial slices
        raise TumourUnavailable("The brain tumour check needs an axial series.")
    if session is None:
        session = _session(str(_model_path(tcfg, seq)), int(tcfg.get("threads", 0)))
    prob = probability(series, session, tcfg)
    return candidates(prob, series.spacing, head_mask(series.pixels, tcfg), tcfg)


# --- model ----------------------------------------------------------------------------------------------------------

def _model_path(tcfg: dict, seq: str) -> Path:
    env = os.environ.get("AVICENNA_MODELS_DIR")  # as in nodules.py: tests point it at an empty folder
    d = Path(env, "raidionics") if env else Path(tcfg["models_dir"])
    path = (d if d.is_absolute() else ROOT / d) / tcfg["models"][seq]["file"]
    if not path.is_file():
        raise TumourUnavailable("The brain tumour model is not installed (run scripts/fetch_mri_model.py).")
    return path


def _session(path: str, threads: int):
    """A fresh session per call, not cached: onnxruntime keeps its peak working memory (about 2 GB for one
    160^3 patch) in an arena for the session's lifetime, and the app server should not hold that between uploads.
    Loading the 94 MB graph takes well under a second."""
    try:
        import onnxruntime as ort  # the app works without it
    except ImportError:
        raise TumourUnavailable("onnxruntime is not installed, so the brain tumour check cannot run.") from None
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


# --- preprocessing and inference --------------------------------------------------------------------------------------

def head_mask(pixels: np.ndarray, tcfg: dict) -> np.ndarray:
    """Voxels above `background_fraction` of the intensity range, holes filled per slice and in 3D: the head
    (Raidionics' 'minimum' background crop uses the same rule). Per-slice filling closes the ventricles and
    dark tumour cores that touch the skull opening at the top or bottom of the stack."""
    lo, hi = float(pixels.min()), float(pixels.max())
    mask = pixels >= lo + tcfg["background_fraction"] * (hi - lo)
    mask = np.stack([ndimage.binary_fill_holes(s) for s in mask])
    return ndimage.binary_fill_holes(mask)


def probability(series: Series, session, tcfg: dict) -> np.ndarray:
    """Per-voxel tumour probability on the series' own (z, y, x) grid."""
    vol = series.pixels
    prob = np.zeros(vol.shape, np.float32)
    head = head_mask(vol, tcfg)
    if not head.any():
        return prob
    box = tuple(slice(int(i.min()), int(i.max()) + 1) for i in np.nonzero(head))
    crop = vol[box]

    # The models were trained in nibabel's RAS+ layout, array axes (x -> patient right, y -> anterior,
    # z -> superior). A Series is (z feet->head, y front->back, x patient right->left), so flip y and x and
    # transpose; the way back is the exact inverse.
    ras = np.ascontiguousarray(crop[:, ::-1, ::-1].transpose(2, 1, 0), dtype=np.float32)
    sp = np.array(series.spacing[::-1], float)  # (x, y, z) mm
    iso = ndimage.zoom(ras, sp / tcfg["spacing_mm"], order=1)  # first-order spline, as in training

    logits = _sliding_window(normalise(iso, tcfg), session, tcfg)
    p_iso = special.expit(logits)  # the ONNX graphs end before their sigmoid
    p_ras = _resize(p_iso, ras.shape)
    prob[box] = p_ras.transpose(2, 1, 0)[:, ::-1, ::-1]
    return prob


def normalise(vol: np.ndarray, tcfg: dict) -> np.ndarray:
    """Clip to the configured percentiles (MR negatives to 0 first), then z-score the non-zero voxels."""
    v = np.maximum(vol, 0).astype(np.float32)
    lo, hi = np.percentile(v, tcfg["clip_percentiles"])
    v = np.clip(v, lo, hi).astype(np.float32)  # numpy 2 would promote to float64 with the percentiles
    nz = v != 0
    if nz.sum() > 1:
        sd = float(v[nz].std(ddof=1))
        if sd > 0:
            v[nz] = (v[nz] - float(v[nz].mean())) / sd
    return v


def patch_starts(n: int, patch: int, overlap: float) -> list[int]:
    """Patch start positions along one axis of length n >= patch, the last patch flush with the end."""
    step = max(1, round(patch * (1.0 - overlap)))
    starts = list(range(0, max(n - patch, 0) + 1, step))
    if starts[-1] != n - patch:
        starts.append(n - patch)
    return starts


def _sliding_window(vol: np.ndarray, session, tcfg: dict) -> np.ndarray:
    """Logits over the whole volume from patch x patch x patch windows; overlaps keep the maximum (Raidionics)."""
    p = int(tcfg["patch"])
    pads = [((p - n + 1) // 2, (p - n + 1) // 2) if n < p else (0, 0) for n in vol.shape]
    v = np.pad(vol, pads, mode="edge")
    out = np.full(v.shape, -np.inf, np.float32)
    name = session.get_inputs()[0].name
    ov = float(tcfg["overlap"])
    for x in patch_starts(v.shape[0], p, ov):
        for y in patch_starts(v.shape[1], p, ov):
            for z in patch_starts(v.shape[2], p, ov):
                win = (slice(x, x + p), slice(y, y + p), slice(z, z + p))
                pred = session.run(None, {name: np.ascontiguousarray(v[win][None, None], np.float32)})[0][0, 0]
                out[win] = np.maximum(out[win], pred)
    return out[tuple(slice(a, s - b) for (a, b), s in zip(pads, v.shape))]


def _resize(vol: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Linear resize to exactly `shape` (zoom can be one voxel off after rounding: pad or trim)."""
    out = ndimage.zoom(vol, [t / s for t, s in zip(shape, vol.shape)], order=1)
    out = np.pad(out, [(0, max(0, t - s)) for t, s in zip(shape, out.shape)], mode="edge")
    return out[tuple(slice(0, t) for t in shape)].astype(np.float32)


# --- candidates -------------------------------------------------------------------------------------------------------

def candidates(prob: np.ndarray, spacing, head: np.ndarray, tcfg: dict) -> list[dict]:
    """Connected components above the threshold -> contract items, largest first.

    Dropped: under `min_volume_ml`, on fewer than `min_slices` slices, or lying wholly within `rim_mm` of the
    head's surface (scalp, fat and orbits light up on FLAIR; a real brain tumour reaches deeper)."""
    spacing = tuple(float(s) for s in spacing)
    labels, n = ndimage.label(prob >= tcfg["threshold"], structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return []
    voxel_ml = float(np.prod(spacing)) / 1000.0
    items = []
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        comp = labels[box] == i
        z_counts = comp.sum(axis=(1, 2))
        volume_ml = float(comp.sum()) * voxel_ml
        if volume_ml < tcfg["min_volume_ml"] or int((z_counts > 0).sum()) < tcfg["min_slices"]:
            continue
        if _in_rim(head, labels, i, box, spacing, tcfg["rim_mm"]):
            continue
        k = int(np.argmax(z_counts))
        ys, xs = np.nonzero(comp[k])
        zs = np.nonzero(z_counts)[0]
        items.append({
            "kind": "tumour",
            "slice": box[0].start + k,
            "slices": [box[0].start + int(zs[0]), box[0].start + int(zs[-1])],
            "center": [box[0].start + k, box[1].start + round(ys.mean()), box[2].start + round(xs.mean())],
            "box": [box[1].start, box[2].start, box[1].stop, box[2].stop],  # y0, x0, y1, x1 in voxels, over all its slices
            "size_mm": round(largest_diameter(np.argwhere(comp) * np.array(spacing)), 1),
            "score": round(float(prob[box][comp].mean()), 3),  # mean probability inside the component
            "volume_ml": round(volume_ml, 2),
        })
    items.sort(key=lambda d: d["volume_ml"], reverse=True)
    return items[: tcfg["max_items"]]


def _in_rim(head: np.ndarray, labels: np.ndarray, i: int, box: tuple, spacing: tuple, rim_mm: float) -> bool:
    """True if every voxel of component `i` is within `rim_mm` of the head's surface.

    The distance transform runs on the component's box grown by the rim only (a whole-volume one costs 0.6 GB):
    any background voxel within `rim_mm` of the component lies inside that window, so the answer is exact."""
    grow = [int(np.ceil(rim_mm / s)) + 1 for s in spacing]
    win = tuple(slice(max(0, b.start - g), min(n, b.stop + g)) for b, g, n in zip(box, grow, head.shape))
    local = head[win]
    if local.all():  # no background anywhere near: deep inside
        return False
    depth = ndimage.distance_transform_edt(local, sampling=spacing)
    return float(depth[labels[win] == i].max()) <= rim_mm


def largest_diameter(points_mm: np.ndarray) -> float:
    """Largest distance between two voxel centres (mm), over the convex hull's vertices only (fast)."""
    if len(points_mm) < 2:
        return 0.0
    try:
        hull = ConvexHull(points_mm).vertices
    except (QhullError, ValueError):  # a flat or tiny set has no 3D hull: use all its points
        hull = slice(None)
    points_mm = points_mm[hull]
    points_mm = points_mm[:: max(1, len(points_mm) // 1500)]  # caps the pairwise matrix at ~2M distances
    d = points_mm[:, None, :] - points_mm[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())
