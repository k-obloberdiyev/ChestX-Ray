"""Which slices hold the organ: lungs on a chest CT, the head on a brain MRI (no model, CPU, well under a second).

An even spread over the whole scan spends many of MedGemma's slices on the neck, the abdomen or empty slices
above the skull. A cheap mask finds the organ's first and last slice, and the chat spreads its slices there.

- CT: lungs are air (about -1000..-300 HU) *inside* the body. The body is the largest connected block of denser
  voxels; the air around it, and the scanner's padding outside the field of view, reach the image edge within
  their slice, so whatever low-density region does not reach the edge is inside. Bowel gas and air in the table
  or the sinuses can also be inside, so only air blocks comparable in volume to the largest (the lungs) are kept.
- MR, and CT of the head: the head is the largest block brighter than a fraction of the volume's intensity
  range, with its holes (ventricles, sinuses) filled.

The mask is computed on an in-plane subsample (`regions.mask_size`): only areas per slice are needed, and a
128 x 128 grid keeps the labelling about 16x cheaper than on 512 x 512 pixels with the same slice range.
"""
import json
from collections.abc import Iterable

import numpy as np
from scipy import ndimage

from cxr.volume.display import pick_slices
from cxr.volume.series import Series, load_config

# Connects voxels within a slice only (a 3x3 cross in the middle plane): "reaches the image edge" is decided per
# slice, so the top and bottom slices are not counted as edges of the volume.
_IN_PLANE = np.zeros((3, 3, 3), bool)
_IN_PLANE[1] = ndimage.generate_binary_structure(2, 1)


def _subsampled(series: Series, size: int) -> tuple[np.ndarray, int]:
    """(float32 copy at about size x size in-plane, the step). Reads the pixels, never writes to them: they can be
    a read-only memmap of the stored study."""
    step = max(1, -(-max(series.pixels.shape[1:]) // size))  # ceil division
    return np.asarray(series.pixels[:, ::step, ::step], dtype=np.float32), step


def _reaches_edge(region: np.ndarray) -> np.ndarray:
    """Voxels of `region` connected, within their own slice, to the image border."""
    labels, n = ndimage.label(region, _IN_PLANE)
    if n == 0:
        return np.zeros(region.shape, bool)
    edge = np.concatenate([labels[:, 0].ravel(), labels[:, -1].ravel(), labels[:, :, 0].ravel(),
                           labels[:, :, -1].ravel()])
    touching = np.zeros(n + 1, bool)
    touching[edge] = True
    touching[0] = False
    return touching[labels]


def _largest(mask: np.ndarray, keep_fraction: float = 1.0) -> np.ndarray:
    """3D components of mask whose size is at least keep_fraction of the largest (1.0: the largest only)."""
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = sizes >= keep_fraction * sizes.max()
    keep[0] = False
    return keep[labels]


def _is_head(series: Series, cfg: dict) -> bool:
    return series.modality == "MR" or series.body_part in cfg["head_body_parts"]


def _lung_mask(vol: np.ndarray, rc: dict) -> np.ndarray:
    lo, hi = rc["air_hu"]
    dense = vol > hi
    if not dense.any():
        return np.zeros(vol.shape, bool)
    body = _largest(dense)
    inside = ~_reaches_edge(~body)  # the body with everything it encloses in each slice
    air = inside & ~body & (vol >= lo) & (vol <= hi)
    return _largest(air, rc["min_component_fraction"]) if air.any() else air


def _head_mask(vol: np.ndarray, rc: dict, ct: bool) -> np.ndarray:
    if ct:  # anything denser than air: skin, fat, bone, brain
        threshold = rc["lung"]["air_hu"][1]
    else:
        # MR has no absolute units: a fraction of the way from the dark background to the bright tissue. The
        # percentiles come from every 2nd voxel along each axis, which gives the same values and is 8x cheaper.
        lo, hi = np.percentile(vol[::2, ::2, ::2], rc["head"]["percentiles"])
        if hi <= lo:  # a constant volume: nothing stands out
            return np.zeros(vol.shape, bool)
        threshold = lo + rc["head"]["foreground_fraction"] * (hi - lo)
    fg = vol > threshold
    if not fg.any():
        return fg
    return _largest(~_reaches_edge(~fg))  # holes filled per slice, then the head alone


def _small_mask(series: Series, cfg: dict) -> tuple[np.ndarray, int]:
    rc = cfg["regions"]
    vol, step = _subsampled(series, rc["mask_size"])
    if _is_head(series, cfg):
        return _head_mask(vol, rc, ct=series.modality == "CT"), step
    return _lung_mask(vol, rc["lung"]), step


def organ_mask(series: Series, cfg: dict | None = None) -> np.ndarray:
    """bool (z, y, x) at the series' own size: lungs for a CT (head for a head CT), the head for an MR.

    Computed on the subsample and repeated back to full size, so its edges are blocky (a few pixels): it is meant
    for choosing slices, not for measuring.
    """
    cfg = cfg if cfg is not None else load_config()
    small, step = _small_mask(series, cfg)
    _, y, x = series.pixels.shape
    return np.repeat(np.repeat(small, step, axis=1), step, axis=2)[:, :y, :x]


def region_range(series: Series, cfg: dict | None = None) -> tuple[int, int]:
    """(first, last) 0-based slice with enough organ, both included; the whole scan when the mask finds nothing,
    so a bad mask never hides the scan. "Enough" is a fraction of the largest slice's organ area, so the rule does
    not depend on the field of view or the patient's size."""
    cfg = cfg if cfg is not None else load_config()
    small, _ = _small_mask(series, cfg)
    area = small.sum(axis=(1, 2))
    if area.max() == 0:
        return 0, series.n_slices - 1
    head = _is_head(series, cfg)
    rc = cfg["regions"]["head" if head else "lung"]
    hits = np.flatnonzero(area >= rc["min_area_fraction"] * area.max())
    first, last = int(hits[0]), int(hits[-1])
    if head:
        # A 3D T1 often runs down through the face and neck, which the head mask cannot tell from the brain. The
        # loader stacks slices from feet to head, so when the top end tapers like a skull vertex (smaller than the
        # bottom end), keep max_extent_mm below it: vertex to the bottom of the cerebellum is about 13 cm. When the
        # top is cut through the brain instead, nothing is clipped.
        extent = int(rc["max_extent_mm"] / max(series.spacing[0], 1e-6))
        if area[last] < area[first] and last - first + 1 > extent:
            first = last - extent + 1
    return first, last


def slice_rule(cfg: dict | None = None) -> str:
    """The slice-choice rule as text, for the yes/no fingerprint (cxr.vlm.volume_chat.request_sha256): any change to
    the region settings changes which slices are shown, so it retires the cut-offs fitted with the old ones."""
    cfg = cfg if cfg is not None else load_config()
    rule = {"regions": cfg["regions"], "head_body_parts": cfg["head_body_parts"]}
    return "region:" + json.dumps(rule, sort_keys=True, separators=(",", ":"))


def chat_slices(series: Series, max_slices: int, focus: Iterable[int] = (), cfg: dict | None = None) -> list[int]:
    """Up to max_slices 0-based indices, sorted and unique: the focus slices first, then an even spread over the
    organ's region.

    focus (from a detector, most important first): each slice is taken, then, if room is left, its neighbours
    `chat.focus_neighbour_mm` above and below. All focus slices go in before any neighbour, so a second finding is
    not dropped for the first one's neighbours. Neighbours are a few mm away rather than the adjacent slice: on a
    1 mm CT the next slice looks the same, while 5 mm away shows how far a nodule extends. Indices outside the scan
    are ignored.
    """
    if max_slices < 1:
        raise ValueError("max_slices must be at least 1")
    cfg = cfg if cfg is not None else load_config()
    n = series.n_slices
    chosen: list[int] = []

    def take(i: int) -> None:
        if 0 <= i < n and i not in chosen and len(chosen) < max_slices:
            chosen.append(i)

    focus = [int(i) for i in focus]
    for i in focus:
        take(i)
    step = max(1, round(cfg["chat"]["focus_neighbour_mm"] / max(series.spacing[0], 1e-6)))
    for i in [i for i in focus if 0 <= i < n]:
        take(i - step)
        take(i + step)

    first, last = region_range(series, cfg)
    taken = set(chosen)
    rest = [i for i in range(first, last + 1) if i not in taken]
    room = max_slices - len(chosen)
    if room > 0 and rest:
        chosen += [rest[k] for k in pick_slices(len(rest), room)]
    return sorted(chosen)
