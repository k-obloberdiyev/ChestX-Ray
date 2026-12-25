"""Lung nodule candidates on chest CT with the MONAI `lung_nodule_ct_detection` bundle (experimental).

A RetinaNet (3D ResNet-50 + FPN) trained on LUNA16. It finds candidates, it does not diagnose: it can miss nodules and
flag vessels or scars. Licence, honesty notes and timings: docs/NODULE_DETECTOR.md.

`find(series, cfg)` runs it on a Series and returns items in the findings contract (docs/ACCURACY_PLAN.md):
    {"kind": "nodule", "slice": z, "slices": [first, last], "center": [z, y, x], "size_mm": d, "score": s}
in OUR voxel grid: axes (z, y, x), z feet -> head, rows anterior -> posterior, columns patient right -> left.

Preprocessing copies the bundle's configs/inference.json step by step (orientation, spacing, intensity), so the
network sees volumes like the ones it was trained on. Every number comes from `findings.CT` in configs/volume.yaml.
monai and torch are imported only when the detector runs: the app imports this module without them.
"""
import os
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np

from cxr.volume.regions import organ_mask
from cxr.volume.series import CONFIG_PATH, Series, load_config

REPO_ROOT = CONFIG_PATH.parents[1]

_model_lock = threading.Lock()
_model_cache: dict[str, object] = {}  # weights path -> RetinaNetDetector, loaded once per process


def section(cfg: dict | None = None) -> dict:
    return (cfg or load_config())["findings"]["CT"]


def weights_path(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    f = cfg["findings"]
    models_dir = Path(os.environ.get("AVICENNA_MODELS_DIR") or f["models_dir"])  # tests point it at an empty folder
    if not models_dir.is_absolute():
        models_dir = REPO_ROOT / models_dir
    return models_dir / f["CT"]["bundle_dir"] / f["CT"]["weights"]


def import_monai():
    """monai uses torch.jit.interface in one network we never build (DiNTS); torch 2.16 removed it, so every
    import of monai fails. A stand-in that does nothing is enough. Call this before importing from monai."""
    import torch

    if not hasattr(torch.jit, "interface"):
        torch.jit.interface = lambda cls: cls
    import monai

    return monai


def missing(cfg: dict | None = None) -> str | None:
    """Why the detector cannot run here (a short reason for the log), or None when it can."""
    try:
        import_monai()
    except (ImportError, AttributeError) as e:  # not installed, or broken by another package's version: the app must work without it
        return f"monai or torch cannot be imported ({type(e).__name__})"
    if not weights_path(cfg).is_file():
        return "weights not found (run scripts/fetch_models.py)"
    return None


# --- coordinates ----------------------------------------------------------------------------------------------------
# Our grid (z, y, x) points (head, posterior, patient left). The bundle works in RAS: array axes (x, y, z) pointing
# (patient right, anterior, head). So: transpose to (x, y, z), then flip x and y. Index i in one is (n-1-i) in the
# other, the voxel centres stay where they are, and the mapping is its own inverse.

def to_ras(pixels: np.ndarray) -> np.ndarray:
    """(z, y, x) volume -> (x, y, z) RAS array, as float32 (a copy; the input may be a read-only memmap)."""
    return np.ascontiguousarray(np.asarray(pixels, dtype=np.float32).transpose(2, 1, 0)[::-1, ::-1, :])


def ras_to_ours(points: np.ndarray, shape_zyx: tuple[int, int, int]) -> np.ndarray:
    """(N, 3) continuous RAS-array indices (i, j, k) -> (N, 3) indices (z, y, x) of our grid."""
    _, ny, nx = shape_zyx
    p = np.asarray(points, dtype=np.float64)
    return np.stack([p[:, 2], (ny - 1) - p[:, 1], (nx - 1) - p[:, 0]], axis=1)


def ours_to_ras(points: np.ndarray, shape_zyx: tuple[int, int, int]) -> np.ndarray:
    _, ny, nx = shape_zyx
    p = np.asarray(points, dtype=np.float64)
    return np.stack([(nx - 1) - p[:, 2], (ny - 1) - p[:, 1], p[:, 0]], axis=1)


def boxes_to_items(boxes: np.ndarray, scores: np.ndarray, affine_in: np.ndarray, affine_out: np.ndarray,
                   shape_zyx: tuple[int, int, int], spacing_out: tuple[float, float, float],
                   min_score: float, max_items: int, kind: str = "nodule") -> list[dict]:
    """Detector boxes on the resampled grid -> contract items on our grid, best first.

    boxes: (N, 6) xyzxyz in voxel indices of the resampled RAS image (the detector's own output mode);
    affine_in / affine_out: voxel -> world (mm) of the RAS image before / after resampling;
    spacing_out: voxel size (x, y, z) mm of the resampled image.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 6)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    keep = np.argsort(-scores, kind="stable")
    keep = [k for k in keep if scores[k] >= min_score][:max_items]
    to_in = np.linalg.inv(np.asarray(affine_in, dtype=np.float64)) @ np.asarray(affine_out, dtype=np.float64)
    nz = shape_zyx[0]
    items = []
    for k in keep:
        lo, hi = boxes[k, :3], boxes[k, 3:]
        pts = np.stack([lo, hi, (lo + hi) / 2])                 # two corners and the centre
        pts_in = (to_in @ np.c_[pts, np.ones(3)].T).T[:, :3]    # resampled index -> world mm -> original index
        zyx = ras_to_ours(pts_in, shape_zyx)
        z_lo, z_hi = sorted((zyx[0, 0], zyx[1, 0]))
        center = zyx[2]
        c_slice = int(np.clip(round(center[0]), 0, nz - 1))
        first = int(np.clip(np.floor(z_lo + 0.5), 0, nz - 1))
        last = int(np.clip(np.ceil(z_hi - 0.5), 0, nz - 1))
        # LUNA16 boxes are cubes whose side is the nodule's diameter, so the mean side is the size estimate
        size_mm = float(np.mean((hi - lo) * np.asarray(spacing_out, dtype=np.float64)))
        items.append({"kind": kind, "slice": c_slice, "slices": [min(first, c_slice), max(last, c_slice)],
                      "center": [round(float(v), 1) for v in center], "size_mm": round(size_mm, 1),
                      "score": round(float(scores[k]), 3)})
    return items


# --- the detector ---------------------------------------------------------------------------------------------------

def build_detector(sec: dict, network=None):
    """The bundle's `network_def` + `detector` + `detector_ops`, from configs/volume.yaml (findings.CT).
    `network` replaces the RetinaNet (tests pass a tiny fake)."""
    import_monai()
    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape

    size_divisible = list(sec["size_divisible"])
    if network is None:
        from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
        from monai.networks.nets import resnet

        # 3D ResNet-50 whose first conv does not stride along z: CT slices are thicker than they are wide
        backbone = resnet.resnet50(spatial_dims=3, n_input_channels=1, conv1_t_stride=[2, 2, 1],
                                   conv1_t_size=[7, 7, 7])
        features = resnet_fpn_feature_extractor(backbone, 3, False, [1, 2], None)
        network = RetinaNet(spatial_dims=3, num_classes=1, num_anchors=len(sec["anchor_shapes"]),
                            feature_extractor=features, size_divisible=size_divisible, use_list_output=False)
    anchors = AnchorGeneratorWithAnchorShape(feature_map_scales=list(sec["feature_map_scales"]),
                                             base_anchor_shapes=[list(a) for a in sec["anchor_shapes"]])
    det = RetinaNetDetector(network=network, anchor_generator=anchors, debug=False, spatial_dims=3, num_classes=1,
                            size_divisible=size_divisible)
    det.set_target_keys(box_key="box", label_key="label")
    det.set_box_selector_parameters(score_thresh=sec["score_thresh"],
                                    topk_candidates_per_level=sec["topk_candidates_per_level"],
                                    nms_thresh=sec["nms_thresh"], detections_per_img=sec["detections_per_img"])
    # The window is stitched on the CPU, as in the bundle, so a long scan never needs its whole map on the GPU
    _set_window(det, sec["patch_size"], sec)
    return det


def _set_window(det, patch, sec: dict) -> None:
    det.set_sliding_window_inferer(roi_size=list(patch), overlap=sec["overlap"], sw_batch_size=1, mode="constant",
                                   device="cpu")


def _run(det, x, sec: dict) -> dict:
    """The detector on one image; once more with a smaller window if the GPU is out of memory."""
    import torch

    def run(patch):
        # As the bundle's RetinaNetInferer: the sliding window only when the image is larger than one patch
        return det([x], use_inferer=x[0].numel() >= int(np.prod(patch)))[0]

    # Mixed precision on CUDA, as the bundle (amp: true); the CPU runs float32
    with torch.no_grad(), torch.autocast("cuda", enabled=x.is_cuda):
        try:
            return run(sec["patch_size"])
        except torch.cuda.OutOfMemoryError:
            pass  # retried outside this block: the exception still holds the failed run's tensors
        torch.cuda.empty_cache()
        try:
            _set_window(det, sec["patch_size_low_memory"], sec)
            return run(sec["patch_size_low_memory"])
        finally:
            _set_window(det, sec["patch_size"], sec)


def load_detector(cfg: dict | None = None):
    """The detector with the bundle's weights, on CUDA if there is one, else the CPU. Cached per process."""
    import torch

    path = weights_path(cfg)
    with _model_lock:
        if str(path) not in _model_cache:
            det = build_detector(section(cfg))
            # weights_only: the file is a plain state dict; a pickle that tried to run code would be refused
            state = torch.load(path, map_location="cpu", weights_only=True)
            det.network.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)
            det.network.to(_device()).eval()
            det.eval()
            _model_cache[str(path)] = det
        return _model_cache[str(path)]


def _device():
    import torch

    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def preprocess(series: Series, sec: dict):
    """Our Series -> the image the bundle's `preprocessing` would give, plus the affine before resampling."""
    import torch
    import_monai()
    from monai.data import MetaTensor
    from monai.transforms import Orientation, ScaleIntensityRange, Spacing

    sz, sy, sx = (float(v) for v in series.spacing)
    affine_in = np.diag([sx, sy, sz, 1.0])  # RAS array, origin at voxel 0: only relative positions matter here
    img = MetaTensor(torch.from_numpy(to_ras(series.pixels))[None], affine=torch.as_tensor(affine_in))
    # Orientationd(axcodes="RAS"): a no-op, as to_ras already gives RAS; kept so the chain reads like the bundle's
    img = Orientation(axcodes="RAS")(img)
    # Spacingd(pixdim=0.703125 x 0.703125 x 1.25, bilinear): the voxel size every LUNA16 training scan was resampled
    # to. The anchors are in voxels, so a nodule must have its training size in voxels to be matched.
    img = Spacing(pixdim=list(sec["spacing_mm"]), mode="bilinear")(img)
    # ScaleIntensityRanged(-1024..300 HU -> 0..1, clip): lung and soft tissue keep their contrast, bone and metal
    # saturate, exactly as in training
    lo, hi = sec["hu_window"]
    img = ScaleIntensityRange(a_min=lo, a_max=hi, b_min=0.0, b_max=1.0, clip=True)(img)
    return img, affine_in


def lung_box(series: Series, cfg: dict) -> tuple[slice, slice, slice]:
    """The box (z, y, x) around both lungs plus `lung_margin_mm`; the whole scan when no lungs are found."""
    margin = section(cfg).get("lung_margin_mm")
    found = np.nonzero(organ_mask(series, cfg)) if margin is not None else ((), (), ())
    if not len(found[0]):
        return tuple(slice(0, n) for n in series.pixels.shape)
    grow = [int(np.ceil(margin / s)) for s in series.spacing]
    return tuple(slice(max(0, int(i.min()) - g), min(n, int(i.max()) + 1 + g))
                 for i, g, n in zip(found, grow, series.pixels.shape))


def detect(series: Series, cfg: dict | None = None, detector=None) -> list[dict]:
    """Run the detector on a CT Series; contract items above `min_score`, at most `max_items`, best first."""

    cfg = cfg or load_config()
    sec = section(cfg)
    if series.modality != "CT":
        raise ValueError("the nodule detector is for CT only")
    if series.orientation not in ("axial", ""):  # the RAS mapping above assumes (z, y, x) axial slices
        raise ValueError("the nodule detector needs an axial series")
    det = detector or load_detector(cfg)
    box = lung_box(series, cfg)
    series = replace(series, pixels=series.pixels[box])
    img, affine_in = preprocess(series, sec)
    affine_out = np.asarray(img.affine, dtype=np.float64)
    spacing_out = tuple(float(v) for v in np.linalg.norm(affine_out[:3, :3], axis=0))
    x = img.as_tensor().to(_device())
    out = _run(det, x, sec)
    boxes = out["box"].detach().float().cpu().numpy()
    scores = out["label_scores"].detach().float().cpu().numpy()
    # ClipBoxToImaged: keep boxes inside the resampled image
    size = np.asarray(x.shape[1:], dtype=np.float64)
    boxes = np.concatenate([np.clip(boxes[:, :3], 0, size), np.clip(boxes[:, 3:], 0, size)], axis=1)
    nonempty = np.all(boxes[:, 3:] > boxes[:, :3], axis=1)
    items = boxes_to_items(boxes[nonempty], scores[nonempty], affine_in, affine_out, tuple(series.pixels.shape),
                           spacing_out, float(sec["min_score"]), int(sec["max_items"]), kind=sec.get("kind", "nodule"))
    z, y, x = (b.start for b in box)  # back to the whole scan
    return [{**i, "slice": i["slice"] + z, "slices": [s + z for s in i["slices"]],
             "center": [round(c + o, 1) for c, o in zip(i["center"], (z, y, x))]} for i in items]


def find(series: Series, cfg: dict | None = None) -> list[dict]:
    """The FINDERS["CT"] entry of backend/services/study_findings.py."""
    return detect(series, cfg)
