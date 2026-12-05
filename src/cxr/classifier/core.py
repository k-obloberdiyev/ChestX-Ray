"""torchxrayvision DenseNet-121: preprocessing, prediction and Grad-CAM.

Images enter as 2D uint8 grayscale arrays (or a path). Preprocessing follows torchxrayvision's
reference pipeline exactly: scale 0..255 to [-1024, 1024], center-crop the long side to a square,
resize to 224 with skimage. The model was trained on inputs made this way, so any other resize
(e.g. squashing a non-square image) shifts the predictions.
"""
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
import yaml
from PIL import Image

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "classifier.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


@cache
def load_model(weights: str, device: str = "cpu") -> xrv.models.DenseNet:
    """Load the model once per (weights, device) and keep it in eval mode."""
    return xrv.models.DenseNet(weights=weights).to(device).eval()


def to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """RGB/RGBA/grayscale array -> 2D uint8 grayscale (alpha is dropped, not composited)."""
    if img.ndim == 3:
        img = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2GRAY)
    return img.astype(np.uint8)


def load_image(path: str | Path) -> np.ndarray:
    return to_gray_uint8(np.array(Image.open(path).convert("RGB")))


def center_crop_box(shape: tuple[int, int]) -> tuple[int, int, int]:
    """(top, left, side) of the square xrv.datasets.XRayCenterCrop keeps; same integer maths."""
    h, w = shape
    side = min(h, w)
    return h // 2 - side // 2, w // 2 - side // 2, side


def preprocess(gray: np.ndarray, size: int) -> torch.Tensor:
    """2D uint8 image -> float tensor (1, 1, size, size) in torchxrayvision's input range."""
    img = xrv.datasets.normalize(gray.astype(np.float32), 255)[None, ...]
    img = xrv.datasets.XRayCenterCrop()(img)
    img = xrv.datasets.XRayResizer(size)(img)
    return torch.from_numpy(img).unsqueeze(0)


def _resolve(image: str | Path | np.ndarray) -> np.ndarray:
    return to_gray_uint8(image) if isinstance(image, np.ndarray) else load_image(image)


def _model_and_size(model: xrv.models.DenseNet | None, cfg: dict | None) -> tuple[xrv.models.DenseNet, int]:
    cfg = cfg if cfg is not None else load_config()
    return model if model is not None else load_model(cfg["weights"]), cfg["image_size"]


def predict(
    image: str | Path | np.ndarray, model: xrv.models.DenseNet | None = None, cfg: dict | None = None
) -> dict[str, float]:
    """Calibrated probability per pathology (18 for densenet121-res224-all).

    torchxrayvision calibrates outputs so 0.5 is each label's operating point, so these are
    better read as "above/below threshold" scores than as true probabilities.
    """
    model, size = _model_and_size(model, cfg)
    device = next(model.parameters()).device
    x = preprocess(_resolve(image), size).to(device)
    with torch.no_grad():
        out = model(x)[0]
    return {p: float(v) for p, v in zip(model.pathologies, out)}


def compute_cam(
    model: xrv.models.DenseNet, x: torch.Tensor, target: int | None = None
) -> tuple[np.ndarray, int]:
    """Grad-CAM on the last DenseNet block. Returns (cam in [0, 1] at feature resolution, index).

    target=None picks the pathology with the highest calibrated score, i.e. the same one the
    user sees ranked first, rather than the highest raw logit.
    """
    with torch.enable_grad():
        features = model.features(x)
        out_relu = F.relu(features)
        logits = model.classifier(F.adaptive_avg_pool2d(out_relu, 1).flatten(1))
        if target is None:
            probs = xrv.models.op_norm(torch.sigmoid(logits), model.op_threshs)
            target = int(torch.argmax(probs[0]))
        # d(logit)/d(features), averaged over space, says how much each channel matters.
        grads = torch.autograd.grad(logits[0, target], features)[0]
    cam = (grads.mean(dim=(2, 3), keepdim=True) * out_relu).sum(dim=1)[0].detach()
    # Keep positive evidence; if nothing is positive, show relative attention instead of blank.
    cam = F.relu(cam) if cam.max() > 0 else cam - cam.min()
    cam = cam.cpu().numpy()
    span = cam.max() - cam.min()
    cam = (cam - cam.min()) / (span + 1e-8) if span > 0 else np.zeros_like(cam)
    return cam.astype(np.float32), target


def cam_to_image(cam: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Map a feature-resolution CAM back onto the full image (zero outside the center crop)."""
    top, left, side = center_crop_box(shape)
    heatmap = np.zeros(shape, dtype=np.float32)
    heatmap[top:top + side, left:left + side] = cv2.resize(cam, (side, side), interpolation=cv2.INTER_LINEAR)
    return heatmap


def overlay(gray: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """JET-coloured heatmap blended onto the X-ray. Returns a BGR uint8 image."""
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    return cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 1 - alpha, colored, alpha, 0)


def gradcam(
    image: str | Path | np.ndarray,
    pathology: str | None = None,
    out_path: str | Path | None = None,
    model: xrv.models.DenseNet | None = None,
    cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Grad-CAM for one pathology (None = top-scoring one).

    Returns (heatmap HxW float32 in [0, 1], overlay BGR uint8, pathology). Writes the overlay
    PNG to out_path if given.
    """
    model, size = _model_and_size(model, cfg)
    if pathology is not None and pathology not in model.pathologies:
        raise ValueError(f"Invalid pathology name '{pathology}'. Available pathologies: {model.pathologies}")
    gray = _resolve(image)
    x = preprocess(gray, size).to(next(model.parameters()).device)
    target = None if pathology is None else model.pathologies.index(pathology)
    cam, target = compute_cam(model, x, target)
    heatmap = cam_to_image(cam, gray.shape)
    blended = overlay(gray, heatmap)
    if out_path is not None:
        cv2.imwrite(str(out_path), blended)
    return heatmap, blended, model.pathologies[target]
