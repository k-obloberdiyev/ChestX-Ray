from typing import Union, Tuple
import numpy as np
import torch
from cxr.classifier import preprocess, to_gray_uint8

from backend.config import IMAGE_SIZE
from backend.utils import check_plausible_xray, validate_and_load_image


def preprocess_image(
    image_bytes: bytes,
    device: Union[torch.device, str] = "cpu"
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Preprocess raw image bytes for TorchXRayVision DenseNet-121 inference.

    Steps:
    1. Validate image format and integrity.
    2. Convert RGB to 2D grayscale array safely.
    3. Apply TorchXRayVision intensity normalization (scale to [-1024, 1024]).
    4. Center-crop the long side to a square and resize to 224x224 (cxr.classifier.preprocess).
    5. Move the (1, 1, 224, 224) float32 tensor to the requested device.

    Args:
    image_bytes (bytes): Raw image file bytes.
    device (torch.device | str): Target PyTorch device.

    Returns:
    tuple[torch.Tensor, np.ndarray]:
    - torch.Tensor: Shape (1, 1, 224, 224) on target device.
    - np.ndarray: Original image as 2D uint8 numpy array (H, W) for overlay.
    """
    img_np, _ = validate_and_load_image(image_bytes)
    check_plausible_xray(img_np)  # /predict, /analyze and /gradcam come here directly, so photos stop here too
    orig_gray_uint8 = to_gray_uint8(img_np)

    # torchxrayvision reference pipeline: normalize, center-crop, skimage resize (anti-aliased)
    tensor = preprocess(orig_gray_uint8, IMAGE_SIZE).to(device)

    return tensor, orig_gray_uint8
