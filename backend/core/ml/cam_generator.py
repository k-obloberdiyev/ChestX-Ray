from typing import Tuple, Optional
import logging
import torch
import torchxrayvision as xrv
from cxr.classifier import cam_to_image, compute_cam, overlay

from backend.config.translations import get_pathology_en, get_pathology_uz
from backend.core.ml.model_manager import get_model, get_device
from backend.core.ml.preprocessor import preprocess_image
from backend.utils import encode_array_to_png

logger = logging.getLogger(__name__)


def generate_gradcam(
    image_bytes: bytes,
    disease: Optional[str] = None,
    model: Optional[xrv.models.DenseNet] = None,
    device: Optional[torch.device] = None
) -> Tuple[bytes, str]:
    """
    Generate a Grad-CAM heatmap overlay for a consumer-selected, auto-selected, or Normal pathology.

    Supports pathology names in English, Uzbek, Russian, or auto-selection.
    The Grad-CAM maths lives in cxr.classifier (autograd, no hooks, so nothing leaks between calls).

    Returns:
        tuple[bytes, str]: (PNG encoded image bytes of Grad-CAM overlay, selected disease name)
    """
    if model is None:
        model = get_model()
    if device is None:
        device = get_device()

    tensor, orig_gray = preprocess_image(image_bytes, device=device)

    try:
        # Resolve the requested name (English, Uzbek or Russian) to a model output index.
        # None means "auto": cxr picks the pathology with the highest calibrated score.
        target_index = None
        display_disease = None
        if disease and disease.strip():
            disease_trimmed = disease.strip()
            disease_en = get_pathology_en(disease_trimmed)
            if disease_en in ["Norma", "Normal"] or disease_trimmed.lower() in ["norma", "normal", "norma (me'yorda)", "норма"]:
                display_disease = "Norma"  # baseline attention, referenced on the top pathology
            elif disease_en in model.pathologies:
                target_index = model.pathologies.index(disease_en)
            elif disease_trimmed in model.pathologies:
                target_index = model.pathologies.index(disease_trimmed)
            else:
                raise ValueError(
                    f"Invalid pathology name '{disease}'. "
                    f"Available pathologies: {model.pathologies}"
                )

        cam, target_index = compute_cam(model, tensor, target_index)
        if display_disease is None:
            display_disease = model.pathologies[target_index]
        logger.info(f"Grad-CAM for '{display_disease}' (model output '{model.pathologies[target_index]}').")

        overlay_bgr = overlay(orig_gray, cam_to_image(cam, orig_gray.shape))
        return encode_array_to_png(overlay_bgr), display_disease

    except Exception as e:
        logger.error(f"Grad-CAM generation failed for disease '{disease}': {e}", exc_info=True)
        raise
