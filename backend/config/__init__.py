import os
import torch

from cxr.classifier import load_config

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Uploaded X-rays and heatmaps. Override with AVICENNA_UPLOAD_DIR (the test suite does).
UPLOAD_DIR = os.environ.get("AVICENNA_UPLOAD_DIR", os.path.join(PROJECT_ROOT, "uploads"))

# Classifier weights and input size live in configs/classifier.yaml (shared with src/cxr).
_CLASSIFIER_CFG = load_config()
MODEL_NAME = _CLASSIFIER_CFG["weights"]
IMAGE_SIZE = _CLASSIFIER_CFG["image_size"]
MAX_IMAGE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB (DICOM files are often 10-30 MB)

# --- AI flagging and review-priority cutoffs ---------------------------------------------------
# FINDING_THRESHOLD is the model's documented operating point: TorchXRayVision calibrates every
# output so that 0.5 means "finding present". Below it a finding is not flagged.
FINDING_THRESHOLD = 0.50
# The review-priority cutoffs below are PLACEHOLDERS. They are NOT clinically validated and must be
# set and approved by a radiologist, ideally after checking them against locally labelled X-rays.
HIGH_THRESHOLD = 0.60
CRITICAL_THRESHOLD = 0.75
HIGH_RISK_FINDINGS = ["Pneumothorax", "Pneumonia", "Edema", "Consolidation", "Effusion"]


def get_default_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
