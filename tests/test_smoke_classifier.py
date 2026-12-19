"""Smoke test: the torchxrayvision DenseNet loads and runs on a synthetic fixture."""
from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision
import torchxrayvision as xrv
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = sorted((ROOT / "tests" / "fixtures").glob("synthetic_*.png"))


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.name)
def test_densenet_runs_on_fixture(path):
    cfg = yaml.safe_load((ROOT / "configs" / "classifier.yaml").read_text())
    model = xrv.models.DenseNet(weights=cfg["weights"]).eval()

    # torchxrayvision's reference preprocessing: scale 0-255 to [-1024, 1024], add a channel
    # axis, center-crop to square, resize to 224.
    img = xrv.datasets.normalize(np.array(Image.open(path).convert("L"), dtype=np.float32), 255)
    transform = torchvision.transforms.Compose(
        [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(cfg["image_size"])]
    )
    x = torch.from_numpy(transform(img[None, ...])).unsqueeze(0)

    with torch.no_grad():
        out = model(x)

    assert out.shape == (1, len(model.pathologies)) == (1, 18)
    assert torch.isfinite(out).all()
    assert ((out >= 0) & (out <= 1)).all()


def test_fixtures_exist():
    assert len(FIXTURES) == 5
