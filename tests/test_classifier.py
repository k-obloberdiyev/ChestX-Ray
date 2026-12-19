"""Tests for cxr.classifier: preprocessing parity with torchxrayvision, regression, Grad-CAM."""
import json
from pathlib import Path

import numpy as np
import pytest
import torchxrayvision as xrv

from cxr.classifier import center_crop_box, gradcam, load_image, predict, preprocess

FIXTURES = Path(__file__).parent / "fixtures"
IMAGES = sorted(FIXTURES.glob("synthetic_*.png"))
PORTRAIT = FIXTURES / "synthetic_3.png"  # 640 high x 512 wide


@pytest.mark.parametrize("shape", [(512, 512), (640, 512), (512, 640), (301, 457)])
def test_center_crop_box_matches_xrv(shape):
    img = np.arange(shape[0] * shape[1], dtype=np.float32).reshape(1, *shape)
    top, left, side = center_crop_box(shape)
    np.testing.assert_array_equal(img[:, top:top + side, left:left + side], xrv.datasets.XRayCenterCrop()(img))


def test_preprocess_matches_xrv_reference():
    gray = load_image(PORTRAIT)
    ref = xrv.datasets.normalize(gray.astype(np.float32), 255)[None, ...]
    ref = xrv.datasets.XRayResizer(224)(xrv.datasets.XRayCenterCrop()(ref))
    x = preprocess(gray, 224)
    assert x.shape == (1, 1, 224, 224)
    np.testing.assert_array_equal(x[0].numpy(), ref)


def test_predict_regression():
    """Outputs must match the stored baseline; regenerate it only for an intended change."""
    expected = json.loads((FIXTURES / "expected_predictions.json").read_text())
    assert sorted(expected) == [p.name for p in IMAGES]
    for path in IMAGES:
        got = predict(path)
        assert got.keys() == expected[path.name].keys()
        for k, v in expected[path.name].items():
            assert got[k] == pytest.approx(v, abs=1e-3), (path.name, k)


def test_predict_accepts_path_or_array():
    assert predict(PORTRAIT) == predict(load_image(PORTRAIT))
    rgb = np.repeat(load_image(PORTRAIT)[..., None], 3, axis=2)
    assert predict(rgb) == pytest.approx(predict(PORTRAIT), abs=1e-6)


def test_gradcam_shapes_and_crop(tmp_path):
    out = tmp_path / "cam.png"
    heatmap, blended, pathology = gradcam(PORTRAIT, "Effusion", out_path=out)
    h, w = load_image(PORTRAIT).shape
    assert pathology == "Effusion"
    assert heatmap.shape == (h, w) and heatmap.dtype == np.float32
    assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0 + 1e-6
    assert blended.shape == (h, w, 3) and blended.dtype == np.uint8
    assert out.exists() and out.stat().st_size > 0
    # The model only saw the center square; rows outside it carry no attention.
    top, _, side = center_crop_box((h, w))
    assert heatmap[:top].max() == 0 and heatmap[top + side:].max() == 0


def test_gradcam_auto_picks_top_scoring_pathology():
    _, _, pathology = gradcam(IMAGES[0])
    scores = predict(IMAGES[0])
    assert pathology == max(scores, key=scores.get)


def test_gradcam_rejects_unknown_pathology():
    with pytest.raises(ValueError, match="Invalid pathology"):
        gradcam(IMAGES[0], "Not A Disease")


def test_backend_preprocessing_uses_cxr():
    """The web app and the package must feed the model identical tensors."""
    from backend.core.ml.preprocessor import preprocess_image

    tensor, gray = preprocess_image(PORTRAIT.read_bytes(), device="cpu")
    np.testing.assert_array_equal(tensor.numpy(), preprocess(load_image(PORTRAIT), 224).numpy())
    assert gray.shape == (640, 512)
