"""The CT nodule detector wrapper (src/cxr/volume/nodules.py) without its weights.

The coordinate chain (our (z, y, x) grid -> RAS -> resampled to the bundle's spacing -> boxes -> back) is checked on a
synthetic volume with a bright blob at a known place; a fake detector stands in for the RetinaNet. The real
architecture is built with random weights only to check it still matches the checkpoint's layout.
"""
import copy

import numpy as np
import pytest
import torch

from cxr.volume import Series, load_config, nodules

nodules.import_monai()

CFG = load_config()
SHAPE = (20, 40, 48)            # (z, y, x)
SPACING = (2.5, 0.8, 0.75)      # (z, y, x) mm: thick slices, as in the demo CT
BLOB = (12, 9, 35)              # (z, y, x): posterior is +y, patient left is +x


def _series(blob=BLOB, radius_mm=4.0, modality="CT") -> Series:
    z, y, x = np.mgrid[:SHAPE[0], :SHAPE[1], :SHAPE[2]].astype(np.float32)
    dz, dy, dx = SPACING
    r2 = ((z - blob[0]) * dz) ** 2 + ((y - blob[1]) * dy) ** 2 + ((x - blob[2]) * dx) ** 2
    hu = np.where(r2 <= radius_mm ** 2, 40, -850).astype(np.int16)
    hu.flags.writeable = False  # the app passes a read-only memmap
    return Series(uid="t", modality=modality, description="", body_part="CHEST", pixels=hu, spacing=SPACING,
                  source="dicom")


def _cfg(**over) -> dict:
    cfg = copy.deepcopy(CFG)
    cfg["findings"]["CT"].update(over)
    return cfg


class BlobDetector:
    """Returns one cube box of side `side` voxels around the brightest voxels of the image it is given."""

    def __init__(self, side=10.0, score=0.9, extra=()):
        self.side, self.score, self.extra, self.seen = side, score, list(extra), None

    def __call__(self, images, use_inferer=False):
        img = images[0][0].numpy()
        self.seen = img
        c = np.argwhere(img >= img.max() - 1e-6).mean(axis=0)
        boxes = [np.r_[c - self.side / 2, c + self.side / 2]] + [b for b, _ in self.extra]
        scores = [self.score] + [s for _, s in self.extra]
        return [{"box": torch.tensor(np.array(boxes), dtype=torch.float32),
                 "label": torch.zeros(len(boxes), dtype=torch.long),
                 "label_scores": torch.tensor(scores, dtype=torch.float32)}]


def test_ras_mapping_is_its_own_inverse():
    pts = np.array([[0, 0, 0], [12.5, 9.25, 35.0], [19, 39, 47]], dtype=float)
    np.testing.assert_allclose(nodules.ras_to_ours(nodules.ours_to_ras(pts, SHAPE), SHAPE), pts)
    ras = nodules.to_ras(_series().pixels)
    assert ras.shape == (SHAPE[2], SHAPE[1], SHAPE[0]) and ras.dtype == np.float32
    i, j, k = nodules.ours_to_ras(np.array([BLOB], float), SHAPE)[0].astype(int)
    assert ras[i, j, k] == 40  # the blob's centre voxel, now at RAS (patient right, anterior, head) indices


def test_preprocess_matches_the_bundle_spacing_and_intensity():
    sec = CFG["findings"]["CT"]
    img, _ = nodules.preprocess(_series(), sec)
    out_spacing = np.linalg.norm(np.asarray(img.affine, float)[:3, :3], axis=0)
    np.testing.assert_allclose(out_spacing, sec["spacing_mm"], rtol=1e-6)
    # the physical extent is kept: 48 x 0.75 mm along x becomes about 36 / 0.703 voxels
    assert abs(img.shape[1] - SHAPE[2] * SPACING[2] / sec["spacing_mm"][0]) <= 1.5
    assert abs(img.shape[3] - SHAPE[0] * SPACING[0] / sec["spacing_mm"][2]) <= 1.5
    v = img.as_tensor().numpy()
    lo, hi = sec["hu_window"]
    assert v.min() >= 0.0 and v.max() <= 1.0
    assert v.min() == pytest.approx((-850 - lo) / (hi - lo), abs=1e-5)  # lung HU scaled as in training


def test_detect_maps_a_box_back_to_the_blob():
    det = BlobDetector(side=10.0, score=0.93)
    items = nodules.detect(_series(), _cfg(min_score=0.5, max_items=5), detector=det)
    assert len(items) == 1
    it = items[0]
    assert set(it) == {"kind", "slice", "slices", "center", "size_mm", "score"}
    assert it["kind"] == "nodule" and it["score"] == pytest.approx(0.93)
    assert it["slice"] == BLOB[0]
    np.testing.assert_allclose(it["center"], BLOB, atol=0.75)  # within a voxel of the true centre
    first, last = it["slices"]
    assert first <= it["slice"] <= last
    # 10 voxels at 1.25 mm is 12.5 mm along z = 5 slices of 2.5 mm, centred on the blob
    assert abs((last - first + 1) - 5) <= 1
    side_mm = 10.0 * np.mean(CFG["findings"]["CT"]["spacing_mm"])
    assert it["size_mm"] == pytest.approx(side_mm, abs=0.1)


def test_out_of_gpu_memory_is_retried_once_with_a_smaller_window():
    class Full(BlobDetector):
        windows, fail = [], 1

        def set_sliding_window_inferer(self, roi_size, **_):
            self.windows.append(roi_size)

        def __call__(self, images, use_inferer=False):
            if self.fail:
                self.fail -= 1
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return super().__call__(images, use_inferer)

    det, sec = Full(score=0.93), CFG["findings"]["CT"]
    assert len(nodules.detect(_series(), _cfg(min_score=0.5, max_items=5), detector=det)) == 1
    assert det.windows == [sec["patch_size_low_memory"], sec["patch_size"]]  # and back to the scored one
    det.fail = 2
    with pytest.raises(torch.cuda.OutOfMemoryError):
        nodules.detect(_series(), _cfg(), detector=det)
    assert det.windows[-1] == sec["patch_size"]


def test_detect_filters_by_score_and_caps_the_count():
    far = (np.array([1, 1, 1, 5, 5, 5], float), 0.6)
    low = (np.array([2, 2, 2, 6, 6, 6], float), 0.2)
    outside = (np.array([-50, -50, -50, -40, -40, -40], float), 0.99)  # clipped to nothing and dropped
    det = BlobDetector(score=0.9, extra=[far, low, outside])
    items = nodules.detect(_series(), _cfg(min_score=0.5, max_items=5), detector=det)
    assert [i["score"] for i in items] == [0.9, 0.6]
    assert len(nodules.detect(_series(), _cfg(min_score=0.5, max_items=1), detector=det)) == 1
    assert nodules.detect(_series(), _cfg(min_score=0.95, max_items=5), detector=det) == []


def test_detect_is_for_axial_ct_only():
    with pytest.raises(ValueError):
        nodules.detect(_series(modality="MR"), CFG, detector=BlobDetector())
    coronal = _series()
    coronal.orientation = "coronal"
    with pytest.raises(ValueError):
        nodules.detect(coronal, CFG, detector=BlobDetector())


def test_missing_weights_are_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("AVICENNA_MODELS_DIR", str(tmp_path))
    assert nodules.weights_path(CFG).is_relative_to(tmp_path)
    assert "weights" in nodules.missing(CFG)
    w = nodules.weights_path(CFG)
    w.parent.mkdir(parents=True)
    w.write_bytes(b"x")
    assert nodules.missing(CFG) is None

    def broken():
        raise AttributeError("module 'torch.jit' has no attribute 'interface'")  # monai 1.6 with torch 2.16

    monkeypatch.setattr(nodules, "import_monai", broken)
    assert "monai" in nodules.missing(CFG)  # "unavailable", not a server error


def test_bundle_architecture_matches_the_checkpoint_layout():
    """Random weights: the state dict has the checkpoint's 190 tensors and a tiny volume runs end to end."""
    det = nodules.build_detector(CFG["findings"]["CT"])
    sd = det.network.state_dict()
    assert len(sd) == 190 and "feature_extractor.body.conv1.weight" in sd
    assert tuple(sd["feature_extractor.body.conv1.weight"].shape) == (64, 1, 7, 7, 7)
    det.eval()
    with torch.no_grad():
        out = det([torch.rand(1, 32, 32, 16)], use_inferer=False)
    assert set(out[0]) >= {"box", "label_scores"} and out[0]["box"].shape[-1] == 6


def test_anchors_sit_where_the_weights_were_trained_for():
    """monai 1.6 moved every anchor by half a step: marks landed up to 5 mm beside the nodule, more for a large one."""
    det = nodules.build_detector(CFG["findings"]["CT"])
    maps = [torch.zeros(1, 1, 8, 8, 8), torch.zeros(1, 1, 4, 4, 4), torch.zeros(1, 1, 2, 2, 2)]
    first = det.anchor_generator(torch.zeros(1, 1, 32, 32, 16), maps)[0][0]
    assert ((first[:3] + first[3:]) / 2).abs().max() <= 0.5  # around voxel 0, not half a step further


def test_only_the_lungs_are_searched_and_marks_come_back_to_the_whole_scan():
    z, y, x = np.mgrid[:30, :120, :140]
    hu = np.full((30, 120, 140), -1000, np.int16)
    hu[((y - 60) / 45) ** 2 + ((x - 70) / 60) ** 2 <= 1] = 40                             # the body
    lungs = (((x - 45) / 14) ** 2 + ((y - 60) / 20) ** 2 <= 1) | (((x - 95) / 14) ** 2 + ((y - 60) / 20) ** 2 <= 1)
    hu[lungs & (z >= 8) & (z < 24)] = -850
    blob = (18, 66, 97)
    hu[((z - blob[0]) * 2) ** 2 + (y - blob[1]) ** 2 + (x - blob[2]) ** 2 <= 9] = 900      # the brightest spot
    series = Series(uid="t", modality="CT", description="", body_part="CHEST", pixels=hu, spacing=(2.5, 1.0, 1.0), source="dicom")
    det = BlobDetector()
    whole = nodules.detect(series, _cfg(lung_margin_mm=None, min_score=0.5), detector=det)[0]
    all_voxels = det.seen.size
    item = nodules.detect(series, _cfg(lung_margin_mm=5, min_score=0.5), detector=det)[0]
    np.testing.assert_allclose(item["center"], blob, atol=1)
    np.testing.assert_allclose(item["center"], whole["center"], atol=0.5)
    assert item["slice"] == whole["slice"] and item["slices"] == whole["slices"]
    assert det.seen.size < all_voxels / 2
    assert nodules.lung_box(_series(), _cfg()) == tuple(slice(0, n) for n in SHAPE)  # no lungs found: search everything
