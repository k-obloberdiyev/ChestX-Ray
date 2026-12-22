"""Volume core, display: windows, presets, slice rendering, MedGemma RGB and slice picking."""
import numpy as np
import pytest

from cxr.volume import Series, medgemma_rgb, pick_slices, preset, presets_for, render_slice, window


def make(modality="CT", body_part="CHEST", pixels=None, spacing=(2.5, 0.7, 0.7)) -> Series:
    if pixels is None:
        pixels = np.full((6, 8, 8), -800, np.float32)
        pixels[:, 2:4, 2:4] = 50
    return Series(uid="u", modality=modality, description="", body_part=body_part, pixels=pixels.astype(np.float32),
                  spacing=spacing, source="dicom")


def test_window_maps_range_to_0_255():
    out = window(np.array([-100, -50, 0, 50, 100]), center=0, width=100)
    assert out.dtype == np.uint8
    assert out.tolist() == [0, 0, 128, 255, 255]  # clipped outside, 0 is the middle grey
    assert window(np.ones(3), 1, 0).tolist() == [0, 0, 0]


def test_presets_for_modality_and_body_part():
    assert presets_for(make()) == ["lung", "mediastinum", "bone"]
    assert presets_for(make(body_part="HEAD"))[0] == "brain"
    assert set(presets_for(make(body_part="HEAD"))) == {"brain", "lung", "mediastinum", "bone"}
    assert presets_for(make("MR", "BRAIN")) == ["auto"]


def test_preset_whole_volume():
    s = make()
    lung = preset(s, "lung")
    assert lung.shape == s.pixels.shape and lung.dtype == np.uint8
    assert lung[0, 0, 0] == 94 and lung[0, 2, 2] == 238  # -800 and +50 HU in the lung window (-1350..150)
    assert preset(s, "mediastinum")[0, 0, 0] == 0  # lung is black in the soft-tissue window
    with pytest.raises(ValueError, match="Unknown preset"):
        preset(s, "auto")
    with pytest.raises(ValueError):
        preset(make("MR"), "lung")


def test_mr_auto_is_a_percentile_stretch():
    rng = np.random.default_rng(0)
    vol = rng.normal(300, 30, (16, 64, 64)).astype(np.float32)
    vol[0, 0, 0] = 1e6  # one hot voxel (in the percentile sample) must not set the white point
    out = preset(make("MR", "BRAIN", vol), "auto")
    assert out.dtype == np.uint8 and 100 < np.median(out) < 155
    assert (out == 255).mean() < 0.02 and (out == 0).mean() < 0.02


def test_medgemma_rgb_ct_uses_three_windows():
    img = medgemma_rgb(make(), 0)
    assert img.mode == "RGB" and img.size == (8, 8)
    a = np.asarray(img)
    # +50 HU: red (-1024..1024) 134, green (-135..215) 135, blue (0..80) 159
    assert a[2, 2].tolist() == [134, 135, 159]
    # -800 HU: dark in red, black in green and blue
    assert a[0, 0].tolist() == [28, 0, 0]


def test_medgemma_rgb_mr_is_gray():
    vol = np.random.default_rng(1).uniform(0, 1000, (5, 16, 16)).astype(np.float32)
    a = np.asarray(medgemma_rgb(make("MR", "BRAIN", vol), 2))
    assert a.shape == (16, 16, 3)
    assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()
    with pytest.raises(IndexError):
        medgemma_rgb(make("MR", "BRAIN", vol), 5)


def test_render_slice_size_follows_spacing():
    s = make(pixels=np.zeros((3, 100, 50), np.float32), spacing=(1.0, 0.5, 2.0))  # 50 mm tall, 100 mm wide
    img = render_slice(s, 1, "lung")
    assert img.mode == "L" and img.size == (50, 100)
    assert render_slice(s, 1, "lung", size=200).size == (200, 100)
    with pytest.raises(IndexError):
        render_slice(s, -1, "lung")


def test_pick_slices():
    assert pick_slices(10, 24) == list(range(10))
    picked = pick_slices(100, 24)
    assert len(picked) == 24 and picked[0] == 0 and picked[-1] == 99
    assert picked == sorted(set(picked))
    assert pick_slices(25, 24) == sorted(set(pick_slices(25, 24))) and len(pick_slices(25, 24)) == 24
    assert pick_slices(9, 1) == [4]
    assert pick_slices(0, 24) == []
    with pytest.raises(ValueError):
        pick_slices(10, 0)
