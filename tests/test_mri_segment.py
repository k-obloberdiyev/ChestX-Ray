"""Our FLAIR tumour segmenter: data check, patient split, slices, the network and a short training run, on synthetic
patients (no downloads)."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from cxr.volume import load_config, load_study
from cxr.volume.segment import (
    SliceDataset,
    UNet,
    augment,
    dice,
    fit_size,
    load_case,
    normalise,
    predict,
    read_flair,
    read_nifti,
    thicken,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_mri_data
import train_mri

CFG = load_config(ROOT / "configs" / "mri_seg.yaml")
SMALL = {**CFG, "input": {**CFG["input"], "size": 64}, "train": {**CFG["train"], "batch_size": 4}}
AFFINE = np.diag([-1.0, -1.0, 1.0, 1.0])  # as UTSW files: x and y run the other way


def patient(folder: Path, i: int, manual: bool) -> None:
    """An ellipsoid brain with a bright tumour on one side; the automatic mask is one voxel too wide."""
    shape = (40, 48, 24)
    x, y, z = np.ogrid[:40, :48, :24]
    rng = np.random.default_rng(i)
    brain = ((x - 20) / 17) ** 2 + ((y - 24) / 21) ** 2 + ((z - 12) / 11) ** 2 <= 1
    d2 = (x - 12) ** 2 + (y - 20) ** 2 + (z - 12) ** 2
    flair = np.where(brain, 300 + rng.normal(0, 20, shape) + 300 * (d2 <= 25), 0).astype(np.float32)
    folder.mkdir(parents=True)

    def save(name, a):
        nib.save(nib.Nifti1Image(a, AFFINE), str(folder / name))

    # Two skull-stripped versions of one scan: each cut something away, the first one half of the tumour
    save("brain_flair.nii", np.where(x >= 12, flair, 0).astype(np.float32))
    save("brain_fl_ants.nii", np.where(y <= 30, flair, 0).astype(np.float32))
    np.save(folder / "whole.npy", np.where((x >= 12) | (y <= 30), flair, 0))
    save("tumorseg_FeTS.nii", (2 * (d2 <= 36)).astype(np.float32))
    if manual:
        save("rtumorseg_manual_correction.nii", (2 * (d2 <= 25)).astype(np.float32))


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("utsw")
    for i in range(20):
        patient(root / f"BT{i:04d}", i, manual=i < 12)
    nib.save(nib.Nifti1Image(np.zeros((9, 9, 9), np.float32), AFFINE), str(root / "BT0019" / "tumorseg_FeTS.nii"))
    # A hand-corrected mask on another grid must not be used (some UTSW patients have one)
    nib.save(nib.Nifti1Image(np.ones((9, 9, 9), np.float32), AFFINE),
             str(root / "BT0018" / "tumorseg_manual_correction.nii"))
    return root


def test_data_check_split_and_training(data, tmp_path, monkeypatch, capsys):
    out, config = tmp_path / "prep", tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump({**CFG, "data": {**CFG["data"], "min_auto_ml": 0.5}}))  # the phantoms are small
    monkeypatch.setattr(sys, "argv", ["x", "--debug", "--config", str(config), "--data-root", str(data), "--out", str(out), "--workers", "2"])
    prepare_mri_data.main()
    cases, split = pd.read_csv(out / "cases.csv").set_index("case"), json.loads((out / "split.json").read_text())
    assert "one grid" in cases.loc["BT0019", "problem"] and not cases.loc["BT0018", "manual"]
    assert 0.5 < cases.loc["BT0000", "dice_manual_auto"] < 1
    assert (len(split["test"]), len(split["val"]), len(split["train"])) == (3, 3, 13)
    everyone = split["test"] + split["val"] + split["train"]
    assert len(set(everyone)) == len(everyone) == 19 and "BT0019" not in everyone
    assert cases.loc[split["test"] + split["val"], "manual"].all()  # scored on hand-corrected masks only

    loaded, real = [], train_mri.load_case
    monkeypatch.setattr(train_mri, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(train_mri, "load_case", lambda folder, cfg: loaded.append(folder.name) or real(folder, cfg))
    run = tmp_path / "run"
    argv = ["x", "--debug", "--data-root", str(data), "--split", str(out / "split.json"), "--out", str(run)]
    monkeypatch.setattr(sys, "argv", argv)
    train_mri.main()
    assert set(loaded) == set(split["train"]) | set(split["val"])  # the test patients are never opened
    log = json.loads((run / "log.json").read_text())
    best = torch.load(run / "best.pt", weights_only=True)
    assert len(log) == 1 and 0 <= log[0]["dice"] <= 1 and best["threshold"] in CFG["validate"]["thresholds"]
    UNet(CFG).load_state_dict(best["model"])
    train_mri.main()  # the same --out continues, here after the last epoch: nothing left to do
    assert "continuing after epoch 1" in capsys.readouterr().out
    assert json.loads((run / "log.json").read_text()) == log


def test_masks_and_scan_are_read_like_an_upload(data):
    """A left-right or front-back mix-up between training and the app would ruin the model without any error."""
    vol, spacing = read_nifti(data / "BT0000" / "brain_flair.nii")
    uploaded = load_study([data / "BT0000" / "brain_flair.nii"], modality="MR")[0]
    assert np.array_equal(vol, uploaded.pixels) and spacing == uploaded.spacing
    whole = np.load(data / "BT0000" / "whole.npy")  # stored with x and y running the other way
    assert np.array_equal(read_flair(data / "BT0000", CFG), whole.transpose(2, 1, 0))
    flair, mask = load_case(data / "BT0000", CFG)
    assert flair.shape == mask.shape and flair[mask].mean() > flair[~mask].mean() + 1  # the mask is on the tumour
    assert mask.sum() < read_nifti(data / "BT0000" / "tumorseg_FeTS.nii")[0].astype(bool).sum()  # the hand-corrected one


def test_normalise_ignores_the_scanner_scale(data):
    vol, _ = read_nifti(data / "BT0000" / "brain_flair.nii")
    a, b = normalise(vol, CFG), normalise(vol * 7, CFG)
    assert np.allclose(a, b, atol=1e-3) and abs(a[vol > 0].mean()) < 1e-3
    assert a[vol == 0].max() == a.min()  # background at the brain's dark end


def test_training_slices_and_augmentation_keep_mask_on_tumour(data):
    cases = [load_case(data / f"BT{i:04d}", CFG) for i in range(2)]
    ds = SliceDataset(cases, SMALL, 64)
    torch.manual_seed(0)
    x, y = (torch.stack(v) for v in zip(*[ds[i] for i in range(64)], strict=True))
    assert x.shape == (64, 3, 64, 64) and y.shape == (64, 64, 64) and set(y.unique().tolist()) == {0.0, 1.0}
    assert (y.sum((1, 2)) > 0).float().mean() > 0.5
    x2, y2 = augment(x, y, {**CFG["train"], "noise": 0.0})
    middle, on = x2[:, 1], y2 > 0
    assert y2.shape == y.shape and middle[on].mean() > middle[~on].mean() + 1


def test_thick_slices_and_frame():
    vol = np.arange(7, dtype=np.float32)[:, None, None] * np.ones((1, 4, 4), np.float32)
    assert thicken(vol, 3)[:, 0, 0].tolist() == [1.0, 4.0]  # the incomplete last slab is dropped
    img = np.ones((3, 10, 80), np.float32)
    assert fit_size(img, 64).shape == (3, 64, 64)


class Bright(torch.nn.Module):
    """Stands in for the network: "tumour" where the middle slice is bright."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return (x[:, 1] - 1.5) * 20


@pytest.mark.parametrize("shape, spacing", [((12, 60, 50), (5.0, 1.0, 1.0)), ((12, 120, 100), (5.0, 0.5, 0.5)),
                                            ((12, 200, 180), (5.0, 1.0, 1.0))])
def test_prediction_lands_on_the_scan_grid(shape, spacing):
    """Resampling and centre padding or cutting must be undone exactly, off-centre tumour and empty border included."""
    vol, truth = np.zeros(shape, np.float32), np.zeros(shape, bool)
    vol[1:11, 5:-3, 7:-2] = 100 + np.random.default_rng(0).normal(0, 5, (10, shape[1] - 8, shape[2] - 9))
    cy, cx = shape[1] // 2 + 6, shape[2] // 2 - 8
    h, w = shape[1] // 8, shape[2] // 9  # over 0.5% of the brain, or the percentile clip flattens it into the noise
    truth[4:7, cy - h:cy + h, cx - w:cx + w] = True
    vol[truth] = 200
    p = predict(Bright(), vol, spacing, {**CFG, "input": {**CFG["input"], "size": 96}})
    assert p.shape == shape and dice(p >= 0.5, truth) > 0.9
    assert predict(Bright(), np.zeros(shape, np.float32), spacing, SMALL).max() < 0.5  # an empty scan: nothing


def test_network_output_matches_the_input_size():
    model = UNet(CFG).eval()
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 64, 96)).shape == (2, 64, 96)


def test_dice():
    a = np.array([True, True, False])
    assert dice(a, a) == 1 and dice(a, ~a) == 0 and dice(a & False, a & False) == 1


def test_unusable_patients_are_left_out(tmp_path):
    patient(tmp_path / "a", 0, manual=False)
    tiny = {**CFG, "data": {**CFG["data"], "min_auto_ml": 0}}
    assert "only" in prepare_mri_data.check_case(tmp_path / "a", CFG)["problem"]  # 0.9 ml, likely a missed tumour
    assert prepare_mri_data.check_case(tmp_path / "a", tiny)["problem"] == ""
    empty = np.zeros((40, 48, 24), np.float32)
    empty[30:, 30:] = 100  # the scan is empty where the tumour should be
    for name in CFG["data"]["flair"]:
        nib.save(nib.Nifti1Image(empty, AFFINE), str(tmp_path / "a" / name))
    assert "empty scan" in prepare_mri_data.check_case(tmp_path / "a", tiny)["problem"]
