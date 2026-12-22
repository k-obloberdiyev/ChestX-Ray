"""CT / MRI forced-choice evaluation: encoding, loading, splits, scoring, and the script end to end on synthetic
volumes with the tiny model (no downloads of real data)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
sys.path.insert(0, str(ROOT / "scripts"))
from volume_eval import (
    LOCAL_CAPTION,
    Encoder,
    Volume,
    app_request,
    auc,
    best_setting,
    blank_images,
    bootstrap_auc,
    brain_cases,
    crop_to_brain,
    derangement,
    local_medgemma_rgb,
    local_pick_slices,
    local_request_sha256,
    local_volume_yes_no_messages,
    luna16_cases,
    read_mhd,
    read_nifti,
    verdict,
)

CFG = yaml.safe_load((ROOT / "configs" / "volume_eval.yaml").read_text())


# ------------------------------------------------------------ synthetic data

def _write_mhd(path: Path, hu: np.ndarray, flip_z: bool = False) -> None:
    """A LUNA16-style MetaImage: (z, y, x) int16 HU, uncompressed, little-endian."""
    z, y, x = hu.shape
    matrix = "1 0 0 0 1 0 0 0 -1" if flip_z else "1 0 0 0 1 0 0 0 1"
    path.write_text(f"ObjectType = Image\nNDims = 3\nBinaryData = True\nBinaryDataByteOrderMSB = False\n"
                    f"CompressedData = False\nTransformMatrix = {matrix}\nOffset = 0 0 0\n"
                    f"ElementSpacing = 0.7 0.7 2.5\nDimSize = {x} {y} {z}\nElementType = MET_SHORT\n"
                    f"ElementDataFile = {path.stem}.raw\n")
    hu.astype("<i2").tofile(path.with_suffix(".raw"))


def _chest(nodule: bool, rng: np.random.Generator, shape=(10, 24, 24)) -> np.ndarray:
    """Soft tissue (+40 HU) around lungs (-800 HU), with a +50 HU sphere 'nodule' when asked."""
    vol = np.full(shape, 40, np.int16)
    vol[:, 4:20, 3:21] = -800 + rng.integers(-20, 20, (shape[0], 16, 18))
    if nodule:
        zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
        vol[(zz - 5) ** 2 + (yy - 10) ** 2 + (xx - 8) ** 2 <= 6] = 50
    return vol


def luna16(root: Path, per_part: int = 6) -> Path:
    """Parts 0 and 1, each with `per_part` scans with and without a nodule."""
    rng, ann = np.random.default_rng(0), []
    for part in (0, 1):
        folder = root / f"subset{part}"
        folder.mkdir(parents=True)
        for i in range(2 * per_part):
            uid, has = f"1.3.6.{part}.{i}", i < per_part
            _write_mhd(folder / f"{uid}.mhd", _chest(has, rng))
            if has:
                ann.append({"seriesuid": uid, "coordX": 0, "coordY": 0, "coordZ": 0, "diameter_mm": 4.0 + 2 * i})
    pd.DataFrame(ann).to_csv(root / "annotations.csv", index=False)
    return root


def _write_nifti(path: Path, data: np.ndarray) -> None:
    import nibabel as nib

    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), str(path))


def _brain(tumour: bool, rng: np.random.Generator, pad: int) -> np.ndarray:
    """(x, y, z) skull-stripped 'brain': an ellipsoid on zero background, a bright blob when tumour."""
    shape = (16 + 2 * pad, 18 + 2 * pad, 12 + 2 * pad)
    x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
    c = [s / 2 for s in shape]
    inside = ((x - c[0]) / 7) ** 2 + ((y - c[1]) / 8) ** 2 + ((z - c[2]) / 5) ** 2 <= 1
    data = np.where(inside, 100 + rng.normal(0, 5, shape), 0)
    if tumour:
        data[(x - c[0] - 2) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 <= 4] = 300
    return data


def brains(root: Path, n: int = 12) -> tuple[Path, list[Path]]:
    """BraTS-like tumour folders and two IXI-like normal folders (T2 and T1), n subjects each."""
    rng = np.random.default_rng(1)
    tumour, t2, t1 = root / "brats", root / "ixi_t2", root / "ixi_t1"
    for i in range(n):
        sid = f"BraTS20_Training_{i:03d}"
        for series in ("t2", "t1", "flair"):
            _write_nifti(tumour / sid / f"{sid}_{series}.nii", _brain(True, rng, pad=3))
        _write_nifti(t2 / f"IXI{i:03d}-Guys-0{i:03d}_T2w_mni.nii", _brain(False, rng, pad=8))
        _write_nifti(t1 / f"IXI{i:03d}_prep.nii", _brain(False, rng, pad=6))
    return tumour, [t2, t1]


# ------------------------------------------------------------ units

def test_pick_slices_spreads_over_the_whole_volume():
    assert local_pick_slices(100, 5) == [0, 25, 50, 74, 99]  # both ends included
    assert local_pick_slices(3, 8) == [0, 1, 2]
    assert len(set(local_pick_slices(41, 40))) == 40
    with pytest.raises(ValueError):
        local_pick_slices(10, 0)


def test_ct_encoding_packs_three_windows_into_rgb():
    hu = np.array([[[-1024, 0, 40, 80, 215, 1024]]], np.float32)
    rgb = np.asarray(local_medgemma_rgb(Volume(hu, "CT", (1, 1, 1)), 0, CFG))
    red, green, blue = rgb[0, :, 0], rgb[0, :, 1], rgb[0, :, 2]
    assert red[0] == 0 and red[-1] == 255 and red[1] == 128      # -1024..1024: 0 HU is mid-grey
    assert green[0] == 0 and green[4] == 255                      # -135..215
    assert blue[1] == 0 and blue[2] == 128 and blue[3] == 255     # 0..80


def test_mr_encoding_is_a_percentile_stretch_in_grey():
    vol = Volume(np.linspace(0, 1000, 2 * 10 * 10, dtype=np.float32).reshape(2, 10, 10), "MR", (1, 1, 1))
    rgb = np.asarray(local_medgemma_rgb(vol, 1, CFG))
    assert (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all()
    assert rgb.max() == 255 and rgb.min() > 0  # slice 1 holds the upper half of the values


def test_blank_volume_is_black_with_real_captions():
    images = blank_images(120, 4, (32, 32), LOCAL_CAPTION)
    assert [c for c, _ in images] == ["SLICE 1 of 120", "SLICE 41 of 120", "SLICE 80 of 120", "SLICE 120 of 120"]
    assert all(np.asarray(im).max() == 0 for _, im in images)
    air = Volume(np.full((3, 8, 8), -1024, np.float32), "CT", (1, 1, 1))
    assert np.asarray(local_medgemma_rgb(air, 0, CFG)).max() == 0  # air encodes to black too


def test_encoder_captions_use_the_original_slice_numbers():
    vol = Volume(np.zeros((51, 8, 8), np.float32), "CT", (1, 1, 1))
    caps = [c for c, _ in Encoder(CFG, prefer_package=False).images(vol, 3, LOCAL_CAPTION)]
    assert caps == ["SLICE 1 of 51", "SLICE 26 of 51", "SLICE 51 of 51"]


def test_local_encoding_matches_the_volume_package():
    pkg = pytest.importorskip("cxr.volume")
    hu = np.random.default_rng(0).uniform(-1100, 1100, (3, 16, 16)).astype(np.float32)
    series = pkg.Series(uid="t", modality="CT", description="", body_part="", pixels=hu, spacing=(1, 1, 1),
                        source="nifti")
    ours = np.asarray(local_medgemma_rgb(Volume(hu, "CT", (1, 1, 1)), 1, CFG), int)
    theirs = np.asarray(pkg.medgemma_rgb(series, 1), int)
    assert np.abs(ours - theirs).max() <= 1  # the same three windows, up to rounding


def test_request_layout_is_the_apps():
    from PIL import Image

    images = [("SLICE 1 of 9", Image.new("RGB", (4, 4))), ("SLICE 9 of 9", Image.new("RGB", (4, 4)))]
    msgs = local_volume_yes_no_messages("Is there a lung nodule?", images, "system", "intro")
    content = msgs[1]["content"]
    assert msgs[0]["content"][0]["text"] == "system" and content[0]["text"] == "intro"
    assert [c["type"] for c in content[1:5]] == ["image", "text", "image", "text"]  # each slice, then its label
    assert content[2]["text"] == "SLICE 1 of 9" and content[-1]["text"].startswith("Is there a lung nodule?")
    assert content[-1]["text"].endswith("Answer with one word: yes or no.")
    try:
        from cxr.vlm.volume_chat import request_sha256, volume_yes_no_messages
    except ImportError:
        return  # Part D not on this branch: nothing to compare with
    assert local_request_sha256("system", "intro") == request_sha256("system", "intro")
    theirs = volume_yes_no_messages("Is there a lung nodule?", images, "system", "intro")
    assert [[{k: v for k, v in c.items() if k != "image"} for c in m["content"]] for m in theirs] == \
           [[{k: v for k, v in c.items() if k != "image"} for c in m["content"]] for m in msgs]


def test_request_comes_from_the_app_config_when_present(tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "ct_chat.txt").write_text("app system prompt")
    app = tmp_path / "volume.yaml"
    app.write_text(yaml.safe_dump({"chat": {"prompt_ct": "ct_chat", "prompt_mr": "mri_chat",
                                            "intro": {"CT": "app intro", "MR": "mr intro"},
                                            "yes_words": ["Yes"], "no_words": ["No"]}}))
    ct = app_request("CT", CFG, app, prompts)
    assert (ct.system, ct.intro, ct.yes_words) == ("app system prompt", "app intro", ["Yes"]) and "chat" in ct.source
    mr = app_request("MR", CFG, app, prompts)  # its prompt file is missing
    assert "fallback" in mr.source and mr.intro == CFG["fallback_request"]["MR"]["intro"]
    assert "fallback" in app_request("CT", CFG, tmp_path / "missing.yaml", prompts).source


def test_mhd_reader_and_flipped_z(tmp_path):
    hu = np.arange(3 * 4 * 5, dtype=np.int16).reshape(3, 4, 5) - 1000
    _write_mhd(tmp_path / "a.mhd", hu)
    _write_mhd(tmp_path / "b.mhd", hu[::-1], flip_z=True)
    a, b = read_mhd(tmp_path / "a.mhd"), read_mhd(tmp_path / "b.mhd")
    assert a.pixels.shape == (3, 4, 5) and a.spacing == (2.5, 0.7, 0.7) and a.modality == "CT"
    assert np.array_equal(a.pixels, hu) and np.array_equal(b.pixels, hu)  # same orientation either way


def test_nifti_becomes_axial_radiological(tmp_path):
    data = np.zeros((6, 7, 8), np.float32)  # (x, y, z) in RAS
    data[5, 6, 7] = 1                         # RAS+: the patient's far right, front and top
    _write_nifti(tmp_path / "v.nii", data)
    vol = read_nifti(tmp_path / "v.nii")
    assert vol.pixels.shape == (8, 7, 6)      # (z, y, x)
    z, row, col = np.argwhere(vol.pixels == 1)[0]
    assert z == 7 and row == 0 and col == 0   # top slice; front at the top; the right on the image's left


def test_crop_to_brain_makes_both_sources_alike():
    rng = np.random.default_rng(0)
    small, big = _brain(True, rng, pad=1), _brain(False, rng, pad=10)
    a = crop_to_brain(Volume(small.transpose(2, 1, 0).astype(np.float32), "MR", (1, 1, 1)), margin=0)
    b = crop_to_brain(Volume(big.transpose(2, 1, 0).astype(np.float32), "MR", (1, 1, 1)), margin=0)
    assert a.pixels.shape == b.pixels.shape  # the background frame no longer differs


def test_luna16_split_by_part_and_balanced(tmp_path):
    root = luna16(tmp_path / "luna")
    cfg = {**CFG["tasks"]["ct"], "tune_subsets": [1], "test_subsets": [0]}
    split, counts = luna16_cases(root, cfg, 4, 100, seed=0)
    assert counts["subset0"] == {"scans": 12, "with_nodule": 6}
    assert [c["label"] for c in split["tune"]] == [1] * 4 + [0] * 4
    assert counts["test"]["used_per_class"] == 6  # asked for 100, only 6 negatives exist
    assert {c["subset"] for c in split["tune"]} == {1} and {c["subset"] for c in split["test"]} == {0}
    assert all(c["max_diameter_mm"] > 0 for c in split["test"] if c["label"])
    assert luna16_cases(root, cfg, 4, 100, seed=0)[0] == split  # seeded


def test_brain_split_by_subject_needs_every_series(tmp_path):
    tumour, normal = brains(tmp_path)
    (normal[1] / "IXI000_prep.nii").unlink()  # subject 0 has no T1: left out
    split, counts = brain_cases(tumour, normal, CFG["tasks"]["mri"], 3, 100, seed=0)
    assert counts["tumour_subjects"] == 12 and counts["normal_subjects"] == 11
    tune, test = {c["case_id"] for c in split["tune"]}, {c["case_id"] for c in split["test"]}
    assert not tune & test and "IXI000" not in tune | test
    assert sum(c["label"] for c in split["test"]) == len(split["test"]) // 2
    assert all(set(c["paths"]) == {"t2", "t1"} for c in split["tune"])


def test_auc_bootstrap_and_derangement():
    assert auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0 and auc([1, 0], [0.4, 0.4]) == 0.5
    lo, hi = bootstrap_auc([1] * 20 + [0] * 20, list(np.linspace(0.3, 1, 20)) + list(np.linspace(0, 0.7, 20)), 200, 0)
    assert 0.5 < lo < hi <= 1.0
    perm = derangement(9, 0)
    assert sorted(perm) == list(range(9)) and all(i != p for i, p in enumerate(perm))


def test_best_setting_prefers_auc_then_fewer_slices_and_skips_oom():
    rows = []
    for m, scores in ((8, [0.9, 0.8, 0.1, 0.2]), (16, [0.9, 0.8, 0.1, 0.2]), (24, [0.6, 0.5, 0.4, 0.45])):
        rows += [{"max_slices": m, "label": y, "p_yes": s, "order": 0} for y, s in zip([1, 1, 0, 0], scores, strict=True)]
    rows += [{"max_slices": 40, "label": y, "p_yes": float("nan") if y else 1.0, "order": 0} for y in (1, 0)]
    assert best_setting(pd.DataFrame(rows), ["max_slices"]) == {"max_slices": 8, "auc": 1.0}


def test_verdict_uses_the_fixed_thresholds():
    d = CFG["decision"]
    assert verdict(0.80, 0.70, {"blank": 0.5, "swapped": 0.52}, d) == "go"
    assert verdict(0.80, 0.50, {"blank": 0.5, "swapped": 0.52}, d) == "borderline"  # interval reaches a control
    assert verdict(0.70, 0.62, {"blank": 0.5, "swapped": 0.5}, d) == "borderline"
    assert verdict(0.60, 0.50, {"blank": 0.5, "swapped": 0.5}, d) == "stop"
    assert verdict(0.70, 0.60, {"blank": 0.5, "swapped": 0.68}, d) == "stop"       # no better than a control


def test_thresholds_are_the_planned_ones():
    assert CFG["decision"]["go_auc"] == 0.75 and CFG["decision"]["stop_auc"] == 0.65
    assert CFG["tasks"]["ct"]["tune_subsets"] == [1] and 1 not in CFG["tasks"]["ct"]["test_subsets"]


# ------------------------------------------------------------ end to end

def test_script_debug_run(tmp_path):
    pytest.importorskip("transformers")
    tumour, normal = brains(tmp_path / "mri")
    out = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "volume_eval.py"), "--debug", "--model", TINY,
         "--ct-root", str(luna16(tmp_path / "luna")), "--tumour-root", str(tumour),
         "--normal-root", *map(str, normal), "--out", str(out)],
        capture_output=True, text=True, check=False, env={**__import__("os").environ,
                                                          "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"},
    )
    assert res.returncode == 0, res.stderr[-3000:]
    for task in ("ct", "mri"):
        r = json.loads((out / task / "results.json").read_text())
        assert r["tuning"]["n_per_class"] == 5 and r["held_out"]["n_per_class"] == 5
        assert 0 <= r["held_out"]["auc"] <= 1 and len(r["held_out"]["auc_95"]) == 2
        assert 0 <= r["controls"]["blank_volume"]["p_yes"] <= 1
        assert r["controls"]["swapped_volume"]["max_abs_difference_rerun_vs_reused"] < 1e-4  # deterministic
        assert r["verdict"] in {"go", "stop", "borderline"}
        assert {t["max_slices"] for t in r["timing"]} == {4, 6}
        rows = pd.read_csv(out / task / "rows.csv")
        assert set(rows["stage"]) >= {"tune", "test", "blank", "swap_check", "timing"}
        assert not (set(rows[rows.stage == "tune"].case_id) & set(rows[rows.stage == "test"].case_id))
        (modality, entry), = json.loads((out / task / "cutoff.json").read_text()).items()
        finding = CFG["tasks"][task]["finding"]
        assert modality == CFG["tasks"][task]["modality"] and set(entry["findings"]) == {finding}
        assert len(entry["request_sha256"]) == 64 and entry["request_sha256"] == r["request_sha256"]
        assert entry["max_slices"] == r["tuning"]["chosen"]["max_slices"] == 4
        row = entry["findings"][finding]
        assert row["question"] == CFG["tasks"][task]["questions"][0] and {"cutoff", "sensitivity", "specificity", "n"} <= set(row)
    mri = json.loads((out / "mri" / "results.json").read_text())
    assert {g["series"] for g in mri["tuning"]["grid"]} == {"t2", "t1"}
    assert "source_check" in mri["controls"]
    assert "by_nodule_size" in json.loads((out / "ct" / "results.json").read_text())["held_out"]
    assert "verdict:" in res.stdout


def test_kaggle_notebook_is_clean_and_matches_the_script():
    import re

    cells = json.loads((ROOT / "notebooks" / "kaggle_volume_test.ipynb").read_text())["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)  # no results or tokens in git
    text = "".join(line for c in code for line in c["source"])
    cell = next("".join(c["source"]) for c in code if "scripts/volume_eval.py" in "".join(c["source"]))
    flags = re.findall(r'"(--[a-z][a-z-]*)"', cell)
    script = (ROOT / "scripts" / "volume_eval.py").read_text()
    assert len(flags) >= 6 and all(f'"{flag}"' in script for flag in flags)
    assert "hf_" not in text and "mimic" not in text.lower()


def test_time_budget_cuts_the_held_out_set_evenly(tmp_path):
    pytest.importorskip("transformers")
    cfg = tmp_path / "volume_eval.yaml"
    cfg.write_text(yaml.safe_dump({**CFG, "min_test_per_class": 2}))
    out = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "volume_eval.py"), "--debug", "--model", TINY, "--config", str(cfg),
         "--task", "ct", "--ct-root", str(luna16(tmp_path / "luna")), "--hours", "0.00001", "--out", str(out)],
        capture_output=True, text=True, check=False, env={**__import__("os").environ,
                                                          "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"},
    )
    assert res.returncode == 0, res.stderr[-3000:]
    held = json.loads((out / "ct" / "results.json").read_text())["held_out"]
    assert (held["planned_per_class"], held["n_per_class"]) == (5, 2)
    rows = pd.read_csv(out / "ct" / "rows.csv")
    assert rows[rows.stage == "test"]["label"].tolist() == [1, 1, 0, 0]
