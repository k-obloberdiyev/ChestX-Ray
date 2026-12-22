"""scripts/score_tumour_app.py: the brain tumour check scored as the app runs it. A fake finder, no weights."""
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np

from cxr.volume import load_config

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score_tumour_app", ROOT / "scripts" / "score_tumour_app.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
S = {"min_ml": [0.05, 1, 2, 5], "max_false_alarms": 0.1}


def test_the_size_comes_from_the_tuning_people_and_never_under_the_apps_own():
    split = {"tune": [f"a{i}" for i in range(10)], "test": [f"b{i}" for i in range(10)]}
    healthy = {p: [] for p in split["tune"] + split["test"]}
    healthy |= {"a0": [{"ml": 9}], "a1": [{"ml": 1.5}], "b0": [{"ml": 3}], "b1": [{"ml": 1.5}]}
    patients = {"p": [{"ml": 40, "hit": True}, {"ml": 1.5, "hit": False}], "q": [{"ml": 1.9, "hit": True}, {"ml": 3, "hit": False}]}
    r = A.report(healthy, patients, split, 1, 3, S)
    assert r["min_volume_ml"] == 2 and r["test_alarms"] == 1 and r["passes"]
    assert r["found"] == 1 and r["wrong_marks_per_patient"] == 0.5  # q's hit is under 2 ml
    healthy |= {"b2": [{"ml": 3}]}
    assert not A.report(healthy, patients, split, 1, 3, S)["passes"]
    healthy |= {"a1": [{"ml": 9}]}
    assert not A.report(healthy, patients, split, 1, 3, S)["passes"]  # no size is good enough


def test_only_the_largest_marks_are_shown():
    assert A.shown([{"ml": 1}, {"ml": 5}, {"ml": 3}], 1, 2) == [{"ml": 5}, {"ml": 3}]


def test_a_mark_counts_as_found_on_or_near_the_tumour(tmp_path, monkeypatch):
    truth = np.zeros((40, 40, 20), np.uint8)
    truth[5:10, 5:10, 8:12] = 1
    for name, vol in (("flair", np.ones_like(truth)), ("tumour", truth)):
        nib.save(nib.Nifti1Image(vol, np.eye(4)), tmp_path / f"{name}.nii.gz")
    inside = np.argwhere(A.read_nifti(tmp_path / "tumour.nii.gz")[0])[0]
    seen = {}

    def find(series, tcfg):
        seen.update(tcfg)
        return [{"volume_ml": 4, "center": list(inside)}, {"volume_ml": 2, "center": [0, 0, 39 - inside[2]]}]

    monkeypatch.setattr(A.tumour, "find", find)
    got = A.marks(tmp_path / "flair.nii.gz", tmp_path / "tumour.nii.gz", load_config(), load_config(ROOT / "configs" / "mri_seg.yaml"))
    assert got == [{"ml": 4, "hit": True}, {"ml": 2, "hit": False}]
    assert seen["min_volume_ml"] == 0.05 and seen["max_items"] is None
