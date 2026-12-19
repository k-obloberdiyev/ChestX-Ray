"""Fitting MedGemma's yes/no cut-offs: fitted on one split, measured on another, nothing unproven shipped."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from fit_chat_cutoffs import fit_cutoffs


def table(finding, with_it, without, start=0):
    rows = [(1, p) for p in with_it] + [(0, p) for p in without]
    return pd.DataFrame([{"study_id": start + i, "finding": finding, "label": y, "p_yes": p}
                         for i, (y, p) in enumerate(rows)])


# Like MedGemma on atelectasis: it ranks well, but every answer is above 0.5.
FIT = table("Atelectasis", [0.95, 0.97, 0.98, 0.99] * 3, [0.60, 0.70, 0.80, 0.90] * 3)
CHECK = table("Atelectasis", [0.96, 0.98, 0.99, 0.85] * 3, [0.55, 0.75, 0.85, 0.97] * 3, start=100)


def test_cutoff_is_fitted_on_one_split_and_measured_on_the_other():
    kept, report = fit_cutoffs(FIT, CHECK, min_positives=8)
    assert kept["Atelectasis"]["cutoff"] == 0.95
    assert kept["Atelectasis"]["sensitivity"] == 0.75 and kept["Atelectasis"]["specificity"] == 0.75  # from CHECK
    assert kept["Atelectasis"]["n"] == 24
    assert report["Atelectasis"]["at_0.5"] == 0.5  # always "yes" before


def test_cutoff_that_does_not_help_on_new_xrays_is_dropped():
    # Already right at 0.5; the fitted cut-off only suits the X-rays it was fitted on.
    fit = table("Cardiomegaly", [0.95] * 12, [0.60] * 6 + [0.10] * 6)
    check = table("Cardiomegaly", [0.70] * 12, [0.10] * 12, start=100)
    kept, report = fit_cutoffs(fit, check, min_positives=8)
    assert kept == {} and "not better" in report["Cardiomegaly"]["dropped"]


def test_too_few_examples_is_dropped():
    kept, report = fit_cutoffs(FIT, CHECK.head(3), min_positives=8)
    assert kept == {} and "too few" in report["Atelectasis"]["dropped"]


def test_same_xray_in_both_splits_is_refused():
    with pytest.raises(ValueError, match="both"):
        fit_cutoffs(FIT, FIT, min_positives=8)


def test_script_writes_what_the_app_reads(tmp_path):
    for name, rows, split in (("fit", FIT, "train"), ("check", CHECK, "validate")):
        (tmp_path / name).mkdir()
        rows.to_csv(tmp_path / name / "yes_no.csv", index=False)
        (tmp_path / name / "results.json").write_text(json.dumps({"model": "m", "split": split}))
    run = [sys.executable, str(ROOT / "scripts" / "fit_chat_cutoffs.py"), "--fit", str(tmp_path / "fit"),
           "--check", str(tmp_path / "check"), "--out", str(tmp_path / "cutoffs.json")]
    res = subprocess.run(run, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    out = json.loads((tmp_path / "cutoffs.json").read_text())
    prompt = (ROOT / "configs" / "prompts" / "chat.txt").read_text().strip()
    assert out["model"] == "m" and out["system_prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
    assert out["findings"]["Atelectasis"]["question"] == "Is there atelectasis?"

    (tmp_path / "check" / "results.json").write_text(json.dumps({"model": "m", "split": "test"}))
    res = subprocess.run(run, capture_output=True, text=True, check=False)
    assert res.returncode != 0 and "test split" in res.stderr  # kept for final numbers
