"""Dataset builder on synthetic MIMIC and IU X-ray fixtures (no real data is ever opened)."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from cxr.data.build import _study_datetime, build_records, iu_xray_studies, mimic_studies, write_jsonl

ROOT = Path(__file__).resolve().parent.parent
MIMIC = ROOT / "tests" / "fixtures" / "mimic"
IU = ROOT / "tests" / "fixtures" / "iu_xray"
SPLIT = {"train": 0.7, "validate": 0.1, "test": 0.2}


def mimic_records():
    images = mimic_studies(MIMIC, MIMIC / "reports", "metadata.csv", "split.csv")
    return build_records(images)


def test_mimic_frontal_selection_and_drops():
    records, dropped = mimic_records()
    by_id = records.set_index("study_id")
    assert sorted(by_id.index) == ["50000001", "50000002", "50000003", "50000006", "50000010"]
    assert by_id.loc["50000002", "image"] == "files/p10/p10000001/s50000002/d2b.jpg"  # PA beats AP
    assert by_id.loc["50000003", "image"].endswith("d3.jpg")  # AP when it is the only frontal
    # s4 lateral-only and s11 missing ViewPosition; s5 has no sections and s20 has no report file
    assert dropped == {"no_frontal_view": 2, "no_findings_or_impression": 2}


def test_mimic_prior_pairing():
    records, _ = mimic_records()
    prior = records.set_index("study_id")["prior_study_id"].to_dict()
    assert prior["50000001"] is None
    assert prior["50000002"] == "50000001"
    assert prior["50000003"] == "50000001"  # same timestamp as s2, so s2 is not its prior
    assert prior["50000006"] == "50000005"  # a dropped (no report) study can still be a prior image
    assert prior["50000010"] is None        # different subject
    row = records.set_index("study_id").loc["50000002"]
    assert row["prior_image"] == "files/p10/p10000001/s50000001/d1.jpg"
    assert row["prior_report"] == ("FINDINGS: The lungs are clear. No pleural effusion or pneumothorax.\n"
                                   "IMPRESSION: No acute cardiopulmonary process.")
    assert records.set_index("study_id").loc["50000006", "prior_report"] is None


def test_mimic_official_split_and_sections():
    records, _ = mimic_records()
    assert records.groupby("split")["study_id"].count().to_dict() == {"test": 1, "train": 4}
    row = records.set_index("study_id").loc["50000010"]
    assert (row["indication"], row["impression"]) == ("Fever.", "Right lower lobe pneumonia.")


def test_study_datetime():
    dt = _study_datetime(pd.Series([21600101, 21500301]), pd.Series(["235959.999", "090000.5"]))
    assert dt[0] == pd.Timestamp("2160-01-01 23:59:59.999")
    assert dt[1] == pd.Timestamp("2150-03-01 09:00:00.5")


def test_write_jsonl(tmp_path):
    records, _ = mimic_records()
    counts = write_jsonl(records, tmp_path)
    assert counts == {"test": 1, "train": 4}
    lines = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()]
    assert [r["study_id"] for r in lines] == ["50000001", "50000002", "50000003", "50000006"]
    assert set(lines[0]) == {"study_id", "subject_id", "split", "image", "prior_study_id", "prior_image",
                             "prior_report", "indication", "findings", "impression"}
    assert lines[0]["prior_study_id"] is None and lines[1]["prior_study_id"] == "50000001"


def test_iu_xray_adapter():
    images = iu_xray_studies(IU, "indiana_reports.csv", "indiana_projections.csv", "images/images_normalized/",
                             SPLIT, seed=0)
    records, dropped = build_records(images)
    assert len(records) == 9 and dropped == {"no_frontal_view": 1, "no_findings_or_impression": 1}
    assert records["prior_study_id"].isna().all()  # IU has no dates, so no priors
    row = records.set_index("study_id").loc["1"]
    assert row["image"] == "images/images_normalized/1_IM-0001-4001.dcm.png"
    assert row["indication"] == "XXXX-year-old with chest pain."
    assert set(records["split"]) <= set(SPLIT)


def test_iu_xray_split_is_deterministic_and_subject_level():
    a = iu_xray_studies(IU, "indiana_reports.csv", "indiana_projections.csv", "img", SPLIT, seed=0)
    b = iu_xray_studies(IU, "indiana_reports.csv", "indiana_projections.csv", "img", SPLIT, seed=0)
    pd.testing.assert_series_equal(a["split"], b["split"])
    assert (a.groupby("subject_id")["split"].nunique() == 1).all()  # both views of a study share a split
    assert a.drop_duplicates("subject_id")["split"].value_counts().to_dict() == {"train": 8, "test": 2, "validate": 1}


def test_build_script_debug(tmp_path):
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_dataset.py"), "--dataset", "mimic", "--debug",
         "--config", str(ROOT / "tests" / "fixtures" / "data.yaml"), "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "studies per split: {'test': 1, 'train': 4}" in out.stdout
    assert "dropped: {'no_frontal_view': 2, 'no_findings_or_impression': 2}" in out.stdout
    assert (tmp_path / "train.jsonl").exists()
