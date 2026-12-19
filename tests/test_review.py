"""Phase 8 review packet: blinded export and the rating summary."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
RECORDS = [json.loads(line) for line in (FIXTURES / "vlm" / "records.jsonl").read_text().splitlines()]
sys.path.insert(0, str(ROOT / "scripts"))
from review_summary import summarize


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _export(tmp_path: Path) -> Path:
    zs = _write(tmp_path / "zs.jsonl", [{"study_id": r["study_id"], "findings": "Zero-shot <b>text</b>.",
                                         "impression": "ZS."} for r in RECORDS])
    ft = _write(tmp_path / "ft.jsonl", [{"study_id": r["study_id"], "findings": r["findings"],
                                         "impression": r["impression"]} for r in RECORDS[:2]])  # s3 missing
    flags = _write(tmp_path / "ft_flags.jsonl", [{"study_id": "s1", "flags": [{"reason": "Check Edema."}]}])
    no_flags = _write(tmp_path / "zs_flags.jsonl", [])
    out = tmp_path / "packet"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_review.py"), "--debug", "--data", str(FIXTURES / "vlm" / "records.jsonl"),
         "--image-root", str(FIXTURES), "--pred", str(zs), str(ft), "--flags", str(no_flags), str(flags), "--out", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    return out


def test_export_is_blinded_and_complete(tmp_path):
    out = _export(tmp_path)
    page = (out / "index.html").read_text()
    key = list(csv.DictReader((out / "key.csv").open()))
    ratings = list(csv.DictReader((out / "ratings.csv").open()))
    # only studies both systems drafted (s1, s2), two drafts each
    assert sorted({k["study_id"] for k in key}) == ["s1", "s2"]
    assert [(r["case"], r["draft"]) for r in ratings] == [(k["case"], k["draft"]) for k in key]
    assert len(ratings) == 4 and {r["draft"] for r in ratings} == {"A", "B"}
    # the reviewer sees neither study ids, system names nor the reference report
    for hidden in ("s1", "s2", "zs.jsonl", "ft", "Left effusion has resolved"):
        assert f">{hidden}" not in page and f"{hidden}<" not in page
    assert "&lt;b&gt;text&lt;/b&gt;" in page  # model text is escaped
    assert "Check Edema." in page and "not for clinical use" in page
    # s1 has a prior: both images copied
    case_s1 = next(k["case"] for k in key if k["study_id"] == "s1")
    assert (out / "images" / f"{case_s1}_current.png").exists() and (out / "images" / f"{case_s1}_prior.png").exists()


def test_summary_per_system(tmp_path):
    out = _export(tmp_path)
    key = pd.read_csv(out / "key.csv", dtype=str)
    ratings = pd.read_csv(out / "ratings.csv", dtype=str, keep_default_na=False)
    by_row = dict(zip(zip(key["case"], key["draft"]), key["system"], strict=True))
    for i, row in ratings.iterrows():
        ft = by_row[(row["case"], row["draft"])] == "ft"
        ratings.loc[i, ["overall", "significant_errors", "missed_finding", "prior_comparison"]] = (
            ["5", "0", "n", "na"] if ft else ["2", "1", "y", ""])
    summary = summarize(ratings, key)
    assert summary["ft"]["overall_mean"] == 5.0 and summary["ft"]["acceptable_rate"] == 1.0
    assert summary["zs"]["overall_mean"] == 2.0 and summary["zs"]["missed_finding_rate"] == 1.0
    assert summary["ft"]["prior_comparison_correct_rate"] is None  # "na" and blanks are skipped
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "review_summary.py"), "--dir", str(out)],
                         capture_output=True, text=True, check=False)
    assert res.returncode == 0 and json.loads(res.stdout)["zs"]["rated"] == 0  # the saved form is still blank
