"""Phase 6 consistency layer: label mapping, Youden thresholds, flags, hint, and the scripts."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cxr.eval.metrics import CHEXBERT_LABELS
from cxr.hybrid import (
    check,
    classifier_hint,
    fit_thresholds,
    load_config,
    load_thresholds,
    map_scores,
    summarize,
    youden_threshold,
)
from cxr.vlm.infer import build_messages, load_template

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
RECORDS_PATH = FIXTURES / "vlm" / "records.jsonl"
CFG = load_config()


def row(*labels: str) -> np.ndarray:
    r = np.zeros(len(CHEXBERT_LABELS), dtype=int)
    for label in labels:
        r[CHEXBERT_LABELS.index(label)] = 1
    return r


def test_label_map_covers_only_shared_labels():
    assert len(CFG["label_map"]) == 11
    assert set(CFG["label_map"].values()) <= set(CHEXBERT_LABELS)
    scores = map_scores({"Effusion": 0.7, "Cardiomegaly": 0.2, "Hernia": 0.9}, CFG["label_map"])
    assert scores == {"Pleural Effusion": 0.7, "Cardiomegaly": 0.2}  # renamed; Hernia has no twin


def test_youden_threshold_separates_classes():
    assert youden_threshold([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]) == pytest.approx(0.7)
    # overlapping classes: best J is at 0.4 (sens 1.0, spec 2/3)
    assert youden_threshold([0, 0, 0, 1, 1], [0.1, 0.2, 0.5, 0.4, 0.8]) == pytest.approx(0.4)


def test_fit_thresholds_falls_back_without_enough_positives():
    scores = [{"Cardiomegaly": s, "Edema": 0.3} for s in (0.1, 0.2, 0.7, 0.9)]
    refs = np.stack([row(), row(), row("Cardiomegaly"), row("Cardiomegaly")])
    out = fit_thresholds(scores, refs, default=0.5, min_positives=2)
    assert out["Cardiomegaly"] == {"threshold": pytest.approx(0.7), "fitted": True, "n": 4, "n_pos": 2,
                                   "auroc": 1.0}
    assert out["Edema"] == {"threshold": 0.5, "fitted": False, "n": 4, "n_pos": 0, "auroc": None}


def test_load_thresholds_defaults(tmp_path):
    labels = ["Cardiomegaly", "Edema"]
    assert load_thresholds(tmp_path / "missing.json", labels, 0.5) == {"Cardiomegaly": 0.5, "Edema": 0.5}
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"Cardiomegaly": {"threshold": 0.31}}))
    assert load_thresholds(path, labels, 0.5) == {"Cardiomegaly": 0.31, "Edema": 0.5}


def test_check_flags_both_directions_most_confident_first():
    thresholds = {"Cardiomegaly": 0.5, "Edema": 0.4, "Pleural Effusion": 0.3}
    scores = {"Cardiomegaly": 0.9, "Edema": 0.2, "Pleural Effusion": 0.35}
    flags = check(scores, row("Edema", "Pleural Effusion"), thresholds)
    assert [(f["label"], f["kind"]) for f in flags] == [("Cardiomegaly", "classifier_only"), ("Edema", "report_only")]
    assert "does not report it" in flags[0]["reason"] and "0.90" in flags[0]["reason"]
    assert "draft reports Edema" in flags[1]["reason"]
    assert check(scores, row("Cardiomegaly", "Pleural Effusion"), thresholds) == []  # full agreement


def test_classifier_hint_orders_by_margin():
    hint = classifier_hint({"Edema": 0.2, "Cardiomegaly": 0.9}, {"Edema": 0.4, "Cardiomegaly": 0.5})
    assert hint.splitlines() == ["- Cardiomegaly: likely (score 0.90, threshold 0.50)",
                                 "- Edema: unlikely (score 0.20, threshold 0.40)"]


def test_summarize_precision_and_recall():
    labels = ["Cardiomegaly", "Edema"]
    flags = [[{"label": "Cardiomegaly", "kind": "classifier_only"}],   # draft missed it: confirmed
             [{"label": "Edema", "kind": "report_only"}],              # reference has it too: false alarm
             []]                                                       # draft error nobody flagged
    hyp = np.stack([row(), row("Edema"), row("Edema")])
    ref = np.stack([row("Cardiomegaly"), row("Edema"), row()])
    assert summarize(flags, hyp, ref, labels) == {
        "n_studies": 3, "studies_flagged": 2, "n_flags": 2, "classifier_only": 1, "report_only": 1,
        "flag_precision": 0.5, "draft_errors": 2, "error_recall": 0.5,
    }


def test_prior_hint_prompt_carries_the_hint():
    record = json.loads(RECORDS_PATH.read_text().splitlines()[0])
    template = load_template("prior_hint", ROOT / "configs" / "prompts")

    def texts(msgs: list[dict]) -> str:
        return " ".join(c["text"] for c in msgs[1]["content"] if c["type"] == "text")

    with_hint = texts(build_messages({**record, "classifier_hint": "- Edema: likely"}, template, FIXTURES, "s"))
    assert "- Edema: likely" in with_hint
    assert "Not available." in texts(build_messages(record, template, FIXTURES, "s"))
    # templates without the placeholder are unchanged
    plain = texts(build_messages(record, load_template("prior", ROOT / "configs" / "prompts"), FIXTURES, "s"))
    assert "classifier" not in plain


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                          capture_output=True, text=True, check=False)


def test_score_classifier_script(tmp_path):
    out = tmp_path / "val_scored.jsonl"
    res = run("score_classifier.py", "--debug", "--hint", "--data", str(RECORDS_PATH), "--image-root", str(FIXTURES),
              "--thresholds", str(tmp_path / "none.json"), "--out", str(out))
    assert res.returncode == 0, res.stderr[-2000:]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["study_id"] for r in rows] == ["s1", "s2", "s3"]
    assert all(len(r["classifier_scores"]) == 11 and r["classifier_hint"].count("\n") == 10 for r in rows)


def test_fit_thresholds_refuses_test_split(tmp_path):
    res = run("fit_thresholds.py", "--data", str(tmp_path / "test_scored.jsonl"))
    assert res.returncode != 0 and "validation" in res.stderr


def _chexbert_cached() -> bool:
    try:
        from appdirs import user_cache_dir
    except ImportError:
        return False
    return (Path(user_cache_dir("chexbert")) / "chexbert.pth").exists()


@pytest.mark.skipif(not _chexbert_cached(), reason="CheXbert weights not downloaded")
def test_fit_then_check_scripts(tmp_path):
    scored, thresholds, flags = tmp_path / "val_scored.jsonl", tmp_path / "thr.json", tmp_path / "flags.jsonl"
    res = run("score_classifier.py", "--debug", "--data", str(RECORDS_PATH), "--image-root", str(FIXTURES),
              "--out", str(scored))
    assert res.returncode == 0, res.stderr[-2000:]
    res = run("fit_thresholds.py", "--debug", "--data", str(scored), "--out", str(thresholds))
    assert res.returncode == 0, res.stderr[-2000:]
    assert len(json.loads(thresholds.read_text())) == 11
    # references as predictions: the draft is "perfect", so there are no draft errors to catch
    res = run("check_consistency.py", "--debug", "--pred", str(RECORDS_PATH), "--data", str(scored),
              "--thresholds", str(thresholds), "--out", str(flags))
    assert res.returncode == 0, res.stderr[-2000:]
    summary = json.loads(res.stdout[: res.stdout.rindex("}") + 1])
    assert summary["n_studies"] == 3 and summary["draft_errors"] == 0 and summary["error_recall"] is None
    # every flag is then a false alarm against the reference
    assert summary["flag_precision"] in (None, 0.0)
    assert len(flags.read_text().splitlines()) == 3
