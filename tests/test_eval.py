"""Evaluation harness: F1 maths with fake labelers (fast), plus a real-model sanity check
that runs only when the CheXbert and RadGraph weights are already downloaded."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cxr.eval import CHEXBERT_LABELS, append_result, config_hash, evaluate, label_f1, load_pairs, report_text

ROOT = Path(__file__).resolve().parent.parent

REPORTS = [
    "Small left pleural effusion. Heart size is enlarged.",
    "No acute cardiopulmonary process.",
    "Right lower lobe consolidation concerning for pneumonia.",
    "Moderate pulmonary edema. Cardiomegaly.",
    "Right apical pneumothorax. Left basilar atelectasis.",
    "Endotracheal tube terminates 3 cm above the carina. Lungs are clear.",
]

KEYWORDS = {"effusion": "Pleural Effusion", "enlarged": "Cardiomegaly", "cardiomegaly": "Cardiomegaly",
            "consolidation": "Consolidation", "pneumonia": "Pneumonia", "edema": "Edema",
            "pneumothorax": "Pneumothorax", "atelectasis": "Atelectasis", "tube": "Support Devices"}


def fake_labeler(reports):
    """Keyword stand-in for CheXbert: same output shape, deterministic, instant."""
    out = np.zeros((len(reports), len(CHEXBERT_LABELS)), dtype=int)
    for i, r in enumerate(reports):
        for word, label in KEYWORDS.items():
            if word in r.lower():
                out[i, CHEXBERT_LABELS.index(label)] = 1
        if not out[i].any():
            out[i, CHEXBERT_LABELS.index("No Finding")] = 1
    return out


def shuffled(reports):
    rotated = reports[1:] + reports[:1]  # a derangement: no report keeps its own reference
    return rotated


def test_label_f1_identical_is_one():
    labels = fake_labeler(REPORTS)
    assert all(v == 1.0 for v in label_f1(labels, labels).values())


def test_label_f1_by_hand():
    ref = np.zeros((2, 14), dtype=int)
    hyp = np.zeros((2, 14), dtype=int)
    ref[0, 1] = ref[1, 9] = 1          # cardiomegaly, effusion
    hyp[0, 1] = hyp[0, 9] = 1          # right on cardiomegaly, effusion on the wrong report
    out = label_f1(ref, hyp)
    assert out["chexbert_f1_micro14"] == pytest.approx(0.5)  # TP 1, FP 1, FN 1
    assert out["f1_Cardiomegaly"] == 1.0
    assert out["f1_Pleural Effusion"] == 0.0
    assert out["f1_Edema"] == 1.0  # absent from both: agreement


def test_evaluate_identical_vs_shuffled():
    same = evaluate(REPORTS, REPORTS, labeler=fake_labeler)
    assert same["n"] == 6
    for key in ("bleu4", "rouge_l", "chexbert_f1_micro14", "chexbert_f1_macro14"):
        assert same[key] == pytest.approx(1.0), key
    mixed = evaluate(shuffled(REPORTS), REPORTS, labeler=fake_labeler)
    for key in ("bleu4", "rouge_l", "chexbert_f1_micro14", "chexbert_f1_macro14"):
        assert mixed[key] < 0.5, (key, mixed[key])


def test_evaluate_rejects_misaligned():
    with pytest.raises(ValueError):
        evaluate(REPORTS[:2], REPORTS[:3])
    with pytest.raises(ValueError):
        evaluate([], [])


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_load_pairs_aligns_by_study_id(tmp_path):
    refs = [{"study_id": "a", "findings": "F a.", "impression": "I a."},
            {"study_id": "b", "findings": "F b.", "impression": None}]
    _write_jsonl(tmp_path / "ref.jsonl", refs)
    _write_jsonl(tmp_path / "pred.jsonl", refs[::-1])
    ids, hyps, refs_text = load_pairs(tmp_path / "pred.jsonl", tmp_path / "ref.jsonl")
    assert ids == ["a", "b"] and hyps == refs_text == ["F a. I a.", "F b."]
    assert report_text(refs[0], "impression") == "I a."
    _write_jsonl(tmp_path / "pred.jsonl", refs[:1])
    with pytest.raises(ValueError, match="1 references without a prediction"):
        load_pairs(tmp_path / "pred.jsonl", tmp_path / "ref.jsonl")


def test_append_result(tmp_path):
    csv_path = tmp_path / "results" / "experiments.csv"
    metrics = evaluate(REPORTS, REPORTS, labeler=fake_labeler)
    append_result(csv_path, "run-a", metrics, "abc", "both")
    append_result(csv_path, "run-b", metrics, "abc", "both")
    lines = csv_path.read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("run,date,config_hash,section,n,")
    assert lines[2].startswith("run-b,")
    with pytest.raises(ValueError, match="schema"):
        append_result(csv_path, "x", {"made_up_metric": 1.0}, "", "both")


def test_config_hash(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("a: 1\n")
    assert config_hash(cfg) == config_hash(cfg) != "" and config_hash(None) == ""


def test_evaluate_script_no_clinical(tmp_path):
    rows = [{"study_id": str(i), "findings": r, "impression": ""} for i, r in enumerate(REPORTS)]
    _write_jsonl(tmp_path / "ref.jsonl", rows)
    _write_jsonl(tmp_path / "pred.jsonl", rows)
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--pred", str(tmp_path / "pred.jsonl"),
         "--ref", str(tmp_path / "ref.jsonl"), "--no-clinical", "--run", "t",
         "--results", str(tmp_path / "exp.csv")],
        capture_output=True, text=True, check=False,
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["bleu4"] == 1.0
    assert (tmp_path / "exp.csv").read_text().count("\n") == 2


def _models_cached() -> bool:
    try:
        from appdirs import user_cache_dir
    except ImportError:
        return False
    return (Path(user_cache_dir("chexbert")) / "chexbert.pth").exists() and any(
        Path(user_cache_dir("radgraph")).glob("*/radgraph-xl*"))


@pytest.mark.skipif(not _models_cached() and not os.environ.get("CXR_EVAL_MODELS"),
                    reason="CheXbert/RadGraph weights not downloaded (set CXR_EVAL_MODELS=1 to fetch)")
def test_real_models_identical_one_shuffled_lower():
    """The Phase 3 'done when': reference vs itself scores 1.0, shuffled scores clearly lower."""
    from cxr.eval import CheXbertLabeler, RadGraphScorer

    labeler, radgraph = CheXbertLabeler(), RadGraphScorer()
    same = evaluate(REPORTS, REPORTS, labeler=labeler, radgraph=radgraph)
    for key in ("chexbert_f1_micro14", "chexbert_f1_macro14", "radgraph_f1_partial", "bleu4", "rouge_l"):
        assert same[key] == pytest.approx(1.0), key
    mixed = evaluate(shuffled(REPORTS), REPORTS, labeler=labeler, radgraph=radgraph)
    for key in ("chexbert_f1_micro14", "radgraph_f1_partial"):
        assert mixed[key] < 0.5, (key, mixed[key])
