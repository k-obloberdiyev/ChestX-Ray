"""Zero-shot chat evaluation: label parsing, balanced sampling, scoring, and the script end to end."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
sys.path.insert(0, str(ROOT / "scripts"))
from chat_eval import auc, headings, open_conversation, parse_yes_no, sample_cases, score

FINDINGS = {"Pleural Effusion": {"mesh": ["Pleural Effusion"]}, "Pneumothorax": {"mesh": ["Pneumothorax"]}}


def test_headings_ignore_location_and_severity():
    assert headings("Cardiomegaly/mild;Pleural Effusion/left/small") == {"cardiomegaly", "pleural effusion"}
    assert headings("normal") == {"normal"} and headings("") == set()


def test_sampling_is_balanced_and_mixes_negatives():
    rows = [("pleural effusion", 6), ("normal", 10), ("cardiomegaly", 10), ("pneumothorax", 1)]
    labels = [{name} for name, count in rows for _ in range(count)]
    df = pd.DataFrame({"study_id": [str(i) for i in range(len(labels))], "image": "x.png", "labels": labels})
    cases, skipped = sample_cases(df, FINDINGS, n=4, min_n=2, seed=0)
    assert skipped == {"Pneumothorax": 1}
    assert [c["label"] for c in cases] == [1] * 4 + [0] * 4
    by_id = dict(zip(df["study_id"], df["labels"], strict=True))
    negatives = [by_id[c["study_id"]] for c in cases if c["label"] == 0]
    assert all("pleural effusion" not in n for n in negatives)
    assert sum(n == {"normal"} for n in negatives) == 2  # the other two have a different finding
    assert sample_cases(df, FINDINGS, 4, 2, 0)[0] == cases  # same seed, same cases


def test_parse_yes_no():
    assert [parse_yes_no(t) for t in ("Yes.", "**No**, clear", "It is not visible", "")] == [1, 0, None, None]


def test_score_gives_half_to_a_model_that_ignores_the_image():
    labels = [1, 1, 0, 0]
    assert score(labels, [1, 1, 1, 1])["balanced_accuracy"] == 0.5
    assert score(labels, [1, 1, 0, 0])["balanced_accuracy"] == 1.0
    unclear = score(labels, [None, 1, None, 0])
    assert unclear["balanced_accuracy"] == 0.5 and unclear["unclear"] == 2  # unclear counts as wrong


def test_auc_ranks_without_a_cut_off():
    assert auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert auc([1, 0], [0.4, 0.4]) == 0.5  # ties count half
    assert auc([1, 1, 0, 0], [0.6, 0.7, 0.55, 0.52]) == 1.0  # all below 0.5 accuracy-wise, still ranked right


def test_open_conversation_carries_history_and_both_language_routes():
    seen = []

    def ask(history, instruction="Answer in English."):
        seen.append(([h["text"] for h in history], instruction))
        return f"answer {len(seen)}"

    turns = open_conversation(ask, ["q1", "q2"], "Russian", lambda text, lang: f"{lang}: {text}")
    assert turns[0] == {"question": "q1", "english": "answer 1", "translated": "Russian: answer 1", "direct": "answer 2"}
    assert seen[2] == (["q1", "answer 1", "q2"], "Answer in English.")  # the follow-up sees the first answer
    assert set(open_conversation(ask, ["q"], None, None)[0]) == {"question", "english"}


def _dataset(root: Path, n: int = 30) -> Path:
    """IU X-ray layout with synthetic images: a third normal, a third effusion, a third cardiomegaly."""
    images = root / "images" / "images_normalized"
    images.mkdir(parents=True)
    mesh = ["normal", "Pleural Effusion/left", "Cardiomegaly/mild"]
    for i in range(n):
        shutil.copy(FIXTURES / f"synthetic_{i % 3}.png", images / f"{i}.png")
    pd.DataFrame({"uid": range(n), "MeSH": [mesh[i % 3] for i in range(n)], "Problems": "x", "image": "x",
                  "indication": "x", "comparison": "", "findings": "Synthetic.", "impression": "None."}
                 ).to_csv(root / "indiana_reports.csv", index=False)
    pd.DataFrame({"uid": range(n), "filename": [f"{i}.png" for i in range(n)], "projection": "Frontal"}
                 ).to_csv(root / "indiana_projections.csv", index=False)
    return root


def test_script_debug_run(tmp_path):
    pytest.importorskip("transformers")
    out = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "chat_eval.py"), "--debug", "--model", TINY,
         "--data-root", str(_dataset(tmp_path / "iu")), "--out", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    results = json.loads((out / "results.json").read_text())
    assert set(results["findings"]) == {"Pleural Effusion", "Cardiomegaly"}  # the others have no X-rays here
    overall = results["overall"]
    assert overall["medgemma"]["n"] == 4 and 0 <= overall["medgemma"]["auc"] <= 1
    assert overall["medgemma"]["unclear"] == 0  # forced choice always answers
    assert {"medgemma_free_text", "densenet"} <= set(overall) and "auc" in overall["densenet"]
    assert 0 <= results["findings"]["Cardiomegaly"]["blank_image"]["p_yes"] <= 1
    table = pd.read_csv(out / "yes_no.csv")
    assert len(table) == 4 and table["p_yes"].between(0, 1).all()
    assert (table["vlm"] == (table["p_yes"] >= 0.5).astype(int)).all()
    page = (out / "open_answers.md").read_text()
    assert all(part in page for part in ("## en", "## uz", "## ru", "translated:", "direct:", "## Blank image"))
    assert "DenseNet was trained on data that includes this dataset" in res.stdout


def test_yes_no_only_on_another_split(tmp_path):
    """What fit_chat_cutoffs.py is fed: the split asked for, and no open questions."""
    pytest.importorskip("transformers")
    data, out = _dataset(tmp_path / "iu"), tmp_path / "out"
    cmd = [sys.executable, str(ROOT / "scripts" / "chat_eval.py"), "--debug", "--model", TINY, "--yes-no-only",
           "--data-root", str(data), "--out", str(out), "--split"]
    res = subprocess.run([*cmd, "train"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr[-3000:]
    assert json.loads((out / "results.json").read_text())["split"] == "train"
    assert (out / "yes_no.csv").exists() and not (out / "open_answers.md").exists()


def test_kaggle_notebook_is_clean_and_matches_the_script():
    cells = json.loads((ROOT / "notebooks" / "kaggle_chat_test.ipynb").read_text())["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)  # no results or tokens in git
    text = "".join(line for c in code for line in c["source"])
    script = (ROOT / "scripts" / "chat_eval.py").read_text()
    cell = next("".join(c["source"]) for c in code if "scripts/chat_eval.py" in "".join(c["source"]))
    flags = re.findall(r"--[a-z][a-z-]*", cell)
    assert flags and all(f'"{flag}"' in script for flag in flags)
    assert "hf_" not in text and "mimic" not in text.lower()
