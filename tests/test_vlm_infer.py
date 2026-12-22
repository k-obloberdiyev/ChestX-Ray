"""MedGemma inference plumbing: prompts, message building, output parsing, and end-to-end
generation on CPU with a tiny random Gemma 3 model (same architecture, ~4M parameters)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from cxr.vlm.infer import build_messages, load_config, load_template, parse_output

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
RECORDS = [json.loads(line) for line in (FIXTURES / "vlm" / "records.jsonl").read_text().splitlines()]
WITH_PRIOR, NO_PRIOR = RECORDS[0], RECORDS[1]
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
CFG = load_config(ROOT / "configs" / "vlm.yaml")


def _images(messages):
    return [c for c in messages[1]["content"] if c["type"] == "image"]


def _text(messages):
    return " ".join(c["text"] for m in messages for c in m["content"] if c["type"] == "text")


@pytest.mark.parametrize("name", ["current", "prior", "boxes"])
def test_templates_format(name):
    template = load_template(name, ROOT / CFG["prompt_dir"])
    assert "<current_image>" in template
    template.format(indication="x", prior_report="y")  # no stray braces


def test_current_prompt_has_one_image():
    msgs = build_messages(WITH_PRIOR, load_template("current", ROOT / CFG["prompt_dir"]), FIXTURES, "sys")
    assert len(_images(msgs)) == 1 and msgs[0]["role"] == "system"
    assert "Follow-up effusion." in _text(msgs) and "Small left effusion" not in _text(msgs)


def test_prior_prompt_with_and_without_prior():
    template = load_template("prior", ROOT / CFG["prompt_dir"])
    msgs = build_messages(WITH_PRIOR, template, FIXTURES, "sys")
    assert len(_images(msgs)) == 2
    assert "FINDINGS: Small left effusion." in _text(msgs)
    msgs = build_messages(NO_PRIOR, template, FIXTURES, "sys")
    assert len(_images(msgs)) == 1
    assert "(no prior study available)" in _text(msgs) and "Not provided." in _text(msgs)


def test_parse_output_formats():
    assert parse_output("FINDINGS: Clear lungs.\nIMPRESSION: Normal.") == {
        "findings": "Clear lungs.", "impression": "Normal.", "boxes": None}
    md = parse_output("**Findings:** Small effusion.\n\n### Impression:\nEffusion.")
    assert (md["findings"], md["impression"]) == ("Small effusion.", "Effusion.")
    assert parse_output("The lungs are clear.")["findings"] == "The lungs are clear."
    # MedGemma 1.5 often goes on to the impression on the same line (all four drafts of the 2026-12-23 test).
    one_line = parse_output("FINDINGS: The lungs are clear. IMPRESSION: No acute process.")
    assert (one_line["findings"], one_line["impression"]) == ("The lungs are clear.", "No acute process.")
    assert parse_output("FINDINGS AND IMPRESSION: Clear lungs.")["findings"] == "Clear lungs."


def test_parse_output_boxes():
    text = ('FINDINGS: Left effusion.\nIMPRESSION: Effusion.\nBOXES: [{"label": "effusion", "box_2d": [600, 550, 900, 950]},'
            ' {"label": "bad", "box_2d": [1, 2, 3]}, {"label": "out", "box_2d": [0, 0, 1200, 10]}]')
    out = parse_output(text)
    assert out["impression"] == "Effusion."
    assert out["boxes"] == [{"label": "effusion", "box_2d": [600.0, 550.0, 900.0, 950.0]}]
    assert parse_output("FINDINGS: x\nBOXES: not json")["boxes"] == []
    assert parse_output("FINDINGS: x\nBOXES: []")["boxes"] == []


def test_tiny_model_generates_for_mixed_batch():
    """A batch mixing 2-image and 1-image prompts runs end to end on CPU."""
    pytest.importorskip("transformers")
    from cxr.vlm.infer import load_vlm, predict_records

    model, processor = load_vlm(TINY, dtype="float32", device="cpu")
    preds = list(predict_records(RECORDS, model, processor, load_template("prior", ROOT / CFG["prompt_dir"]),
                                 FIXTURES, "sys", batch_size=2, max_new_tokens=4))
    assert [p["study_id"] for p in preds] == ["s1", "s2", "s3"]
    assert all(set(p) == {"study_id", "findings", "impression", "boxes", "raw"} for p in preds)


def test_run_baseline_debug(tmp_path):
    pytest.importorskip("transformers")
    out = tmp_path / "preds.jsonl"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_baseline.py"), "--debug", "--prompt", "prior",
         "--data", str(FIXTURES / "vlm" / "records.jsonl"), "--image-root", str(FIXTURES),
         "--model", TINY, "--out", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 2 and all(r["prompt"] == "prior" for r in rows)
