"""Phase 7 draft-report API: degraded mode without the VLM, and the full path with a tiny Gemma 3."""
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.draft_service import DRAFTER, ReportDrafter
from cxr.eval.metrics import CHEXBERT_LABELS
from cxr.vlm.serving import VLMUnavailable

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CURRENT = (FIXTURES / "synthetic_0.png").read_bytes()
PRIOR = (FIXTURES / "synthetic_1.png").read_bytes()
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"


def test_status_without_vlm(client):
    res = client.get("/api/draft/status")
    assert res.status_code == 200
    body = res.json()
    assert body["vlm_available"] is False and "disabled" in body["vlm_reason"]
    assert "not for clinical use" in body["notice"]


def test_draft_without_vlm_still_returns_classifier(client):
    res = client.post("/api/draft", files={"file": ("x.png", CURRENT, "image/png")})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["report"] is None and body["flags"] is None
    assert len(body["classifier"]["raw"]) == 18
    assert set(body["classifier"]["scores"]) == set(body["classifier"]["thresholds"])
    assert len(body["classifier"]["scores"]) == 11


def test_draft_requires_login():
    res = TestClient(app).post("/api/draft", files={"file": ("x.png", CURRENT, "image/png")})
    assert res.status_code == 401


def test_draft_rejects_non_image(client):
    res = client.post("/api/draft", files={"file": ("x.png", b"not an image", "image/png")})
    assert res.status_code == 400


def test_failed_model_load_degrades(monkeypatch):
    monkeypatch.setenv("AVICENNA_VLM", "1")
    monkeypatch.setenv("AVICENNA_VLM_MODEL", "/nonexistent/model")
    drafter = ReportDrafter()
    drafter.load()  # must not raise
    status = drafter.status()
    assert status["vlm_available"] is False and status["vlm_reason"].startswith("could not load")


@pytest.fixture
def tiny_drafter(monkeypatch):
    pytest.importorskip("transformers")
    from cxr.vlm.infer import load_template, load_vlm
    from cxr.vlm.serving import LocalVLM

    model, processor = load_vlm(TINY, dtype="float32", device="cpu")
    prompts = Path(__file__).resolve().parent.parent / "configs" / "prompts"

    def labeler(reports):  # stands in for CheXbert: every draft "reports" cardiomegaly
        row = np.zeros(len(CHEXBERT_LABELS), dtype=int)
        row[CHEXBERT_LABELS.index("Cardiomegaly")] = 1
        return np.stack([row for _ in reports])

    calls = []
    generate = DRAFTER._generate

    def spy(record, template, image_root, base_model=False):
        calls.append({"record": dict(record), "base_model": base_model})
        return generate(record, template, image_root, base_model)

    for name, value in {"vlm": LocalVLM(model, processor, TINY), "template": load_template("prior", prompts),
                        "box_template": load_template("boxes", prompts), "labeler": labeler,
                        "vlm_reason": None, "flags_reason": None, "_generate": spy}.items():
        monkeypatch.setattr(DRAFTER, name, value)
    monkeypatch.setitem(DRAFTER.vlm_cfg, "max_new_tokens", 8)
    return calls


def test_draft_keeps_classifier_when_the_server_drops(client, tiny_drafter, monkeypatch):
    def lost(*args, **kwargs):
        raise VLMUnavailable("the connection ended before the answer was complete")

    monkeypatch.setattr(DRAFTER.vlm, "stream", lost)
    body = client.post("/api/draft", files={"file": ("x.png", CURRENT, "image/png")}).json()
    assert body["report"] is None and body["vlm_available"] is False
    assert "before the answer was complete" in body["vlm_reason"] and len(body["classifier"]["raw"]) == 18


def test_draft_with_tiny_vlm(client, tiny_drafter):
    res = client.post(
        "/api/draft",
        files={"file": ("cur.png", CURRENT, "image/png"), "prior": ("prior.png", PRIOR, "image/png")},
        data={"indication": "Cough.", "prior_report": "FINDINGS: Small left effusion."},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["vlm_available"] is True
    assert set(body["report"]) == {"findings", "impression", "boxes"}
    # The random tiny model writes no boxes, so the zero-shot box pass ran on the base model.
    assert [c["base_model"] for c in tiny_drafter] == [False, True]
    record = tiny_drafter[0]["record"]
    assert record["prior_image"] == "prior.png" and record["prior_report"] == "FINDINGS: Small left effusion."
    assert record["indication"] == "Cough."
    # Flags compare the fake "draft reports cardiomegaly" against the classifier's scores.
    scores, thresholds = body["classifier"]["scores"], body["classifier"]["thresholds"]
    expected = {lab for lab, s in scores.items() if (s >= thresholds[lab]) != (lab == "Cardiomegaly")}
    assert {f["label"] for f in body["flags"]} == expected


def test_draft_ends_a_looping_report(client, tiny_drafter, monkeypatch):
    """The real MedGemma 1.5 filled a pneumonia draft with repeats until its token limit (2026-12-23)."""
    def loop(*args, **kwargs):
        yield "FINDINGS: Normal heart. "
        while True:
            yield "Small opacity on the left. Small opacity on the right. "

    monkeypatch.setattr(DRAFTER.vlm, "stream", loop)
    report = client.post("/api/draft", files={"file": ("x.png", CURRENT, "image/png")}).json()["report"]
    assert report["findings"] == "Normal heart. Small opacity on the left. Small opacity on the right."
