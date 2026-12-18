"""POST /api/xray-chat: answers about a stored X-ray, checked against the classifier."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.services.draft_service import DRAFTER, ReportDrafter
from backend.services.xray_chat import CHAT
from cxr.vlm.serving import RemoteVLM, VLMUnavailable

PATIENT = "MX-8924"  # seeded
FIXTURES = Path(__file__).resolve().parent / "fixtures"
PREVIOUS_THEN_CURRENT = ("synthetic_0.png", "synthetic_1.png")


class FakeVLM:
    def __init__(self, answer="The heart is enlarged.", error=None):
        self.answer, self.error, self.calls = answer, error, []

    def info(self):
        return {"model": "fake", "adapter": None}

    def stream(self, messages, max_new_tokens, thinking=(), use_adapter=False):
        self.calls.append({"messages": messages, "use_adapter": use_adapter})
        translating = len(messages) == 1
        for word in ("Перевод." if translating else self.answer).split(" "):
            yield word + " "
        if self.error:
            raise self.error


class FakeLabeler:
    """Stands in for CheXbert: "enlarged" means cardiomegaly is present."""

    def __init__(self):
        self._model = self

    def get_label(self, text, mode):
        from cxr.eval.metrics import CHEXBERT_LABELS

        return [1 if label == "Cardiomegaly" and "enlarged" in text else "" for label in CHEXBERT_LABELS]


@pytest.fixture
def vlm(monkeypatch):
    fake = FakeVLM()
    for name, value in {"vlm": fake, "labeler": FakeLabeler(), "vlm_reason": None, "flags_reason": None,
                        "thresholds": dict.fromkeys(DRAFTER.thresholds, 0.5)}.items():
        monkeypatch.setattr(DRAFTER, name, value)
    monkeypatch.setattr("backend.services.xray_chat.predict", lambda *a, **k: {"Cardiomegaly": 0.1, "Effusion": 0.9})
    return fake


@pytest.fixture(scope="module")
def scans(client):
    """The seeded patient's scans, newest first, after uploading two. (The seeded pictures are blank placeholders.)"""
    for name in ("synthetic_0.png", "synthetic_1.png"):
        res = client.post("/api/upload", files={"file": (name, (FIXTURES / name).read_bytes(), "image/png")},
                          data={"existing_patient_id": PATIENT})
        assert res.status_code == 200, res.text
    return res.json()["scans"]


def ask(client, scan_id, lang="en", text="Is the heart enlarged?", **extra):
    body = {"patient_id": PATIENT, "scan_id": scan_id, "lang": lang, "history": [{"role": "user", "text": text}]}
    return client.post("/api/xray-chat", json=body | extra)


def events(res):
    assert res.status_code == 200, res.text
    return [json.loads(line) for line in res.text.splitlines()]


def joined(evs, kind):
    return "".join(e["text"] for e in evs if e["type"] == kind).strip()


def test_answer_then_check(client, vlm, scans):
    evs = events(ask(client, scans[0]["scan_id"]))
    assert joined(evs, "text") == "The heart is enlarged."
    assert [e["type"] for e in evs][-2:] == ["check", "done"]
    check = next(e for e in evs if e["type"] == "check")
    assert check["status"] == "conflict"
    assert {f["label"]: f["kind"] for f in check["flags"]} == {
        "Cardiomegaly": "answer_reports", "Pleural Effusion": "not_mentioned"}
    assert vlm.calls[0]["use_adapter"] is False


def test_model_gets_the_image_and_question_but_no_patient_details(client, vlm, scans):
    events(ask(client, scans[0]["scan_id"]))
    content = [part for m in vlm.calls[0]["messages"] for part in m["content"]]
    assert sum(p["type"] == "image" for p in content) == 1
    text = " ".join(p["text"] for p in content if p["type"] == "text")
    patient = client.get(f"/api/patient/{PATIENT}").json()
    for private in (patient["name"], patient["last_name"], patient["id"], patient["phone"], scans[0]["scan_id"]):
        assert private and private not in text


def test_russian_is_translated_after_the_check(client, vlm, scans):
    evs = events(ask(client, scans[0]["scan_id"], lang="ru"))
    assert joined(evs, "text") == "The heart is enlarged." and joined(evs, "translation") == "Перевод."
    kinds = [e["type"] for e in evs]
    assert kinds.index("check") < kinds.index("translation")  # the warning does not wait for the translation
    assert not any(p["type"] == "image" for m in vlm.calls[1]["messages"] for p in m["content"])


def test_uzbek_gets_the_english_answer(client, vlm, scans):
    """MedGemma 1.5's Uzbek once reversed a finding, so it is never shown."""
    evs = events(ask(client, scans[0]["scan_id"], lang="uz"))
    assert len(vlm.calls) == 1 and not joined(evs, "translation")
    assert "uz" not in client.get("/api/xray-chat/status").json()["languages"]


def test_failed_translation_keeps_the_answer_and_says_so(client, vlm, scans, monkeypatch):
    monkeypatch.setattr("backend.services.xray_chat.translation_messages", lambda *a: 1 / 0)
    evs = events(ask(client, scans[0]["scan_id"], lang="ru"))
    assert joined(evs, "text") and evs[-1]["type"] == "error"


def test_without_chexbert_the_answer_is_marked_unchecked(client, vlm, scans, monkeypatch):
    monkeypatch.setattr(DRAFTER, "labeler", None)
    check = next(e for e in events(ask(client, scans[0]["scan_id"])) if e["type"] == "check")
    assert check == {"type": "check", "status": "not_checked", "flags": []}


def test_model_failure_is_an_error_event(client, vlm, scans):
    vlm.error = VLMUnavailable("the connection ended before the answer was complete")
    evs = events(ask(client, scans[0]["scan_id"]))
    assert evs[-1]["type"] == "error" and "done" not in [e["type"] for e in evs]


def test_empty_answer_is_an_error(client, vlm, scans):
    vlm.answer = ""
    assert events(ask(client, scans[0]["scan_id"]))[-1]["type"] == "error"


def test_compare_adds_the_previous_scan(client, vlm, scans):
    events(ask(client, scans[0]["scan_id"], compare=True))
    content = vlm.calls[0]["messages"][1]["content"]
    assert [p.get("text") for p in content if p["type"] == "text"][:2] == [
        "Previous chest X-ray:", "Current chest X-ray:"]
    sent = [p["image"].tobytes() for p in content if p["type"] == "image"]
    assert sent == [Image.open(FIXTURES / name).convert("RGB").tobytes() for name in PREVIOUS_THEN_CURRENT]
    # The oldest scan has nothing before it.
    assert ask(client, scans[-1]["scan_id"], compare=True).status_code == 400


def test_blank_picture_is_refused(client, vlm, scans):
    """Shown a blank image, MedGemma describes a normal chest, so it must never get one."""
    assert ask(client, scans[-1]["scan_id"]).status_code == 400
    assert not vlm.calls


def test_bad_requests(client, vlm, scans):
    scan_id = scans[0]["scan_id"]
    assert ask(client, "no-such-scan").status_code == 404
    assert ask(client, scan_id, patient_id="nobody").status_code == 404
    assert ask(client, scan_id, history=[{"role": "assistant", "text": "Hi"}]).status_code == 400
    assert ask(client, scan_id, text="x" * 5000).status_code == 422
    assert TestClient(app).post("/api/xray-chat", json={}).status_code == 401
    assert not vlm.calls


def test_without_a_model(client, scans):
    status = client.get("/api/xray-chat/status").json()
    assert status["available"] is False and status["reason"]
    assert ask(client, scans[0]["scan_id"]).status_code == 503


def test_remote_needs_consent_before_any_image_is_sent(client, vlm, scans, monkeypatch):
    monkeypatch.setattr(DRAFTER, "remote", True)
    assert client.get("/api/xray-chat/status").json()["remote"] is True
    assert ask(client, scans[0]["scan_id"]).status_code == 403
    image = {"file": ("x.png", b"not opened before consent", "image/png")}
    assert client.post("/api/draft", files=image).status_code == 403
    assert not vlm.calls
    assert ask(client, scans[0]["scan_id"], remote_ok=True).status_code == 200


@pytest.mark.parametrize("url, ok", [
    ("http://127.0.0.1:8001", True), ("http://localhost:8001", True), ("https://gpu.example.com", True),
    ("http://203.0.113.5:8001", False), ("ftp://127.0.0.1", False),
])
def test_remote_url_must_be_a_tunnel_or_https(monkeypatch, url, ok):
    """Plain http to another machine would send X-rays readable by anyone on the way."""
    monkeypatch.setenv("AVICENNA_VLM_URL", url)
    monkeypatch.setattr("cxr.eval.CheXbertLabeler", lambda: None)
    drafter = ReportDrafter()
    drafter.load()
    assert isinstance(drafter.vlm, RemoteVLM) is ok
    if not ok:
        assert "https" in drafter.vlm_reason


def test_chat_settings():
    assert CHAT.cfg["answer_languages"] == ["en", "ru"]
