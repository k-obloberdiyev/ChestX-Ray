"""POST /api/xray-chat: answers about a stored X-ray, checked against the classifier."""
import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.database.connection import SessionLocal
from backend.database.models import Scan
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
        self.p_yes, self.yes_no_calls = 0.9, []

    def info(self):
        return {"model": "fake", "adapter": None}

    def stream(self, messages, max_new_tokens, thinking=(), use_adapter=False):
        self.calls.append({"messages": messages, "use_adapter": use_adapter})
        translating = len(messages) == 1
        for word in ("Сердце увеличено." if translating else self.answer).split(" "):
            yield word + " "
        if self.error:
            raise self.error


    def yes_probability(self, messages, yes_words, no_words):
        self.yes_no_calls.append(messages)
        if isinstance(self.p_yes, Exception):
            raise self.p_yes
        return self.p_yes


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
    """The seeded patient's scans, newest first, after uploading two."""
    for name in ("synthetic_0.png", "synthetic_1.png"):
        res = client.post("/api/upload", files={"file": (name, (FIXTURES / name).read_bytes(), "image/png")},
                          data={"existing_patient_id": PATIENT})
        assert res.status_code == 200, res.text
    return res.json()["scans"]


@pytest.fixture
def cutoffs(monkeypatch, tmp_path):
    """Write a cut-offs file that matches the running model, prompt and question, with changes if asked."""
    def write(top=None, **finding):
        row = {"question": "Is the heart enlarged?", "cutoff": 0.95, "sensitivity": 0.7, "specificity": 0.8, "n": 70}
        path = tmp_path / "cutoffs.json"
        path.write_text(json.dumps({"model": "fake", "findings": {"Cardiomegaly": row | finding},
                                    "system_prompt_sha256": hashlib.sha256(CHAT.prompt.strip().encode()).hexdigest()}
                                   | (top or {})))
        monkeypatch.setitem(CHAT.cfg, "yes_cutoffs", str(path))

    monkeypatch.setitem(CHAT.cfg, "yes_cutoffs", str(tmp_path / "missing.json"))
    return write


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
    assert joined(evs, "text") == "The heart is enlarged." and joined(evs, "translation") == "Сердце увеличено."
    kinds = [e["type"] for e in evs]
    assert kinds.index("check") < kinds.index("translation")  # the warning does not wait for the translation
    assert not any(p["type"] == "image" for m in vlm.calls[1]["messages"] for p in m["content"])


def test_uzbek_gets_the_english_answer(client, vlm, scans):
    """MedGemma 1.5's Uzbek once reversed a finding, so it is never shown."""
    evs = events(ask(client, scans[0]["scan_id"], lang="uz"))
    assert len(vlm.calls) == 1 and not joined(evs, "translation")
    assert "uz" not in client.get("/api/xray-chat/status").json()["languages"]


def test_failed_translation_keeps_the_answer_and_says_so(client, vlm, scans, monkeypatch):
    monkeypatch.setattr("backend.services.xray_chat.translate", lambda *a: 1 / 0)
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
    """Shown a blank image, MedGemma describes a normal chest, so it must never get one. Databases made before
    2026-12-23 still have demo patients with this placeholder."""
    with SessionLocal() as db:
        db.query(Scan).filter(Scan.scan_id == scans[-1]["scan_id"]).one().original_image = "/static/samples/sample_pneumonia.png"
        db.commit()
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


def ready_made(client, scan_id, question_id, text="Yurak kattalashganmi?", **extra):
    history = [{"role": "user", "text": text, "question_id": question_id}]
    return ask(client, scan_id, history=history, **extra)


def yes_no(evs):
    return next((e for e in evs if e["type"] == "yes_no"), None)


def test_status_lists_the_ready_made_questions_even_without_a_model(client):
    status = client.get("/api/xray-chat/status").json()
    assert status["available"] is False
    groups = [g["id"] for g in status["question_groups"]]
    assert {"compare", "followup"} <= set(groups) and {q["group"] for q in status["questions"]} == set(groups)
    assert all(q["id"] and set(q["text"]) == {"uz", "ru", "en"} for q in status["questions"])


def test_model_gets_ready_made_questions_in_english(client, vlm, scans, cutoffs):
    """Also the earlier ones: the page sends the conversation in the doctor's language."""
    history = [{"role": "user", "text": "Yurak kattalashganmi?", "question_id": "cardiomegaly"},
               {"role": "assistant", "text": "No."},
               {"role": "user", "text": "Plevral suyuqlik bormi?", "question_id": "effusion"}]
    events(ask(client, scans[0]["scan_id"], lang="uz", history=history))
    texts = [p["text"] for m in vlm.calls[0]["messages"] for p in m["content"] if p["type"] == "text"]
    assert "Is the heart enlarged?" in texts and any(t.startswith("Is there a pleural effusion?") for t in texts)
    assert not any("bormi" in t or "kattalashganmi" in t for t in texts)


def test_unknown_ready_made_question_is_refused(client, vlm, scans):
    assert ready_made(client, scans[0]["scan_id"], "no-such-question").status_code == 400
    assert not vlm.calls


def test_tuned_yes_no_never_delays_the_check(client, vlm, scans, cutoffs):
    """The answer says yes; P(yes) 0.9 is above 0.5 but below the cut-off fitted for this question."""
    cutoffs()
    evs = events(ready_made(client, scans[0]["scan_id"], "cardiomegaly", compare=True))
    assert yes_no(evs) == {"type": "yes_no", "finding": "Cardiomegaly", "p_yes": 0.9, "cutoff": 0.95, "says": "no",
                           "sensitivity": 0.7, "specificity": 0.8, "n": 70, "answer_says": "yes"}
    assert [e["type"] for e in evs][-3:] == ["check", "yes_no", "done"]
    # Asked the way it was measured: one image, no conversation, English.
    content = vlm.yes_no_calls[0][-1]["content"]
    assert [p.get("text") for p in content] == [
        "Chest X-ray (frontal view):", None, "Is the heart enlarged?\nAnswer with one word: yes or no."]
    current = Image.open(FIXTURES / PREVIOUS_THEN_CURRENT[1]).convert("RGB")
    assert content[1]["image"].tobytes() == current.tobytes()


def test_p_yes_on_the_cut_off_is_a_yes(client, vlm, scans, cutoffs):
    cutoffs(cutoff=0.9)
    assert yes_no(events(ready_made(client, scans[0]["scan_id"], "cardiomegaly")))["says"] == "yes"


@pytest.mark.parametrize("answer, says", [
    ("No, the heart is not enlarged.", "no"),  # the first word wins over the stand-in labeler's "enlarged"
    ("The heart is enlarged.", "yes"), ("This cannot be judged here.", None), ("Nothing to add.", None),
])
def test_what_the_written_answer_says(client, vlm, scans, cutoffs, answer, says):
    cutoffs()
    vlm.answer = answer
    assert yes_no(events(ready_made(client, scans[0]["scan_id"], "cardiomegaly")))["answer_says"] == says


@pytest.mark.parametrize("top, finding", [
    ({"model": "another"}, {}), ({"system_prompt_sha256": "0" * 64}, {}), ({"findings": {}}, {}),
    ({}, {"question": "Is the heart big?"}), ({"findings": None}, {}), ({}, {"cutoff": None}),
])
def test_cut_off_for_something_else_is_not_used(client, vlm, scans, cutoffs, top, finding):
    cutoffs(top, **finding)
    evs = events(ready_made(client, scans[0]["scan_id"], "cardiomegaly"))
    assert yes_no(evs) is None and evs[-1]["type"] == "done" and joined(evs, "text")


def test_no_tuned_result_without_a_file_or_for_a_typed_question(client, vlm, scans, cutoffs):
    assert yes_no(events(ready_made(client, scans[0]["scan_id"], "cardiomegaly"))) is None
    cutoffs()
    assert yes_no(events(ask(client, scans[0]["scan_id"], text="Is this heart big?"))) is None
    assert not vlm.yes_no_calls


def test_failed_yes_no_keeps_the_answer_and_the_check(client, vlm, scans, cutoffs):
    cutoffs()
    vlm.p_yes = VLMUnavailable("model server failed")
    evs = events(ready_made(client, scans[0]["scan_id"], "cardiomegaly"))
    assert yes_no(evs) is None and joined(evs, "text")
    assert [e["type"] for e in evs][-2:] == ["check", "done"]


def test_a_stopped_list_is_reported(client, vlm, scans):
    vlm.answer = "Opacity on the left. Opacity on the right. Opacity on the left upper. Opacity on the right upper."
    evs = events(ask(client, scans[0]["scan_id"]))
    assert "".join(e["text"] for e in evs if e["type"] == "text").strip() == "Opacity on the left. Opacity on the right."
    assert "repeats" in [e["type"] for e in evs] and evs[-1]["type"] == "done"
    vlm.answer = "The heart is enlarged."
    assert "repeats" not in [e["type"] for e in events(ask(client, scans[0]["scan_id"]))]


CARDIOMEGALY = next(q["text"] for q in CHAT.cfg["questions"] if q["id"] == "cardiomegaly")


@pytest.mark.parametrize("typed", [CARDIOMEGALY["uz"], "yurak  kattalashganmi", CARDIOMEGALY["ru"]])
def test_a_typed_ready_made_question_reaches_the_model_in_english(client, vlm, scans, cutoffs, typed):
    cutoffs()
    evs = events(ask(client, scans[0]["scan_id"], text=typed))
    asked = vlm.calls[0]["messages"][-1]["content"][-1]["text"]
    assert asked.startswith("Is the heart enlarged?") and typed not in asked
    assert yes_no(evs) and "untested_language" not in [e["type"] for e in evs]  # as if it had been picked


@pytest.mark.parametrize("typed, warned", [
    ("Chap o\u2018pkada nima bor?", True), ("Yurak normalmi yoki kattami", True), ("Ўпкада нима бор?", True),
    ("What is at the lung's edge?", False), ("Is there a semi-solid nodule?", False), ("Где затемнение?", False)])
def test_other_typed_uzbek_questions_get_a_warning_before_the_answer(client, vlm, scans, typed, warned):
    evs = events(ask(client, scans[0]["scan_id"], text=typed))
    assert (evs[0]["type"] == "untested_language") is warned and evs[-1]["type"] == "done"


def test_answers_end_before_they_run_on(client, vlm, scans):
    """"Is there an opacity?" was answered, then the same seven sentences came again and again (2026-12-25)."""
    vlm.answer = " ".join(f"Statement {word} is here." for word in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine"))

    def last(**asked):
        evs = events(ask(client, scans[0]["scan_id"], **asked))
        assert "repeats" not in [e["type"] for e in evs]
        return "".join(e["text"] for e in evs if e["type"] == "text").split()[-3]

    assert last(text="Is the heart enlarged?") == "three"
    assert last(text="Umumiy") == last(text="Describe the findings") == last(text="Is the stent in place?") == "eight"


def test_other_wordings_belong_to_one_question_only():
    plain = [text.lower().strip("?") for q in CHAT.cfg["questions"] for text in (*q["text"].values(), *q.get("also", ()))]
    assert len(plain) == len(set(plain))
