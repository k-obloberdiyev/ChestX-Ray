"""POST /api/study-chat: questions about a stored CT or MRI study (experimental), answered from captioned slices.

The Study table belongs to Part B. Here a stand-in table with the contract's columns (docs/VOLUME_DESIGN.md) is
put in its place, so the real query in find_study runs, and the stored volumes are written as Part B stores them.
"""
import json
import sys
import types
import uuid
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import JSON, Column, Integer, String
from sqlalchemy.orm import declarative_base

from backend.config import UPLOAD_DIR
from backend.database import models
from backend.database.connection import engine
from backend.main import app
from backend.services import study_chat as study_chat_service
from backend.services.draft_service import DRAFTER
from backend.services.study_chat import STUDY_CHAT, read_series
from cxr.vlm.serving import VLMUnavailable
from cxr.vlm.volume_chat import request_sha256
from cxr.volume import pick_slices
from cxr.volume.regions import slice_rule

PATIENT = "MX-8924"  # seeded
OTHER = "MX-8925"    # seeded too
FakeBase = declarative_base()


class FakeStudy(FakeBase):
    __tablename__ = "test_chat_studies"  # not Part B's "studies": both can exist while this test runs
    id = Column(Integer, primary_key=True, autoincrement=True)
    study_id = Column(String, index=True)
    patient_id = Column(String, index=True)
    modality = Column(String)
    body_part = Column(String)
    description = Column(String)
    n_slices = Column(Integer)
    spacing = Column(JSON)
    presets = Column(JSON)
    folder = Column(String)
    status = Column(String)
    created_at = Column(String)


def store(db_session, patient_id, modality, n, description="AX FLAIR DOE^JANE 1962"):
    """Write a study the way Part B stores it: UPLOAD_DIR/studies/<study_id>/volume.npy + meta.json."""
    study_id = uuid.uuid4().hex
    folder = Path(UPLOAD_DIR) / "studies" / study_id
    folder.mkdir(parents=True)
    if modality == "CT":  # lung (-800 HU) with a +50 HU "nodule" in the middle slices
        vol = np.full((n, 32, 32), -800, np.int16)
        vol[n // 3: 2 * n // 3, 12:18, 12:18] = 50
    else:  # brightness rises slice by slice, so the order can be checked
        vol = (np.arange(n, dtype=np.float16)[:, None, None] * np.ones((1, 32, 32), np.float16)) * 10
    np.save(folder / "volume.npy", vol)
    (folder / "meta.json").write_text(json.dumps({"modality": modality}))
    db_session.add(FakeStudy(study_id=study_id, patient_id=patient_id, modality=modality, body_part="CHEST",
                             description=description, n_slices=n, spacing=[2.0, 0.7, 0.7], presets=["lung"],
                             folder=study_id, status="ready", created_at="2026-12-22T00:00:00"))
    db_session.commit()
    return study_id


@pytest.fixture(scope="module")
def studies(client):
    from backend.database.connection import SessionLocal

    FakeBase.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        yield {"ct": store(db, PATIENT, "CT", 60), "mr": store(db, PATIENT, "MR", 20),
               "small": store(db, PATIENT, "CT", 12), "other": store(db, OTHER, "CT", 30)}
    finally:
        db.close()
        FakeBase.metadata.drop_all(bind=engine)


@pytest.fixture(autouse=True)
def feature(monkeypatch):
    monkeypatch.setattr(models, "Study", FakeStudy, raising=False)
    monkeypatch.setitem(STUDY_CHAT.volume_cfg, "enabled", True)


class FakeVLM:
    def __init__(self, answer="No nodule is seen on slice 31."):
        self.answer, self.error, self.calls = answer, None, []
        self.p_yes, self.yes_no_calls = 0.9, []

    def info(self):
        return {"model": "fake", "adapter": None}

    def stream(self, messages, max_new_tokens, thinking=(), use_adapter=False):
        self.calls.append({"messages": messages, "use_adapter": use_adapter})
        translating = len(messages) == 1
        for word in ("На срезе 31 узел не виден." if translating else self.answer).split(" "):
            yield word + " "
        if self.error:
            raise self.error

    def yes_probability(self, messages, yes_words, no_words):
        self.yes_no_calls.append(messages)
        if isinstance(self.p_yes, Exception):
            raise self.p_yes
        return self.p_yes


@pytest.fixture
def vlm(monkeypatch):
    fake = FakeVLM()
    monkeypatch.setitem(STUDY_CHAT.cfg, "wait_for_marks", {})  # no detector runs here; the wait has its own test
    monkeypatch.setattr(DRAFTER, "vlm", fake)
    monkeypatch.setattr(DRAFTER, "vlm_reason", None)
    return fake


@pytest.fixture
def cutoffs(monkeypatch, tmp_path):
    """Write a cut-offs file that matches the running model and request, with changes if asked."""
    def write(entry=None, modality="CT", **row):
        line = {"question": "Is there a lung nodule?", "cutoff": 0.95, "sensitivity": 0.8, "specificity": 0.7,
                "n": 120}
        fitted = {modality: {"model": "fake", "max_slices": STUDY_CHAT.cfg["max_slices"],
                             "request_sha256": request_sha256(STUDY_CHAT.prompts["CT"], STUDY_CHAT.cfg["intro"]["CT"],
                                                              slice_rule(STUDY_CHAT.volume_cfg)),
                             "findings": {"lung_nodule": line | row}} | (entry or {})}
        path = tmp_path / "cutoffs.json"
        path.write_text(json.dumps(fitted))
        monkeypatch.setitem(STUDY_CHAT.cfg, "yes_cutoffs", str(path))

    monkeypatch.setitem(STUDY_CHAT.cfg, "yes_cutoffs", str(tmp_path / "missing.json"))
    return write


def ask(client, study_id, lang="en", text="Is the trachea in the midline?", patient_id=PATIENT, **extra):
    body = {"patient_id": patient_id, "study_id": study_id, "lang": lang, "history": [{"role": "user", "text": text}]}
    return client.post("/api/study-chat", json=body | extra)


def ready_made(client, study_id, question_id, text="O'pkada tugun bormi?", **extra):
    return ask(client, study_id, history=[{"role": "user", "text": text, "question_id": question_id}], **extra)


def events(res):
    assert res.status_code == 200, res.text
    return [json.loads(line) for line in res.text.splitlines()]


def joined(evs, kind):
    return "".join(e["text"] for e in evs if e["type"] == kind).strip()


def first_turn(call):
    return call["messages"][1]["content"]


def captions(call):
    return [p["text"] for p in first_turn(call) if p["type"] == "text" and p["text"].startswith("SLICE ")]


def test_answer_then_the_slices_the_model_saw(client, vlm, studies):
    evs = events(ask(client, studies["ct"]))
    kinds = [e["type"] for e in evs]
    assert set(kinds[:-2]) == {"text"} and kinds[-2:] == ["slices", "done"]  # no check: none exists for CT yet
    assert joined(evs, "text") == "No nodule is seen on slice 31."
    slices = next(e for e in evs if e["type"] == "slices")
    assert slices == {"type": "slices", "indices": pick_slices(60, 24), "total": 60}
    assert vlm.calls[0]["use_adapter"] is False


def test_slice_indices_and_captions_agree(client, vlm, studies):
    """The page shows slice `indices[k]` (0-based) where the model read "SLICE indices[k]+1 of N"."""
    evs = events(ask(client, studies["ct"]))
    indices = next(e for e in evs if e["type"] == "slices")["indices"]
    assert captions(vlm.calls[0]) == [f"SLICE {i + 1} of 60" for i in indices]
    content = first_turn(vlm.calls[0])
    assert [p["type"] for p in content] == ["text"] + ["image", "text"] * len(indices) + ["text"]
    assert content[0]["text"] == STUDY_CHAT.cfg["intro"]["CT"]


def test_max_slices_is_respected(client, vlm, studies, monkeypatch):
    monkeypatch.setitem(STUDY_CHAT.cfg, "max_slices", 5)
    evs = events(ask(client, studies["ct"]))
    assert next(e for e in evs if e["type"] == "slices")["indices"] == [0, 15, 30, 44, 59]
    assert sum(p["type"] == "image" for p in first_turn(vlm.calls[0])) == 5
    vlm.calls.clear()
    monkeypatch.setitem(STUDY_CHAT.cfg, "max_slices", 24)
    events(ask(client, studies["small"]))  # 12 slices: all of them
    assert captions(vlm.calls[0]) == [f"SLICE {i} of 12" for i in range(1, 13)]


def test_ct_slices_carry_the_three_windows(client, vlm, studies):
    events(ask(client, studies["ct"]))
    content = first_turn(vlm.calls[0])
    indices = pick_slices(60, 24)
    k = next(k for k, i in enumerate(indices) if 20 <= i < 40)  # a slice through the nodule
    rgb = np.asarray(content[1 + 2 * k]["image"])
    # -800 HU lung: red (-1024..1024) 28, green (-135..215) and blue (0..80) black.
    assert rgb[0, 0].tolist() == [28, 0, 0]
    # +50 HU nodule: red 134, green 135, blue 159 (the brain window is the narrowest, so brightest here).
    assert np.abs(rgb[14, 14].astype(int) - [134, 135, 159]).max() <= 1
    assert vlm.calls[0]["messages"][0]["content"][0]["text"] == STUDY_CHAT.prompts["CT"].strip()


def test_mr_gets_its_own_prompt_and_grey_slices_in_order(client, vlm, studies):
    events(ask(client, studies["mr"]))
    call = vlm.calls[0]
    assert call["messages"][0]["content"][0]["text"] == STUDY_CHAT.prompts["MR"].strip()
    assert first_turn(call)[0]["text"] == STUDY_CHAT.cfg["intro"]["MR"]
    # Slices 1-2 (0 and 10) are below the head threshold: empty slices are not shown (cxr.volume.regions).
    assert captions(call) == [f"SLICE {i} of 20" for i in range(3, 21)]
    images = [np.asarray(p["image"]) for p in first_turn(call) if p["type"] == "image"]
    assert all((im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all() for im in images)
    means = [im.mean() for im in images]
    assert means == sorted(means) and means[0] < means[-1]


def test_model_gets_pixels_and_questions_but_no_patient_or_study_details(client, vlm, studies):
    events(ask(client, studies["ct"], text="Is there a nodule?"))
    content = [part for m in vlm.calls[0]["messages"] for part in m["content"]]
    text = " ".join(p["text"] for p in content if p["type"] == "text")
    patient = client.get(f"/api/patient/{PATIENT}").json()
    for private in (patient["name"], patient["last_name"], patient["id"], patient["phone"], studies["ct"],
                    "DOE", "JANE", "1962", "FLAIR", "CHEST"):
        assert private and private not in text, private
    assert all(p["image"].info == {} or "exif" not in p["image"].info for p in content if p["type"] == "image")


def test_russian_is_translated_after_the_slices(client, vlm, studies):
    evs = events(ask(client, studies["ct"], lang="ru"))
    assert joined(evs, "text") == "No nodule is seen on slice 31." and joined(evs, "translation") == "На срезе 31 узел не виден."
    kinds = [e["type"] for e in evs]
    assert kinds.index("slices") < kinds.index("translation") and kinds[-1] == "done"
    translation = vlm.calls[1]["messages"]
    assert not any(p["type"] == "image" for m in translation for p in m["content"])
    assert "Russian" in translation[0]["content"][0]["text"]


def test_uzbek_gets_the_english_answer(client, vlm, studies):
    """As in the X-ray chat: MedGemma 1.5's Uzbek once reversed a finding, so it is never shown."""
    evs = events(ask(client, studies["ct"], lang="uz"))
    assert len(vlm.calls) == 1 and not joined(evs, "translation") and evs[-1]["type"] == "done"
    assert client.get("/api/study-chat/status").json()["languages"] == ["en", "ru"]


def test_failed_translation_keeps_the_answer_and_says_so(client, vlm, studies, monkeypatch):
    monkeypatch.setattr("backend.services.study_chat.translate", lambda *a: 1 / 0)
    evs = events(ask(client, studies["ct"], lang="ru"))
    assert joined(evs, "text") and evs[-1]["type"] == "error"


def test_model_failure_and_empty_answer_are_error_events(client, vlm, studies):
    vlm.error = VLMUnavailable("the connection ended before the answer was complete")
    evs = events(ask(client, studies["ct"]))
    assert evs[-1]["type"] == "error" and "done" not in [e["type"] for e in evs]
    vlm.error, vlm.answer = None, ""
    evs = events(ask(client, studies["ct"]))
    assert evs[-1]["type"] == "error" and "slices" not in [e["type"] for e in evs]


def test_history_is_trimmed_and_slices_stay_in_the_first_kept_question(client, vlm, studies):
    history = []
    for k in range(6):
        history += [{"role": "user", "text": f"question {k}"}, {"role": "assistant", "text": f"answer {k}"}]
    history.append({"role": "user", "text": "last question"})
    events(ask(client, studies["ct"], history=history))
    msgs = vlm.calls[0]["messages"]
    assert len(msgs) == 1 + 2 * STUDY_CHAT.cfg["max_turns"] - 1
    kept = 6 - (STUDY_CHAT.cfg["max_turns"] - 1)
    assert msgs[1]["content"][-1]["text"] == f"question {kept}"
    assert sum(p["type"] == "image" for m in msgs for p in m["content"]) == 24
    assert not any(p["type"] == "image" for m in msgs[2:] for p in m["content"])


def test_ready_made_questions_reach_the_model_in_english(client, vlm, studies, cutoffs):
    history = [{"role": "user", "text": "O'pkada tugun bormi?", "question_id": "ct_nodule"},
               {"role": "assistant", "text": "No."},
               {"role": "user", "text": "Pnevmotoraks bormi?", "question_id": "ct_pneumothorax"}]
    events(ask(client, studies["ct"], lang="uz", history=history))
    texts = [p["text"] for m in vlm.calls[0]["messages"] for p in m["content"] if p["type"] == "text"]
    assert "Is there a lung nodule?" in texts and any(t.startswith("Is there a pneumothorax?") for t in texts)
    assert not any("bormi" in t for t in texts)


def test_brain_mri_yes_no_questions_ask_for_a_short_answer(client, vlm, studies):
    def asked(study, question_id, text="?"):
        vlm.calls.clear()
        events(ask(client, studies[study], history=[{"role": "user", "text": text, "question_id": question_id}]))
        return vlm.calls[0]["messages"][-1]["content"][-1]["text"]

    assert "at most two sentences" in asked("mr", "mr_mass")
    assert "at most five sentences" in asked("mr", "mr_describe")
    assert "sentences" not in asked("mr", None, "Is there a mass?") + asked("ct", "ct_nodule")


def test_brain_mri_answers_end_at_the_length_asked_for(client, vlm, studies):
    """The model was asked for five sentences and wrote fourteen, with a warning under them (2026-12-23)."""
    vlm.answer = ("The MRI shows a large mass. There is midline shift. There is hemorrhage. There is edema. The ventricles are "
                  "compressed. The orbits appear normal. The sinuses appear normal. The scalp appears normal. "
                  "The calvarium appears normal. The facial bones appear normal.")

    def shown(study, question_id, text="?"):
        evs = events(ask(client, studies[study], history=[{"role": "user", "text": text, "question_id": question_id}]))
        return "".join(e["text"] for e in evs if e["type"] == "text").strip(), "repeats" in [e["type"] for e in evs]

    assert shown("mr", "mr_describe") == (vlm.answer.split(" The orbits")[0], False)
    assert shown("mr", "mr_mass") == ("The MRI shows a large mass. There is midline shift.", False)
    # Chest CT is not asked for a length, but its yes/no answers end after two sentences too.
    assert shown("ct", "ct_nodule") == shown("mr", "mr_mass")
    assert vlm.calls[-2]["messages"][-1]["content"][-1]["text"].startswith("Is there a lung nodule?\nAnswer in English")
    assert shown("mr", None, "Is there a cyst?") == shown("mr", "mr_describe")


@pytest.mark.parametrize("study, typed, lang, says", [
    ("ct", "Describe the findings", "en", "Pick a ready-made question"), ("ct", "Umumiy", "uz", "tayyor savollardan"),
    ("ct", "Is there anything wrong with this patient?", "ru", "готовый вопрос"), ("ct", "Bu normalmi?", "uz", "tayyor savollardan"),
    ("ct", "How big is it?", "en", "reliable size"), ("mr", "O\u2018sma o\u2018lchami qancha?", "uz", "o'lchamni ishonchli"),
    ("mr", "Is there a midline shift?", "en", "Judge them on the slices"), ("mr", "Miya qorinchalari kengayganmi?", "uz", "o'zingiz baholang"),
])
def test_questions_the_model_answers_badly_get_a_fixed_answer(client, vlm, studies, study, typed, lang, says):
    evs = events(ask(client, studies[study], lang=lang, history=[{"role": "user", "text": typed}]))
    assert [e["type"] for e in evs] == ["fixed", "text", "done"] and says in evs[1]["text"]
    assert not vlm.calls


def test_the_model_never_sees_a_fixed_answer(client, vlm, studies):
    history = [{"role": "user", "text": "Is there a lung nodule?"}, {"role": "assistant", "text": "Yes."},
               {"role": "user", "text": "How big is it?"}, {"role": "assistant", "text": "FIXED"},
               {"role": "user", "text": "Is there a pneumothorax?"}]
    events(ask(client, studies["ct"], history=history))
    texts = [p["text"] for m in vlm.calls[0]["messages"] for p in m["content"] if p["type"] == "text"]
    assert "Is there a lung nodule?" in texts and "FIXED" not in texts and "How big is it?" not in texts


def test_ct_has_no_overview_question(client, vlm, studies):
    questions = client.get("/api/study-chat/status").json()["questions"]
    assert {q["group"] for q in questions if q["modality"] == "CT"} == {"lungs", "pleura", "mediastinum", "followup"}
    assert "mr_describe" in {q["id"] for q in questions}


def test_a_question_waits_for_the_marks_of_a_fresh_ct(monkeypatch):
    from types import SimpleNamespace
    answers = [{"status": "pending"}, {"status": "pending"}, {"status": "done", "items": []}]
    monkeypatch.setattr("backend.services.study_findings.get_findings", lambda s: answers.pop(0) if len(answers) > 1 else answers[0])
    monkeypatch.setattr("backend.services.study_chat.time.sleep", lambda s: None)
    assert study_chat_service.study_findings(SimpleNamespace(modality="MR"))["status"] == "pending"
    assert study_chat_service.study_findings(SimpleNamespace(modality="CT"))["status"] == "done"


def test_unknown_or_other_modality_question_is_refused(client, vlm, studies):
    assert ready_made(client, studies["ct"], "no-such-question").status_code == 400
    assert ready_made(client, studies["ct"], "mr_mass").status_code == 400  # an MRI question about a CT
    assert ready_made(client, studies["mr"], "ct_nodule").status_code == 400
    assert not vlm.calls


def test_not_found_paths(client, vlm, studies, monkeypatch):
    assert ask(client, "no-such-study").status_code == 404
    assert ask(client, studies["other"]).status_code == 404            # another patient's study
    assert ask(client, studies["ct"], patient_id=OTHER).status_code == 404
    assert ask(client, studies["ct"], patient_id="nobody").status_code == 404
    monkeypatch.setitem(STUDY_CHAT.volume_cfg, "enabled", False)       # the feature is off
    assert ask(client, studies["ct"]).status_code == 404
    assert client.get("/api/study-chat/status").status_code == 404
    assert not vlm.calls


def test_missing_files_are_not_found(client, vlm, studies, monkeypatch):
    def gone(db, patient_id, study_id):  # the row is there, its folder is not
        return types.SimpleNamespace(study_id=study_id, folder=study_id, modality="CT", spacing=[1, 1, 1],
                                     description="", body_part="")

    monkeypatch.setattr("backend.api.v1.endpoints.study_chat.find_study", gone)
    assert ask(client, "deleted-study").status_code == 404
    assert not vlm.calls


@pytest.mark.parametrize("folder, modality", [("../../etc", "CT"), ("", "CT"), (None, "XA")])
def test_stored_study_outside_the_folder_or_of_another_modality_is_refused(folder, modality, studies):
    from backend.services.study_chat import StudyFilesMissing

    study = types.SimpleNamespace(study_id=studies["ct"] if folder is None else "", folder=folder, modality=modality,
                                  spacing=[1, 1, 1], description="", body_part="")
    with pytest.raises(StudyFilesMissing):
        read_series(study)


def test_bad_requests(client, vlm, studies):
    assert ask(client, studies["ct"], history=[{"role": "assistant", "text": "Hi"}]).status_code == 400
    assert ask(client, studies["ct"], text="x" * 5000).status_code == 422
    assert TestClient(app).post("/api/study-chat", json={}).status_code == 401
    assert TestClient(app).get("/api/study-chat/status").status_code == 401
    assert not vlm.calls


def test_without_a_model(client, studies):
    status = client.get("/api/study-chat/status").json()
    assert status["available"] is False and status["reason"]
    res = ask(client, studies["ct"])
    assert res.status_code == 503


def test_remote_needs_consent_before_any_slice_is_sent(client, vlm, studies, monkeypatch):
    monkeypatch.setattr(DRAFTER, "remote", True)
    assert client.get("/api/study-chat/status").json()["remote"] is True
    res = ask(client, studies["ct"])
    assert res.status_code == 403 and "CT/MRI" in res.json()["detail"]
    assert not vlm.calls
    assert ask(client, studies["ct"], remote_ok=True).status_code == 200


def test_status_lists_questions_for_both_modalities(client):
    status = client.get("/api/study-chat/status").json()
    assert status["notice"].startswith("Experimental") and status["max_slices"] == 24
    groups = {g["id"] for g in status["question_groups"]}
    assert "followup" in groups and {q["group"] for q in status["questions"]} == groups
    assert {q["modality"] for q in status["questions"]} == {"CT", "MR"}
    assert all(set(q["text"]) == {"uz", "ru", "en"} for q in status["questions"])


def yes_no(evs):
    return next((e for e in evs if e["type"] == "yes_no"), None)


def test_tuned_yes_no_on_a_matching_cut_off(client, vlm, studies, cutoffs):
    """The answer says no; P(yes) 0.9 is above 0.5 but below the cut-off fitted for this question."""
    cutoffs()
    vlm.answer = "No, no nodule is seen."
    evs = events(ready_made(client, studies["ct"], "ct_nodule"))
    assert yes_no(evs) == {"type": "yes_no", "finding": "lung_nodule", "p_yes": 0.9, "cutoff": 0.95, "says": "no",
                           "sensitivity": 0.8, "specificity": 0.7, "n": 120, "answer_says": "no"}
    assert [e["type"] for e in evs][-3:] == ["slices", "yes_no", "done"]
    # Asked the way it was fitted: the same slices, one question, the yes/no instruction.
    content = vlm.yes_no_calls[0][1]["content"]
    assert content[-1]["text"] == "Is there a lung nodule?\nAnswer with one word: yes or no."
    sent = [p["image"].tobytes() for p in content if p["type"] == "image"]
    assert sent == [p["image"].tobytes() for p in first_turn(vlm.calls[0]) if p["type"] == "image"]


def test_p_yes_on_the_cut_off_is_a_yes(client, vlm, studies, cutoffs):
    cutoffs(cutoff=0.9)
    assert yes_no(events(ready_made(client, studies["ct"], "ct_nodule")))["says"] == "yes"


@pytest.mark.parametrize("entry, modality, row", [
    ({"model": "another"}, "CT", {}), ({"request_sha256": "0" * 64}, "CT", {}), ({"max_slices": 12}, "CT", {}),
    ({}, "MR", {}), ({}, "CT", {"question": "Is there a nodule?"}), ({"findings": {}}, "CT", {}),
    ({}, "CT", {"cutoff": None}),
])
def test_cut_off_for_something_else_is_not_used(client, vlm, studies, cutoffs, entry, modality, row):
    cutoffs(entry, modality, **row)
    evs = events(ready_made(client, studies["ct"], "ct_nodule"))
    assert yes_no(evs) is None and evs[-1]["type"] == "done" and joined(evs, "text")
    assert not vlm.yes_no_calls


def test_no_tuned_result_without_a_file_or_for_a_typed_question(client, vlm, studies, cutoffs):
    assert yes_no(events(ready_made(client, studies["ct"], "ct_nodule"))) is None
    cutoffs()
    assert yes_no(events(ask(client, studies["ct"], text="Is there a lung nodule on the left?"))) is None
    assert yes_no(events(ready_made(client, studies["mr"], "mr_describe"))) is None
    assert not vlm.yes_no_calls


def test_failed_yes_no_keeps_the_answer(client, vlm, studies, cutoffs):
    cutoffs()
    vlm.p_yes = VLMUnavailable("model server failed")
    evs = events(ready_made(client, studies["ct"], "ct_nodule"))
    assert yes_no(evs) is None and joined(evs, "text")
    assert [e["type"] for e in evs][-2:] == ["slices", "done"]


def test_cut_off_fitted_on_the_old_even_slices_is_not_used(client, vlm, studies, cutoffs):
    """Fitted before region slices: the same prompt and intro, but no slice rule in its fingerprint."""
    cutoffs({"request_sha256": request_sha256(STUDY_CHAT.prompts["CT"], STUDY_CHAT.cfg["intro"]["CT"])})
    assert yes_no(events(ready_made(client, studies["ct"], "ct_nodule"))) is None and not vlm.yes_no_calls


# --- detector findings (Part N writes backend/services/study_findings.py; a stand-in module here)
FLAGGED = {"status": "done", "model": "fake detector", "notice": "Experimental", "items": [
    {"kind": "nodule", "slice": 40, "slices": [38, 42], "center": [40, 15, 15], "size_mm": 6.0, "score": 0.9}]}
LINE = "A detector flagged slices 39-43; it can be wrong. Check those and the rest."


def fake_findings(monkeypatch, result):
    """Put a get_findings that returns (or raises) `result` where the chat imports it; None: the module is missing."""
    calls = []
    if result is None:
        monkeypatch.setitem(sys.modules, "backend.services.study_findings", None)  # import -> ImportError
        return calls
    module = types.ModuleType("backend.services.study_findings")

    def get_findings(study):
        calls.append(study.study_id)
        if isinstance(result, Exception):
            raise result
        return result

    module.get_findings = get_findings
    monkeypatch.setitem(sys.modules, "backend.services.study_findings", module)
    return calls


def seen(evs):
    return next(e for e in evs if e["type"] == "slices")["indices"]


def test_flagged_slices_are_shown_first_and_named_in_the_intro(client, vlm, studies, monkeypatch):
    calls = fake_findings(monkeypatch, FLAGGED)
    evs = events(ask(client, studies["ct"]))
    indices = seen(evs)
    assert {38, 40, 42} <= set(indices) and len(indices) == 24 and indices == sorted(set(indices))
    assert first_turn(vlm.calls[0])[0]["text"] == STUDY_CHAT.cfg["intro"]["CT"] + "\n" + LINE
    assert captions(vlm.calls[0]) == [f"SLICE {i + 1} of 60" for i in indices]
    assert calls == [studies["ct"]]


@pytest.mark.parametrize("result", [
    None,                                                           # Part N's module not there yet
    RuntimeError("detector crashed"),
    FLAGGED | {"status": "pending"}, FLAGGED | {"status": "unavailable"}, FLAGGED | {"status": "error"},
    {"status": "done", "items": [{"slice": "x"}, {"slice": 500}, {"score": 1}, None]},  # nothing usable
    {"status": "done", "items": []},
])
def test_without_usable_findings_the_chat_is_unchanged(client, vlm, studies, monkeypatch, result):
    fake_findings(monkeypatch, result)
    evs = events(ask(client, studies["ct"]))
    assert seen(evs) == pick_slices(60, 24) and evs[-1]["type"] == "done"
    assert first_turn(vlm.calls[0])[0]["text"] == STUDY_CHAT.cfg["intro"]["CT"]


def test_only_flagged_slices_the_model_sees_are_named(client, vlm, studies, monkeypatch):
    monkeypatch.setitem(STUDY_CHAT.cfg, "max_slices", 1)
    items = [{"slice": 10, "slices": [9, 11], "score": 0.2}, {"slice": 50, "slices": [50, 50], "score": 0.8}]
    fake_findings(monkeypatch, {"status": "done", "items": items})
    evs = events(ask(client, studies["ct"]))
    assert seen(evs) == [50]  # the most confident one
    assert first_turn(vlm.calls[0])[0]["text"].endswith("A detector flagged slice 51; it can be wrong. Check those and the rest.")


def test_tuned_yes_no_gets_the_fitted_request_without_the_detector(client, vlm, studies, cutoffs, monkeypatch):
    cutoffs()
    fake_findings(monkeypatch, FLAGGED)
    evs = events(ready_made(client, studies["ct"], "ct_nodule"))
    assert yes_no(evs) is not None and 40 in seen(evs)
    content = vlm.yes_no_calls[0][1]["content"]
    assert content[0]["text"] == STUDY_CHAT.cfg["intro"]["CT"]  # no detector line
    yes_no_captions = [p["text"] for p in content if p["type"] == "text" and p["text"].startswith("SLICE ")]
    assert yes_no_captions == [f"SLICE {i + 1} of 60" for i in pick_slices(60, 24)]  # region spread, no focus


def test_model_off_or_no_consent_never_reads_the_volume(client, studies, monkeypatch):
    reads = []
    monkeypatch.setattr("backend.api.v1.endpoints.study_chat.read_series", lambda study: reads.append(study) or 1 / 0)
    monkeypatch.setattr(DRAFTER, "vlm", None)
    assert ask(client, studies["ct"]).status_code == 503
    monkeypatch.setattr(DRAFTER, "vlm", FakeVLM())
    monkeypatch.setattr(DRAFTER, "remote", True)
    assert ask(client, studies["ct"]).status_code == 403
    assert ask(client, "no-such-study").status_code == 404
    assert not reads


@pytest.mark.parametrize("answer,findings,expected", [
    ("No, the lungs are clear.", FLAGGED, {"slices": [40], "answer_says": "no"}),          # they disagree
    ("Yes. See slice 41.", FLAGGED | {"items": []}, {"slices": [], "answer_says": "yes"}),
    ("The lungs are clear.", FLAGGED, {"slices": [40], "answer_says": None}),
    ("No.", FLAGGED | {"status": "pending"}, None), ("No.", {"status": "unavailable", "items": []}, None), ("No.", None, None),
])
def test_the_detector_checks_the_question_it_can_answer(client, vlm, studies, cutoffs, monkeypatch, answer, findings, expected):
    vlm.answer = answer
    fake_findings(monkeypatch, findings)
    found = [e for e in events(ready_made(client, studies["ct"], "ct_nodule")) if e["type"] == "detector"]
    assert found == ([{"type": "detector", **expected}] if expected else [])
    evs = events(ready_made(client, studies["ct"], "ct_effusion")) + events(ask(client, studies["ct"]))
    assert not [e for e in evs if e["type"] == "detector"]  # it says nothing about anything else


def test_every_detector_check_belongs_to_a_ready_made_question():
    ready = {(q["modality"], q.get("finding")) for q in STUDY_CHAT.cfg["questions"]}
    assert set(STUDY_CHAT.cfg["detector_checks"].items()) <= ready


@pytest.mark.parametrize("typed", ["Bosh miyada hajmli hosila bormi?", "bosh miyada hajmli hosila bormi"])
def test_a_typed_ready_made_question_reaches_the_model_in_english(client, vlm, studies, typed):
    """Typed in Uzbek, this question got "The brain appears normal" for a large tumour (2026-12-23)."""
    evs = events(ask(client, studies["mr"], text=typed))
    asked = vlm.calls[0]["messages"][-1]["content"][-1]["text"]
    assert asked.startswith("Is there a mass lesion in the brain?") and "bormi" not in asked
    assert "untested_language" not in [e["type"] for e in evs]


def test_other_typed_uzbek_questions_get_a_warning_before_the_answer(client, vlm, studies):
    # a side makes it another question, and a brain question is not a ready-made one for a chest CT
    for study, typed in (("mr", "Chap miyada hajmli hosila bormi?"), ("ct", "Bosh miyada hajmli hosila bormi?")):
        assert events(ask(client, studies[study], text=typed))[0]["type"] == "untested_language"
    assert events(ask(client, studies["mr"], text="Is there a cyst?"))[0]["type"] == "text"


@pytest.mark.parametrize("study, typed", [("mr", "Is this scan normal?"), ("mr", "describe the findings"), ("mr", "Umumiy"),
                                          ("mr", "Bu kesimlarda nima ko\u2018rinadi, batafsil ayting")])
def test_general_typed_questions_are_answered_as_the_overview(client, vlm, studies, typed, study):
    """Typed, "Is this scan normal?" got "The brain appears normal" for a large tumour (2026-12-25)."""
    evs = events(ask(client, studies[study], text=typed))
    overview = next(q for q in STUDY_CHAT.cfg["questions"] if q["id"] == f"{study}_describe")
    assert vlm.calls[0]["messages"][-1]["content"][-1]["text"].startswith(overview["text"]["en"])
    assert "untested_language" not in [e["type"] for e in evs]


def test_a_typed_question_does_not_run_on(client, vlm, studies):
    vlm.answer = " ".join(f"Statement {word} is here." for word in ("one", "two", "three", "four", "five", "six", "seven"))
    for study in ("mr", "ct"):
        evs = events(ask(client, studies[study], text="Is there a cyst?"))
        assert "".join(e["text"] for e in evs if e["type"] == "text").strip().endswith("Statement five is here.")
        assert "repeats" not in [e["type"] for e in evs]
