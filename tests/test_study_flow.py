"""CT/MRI end to end: a study uploaded through /api/studies is the one the chat reads and the viewer shows.

The two parts were built separately (Part B stores studies, Part D reads them for the model), so this checks the
seam: same folder, same slice numbering, same patient check. The model is the fake one from the chat tests.
"""
import json

import pytest

from backend.services import study_service
from backend.services.draft_service import DRAFTER
from backend.services.study_chat import STUDY_CHAT
from tests.test_studies_api import _ct_files, _upload
from tests.test_study_chat_api import FakeVLM


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    monkeypatch.setitem(study_service.CFG, "enabled", True)
    monkeypatch.setitem(STUDY_CHAT.volume_cfg, "enabled", True)


@pytest.fixture
def vlm(monkeypatch):
    fake = FakeVLM()
    monkeypatch.setattr(DRAFTER, "vlm", fake)
    monkeypatch.setattr(DRAFTER, "vlm_reason", None)
    return fake


def _ask(client, study, patient_id=None):
    body = {"patient_id": patient_id or study["patient_id"], "study_id": study["study_id"], "lang": "en",
            "history": [{"role": "user", "text": "Is there a lung nodule?"}]}
    return client.post("/api/study-chat", json=body)


def test_uploaded_study_is_answered_with_its_own_slices(client, vlm, tmp_path):
    study = _upload(client, _ct_files(tmp_path)).json()
    res = _ask(client, study)
    assert res.status_code == 200, res.text
    evs = [json.loads(line) for line in res.text.splitlines()]
    seen = next(e for e in evs if e["type"] == "slices")
    assert seen["total"] == study["n_slices"] and evs[-1]["type"] == "done"
    # Every slice the model saw can be opened in the viewer under the same number
    for i in seen["indices"]:
        assert client.get(f"/api/studies/{study['study_id']}/slices/{i}").status_code == 200
    captions = [p["text"] for p in vlm.calls[0]["messages"][1]["content"]
                if p["type"] == "text" and p["text"].startswith("SLICE ")]
    assert captions == [f"SLICE {i + 1} of {study['n_slices']}" for i in seen["indices"]]


def test_another_patients_study_and_a_deleted_study_are_not_found(client, vlm, tmp_path):
    study = _upload(client, _ct_files(tmp_path)).json()
    other = _upload(client, _ct_files(tmp_path)).json()
    assert _ask(client, study, patient_id=other["patient_id"]).status_code == 404
    assert client.delete(f"/api/studies/{study['study_id']}").status_code == 200
    assert _ask(client, study).status_code == 404
