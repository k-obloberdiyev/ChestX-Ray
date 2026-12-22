"""Regression tests for the safety, data and security fixes."""
import io
import os
import re

import numpy as np
import pytest
from PIL import Image

from backend.config import UPLOAD_DIR
from backend.database.connection import SessionLocal
from backend.database.models import User
from backend.services.inference_orchestrator import InferenceOrchestrator
from tests.conftest import ADMIN_EMAIL, ADMIN_PASSWORD
from tests.test_preprocessing import create_dummy_image_bytes

NO_AUTH = {"Authorization": ""}


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _upload(client, data=None, img=None):
    files = {"file": ("x.png", img or create_dummy_image_bytes(mode="L", size=(256, 256)), "image/png")}
    # A new patient needs an age and a sex
    return client.post("/api/upload", files=files, data={"age": 50, "gender": "Erkak", **(data or {})})


def _fake_scores(monkeypatch, top_disease, top_score):
    """Make the model return controlled scores so diagnosis/urgency logic can be tested exactly."""
    def fake_run_inference(_bytes):
        preds = [{"disease": d, "disease_uz": d, "disease_ru": d, "score": 0.1}
                 for d in ["Atelectasis", "Pneumonia", "Effusion"]]
        for p in preds:
            if p["disease"] == top_disease:
                p["score"] = top_score
        top = max(p["score"] for p in preds)
        preds.append({"disease": "Norma", "disease_uz": "Norma", "disease_ru": "Norma", "score": 1 - top})
        return {"model": "fake", "predictions": preds}
    monkeypatch.setattr("backend.services.inference_orchestrator.run_inference", fake_run_inference)


# ---------- Diagnosis thresholds and naming ----------

def test_scores_below_operating_point_are_norma(client, monkeypatch):
    _fake_scores(monkeypatch, "Pneumonia", 0.45)  # was reported as disease under the old 0.20 cutoff
    data = _upload(client).json()
    assert data["diagnosis"] == "Norma"  # exactly "Norma": the UI relies on it
    assert data["urgency"]["urgency_code"] == "NORMAL"


def test_scores_above_operating_point_are_reported(client, monkeypatch):
    _fake_scores(monkeypatch, "Pneumonia", 0.65)
    data = _upload(client).json()
    assert data["scans"][0]["diagnosis_eng"] == "Pneumonia"
    assert data["urgency"]["urgency_code"] == "CRITICAL"  # high-risk finding >= 0.60


@pytest.mark.parametrize("disease,score,code", [
    ("Atelectasis", 0.49, "NORMAL"),
    ("Atelectasis", 0.55, "MODERATE"),
    ("Atelectasis", 0.65, "HIGH"),
    ("Atelectasis", 0.80, "CRITICAL"),
    ("Pneumothorax", 0.62, "CRITICAL"),
])
def test_urgency_levels(disease, score, code):
    assert InferenceOrchestrator.get_urgency_info(disease, score)["urgency_code"] == code


def test_failed_analysis_keeps_no_image(client, monkeypatch):
    """An X-ray whose analysis failed belongs to no patient, so it must not stay on the disk."""
    def broken(_bytes):
        raise RuntimeError("no model")
    monkeypatch.setattr("backend.services.inference_orchestrator.run_inference", broken)
    before = set(os.listdir(UPLOAD_DIR))
    assert _upload(client).status_code == 500
    assert set(os.listdir(UPLOAD_DIR)) == before


# ---------- Input plausibility ----------

def test_flat_image_is_rejected(client):
    res = _upload(client, img=_png(np.full((512, 512), 128, np.uint8)))
    assert res.status_code == 400


def test_colour_photo_is_rejected(client):
    rng = np.random.default_rng(0)
    res = _upload(client, img=_png(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)))
    assert res.status_code == 400


# ---------- Patient identity ----------

def test_same_name_is_not_merged_into_existing_patient(client):
    data = _upload(client, data={"first_name": "B. M.", "last_name": "Azizov"}).json()
    assert data["id"] != "MX-8924"
    assert len(data["scans"]) == 1


def test_unknown_existing_patient_id_is_rejected(client):
    assert _upload(client, data={"existing_patient_id": "MX-DOES-NOT-EXIST"}).status_code == 400


def test_create_patient_succeeds(client):
    res = client.post("/api/patients", json={"name": "Karimova Dilnoza", "age": 30, "gender": "Ayol"})
    assert res.status_code == 200
    data = res.json()
    assert data["last_name"] == "Karimova" and data["first_name"] == "Dilnoza"
    assert re.fullmatch(r"MX-[0-9A-F]{6}", data["id"])


def test_scan_timestamp_is_a_real_date(client):
    data = _upload(client).json()
    assert re.fullmatch(r"\d{2}\.\d{2}\.\d{4}, \d{2}:\d{2}", data["scans"][0]["timestamp"])


# ---------- Review of a specific scan ----------

def test_review_targets_the_scan_being_viewed(client, monkeypatch):
    _fake_scores(monkeypatch, "Pneumonia", 0.65)
    first = _upload(client).json()
    pid, old_scan = first["id"], first["scans"][0]["scan_id"]
    second = _upload(client, data={"existing_patient_id": pid}).json()
    assert second["scans"][0]["scan_id"] != old_scan  # newest first

    res = client.post(f"/api/disapprove/{pid}", json={
        "scan_id": old_scan, "correct_diagnosis": "Norma", "rejection_reason": "Artefakt"})
    assert res.status_code == 200
    scans = {s["scan_id"]: s for s in res.json()["scans"]}
    assert scans[old_scan]["diagnosis"] == "Norma"
    assert scans[old_scan]["diagnosis_eng"] == "Norma"  # statistics follow the doctor's correction
    assert scans[old_scan]["rejection_reason"] == "Artefakt"
    latest = res.json()["scans"][0]
    assert latest["status"] == "Ko'rik kutilmoqda"  # newer scan untouched
    assert res.json()["status"] == "Ko'rik kutilmoqda"  # patient status follows the latest scan


# ---------- Uploads ----------

def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setattr("backend.api.v1.endpoints.patients.MAX_IMAGE_SIZE_BYTES", 10)
    assert _upload(client).status_code == 400


def test_report_escapes_patient_name(client):
    pid = client.post("/api/patients", json={"name": "<script>alert(1)</script>", "age": 1, "gender": "Erkak"}).json()["id"]
    html = client.get(f"/api/pdf/{pid}").text
    assert "<script>alert(1)" not in html
    assert "&lt;script&gt;" in html


# ---------- Authentication ----------

@pytest.mark.parametrize("method,url", [
    ("get", "/api/history"), ("get", "/api/scans"), ("get", "/api/patient/MX-8924"),
    ("get", "/api/patients/search?q=a"), ("get", "/api/pdf/MX-8924"), ("get", "/api/stats/dashboard"),
    ("get", "/api/auth/me"), ("post", "/api/chat"), ("post", "/api/upload"),
    ("post", "/api/approve/MX-8924"), ("get", "/api/gradcam/MX-8924/Pneumonia"),
])
def test_api_requires_login(client, method, url):
    assert getattr(client, method)(url, headers=NO_AUTH).status_code == 401


def test_wrong_password_rejected(client):
    res = client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": "wrong"}, headers=NO_AUTH)
    assert res.status_code == 401


def test_passwords_are_hashed_and_legacy_plaintext_upgraded(client):
    db = SessionLocal()
    try:
        assert db.query(User).filter(User.email == ADMIN_EMAIL).one().password_hash.startswith("pbkdf2_sha256$")
        db.add(User(id="USR-LEGACY", email="legacy@clinic.uz", username="Legacy", password_hash="oldpass"))
        db.commit()
    finally:
        db.close()

    res = client.post("/api/auth/login", json={"email": "legacy@clinic.uz", "password": "oldpass"}, headers=NO_AUTH)
    assert res.status_code == 200

    db = SessionLocal()
    try:
        assert db.query(User).filter(User.id == "USR-LEGACY").one().password_hash.startswith("pbkdf2_sha256$")
    finally:
        db.close()


def test_logout_invalidates_token(client):
    token = client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}).json()["token"]
    auth = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/auth/me", headers=auth).status_code == 200
    client.post("/api/auth/logout", headers=auth)
    assert client.get("/api/auth/me", headers=auth).status_code == 401


def test_only_admin_can_register_users(client):
    new_user = {"email": "doc@clinic.uz", "username": "Doc", "password": "pw12345"}
    assert client.post("/api/auth/register", json=new_user).status_code == 200  # admin session
    doc_token = client.post("/api/auth/login", json={"email": "doc@clinic.uz", "password": "pw12345"}).json()["token"]
    res = client.post("/api/auth/register", headers={"Authorization": f"Bearer {doc_token}"},
                      json={"email": "x@clinic.uz", "username": "X", "password": "pw"})
    assert res.status_code == 403


# ---------- Medical-safety wording ----------

def test_report_states_it_is_not_a_diagnosis(client):
    html = client.get("/api/pdf/MX-8924").text
    assert "tibbiy tashxis emas" in html


def test_llm_answers_carry_verification_notice(monkeypatch):
    from backend.core.rag import rag_engine
    monkeypatch.setattr(rag_engine, "generate_qwen_response",
                        lambda **_: {"status": "success", "text": "Javob", "source": "test"})
    for lang in ("uz", "ru", "en"):
        msg = rag_engine.query_rag_assistant("P", "Pneumonia", "dori", lang=lang)["message"]
        assert msg.endswith(rag_engine.LLM_SAFETY_NOTICE[lang])
