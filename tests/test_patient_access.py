"""A doctor sees only the patients they registered; an administrator sees everyone."""
import logging
from pathlib import Path

import pytest
from sqlalchemy import inspect, text

from backend.database.connection import SessionLocal, engine
from backend.database.models import Patient, Scan, Study
from backend.init_db import _add_missing_columns

XRAY = Path(__file__).parent / "fixtures"
SEEDED = "MX-8924"


def _doctor(client, name):
    body = {"email": f"{name}@clinic.uz", "username": name, "password": "pw123456"}
    client.post("/api/auth/register", json=body)
    token = client.post("/api/auth/login", json=body).json()["token"]
    return {"Authorization": f"Bearer {token}", "X-Avicenna-Token": token}


@pytest.fixture(scope="module")
def two_doctors(client):
    """Each doctor has one patient; the first doctor's also has an X-ray and a CT study row."""
    a, b = _doctor(client, "doca"), _doctor(client, "docb")
    ids = [client.post("/api/patients", json={"name": f"Bemor {n}", "age": 40, "gender": "Ayol"}, headers=h).json()["id"]
           for n, h in (("Birinchi", a), ("Ikkinchi", b))]
    with SessionLocal() as db:
        seed = db.query(Scan).filter(Scan.patient_id == SEEDED).first()
        copy = {c.name: getattr(seed, c.name) for c in Scan.__table__.columns if c.name not in ("id", "scan_id", "patient_id")}
        db.add(Scan(scan_id="SCAN-A", patient_id=ids[0], **copy))
        db.add(Study(study_id="a" * 32, patient_id=ids[0], modality="CT", n_slices=3, spacing=[1, 1, 1],
                     presets=["lung"], folder="a" * 32))
        db.commit()
    return a, b, ids[0], ids[1]


def test_lists_hold_only_the_doctors_own_patients(client, two_doctors):
    a, b, pa, pb = two_doctors
    for headers, own in ((a, pa), (b, pb)):
        assert [p["id"] for p in client.get("/api/history", headers=headers).json()] == [own]
        assert [p["id"] for p in client.get("/api/patients/search?q=", headers=headers).json()] == [own]
        assert [p["id"] for p in client.get("/api/patients/search?q=bemor", headers=headers).json()] == [own]
    assert [s["scan_id"] for s in client.get("/api/scans", headers=a).json()] == ["SCAN-A"]
    assert client.get("/api/scans", headers=b).json() == []
    assert [s["study_id"] for s in client.get("/api/studies", headers=a).json()] == ["a" * 32]
    assert client.get("/api/studies", headers=b).json() == []


def test_statistics_count_only_own_patients(client, two_doctors):
    a, b, *_ = two_doctors
    def counts(headers):
        s = client.get("/api/stats/dashboard", headers=headers).json()
        return s["total_patients"], s["total_scans"], s["total_studies"]
    assert counts(a) == (1, 1, 1) and counts(b) == (1, 0, 0)


@pytest.mark.parametrize("method, url, body", [
    ("get", "/api/patient/{p}", None),
    ("get", "/api/pdf/{p}", None),
    ("get", "/api/gradcam/{p}/Effusion", None),
    ("post", "/api/approve/{p}", {}),
    ("post", "/api/disapprove/{p}", {"correct_diagnosis": "Norma"}),
    ("post", "/api/xray-chat", {"patient_id": "{p}", "scan_id": "SCAN-A", "history": [{"role": "user", "text": "describe"}]}),
    ("post", "/api/study-chat", {"patient_id": "{p}", "study_id": "a" * 32, "history": [{"role": "user", "text": "describe"}]}),
    ("get", "/api/patients/{p}/studies", None),
    ("get", "/api/studies/" + "a" * 32, None),
    ("get", "/api/studies/" + "a" * 32 + "/slices/0", None),
    ("get", "/api/studies/" + "a" * 32 + "/findings", None),
    ("delete", "/api/studies/" + "a" * 32, None),
])
def test_another_doctors_patient_is_not_found(client, two_doctors, method, url, body):
    _, b, pa, _ = two_doctors
    if body is not None:
        body = {k: pa if v == "{p}" else v for k, v in body.items()}
    res = client.request(method, url.format(p=pa), json=body, headers=b)
    assert res.status_code == 404, res.text
    with SessionLocal() as db:
        assert db.query(Scan).filter(Scan.scan_id == "SCAN-A").one().status == "Ko'rik kutilmoqda"
        assert db.query(Study).count() == 1


def test_cannot_upload_to_another_doctors_patient(client, two_doctors):
    _, b, pa, _ = two_doctors
    image = next(p for p in sorted(XRAY.rglob("*")) if p.suffix in (".png", ".jpg"))
    res = client.post("/api/upload", files={"file": (image.name, image.read_bytes())}, data={"existing_patient_id": pa}, headers=b)
    assert res.status_code == 400 and "topilmadi" in res.json()["detail"]


def test_own_patient_opens_and_can_be_approved(client, two_doctors):
    a, _, pa, _ = two_doctors
    patient = client.get(f"/api/patient/{pa}", headers=a).json()
    assert patient["id"] == pa and len(patient["scans"]) == 1
    assert client.get("/api/studies/" + "a" * 32, headers=a).status_code == 200


def test_administrator_sees_everyone(client, two_doctors):
    *_, pa, pb = two_doctors
    assert {SEEDED, pa, pb} <= {p["id"] for p in client.get("/api/history").json()}
    assert client.get(f"/api/patient/{pa}").status_code == 200


def test_each_request_leaves_a_line_without_names_in_the_access_log(client, two_doctors, caplog):
    a, _, pa, _ = two_doctors
    with caplog.at_level(logging.INFO, logger="chest_xray_backend"):
        client.get(f"/api/patient/{pa}", headers=a)
        client.get("/api/patients/search?q=Birinchi", headers=a)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("access ")]
    assert len(lines) == 2 and pa in lines[0] and "Birinchi" not in "".join(lines)


def test_an_older_database_gets_the_owner_column(client):
    with engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS ix_patients_owner_id"))
        conn.execute(text("ALTER TABLE patients DROP COLUMN owner_id"))
    engine.dispose()  # an open connection may still remember the dropped column; a real old database never had it
    _add_missing_columns()
    assert "owner_id" in {c["name"] for c in inspect(engine).get_columns("patients")}
    with SessionLocal() as db:
        assert db.query(Patient).filter(Patient.owner_id.isnot(None)).count() == 0
