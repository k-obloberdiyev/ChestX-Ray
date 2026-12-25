"""Access control, bad input and honest output of the endpoints behind the pages."""
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.database.connection import SessionLocal
from backend.database.models import Scan, User
from backend.main import app
from tests.conftest import ADMIN_EMAIL

XRAY = Path(__file__).resolve().parent / "fixtures" / "synthetic_0.png"
ANONYMOUS = {"Authorization": ""}
PATIENT = {"name": "Karimova O'g'iloy", "age": 30, "gender": "Ayol"}


def _upload(client, content=None, name="x.png", **data):
    data = {"age": 50, "gender": "Erkak", **data}  # a new patient needs both
    return client.post("/api/upload", files={"file": (name, content or XRAY.read_bytes())}, data=data)


def _encode(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _new_patient(client, **fields):
    res = client.post("/api/patients", json=PATIENT | fields)
    assert res.status_code == 200, res.text
    return res.json()


# ---------- Files ----------

@pytest.mark.parametrize("path", [
    "/..%2f..%2fpyproject.toml", "/%2e%2e/%2e%2e/pyproject.toml", "/%2fetc%2fpasswd", "/assets%2f..%2f..%2f..%2fpyproject.toml",
])
def test_paths_cannot_leave_the_frontend_folder(client, path):
    res = client.get(path)
    assert "build-system" not in res.text and "root:" not in res.text


def test_frontend_files_and_page_routes_still_work(client):
    assert client.get("/logo-icon.png").headers["content-type"] == "image/png"
    assert "text/html" in client.get("/some/page").headers["content-type"]


def test_stored_images_need_a_signed_link(client, monkeypatch):
    patient = _upload(client).json()
    scan = patient["scans"][0]
    anonymous = TestClient(app)  # <img src> cannot send the login token
    for url in (patient["original_image"], patient["heatmap_image"], scan["original_image"], scan["heatmap_image"]):
        res = anonymous.get(url)
        assert res.status_code == 200 and res.headers["content-type"] == "image/png"

    with SessionLocal() as db:
        stored = db.query(Scan).filter(Scan.scan_id == scan["scan_id"]).one()
        original, heatmap = stored.original_image, stored.heatmap_image
    assert original.count("/") == 2  # the signature is never stored
    assert anonymous.get(original).status_code == 404

    link, filename = scan["original_image"].rsplit("/", 1)
    assert anonymous.get(f"{link}/{heatmap.rsplit('/', 1)[1]}").status_code == 403  # signed for one file only
    assert anonymous.get(f"{link[:-1]}x/{filename}").status_code == 403
    assert anonymous.get(f"{link}/..%2ftest.db").status_code in (403, 404)
    expires = link.rsplit("/", 1)[1].split(".")[0]
    assert anonymous.get(scan["original_image"].replace(expires, str(int(expires) + 3600))).status_code == 403
    monkeypatch.setattr("backend.core.security.time.time", lambda: int(expires) + 1)
    assert anonymous.get(scan["original_image"]).status_code == 403


def test_sample_images_stay_unsigned(client):
    assert client.get("/api/patient/MX-8924").json()["original_image"] == "/static/samples/demo_effusion.jpg"


@pytest.mark.parametrize("path", ["/predict", "/analyze", "/gradcam"])
def test_model_endpoints_need_a_login(client, path):
    assert client.post(path, headers=ANONYMOUS, files={"file": ("x.png", XRAY.read_bytes())}).status_code == 401


def test_other_websites_get_no_cors_access(client):
    res = client.get("/api/auth/me", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in res.headers


# ---------- Bad input gets a readable message, never a 500 ----------

@pytest.mark.parametrize("fields", [
    {"name": ""}, {"name": "   "}, {"name": "a" * 5000}, {"name": None}, {"age": -1}, {"age": 200}, {"age": 10**30},
    {"age": "x"}, {"gender": ""}, {"phone": "1" * 500},
])
def test_bad_patient_fields(client, fields):
    res = client.post("/api/patients", json=PATIENT | fields)
    assert res.status_code == 422 and isinstance(res.json()["detail"], str)


def test_validation_message_names_the_field_and_not_the_value(client):
    res = client.post("/api/auth/login", json={"email": "a@b.uz", "password": ["hunter2"]})
    assert "password" in res.json()["detail"] and "hunter2" not in res.text


@pytest.mark.parametrize("data", [{"age": "-1"}, {"age": str(10**30)}, {"age": "x"}, {"first_name": "a" * 5000}])
def test_bad_upload_fields(client, data):
    res = _upload(client, **data)
    assert res.status_code == 422 and isinstance(res.json()["detail"], str)


def test_damaged_and_oversized_pictures(client):
    img = Image.open(XRAY).convert("L")
    jpeg = _encode(img, "JPEG")
    bomb = _encode(Image.new("L", (20000, 20000)))
    tiny = _encode(Image.fromarray(np.array([[0, 255], [255, 0]], np.uint8)))
    for content in (jpeg[:len(jpeg) // 2], bomb, tiny):
        assert _upload(client, content).status_code == 400
    assert client.post("/predict", files={"file": ("x.jpg", jpeg[:len(jpeg) // 2])}).status_code == 400


def test_16_bit_png_keeps_its_contrast():
    """Pillow's own conversion clips 16-bit pixels at 255, which turns an X-ray white."""
    from backend.utils import validate_and_load_image

    gray = np.array(Image.open(XRAY).convert("L"))
    img_np, _ = validate_and_load_image(_encode(Image.fromarray(gray.astype(np.uint16) * 200)))
    spread = (gray - gray.min()) / (gray.max() - gray.min()) * 255
    assert np.abs(img_np[..., 0] - spread).max() <= 1


def test_search_handles_cyrillic_apostrophes_wildcards_and_long_text(client):
    pid = _new_patient(client, name="Иванов Пётр")["id"]
    uz = _new_patient(client, name="G'aniyeva O'g'iloy")["id"]

    def search(q):
        res = client.get("/api/patients/search", params={"q": q})
        assert res.status_code == 200, res.text
        return {p["id"] for p in res.json()}

    assert pid in search("иванов") and pid in search("ИВАНОВ")
    assert uz in search("gʻaniyeva") and uz in search("G‘ANIYEVA O’g")  # ʻ ‘ ’ are all typed for the same letter
    assert search("%") == set() and search("_") == set()
    assert search("a" * 60000) == set()


# ---------- Patient without scans, and review ----------

def test_patient_without_scans(client):
    pid = _new_patient(client)["id"]
    assert client.get(f"/api/patient/{pid}").json()["scans"] == []
    assert client.get(f"/api/pdf/{pid}").status_code == 200
    assert client.get(f"/api/gradcam/{pid}/Pneumonia").status_code == 404
    # There is nothing to approve or correct yet
    assert client.post(f"/api/approve/{pid}", json={}).status_code == 404
    assert client.post(f"/api/disapprove/{pid}", json={"correct_diagnosis": "Norma"}).status_code == 404
    assert client.get(f"/api/patient/{pid}").json()["status"] == "Kutilmoqda"


def test_no_phone_number_is_invented(client):
    assert _new_patient(client)["phone"] == ""
    assert _upload(client).json()["phone"] == ""


def test_heatmap_of_an_unknown_scan_is_not_another_scans_heatmap(client):
    assert client.get("/api/gradcam/MX-8924/Pneumonia?scan_id=SCAN-NOPE").status_code == 404


@pytest.mark.parametrize("diagnosis", ["", "   ", "x" * 5000])
def test_correction_needs_a_diagnosis(client, diagnosis):
    assert client.post("/api/disapprove/MX-8924", json={"correct_diagnosis": diagnosis}).status_code == 422


def test_report_covers_the_scan_on_screen(client):
    pid = _upload(client).json()["id"]
    older, = client.get(f"/api/patient/{pid}").json()["scans"]
    client.post(f"/api/disapprove/{pid}", json={"correct_diagnosis": "Silikoz", "rejection_reason": "r"})
    _upload(client, existing_patient_id=pid)
    assert "Silikoz" not in client.get(f"/api/pdf/{pid}").text  # no scan named: the latest
    report = client.get(f"/api/pdf/{pid}?scan_id={older['scan_id']}").text
    assert "Silikoz" in report and "Bosh Shifokor (Admin)" in report
    assert client.get(f"/api/pdf/{pid}?scan_id=SCAN-NOPE").status_code == 404


def test_report_of_a_corrected_scan(client):
    def conclusion(html):
        return html.split("AI taxmini / shifokor xulosasi:")[1].split("</div>")[0]

    pid = _upload(client).json()["id"]
    html = client.get(f"/api/pdf/{pid}").text
    assert "%" not in conclusion(html)  # a percentage next to a diagnosis reads as a probability, which the score is not
    assert "Sil (tuberkulyoz) tekshirilmaydi" in html
    client.post(f"/api/disapprove/{pid}", json={
        "correct_diagnosis": "<b>Silikoz</b>", "rejection_reason": "<img src=x onerror=alert(1)>"})
    html = client.get(f"/api/pdf/{pid}").text
    assert "<b>Silikoz" not in html and "<img" not in html
    assert "&lt;b&gt;Silikoz" in html and "&lt;img src=x" in html
    assert "Bosh Shifokor (Admin)" in html
    client.post(f"/api/approve/{pid}", json={})  # still the doctor's diagnosis after a later approval
    assert "shifokor tuzatgan" in conclusion(client.get(f"/api/pdf/{pid}").text)


def test_statistics_come_from_the_database(client):
    before = client.get("/api/stats/dashboard").json()
    _new_patient(client)
    scan = _upload(client).json()["scans"][0]
    after = client.get("/api/stats/dashboard").json()
    assert after["total_patients"] == before["total_patients"] + 2
    assert after["total_scans"] == before["total_scans"] + 1
    key = scan["diagnosis_eng"]
    assert after["pathology_distribution"][key] == before["pathology_distribution"].get(key, 0) + 1
    for part in ("pathology_distribution", "urgency_distribution", "approval_stats"):
        assert sum(after[part].values()) == after["total_scans"]


# ---------- Accounts and cards ----------

def test_expired_session_is_refused(client, monkeypatch):
    import datetime

    from backend.core import security

    later = security._utcnow() + security.SESSION_LIFETIME + datetime.timedelta(seconds=1)
    monkeypatch.setattr(security, "_utcnow", lambda: later)
    assert client.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize("fields", [{"email": ""}, {"email": "no-at-sign"}, {"username": "  "}, {"password": ""}])
def test_register_rejects_unusable_accounts(client, fields):
    body = {"email": "new@clinic.uz", "username": "Doc", "password": "pw12345"} | fields
    assert client.post("/api/auth/register", json=body).status_code == 400


def test_full_card_number_is_never_stored_or_returned(client):
    card = "4111 1111 1111 1111"  # the payment industry's published test number
    res = client.post("/api/auth/subscribe", json={"plan_type": "saas", "card_number": card})
    assert res.status_code == 200 and res.json()["card_number"] == "**** **** **** 1111"
    with SessionLocal() as db:
        user = db.query(User).filter(User.email == ADMIN_EMAIL).one()
        assert user.card_number == "**** **** **** 1111"
        user.card_number = card  # a row written by an older version
        db.commit()
    assert client.get("/api/auth/me").json()["card_number"] == "**** **** **** 1111"


def test_new_account_has_no_card(client):
    body = {"email": "nocard@clinic.uz", "username": "Doc", "password": "pw12345"}
    assert client.post("/api/auth/register", json=body).json()["card_number"] is None


def test_unknown_plan_is_refused(client):
    assert client.post("/api/auth/subscribe", json={"plan_type": "free-for-all"}).status_code == 400


# ---------- Protocol assistant ----------

def test_protocol_search_is_off_until_a_doctor_has_checked_the_texts(client):
    assert client.post("/api/chat", json={"message": "SOO'K dori dozasi"}).status_code == 404


@pytest.mark.parametrize("question, lang, protocol", [
    ("Pnevmoniyada qanday antibiotik beriladi?", "uz", "PROTOCOL-001"),
    ("лечение пневмонии", "ru", "PROTOCOL-001"),
    ("How to treat pneumonia?", "en", "PROTOCOL-001"),
    ("Pnevmotoraksda nima qilish kerak?", "uz", "PROTOCOL-002"),
    ("Что делать при пневмотораксе?", "ru", "PROTOCOL-002"),
    ("Atelektazni davolash", "uz", "PROTOCOL-004"),
    ("помощь при ателектазе", "ru", "PROTOCOL-004"),
])
def test_assistant_finds_the_protocol_of_the_disease_asked_about(client, protocols_on, question, lang, protocol):
    body = client.post("/api/chat", json={"message": question, "diagnosis": "Norma", "lang": lang}).json()
    assert [c["protocol_id"] for c in body["citations"]] == [protocol]
    # Order 180 covers COPD only; it must not be named as the source of other protocols
    assert "180" not in body["message"].split("###")[0]


def test_the_disease_in_the_question_wins_over_the_patients_diagnosis(client, protocols_on):
    def cited(**body):
        return [c["protocol_id"] for c in client.post("/api/chat", json=body).json()["citations"]]

    assert cited(message="dori dozasi?", diagnosis="Pnevmoniya") == ["PROTOCOL-001"]
    assert cited(message="O‘pka shishida dori dozasi?", diagnosis="Pnevmoniya") == ["PROTOCOL-003"]
    assert all("COPD" in c for c in cited(message="Лечение ХОБЛ", diagnosis="Pnevmoniya"))


@pytest.mark.parametrize("message", [
    "Kardiomegaliyani davolash", "лечение туберкулёза", "lung cancer treatment",
    "yurak yetishmovchiligi dorilari", "препараты при сердечной недостаточности", "Astma dorilari dozasi", "bronxit antibiotiklari",
])
def test_assistant_never_offers_another_diseases_protocol(client, protocols_on, monkeypatch, message):
    # A language model without a protocol would answer from memory, so it must not be asked
    monkeypatch.setattr("backend.core.rag.rag_engine.generate_qwen_response", lambda **_: pytest.fail("LLM was asked"))
    body = client.post("/api/chat", json={"message": message}).json()
    assert body["is_rag_grounded"] is False and body["citations"] == []


@pytest.mark.parametrize("lang", ["uz", "ru", "en", "xx"])
def test_assistant_without_a_matching_protocol_says_so(client, protocols_on, lang):
    body = client.post("/api/chat", json={"message": "zzzz", "diagnosis": "Norma", "lang": lang}).json()
    assert body["is_rag_grounded"] is False and body["citations"] == []
    assert "180" not in body["message"]


@pytest.mark.parametrize("message", ["", "   ", "a" * 10001])
def test_assistant_needs_a_question(client, protocols_on, message):
    res = client.post("/api/chat", json={"message": message})
    assert res.status_code == 422 and isinstance(res.json()["detail"], str)


# ---------- DICOM files that are not a single chest X-ray ----------

def _dicom(modality=None, frames=None, photometric="MONOCHROME2"):
    """The fixture X-ray as a DICOM file, labelled as any kind of scan."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    gray = np.array(Image.open(XRAY).convert("L"))
    if photometric == "MONOCHROME1":
        gray = 255 - gray
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID = generate_uid()
    if modality is not None:
        ds.Modality = modality
    if frames is not None:
        ds.NumberOfFrames = frames
    ds.Rows, ds.Columns = gray.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = gray.tobytes() * (frames or 1)
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


@pytest.mark.parametrize("modality", ["MR", "CT", "US", "MG", "XA"])
def test_other_scan_types_are_refused(client, modality):
    """An MRI slice is gray and detailed, so it passes the picture checks and would get chest X-ray scores."""
    before = client.get("/api/stats/dashboard").json()
    res = _upload(client, _dicom(modality), name="scan.dcm")
    assert res.status_code == 400 and modality in res.json()["detail"] and "rentgen" in res.json()["detail"]
    assert client.post("/predict", files={"file": ("scan.dcm", _dicom(modality))}).status_code == 400
    assert client.get("/api/stats/dashboard").json() == before


@pytest.mark.parametrize("modality", ["CT", "MR"])
@pytest.mark.parametrize("route", ["/analyze", "/gradcam", "/api/draft", "/api/draft prior"])
def test_every_upload_route_refuses_other_scan_types(client, route, modality):
    """The patient upload is not the only door: each route that takes a file must refuse a CT or MRI slice too."""
    path, _, which = route.partition(" ")
    xray = (XRAY.name, XRAY.read_bytes(), "image/png")
    files = {"file": ("scan.dcm", _dicom(modality), "application/dicom")}
    if which == "prior":
        files = {"file": xray, "prior": ("prior.dcm", _dicom(modality), "application/dicom")}
    res = client.post(path, files=files)
    assert res.status_code == 400, res.text
    assert modality in res.json()["detail"]


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


BLANK = _png(np.full((256, 256), 128, np.uint8))
COLOURED = _png(np.dstack([np.full((256, 256), c, np.uint8) for c in (200, 40, 40)]))


@pytest.mark.parametrize("picture", [BLANK, COLOURED], ids=["blank", "coloured"])
@pytest.mark.parametrize("route", ["/predict", "/analyze", "/gradcam"])
def test_direct_routes_refuse_pictures_that_are_not_xrays(client, route, picture):
    """The same picture checks as the patient upload, or a photo gets chest X-ray scores."""
    res = client.post(route, files={"file": ("x.png", picture, "image/png")})
    assert res.status_code == 400, res.text


def test_multi_page_tiff_is_refused():
    """A CT or MRI stack saved as one TIFF must not be read as its first slice."""
    from backend.utils import validate_and_load_image

    gray = np.array(Image.open(XRAY).convert("L"))
    pages = [Image.fromarray(gray), Image.fromarray(255 - gray), Image.fromarray(gray[::-1])]
    buf = io.BytesIO()
    pages[0].save(buf, format="TIFF", save_all=True, append_images=pages[1:])
    with pytest.raises(ValueError, match="3 ta"):
        validate_and_load_image(buf.getvalue())
    single = io.BytesIO()
    pages[0].save(single, format="TIFF")
    assert validate_and_load_image(single.getvalue())[0].shape[:2] == gray.shape


@pytest.mark.parametrize("modality", ["CR", "DX", "RG", "XR", " dx ", "", None])
def test_plain_xray_dicoms_are_accepted(client, modality):
    res = _upload(client, _dicom(modality), name="scan.dcm")
    assert res.status_code == 200, res.text


def test_monochrome1_xray_gets_the_same_result(client):
    normal, inverted = (_upload(client, _dicom("DX", photometric=p), name="scan.dcm").json()
                        for p in ("MONOCHROME2", "MONOCHROME1"))
    assert normal["diagnosis"] == inverted["diagnosis"] and normal["probability"] == inverted["probability"]


@pytest.mark.parametrize("modality", ["DX", None])
def test_multi_frame_file_gets_a_clear_message(client, modality):
    res = _upload(client, _dicom(modality, frames=3), name="scan.dcm")
    assert res.status_code == 400 and "3 ta kadr" in res.json()["detail"]
    assert _upload(client, _dicom(modality, frames=1), name="scan.dcm").status_code == 200


# ---------- The report claims a correction only when there was one ----------

CORRECTED = "shifokor tuzatgan"


def _report(client, pid):
    res = client.get(f"/api/pdf/{pid}")
    assert res.status_code == 200, res.text
    return res.text


@pytest.mark.parametrize("disease, score", [("Pneumonia", 0.2), ("Pneumonia", 0.87654321), ("Effusion", 0.5)])
def test_uncorrected_scan_is_never_called_corrected(client, monkeypatch, disease, score):
    from tests.test_fixes import _fake_scores

    _fake_scores(monkeypatch, disease, score)
    patient = _upload(client).json()
    assert (patient["diagnosis"] == "Norma") == (score < 0.5)
    for _ in ("new", "approved"):
        html = _report(client, patient["id"])
        assert CORRECTED not in html and patient["diagnosis"] in html
        client.post(f"/api/approve/{patient['id']}", json={})


@pytest.mark.parametrize("scores", [[], None, [{"disease": "Pneumonia", "score": 0.3}]])
def test_old_scan_without_matching_scores_is_not_called_corrected(client, scores):
    patient = _upload(client).json()
    with SessionLocal() as db:
        db.query(Scan).filter(Scan.patient_id == patient["id"]).one().raw_scores = scores
        db.commit()
    assert CORRECTED not in _report(client, patient["id"])


@pytest.mark.parametrize("reason", [{}, {"rejection_reason": ""}, {"rejection_reason": "Artefakt"}])
def test_correction_stays_visible_after_approval(client, reason):
    pid = _upload(client).json()["id"]
    client.post(f"/api/disapprove/{pid}", json={"correct_diagnosis": "Silikoz"} | reason)
    assert CORRECTED in _report(client, pid)
    client.post(f"/api/approve/{pid}", json={})
    assert CORRECTED in _report(client, pid)


def test_seeded_patients_are_not_called_corrected():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from backend.database.connection import Base
    from backend.database.models import Patient
    from backend.init_db import seed_initial_data
    from backend.services.mappers import patient_to_dict
    from backend.services.report_generator import ReportGenerator

    engine = create_engine("sqlite://")  # a fresh copy: other tests review the shared demo patients
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        seed_initial_data(db)
        patients = db.query(Patient).all()
        assert len(patients) == 2
        for patient in patients:
            assert CORRECTED not in ReportGenerator.compile_html_report(patient_to_dict(patient))
