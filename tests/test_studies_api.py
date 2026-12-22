"""CT/MRI study endpoints (Part B): upload, storage, slices, limits, privacy and clean-up.

Synthetic DICOM series and NIfTI volumes are written to tmp_path (helpers from test_volume_load.py), so nothing
is downloaded and no real data is touched. The feature switch is turned on per test.
"""
import asyncio
import io
import json
import random
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image
from pydicom.uid import generate_uid

from backend.database.connection import SessionLocal
from backend.database.models import Patient, Study
from backend.services import study_service
from backend.services.study_upload import UploadRefused, receive_upload
from cxr.volume import Series, render_slice
from tests.test_volume_load import CT_DXY, CT_DZ, CT_N, CT_SIZE, ct_volume, write_ct, write_slice

ANONYMOUS = {"Authorization": ""}
NEW_PATIENT = {"first_name": "Ali", "last_name": "Valiyev", "age": "50", "gender": "Erkak"}


@pytest.fixture(autouse=True)
def studies_on(monkeypatch):
    monkeypatch.setitem(study_service.CFG, "enabled", True)


def _files(paths, names=None):
    names = names or [p.name for p in paths]
    return [("files", (n, p.read_bytes(), "application/octet-stream")) for n, p in zip(names, paths)]


def _upload(client, paths, names=None, **data):
    return client.post("/api/studies", files=_files(paths, names), data={**NEW_PATIENT, **data})


def _ct_files(tmp_path, **kw):
    files = sorted((tmp_path / "ct").iterdir()) if (tmp_path / "ct").exists() else None
    if files is None:
        write_ct(tmp_path / "ct", **kw)
        files = sorted((tmp_path / "ct").iterdir())
    random.Random(1).shuffle(files)
    return files


def _folder(study_id: str) -> Path:
    return study_service.STUDIES_DIR / study_id


def _incoming_is_empty() -> bool:
    return not study_service.INCOMING_DIR.exists() or not any(study_service.INCOMING_DIR.iterdir())


@pytest.fixture
def ct_study(client, tmp_path):
    res = _upload(client, _ct_files(tmp_path))
    assert res.status_code == 200, res.text
    return res.json()


def _png(res) -> Image.Image:
    assert res.status_code == 200, res.text
    assert res.headers["content-type"] == "image/png"
    return Image.open(io.BytesIO(res.content))


# ---------- status and the switch ----------

def test_status_reports_the_switch_and_limits(client, monkeypatch):
    body = client.get("/api/studies/status").json()
    assert body["enabled"] is True and "not validated" in body["notice"]
    assert body["accepted"] == [".dcm", ".zip", ".nii", ".nii.gz"]
    assert body["max_upload_mb"] == study_service.CFG["limits"]["max_upload_mb"]
    assert body["max_files"] == study_service.CFG["limits"]["max_files"]
    monkeypatch.setitem(study_service.CFG, "enabled", False)
    assert client.get("/api/studies/status").json()["enabled"] is False


def test_switched_off_every_study_route_is_404(client, ct_study, monkeypatch, tmp_path):
    monkeypatch.setitem(study_service.CFG, "enabled", False)
    sid, pid = ct_study["study_id"], ct_study["patient_id"]
    for res in (
        _upload(client, _ct_files(tmp_path)),
        client.get("/api/studies"),
        client.get(f"/api/studies/{sid}"),
        client.get(f"/api/studies/{sid}/slices/0"),
        client.get(f"/api/patients/{pid}/studies"),
        client.delete(f"/api/studies/{sid}"),
    ):
        assert res.status_code == 404
    assert _folder(sid).is_dir()


def test_every_route_needs_a_login(client, ct_study, tmp_path):
    sid, pid = ct_study["study_id"], ct_study["patient_id"]
    assert client.get("/api/studies/status", headers=ANONYMOUS).status_code == 401
    assert client.post("/api/studies", headers=ANONYMOUS, files=_files(_ct_files(tmp_path)),
                       data=NEW_PATIENT).status_code == 401
    for path in ("/api/studies", f"/api/studies/{sid}", f"/api/studies/{sid}/slices/0", f"/api/patients/{pid}/studies"):
        assert client.get(path, headers=ANONYMOUS).status_code == 401
    assert client.delete(f"/api/studies/{sid}", headers=ANONYMOUS).status_code == 401
    assert _folder(sid).is_dir()


# ---------- upload and storage ----------

def test_ct_series_upload_is_stored_in_hu_without_patient_fields(client, ct_study, tmp_path):
    s = ct_study
    assert set(s) == {"study_id", "patient_id", "modality", "body_part", "description", "n_slices", "spacing",
                      "presets", "created_at", "notice"}
    assert (s["modality"], s["body_part"], s["n_slices"]) == ("CT", "CHEST", CT_N)
    assert s["spacing"] == pytest.approx([CT_DZ, CT_DXY, CT_DXY])
    assert s["presets"] == ["lung", "mediastinum", "bone"] and "not validated" in s["notice"]
    assert len(s["study_id"]) == 32 and s["created_at"].endswith("+00:00")

    folder = _folder(s["study_id"])
    assert sorted(p.name for p in folder.iterdir()) == ["meta.json", "volume.npy"]  # no raw DICOM kept
    vol = np.load(folder / "volume.npy")
    assert vol.dtype == np.int16 and vol.shape == (CT_N, CT_SIZE, CT_SIZE)
    np.testing.assert_array_equal(vol, ct_volume())  # sorted by position, in Hounsfield units
    meta = (folder / "meta.json").read_text()
    for secret in ("Doe", "Jane", "19700101", "ACME", "Ali", "Valiyev"):
        assert secret not in meta
    assert set(json.loads(meta)) == {"format_version", "modality", "body_part", "description", "spacing",
                                     "orientation", "source", "n_slices", "shape", "dtype"}
    assert _incoming_is_empty()  # the raw upload is gone

    with SessionLocal() as db:
        patient = db.get(Patient, s["patient_id"])
        assert (patient.name, patient.age, patient.gender) == ("Valiyev Ali", 50, "Erkak")
        assert [st.study_id for st in patient.studies] == [s["study_id"]]


def test_no_dicom_patient_field_in_any_response(client, ct_study):
    sid, pid = ct_study["study_id"], ct_study["patient_id"]
    for path in (f"/api/studies/{sid}", f"/api/patients/{pid}/studies", "/api/studies", f"/api/patient/{pid}"):
        res = client.get(path)
        assert res.status_code == 200 and "Doe" not in res.text and "19700101" not in res.text


def test_uploaded_names_are_never_used_as_paths(client, tmp_path):
    files = _ct_files(tmp_path)
    names = ["../../escape"] + [f"00012_IM{k}" for k in range(len(files) - 2)] + ["1.2.840.113619.2.55.3"]
    res = _upload(client, files, names)
    assert res.status_code == 200, res.text
    assert not (study_service.STUDIES_DIR.parent.parent / "escape").exists()
    assert not (study_service.STUDIES_DIR / "escape").exists()
    assert _incoming_is_empty()


def test_zip_upload_with_and_without_its_name(client, tmp_path):
    files = _ct_files(tmp_path)
    zpath = tmp_path / "study.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for f in files:
            z.write(f, f"DICOM/{f.name}")
        z.writestr("README.txt", "not a dicom")
    for name in ("study.zip", "archive"):  # a zip is recognised by its first bytes too
        res = _upload(client, [zpath], [name])
        assert res.status_code == 200, res.text
        assert res.json()["n_slices"] == CT_N


@pytest.mark.parametrize("modality, presets", [("MR", ["auto"]), ("mri", ["auto"]), ("CT", ["lung", "mediastinum", "bone"])])
def test_nifti_upload_takes_the_modality_from_the_form(client, tmp_path, modality, presets):
    data = np.random.default_rng(0).uniform(100, 400, (20, 18, 12)).astype(np.float32)
    data[8:12, 8:12, 4:8] = 2000
    path = tmp_path / "brain.nii.gz"
    nib.save(nib.Nifti1Image(data, np.diag([0.8, 0.9, 3.0, 1.0])), path)
    res = _upload(client, [path], modality=modality)
    assert res.status_code == 200, res.text
    s = res.json()
    assert s["presets"] == presets and s["n_slices"] == 12 and s["description"] == ""
    vol = np.load(_folder(s["study_id"]) / "volume.npy")
    assert vol.dtype == (np.float16 if presets == ["auto"] else np.int16) and vol.shape == (12, 18, 20)
    img = _png(client.get(f"/api/studies/{s['study_id']}/slices/6"))
    assert img.size == (20, 18) and img.mode == "L"


def test_existing_patient_and_patient_field_checks(client, ct_study, tmp_path):
    files = _ct_files(tmp_path)
    pid = ct_study["patient_id"]
    res = client.post("/api/studies", files=_files(files), data={"existing_patient_id": pid})
    assert res.status_code == 200 and res.json()["patient_id"] == pid
    assert [s["study_id"] for s in client.get(f"/api/patients/{pid}/studies").json()][1] == ct_study["study_id"]

    with SessionLocal() as db:
        before = db.query(Patient).count()
    missing = client.post("/api/studies", files=_files(files), data={"first_name": "X"})
    assert missing.status_code == 400 and "yoshi va jinsini" in missing.json()["detail"]
    unknown = client.post("/api/studies", files=_files(files), data={"existing_patient_id": "MX-NOPE00"})
    assert unknown.status_code == 400 and "Bemor topilmadi" in unknown.json()["detail"]
    for bad in ({"age": "-1"}, {"age": "x"}, {"first_name": "a" * 500}, {"modality": "US"}):
        res = _upload(client, files, **bad)
        assert res.status_code == 422 and isinstance(res.json()["detail"], str)
    with SessionLocal() as db:
        assert db.query(Patient).count() == before
    assert _incoming_is_empty()


# ---------- refusals ----------

def test_xray_dicom_is_refused_and_creates_no_patient(client, tmp_path):
    path = tmp_path / "cxr.dcm"
    write_slice(path, np.zeros((32, 32)), modality="DX", series_uid=generate_uid(), z=0, instance=1,
                sop_class="1.2.840.10008.5.1.4.1.1.1.1", intercept=0.0)
    with SessionLocal() as db:
        before = db.query(Patient).count()
    res = _upload(client, [path])
    assert res.status_code == 400 and "DX images are not supported" in res.json()["detail"]
    with SessionLocal() as db:
        assert db.query(Patient).count() == before
    assert _incoming_is_empty()


def test_too_few_slices_and_no_volume_at_all(client, tmp_path):
    write_ct(tmp_path / "thin", n=3)
    res = _upload(client, sorted((tmp_path / "thin").iterdir()))
    assert res.status_code == 400 and "3 slices" in res.json()["detail"]
    (tmp_path / "notes.txt").write_text("hello")
    res = _upload(client, [tmp_path / "notes.txt"])
    assert res.status_code == 400 and "No CT or MR series" in res.json()["detail"]


def test_too_many_files_is_refused_while_streaming(client, tmp_path, monkeypatch):
    monkeypatch.setitem(study_service.CFG["limits"], "max_files", 5)
    res = _upload(client, _ct_files(tmp_path))
    assert res.status_code == 400 and res.json()["detail"].startswith("Fayllar soni juda ko'p")
    assert _incoming_is_empty()


def test_too_big_is_refused_while_streaming(client, tmp_path, monkeypatch):
    monkeypatch.setitem(study_service.CFG["limits"], "max_upload_mb", 0.01)  # 10 KB; the series is ~40 KB
    res = _upload(client, _ct_files(tmp_path))
    assert res.status_code == 413 and res.json()["detail"].startswith("Fayl hajmi")
    assert _incoming_is_empty()


def test_not_multipart_and_no_files(client):
    assert client.post("/api/studies", json={"age": 3}).status_code == 400
    res = client.post("/api/studies", data=NEW_PATIENT, files=[("other", ("x.txt", b"x"))])
    assert res.status_code == 400  # file parts must be called "files"
    res = client.post("/api/studies", data=NEW_PATIENT, files={"files": ("", b"")})
    assert res.status_code == 400


def _receive(body: bytes, tmp_path, content_length=None, max_bytes=10_000):
    headers = {"content-type": "multipart/form-data; boundary=XyZ"}
    if content_length is not None:
        headers["content-length"] = str(content_length)

    async def stream():
        yield body

    async def run():
        return await receive_upload(headers, stream(), tmp_path, max_files=10, max_bytes=max_bytes, max_fields=5,
                                    max_field_bytes=100, suffixes=(".zip", ".nii", ".nii.gz"))
    return asyncio.run(run())


def _body(close=True) -> bytes:
    part = (b'--XyZ\r\nContent-Disposition: form-data; name="files"; filename="a.nii.gz"\r\n\r\n' + b"x" * 50 + b"\r\n"
            b'--XyZ\r\nContent-Disposition: form-data; name="age"\r\n\r\n42\r\n')
    return part + (b"--XyZ--\r\n" if close else b"")


def test_receiver_saves_files_under_made_up_names(tmp_path):
    received = _receive(_body(), tmp_path)
    assert [p.name for p in received.files] == ["00001.nii.gz"] and received.fields == {"age": "42"}
    assert received.files[0].read_bytes() == b"x" * 50


def test_declared_size_is_refused_before_reading(tmp_path):
    read = []

    async def stream():
        read.append(True)
        yield _body()

    headers = {"content-type": "multipart/form-data; boundary=XyZ", "content-length": str(10**12)}
    with pytest.raises(UploadRefused) as e:
        asyncio.run(receive_upload(headers, stream(), tmp_path, max_files=10, max_bytes=10_000, max_fields=5,
                                   max_field_bytes=100, suffixes=(".zip",)))
    assert e.value.status_code == 413 and read == []  # not one chunk was read


def test_cut_off_body_is_never_loaded(tmp_path):
    with pytest.raises(UploadRefused, match="to'liq emas"):
        _receive(_body(close=False), tmp_path)


# ---------- reading back ----------

def test_slices_as_png_with_presets_and_sizes(client, ct_study):
    sid = ct_study["study_id"]
    first = client.get(f"/api/studies/{sid}/slices/8")
    img = _png(first)
    assert first.headers["cache-control"] == "private, max-age=3600"
    assert img.size == (CT_SIZE, CT_SIZE) and img.mode == "L"
    assert img.getpixel((16, 16)) > img.getpixel((2, 2))  # the +50 HU nodule is brighter than lung

    # The same grey as the core's own rendering of the stored HU
    expected = np.array(render_slice(_fake_series(ct_volume()[8].astype(np.float32)), 0, "lung"))
    np.testing.assert_array_equal(np.array(img), expected)

    medi = np.array(_png(client.get(f"/api/studies/{sid}/slices/8", params={"preset": "mediastinum"})))
    assert medi[2, 2] == 0 and medi[16, 16] > 0  # lung is black in the soft-tissue window
    big = _png(client.get(f"/api/studies/{sid}/slices/0", params={"size": 128, "preset": "bone"}))
    assert big.size == (128, 128)

    assert client.get(f"/api/studies/{sid}/slices/8", params={"preset": "auto"}).status_code == 400
    assert client.get(f"/api/studies/{sid}/slices/8", params={"size": 4}).status_code == 422
    assert client.get(f"/api/studies/{sid}/slices/{CT_N - 1}").status_code == 200
    for i in (CT_N, -1, 10**6):
        assert client.get(f"/api/studies/{sid}/slices/{i}").status_code == 404


def _fake_series(slice_hu):
    return Series(uid="x", modality="CT", description="", body_part="CHEST", pixels=slice_hu[None],
                  spacing=(1.0, 1.0, 1.0), source="dicom")


def test_slices_are_served_from_the_cache(client, ct_study, monkeypatch):
    sid = ct_study["study_id"]
    assert client.get(f"/api/studies/{sid}/slices/1").status_code == 200
    calls = []
    real = study_service._read_series
    monkeypatch.setattr(study_service, "_read_series", lambda s: calls.append(s) or real(s))
    for i in range(5):
        assert client.get(f"/api/studies/{sid}/slices/{i}").status_code == 200
    assert calls == []  # opened once, then reused


def test_study_lists_and_another_patients_study(client, ct_study, tmp_path):
    other = _upload(client, _ct_files(tmp_path), first_name="Boshqa", last_name="Bemor").json()
    mine = client.get(f"/api/patients/{ct_study['patient_id']}/studies").json()
    assert [s["study_id"] for s in mine] == [ct_study["study_id"]]
    theirs = client.get(f"/api/patients/{other['patient_id']}/studies").json()
    assert [s["study_id"] for s in theirs] == [other["study_id"]]
    assert client.get("/api/patients/MX-NOPE00/studies").status_code == 404
    assert client.get(f"/api/studies/{ct_study['study_id']}").json() == ct_study
    assert client.get("/api/studies/0123456789abcdef").status_code == 404

    everything = client.get("/api/studies").json()
    assert [s["study_id"] for s in everything][:2] == [other["study_id"], ct_study["study_id"]]  # newest first
    assert everything[0]["patient_name"] == "Bemor Boshqa" and everything[0]["patient_age"] == 50
    assert {"patient_gender", "patient_phone"} <= set(everything[0])


def test_patient_lists_and_stats_count_studies_apart(client, ct_study):
    pid = ct_study["patient_id"]
    patient = client.get(f"/api/patient/{pid}").json()
    assert patient["study_count"] == 1 and patient["scans"] == []
    found = [p for p in client.get("/api/patients/search", params={"q": pid}).json() if p["id"] == pid]
    assert found[0]["study_count"] == 1 and found[0]["scan_count"] == 0
    stats = client.get("/api/stats/dashboard").json()
    assert stats["total_studies"] >= 1


# ---------- deleting ----------

def test_delete_study_removes_its_files(client, ct_study):
    sid = ct_study["study_id"]
    assert client.get(f"/api/studies/{sid}/slices/0").status_code == 200  # now in the cache too
    res = client.delete(f"/api/studies/{sid}")
    assert res.status_code == 200 and res.json() == {"study_id": sid, "deleted": True}
    assert not _folder(sid).exists()
    assert client.get(f"/api/studies/{sid}").status_code == 404
    assert client.get(f"/api/studies/{sid}/slices/0").status_code == 404
    assert client.delete(f"/api/studies/{sid}").status_code == 404


def test_deleting_a_patient_removes_their_study_folders(client, ct_study, tmp_path):
    pid, sid = ct_study["patient_id"], ct_study["study_id"]
    second = client.post("/api/studies", files=_files(_ct_files(tmp_path)), data={"existing_patient_id": pid}).json()

    with SessionLocal() as db:  # a rolled-back delete keeps the files
        db.delete(db.get(Patient, pid))
        db.flush()
        db.rollback()
    assert _folder(sid).is_dir()

    with SessionLocal() as db:
        db.delete(db.get(Patient, pid))
        db.commit()
        assert db.query(Study).filter(Study.patient_id == pid).count() == 0
    assert not _folder(sid).exists() and not _folder(second["study_id"]).exists()


def test_missing_files_give_404_not_500(client, ct_study):
    sid = ct_study["study_id"]
    study_service._cache.clear()
    study_service.remove_tree(_folder(sid))
    res = client.get(f"/api/studies/{sid}/slices/0")
    assert res.status_code == 404
