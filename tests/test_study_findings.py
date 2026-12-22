"""Detector findings for CT/MRI studies (backend/services/study_findings.py and its endpoint), with fake finders.

No weights and no network: conftest points AVICENNA_MODELS_DIR at an empty folder, and tests that need a result put
a fake finder in FINDERS.
"""
import json
import logging
import threading

import pytest

from backend.services import study_findings, study_service
from cxr.volume.tumour import TumourUnavailable
from tests.test_studies_api import ANONYMOUS, _ct_files, _folder, _upload

ITEM = {"kind": "nodule", "slice": 7, "slices": [5, 9], "center": [7.0, 12.5, 20.0], "size_mm": 8.4, "score": 0.91}


@pytest.fixture(autouse=True)
def findings_on(monkeypatch):
    monkeypatch.setitem(study_service.CFG, "enabled", True)
    monkeypatch.setitem(study_service.CFG["findings"], "enabled", True)
    monkeypatch.setitem(study_findings.CHECKS, "CT", lambda: None)  # as if monai and the weights were here
    yield
    assert study_findings.wait_idle(10)


def _fake(items=(ITEM,), gate: threading.Event | None = None, error: Exception | None = None):
    calls = []

    def finder(series):
        calls.append(series.n_slices)
        if gate is not None:
            assert gate.wait(10)
        if error is not None:
            raise error
        return [dict(i) for i in items]

    finder.calls = calls
    return finder


def _findings(client, sid):
    res = client.get(f"/api/studies/{sid}/findings")
    assert res.status_code == 200, res.text
    return res.json()


def test_upload_runs_the_finder_in_the_background(client, tmp_path, monkeypatch):
    gate = threading.Event()
    fake = _fake(gate=gate)
    monkeypatch.setitem(study_findings.FINDERS, "CT", fake)
    res = _upload(client, _ct_files(tmp_path))  # returns while the finder still waits on the gate
    assert res.status_code == 200, res.text
    sid = res.json()["study_id"]
    body = _findings(client, sid)
    assert body["status"] == "pending" and body["items"] == []
    assert set(body) == {"status", "model", "notice", "items"} and "lung_nodule" in body["model"]
    assert "experimental" in body["notice"]
    assert client.get(f"/api/studies/{sid}/slices/0").status_code == 200  # the viewer is not blocked
    gate.set()
    assert study_findings.wait_idle(10)
    body = _findings(client, sid)
    assert body["status"] == "done" and body["items"] == [ITEM]
    assert fake.calls == [16]  # ran once, on the whole stored series
    stored = json.loads((_folder(sid) / "findings.json").read_text())
    assert stored["status"] == "done" and stored["items"] == [ITEM] and stored["format_version"] == 1
    assert not [p for p in _folder(sid).iterdir() if p.name.startswith(".findings-")]  # no temp file left


def test_a_study_without_findings_is_queued_when_asked(client, tmp_path, monkeypatch):
    monkeypatch.setitem(study_findings.FINDERS, "CT", _fake(items=()))
    monkeypatch.setitem(study_findings.CHECKS, "CT", lambda: "weights not found")
    sid = _upload(client, _ct_files(tmp_path)).json()["study_id"]  # uploaded while the detector was missing
    assert _findings(client, sid)["status"] == "unavailable"
    assert not (_folder(sid) / "findings.json").exists()
    monkeypatch.setitem(study_findings.CHECKS, "CT", lambda: None)  # weights fetched later
    assert _findings(client, sid)["status"] == "pending"
    assert study_findings.wait_idle(10)
    assert _findings(client, sid) | {"model": "", "notice": ""} == {"status": "done", "items": [], "model": "",
                                                                    "notice": ""}


def test_error_is_stored_and_logs_only_the_type(client, tmp_path, monkeypatch, caplog):
    monkeypatch.setitem(study_findings.FINDERS, "CT", _fake(error=RuntimeError("PatientName=Doe^Jane")))
    with caplog.at_level(logging.INFO, logger="chest_xray_backend"):
        sid = _upload(client, _ct_files(tmp_path)).json()["study_id"]
        assert study_findings.wait_idle(10)
    body = _findings(client, sid)
    assert body["status"] == "error" and body["items"] == []
    assert "RuntimeError" in caplog.text and "Doe" not in caplog.text
    assert study_findings.wait_idle(1)
    assert _findings(client, sid)["status"] == "error"  # not retried on every poll


@pytest.mark.parametrize("error", [ImportError("monai"), TumourUnavailable("not FLAIR")])
def test_a_finder_that_cannot_run_means_unavailable(client, tmp_path, monkeypatch, error):
    monkeypatch.setitem(study_findings.FINDERS, "CT", _fake(error=error))
    sid = _upload(client, _ct_files(tmp_path)).json()["study_id"]
    assert study_findings.wait_idle(10)
    assert _findings(client, sid)["status"] == "unavailable"


def test_unavailable_without_weights_or_when_switched_off(client, tmp_path, monkeypatch):
    from cxr.volume import nodules

    monkeypatch.setitem(study_findings.CHECKS, "CT", nodules.missing)  # the real check: conftest has no weights
    fake = _fake()
    monkeypatch.setitem(study_findings.FINDERS, "CT", fake)
    sid = _upload(client, _ct_files(tmp_path)).json()["study_id"]
    assert _findings(client, sid)["status"] == "unavailable"
    monkeypatch.setitem(study_findings.CHECKS, "CT", lambda: None)
    monkeypatch.setitem(study_service.CFG["findings"], "enabled", False)
    assert _findings(client, sid) == {"status": "unavailable", "model": study_service.CFG["findings"]["CT"]["model"],
                                      "notice": study_service.CFG["findings"]["notice"], "items": []}
    assert fake.calls == []  # never ran


def test_modality_without_a_finder_is_unavailable(monkeypatch):
    monkeypatch.delitem(study_findings.FINDERS, "MR", raising=False)
    study = type("S", (), {"study_id": "x" * 32, "folder": "x" * 32, "modality": "MR"})()
    assert study_findings.get_findings(study)["status"] == "unavailable"
    assert study_findings.start(study) is False


def test_endpoint_needs_login_and_answers_404(client, tmp_path, monkeypatch):
    monkeypatch.setitem(study_findings.FINDERS, "CT", _fake())
    sid = _upload(client, _ct_files(tmp_path)).json()["study_id"]
    assert study_findings.wait_idle(10)
    assert client.get(f"/api/studies/{sid}/findings", headers=ANONYMOUS).status_code == 401
    assert client.get(f"/api/studies/{'0' * 32}/findings").status_code == 404
    monkeypatch.setitem(study_service.CFG, "enabled", False)
    assert client.get(f"/api/studies/{sid}/findings").status_code == 404


def test_delete_removes_the_findings_with_the_study(client, tmp_path, monkeypatch):
    monkeypatch.setitem(study_findings.FINDERS, "CT", _fake())
    sid = _upload(client, _ct_files(tmp_path)).json()["study_id"]
    assert study_findings.wait_idle(10)
    assert (_folder(sid) / "findings.json").is_file()
    assert client.delete(f"/api/studies/{sid}").status_code == 200
    assert not _folder(sid).exists()
    assert client.get(f"/api/studies/{sid}/findings").status_code == 404


def test_a_study_deleted_while_the_detector_runs_is_not_recreated(client, tmp_path, monkeypatch):
    gate = threading.Event()
    monkeypatch.setitem(study_findings.FINDERS, "CT", _fake(gate=gate))
    sid = _upload(client, _ct_files(tmp_path)).json()["study_id"]
    assert client.delete(f"/api/studies/{sid}").status_code == 200
    gate.set()
    assert study_findings.wait_idle(10)
    assert not _folder(sid).exists()


def test_one_detector_run_at_a_time(client, tmp_path, monkeypatch):
    running, peak, lock = [0], [0], threading.Lock()
    gate = threading.Event()

    def finder(series):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        gate.wait(0.3)
        with lock:
            running[0] -= 1
        return []

    monkeypatch.setitem(study_findings.FINDERS, "CT", finder)
    files = _ct_files(tmp_path)
    sids = [_upload(client, files).json()["study_id"] for _ in range(3)]
    assert study_findings.wait_idle(15)
    assert peak[0] == 1
    assert all(_findings(client, s)["status"] == "done" for s in sids)


def test_start_never_raises():
    assert study_findings.start(object()) is False
