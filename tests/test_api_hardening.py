"""Access control, bad input and honest output of the endpoints behind the pages."""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.database.connection import SessionLocal
from backend.database.models import Scan
from backend.main import app

XRAY = Path(__file__).resolve().parent / "fixtures" / "synthetic_0.png"
ANONYMOUS = {"Authorization": ""}
PATIENT = {"name": "Karimova O'g'iloy", "age": 30, "gender": "Ayol"}


def _upload(client, content=None, name="x.png", **data):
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
    expires, signature = link.rsplit("/", 1)[1].split(".")
    assert anonymous.get(scan["original_image"].replace(expires, str(int(expires) + 3600))).status_code == 403
    monkeypatch.setattr("backend.core.security.time.time", lambda: int(expires) + 1)
    assert anonymous.get(scan["original_image"]).status_code == 403


def test_sample_images_stay_unsigned(client):
    assert client.get("/api/patient/MX-8924").json()["original_image"] == "/static/samples/sample_pneumonia.png"


@pytest.mark.parametrize("path", ["/predict", "/analyze", "/gradcam"])
def test_model_endpoints_need_a_login(client, path):
    assert client.post(path, headers=ANONYMOUS, files={"file": ("x.png", XRAY.read_bytes())}).status_code == 401


def test_other_websites_get_no_cors_access(client):
    res = client.get("/api/auth/me", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in res.headers
