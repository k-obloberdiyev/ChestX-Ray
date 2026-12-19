"""Access control, bad input and honest output of the endpoints behind the pages."""
import io
from pathlib import Path

import pytest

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
