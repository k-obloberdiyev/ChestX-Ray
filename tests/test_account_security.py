"""Password change, the limit on login attempts, and no invented patient details."""
import subprocess
import sys
from pathlib import Path

import pytest

from backend.core import security
from backend.core.security import hash_password
from backend.database.connection import SessionLocal
from backend.database.models import Patient, User
from tests.conftest import ADMIN_EMAIL, ADMIN_PASSWORD

ROOT = Path(__file__).resolve().parent.parent
XRAY = ROOT / "tests" / "fixtures" / "synthetic_0.png"
EMAIL, OLD, NEW = "nurse@clinic.uz", "old-password", "a-better-one"


def _login(client, email=EMAIL, password=OLD):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def _auth(res):
    return {"Authorization": f"Bearer {res.json()['token']}"}


def _change(client, headers, current=OLD, new=NEW):
    return client.post("/api/auth/password", json={"current_password": current, "new_password": new}, headers=headers)


@pytest.fixture
def user(client):
    security._failed_logins.clear()
    with SessionLocal() as db:
        db.merge(User(id="USR-NURSE", email=EMAIL, username="Nurse", password_hash=hash_password(OLD), role="Doctor"))
        db.commit()
    yield
    security._failed_logins.clear()


def test_password_change_replaces_the_old_one_and_ends_other_sessions(client, user):
    other, mine = _auth(_login(client)), _auth(_login(client))
    assert _change(client, mine).status_code == 200
    assert _login(client).status_code == 401
    assert _login(client, password=NEW).status_code == 200
    assert client.get("/api/auth/me", headers=mine).status_code == 200
    assert client.get("/api/auth/me", headers=other).status_code == 401


def test_login_works_through_a_proxy_that_drops_authorization(client, user):
    token = _login(client).json()["token"]
    mine = {"X-Avicenna-Token": token}
    assert client.get("/api/auth/me", headers=mine).status_code == 200
    assert client.get("/api/auth/me", headers={"X-Avicenna-Token": "wrong"}).status_code == 401
    assert _change(client, mine).status_code == 200  # keeps this session...
    assert client.get("/api/auth/me", headers=mine).status_code == 200
    client.post("/api/auth/logout", headers=mine)  # ...until it logs out
    assert client.get("/api/auth/me", headers=mine).status_code == 401


@pytest.mark.parametrize("current, new", [("not-it", NEW), (OLD, "short"), (OLD, OLD), (OLD, " " * 10)])
def test_bad_password_change_is_refused_and_changes_nothing(client, user, current, new):
    mine = _auth(_login(client))
    # Not 401: the page takes that as "session ended" and logs out
    assert _change(client, mine, current, new).status_code == 400
    assert _login(client).status_code == 200


def test_password_change_needs_login(client, user):
    assert _change(client, {"Authorization": ""}).status_code == 401


def test_login_is_blocked_after_repeated_failures_then_opens_again(client, user, monkeypatch):
    for _ in range(security.MAX_FAILED_LOGINS):
        assert _login(client, password="guess").status_code == 401
    blocked = _login(client)  # even the right password waits
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) > 0
    assert _login(client, ADMIN_EMAIL, ADMIN_PASSWORD).status_code == 200, "other accounts are not affected"

    now = security.time.time()
    monkeypatch.setattr(security.time, "time", lambda: now + security.LOGIN_BLOCK_SECONDS + 1)
    assert _login(client).status_code == 200


def test_a_successful_login_resets_the_count(client, user):
    for _ in range(2):
        for _ in range(security.MAX_FAILED_LOGINS - 1):
            assert _login(client, password="guess").status_code == 401
        assert _login(client).status_code == 200


def test_guessing_through_the_password_form_is_limited_too(client, user):
    mine = _auth(_login(client))
    for _ in range(security.MAX_FAILED_LOGINS):
        assert _change(client, mine, current="guess").status_code == 400
    assert _change(client, mine).status_code == 429


def test_login_says_when_the_public_default_password_is_in_use(client, user):
    assert _login(client, ADMIN_EMAIL, ADMIN_PASSWORD).json()["default_password"] is True
    assert _login(client).json()["default_password"] is False


def test_the_private_colab_demo_does_not_ask_for_a_new_password(client, monkeypatch):
    monkeypatch.setenv("AVICENNA_PRIVATE_DEMO", "1")
    assert _login(client, ADMIN_EMAIL, ADMIN_PASSWORD).json()["default_password"] is False


@pytest.mark.parametrize("data", [{}, {"age": 50}, {"gender": "Ayol"}])
def test_new_patient_without_age_or_sex_is_refused(client, data):
    """They used to be stored as a 40-year-old man."""
    with SessionLocal() as db:
        before = db.query(Patient).count()
    res = client.post("/api/upload", files={"file": ("x.png", XRAY.read_bytes())}, data=data)
    assert res.status_code == 400
    with SessionLocal() as db:
        assert db.query(Patient).count() == before


@pytest.mark.parametrize("script", ["main.py", "backend/main.py"])
def test_starting_the_script_listens_on_this_computer_only(script):
    code = ("import runpy, uvicorn; uvicorn.run = lambda *a, **k: print('HOST', k.get('host')); "
            f"runpy.run_path({script!r}, run_name='__main__')")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert "HOST 127.0.0.1" in out.stdout, out.stderr[-500:]
