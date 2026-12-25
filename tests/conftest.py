import os
import tempfile

# Point the app at a throwaway database and upload folder BEFORE any backend module is imported,
# so the test suite can never read, change or wipe the real chest_xray.db or uploads/.
_TEST_DIR = tempfile.mkdtemp(prefix="avicenna_tests_")
os.environ["AVICENNA_DB_PATH"] = os.path.join(_TEST_DIR, "test.db")
os.environ["AVICENNA_UPLOAD_DIR"] = os.path.join(_TEST_DIR, "uploads")
os.environ["AVICENNA_MODELS_DIR"] = os.path.join(_TEST_DIR, "models")  # no detector weights: findings "unavailable"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from backend.api.v1.endpoints import assistant
from backend.core.ml.model_manager import load_model
from backend.database.connection import DB_PATH, Base, SessionLocal, engine
from backend.init_db import seed_initial_data
from backend.main import app

assert DB_PATH.startswith(_TEST_DIR), "Tests must never run against the real database"

ADMIN_EMAIL = "admin@avicennaai.uz"
ADMIN_PASSWORD = "AvicennaAI2026!"


@pytest.fixture(scope="session", autouse=True)
def initialize_model():
    """Pre-load model once for the test session."""
    load_model()


@pytest.fixture
def protocols_on(monkeypatch):
    """The protocol search is off in configs/app.yaml; its own tests switch it on."""
    monkeypatch.setitem(assistant.SETTINGS, "enabled", True)


@pytest.fixture(scope="module")
def client():
    """Provide TestClient with isolated seeded test database."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_initial_data(db)
    except IntegrityError:
        db.rollback()  # already seeded by an earlier test module (the DB is shared per session)
    finally:
        db.close()

    with TestClient(app) as test_client:
        # Log in as the seeded admin so /api endpoints accept the requests
        res = test_client.post("/api/auth/login", json={"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD})
        assert res.status_code == 200, res.text
        test_client.headers["Authorization"] = f"Bearer {res.json()['token']}"
        yield test_client

    # Reset the throwaway test DB back to an empty state after each module
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
