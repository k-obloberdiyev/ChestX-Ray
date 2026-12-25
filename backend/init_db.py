"""
Database initialization and seed data populator for SQLite.
Auto-creates tables, seed patients, and default Admin credentials upon first launch.
"""
import json
import logging
import datetime
from pathlib import Path
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session
from backend.core.security import hash_password
from backend.database.connection import engine, Base, SessionLocal
from backend.database.models import Patient, Scan, User

logger = logging.getLogger("chest_xray_backend")

DEFAULT_ADMIN_PASSWORD = "AvicennaAI2026!"  # public (README): for the first login only


def init_db():
    """Create all tables and seed initial admin & patient data if database is empty."""
    Base.metadata.create_all(bind=engine)
    _add_missing_columns()
    logger.info("Database tables initialized cleanly.")

    db = SessionLocal()
    try:
        # Seed default Admin Doctor user if not present
        admin_user = db.query(User).filter(User.email == "admin@avicennaai.uz").first()
        if not admin_user:
            admin_user = User(
                id="USR-ADMIN-001",
                email="admin@avicennaai.uz",
                username="Bosh Shifokor (Admin)",
                password_hash=hash_password(DEFAULT_ADMIN_PASSWORD),
                role="Admin",
                is_subscribed=1,
                plan_name="SaaS Obunasi (Cheksiz)",
                scan_tokens=99999,
                card_number=None,
                created_at=datetime.datetime.now().strftime("%Y-%m-%d")
            )
            db.add(admin_user)
            db.commit()
            logger.info(f"Created default Admin account: admin@avicennaai.uz / {DEFAULT_ADMIN_PASSWORD}")

        # Seed initial sample patients if table empty
        if db.query(Patient).count() == 0:
            seed_initial_data(db)
            logger.info("Seeded initial clinical sample patients.")
    except Exception as e:
        logger.error(f"Error during init_db seed: {e}")
    finally:
        db.close()


def _add_missing_columns():
    """create_all() never alters existing tables, so add columns introduced after a database was created."""
    scan_columns = {c["name"] for c in inspect(engine).get_columns("scans")}
    if "rejection_reason" not in scan_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE scans ADD COLUMN rejection_reason VARCHAR"))
        logger.info("Added missing column scans.rejection_reason")
    patient_columns = {c["name"] for c in inspect(engine).get_columns("patients")}
    if "owner_id" not in patient_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE patients ADD COLUMN owner_id VARCHAR"))
        logger.info("Added missing column patients.owner_id")


def seed_initial_data(db: Session):
    """Two demo patients with invented names. Their X-rays are public (static/samples/SOURCES.md) and their scores are the
    model's real output for them, saved in demo_scans.json. No doctor has reviewed them, so both wait for approval."""
    results = json.loads((Path(__file__).parent / "demo_scans.json").read_text(encoding="utf-8"))
    waiting = "Ko'rik kutilmoqda"

    def scan(name, scan_id, timestamp):
        return {**results[name], "scan_id": scan_id, "timestamp": timestamp, "status": waiting,
                "original_image": f"/static/samples/demo_{name}.jpg",
                "heatmap_image": f"/static/samples/demo_{name}_heatmap.jpg"}

    sample_patients = [
        {
            "id": "MX-8924",
            "first_name": "B. M.",
            "last_name": "Azizov",
            "name": "Azizov B. M.",
            "age": 42,
            "gender": "Erkak",
            "phone": "+998 90 123-45-67",
            "medical_status": "Statsionar",
            "created_at": "2026-08-01",
            "scans": [scan("effusion", "SCAN-8924-1", "01.08.2026, 11:20")],
        },
        {
            "id": "MX-8925",
            "first_name": "F. A.",
            "last_name": "Jumayeva",
            "name": "Jumayeva F. A.",
            "age": 36,
            "gender": "Ayol",
            "phone": "+998 93 456-78-90",
            "medical_status": "Nazoratda",
            "created_at": "2026-08-05",
            "scans": [scan("normal", "SCAN-8925-1", "05.08.2026, 09:45")],
        },
    ]

    for pdata in sample_patients:
        scans_data = pdata.pop("scans")
        patient = Patient(**pdata, status=waiting, diagnosis=scans_data[0]["diagnosis"], probability=scans_data[0]["probability"])
        db.add(patient)
        db.flush()

        for sdata in scans_data:
            scan = Scan(patient_id=patient.id, **sdata)
            db.add(scan)

    db.commit()
