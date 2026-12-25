from sqlalchemy import Column, Integer, String, Float, JSON, ForeignKey, DateTime
from sqlalchemy.orm import relationship
import datetime

from backend.database.connection import Base


class Patient(Base):
    __tablename__ = "patients"

    id = Column(String, primary_key=True, index=True)
    first_name = Column(String, nullable=True)
    last_name = Column(String, nullable=True)
    name = Column(String, nullable=False, index=True)
    age = Column(Integer, nullable=False)
    gender = Column(String, nullable=False)
    phone = Column(String, nullable=True)
    medical_status = Column(String, nullable=True, default="Nazoratda")
    created_at = Column(String, nullable=True)
    status = Column(String, nullable=True, default="Kutilmoqda")
    diagnosis = Column(String, nullable=True, default="Tahlil kutilmoqda")
    probability = Column(Float, nullable=True, default=0.0)
    # The user who registered the patient (backend/database/access.py). Empty: only an administrator sees them.
    owner_id = Column(String, nullable=True, index=True)

    # Relationships
    scans = relationship("Scan", back_populates="patient", cascade="all, delete-orphan", order_by="desc(Scan.id)")
    # CT/MRI studies (experimental). Deleting a patient deletes their studies; the volume folders on disk are
    # removed after the commit (backend/services/study_service.py).
    studies = relationship("Study", back_populates="patient", cascade="all, delete-orphan", order_by="desc(Study.id)")


class Scan(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    scan_id = Column(String, index=True, nullable=False)
    patient_id = Column(String, ForeignKey("patients.id"), nullable=False, index=True)
    timestamp = Column(String, nullable=False)
    diagnosis = Column(String, nullable=False)
    diagnosis_eng = Column(String, nullable=False)
    probability = Column(Float, nullable=False)
    urgency = Column(JSON, nullable=True)
    original_image = Column(String, nullable=False)
    heatmap_image = Column(String, nullable=False)
    status = Column(String, nullable=False, default="Ko'rik kutilmoqda")
    approved_by = Column(String, nullable=True)
    approved_time = Column(String, nullable=True)
    rejection_reason = Column(String, nullable=True)
    raw_scores = Column(JSON, nullable=False)
    findings = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))

    # Relationship
    patient = relationship("Patient", back_populates="scans")


class Study(Base):
    """A CT or MRI volume (experimental, not validated). The voxels live in UPLOAD_DIR/studies/<folder>/, never in
    the database. No DICOM patient field (name, ID, dates, institution) is stored here or there."""
    __tablename__ = "studies"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    study_id = Column(String, unique=True, index=True, nullable=False)  # uuid4 hex, also the folder name
    patient_id = Column(String, ForeignKey("patients.id"), nullable=False, index=True)
    modality = Column(String, nullable=False)  # "CT" | "MR"
    body_part = Column(String, nullable=False, default="")
    description = Column(String, nullable=False, default="")
    n_slices = Column(Integer, nullable=False)
    spacing = Column(JSON, nullable=False)  # [z, y, x] mm
    presets = Column(JSON, nullable=False)  # display presets, the default first
    folder = Column(String, nullable=False)  # relative to UPLOAD_DIR/studies/
    status = Column(String, nullable=False, default="ready")
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))

    patient = relationship("Patient", back_populates="studies")


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    username = Column(String, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(String, default="Doctor")
    is_subscribed = Column(Integer, default=0)  # 1 = Subscribed, 0 = Unpaid
    plan_name = Column(String, default="None")  # "SaaS Obunasi", "Token-based", "None"
    scan_tokens = Column(Integer, default=0)
    card_number = Column(String, nullable=True)  # masked: last four digits only
    created_at = Column(String, nullable=True)


class AuthSession(Base):
    """Login session. Only a SHA-256 hash of the bearer token is stored."""
    __tablename__ = "auth_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    token_hash = Column(String, unique=True, index=True, nullable=False)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    expires_at = Column(DateTime, nullable=False)


class AppSecret(Base):
    """Random keys the server makes for itself on first use."""
    __tablename__ = "app_secrets"

    name = Column(String, primary_key=True)
    value = Column(String, nullable=False)
