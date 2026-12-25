import uuid
from typing import List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import or_, func, desc
from backend.database.connection import search_key
from backend.database.models import Patient


class PatientRepository:

    @staticmethod
    def get_by_id(db: Session, patient_id: str) -> Optional[Patient]:
        """Fetch a single patient profile by ID."""
        return db.query(Patient).filter(Patient.id == patient_id).first()

    @staticmethod
    def get_all(db: Session) -> List[Patient]:
        """Fetch all patient profiles."""
        return db.query(Patient).all()

    @staticmethod
    def get_recent(db: Session, limit: int = 10) -> List[Patient]:
        """Fetch recently added patients sorted by ID descending."""
        return db.query(Patient).order_by(desc(Patient.id)).limit(limit).all()

    @staticmethod
    def search(db: Session, query_str: str) -> List[Patient]:
        """Search patients by name, first name, last name, or ID."""
        q_clean = search_key(query_str.strip())
        if not q_clean:
            return PatientRepository.get_recent(db)
        return db.query(Patient).filter(
            or_(
                func.instr(func.search_key(Patient.name), q_clean) > 0,
                func.instr(func.search_key(Patient.first_name), q_clean) > 0,
                func.instr(func.search_key(Patient.last_name), q_clean) > 0,
                func.instr(func.search_key(Patient.id), q_clean) > 0
            )
        ).order_by(desc(Patient.id)).all()

    @staticmethod
    def count(db: Session) -> int:
        """Get the total count of patients in the database."""
        return db.query(Patient).count()

    @staticmethod
    def new_unique_id(db: Session) -> str:
        """Generate a patient ID (MX-XXXXXX) that is not already in use."""
        while True:
            pid = f"MX-{uuid.uuid4().hex[:6].upper()}"
            taken = db.query(Patient.id).filter(Patient.id == pid).execution_options(every_owner=True).first()
            if not taken:
                return pid

    @staticmethod
    def add(db: Session, patient: Patient) -> Patient:
        """Add a new patient to the session. They belong to the logged-in user."""
        patient.owner_id = db.info.get("user_id")
        db.add(patient)
        return patient
