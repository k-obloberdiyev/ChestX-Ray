import os
import uuid
import datetime
import io
import logging
from typing import Annotated, Optional
from fastapi import APIRouter, Depends, File, UploadFile, Form, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field, StringConstraints

from backend.config import MAX_IMAGE_SIZE_BYTES
from backend.config.translations import get_pathology_en
from backend.core.security import get_current_user

from backend.services.inference_orchestrator import InferenceOrchestrator
from backend.services.report_generator import ReportGenerator
from backend.database.connection import get_db
from backend.database.models import Patient, Scan, Study, User
from backend.repositories.patient_repository import PatientRepository
from backend.repositories.scan_repository import ScanRepository
from backend.repositories.user_repository import UserRepository
from backend.services.mappers import patient_to_dict, scan_to_dict

logger = logging.getLogger("chest_xray_backend")

# Every patient endpoint requires a logged-in user
router = APIRouter(dependencies=[Depends(get_current_user)])

SCAN_TIME_FORMAT = "%d.%m.%Y, %H:%M"

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=50)]
Age = Annotated[int, Field(ge=0, le=130)]


class ApproveRequest(BaseModel):
    scan_id: Optional[str] = None  # scan being reviewed; defaults to the patient's latest scan


class DisapproveRequest(BaseModel):
    correct_diagnosis: Text
    rejection_reason: Optional[str] = Field(None, max_length=2000)
    scan_id: Optional[str] = None


def _target_scan(patient: Patient, scan_id: Optional[str]) -> Scan:
    """The scan the doctor is reviewing: the one named by scan_id, else the latest (scans are newest first)."""
    for scan in patient.scans:
        if not scan_id or scan.scan_id == scan_id:
            return scan
    raise HTTPException(status_code=404, detail="Rentgen tahlili topilmadi")


class CreatePatientRequest(BaseModel):
    name: Text
    age: Age
    gender: Annotated[ShortText, Field(min_length=1)]
    phone: Optional[ShortText] = None
    medical_status: Optional[ShortText] = "Nazoratda"


@router.get("/api/patients/search")
async def search_patients(q: str = "", db: Session = Depends(get_db)):
    """
    Search existing patients by name, surname, or patient ID in SQLite database via SQLAlchemy.
    """
    patients = PatientRepository.search(db, q)

    results = []
    for p in patients:
        scans = p.scans
        last_scan = scans[0] if scans else None
        results.append({
            "id": p.id,
            "name": p.name,
            "first_name": p.first_name or "",
            "last_name": p.last_name or "",
            "age": p.age,
            "gender": p.gender,
            "scan_count": len(scans),
            "study_count": len(p.studies),  # CT/MRI studies, counted apart from X-ray scans
            "last_diagnosis": last_scan.diagnosis if last_scan else (p.diagnosis or "Noma'lum"),
            "last_scan_time": last_scan.timestamp if last_scan else (p.created_at or "Noma'lum")
        })
    return results


@router.post("/api/upload")
async def upload_xray(
    file: UploadFile = File(...),
    first_name: Optional[str] = Form(None, max_length=100),
    last_name: Optional[str] = Form(None, max_length=100),
    age: Optional[int] = Form(None, ge=0, le=130),
    gender: Optional[str] = Form(None, max_length=50),
    existing_patient_id: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    """
    Upload X-ray image from Web UI.
    Runs TorchXRayVision DenseNet-121 inference & Grad-CAM heatmap generation.
    """
    filename_lower = file.filename.lower()
    allowed_exts = ('.png', '.jpg', '.jpeg', '.dcm', '.dicom', '.pdf', '.webp', '.bmp', '.tif', '.tiff')
    if not any(filename_lower.endswith(ext) for ext in allowed_exts):
        raise HTTPException(
            status_code=400,
            detail="Qo'llab-quvvatlanmaydigan fayl formati. Faqat PNG, JPG, DICOM (.dcm) va PDF (.pdf) qabul qilinadi."
        )

    if not file.size:
        raise HTTPException(status_code=400, detail="Yuklangan fayl bo'sh.")
    if file.size > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="Fayl hajmi juda katta.")
    image_bytes = await file.read()

    try:
        # Model inference + Grad-CAM are CPU-heavy; run them off the event loop so the server stays responsive
        patient_dict = await run_in_threadpool(
            InferenceOrchestrator.process_xray,
            db=db,
            image_bytes=image_bytes,
            first_name=first_name,
            last_name=last_name,
            age=age,
            gender=gender,
            existing_patient_id=existing_patient_id
        )
        return patient_dict
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    except Exception as e:
        logger.error(f"Upload and analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Tahlil jarayonida xatolik yuz berdi.") from e


@router.post("/api/patients")
async def create_patient(req: CreatePatientRequest, db: Session = Depends(get_db)):
    """Register a new patient profile in the SQLite database via SQLAlchemy."""
    new_id = PatientRepository.new_unique_id(db)
    # Names are written "Familiya Ism ..." (e.g. "Azizov B. M."), matching the upload flow
    name_parts = req.name.split()
    last_name = name_parts[0]
    first_name = " ".join(name_parts[1:])

    patient = Patient(
        id=new_id,
        first_name=first_name,
        last_name=last_name,
        name=req.name,
        age=req.age,
        gender=req.gender,
        phone=req.phone,
        medical_status=req.medical_status or "Nazoratda",
        created_at=datetime.datetime.now().strftime("%Y-%m-%d"),
        status="Kutilmoqda",
        diagnosis="Tahlil kutilmoqda",
        probability=0.0
    )
    PatientRepository.add(db, patient)
    db.commit()
    db.refresh(patient)
    logger.info(f"Registered new patient profile in SQLite DB: {new_id}")  # no name in the log
    return patient_to_dict(patient)


@router.get("/api/patient/{patient_id}")
async def get_patient_details(patient_id: str, db: Session = Depends(get_db)):
    patient = PatientRepository.get_by_id(db, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Bemor topilmadi")
    return patient_to_dict(patient)


@router.get("/api/history")
async def get_patient_history(db: Session = Depends(get_db)):
    patients = PatientRepository.get_all(db)
    return [patient_to_dict(p) for p in patients]


@router.get("/api/scans")
async def get_all_scans(db: Session = Depends(get_db)):
    """Return flattened list of all X-ray scans across all patients for the Arxiv repository, sorted newest date first."""
    scans = ScanRepository.get_all_sorted_desc(db)
    return [scan_to_dict(s) for s in scans]


@router.post("/api/approve/{patient_id}")
async def approve_report(
    patient_id: str,
    req: ApproveRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    patient = PatientRepository.get_by_id(db, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Bemor topilmadi")

    scan = _target_scan(patient, req.scan_id)
    scan.status = "Tasdiqlangan"
    scan.approved_by = current_user.username
    scan.approved_time = datetime.datetime.now().strftime(SCAN_TIME_FORMAT)
    # The patient's overall status follows their latest scan
    if scan is patient.scans[0]:
        patient.status = "Tasdiqlangan"

    db.commit()
    db.refresh(patient)
    return patient_to_dict(patient)


@router.post("/api/disapprove/{patient_id}")
async def disapprove_report(
    patient_id: str,
    req: DisapproveRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Doctor Rejection & Diagnosis Correction Endpoint.
    When AI prediction is wrong, doctor corrects diagnosis and updates patient history.
    """
    patient = PatientRepository.get_by_id(db, patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Bemor topilmadi")

    rejected_status = "Rad etilgan (Shifokor to'g'rilagan)"
    scan = _target_scan(patient, req.scan_id)
    scan.status = rejected_status
    scan.diagnosis = req.correct_diagnosis
    # Keep the English key in sync so statistics count the doctor's diagnosis, not the AI's
    scan.diagnosis_eng = get_pathology_en(req.correct_diagnosis)
    scan.rejection_reason = req.rejection_reason or ""  # never None: the report knows a corrected scan by it
    scan.approved_by = f"{current_user.username} (Tuzatish: {req.correct_diagnosis})"
    scan.approved_time = datetime.datetime.now().strftime(SCAN_TIME_FORMAT)
    if scan is patient.scans[0]:
        patient.status = rejected_status
        patient.diagnosis = req.correct_diagnosis

    db.commit()
    db.refresh(patient)
    return patient_to_dict(patient)


@router.get("/api/pdf/{patient_id}")
async def generate_pdf_report(patient_id: str, scan_id: Optional[str] = None, db: Session = Depends(get_db)):
    """
    Generate printable diagnostic report for one scan of a patient (the latest, if none is named).
    Returns HTML report ready for printing or saving as PDF.
    """
    patient_obj = PatientRepository.get_by_id(db, patient_id)
    if not patient_obj:
        raise HTTPException(status_code=404, detail="Bemor topilmadi")
    patient = patient_to_dict(patient_obj)
    if scan_id:
        scan = scan_to_dict(_target_scan(patient_obj, scan_id))
        patient.update({k: scan[k] for k in ("diagnosis", "probability", "raw_scores", "findings", "approved_time")},
                       upload_time=scan["timestamp"], scans=[scan])

    html_content = ReportGenerator.compile_html_report(patient)
    return HTMLResponse(content=html_content)


@router.get("/api/stats/dashboard")
async def get_dashboard_statistics(db: Session = Depends(get_db)):
    """
    Get aggregated dashboard statistics for clinical diagnostics visualization.
    """
    scans = ScanRepository.get_all_sorted_desc(db)
    patients_count = PatientRepository.count(db)
    
    total_scans = len(scans)
    
    # Aggregators
    pathologies = {}
    urgency_distribution = {"CRITICAL": 0, "HIGH": 0, "MODERATE": 0, "NORMAL": 0}
    approval_stats = {"Tasdiqlangan": 0, "Rad etilgan": 0, "Ko'rik kutilmoqda": 0}
    
    for s in scans:
        # Pathology count
        path = s.diagnosis_eng or "Norma"
        pathologies[path] = pathologies.get(path, 0) + 1
        
        # Urgency count
        urg_code = "NORMAL"
        if s.urgency and isinstance(s.urgency, dict):
            urg_code = s.urgency.get("urgency_code", "NORMAL")
        urgency_distribution[urg_code] = urgency_distribution.get(urg_code, 0) + 1
        
        # Approval status count
        app_status = s.status or "Ko'rik kutilmoqda"
        if "Rad etilgan" in app_status:
            approval_stats["Rad etilgan"] += 1
        elif "Tasdiqlangan" in app_status:
            approval_stats["Tasdiqlangan"] += 1
        else:
            approval_stats["Ko'rik kutilmoqda"] += 1

    return {
        "total_scans": total_scans,  # X-ray scans only: the distributions below are X-ray AI results
        "total_studies": db.query(Study).count(),  # CT/MRI studies have no AI result to count yet
        "total_patients": patients_count,
        "pathology_distribution": pathologies,
        "urgency_distribution": urgency_distribution,
        "approval_stats": approval_stats
    }

