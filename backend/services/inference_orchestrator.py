import os
import uuid
import datetime
import io
import logging
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session

from backend.config import (
    UPLOAD_DIR, FINDING_THRESHOLD, HIGH_THRESHOLD, CRITICAL_THRESHOLD, HIGH_RISK_FINDINGS
)
from backend.config.translations import PATHOLOGY_PLAIN_UZ, get_pathology_uz, get_pathology_en
from backend.core.ml.inference_engine import run_inference
from backend.core.ml.cam_generator import generate_gradcam
from backend.database.models import Patient, Scan, User
from backend.repositories.patient_repository import PatientRepository
from backend.repositories.scan_repository import ScanRepository
from backend.services.mappers import patient_to_dict
from backend.utils import validate_and_load_image, check_plausible_xray

logger = logging.getLogger("chest_xray_backend")

os.makedirs(UPLOAD_DIR, exist_ok=True)

SCAN_TIME_FORMAT = "%d.%m.%Y, %H:%M"


def plain_summary(disease_eng: str) -> tuple[str, str]:
    """The page's summary and the printed report's explanation, without model names, scores or English terms."""
    check = "Bu tashxis emas: shifokor tasdiqlashi shart."
    if disease_eng == "Norma":
        return f"AI rentgen tasvirida patologiya belgisini topmadi. {check}", f"Yaqqol patologiya belgisi topilmadi. {check}"
    name, plain = get_pathology_uz(disease_eng), PATHOLOGY_PLAIN_UZ[disease_eng]
    return (f"AI rentgen tasvirida quyidagi belgini topdi: {name} ({plain}). {check}",
            f"Oddiy so'z bilan: {plain}. {check}")


class InferenceOrchestrator:
    """
    Service Orchestrator that manages the pipeline for chest X-ray uploads:
    image validation -> inference -> primary diagnosis resolution -> urgency analysis -> Grad-CAM overlay -> DB persistence.
    """

    @staticmethod
    def get_urgency_info(disease_eng: str, score: float) -> Dict[str, Any]:
        """
        AI review priority for the reading worklist. This is a triage suggestion for the physician,
        not a clinical urgency decision; every result requires physician confirmation.
        """
        if disease_eng == "Norma" or score < FINDING_THRESHOLD:
            return {
                "urgency_code": "NORMAL",
                "urgency_badge": "AI belgisi yo'q",
                "urgency_color": "success",
                "urgency_title": "AI: patologiya belgisi aniqlanmadi",
                "action_required": "Model ishonch chegarasidan yuqori patologiya aniqlamadi. Shifokor rentgenogrammani ko'rib tasdiqlashi shart."
            }

        if score >= CRITICAL_THRESHOLD or (disease_eng in HIGH_RISK_FINDINGS and score >= HIGH_THRESHOLD):
            return {
                "urgency_code": "CRITICAL",
                "urgency_badge": "Eng yuqori ustuvorlik 🚨",
                "urgency_color": "error",
                "urgency_title": "🚨 AI: eng yuqori ustuvorlikdagi ko'rik tavsiya etiladi",
                "action_required": "🚨 AI natijasi tasdiqlanmagan. Rentgenogrammani shifokor imkon qadar tezroq ko'rib chiqishi tavsiya etiladi."
            }
        elif score >= HIGH_THRESHOLD:
            return {
                "urgency_code": "HIGH",
                "urgency_badge": "Yuqori ustuvorlik ⚠️",
                "urgency_color": "amber",
                "urgency_title": "⚠️ AI: ustuvor ko'rik tavsiya etiladi",
                "action_required": "⚠️ AI natijasi tasdiqlanmagan. Shifokor ko'rigi navbatda ustuvor bo'lishi tavsiya etiladi."
            }
        else:
            return {
                "urgency_code": "MODERATE",
                "urgency_badge": "O'rta ustuvorlik ⚡",
                "urgency_color": "yellow",
                "urgency_title": "⚡ AI: odatiy navbatda ko'rik",
                "action_required": "⚡ AI natijasi tasdiqlanmagan. Rentgenogramma odatiy navbatda shifokor tomonidan ko'rib chiqilsin."
            }

    @classmethod
    def process_xray(
        cls,
        db: Session,
        image_bytes: bytes,
        first_name: Optional[str] = None,
        last_name: Optional[str] = None,
        age: Optional[int] = None,
        gender: Optional[str] = None,
        existing_patient_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process uploaded chest X-ray bytes, run ML and Grad-CAM, match or register a patient,
        save a scan record, and return the serialized patient object.
        """
        # 1. Resolve an explicitly chosen existing patient before doing any work
        patient = None
        if existing_patient_id:
            patient = PatientRepository.get_by_id(db, existing_patient_id)
            if not patient:
                raise ValueError(f"Bemor topilmadi: {existing_patient_id}")
        elif age is None or not (gender or "").strip():
            raise ValueError("Yangi bemorning yoshi va jinsini kiriting.")  # never guess them

        # 2. Validate Image, reject obvious non-radiographs, and generate web-compatible PNG bytes
        try:
            img_np, pil_img = validate_and_load_image(image_bytes)
            check_plausible_xray(img_np)
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            web_png_bytes = buf.getvalue()
        except ValueError as ve:
            raise ValueError(str(ve)) from ve

        file_id = str(uuid.uuid4())
        image_filename = f"{file_id}.png"
        image_dest_path = os.path.join(UPLOAD_DIR, image_filename)

        # 3. Core ML Model Inference
        try:
            inference_result = run_inference(image_bytes)
            raw_predictions = inference_result["predictions"]
        except Exception as e:
            logger.error(f"Inference error in orchestrator: {e}", exc_info=True)
            raise RuntimeError("Model tahlilida xatolik yuz berdi.") from e

        # Saved only now: a failed analysis must not leave an X-ray that belongs to no patient
        with open(image_dest_path, "wb") as buffer:
            buffer.write(web_png_bytes)

        # 4. Resolve Primary Diagnosis
        pathology_preds = [p for p in raw_predictions if p["disease"] != "Norma"]
        top_pathology = max(pathology_preds, key=lambda p: p["score"]) if pathology_preds else None

        if top_pathology and top_pathology["score"] >= FINDING_THRESHOLD:
            top_pred = top_pathology
            top_disease_eng = top_pred["disease"]
            top_disease_uz = top_pred.get("disease_uz", get_pathology_uz(top_disease_eng))
            top_score = top_pred["score"]
        else:
            top_pred = next((p for p in raw_predictions if p["disease"] == "Norma"), raw_predictions[0])
            top_disease_eng = "Norma"
            top_disease_uz = "Norma"  # The UI and seed data identify normal scans by exactly "Norma"
            top_score = top_pred["score"]

        prob_percentage = round(float(top_score) * 100, 1)

        # 5. Resolve Urgency Level
        urgency_info = cls.get_urgency_info(top_disease_eng, top_score)

        # 6. Generate Grad-CAM visualization overlay
        heatmap_filename = f"{file_id}_heatmap.png"
        heatmap_dest_path = os.path.join(UPLOAD_DIR, heatmap_filename)
        gradcam_target_disease = top_disease_eng if top_disease_eng != "Norma" else (top_pathology["disease"] if top_pathology else "Pneumonia")
        try:
            gradcam_bytes, _ = generate_gradcam(image_bytes, disease=gradcam_target_disease)
            with open(heatmap_dest_path, "wb") as h_buffer:
                h_buffer.write(gradcam_bytes)
        except Exception as e:
            logger.error(f"Grad-CAM generation error in orchestrator: {e}", exc_info=True)
            with open(heatmap_dest_path, "wb") as h_buffer:
                h_buffer.write(web_png_bytes)  # plain PNG of the X-ray (raw upload may be DICOM/PDF)

        # 7. Compile Narrative Findings & Recommendations
        summary_text, simple_text = plain_summary(top_disease_eng)
        if top_disease_eng == "Norma":
            precautions = [
                "Yakuniy xulosa uchun shifokor ko'rigini kuting.",
                "Sog'lom turmush tarziga rioya qiling.",
            ]
        else:
            precautions = [
                urgency_info['action_required'],
                "Shifokor-pulmonolog ko'rigiga murojaat qiling.",
                "Qo'shimcha tekshiruvlar zarurligini shifokor belgilaydi.",
                "Nafas olish holatini va tana haroratini kuzatib boring."
            ]

        technical_text = f"DenseNet-121 (res224-all) model orqali 18 ta patologiya va Norma baholandi. Shoshilinchlik darajasi: {urgency_info['urgency_code']}. Raw score'lar: " + ", ".join([f"{p.get('disease_uz', p['disease'])}: {p['score']:.3f}" for p in raw_predictions[:6]])

        findings = {
            "summary": summary_text,
            "simple_lang": simple_text,
            "precautions": precautions,
            "technical": technical_text
        }

        # 8. Resolve or Register Patient Identity in SQLite DB
        f_name = (first_name or "").strip()
        l_name = (last_name or "").strip()
        full_name = f"{l_name} {f_name}".strip() or "Yangi Bemor"

        # A scan is only added to an existing patient when the doctor picked that patient explicitly.
        # Matching by name would merge different people who share a name.
        if patient:
            patient.diagnosis = top_disease_uz
            patient.probability = prob_percentage
            patient.status = "Ko'rik kutilmoqda"
            if f_name and not patient.first_name:
                patient.first_name = f_name
            if l_name and not patient.last_name:
                patient.last_name = l_name
        else:
            pid = PatientRepository.new_unique_id(db)
            patient = Patient(
                id=pid,
                first_name=f_name,
                last_name=l_name,
                name=full_name,
                age=age,
                gender=gender.strip(),
                medical_status="Nazoratda",
                created_at=datetime.datetime.now().strftime("%Y-%m-%d"),
                status="Ko'rik kutilmoqda",
                diagnosis=top_disease_uz,
                probability=prob_percentage
            )
            PatientRepository.add(db, patient)
            db.flush()

        # 9. Register Scan Record
        timestamp_str = datetime.datetime.now().strftime(SCAN_TIME_FORMAT)
        scan_id = f"SCAN-{uuid.uuid4().hex[:6].upper()}"

        new_scan = Scan(
            scan_id=scan_id,
            patient_id=patient.id,
            timestamp=timestamp_str,
            diagnosis=top_disease_uz,
            diagnosis_eng=top_disease_eng,
            probability=prob_percentage,
            urgency=urgency_info,
            original_image=f"/uploads/{image_filename}",
            heatmap_image=f"/uploads/{heatmap_filename}",
            status="Ko'rik kutilmoqda",
            raw_scores=raw_predictions,
            findings=findings
        )
        ScanRepository.add(db, new_scan)
        db.commit()
        db.refresh(patient)
        return patient_to_dict(patient)
