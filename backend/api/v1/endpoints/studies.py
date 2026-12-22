"""CT and MRI studies (experimental, not validated): upload, list, slice images, delete.

Every route needs a login. All but /api/studies/status answer 404 while `enabled` is false in configs/volume.yaml.
Slice indices are 0-based everywhere (index 0, the feet end, is shown to the doctor as "slice 1").
"""
import logging
import traceback
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlalchemy.orm import Session
from starlette.requests import ClientDisconnect

from backend.core.security import get_current_user
from backend.database.connection import get_db
from backend.database.models import Study
from backend.services import study_service
from backend.services.study_upload import UploadRefused, receive_upload

logger = logging.getLogger("chest_xray_backend")

router = APIRouter(dependencies=[Depends(get_current_user)])

NOT_FOUND = "Tekshiruv topilmadi"


def require_enabled() -> None:
    if not study_service.enabled():
        raise HTTPException(status_code=404, detail="CT/MRT bo'limi yoqilmagan.")


GATED = [Depends(require_enabled)]


class StudyForm(BaseModel):
    """The form fields of POST /api/studies: the same patient fields as /api/upload, plus the NIfTI modality."""
    first_name: Optional[str] = Field(None, max_length=100)
    last_name: Optional[str] = Field(None, max_length=100)
    age: Optional[int] = Field(None, ge=0, le=130)
    gender: Optional[str] = Field(None, max_length=50)
    existing_patient_id: Optional[str] = Field(None, max_length=50)
    modality: Optional[Literal["CT", "MR"]] = None  # only used for NIfTI, which does not record it

    @field_validator("modality", mode="before")
    @classmethod
    def _modality(cls, v):
        v = str(v).strip().upper() if v is not None else None
        return "MR" if v == "MRI" else v


def _form(fields: dict[str, str]) -> StudyForm:
    # Empty fields count as not sent, as FastAPI's Form() treats them
    data = {k: v for k, v in fields.items() if k in StudyForm.model_fields and v.strip()}
    try:
        return StudyForm.model_validate(data)
    except ValidationError as e:  # reported like any other bad form: "Noto'g'ri ma'lumot. age: ..."
        raise RequestValidationError(
            [{**err, "loc": ("body", *err["loc"])} for err in e.errors(include_url=False, include_input=False)]
        ) from None


def _study_or_404(db: Session, study_id: str) -> Study:
    try:
        return study_service.get_study(db, study_id)
    except study_service.StudyNotFound:
        raise HTTPException(status_code=404, detail=NOT_FOUND) from None


_UPLOAD_DOC = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object",
    "required": ["files"],
    "properties": {
        "files": {"type": "array", "items": {"type": "string", "format": "binary"},
                  "description": "DICOM slices (any name), .zip, .nii or .nii.gz"},
        "first_name": {"type": "string"}, "last_name": {"type": "string"},
        "age": {"type": "integer"}, "gender": {"type": "string"},
        "existing_patient_id": {"type": "string"},
        "modality": {"type": "string", "enum": ["CT", "MR"], "description": "for NIfTI only"},
    },
}}}}}


@router.get("/api/studies/status")
async def studies_status():
    """Whether CT/MRI is switched on, and the upload limits for the page."""
    return study_service.status()


@router.get("/api/studies", dependencies=GATED)
async def list_studies(db: Session = Depends(get_db)):
    """Every study, newest first, with the patient fields the archive shows (as /api/scans does for X-rays)."""
    return [study_service.study_to_dict(s, with_patient=True) for s in study_service.all_studies(db)]


@router.post("/api/studies", dependencies=GATED, openapi_extra=_UPLOAD_DOC)
async def upload_study(request: Request, db: Session = Depends(get_db)):
    """Upload one CT or MRI study (many DICOM files, a folder, a zip or a NIfTI) for a new or existing patient.

    The body is read as a stream, not through File(): see backend/services/study_upload.py.
    """
    cfg = study_service.CFG
    limits, s = cfg["limits"], cfg["studies"]
    tmp = await run_in_threadpool(study_service.new_upload_dir)
    try:
        try:
            received = await receive_upload(
                request.headers, request.stream(), tmp,
                max_files=limits["max_files"], max_bytes=int(limits["max_upload_mb"] * 2**20),
                max_fields=s["max_form_fields"], max_field_bytes=s["max_field_bytes"],
                suffixes=(".zip", *cfg["nifti"]["extensions"]),
            )
        except UploadRefused as e:
            raise HTTPException(status_code=e.status_code, detail=str(e)) from None
        except ClientDisconnect:  # nothing is loaded or saved from a cut-off upload
            raise HTTPException(status_code=400, detail="Yuklash uzildi.") from None
        if not received.files:
            raise HTTPException(status_code=400, detail="Yuklangan fayl bo'sh.")
        form = _form(received.fields)

        try:
            # Loading and saving a volume takes seconds: off the event loop, like the X-ray analysis
            return await run_in_threadpool(study_service.create_study, db, received.files, **form.model_dump())
        except ValueError as e:  # VolumeError and patient problems: the message is meant for the user
            raise HTTPException(status_code=400, detail=str(e)) from None
        except Exception as e:
            # Type and code lines only: an exception text from a DICOM reader could quote a tag value
            logger.error(f"Study upload failed: {type(e).__name__}\n{''.join(traceback.format_tb(e.__traceback__))}")
            raise HTTPException(status_code=500, detail="Tekshiruvni yuklashda xatolik yuz berdi.") from None
    finally:
        await run_in_threadpool(study_service.remove_tree, tmp)


@router.get("/api/patients/{patient_id}/studies", dependencies=GATED)
async def list_patient_studies(patient_id: str, db: Session = Depends(get_db)):
    studies = study_service.patient_studies(db, patient_id)
    if studies is None:
        raise HTTPException(status_code=404, detail="Bemor topilmadi")
    return [study_service.study_to_dict(s) for s in studies]


@router.get("/api/studies/{study_id}", dependencies=GATED)
async def get_study(study_id: str, db: Session = Depends(get_db)):
    return study_service.study_to_dict(_study_or_404(db, study_id))


@router.get("/api/studies/{study_id}/slices/{i}", dependencies=GATED, response_class=Response,
            responses={200: {"content": {"image/png": {}}}})
def get_slice(
    study_id: str,
    i: int,
    preset: Optional[str] = Query(None, max_length=32, description="a name from the study's `presets`; default first"),
    size: Optional[int] = Query(None, ge=16, le=study_service.CFG["studies"]["max_slice_size"],
                                description="longer side in pixels; default the slice's own size"),
    db: Session = Depends(get_db),
):
    """Slice i, 0-based (0 = feet end), as a PNG. A plain function: FastAPI runs it in a worker thread."""
    study = _study_or_404(db, study_id)
    name = preset or study.presets[0]
    if name not in study.presets:
        raise HTTPException(status_code=400, detail=f"Noma'lum ko'rinish. Mavjudlari: {', '.join(study.presets)}.")
    try:
        png = study_service.slice_png(study, i, name, size)
    except IndexError:
        raise HTTPException(status_code=404, detail=f"Kesim topilmadi: 0 dan {study.n_slices - 1} gacha.") from None
    except study_service.StudyNotFound:
        raise HTTPException(status_code=404, detail="Tekshiruv fayllari topilmadi.") from None
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/api/studies/{study_id}", dependencies=GATED)
def delete_study(study_id: str, db: Session = Depends(get_db)):
    """Delete the study and, once that is committed, its files."""
    study = _study_or_404(db, study_id)
    db.delete(study)
    db.commit()
    return {"study_id": study_id, "deleted": True}
