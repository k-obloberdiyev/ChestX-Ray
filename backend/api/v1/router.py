from fastapi import APIRouter
from backend.api.v1.endpoints.inference import router as inference_router
from backend.api.v1.endpoints.patients import router as patients_router
from backend.api.v1.endpoints.assistant import router as assistant_router
from backend.api.v1.endpoints.auth import router as auth_router
from backend.api.v1.endpoints.draft import router as draft_router
from backend.api.v1.endpoints.xray_chat import router as xray_chat_router
from backend.api.v1.endpoints.study_chat import router as study_chat_router
from backend.api.v1.endpoints.studies import router as studies_router
from backend.api.v1.endpoints.study_findings import router as study_findings_router

api_router = APIRouter()

# Mount all endpoint routers preserving their exact defined API paths
api_router.include_router(inference_router)
api_router.include_router(patients_router)
api_router.include_router(assistant_router)
api_router.include_router(auth_router)
api_router.include_router(draft_router)
api_router.include_router(xray_chat_router)
api_router.include_router(study_chat_router)
api_router.include_router(studies_router)  # CT/MRI, experimental; 404 unless configs/volume.yaml enables it
api_router.include_router(study_findings_router)  # CT/MRI detector candidates, experimental
