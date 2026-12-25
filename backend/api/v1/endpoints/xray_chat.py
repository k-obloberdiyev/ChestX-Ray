"""Questions about a stored X-ray. The reply is one JSON object per line, in this order:
text..., check, yes_no (if any), translation... (if any), done. An `error` line can replace the rest at any point."""
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.core.security import get_current_user
from backend.database.connection import get_db
from backend.repositories.patient_repository import PatientRepository
from backend.schemas.xray_chat import XrayChatRequest, XrayChatStatus
from backend.services.draft_service import require_remote_consent
from backend.services.scan_images import read_scan_image
from backend.services.xray_chat import CHAT
from cxr.vlm.serving import closing_stream

logger = logging.getLogger("chest_xray_backend")

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.get("/api/xray-chat/status", response_model=XrayChatStatus, summary="Can the model answer about X-rays?")
def xray_chat_status():  # plain def: it may wait for the model server
    return CHAT.status()


@router.post("/api/xray-chat", summary="Ask about a stored X-ray")
def xray_chat(req: XrayChatRequest, db: Session = Depends(get_db)):
    patient = PatientRepository.get_by_id(db, req.patient_id)
    scans = patient.scans if patient else []  # newest first
    i = next((i for i, s in enumerate(scans) if s.scan_id == req.scan_id), None)
    if i is None:
        raise HTTPException(status_code=404, detail="Scan not found")
    logger.info(f"access chat scan={scans[i].scan_id} patient={patient.id}")  # the address does not name them
    if CHAT.drafter.vlm is None:
        raise HTTPException(status_code=503, detail=CHAT.drafter.vlm_reason)
    require_remote_consent(req.remote_ok)
    if req.compare and i + 1 >= len(scans):
        raise HTTPException(status_code=400, detail="This patient has no earlier X-ray to compare with")
    images = [read_scan_image(s.original_image) for s in scans[i:i + 1 + req.compare]]
    if None in images:
        raise HTTPException(status_code=404, detail="X-ray file not found")

    events = CHAT.ask(images[0], images[1] if req.compare else None, [t.model_dump() for t in req.history], req.lang)
    lines = (json.dumps(e, ensure_ascii=False) + "\n" for e in events)
    return StreamingResponse(closing_stream(lines, events), media_type="application/x-ndjson")
