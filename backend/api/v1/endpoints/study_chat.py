"""Questions about a stored CT or MRI study (experimental, not validated). The reply is one JSON object per line,
in this order: text..., slices ({indices, total}: the 0-based slices the model saw), yes_no (if a fitted cut-off
matches), translation... (if any), done. An `error` line can replace the rest at any point."""
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.core.security import get_current_user
from backend.database.connection import get_db
from backend.schemas.study_chat import StudyChatRequest, StudyChatStatus
from backend.services.draft_service import require_remote_consent
from backend.services.study_chat import STUDY_CHAT, StudyFilesMissing, find_study, read_series, study_findings
from cxr.vlm.serving import closing_stream

logger = logging.getLogger("chest_xray_backend")

router = APIRouter(dependencies=[Depends(get_current_user)])


def _require_enabled() -> None:
    if not STUDY_CHAT.enabled():
        raise HTTPException(status_code=404, detail="Not found")


@router.get("/api/study-chat/status", response_model=StudyChatStatus, summary="Can the model answer about CT/MRI?")
def study_chat_status():  # plain def: it may wait for the model server
    _require_enabled()
    return STUDY_CHAT.status()


@router.post("/api/study-chat", summary="Ask about a stored CT or MRI study")
def study_chat(req: StudyChatRequest, db: Session = Depends(get_db)):
    _require_enabled()
    study = find_study(db, req.patient_id, req.study_id)  # a database row only: cheap
    if study is None:
        raise HTTPException(status_code=404, detail="Study not found")
    logger.info(f"access chat study={req.study_id} patient={req.patient_id}")  # the address does not name them
    # Both before the volume is read: with the model off, a request must not page in a 1 GB MR volume for nothing.
    if STUDY_CHAT.drafter.vlm is None:
        raise HTTPException(status_code=503, detail=STUDY_CHAT.drafter.vlm_reason)
    require_remote_consent(req.remote_ok, "CT/MRI slices")
    try:
        series = read_series(study)
    except StudyFilesMissing as e:
        raise HTTPException(status_code=404, detail=str(e)) from None

    events = STUDY_CHAT.ask(series, [t.model_dump() for t in req.history], req.lang, study_findings(study))
    lines = (json.dumps(e, ensure_ascii=False) + "\n" for e in events)
    return StreamingResponse(closing_stream(lines, events), media_type="application/x-ndjson")
