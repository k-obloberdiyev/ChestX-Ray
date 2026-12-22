"""Questions about a stored CT or MRI study (experimental, not validated). The reply is one JSON object per line,
in this order: text..., slices ({indices, total}: the 0-based slices the model saw), yes_no (if a fitted cut-off
matches), translation... (if any), done. An `error` line can replace the rest at any point."""
import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.core.security import get_current_user
from backend.database.connection import get_db
from backend.schemas.study_chat import StudyChatRequest, StudyChatStatus
from backend.services.draft_service import require_remote_consent
from backend.services.study_chat import STUDY_CHAT, StudyFilesMissing, load_study_series
from cxr.vlm.serving import closing_stream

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
    try:
        series = load_study_series(db, req.patient_id, req.study_id)
    except StudyFilesMissing as e:
        raise HTTPException(status_code=404, detail=str(e)) from None
    if series is None:
        raise HTTPException(status_code=404, detail="Study not found")
    if STUDY_CHAT.drafter.vlm is None:
        raise HTTPException(status_code=503, detail=STUDY_CHAT.drafter.vlm_reason)
    require_remote_consent(req.remote_ok, "CT/MRI slices")

    events = STUDY_CHAT.ask(series, [t.model_dump() for t in req.history], req.lang)
    lines = (json.dumps(e, ensure_ascii=False) + "\n" for e in events)
    return StreamingResponse(closing_stream(lines, events), media_type="application/x-ndjson")
