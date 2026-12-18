"""Draft report endpoints: current (+ optional prior) X-ray in, draft Findings/Impression,
boxes, classifier scores and consistency flags out. Nothing is stored."""
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.config import MAX_IMAGE_SIZE_BYTES
from backend.core.security import get_current_user
from backend.schemas.draft import DraftResponse, DraftStatus
from backend.services.draft_service import DRAFTER, require_remote_consent

router = APIRouter(dependencies=[Depends(get_current_user)])


async def _read(file: Optional[UploadFile]) -> Optional[bytes]:
    if file is None or not file.filename:
        return None
    data = await file.read()
    if len(data) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="File size exceeds maximum limit.")
    return data or None


@router.get("/api/draft/status", response_model=DraftStatus, summary="Is the draft report model available?")
def draft_status():  # plain def: it may wait for the model server
    return DRAFTER.status()


@router.post("/api/draft", response_model=DraftResponse, summary="Draft a report for a chest X-ray")
async def draft_report(
    file: UploadFile = File(..., description="Current frontal chest X-ray"),
    prior: Optional[UploadFile] = File(None, description="Prior frontal X-ray of the same patient"),
    indication: Optional[str] = Form(None),
    prior_report: Optional[str] = Form(None),
    remote_ok: bool = Form(False),
):
    require_remote_consent(remote_ok)
    current = await _read(file)
    if current is None:
        raise HTTPException(status_code=400, detail="Missing uploaded image file.")
    return await run_in_threadpool(DRAFTER.draft, current, await _read(prior), indication, prior_report)
