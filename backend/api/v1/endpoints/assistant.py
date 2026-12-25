from typing import Annotated, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from backend.core.rag.rag_engine import query_rag_assistant
from backend.core.security import get_current_user
from backend.services.draft_service import read_yaml

SETTINGS = read_yaml("app.yaml")["protocol_assistant"]


def require_enabled() -> None:
    if not SETTINGS["enabled"]:
        raise HTTPException(status_code=404, detail="Bayonnoma yordamchisi o'chirilgan: matnlar shifokor tekshiruvidan o'tmagan.")


router = APIRouter(dependencies=[Depends(get_current_user), Depends(require_enabled)])


class ChatRequest(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    diagnosis: Optional[str] = Field("Norma", max_length=200)
    patient_id: Optional[str] = None
    lang: Optional[str] = "uz"


@router.post("/api/chat")
def chat_assistant(req: ChatRequest):
    # Plain `def`: FastAPI runs it in a worker thread, so a slow/offline LLM server can't block other requests
    """
    Local Offline RAG Medical Q&A Assistant.
    Retrieves official SSV medical protocols & grounds advice locally for 100% data privacy.
    """
    pid = req.patient_id or "UNKNOWN"
    diag = req.diagnosis or "Norma"
    msg = req.message or ""
    language = req.lang or "uz"

    rag_result = query_rag_assistant(
        patient_id=pid,
        diagnosis=diag,
        user_message=msg,
        lang=language
    )

    return {
        "message": rag_result["message"],
        "is_rag_grounded": rag_result["is_rag_grounded"],
        "citations": rag_result["citations"]
    }
