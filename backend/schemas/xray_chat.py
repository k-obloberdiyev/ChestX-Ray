from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class XrayChatStatus(BaseModel):
    notice: str
    available: bool
    reason: Optional[str] = Field(None, description="Why the model is unavailable, if it is")
    remote: bool = Field(..., description="True when X-rays are sent to another machine: the UI must ask first")
    check_available: bool
    check_reason: Optional[str] = None
    languages: List[str] = Field(..., description="Languages the answer can be shown in")


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(..., min_length=1, max_length=4000)


class XrayChatRequest(BaseModel):
    patient_id: str
    scan_id: str
    history: List[ChatTurn] = Field(..., min_length=1, max_length=100, description="Oldest first, ends on a question")
    lang: str = "en"
    compare: bool = Field(False, description="Also show the model the patient's previous X-ray")
    remote_ok: bool = Field(False, description="The doctor accepted that X-rays go to a remote GPU")
