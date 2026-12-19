from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class QuestionGroup(BaseModel):
    id: str
    name: Dict[str, str] = Field(..., description="Language code -> text")


class Question(BaseModel):
    id: str
    group: str
    text: Dict[str, str] = Field(..., description="Language code -> text")


class XrayChatStatus(BaseModel):
    notice: str
    available: bool
    reason: Optional[str] = Field(None, description="Why the model is unavailable, if it is")
    remote: bool = Field(..., description="True when X-rays are sent to another machine: the UI must ask first")
    check_available: bool
    check_reason: Optional[str] = None
    languages: List[str] = Field(..., description="Languages the answer can be shown in")
    question_groups: List[QuestionGroup] = Field(..., description="Ready-made questions, in display order")
    questions: List[Question]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(..., min_length=1, max_length=4000)
    question_id: Optional[str] = Field(None, description="A ready-made question: the model gets its English text")


class XrayChatRequest(BaseModel):
    patient_id: str
    scan_id: str
    history: List[ChatTurn] = Field(..., min_length=1, max_length=100, description="Oldest first, ends on a question")
    lang: str = "en"
    compare: bool = Field(False, description="Also show the model the patient's previous X-ray")
    remote_ok: bool = Field(False, description="The doctor accepted that X-rays go to a remote GPU")
