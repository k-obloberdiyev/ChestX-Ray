from typing import Literal

from pydantic import BaseModel, Field

from backend.schemas.xray_chat import ChatTurn


class StudyQuestionGroup(BaseModel):
    id: str
    name: dict[str, str] = Field(..., description="Language code -> text")


class StudyQuestion(BaseModel):
    id: str
    modality: Literal["CT", "MR"]
    group: str
    text: dict[str, str] = Field(..., description="Language code -> text")


class StudyChatStatus(BaseModel):
    notice: str
    available: bool
    reason: str | None = Field(None, description="Why the model is unavailable, if it is")
    remote: bool = Field(..., description="True when slices are sent to another machine: the UI must ask first")
    languages: list[str] = Field(..., description="Languages the answer can be shown in")
    max_slices: int = Field(..., description="At most this many slices of a study are shown to the model")
    question_groups: list[StudyQuestionGroup] = Field(..., description="Ready-made questions, in display order")
    questions: list[StudyQuestion]


class StudyChatRequest(BaseModel):
    patient_id: str
    study_id: str
    history: list[ChatTurn] = Field(..., min_length=1, max_length=100, description="Oldest first, ends on a question")
    lang: str = "en"
    remote_ok: bool = Field(False, description="The doctor accepted that the slices go to a remote GPU")
