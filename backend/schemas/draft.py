from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class DraftStatus(BaseModel):
    notice: str = Field(..., description="Fixed 'draft, not for clinical use' text the UI must show")
    vlm_available: bool
    vlm_reason: Optional[str] = Field(None, description="Why the report model is unavailable, if it is")
    remote: bool = Field(..., description="True when X-rays are sent to another machine: the UI must ask first")
    adapter: Optional[str] = Field(None, description="Fine-tuned LoRA adapter in use, if any")
    flags_available: bool
    flags_reason: Optional[str] = None


class DraftBox(BaseModel):
    label: str
    box_2d: List[float] = Field(..., description="[y0, x0, y1, x1] scaled to 0-1000")


class DraftReport(BaseModel):
    findings: str
    impression: str
    boxes: List[DraftBox]


class ConsistencyFlag(BaseModel):
    label: str
    kind: str = Field(..., description="classifier_only | report_only")
    score: float
    threshold: float
    reason: str


class ClassifierResult(BaseModel):
    raw: Dict[str, float] = Field(..., description="All classifier pathologies (for the Grad-CAM selector)")
    scores: Dict[str, float] = Field(..., description="Scores on the labels shared with the report check")
    thresholds: Dict[str, float]


class DraftResponse(DraftStatus):
    report: Optional[DraftReport] = Field(None, description="Null when the report model is unavailable")
    flags: Optional[List[ConsistencyFlag]] = Field(None, description="Null when flags are unavailable")
    classifier: ClassifierResult
