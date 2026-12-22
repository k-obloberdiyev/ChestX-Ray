"""Detector candidates for a CT/MRI study (experimental): GET /api/studies/{study_id}/findings.

Login required; 404 while CT/MRI is switched off or for an unknown study. The answer is the findings contract of
docs/ACCURACY_PLAN.md: the page polls it while the status is "pending".
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.api.v1.endpoints.studies import GATED, _study_or_404
from backend.core.security import get_current_user
from backend.database.connection import get_db
from backend.services import study_findings

router = APIRouter(dependencies=[Depends(get_current_user)])


@router.get("/api/studies/{study_id}/findings", dependencies=GATED)
def get_study_findings(study_id: str, db: Session = Depends(get_db)):
    """A plain function (run in a worker thread): it may read findings.json or queue the detector."""
    return study_findings.get_findings(_study_or_404(db, study_id))
