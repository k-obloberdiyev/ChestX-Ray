"""Who may see which patient: a doctor only the patients they registered, an administrator all of them.

The rule is added to every ORM read of a patient, X-ray or study, so an endpoint cannot forget it: someone else's
patient is simply not found (404). get_current_user() puts the logged-in user in `session.info`.
"""
from sqlalchemy import event, select
from sqlalchemy.orm import Session, with_loader_criteria

from backend.database.models import Patient, Scan, Study, User


def set_viewer(db: Session, user: User) -> None:
    db.info["user_id"] = user.id
    db.info["only_owner"] = None if user.role == "Admin" else user.id


@event.listens_for(Session, "do_orm_execute")
def _only_own_patients(state) -> None:
    owner = state.session.info.get("only_owner")
    if owner is None or not state.is_select or state.is_column_load or state.is_relationship_load:
        return
    if state.execution_options.get("every_owner"):  # only to check that a new patient ID is free
        return
    own_ids = select(Patient.id).where(Patient.owner_id == owner)
    state.statement = state.statement.options(
        with_loader_criteria(Patient, Patient.owner_id == owner),
        with_loader_criteria(Scan, Scan.patient_id.in_(own_ids)),
        with_loader_criteria(Study, Study.patient_id.in_(own_ids)),
    )
