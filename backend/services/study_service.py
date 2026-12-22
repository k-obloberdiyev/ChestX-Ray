"""CT and MRI studies (experimental, not validated): storage, loading for the viewer, and clean-up.

A study is the one series `pick_series` chooses from an upload. It is stored as
    UPLOAD_DIR/studies/<study_id>/volume.npy   (z, y, x): int16 Hounsfield units for CT, float16 for MR
    UPLOAD_DIR/studies/<study_id>/meta.json    the Series' descriptive fields, no patient field
and a `Study` row. The raw upload (DICOM files carry the patient's name, ID and birth date in their tags) only
ever exists in a temp folder that is deleted on every path, success or error.

Other parts use `get_study`, `open_series` (a cached Series for the viewer and the study chat) and `study_to_dict`.
"""
import datetime
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
from sqlalchemy import event
from sqlalchemy.orm import Session

from backend.config import UPLOAD_DIR
from backend.database.models import Patient, Study
from backend.repositories.patient_repository import PatientRepository
from cxr.volume import Series, load_config, load_study, pick_series, presets_for, render_slice

logger = logging.getLogger("chest_xray_backend")

CFG = load_config()  # configs/volume.yaml; tests change values in this dict (the switch, the limits)
STUDIES_DIR = Path(UPLOAD_DIR) / "studies"
INCOMING_DIR = STUDIES_DIR / ".incoming"  # raw uploads and half-written studies; never served
VOLUME_FILE, META_FILE = "volume.npy", "meta.json"
FORMAT_VERSION = 1


class StudyNotFound(LookupError):
    """No such study, or its files are gone."""


def enabled() -> bool:
    return bool(CFG.get("enabled"))


def status() -> dict:
    s, lim = CFG["studies"], CFG["limits"]
    return {"enabled": enabled(), "notice": CFG["notice"], "max_upload_mb": lim["max_upload_mb"],
            "max_files": lim["max_files"], "accepted": list(s["accepted"])}


def study_to_dict(study: Study, with_patient: bool = False) -> dict:
    """The study JSON of the API. `with_patient` adds the patient fields the archive shows, as a scan has them."""
    created = study.created_at
    if created is not None and created.tzinfo is None:
        created = created.replace(tzinfo=datetime.timezone.utc)  # SQLite returns the stored UTC time without a zone
    out = {
        "study_id": study.study_id,
        "patient_id": study.patient_id,
        "modality": study.modality,
        "body_part": study.body_part or "",
        "description": study.description or "",
        "n_slices": study.n_slices,
        "spacing": list(study.spacing),
        "presets": list(study.presets),
        "created_at": created.isoformat() if created else None,
        "notice": CFG["notice"],
    }
    if with_patient:
        p = study.patient
        out |= {"patient_name": p.name if p else "", "patient_age": p.age if p else 0,
                "patient_gender": p.gender if p else "", "patient_phone": (p.phone or "") if p else ""}
    return out


def get_study(db: Session, study_id: str) -> Study:
    study = db.query(Study).filter(Study.study_id == study_id).first()
    if study is None:
        raise StudyNotFound(study_id)
    return study


def all_studies(db: Session) -> list[Study]:
    """Every study, newest first, for the archive."""
    return db.query(Study).order_by(Study.id.desc()).all()


def patient_studies(db: Session, patient_id: str) -> Optional[list[Study]]:
    """A patient's studies, newest first. None if there is no such patient."""
    patient = PatientRepository.get_by_id(db, patient_id)
    return None if patient is None else list(patient.studies)


# --- upload ---------------------------------------------------------------------------------------------------------

def new_upload_dir() -> Path:
    """An empty private folder for one upload. The caller deletes it with `remove_tree`."""
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    _remove_stale_uploads()
    return Path(tempfile.mkdtemp(prefix="upload-", dir=INCOMING_DIR))


def remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _remove_stale_uploads() -> None:
    """Delete what a crash left halfway. Age-based, so another worker's upload in progress is left alone."""
    cutoff = time.time() - CFG["studies"]["stale_upload_hours"] * 3600
    for entry in INCOMING_DIR.iterdir():
        try:
            if entry.stat().st_mtime < cutoff:
                remove_tree(entry)
        except FileNotFoundError:
            pass


def check_patient(db: Session, existing_patient_id: Optional[str], age: Optional[int],
                  gender: Optional[str]) -> Optional[Patient]:
    """The chosen existing patient, or None for a new one. Checked before any loading, like the X-ray upload."""
    if existing_patient_id:
        patient = PatientRepository.get_by_id(db, existing_patient_id)
        if not patient:
            raise ValueError(f"Bemor topilmadi: {existing_patient_id}")
        return patient
    if age is None or not (gender or "").strip():
        raise ValueError("Yangi bemorning yoshi va jinsini kiriting.")  # never guess them
    return None


# Loading holds every slice and a float32 copy of the volume: a cap on parallel loads keeps two big uploads at
# once from running the machine out of memory. Further uploads wait for a free slot.
_load_slots = threading.BoundedSemaphore(CFG["studies"]["max_concurrent_loads"])


def create_study(db: Session, paths: list[Path], *, modality: Optional[str] = None,
                 first_name: Optional[str] = None, last_name: Optional[str] = None, age: Optional[int] = None,
                 gender: Optional[str] = None, existing_patient_id: Optional[str] = None) -> dict:
    """Load the uploaded files, store the chosen series and record it for a new or existing patient.

    Raises ValueError (VolumeError included) with a message for the user. Runs in a worker thread.
    """
    patient = check_patient(db, existing_patient_id, age, gender)
    with _load_slots:
        found = load_study(paths, modality=modality, cfg=CFG)
        series = pick_series(found)
        del found  # the other series of the upload, if any, are not kept
        study_id = series.uid  # a fresh random hex id (never the DICOM SeriesInstanceUID)
        _save(series, study_id)

    try:
        if patient is None:
            patient = _new_patient(db, first_name, last_name, age, gender)
        else:  # fill in a name the doctor typed for a patient who had none, as the X-ray upload does
            if (first_name or "").strip() and not patient.first_name:
                patient.first_name = first_name.strip()
            if (last_name or "").strip() and not patient.last_name:
                patient.last_name = last_name.strip()
        study = Study(study_id=study_id, patient_id=patient.id, modality=series.modality, body_part=series.body_part,
                      description=series.description, n_slices=series.n_slices, spacing=list(series.spacing),
                      presets=presets_for(series, CFG), folder=study_id, status="ready")
        db.add(study)
        db.commit()
    except Exception:
        db.rollback()
        remove_tree(STUDIES_DIR / study_id)
        raise
    db.refresh(study)
    logger.info(f"Stored study {study_id}: {series.modality}, {series.n_slices} slices")
    from backend.services import study_findings  # here, not at the top: study_findings imports this module
    study_findings.start(study)  # the detector runs in a background thread and never raises
    return study_to_dict(study)


def _new_patient(db: Session, first_name, last_name, age, gender) -> Patient:
    f_name, l_name = (first_name or "").strip(), (last_name or "").strip()
    patient = Patient(
        id=PatientRepository.new_unique_id(db),
        first_name=f_name,
        last_name=l_name,
        name=f"{l_name} {f_name}".strip() or "Yangi Bemor",
        age=age,
        gender=gender.strip(),
        medical_status="Nazoratda",
        created_at=datetime.datetime.now().strftime("%Y-%m-%d"),
        status="Kutilmoqda",  # a study has no AI result to review yet
        diagnosis="Tahlil kutilmoqda",
        probability=0.0,
    )
    PatientRepository.add(db, patient)
    db.flush()
    return patient


def _storage_pixels(series: Series) -> np.ndarray:
    if series.modality == "CT":
        # Hounsfield units are whole numbers (air -1000, bone up to ~3000, metal clipped by the scanner well inside
        # int16), so int16 stores them exactly at half the size of float32.
        hu = np.nan_to_num(series.pixels, nan=-1024.0, posinf=32767.0, neginf=-32768.0)
        return np.clip(np.rint(hu), -32768, 32767).astype(np.int16)
    px = np.nan_to_num(series.pixels, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.abs(px).max()) if px.size else 0.0
    # MR has no absolute units and is only shown after a per-series stretch, so dividing the whole series by a power
    # of two changes nothing on screen. It keeps a rare very bright file inside float16's range (+-65504).
    if peak > 60000:
        px = px / 2.0 ** np.ceil(np.log2(peak / 60000))
    return px.astype(np.float16)


def _save(series: Series, study_id: str) -> None:
    """Write volume + meta into a temp folder, then rename it into place: a study folder is always complete."""
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="save-", dir=INCOMING_DIR))
    try:
        pixels = _storage_pixels(series)
        np.save(tmp / VOLUME_FILE, pixels, allow_pickle=False)
        meta = {  # the Series' descriptive fields only: nothing that names or dates the patient
            "format_version": FORMAT_VERSION,
            "modality": series.modality,
            "body_part": series.body_part,
            "description": series.description,
            "spacing": list(series.spacing),
            "orientation": series.orientation,
            "source": series.source,
            "n_slices": series.n_slices,
            "shape": list(pixels.shape),
            "dtype": str(pixels.dtype),
        }
        (tmp / META_FILE).write_text(json.dumps(meta, indent=2))
        os.replace(tmp, STUDIES_DIR / study_id)
    except Exception:
        remove_tree(tmp)
        raise


# --- viewing --------------------------------------------------------------------------------------------------------

class _SeriesCache:
    """The last few opened studies, least recently used dropped first. The viewer asks for one slice at a time and
    preloads neighbours, so re-reading meta.json and re-opening the volume per slice would be wasted work."""

    def __init__(self):
        self._items: OrderedDict[str, Series] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, study: Study) -> Series:
        with self._lock:
            if study.study_id in self._items:
                self._items.move_to_end(study.study_id)
                return self._items[study.study_id]
            series = _read_series(study)
            self._items[study.study_id] = series
            while len(self._items) > max(1, CFG["studies"]["cache_size"]):
                self._items.popitem(last=False)
            return series

    def drop(self, study_id: str) -> None:
        with self._lock:
            self._items.pop(study_id, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_cache = _SeriesCache()


def _study_folder(folder: str) -> Path:
    path = (STUDIES_DIR / folder).resolve()
    if path.parent != STUDIES_DIR.resolve() or folder.startswith("."):  # the folder name comes from our database
        raise StudyNotFound(folder)
    return path


def _read_series(study: Study) -> Series:
    folder = _study_folder(study.folder)
    try:
        meta = json.loads((folder / META_FILE).read_text())
        # Memory-mapped: opening costs nothing and the operating system reads only the slices that are shown
        pixels = np.load(folder / VOLUME_FILE, mmap_mode="r", allow_pickle=False)
    except FileNotFoundError:
        raise StudyNotFound(study.study_id) from None
    return Series(uid=study.study_id, modality=meta["modality"], description=meta["description"],
                  body_part=meta["body_part"], pixels=pixels, spacing=tuple(meta["spacing"]), source=meta["source"],
                  orientation=meta["orientation"])


def open_series(study: Study) -> Series:
    """The study's volume as a Series (pixels memory-mapped: int16 HU for CT, float16 for MR; index it, never
    write to it). Raises StudyNotFound if its files are gone."""
    return _cache.get(study)


def slice_png(study: Study, i: int, preset_name: str, size: Optional[int] = None) -> bytes:
    """Slice i in a display preset as PNG bytes. IndexError for a slice outside the study, ValueError for an
    unknown preset."""
    if not 0 <= i < study.n_slices:
        raise IndexError(i)
    img = render_slice(open_series(study), i, preset_name, size=size, cfg=CFG)
    buf = BytesIO()
    img.save(buf, format="PNG", compress_level=CFG["studies"]["png_compress_level"])
    return buf.getvalue()


# --- deleting -------------------------------------------------------------------------------------------------------
# A study's folder is removed only once the delete is committed, so a rolled-back delete never loses the volume.
# This covers DELETE /api/studies/<id> and a deleted patient (the relationship cascades to their studies).

_PENDING_KEY = "avicenna_deleted_studies"


@event.listens_for(Session, "after_flush")
def _note_deleted_studies(session: Session, _flush_context) -> None:
    gone = [(s.study_id, s.folder) for s in session.deleted if isinstance(s, Study)]
    if gone:
        session.info.setdefault(_PENDING_KEY, []).extend(gone)


@event.listens_for(Session, "after_commit")
def _remove_deleted_studies(session: Session) -> None:
    for study_id, folder in session.info.pop(_PENDING_KEY, []):
        _cache.drop(study_id)
        try:
            remove_tree(_study_folder(folder))
        except StudyNotFound:
            pass
        logger.info(f"Removed study files {study_id}")


@event.listens_for(Session, "after_rollback")
def _forget_deleted_studies(session: Session) -> None:
    session.info.pop(_PENDING_KEY, None)
