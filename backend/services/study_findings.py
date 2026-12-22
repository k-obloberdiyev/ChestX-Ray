"""Specialist finders for CT/MRI studies (experimental): a small detector runs after an upload, in the background.

Contract: docs/ACCURACY_PLAN.md ("Findings"). Stored as UPLOAD_DIR/studies/<study_id>/findings.json, inside the study
folder, so deleting the study (or its patient) deletes its findings with it.

    get_findings(study) -> {"status": "pending" | "done" | "unavailable" | "error",
                            "model": str, "notice": str, "items": [{"kind", "slice", "slices", "center",
                                                                    "size_mm", "score"}]}

- `unavailable`: no finder for the modality, `findings.enabled` is false, or the package or weights are missing.
- A study without findings.json and no run in progress (uploaded before this feature, or the app restarted mid-run)
  is queued when it is first asked for.
- At most `findings.max_concurrent_runs` detector runs at once; the upload, slice and chat requests never wait.
- An error is stored too (so a scan that breaks the detector is not retried forever) and logs only its type.
"""
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from backend.services import study_service
from cxr.volume import Series, nodules, tumour

logger = logging.getLogger("chest_xray_backend")

FINDINGS_FILE = "findings.json"
FORMAT_VERSION = 1

# One finder per modality: Series -> contract items.
FINDERS: dict[str, Callable[[Series], list[dict]]] = {"CT": nodules.find, "MR": tumour.find}
# Optional cheap checks run before a finder is queued: a reason it cannot run here (no package, no weights), or None.
# A finder is also `unavailable` if it raises ImportError, FileNotFoundError or TumourUnavailable (an MRI series that
# is not FLAIR): never "nothing found".
CHECKS: dict[str, Callable[[], str | None]] = {"CT": nodules.missing, "MR": tumour.missing}

_lock = threading.Lock()
_active: set[str] = set()  # study ids queued or running in this process
_slots = threading.BoundedSemaphore(max(1, int((study_service.CFG.get("findings") or {}).get("max_concurrent_runs", 1))))


def _cfg() -> dict:
    return study_service.CFG.get("findings") or {}


def _model_name(modality: str) -> str:
    return str((_cfg().get(modality) or {}).get("model", ""))


def _result(status: str, modality: str, items: list | None = None, model: str | None = None) -> dict:
    return {"status": status, "model": model if model is not None else _model_name(modality),
            "notice": str(_cfg().get("notice", "")), "items": list(items or [])}


def _reason_unavailable(modality: str) -> str | None:
    if not _cfg().get("enabled"):
        return "switched off"
    if modality not in FINDERS:
        return f"no finder for {modality}"
    check = CHECKS.get(modality)
    return check() if check else None


def _path(folder: str) -> Path:
    return study_service._study_folder(folder) / FINDINGS_FILE


def _read(folder: str) -> dict | None:
    try:
        return json.loads(_path(folder).read_text())
    except (FileNotFoundError, study_service.StudyNotFound):
        return None
    except (ValueError, OSError):  # a damaged file is treated as never written: the study is run again
        return None


def _write(folder: str, data: dict) -> bool:
    """Write findings.json atomically into an existing study folder. False when the study is gone (deleted while
    the detector ran): the folder is never re-created."""
    try:
        target = _path(folder)
    except study_service.StudyNotFound:
        return False
    if not (target.parent / study_service.META_FILE).is_file():
        return False
    try:
        fd, tmp = tempfile.mkstemp(prefix=".findings-", suffix=".json", dir=target.parent)
    except FileNotFoundError:
        return False
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, target)  # readers see the old file or the whole new one, never half of it
        return True
    except FileNotFoundError:
        return False
    finally:
        Path(tmp).unlink(missing_ok=True)


def _run(study_id: str, folder: str, modality: str) -> None:
    """The background job: wait for a slot, run the finder, store the result. Never raises."""
    try:
        with _slots:
            t0 = time.monotonic()
            model = _model_name(modality)
            try:
                series = study_service.open_series(SimpleNamespace(study_id=study_id, folder=folder))
                items = [dict(i) for i in FINDERS[modality](series)]
                data = {"status": "done", "items": items}
            except study_service.StudyNotFound:
                return  # deleted before its turn
            except (ImportError, FileNotFoundError, tumour.TumourUnavailable) as e:
                logger.warning(f"Finder unavailable for study {study_id}: {type(e).__name__}")
                data = {"status": "unavailable", "items": []}
            except Exception as e:  # type only: a message could quote values read from the scan
                logger.error(f"Finder failed for study {study_id}: {type(e).__name__}")
                data = {"status": "error", "items": []}
            data |= {"format_version": FORMAT_VERSION, "model": model,
                     "seconds": round(time.monotonic() - t0, 1)}
            if _write(folder, data):
                logger.info(f"Findings for study {study_id}: {data['status']}, {len(data['items'])} item(s), "
                            f"{data['seconds']} s")
    except Exception as e:  # the thread must never die loudly
        logger.error(f"Finder job failed for study {study_id}: {type(e).__name__}")
    finally:
        with _lock:
            _active.discard(study_id)


def start(study) -> bool:
    """Queue the finder for a study in a background thread (after an upload). True when queued. Never raises: the
    upload has already succeeded and must not fail because of an optional check."""
    try:
        study_id, folder, modality = study.study_id, study.folder, study.modality
        if _reason_unavailable(modality) is not None:
            return False
        with _lock:
            if study_id in _active:
                return True
            _active.add(study_id)
        threading.Thread(target=_run, args=(study_id, folder, modality), name=f"finder-{study_id[:8]}",
                         daemon=True).start()
        return True
    except Exception as e:
        logger.error(f"Could not start the finder: {type(e).__name__}")
        with _lock:
            _active.discard(getattr(study, "study_id", ""))
        return False


def get_findings(study) -> dict:
    """The study's findings in the contract shape (see the module docstring). Cheap: reads a small file at most."""
    modality = study.modality
    reason = _reason_unavailable(modality)
    if reason is not None:
        return _result("unavailable", modality)
    stored = _read(study.folder)
    if stored is not None and stored.get("status") in ("done", "error", "unavailable"):
        return _result(stored["status"], modality, stored.get("items"), stored.get("model"))
    with _lock:
        running = study.study_id in _active
    if not running:
        start(study)
    return _result("pending", modality)


def wait_idle(timeout: float = 30.0) -> bool:
    """Block until no finder is queued or running (tests and scripts). True when idle."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        with _lock:
            if not _active:
                return True
        time.sleep(0.02)
    return False
