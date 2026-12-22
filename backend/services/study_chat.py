"""Chat about a stored CT or MRI study (experimental, not validated).

Mirrors the X-ray chat (backend/services/xray_chat.py) and shares its model (DRAFTER.vlm), its remote-server
consent and its translation: the model answers in English, Russian gets a text-only translation afterwards, and
the Uzbek interface shows the English answer (MedGemma 1.5's Uzbek once reversed a finding). There is no
independent check for CT or MRI yet, so no `check` event is sent. Nothing is stored.

Only pixels and the questions reach the model: no patient field, no study id, no series description.
"""
import json
import logging
import uuid
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from backend.config import UPLOAD_DIR
from backend.services.draft_service import DRAFTER, ROOT, read_yaml
from backend.services.xray_chat import DIRECT_ANSWER
from cxr.vlm.chat import translation_messages
from cxr.vlm.infer import load_template
from cxr.vlm.volume_chat import (
    find_cutoff,
    request_sha256,
    shown_slices,
    volume_chat_messages,
    volume_images,
    volume_yes_no_messages,
)
from cxr.volume import Series, load_config

logger = logging.getLogger("chest_xray_backend")
MODALITIES = ("CT", "MR")


class StudyFilesMissing(LookupError):
    """The study's row exists but its stored volume is gone or unreadable."""


def find_study(db, patient_id: str, study_id: str):
    """The patient's Study row (Part B, backend/database/models.py), or None, also for another patient's study.

    Until Part B is merged there is no Study table, so every study is "not found".
    """
    try:
        from backend.database.models import Study
    except ImportError:
        return None
    return db.query(Study).filter(Study.study_id == study_id, Study.patient_id == patient_id).first()


def read_series(study) -> Series:
    """A Study row + UPLOAD_DIR/studies/<folder>/volume.npy -> Series. Raises StudyFilesMissing.

    The volume is memory-mapped: a CT is int16 on disk and only the slices the model sees are read and windowed.
    MR is read whole as float32, because its display stretch uses percentiles over the whole series.
    """
    root = (Path(UPLOAD_DIR) / "studies").resolve()
    folder = (root / (study.folder or study.study_id)).resolve()
    if root not in folder.parents or study.modality not in MODALITIES:
        raise StudyFilesMissing("Study files not found")
    try:
        vol = np.load(folder / "volume.npy", mmap_mode="r", allow_pickle=False)
        spacing = tuple(float(s) for s in study.spacing)
    except (OSError, ValueError, TypeError) as e:
        raise StudyFilesMissing("Study files not found") from e
    if vol.ndim != 3 or vol.shape[0] < 1 or len(spacing) != 3:
        raise StudyFilesMissing("Study files not found")
    return Series(uid=uuid.uuid4().hex, modality=study.modality, description=study.description or "",
                  body_part=study.body_part or "", source="stored", spacing=spacing,
                  pixels=vol if study.modality == "CT" else np.asarray(vol, np.float32))


def load_study_series(db, patient_id: str, study_id: str) -> Series | None:
    """The one place the chat reads a stored study: None when it is not this patient's (or does not exist)."""
    study = find_study(db, patient_id, study_id)
    return None if study is None else read_series(study)


class StudyChat:
    def __init__(self, drafter) -> None:
        self.drafter = drafter  # owns the model, shared with the X-ray chat and the draft page
        self.volume_cfg = load_config()
        self.cfg = self.volume_cfg["chat"]
        xray = read_yaml("chat.yaml")  # same languages and thinking markers as the X-ray chat
        self.languages, self.answer_languages = xray["languages"], xray["answer_languages"]
        self.thinking = xray["thinking_markers"]
        self.prompts = {"CT": load_template(self.cfg["prompt_ct"], drafter.prompt_dir),
                        "MR": load_template(self.cfg["prompt_mr"], drafter.prompt_dir)}
        self.questions = {q["id"]: q for q in self.cfg["questions"]}

    def enabled(self) -> bool:
        return bool(self.volume_cfg["enabled"])

    def status(self) -> dict:
        s = self.drafter.status()
        return {"notice": self.volume_cfg["notice"], "available": s["vlm_available"], "reason": s["vlm_reason"],
                "remote": s["remote"], "languages": self.answer_languages, "max_slices": self.cfg["max_slices"],
                "question_groups": self.cfg["question_groups"], "questions": self.cfg["questions"]}

    def ask(self, series: Series, history: list[dict], lang: str) -> Iterator[dict]:
        """Validate now (ValueError -> 400), then return the events of the answer."""
        modality = series.modality
        if modality not in self.prompts:
            raise ValueError("Only CT and MR studies can be discussed")
        asked = [self.questions.get(turn.get("question_id")) for turn in history]
        for turn, q in zip(history, asked, strict=True):
            if turn.get("question_id") and (q is None or q["modality"] != modality):
                raise ValueError("unknown ready-made question")
        # The doctor reads these in their own language; the model gets the English text.
        history = [{**turn, "text": q["text"]["en"]} if q else turn for turn, q in zip(history, asked, strict=True)]
        prompt, intro, n = self.prompts[modality], self.cfg["intro"][modality], self.cfg["max_slices"]
        images = volume_images(series, n, self.volume_cfg)
        messages = volume_chat_messages(history, images, prompt, intro, self.cfg["max_turns"])
        yes_no = None
        if asked[-1] and asked[-1].get("finding"):
            yes_no = (asked[-1]["finding"], asked[-1]["text"]["en"])
        return self._events(messages, series, images, yes_no, lang)

    def _events(self, messages: list[dict], series: Series, images, yes_no, lang: str) -> Iterator[dict]:
        try:
            pieces = []
            for piece in self._stream(messages):
                pieces.append(piece)
                yield {"type": "text", "text": piece}
            answer = "".join(pieces).strip()
            if not answer:
                raise RuntimeError("the model returned an empty answer")
            # 0-based, as in GET /api/studies/{id}/slices/{i}; the model's captions are these + 1.
            yield {"type": "slices", "indices": shown_slices(series, self.cfg["max_slices"]),
                   "total": series.n_slices}
            if yes_no and (tuned := self._yes_no(series.modality, *yes_no, images, answer)):
                yield {"type": "yes_no", **tuned}
            if lang != "en" and lang in self.answer_languages:
                for piece in self._stream(translation_messages(answer, self.languages[lang])):
                    yield {"type": "translation", "text": piece}
            yield {"type": "done"}
        except Exception as e:  # noqa: BLE001 -- the response has started, so the page must be told in the stream
            logger.warning("Study chat failed: %s", type(e).__name__)  # no question or answer text in the log
            yield {"type": "error", "message": str(e) or type(e).__name__}

    def _stream(self, messages: list[dict]) -> Iterator[str]:
        return self.drafter.vlm.stream(messages, self.cfg["max_new_tokens"], self.thinking)

    def _cutoff(self, modality: str, finding: str, question: str) -> dict | None:
        path = ROOT / self.cfg["yes_cutoffs"]
        if not path.exists():
            return None
        return find_cutoff(json.loads(path.read_text()), modality=modality, model=self.drafter.vlm.info()["model"],
                           request_hash=request_sha256(self.prompts[modality], self.cfg["intro"][modality]),
                           max_slices=self.cfg["max_slices"], finding=finding, question=question)

    def _yes_no(self, modality: str, finding: str, question: str, images, answer: str) -> dict | None:
        """P(yes) against its cut-off. None when it cannot be measured: the written answer must survive that."""
        try:
            row = self._cutoff(modality, finding, question)
            if row is None:
                return None
            # The same slices, one question, no conversation: the request the cut-off was fitted on.
            p = self.drafter.vlm.yes_probability(
                volume_yes_no_messages(question, images, self.prompts[modality], self.cfg["intro"][modality]),
                self.cfg["yes_words"], self.cfg["no_words"])
            direct = DIRECT_ANSWER.match(answer)
            return {"finding": finding, "p_yes": p, "cutoff": row["cutoff"], "says": "yes" if p >= row["cutoff"] else "no",
                    "sensitivity": row["sensitivity"], "specificity": row["specificity"], "n": row["n"],
                    "answer_says": direct[1].lower() if direct else None}
        except Exception as e:  # noqa: BLE001
            logger.warning("Study tuned yes/no failed: %s", type(e).__name__)
            return None


STUDY_CHAT = StudyChat(DRAFTER)
