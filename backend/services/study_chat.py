"""Chat about a stored CT or MRI study (experimental, not validated).

Mirrors the X-ray chat (backend/services/xray_chat.py) and shares its model (DRAFTER.vlm), its remote-server
consent and its translation: the model answers in English, Russian gets a text-only translation afterwards, and
the Uzbek interface shows the English answer (MedGemma 1.5's Uzbek once reversed a finding). No `check` event is
sent for CT or MRI. When a detector has finished (backend/services/study_findings.py), the slices it flagged are
shown to the model first and the intro names them, saying the detector can be wrong; the tuned yes/no still gets the
request its cut-off was fitted on, without them, so it stays a reading of its own. Nothing is stored.

Only pixels and the questions reach the model: no patient field, no study id, no series description.
"""
import json
import logging
import time
import uuid
from collections.abc import Generator, Iterator
from pathlib import Path

import numpy as np

from backend.config import UPLOAD_DIR
from backend.services.draft_service import DRAFTER, ROOT, read_yaml
from backend.services.xray_chat import DIRECT_ANSWER
from cxr.vlm.chat import answer_events, is_untested_language, match_questions, stop_repeats, translate
from cxr.vlm.infer import load_template
from cxr.vlm.volume_chat import (
    captioned_slices,
    find_cutoff,
    focus_line,
    request_sha256,
    shown_slices,
    volume_chat_messages,
    volume_images,
    volume_yes_no_messages,
)
from cxr.volume import Series, load_config
from cxr.volume.regions import slice_rule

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


def study_findings(study) -> dict | None:
    """The detector's findings for this study (Part N's get_findings), or None when that module is not there yet or
    fails: the chat then works as before, without focus slices."""
    try:
        from backend.services.study_findings import get_findings
    except ImportError:
        return None
    try:
        found = get_findings(study)
        end = time.monotonic() + STUDY_CHAT.cfg["wait_for_marks"].get(study.modality, 0)
        while found.get("status") == "pending" and time.monotonic() < end:
            time.sleep(0.5)
            found = get_findings(study)
        return found
    except Exception as e:  # noqa: BLE001 -- a broken detector must not take the chat down with it
        logger.warning("Study findings unreadable for the chat: %s", type(e).__name__)
        return None


def flagged_items(findings: dict | None, n_slices: int) -> list[tuple[int, tuple[int, int]]]:
    """[(centre slice, (first, last))], most confident first, from findings whose status is "done"; 0-based.
    Items that are broken or outside the scan are skipped: only what the detector reported, never a guess."""
    if not isinstance(findings, dict) or findings.get("status") != "done":
        return []
    items = []
    for item in findings.get("items") or []:
        try:
            centre = int(item["slice"])
            first, last = (int(v) for v in (item.get("slices") or (centre, centre)))
            score = float(item.get("score") or 0.0)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if 0 <= centre < n_slices:
            items.append((score, centre, (max(0, min(first, centre)), min(n_slices - 1, max(last, centre)))))
    items.sort(key=lambda it: -it[0])
    return [(centre, span) for _, centre, span in items]


class StudyChat:
    def __init__(self, drafter) -> None:
        self.drafter = drafter  # owns the model, shared with the X-ray chat and the draft page
        self.volume_cfg = load_config()
        self.cfg = self.volume_cfg["chat"]
        xray = read_yaml("chat.yaml")  # same languages and thinking markers as the X-ray chat
        self.languages, self.answer_languages = xray["languages"], xray["answer_languages"]
        self.thinking, self.translation = xray["thinking_markers"], xray["translation"]
        self.prompts = {"CT": load_template(self.cfg["prompt_ct"], drafter.prompt_dir),
                        "MR": load_template(self.cfg["prompt_mr"], drafter.prompt_dir)}
        self.untested_language = xray["untested_language"]
        self.questions = {q["id"]: q for q in self.cfg["questions"]}  # used by scripts/app_gpu_check.py

    def enabled(self) -> bool:
        return bool(self.volume_cfg["enabled"])

    def status(self) -> dict:
        s = self.drafter.status()
        return {"notice": self.volume_cfg["notice"], "available": s["vlm_available"], "reason": s["vlm_reason"],
                "remote": s["remote"], "languages": self.answer_languages, "max_slices": self.cfg["max_slices"],
                "question_groups": self.cfg["question_groups"], "questions": self.cfg["questions"]}

    def ask(self, series: Series, history: list[dict], lang: str, findings: dict | None = None) -> Iterator[dict]:
        """Validate now (ValueError -> 400), then return the events of the answer. `findings`: get_findings' dict."""
        modality = series.modality
        if modality not in self.prompts:
            raise ValueError("Only CT and MR studies can be discussed")
        known = [q for q in (*self.cfg["questions"], *self.cfg["fixed_answers"]) if q.get("modality", modality) == modality]
        asked = match_questions(history, known)
        if asked[-1] and asked[-1].get("reply"):
            return self._fixed_answer(asked[-1]["reply"].get(lang) or asked[-1]["reply"]["en"])
        # The model never sees an earlier fixed answer: it did not write it. Its question goes too.
        ours = {i for i, q in enumerate(asked) if q and q.get("reply")}
        ours |= {i + 1 for i in ours if history[i + 1]["role"] == "assistant"}
        history, asked = ([x for i, x in enumerate(xs) if i not in ours] for xs in (history, asked))
        untested = not asked[-1] and is_untested_language(history[-1]["text"], self.untested_language)
        # The doctor reads these in their own language; the model gets the English text.
        history = [{**turn, "text": q["text"]["en"]} if q else turn for turn, q in zip(history, asked, strict=True)]
        short = self.cfg["typed_answer"] if not asked[-1] else (
            self.cfg["short_answers"].get(asked[-1]["id"])
            or (asked[-1].get("finding") and self.cfg["short_answer"].get(modality)))
        if short and short.get("text"):
            history[-1] = {**history[-1], "text": f"{history[-1]['text']}\n{short['text']}"}
        prompt, intro, n = self.prompts[modality], self.cfg["intro"][modality], self.cfg["max_slices"]
        flagged = flagged_items(findings, series.n_slices)
        indices = shown_slices(series, n, [centre for centre, _ in flagged], self.volume_cfg)
        # Name only the flagged slices the model is actually shown, so it is never asked to check one it cannot see.
        line = focus_line(self.cfg["focus_line"], [span for centre, span in flagged if centre in indices])
        images = captioned_slices(series, indices, self.volume_cfg)
        messages = volume_chat_messages(history, images, prompt, f"{intro.strip()}\n{line}" if line else intro,
                                        self.cfg["max_turns"])
        yes_no = None
        if asked[-1] and asked[-1].get("finding"):
            yes_no = (asked[-1]["finding"], asked[-1]["text"]["en"])

        def fitted_images():  # the tuned yes/no's slices: region spread, no detector focus (as it was fitted)
            return volume_images(series, n, self.volume_cfg) if flagged else images

        checked = findings if yes_no and yes_no[0] == self.cfg["detector_checks"].get(modality) else None
        return self._events(messages, series, indices, fitted_images, yes_no, checked, flagged, lang, untested,
                            short["sentences"] if short else None)

    @staticmethod
    def _fixed_answer(text: str) -> Iterator[dict]:
        yield {"type": "fixed"}
        yield {"type": "text", "text": text}
        yield {"type": "done"}

    def _events(self, messages: list[dict], series: Series, indices: list[int], fitted_images, yes_no,
                checked: dict | None, flagged: list, lang: str, untested: bool = False,
                sentences: int | None = None) -> Iterator[dict]:
        try:
            if untested:
                yield {"type": "untested_language"}  # first: the reader sees the warning before the answer
            pieces = []
            yield from answer_events(self._stream(messages, messages[-1]["content"][-1]["text"], sentences), pieces)
            answer = "".join(pieces).strip()
            if not answer:
                raise RuntimeError("the model returned an empty answer")
            # 0-based, as in GET /api/studies/{id}/slices/{i}; the model's captions are these + 1.
            yield {"type": "slices", "indices": indices, "total": series.n_slices}
            if checked and checked.get("status") == "done":  # a detector that did not run says nothing, not "nothing found"
                direct = DIRECT_ANSWER.match(answer)
                yield {"type": "detector", "slices": [centre for centre, _ in flagged],
                       "answer_says": direct[1].lower() if direct else None}
            if yes_no and (tuned := self._yes_no(series.modality, *yes_no, fitted_images, answer)):
                yield {"type": "yes_no", **tuned}
            if lang != "en" and lang in self.answer_languages:
                for piece in translate(self._stream, answer, self.languages[lang], self.translation[lang]):
                    yield {"type": "translation", "text": piece}
            yield {"type": "done"}
        except Exception as e:  # noqa: BLE001 -- the response has started, so the page must be told in the stream
            logger.warning("Study chat failed: %s", type(e).__name__)  # no question or answer text in the log
            yield {"type": "error", "message": str(e) or type(e).__name__}

    def _stream(self, messages: list[dict], asked: str = "", sentences: int | None = None) -> Generator[str, None, bool]:
        return stop_repeats(self.drafter.vlm.stream(messages, self.cfg["max_new_tokens"], self.thinking), asked,
                            sentences, self.cfg["max_same_verdict"])

    def _cutoff(self, modality: str, finding: str, question: str) -> dict | None:
        path = ROOT / self.cfg["yes_cutoffs"]
        if not path.exists():
            return None
        return find_cutoff(json.loads(path.read_text()), modality=modality, model=self.drafter.vlm.info()["model"],
                           request_hash=request_sha256(self.prompts[modality], self.cfg["intro"][modality],
                                                       slice_rule(self.volume_cfg)),
                           max_slices=self.cfg["max_slices"], finding=finding, question=question)

    def _yes_no(self, modality: str, finding: str, question: str, fitted_images, answer: str) -> dict | None:
        """P(yes) against its cut-off. None when it cannot be measured: the written answer must survive that."""
        try:
            row = self._cutoff(modality, finding, question)
            if row is None:
                return None
            # The same slices, one question, no conversation: the request the cut-off was fitted on.
            p = self.drafter.vlm.yes_probability(
                volume_yes_no_messages(question, fitted_images(), self.prompts[modality], self.cfg["intro"][modality]),
                self.cfg["yes_words"], self.cfg["no_words"])
            direct = DIRECT_ANSWER.match(answer)
            return {"finding": finding, "p_yes": p, "cutoff": row["cutoff"], "says": "yes" if p >= row["cutoff"] else "no",
                    "sensitivity": row["sensitivity"], "specificity": row["specificity"], "n": row["n"],
                    "answer_says": direct[1].lower() if direct else None}
        except Exception as e:  # noqa: BLE001
            logger.warning("Study tuned yes/no failed: %s", type(e).__name__)
            return None


STUDY_CHAT = StudyChat(DRAFTER)
