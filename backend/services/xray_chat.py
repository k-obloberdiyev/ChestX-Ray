"""Chat about a stored X-ray: the model looks at the image and answers, the classifier checks the answer.

The model answers in English, because CheXbert (which reads the answer for the check) knows only English.
The check is sent before the tuned yes/no and the translation, so a warning never waits for the model. Nothing is stored.

Some ready-made questions also get a tuned yes/no. MedGemma ranks X-rays well on findings where it always
writes "yes": its P(yes) is informative, but 0.5 is the wrong cut-off. So P(yes) is compared with a cut-off
fitted on public X-rays, and only if the model, the prompt and the question are the ones it was fitted for.
"""
import hashlib
import json
import logging
import re
from collections.abc import Generator, Iterator

from backend.core.ml.model_manager import get_model
from backend.services.draft_service import DRAFTER, ROOT, read_yaml
from backend.utils import check_plausible_xray, validate_and_load_image
from cxr.classifier import predict, to_gray_uint8
from cxr.hybrid import answer_mentions, check_answer, map_scores
from cxr.vlm.chat import (
    answer_events,
    build_chat_messages,
    is_untested_language,
    match_questions,
    stop_repeats,
    translate,
    yes_no_messages,
)
from cxr.vlm.infer import load_template

logger = logging.getLogger("chest_xray_backend")
# An answer that opens with a plain "Yes," or "No." ("No effusion is seen" is left to CheXbert).
DIRECT_ANSWER = re.compile(r"^\W*(yes|no)\W*?(?:[,.;:\n]|$)", re.IGNORECASE)


class XrayChat:
    def __init__(self, drafter) -> None:
        self.drafter = drafter  # owns the models: the draft page and the chat share them
        self.cfg = read_yaml("chat.yaml")
        self.terms = read_yaml("hybrid.yaml")["answer_terms"]
        self.prompt = load_template(self.cfg["prompt"], drafter.prompt_dir)
        self.prompt_hash = hashlib.sha256(self.prompt.strip().encode()).hexdigest()
        self.questions = {q["id"]: q for q in self.cfg["questions"]}  # used by scripts/app_gpu_check.py

    def status(self) -> dict:
        s = self.drafter.status()
        return {"notice": s["notice"], "available": s["vlm_available"], "reason": s["vlm_reason"],
                "remote": s["remote"], "check_available": s["flags_available"], "check_reason": s["flags_reason"],
                "languages": self.cfg["answer_languages"],
                "question_groups": self.cfg["question_groups"], "questions": self.cfg["questions"]}

    def ask(self, image: bytes, prior: bytes | None, history: list[dict], lang: str) -> Iterator[dict]:
        """Validate now (ValueError -> 400), then return the events of the answer."""
        asked = match_questions(history, self.cfg["questions"])
        untested = not asked[-1] and is_untested_language(history[-1]["text"], self.cfg["untested_language"])
        # The doctor reads these in their own language; the model was evaluated in English.
        history = [{**turn, "text": q["text"]["en"]} if q else turn for turn, q in zip(history, asked, strict=True)]
        finding = asked[-1].get("finding") if asked[-1] else None
        img_np, img = validate_and_load_image(image)
        check_plausible_xray(img_np)
        if prior is None:
            images = [("Chest X-ray:", img)]
        else:
            prior_np, prior_img = validate_and_load_image(prior)
            check_plausible_xray(prior_np)
            images = [("Previous chest X-ray:", prior_img), ("Current chest X-ray:", img)]
        messages = build_chat_messages(history, images, self.prompt, self.cfg["max_turns"])
        kind = "typed" if not asked[-1] else "overview" if asked[-1]["group"] == "overview" else "other"
        return self._events(messages, img, to_gray_uint8(img_np), finding, lang, untested, self.cfg["max_sentences"][kind])

    def _events(self, messages: list[dict], img, gray, finding: str | None, lang: str,
                untested: bool = False, sentences: int | None = None) -> Iterator[dict]:
        try:
            if untested:
                yield {"type": "untested_language"}  # first: the reader sees the warning before the answer
            pieces = []
            yield from answer_events(self._stream(messages, messages[-1]["content"][-1]["text"], sentences), pieces)
            answer = "".join(pieces).strip()
            if not answer:
                raise RuntimeError("the model returned an empty answer")
            mentions = None if self.drafter.labeler is None else answer_mentions(self.drafter.labeler, answer, self.terms)
            yield {"type": "check", **self._check(mentions, gray)}
            if finding and (tuned := self._yes_no(finding, img, answer, mentions or {})):
                yield {"type": "yes_no", **tuned}
            if lang != "en" and lang in self.cfg["answer_languages"]:
                for piece in translate(self._stream, answer, self.cfg["languages"][lang], self.cfg["translation"][lang]):
                    yield {"type": "translation", "text": piece}
            yield {"type": "done"}
        except Exception as e:  # noqa: BLE001 -- the response has started, so the page must be told in the stream
            logger.warning("X-ray chat failed: %s", type(e).__name__)  # no question or answer text in the log
            yield {"type": "error", "message": str(e) or type(e).__name__}

    def _stream(self, messages: list[dict], asked: str = "", sentences: int | None = None) -> Generator[str, None, bool]:
        return stop_repeats(self.drafter.vlm.stream(messages, self.cfg["max_new_tokens"], self.cfg["thinking_markers"]), asked,
                            sentences)

    def _cutoff(self, finding: str, question: str) -> dict | None:
        """The cut-off fitted for exactly this model, prompt and question, or None."""
        path = ROOT / self.cfg["yes_cutoffs"]
        if not path.exists():
            return None
        fitted = json.loads(path.read_text())
        row = fitted["findings"].get(finding)
        if row is None or row["question"] != question or fitted["system_prompt_sha256"] != self.prompt_hash:
            return None
        return row if fitted["model"] == self.drafter.vlm.info()["model"] else None

    def _yes_no(self, finding: str, img, answer: str, mentions: dict[str, str]) -> dict | None:
        """P(yes) against its cut-off. None when it cannot be measured: the written answer must survive that."""
        try:
            ev = self.cfg["eval"]
            question = ev["findings"][finding]["question"]
            row = self._cutoff(finding, question)
            if row is None:
                return None
            # The X-ray on screen alone, also in "compare" mode: that is what the cut-off was fitted on.
            p = self.drafter.vlm.yes_probability(yes_no_messages(question, img, self.prompt),
                                                 ev["yes_words"], ev["no_words"])
            direct = DIRECT_ANSWER.match(answer)
            return {"finding": finding, "p_yes": p, "cutoff": row["cutoff"], "says": "yes" if p >= row["cutoff"] else "no",
                    "sensitivity": row["sensitivity"], "specificity": row["specificity"], "n": row["n"],
                    "answer_says": direct[1].lower() if direct
                    else {"present": "yes", "absent": "no"}.get(mentions.get(finding))}
        except Exception as e:  # noqa: BLE001
            logger.warning("Tuned yes/no failed: %s", type(e).__name__)
            return None

    def _check(self, mentions: dict[str, str] | None, gray) -> dict:
        if mentions is None:
            return {"status": "not_checked", "flags": []}
        scores = map_scores(predict(gray, model=get_model()), self.drafter.label_map)
        return check_answer(scores, mentions, self.drafter.thresholds)


CHAT = XrayChat(DRAFTER)
