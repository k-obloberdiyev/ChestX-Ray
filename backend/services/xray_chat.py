"""Chat about a stored X-ray: the model looks at the image and answers, the classifier checks the answer.

The model answers in English, because CheXbert (which reads the answer for the check) knows only English.
The check is sent before the translation so a warning never waits for it. Nothing is stored.
"""
import logging
from collections.abc import Iterator

from backend.core.ml.model_manager import get_model
from backend.services.draft_service import DRAFTER, read_yaml
from backend.utils import check_plausible_xray, validate_and_load_image
from cxr.classifier import predict, to_gray_uint8
from cxr.hybrid import answer_mentions, check_answer, map_scores
from cxr.vlm.chat import build_chat_messages, translation_messages
from cxr.vlm.infer import load_template

logger = logging.getLogger("chest_xray_backend")


class XrayChat:
    def __init__(self, drafter) -> None:
        self.drafter = drafter  # owns the models: the draft page and the chat share them
        self.cfg = read_yaml("chat.yaml")
        self.terms = read_yaml("hybrid.yaml")["answer_terms"]
        self.prompt = load_template(self.cfg["prompt"], drafter.prompt_dir)

    def status(self) -> dict:
        s = self.drafter.status()
        return {"notice": s["notice"], "available": s["vlm_available"], "reason": s["vlm_reason"],
                "remote": s["remote"], "check_available": s["flags_available"], "check_reason": s["flags_reason"],
                "languages": self.cfg["answer_languages"]}

    def ask(self, image: bytes, prior: bytes | None, history: list[dict], lang: str) -> Iterator[dict]:
        """Validate now (ValueError -> 400), then return the events of the answer."""
        img_np, img = validate_and_load_image(image)
        check_plausible_xray(img_np)
        if prior is None:
            images = [("Chest X-ray:", img)]
        else:
            prior_np, prior_img = validate_and_load_image(prior)
            check_plausible_xray(prior_np)
            images = [("Previous chest X-ray:", prior_img), ("Current chest X-ray:", img)]
        messages = build_chat_messages(history, images, self.prompt, self.cfg["max_turns"])
        return self._events(messages, to_gray_uint8(img_np), lang)

    def _events(self, messages: list[dict], gray, lang: str) -> Iterator[dict]:
        try:
            pieces = []
            for piece in self._stream(messages):
                pieces.append(piece)
                yield {"type": "text", "text": piece}
            answer = "".join(pieces).strip()
            if not answer:
                raise RuntimeError("the model returned an empty answer")
            yield {"type": "check", **self._check(answer, gray)}
            if lang != "en" and lang in self.cfg["answer_languages"]:
                for piece in self._stream(translation_messages(answer, self.cfg["languages"][lang])):
                    yield {"type": "translation", "text": piece}
            yield {"type": "done"}
        except Exception as e:  # noqa: BLE001 -- the response has started, so the page must be told in the stream
            logger.warning("X-ray chat failed: %s", type(e).__name__)  # no question or answer text in the log
            yield {"type": "error", "message": str(e) or type(e).__name__}

    def _stream(self, messages: list[dict]) -> Iterator[str]:
        return self.drafter.vlm.stream(messages, self.cfg["max_new_tokens"], self.cfg["thinking_markers"])

    def _check(self, answer: str, gray) -> dict:
        if self.drafter.labeler is None:
            return {"status": "not_checked", "flags": []}
        scores = map_scores(predict(gray, model=get_model()), self.drafter.label_map)
        return check_answer(scores, answer_mentions(self.drafter.labeler, answer, self.terms), self.drafter.thresholds)


CHAT = XrayChat(DRAFTER)
