"""Chat about an X-ray: conversation -> Gemma messages with the image(s) -> streamed answer.

The images go into the first user turn of every call, so the model looks at the picture each
time instead of relying on what it said earlier. Answers are produced in English (MedGemma was
evaluated mostly in English, and our answer check reads only English) and translated afterwards.
"""
import threading
from collections.abc import Iterable, Iterator, Sequence

import torch
from PIL import Image

ANSWER_IN_ENGLISH = "Answer in English."


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def trim_history(history: Sequence[dict], max_turns: int) -> list[dict]:
    """Keep the last `max_turns` questions with the answers between them.

    history: [{"role": "user" | "assistant", "text": str}], oldest first, ending on a question.
    The result starts on a question because Gemma's chat template requires user/assistant turns
    to alternate, starting with the user.
    """
    history = list(history)
    # Drop anything before the first question, such as the UI's greeting.
    while history and history[0]["role"] != "user":
        history.pop(0)
    expected = ["user" if i % 2 == 0 else "assistant" for i in range(len(history))]
    if not history or [h["role"] for h in history] != expected or history[-1]["role"] != "user":
        raise ValueError("chat history must alternate user/assistant and end with a user question")
    return history[-(2 * max_turns - 1):]


def build_chat_messages(history: Sequence[dict], images: Sequence[tuple[str, Image.Image]], system_prompt: str,
                        max_turns: int, instruction: str = ANSWER_IN_ENGLISH) -> list[dict]:
    """Conversation + [(caption, image)] -> Gemma chat messages."""
    turns = trim_history(history, max_turns)
    messages = [{"role": "system", "content": [_text(system_prompt.strip())]}]
    for i, turn in enumerate(turns):
        content: list[dict] = []
        if i == 0:
            for caption, image in images:
                content += [_text(caption), {"type": "image", "image": image.convert("RGB")}]
        text = turn["text"].strip()
        if i == len(turns) - 1 and instruction:
            text = f"{text}\n{instruction}"
        content.append(_text(text))
        messages.append({"role": turn["role"], "content": content})
    return messages


def translation_messages(text: str, language: str) -> list[dict]:
    """Text-only request: translate an English answer. No image, so it cannot add new findings."""
    return [{"role": "user", "content": [_text(
        f"Translate this radiology text into {language}. Keep the meaning, every negation and every "
        f"left/right exactly. Output only the translation.\n\n{text}")]}]


def hide_thinking(pieces: Iterable[str], markers: Sequence[Sequence[str]]) -> Iterator[str]:
    """Drop the model's reasoning notes from a stream of text pieces.

    Some models think before answering, between a start and an end marker (MedGemma 1.5:
    <unused94> ... <unused95>). Those notes are not meant for the reader. A marker can arrive split
    across two pieces, so text that might be the start of one is held back until it is clear.
    Notes with no end marker (the token limit came first) are dropped to the end.
    """
    buf, end = "", None
    for piece in pieces:
        buf += piece
        while True:
            if end is None:
                hits = [(buf.find(s), s, e) for s, e in markers if s in buf]
                if hits:
                    i, start, end = min(hits)
                    if buf[:i]:
                        yield buf[:i]
                    buf = buf[i + len(start):]
                    continue
                # Hold back the longest tail that could still grow into a start marker.
                hold = max((k for s, _ in markers for k in range(1, len(s)) if buf.endswith(s[:k])), default=0)
                if buf[:len(buf) - hold]:
                    yield buf[:len(buf) - hold]
                buf = buf[len(buf) - hold:]
            elif end in buf:
                buf, end = buf[buf.index(end) + len(end):].lstrip(), None
                continue
            else:
                buf = buf[-(len(end) - 1):] if len(end) > 1 else ""  # keep a possibly split end marker
            break
    if end is None and buf:
        yield buf


def special_tokens(tokenizer, keep: Iterable[str] = ()) -> list[str]:
    """Strings of the tokenizer's special tokens, longest first, except those in `keep`."""
    found = set(tokenizer.all_special_tokens)
    found |= {t.content for t in getattr(tokenizer, "added_tokens_decoder", {}).values() if t.special}
    return sorted(found - set(keep), key=len, reverse=True)


def stream_chat(model, processor, messages: list[dict], max_new_tokens: int,
                stop: threading.Event | None = None, thinking: Sequence[Sequence[str]] = ()) -> Iterator[str]:
    """Yield the answer piece by piece, without reasoning notes between `thinking` markers.
    Setting `stop`, or closing the iterator, ends generation."""
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    stop = stop or threading.Event()

    class StopOnEvent(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device)

    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    for key, value in inputs.items():  # image tensors (none for text-only requests) in the model's dtype
        if torch.is_floating_point(value):
            inputs[key] = value.to(model.dtype)
    # Special tokens are kept while decoding: a model's thinking markers may be special tokens (Gemma 4:
    # <|channel> ... <channel|>), and dropping them first would leave the notes in the answer unmarked.
    # The remaining special tokens (end of turn and so on) are removed after the notes are hidden.
    streamer = TextIteratorStreamer(processor.tokenizer, skip_prompt=True, skip_special_tokens=False)
    specials = special_tokens(processor.tokenizer, keep=[m for pair in thinking for m in pair])
    errors: list[Exception] = []

    def run() -> None:
        # model.generate blocks until it is done, so it runs in a thread while we yield its output.
        try:
            with torch.inference_mode():
                model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, streamer=streamer,
                               stopping_criteria=StoppingCriteriaList([StopOnEvent()]))
        except Exception as e:  # noqa: BLE001 -- re-raised below, in the caller's thread
            errors.append(e)
            streamer.end()  # otherwise the loop below would wait forever

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        for piece in hide_thinking(streamer, thinking):
            for token in specials:
                piece = piece.replace(token, "")
            if piece:
                yield piece
    finally:
        stop.set()
        thread.join()
    if errors:
        raise errors[0]


def answer(model, processor, messages: list[dict], max_new_tokens: int,
           thinking: Sequence[Sequence[str]] = ()) -> str:
    return "".join(stream_chat(model, processor, messages, max_new_tokens, thinking=thinking)).strip()
