"""Chat about an X-ray: conversation -> Gemma messages with the image(s) -> streamed answer.

The images go into the first user turn of every call, so the model looks at the picture each
time instead of relying on what it said earlier. Answers are produced in English (MedGemma was
evaluated mostly in English, and our answer check reads only English) and translated afterwards.
"""
import contextlib
import re
import threading
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence

import torch
from PIL import Image

ANSWER_IN_ENGLISH = "Answer in English."
YES_NO = "Answer with one word: yes or no."
CAPTION = "Chest X-ray (frontal view):"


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


def _plain(text: str) -> str:
    """Letters and digits only: capitals, punctuation and the many ways to type o' and g' do not matter."""
    return " ".join(re.sub(r"[^\w\s]|_", "", re.sub(r"['\u2018\u2019\u02bb\u02bc`\u00b4]", "", text)).lower().split())


def match_questions(history: Sequence[Mapping], questions: Iterable[Mapping]) -> list[Mapping | None]:
    """The ready-made question of each turn: the one picked (`question_id`), or the one typed word for word in any
    of its languages or as one of its other wordings (`also`). The model then gets its English text. Raises ValueError for an unknown `question_id`.

    Typed in Uzbek, "Is there a mass lesion in the brain?" got "The brain appears normal" for a large tumour that the
    same question in English found (MedGemma 1.5, 2026-12-23). Only whole matches count: "in the left lung" matters.
    """
    questions = list(questions)
    by_id = {q["id"]: q for q in questions}
    by_text = {_plain(text): q for q in questions for text in (*q["text"].values(), *q.get("also", ()))}
    if any(turn.get("question_id") and turn["question_id"] not in by_id for turn in history):
        raise ValueError("unknown ready-made question")
    return [by_id[turn["question_id"]] if turn.get("question_id")
            else by_text.get(_plain(turn["text"])) if turn["role"] == "user" else None for turn in history]


def is_untested_language(text: str, pattern: str) -> bool:
    """Is this typed question in a language the model misreads (`untested_language` in configs/chat.yaml)?"""
    return bool(re.search(pattern, re.sub(r"[\u2018\u2019\u02bb\u02bc`\u00b4]", "'", text), re.IGNORECASE))


def yes_no_messages(question: str, image: Image.Image, system_prompt: str) -> list[dict]:
    """One yes/no question about one image, for `yes_probability`. scripts/chat_eval.py and the app both use
    this: a cut-off for P(yes) only holds for the exact wording it was fitted on."""
    return build_chat_messages([{"role": "user", "text": question}], [(CAPTION, image)], system_prompt, 1, YES_NO)


def _terms(text: str, glossary: Mapping[str, str]) -> dict[str, str]:
    """The glossary's terms found in the text, longest first, so "mass effect" does not also count as a mass."""
    found = {}
    for en in sorted(glossary, key=len, reverse=True):
        text, n = re.subn(rf"\b{re.escape(en)}(e?s)?\b", " ", text, flags=re.IGNORECASE)
        if n:
            found[en] = glossary[en]
    return found


def translation_messages(text: str, language: str, glossary: Mapping[str, str] | None = None) -> list[dict]:
    """Text-only request: translate an English answer. No image, so it cannot add new findings.
    glossary: {English term: translation}; the terms found in the text are given to the model."""
    terms = "; ".join(f"{en} = {other}" for en, other in _terms(text, glossary or {}).items())
    return [{"role": "user", "content": [_text(
        f"Translate this radiology text into {language}. Keep the meaning, every negation and every "
        f"left/right exactly. {f'Use these terms: {terms}. ' if terms else ''}Output only the translation.\n\n{text}")]}]


def _numbers(text: str) -> list[str]:
    return sorted(n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", text))


def translation_is_safe(english: str, translated: str, rules: Mapping) -> bool:
    """Did terms, sides, sizes, numbers and negations survive, and is every word translated? rules: chat.yaml.
    It cannot prove a translation right; it catches the mistakes that change a finding."""
    def count(pattern: str, text: str) -> int:
        return len(re.findall(pattern, text, re.IGNORECASE))

    def sides(text: str, language: int) -> list[int]:
        return [side for _, side in sorted((m.start(), side) for side, pair in enumerate(rules["sides"])
                                           for m in re.finditer(pair[language], text, re.IGNORECASE))]

    def has(term: str) -> bool:  # by the start of its longest word: endings change with the case
        word = max(term.split(), key=len).replace("ё", "е").lower()
        return word[:max(2, min(5, len(word) - 2))] in translated.replace("ё", "е").lower()

    said_no, says_no = rules["negation"]
    return (bool(translated) and not re.search(rules["foreign"], translated)
            and (";" in english or ";" not in translated)  # the model sometimes lists the glossary terms first
            and all(has(term) for term in _terms(english, rules["glossary"]).values())
            and _numbers(english) == _numbers(translated)
            and sides(english, 0) == sides(translated, 1)
            and all(bool(count(en, english)) == bool(count(other, translated)) for en, other in rules["sizes"])
            and bool(count(said_no, english)) == bool(
                count(says_no, re.sub(rules["not_negation"], "", translated, flags=re.IGNORECASE))))


def translate(ask: Callable[[list[dict]], Iterable[str]], text: str, language: str, rules: Mapping) -> Iterator[str]:
    """Translate sentence by sentence. A sentence whose translation is not safe stays in English: an untranslated
    finding is better than a wrong one."""
    for part in re.split(r"(?<=[.!?])(\s+)", text.strip()):
        if not part.strip():
            yield part
            continue
        translated = "".join(ask(translation_messages(part, language, rules["glossary"]))).strip()
        yield translated[:1].upper() + translated[1:] if translation_is_safe(part, translated, rules) else part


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


# What changes from line to line when the model lists one finding everywhere: numbers, sides and lobes
PLACE = re.compile(r"\d+(?:[.,]\d+)?|\b(?:left|right|upper|lower|middle|mid|lung|lobe|frontal|parietal|temporal|occipital"
                   r"|cerebral|cerebellar|hemisphere)\b", re.IGNORECASE)
# A finding is recognised by how its sentence starts, whatever place follows: "There is (also) significant mass effect
# on the pons". Sentences that deny something are left out: "There is no evidence of ..." is a normal way to list.
LISTED = re.compile(r"there (?:is|are) (?:also )?(?!no |not )(.+)", re.IGNORECASE | re.DOTALL)
LISTED_WORDS = 3
# "The fingers appear normal. The nails appear normal.": one verdict for every body part, seen or not. A real report also
# lists normal organs, so more of these may pass than of a finding.
VERDICT = re.compile(r"the .+? (?:is|are|appears?|looks?) (.+)", re.IGNORECASE | re.DOTALL)
MAX_FINDING, MAX_VERDICT = 2, 6
# The same limit for any other opening: "There is no evidence of abnormal signal in the descending colon" (a brain MRI)
OPENING_WORDS = 5


def stop_repeats(pieces: Generator[str], asked: str = "", sentences: int | None = None,
                 verdicts: int = MAX_VERDICT) -> Generator[str, None, bool]:
    """Pass an answer on sentence by sentence and end it before a sentence it already contains, before the third one
    that lists one finding in another place or with other numbers, before the seventh with one verdict or one opening,
    or before it goes back to the question (`asked`: the text the model was sent last). Returns True if the model was
    stopped for repeating itself: the reader has to know.
    `sentences`: end the answer after so many, for a question that asks for a short answer: the model does not always
    keep to it. `verdicts`: how many sentences with one verdict may pass.

    Greedy decoding can fall into a loop: on a real tumour MRI MedGemma 1.5 repeated the same four invented lesions
    until its token limit, on a chest CT it listed "a small nodule" in every lobe, and on another MRI "significant mass
    effect" on every part of the brain. Closing `pieces` ends the generation, so the doctor does not wait for the rest.
    """
    said, kinds, buf, count = set(), Counter(), "", 0
    asked = {s.strip() for s in re.split(r"(?<=[.!?])\s+", asked)} - {""}

    def back_to_question(sentence: str) -> bool:  # an answer may open with the question: only after a sentence
        return bool(said) and sentence in asked

    def kind(sentence: str) -> str:  # letters only: "left" and "left upper" would leave different spaces behind
        words = re.findall(r"\w+", PLACE.sub("", sentence).lower())
        if listed := LISTED.match(sentence):
            words = ["there", *re.findall(r"\w+", PLACE.sub("", listed[1]).lower())[:LISTED_WORDS]]
        return "".join(words)

    def verdict(sentence: str) -> str:
        found = VERDICT.match(sentence)
        return "verdict " + " ".join(re.findall(r"\w+", found[1].lower())) if found else ""

    def opening(sentence: str) -> str:
        words = re.findall(r"\w+", sentence.lower())
        return "opening " + " ".join(words[:OPENING_WORDS]) if len(words) > OPENING_WORDS else ""

    def repeats(sentence: str) -> bool:
        return (sentence in said or (bool(kind(sentence)) and kinds[kind(sentence)] >= MAX_FINDING)
                or (bool(verdict(sentence)) and kinds[verdict(sentence)] >= verdicts)
                or (bool(opening(sentence)) and kinds[opening(sentence)] >= MAX_VERDICT))

    with contextlib.closing(pieces):
        for piece in pieces:
            buf += piece
            while found := re.search(r"[.!?]\s+", buf):  # the space keeps "2.5 cm" in one piece
                sentence, buf = buf[:found.end()], buf[found.end():]
                if back_to_question(sentence.strip()):
                    return False
                if repeats(sentence.strip()):
                    return True
                if "IMPRESSION:" in sentence:  # a report's impression may repeat its findings word for word
                    said.clear()
                    kinds.clear()
                said.add(sentence.strip())
                kinds.update({kind(sentence), verdict(sentence), opening(sentence)})
                yield sentence
                count += bool(re.search(r"[^\W\d_]", sentence))  # the "1." of a numbered list is no sentence
                if count == sentences:
                    return False
    if repeats(buf.strip()):
        return True
    if buf and not back_to_question(buf.strip()):
        yield buf
    return False


def answer_events(stream: Generator[str, None, bool], pieces: list[str]) -> Iterator[dict]:
    """The events of a written answer from `stop_repeats`, also collected in `pieces`."""
    while True:
        try:
            piece = next(stream)
        except StopIteration as end:
            if end.value:
                yield {"type": "repeats"}
            return
        pieces.append(piece)
        yield {"type": "text", "text": piece}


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


def single_token_ids(tokenizer, words: Iterable[str]) -> list[int]:
    """Token ids of the words that are one token each (others cannot be scored in one step)."""
    encoded = [tokenizer.encode(w, add_special_tokens=False) for w in words]
    return sorted({ids[0] for ids in encoded if len(ids) == 1})


def yes_probability(model, processor, messages: list[dict], yes_words: Sequence[str], no_words: Sequence[str]) -> float:
    """P(answer starts with yes) / (P(yes) + P(no)), read from the model's first answer token.

    Scoring the first token instead of parsing the text measures what the model thinks even when it
    ignores "answer with one word" and starts with a preamble (MedGemma 2 does). Above 0.5 means yes.
    """
    yes, no = (single_token_ids(processor.tokenizer, words) for words in (yes_words, no_words))
    if not yes or not no:
        raise ValueError("none of the yes or no words is a single token for this tokenizer")
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
    for key, value in inputs.items():
        if torch.is_floating_point(value):
            inputs[key] = value.to(model.dtype)
    with torch.inference_mode():
        # logits_to_keep=1: only the last token's scores. All of them would take 3 GB at 24 slices.
        probs = torch.softmax(model(**inputs, logits_to_keep=1).logits[0, -1].float(), dim=-1)
    p_yes, p_no = probs[yes].sum().item(), probs[no].sum().item()
    return p_yes / (p_yes + p_no) if p_yes + p_no > 0 else 0.5


def answer(model, processor, messages: list[dict], max_new_tokens: int,
           thinking: Sequence[Sequence[str]] = ()) -> str:
    return "".join(stream_chat(model, processor, messages, max_new_tokens, thinking=thinking)).strip()
