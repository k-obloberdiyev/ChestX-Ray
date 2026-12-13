"""Chat core: history trimming, where the images go, streaming, stopping and error handling."""
import threading
from pathlib import Path

import pytest
from PIL import Image

from cxr.vlm.chat import (
    ANSWER_IN_ENGLISH,
    answer,
    build_chat_messages,
    stream_chat,
    translation_messages,
    trim_history,
)
from cxr.vlm.infer import load_config, load_template

ROOT = Path(__file__).resolve().parent.parent
CFG = load_config(ROOT / "configs" / "chat.yaml")
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
IMAGE = Image.open(ROOT / "tests" / "fixtures" / "synthetic_0.png")


def q(text):
    return {"role": "user", "text": text}


def a(text):
    return {"role": "assistant", "text": text}


@pytest.fixture(scope="module")
def tiny():
    pytest.importorskip("transformers")
    from cxr.vlm.infer import load_vlm

    return load_vlm(TINY, dtype="float32", device="cpu")


def test_trim_history_keeps_last_questions_and_starts_on_one():
    history = [a("greeting"), q("1"), a("1"), q("2"), a("2"), q("3")]
    assert [h["text"] for h in trim_history(history, 2)] == ["2", "2", "3"]
    assert trim_history(history, 2)[0]["role"] == "user"
    assert len(trim_history(history, 10)) == 5  # everything but the greeting


@pytest.mark.parametrize("history", [[], [a("hi")], [q("1"), q("2")], [q("1"), a("1")]])
def test_trim_history_rejects_broken_conversations(history):
    with pytest.raises(ValueError, match="alternate"):
        trim_history(history, 4)


def test_images_go_in_the_first_kept_turn_even_after_trimming():
    history = [q("old"), a("old"), q("new"), a("reply"), q("follow-up")]
    msgs = build_chat_messages(history, [("Prior:", IMAGE), ("Current:", IMAGE)], "rules", max_turns=2)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert [c["type"] for c in msgs[1]["content"]] == ["text", "image", "text", "image", "text"]
    assert msgs[1]["content"][1]["image"].mode == "RGB"
    assert msgs[1]["content"][-1]["text"] == "new"  # the instruction goes on the last question only
    assert msgs[-1]["content"][0]["text"] == f"follow-up\n{ANSWER_IN_ENGLISH}"


def test_system_prompt_keeps_the_safety_rules():
    prompt = load_template(CFG["prompt"], ROOT / "configs" / "prompts")
    for rule in ("only from what is visible", "cannot be judged", "final diagnosis", "drugs, doses"):
        assert rule in prompt


def test_stream_matches_blocking_answer(tiny):
    model, processor = tiny
    msgs = build_chat_messages([q("What do you see?")], [("Current:", IMAGE)], "rules", 4)
    pieces = list(stream_chat(model, processor, msgs, max_new_tokens=8))
    assert pieces and "".join(pieces).strip() == answer(model, processor, msgs, 8)


def test_text_only_translation_request_runs(tiny):
    model, processor = tiny
    assert isinstance(answer(model, processor, translation_messages("No effusion.", "Russian"), 4), str)


def test_stop_event_ends_generation_early(tiny):
    model, processor = tiny
    msgs = build_chat_messages([q("What do you see?")], [("Current:", IMAGE)], "rules", 4)
    stop = threading.Event()
    stop.set()
    stopped = "".join(stream_chat(model, processor, msgs, max_new_tokens=20, stop=stop))
    full = "".join(stream_chat(model, processor, msgs, max_new_tokens=20))
    assert full.startswith(stopped) and len(stopped) < len(full) / 2  # one token instead of 20


def test_closing_the_stream_stops_the_worker(tiny):
    model, processor = tiny
    msgs = build_chat_messages([q("What do you see?")], [("Current:", IMAGE)], "rules", 4)
    before = threading.active_count()
    stream = stream_chat(model, processor, msgs, max_new_tokens=5000)
    next(stream)
    stream.close()  # what happens when the browser tab closes
    assert threading.active_count() == before


def test_model_error_reaches_the_caller(tiny, monkeypatch):
    model, processor = tiny
    monkeypatch.setattr(model, "generate", lambda **_: (_ for _ in ()).throw(RuntimeError("out of memory")))
    msgs = build_chat_messages([q("Hi")], [], "rules", 4)
    with pytest.raises(RuntimeError, match="out of memory"):
        list(stream_chat(model, processor, msgs, 4))
