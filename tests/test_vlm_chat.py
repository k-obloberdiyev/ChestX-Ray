"""Chat core: history trimming, where the images go, streaming, stopping and error handling."""
import threading
from pathlib import Path

import pytest
import torch
from PIL import Image

from cxr.vlm.chat import (
    ANSWER_IN_ENGLISH,
    answer,
    build_chat_messages,
    hide_thinking,
    single_token_ids,
    special_tokens,
    stop_repeats,
    stream_chat,
    translate,
    translation_is_safe,
    translation_messages,
    trim_history,
    yes_no_messages,
    yes_probability,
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


MEDGEMMA_1_5 = [["<unused94>", "<unused95>"]]
LEAK = "<unused94>thought The user asks about fluid. 1. Examine the X-ray...<unused95>На снимке нет жидкости."


def _pieces(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]


@pytest.mark.parametrize("size", [1, 3, 7, 1000])  # markers split across pieces at every position
def test_hide_thinking_removes_the_leak_seen_on_kaggle(size):
    assert "".join(hide_thinking(_pieces(LEAK, size), MEDGEMMA_1_5)) == "На снимке нет жидкости."


def test_hide_thinking_keeps_text_around_notes_and_drops_unfinished_notes():
    text = "Before. <unused94>notes<unused95>After. <unused94>cut off by the token lim"
    assert "".join(hide_thinking(_pieces(text, 2), MEDGEMMA_1_5)) == "Before. After. "
    assert "".join(hide_thinking(["a < b and <unused9 is not a marker"], MEDGEMMA_1_5)) == \
        "a < b and <unused9 is not a marker"
    assert "".join(hide_thinking(_pieces(LEAK, 4), [])) == LEAK  # no markers: unchanged


def test_hide_thinking_streams_without_waiting_for_the_end():
    stream = hide_thinking(iter(["No effusion.", " Heart normal.", "<unused9", "4>x"]), MEDGEMMA_1_5)
    assert next(stream) == "No effusion."  # yielded at once, not held to the end
    assert list(stream) == [" Heart normal."]


@pytest.mark.parametrize("size", [1, 7, 400])
def test_stop_repeats_ends_a_looping_answer_and_the_generation(size):
    closed = []

    def loop():
        try:
            while True:
                yield from _pieces("There is a mass 2.5 cm wide on slice 12. It has oedema. ", size)
        finally:
            closed.append(True)

    assert "".join(stop_repeats(loop())).strip() == "There is a mass 2.5 cm wide on slice 12. It has oedema."
    assert closed  # the model is stopped too, so the next question does not wait for it


@pytest.mark.parametrize("text", ["No.", "Yes. A mass on the right. A mass on the left.\n\nNo bleeding is seen", "Да. Есть отёк."])
def test_stop_repeats_leaves_a_normal_answer_alone(text):
    assert "".join(stop_repeats(p for p in _pieces(text, 3))) == text


@pytest.mark.parametrize("size", [1, 7, 400])
def test_stop_repeats_ends_an_answer_that_goes_back_to_the_question(size):
    """Seen with the real MedGemma 1.5 on a chest CT (2026-12-23)."""
    asked = "Is there a lung nodule?\nAnswer in English."
    said = "There is a nodule in the right lower lobe.\n\nIs there a lung nodule?\nAnswer in English."
    assert "".join(stop_repeats((p for p in _pieces(said, size)), asked)).strip() == "There is a nodule in the right lower lobe."
    # An answer that opens with the question still has to get through.
    opens = "Is there a lung nodule? Yes, on slice 5."
    assert "".join(stop_repeats((p for p in _pieces(opens, size)), asked)) == opens


def _cut(text, asked="", **limits):
    """(what is shown, whether the reader must be told that the model was stopped)."""
    stream, shown = stop_repeats((p for p in _pieces(text, 9)), asked, **limits), []
    while True:
        try:
            shown.append(next(stream))
        except StopIteration as end:
            return "".join(shown).strip(), end.value


@pytest.mark.parametrize("sentence", [  # real MedGemma 1.5 answers, 2026-12-23
    "There is a small nodule in the {} of the lung, best seen on slice {}.",
    "There is a 1.{1} cm nodule in the {0} of the lung.",
    "There is a small opacity in the {} field."])
def test_stop_repeats_ends_a_list_that_only_changes_the_place(sentence):
    places = ["right lower lobe", "left lower lobe", "right upper lobe", "left middle lobe", "right mid lung"]
    listed = [sentence.format(place, i) for i, place in enumerate(places)]
    assert _cut("The liver is normal. " + " ".join(listed)) == ("The liver is normal. " + " ".join(listed[:2]), True)


def test_stop_repeats_ends_a_finding_listed_for_every_part_of_the_brain():
    """Seen in the app on a real tumour MRI (2026-12-23): ten more lines followed, none of the places in PLACE."""
    said = ("There is a large mass in the right cerebral hemisphere. There is significant mass effect with midline shift. "
            "There is also significant mass effect on the left cerebral hemisphere.")
    more = " There is also significant mass effect on the posterior fossa. There is also significant mass effect on the pons."
    assert _cut(said + more) == (said, True)


def test_stop_repeats_ends_a_list_of_body_parts_with_one_verdict():
    """A real brain MRI answer went on to the fingers, the nails and the heart (2026-12-23)."""
    parts = ["brainstem", "orbits", "sinuses", "calvarium", "scalp", "cervical spine", "pelvis", "fingers", "nails"]
    listed = [f"The {part} appears normal." for part in parts]
    assert _cut("A large mass. " + " ".join(listed)) == ("A large mass. " + " ".join(listed[:6]), True)
    assert _cut(" ".join(listed[:6])) == (" ".join(listed[:6]), False)
    assert _cut(" ".join(listed), verdicts=3) == (" ".join(listed[:3]), True)


@pytest.mark.parametrize("sentence", [  # real brain MRI answers, 2026-12-23
    "There is no evidence of abnormal signal in the {}.", "The mass is causing compression of the {}."])
def test_stop_repeats_ends_a_long_list_with_one_opening(sentence):
    places = ["thalamus", "brainstem", "insula", "scalp", "neck", "stomach", "ascending colon", "descending colon"]
    listed = [sentence.format(place) for place in places]
    assert _cut(" ".join(listed)) == (" ".join(listed[:6]), True)


def test_stop_repeats_lets_an_answer_deny_several_findings():
    text = "There is no evidence of a mass. There is no evidence of a bleed. There is no evidence of a shift. There is no evidence of a cyst."
    assert _cut(text) == (text, False)


def test_stop_repeats_ends_an_answer_at_its_sentence_limit():
    """Asked for at most five sentences, the real model wrote fourteen about the demo tumour MRI (2026-12-23)."""
    text = "A 2.5 cm mass. Midline shift.\n\n1. Oedema. The scalp appears normal. The orbits appear normal."
    assert _cut(text, sentences=3) == ("A 2.5 cm mass. Midline shift.\n\n1. Oedema.", False)  # "1." is no sentence
    assert _cut(text, sentences=5) == _cut(text) == (text, False)
    assert _cut("A mass. A mass. No bleeding.", sentences=2) == ("A mass.", True)  # a loop inside the limit is still told


def test_stop_repeats_says_when_the_reader_must_be_told():
    assert _cut("A mass. No bleeding. A mass. No bleeding.") == ("A mass. No bleeding.", True)
    assert _cut("A mass on the right. A mass on the left.") == ("A mass on the right. A mass on the left.", False)
    assert _cut("A mass. Is there a mass? Answer in English.", "Is there a mass?") == ("A mass.", False)  # it was finished


def test_stop_repeats_lets_the_impression_repeat_a_finding():
    report = "FINDINGS: Clear lungs. No effusion. IMPRESSION: Normal. No effusion. No fracture."
    assert "".join(stop_repeats(p for p in _pieces(report, 5))) == report


RU = CFG["translation"]["ru"]


@pytest.mark.parametrize("english,russian,safe", [  # the unsafe ones are real MedGemma 1.5 output or its kind of mistake
    ("There is no pneumothorax.", "Пневмоторакса нет.", True),
    ("There is a 2.5 cm nodule in the left lower lobe.", "Узел 2,5 см в нижней доле левого лёгкого.", True),
    ("The spleen is unremarkable.", "Селезёнка без особенностей.", True),
    ("An irregularly shaped mass on the right.", "Объёмное образование неправильной формы справа.", True),
    ("There is no pneumothorax.", "Есть пневмоторакс.", False),
    ("There is a pneumothorax.", "Пневмоторакса нет.", False),
    ("The right heart border is obscured.", "Контур сердца не виден.", False),
    ("The left lung is clear.", "Правое лёгкое без изменений.", False),
    ("The right lung appears somewhat denser than the left.", "Левое лёгкое выглядит немного плотнее правого.", False),
    ("There is a small nodule.", "Узел.", False),
    ("A mass in the left cerebral hemisphere.", "Образование в левом полушарии большого мозга.", True),
    ("The mass lesion is located in the left temporal lobe.", "Височная доля находится в левой височной доле.", False),
    ("The left lung is clear.", "Доля; лёгкое. Левое лёгкое чистое.", False),
    ("Nodules in both lungs.", "Узлы в обоих лёгких.", True),
    ("Best seen on slice 55.", "Лучше всего виден на срезе 56.", False),
    ("A small opacity.", "Небольшая оclusio.", False),
    ("The cardiac silhouette is enlarged.", "Сердечная silhouette увеличена.", False),
    ("A small opacity.", "Небольшая о\u0636\u0629.", False),
    ("A small opacity.", "", False)])
def test_translation_is_safe(english, russian, safe):
    assert translation_is_safe(english, russian, RU) is safe


def test_translate_keeps_an_unsafe_sentence_in_english():
    asked = []

    def ask(messages):
        asked.append(messages[0]["content"][0]["text"])
        yield "Печень в норме." if "liver" in asked[-1] else "Лёгкое слева."

    text = "The liver is normal.\nA mass on the right."
    assert "".join(translate(ask, text, "Russian", RU)) == "Печень в норме.\nA mass on the right."
    assert "liver = печень" in asked[0] and "spleen" not in asked[0]
    assert "mass = " not in translation_messages("There is mass effect.", "Russian", RU["glossary"])[0]["content"][0]["text"]


def test_thinking_markers_are_configured():
    assert ["<unused94>", "<unused95>"] in CFG["thinking_markers"]


def test_special_tokens_are_removed_but_markers_kept(tiny):
    _, processor = tiny
    found = special_tokens(processor.tokenizer, keep=["<eos>"])
    assert "<end_of_turn>" in found and "<eos>" not in found
    assert found == sorted(found, key=len, reverse=True)  # longest first, so no token is cut in half


def test_streamed_answer_has_no_special_tokens(tiny):
    model, processor = tiny
    msgs = build_chat_messages([q("What do you see?")], [("Current:", IMAGE)], "rules", 4)
    text = answer(model, processor, msgs, 30, thinking=MEDGEMMA_1_5)
    assert not any(token in text for token in special_tokens(processor.tokenizer))


def test_medgemma2_config_matches_the_base_config():
    base, m2 = (load_config(ROOT / "configs" / name) for name in ("vlm.yaml", "vlm_medgemma2.yaml"))
    own = ("model_id", "device_map", "max_memory", "image_tokens")
    assert m2["model_id"] == "google/medgemma-2-E4B-it" and m2["device_map"] == "auto"
    assert m2["max_memory"] == {0: "7GiB", 1: "14GiB"} and m2["image_tokens"] == 280
    assert {k: v for k, v in m2.items() if k not in own} == {k: v for k, v in base.items() if k not in own}
    assert all(base[k] is None for k in own[1:])  # MedGemma 1.5 keeps its old behaviour


def test_image_tokens_refused_for_models_without_the_setting():
    from cxr.vlm.infer import load_vlm

    with pytest.raises(ValueError, match="fixed number of image tokens"):
        load_vlm(TINY, dtype="float32", device="cpu", image_tokens=280)


def test_yes_probability_is_a_probability_and_deterministic(tiny):
    model, processor = tiny
    msgs = build_chat_messages([q("Is there an effusion?")], [("Current:", IMAGE)], "rules", 1, "Yes or no.")
    p = yes_probability(model, processor, msgs, ["Yes", "yes"], ["No", "no"])
    assert 0 <= p <= 1 and p == yes_probability(model, processor, msgs, ["Yes", "yes"], ["No", "no"])


def test_images_are_encoded_one_at_a_time_with_the_same_features(tiny):
    """24 CT slices in one batch do not fit on a T4: the encoder must get them one by one."""
    model, processor = tiny
    core, batches = model.model, []
    hook = core.vision_tower.register_forward_pre_hook(
        lambda module, args, kwargs: batches.append(len(kwargs["pixel_values"])), with_kwargs=True)
    msgs = build_chat_messages([q("Is there an effusion?")], [("Prior:", IMAGE), ("Current:", IMAGE)], "rules", 1)
    yes_probability(model, processor, msgs, ["Yes"], ["No"])
    hook.remove()
    assert batches == [1, 1]
    size = model.config.vision_config.image_size
    pixels = torch.rand(3, 3, size, size)
    with torch.inference_mode():
        one_batch = type(core).get_image_features(core, pixels)  # the library's own way
        assert torch.allclose(core.get_image_features(pixels), one_batch, atol=1e-5)


def test_yes_no_words_need_single_tokens(tiny):
    model, processor = tiny
    assert single_token_ids(processor.tokenizer, ["Yes", "certainly-not-one-token-xyz"])
    assert single_token_ids(processor.tokenizer, ["certainly-not-one-token-xyz"]) == []
    msgs = build_chat_messages([q("Is there an effusion?")], [], "rules", 1)
    with pytest.raises(ValueError, match="single token"):
        yes_probability(model, processor, msgs, ["certainly-not-one-token-xyz"], ["No"])


def test_configured_yes_no_words_are_single_tokens(tiny):
    _, processor = tiny
    ev = CFG["eval"]
    assert single_token_ids(processor.tokenizer, ev["yes_words"]) and single_token_ids(processor.tokenizer, ev["no_words"])


def test_yes_no_question_keeps_the_wording_the_cut_offs_were_fitted_on():
    """A cut-off for P(yes) only holds for this exact request. Changing it means fitting them again."""
    system, user = yes_no_messages("Is there atelectasis?", IMAGE, "rules")
    assert system == {"role": "system", "content": [{"type": "text", "text": "rules"}]}
    assert [c.get("text") for c in user["content"]] == [
        "Chest X-ray (frontal view):", None, "Is there atelectasis?\nAnswer with one word: yes or no."]
    assert user["content"][1]["image"].tobytes() == IMAGE.convert("RGB").tobytes()


def test_ready_made_questions():
    groups, questions = CFG["question_groups"], CFG["questions"]
    assert 15 <= len(questions) <= 20 and len({x["id"] for x in questions}) == len(questions)
    assert {x["group"] for x in questions} == {g["id"] for g in groups}
    for text in [x["text"] for x in questions] + [g["name"] for g in groups]:
        assert set(text) == {"uz", "ru", "en"} and all(text.values())
    for x in questions:  # the tuned yes/no must measure the question the doctor sees
        if "finding" in x:
            assert x["text"]["en"] == CFG["eval"]["findings"][x["finding"]]["question"]
    assert {x["finding"] for x in questions if "finding" in x} == set(CFG["eval"]["findings"])
