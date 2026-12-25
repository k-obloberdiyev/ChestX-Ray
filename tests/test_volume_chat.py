"""Study chat core: which slices the model sees, their captions and colours, the message layout, the cut-off match."""
import re
from pathlib import Path

import numpy as np
import pytest

from cxr.vlm.chat import ANSWER_IN_ENGLISH, YES_NO
from cxr.vlm.infer import load_template
from cxr.vlm.volume_chat import (
    find_cutoff,
    focus_line,
    request_sha256,
    shown_slices,
    volume_chat_messages,
    volume_images,
    volume_yes_no_messages,
)
from cxr.volume import Series, load_config, pick_slices
from cxr.volume.regions import slice_rule

ROOT = Path(__file__).resolve().parent.parent
CFG = load_config()
CHAT = CFG["chat"]


def series(modality="CT", n=60, size=16) -> Series:
    z = np.arange(n, dtype=np.float32)[:, None, None]
    pixels = np.broadcast_to(z, (n, size, size)).copy()  # each slice holds its own index, to check the order
    if modality == "CT":
        pixels = pixels * 0 - 800
    return Series(uid="series-uid-7f3a", modality=modality, description="AX FLAIR Jane Doe", body_part="CHEST", pixels=pixels,
                  spacing=(2.0, 0.7, 0.7), source="dicom")


def q(text):
    return {"role": "user", "text": text}


def a(text):
    return {"role": "assistant", "text": text}


def test_captions_use_the_original_one_based_index_in_order():
    images = volume_images(series(n=60), 5, CFG)
    assert [c for c, _ in images] == ["SLICE 1 of 60", "SLICE 16 of 60", "SLICE 31 of 60", "SLICE 45 of 60",
                                      "SLICE 60 of 60"]
    assert shown_slices(series(n=60), 5) == [0, 15, 30, 44, 59]
    assert all(img.mode == "RGB" and img.size == (16, 16) for _, img in images)


@pytest.mark.parametrize("n, max_slices, expected", [(60, 24, 24), (12, 24, 12), (24, 24, 24), (100, 1, 1)])
def test_max_slices_is_respected(n, max_slices, expected):
    images = volume_images(series(n=n), max_slices, CFG)
    assert len(images) == expected
    numbers = [int(c.split()[1]) for c, _ in images]
    assert numbers == sorted(set(numbers)) and all(1 <= k <= n for k in numbers)
    if n <= max_slices:
        assert numbers == list(range(1, n + 1))


def test_mr_slices_are_grey_and_in_order():
    # Slices 1 and 2 (values 0 and 1) are darker than the head threshold, so the spread starts at slice 3: empty
    # slices are no longer shown (cxr.volume.regions).
    images = volume_images(series("MR", n=20), 4, CFG)
    assert [c for c, _ in images] == ["SLICE 3 of 20", "SLICE 9 of 20", "SLICE 14 of 20", "SLICE 20 of 20"]
    arrays = [np.asarray(img) for _, img in images]
    for arr in arrays:
        assert (arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all()
    means = [arr.mean() for arr in arrays]
    assert means == sorted(means) and means[0] < means[-1]  # slice 1 is darkest: the order was kept


def _notebook_window(hu, lo, hi):
    """Google's CT notebook: clip to [lo, hi], scale to 0..255, round."""
    return np.round((np.clip(hu, lo, hi) - lo) / (hi - lo) * 255).astype(np.uint8)


def test_ct_colour_channels_are_medgemmas_three_windows():
    s = series(n=12)
    hu = np.array([-1100, -1024, -600, -135, 0, 40, 80, 215, 1024, 2000], np.float32)
    s.pixels[3, 0, :10] = hu
    _, img = volume_images(s, 24, CFG)[3]
    rgb = np.asarray(img)[0, :10]
    for channel, (lo, hi) in enumerate([(-1024, 1024), (-135, 215), (0, 80)]):  # wide, soft tissue, brain
        assert np.abs(rgb[:, channel].astype(int) - _notebook_window(hu, lo, hi)).max() <= 1


def test_only_pixels_leave_the_series():
    s = series(n=30)
    msgs = volume_chat_messages([q("What do you see?")], volume_images(s, 6, CFG), "rules", "intro", 4)
    text = " ".join(p["text"] for m in msgs for p in m["content"] if p["type"] == "text")
    for private in (s.description, "Jane", s.uid, s.body_part, s.source):
        assert private not in text


def test_message_layout_follows_medgemmas_ct_notebook():
    """Intro, then each slice followed by its caption, then the question."""
    images = volume_images(series(n=30), 3, CFG)
    msgs = volume_chat_messages([q("Is there a nodule?")], images, "rules", "Below are slices.", 4)
    assert msgs[0] == {"role": "system", "content": [{"type": "text", "text": "rules"}]}
    content = msgs[1]["content"]
    assert [p["type"] for p in content] == ["text"] + ["image", "text"] * 3 + ["text"]
    assert [p.get("text") for p in content] == [
        "Below are slices.", None, "SLICE 1 of 30", None, "SLICE 15 of 30", None, "SLICE 30 of 30",
        f"Is there a nodule?\n{ANSWER_IN_ENGLISH}"]
    assert content[1]["image"].tobytes() == images[0][1].tobytes()


def test_slices_go_in_the_first_kept_turn_after_trimming():
    history = [q("1"), a("1"), q("2"), a("2"), q("3"), a("3"), q("4")]
    msgs = volume_chat_messages(history, volume_images(series(n=10), 2, CFG), "rules", "intro", max_turns=2)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"][-1]["text"] == "3" and msgs[-1]["content"][-1]["text"] == f"4\n{ANSWER_IN_ENGLISH}"
    assert sum(p["type"] == "image" for m in msgs for p in m["content"]) == 2
    assert not any(p["type"] == "image" for m in msgs[2:] for p in m["content"])


def test_broken_history_is_refused():
    with pytest.raises(ValueError, match="alternate"):
        volume_chat_messages([a("hi")], [], "rules", "intro", 4)


def test_yes_no_request_is_one_question_with_the_same_slices():
    images = volume_images(series(n=30), 4, CFG)
    msgs = volume_yes_no_messages("Is there a lung nodule?", images, "rules", "intro")
    assert len(msgs) == 2 and msgs[1]["content"][-1]["text"] == f"Is there a lung nodule?\n{YES_NO}"
    assert sum(p["type"] == "image" for p in msgs[1]["content"]) == 4


def test_request_fingerprint_covers_prompt_and_intro():
    base = request_sha256("rules", "intro")
    assert base == request_sha256(" rules\n", "intro") and len(base) == 64
    assert base != request_sha256("rules!", "intro") and base != request_sha256("rules", "intro!")


def test_request_fingerprint_covers_the_slice_rule():
    """Region slices get their own fingerprint, so cut-offs fitted on the old even spread retire; without a rule the
    fingerprint is the old one (what scripts/volume_eval.py computed before the rule existed)."""
    old = request_sha256("rules", "intro")
    region = request_sha256("rules", "intro", slice_rule(CFG))
    assert region != old and request_sha256("rules", "intro", None) == old
    assert region != request_sha256("rules", "intro", "region:other")


def test_focus_slices_are_shown_first_then_the_spread():
    s = series(n=60)  # no body in it: the region is the whole scan
    assert shown_slices(s, 5, cfg=CFG) == pick_slices(60, 5)
    picked = shown_slices(s, 5, focus=[40], cfg=CFG)  # 2 mm slices: neighbours 5 mm away are 2 slices away
    assert {38, 40, 42} <= set(picked) and len(picked) == 5
    images = volume_images(s, 5, CFG, focus=[40])
    assert [c for c, _ in images] == [f"SLICE {i + 1} of 60" for i in picked]


def test_focus_line_names_the_flagged_slices_one_based():
    template = CHAT["focus_line"]
    assert focus_line(template, []) == ""
    assert focus_line(template, [(87, 93)]) == "A detector flagged slices 88-94; it can be wrong. Check those and the rest."
    assert focus_line(template, [(11, 11)]).startswith("A detector flagged slice 12;")
    assert focus_line("{slices}", [(87, 93), (11, 11), (40, 41), (11, 11)]) == "slices 12, 41-42 and 88-94"


ROW = {"question": "Is there a lung nodule?", "cutoff": 0.9, "sensitivity": 0.8, "specificity": 0.7, "n": 100}
MATCH = {"modality": "CT", "model": "m", "request_hash": "h", "max_slices": 24, "finding": "lung_nodule",
         "question": "Is there a lung nodule?"}


def fitted(**entry):
    return {"CT": {"model": "m", "request_sha256": "h", "max_slices": 24, "findings": {"lung_nodule": ROW}} | entry}


def test_cut_off_found_only_for_the_exact_request():
    assert find_cutoff(fitted(), **MATCH) == ROW
    for key, other in [("modality", "MR"), ("model", "x"), ("request_hash", "y"), ("max_slices", 12),
                       ("finding", "emphysema"), ("question", "Is there a nodule?")]:
        assert find_cutoff(fitted(), **(MATCH | {key: other})) is None, key


@pytest.mark.parametrize("broken", [{}, {"CT": None}, {"CT": {}}, fitted(findings=None), fitted(max_slices="x"),
                                    fitted(findings={"lung_nodule": ROW | {"cutoff": None}}),
                                    fitted(findings={"lung_nodule": {"question": ROW["question"]}})])
def test_broken_cut_off_file_means_no_cut_off(broken):
    assert find_cutoff(broken, **MATCH) is None


@pytest.mark.parametrize("name", [CHAT["prompt_ct"], CHAT["prompt_mr"]])
def test_system_prompts_keep_the_safety_rules(name):
    prompt = load_template(name, ROOT / "configs" / "prompts")
    for rule in ("only from what is visible in the slices", '"slice N"', "cannot be judged",
                 "without a specific visible reason", "final diagnosis", "drugs, doses", "SLICE n of N"):
        assert rule in prompt, rule
    # The page turns "slice 27" in an answer into a link to that slice, so the model is asked to cite slices so.
    assert re.search(r'for example "slice \d+"', prompt)


def test_chat_settings_and_ready_made_questions():
    assert CHAT["max_slices"] == 24 and CHAT["max_turns"] >= 1 and set(CHAT["intro"]) == {"CT", "MR"}
    groups, questions = CHAT["question_groups"], CHAT["questions"]
    assert len({x["id"] for x in questions}) == len(questions) and len({g["id"] for g in groups}) == len(groups)
    # Groups are shared by both modalities (the page shows those with questions for the study's modality);
    # "followup" is special: the page shows it only after a complete answer, so both modalities need one.
    assert {x["group"] for x in questions} == {g["id"] for g in groups}
    assert all(x["modality"] in ("CT", "MR") for x in questions)
    assert {x["modality"] for x in questions if x["group"] == "followup"} == {"CT", "MR"}
    for text in [x["text"] for x in questions] + [g["name"] for g in groups]:
        assert set(text) == {"uz", "ru", "en"} and all(t.strip() for t in text.values())
    en = {m: " ".join(x["text"]["en"].lower() for x in questions if x["modality"] == m) for m in ("CT", "MR")}
    # A general CT question looped and missed nodules (2026-12-25): it gets a fixed text instead of the model.
    assert "what do you see" not in en["CT"] and "what do you see" in en["MR"]
    for fixed in CHAT["fixed_answers"]:
        assert set(fixed["text"]) == set(fixed["reply"]) == {"uz", "ru", "en"} and all(fixed["reply"].values())
    for word in ("nodule", "consolidation", "effusion", "emphysema", "pneumothorax", "lymph"):
        assert word in en["CT"], word
    for word in ("what do you see", "mass", "flair", "bleeding", "midline", "ventricle"):
        assert word in en["MR"], word
    for m in ("CT", "MR"):  # one tuned yes/no per finding, asked as a yes/no question
        findings = [x for x in questions if x["modality"] == m and "finding" in x]
        assert findings and len({x["finding"] for x in findings}) == len(findings)
        assert all(x["text"]["en"].startswith(("Is there", "Are there")) for x in findings)
