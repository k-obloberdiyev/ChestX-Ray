"""Chat about a CT or MRI volume (experimental, not validated): slices -> Gemma messages.

MedGemma 1.5 reads a CT as a series of 2D axial slices, each followed by its label (Google's CT notebook:
an instruction, then image, "SLICE 1", image, "SLICE 2", ..., then the question). We keep that layout, with
two changes so the doctor can find what the model talks about: the number is the slice's place in the full
series, 1-based like the viewer's counter, and it says how many slices the series has ("SLICE 37 of 120").
Only some slices are shown, as every image costs 256 tokens and GPU memory: slices a detector flagged (if any), then
an even spread over the organ's own slices (cxr.volume.regions.chat_slices), not over the neck or the abdomen.

The tuned yes/no works as in the X-ray chat (backend/services/xray_chat.py): P(yes) of the first answer token is
compared with a cut-off fitted on public studies, and only used for exactly the request it was fitted on. Here
that request also depends on the intro text, on the rule that chose the slices and on how many were shown, so those
are part of the match.
"""
import hashlib
import json
from collections.abc import Sequence

from PIL import Image

from cxr.vlm.chat import ANSWER_IN_ENGLISH, YES_NO, _text, build_chat_messages
from cxr.volume import Series, medgemma_rgb
from cxr.volume.regions import chat_slices

CAPTION = "SLICE {n} of {total}"


def shown_slices(series: Series, max_slices: int, focus: Sequence[int] = (), cfg: dict | None = None) -> list[int]:
    """0-based indices of the slices the model sees (the viewer's /slices/{i} numbering): `focus` first, then an even
    spread over the organ's region (cxr.volume.regions.chat_slices)."""
    return chat_slices(series, max_slices, focus, cfg)


def captioned_slices(series: Series, indices: Sequence[int], cfg: dict | None = None) -> list[tuple[str, Image.Image]]:
    """These slices, in the given order, as [(caption, RGB image)].

    CT: three HU windows in the colour channels, as MedGemma 1.5 was trained; MR: one percentile stretch for the
    whole series, grey in all channels (both from `medgemma_rgb`). Captions use the original 1-based index.
    Only pixels leave here: no description, uid or other field of the Series.
    """
    total = series.n_slices
    return [(CAPTION.format(n=i + 1, total=total), medgemma_rgb(series, i, cfg)) for i in indices]


def volume_images(series: Series, max_slices: int, cfg: dict | None = None,
                  focus: Sequence[int] = ()) -> list[tuple[str, Image.Image]]:
    """Up to max_slices slices chosen by `shown_slices`, in order, as [(caption, RGB image)]."""
    return captioned_slices(series, shown_slices(series, max_slices, focus, cfg), cfg)


def focus_line(template: str, flagged: Sequence[tuple[int, int]]) -> str:
    """The intro's line about detector findings, from 0-based (first, last) slice ranges: "slices 88-94" or
    "slice 12", several joined with "and", 1-based like the captions. "" when nothing was flagged."""
    names = [f"{a + 1}" if a == b else f"{a + 1}-{b + 1}" for a, b in sorted(set(flagged))]
    if not names:
        return ""
    many = len(names) > 1 or "-" in names[0]
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return template.format(slices=f"{'slices' if many else 'slice'} {listed}")


def volume_chat_messages(history: Sequence[dict], images: Sequence[tuple[str, Image.Image]], system_prompt: str,
                         intro: str, max_turns: int, instruction: str = ANSWER_IN_ENGLISH) -> list[dict]:
    """Conversation + slices -> Gemma chat messages.

    The slices go into the first kept question, as in the X-ray chat (so the model looks at them on every call),
    but in MedGemma's CT order: the intro, then each image followed by its caption, then the question.
    """
    messages = build_chat_messages(history, [], system_prompt, max_turns, instruction)
    slices: list[dict] = [_text(intro.strip())]
    for caption, image in images:
        slices += [{"type": "image", "image": image.convert("RGB")}, _text(caption)]
    first = messages[1]
    messages[1] = {**first, "content": slices + first["content"]}
    return messages


def volume_yes_no_messages(question: str, images: Sequence[tuple[str, Image.Image]], system_prompt: str,
                           intro: str) -> list[dict]:
    """One yes/no question about the slices, for `yes_probability`. The app and the script that fits the cut-offs
    must both use this: a cut-off for P(yes) only holds for the exact request it was fitted on."""
    return volume_chat_messages([{"role": "user", "text": question}], images, system_prompt, intro, 1, YES_NO)


def request_sha256(system_prompt: str, intro: str, slice_rule: str | None = None) -> str:
    """Fingerprint of everything fixed in a yes/no request except the question and the slices: the system prompt,
    the intro, the caption format, the yes/no instruction and the rule that chose the slices. A cut-off fitted for
    another fingerprint is not used.

    slice_rule: cxr.volume.regions.slice_rule(cfg) for region slices, which the app uses. None means the old even
    spread over the whole scan (`pick_slices`) and gives the same fingerprint as before the rule was added, so
    cut-offs fitted on even slices stay recognisable as such and never match the app's region slices.
    """
    fixed = {"system_prompt": system_prompt.strip(), "intro": intro.strip(), "caption": CAPTION, "yes_no": YES_NO}
    if slice_rule is not None:
        fixed["slice_rule"] = slice_rule
    return hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()


def find_cutoff(fitted: dict, *, modality: str, model: str, request_hash: str, max_slices: int, finding: str,
                question: str) -> dict | None:
    """The cut-off fitted for exactly this request, or None.

    fitted (configs/volume_cutoffs.json), one entry per modality:
        {"CT": {"model": "google/medgemma-1.5-4b-it", "request_sha256": <request_sha256(...)>, "max_slices": 24,
                "findings": {"lung_nodule": {"question": "Is there a lung nodule?", "cutoff": 0.93,
                                             "sensitivity": 0.8, "specificity": 0.7, "n": 120}}},
         "MR": {...}}
    """
    try:
        entry = fitted[modality]
        row = entry["findings"][finding]
        matches = (entry["model"] == model and entry["request_sha256"] == request_hash
                   and int(entry["max_slices"]) == max_slices and row["question"] == question)
        if not matches:
            return None
        for key in ("cutoff", "sensitivity", "specificity"):
            float(row[key])  # a broken entry is no cut-off
        int(row["n"])
        return row
    except (KeyError, TypeError, ValueError):
        return None
