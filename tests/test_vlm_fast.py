"""The two speed-ups of the app's MedGemma must not change its answers."""
import pytest
import torch
from PIL import Image

from cxr.vlm.chat import build_chat_messages, yes_probability
from cxr.vlm.fast import needs_half_math, remember_images, use_half_math

TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
CHAT = build_chat_messages([{"role": "user", "text": "Is there a mass?"}],
                           [("Slice 1:", Image.new("RGB", (64, 64), "gray")), ("Slice 2:", Image.new("RGB", (64, 64)))],
                           "You are a radiologist.", 1)


def logits(model, processor):
    inputs = processor.apply_chat_template(CHAT, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt")
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.inference_mode():
        return model(**inputs).logits[0, -1].float()


def test_half_math_is_as_exact_as_bfloat16():
    """Both are measured against float32: the fast path may not add more rounding than bfloat16 has anyway."""
    pytest.importorskip("transformers")
    from cxr.vlm.infer import load_vlm

    exact = logits(*load_vlm(TINY, dtype="float32", device="cpu"))
    model, processor = load_vlm(TINY, dtype="bfloat16", device="cpu")
    before = logits(model, processor)
    use_half_math(model)
    layer = model.model.language_model.layers[0]
    assert layer.mlp.up_proj.weight.dtype == torch.float16 and layer.input_layernorm.weight.dtype == torch.bfloat16
    assert {m.config._attn_implementation for m in (model.model.vision_tower, model.model.language_model)} == {"sdpa_half"}
    after = logits(model, processor)
    assert not torch.equal(after, before)  # the new path really ran
    assert (after - exact).abs().mean() <= 1.1 * (before - exact).abs().mean()
    assert 0 <= yes_probability(model, processor, CHAT, ["yes"], ["no"]) <= 1


@pytest.mark.parametrize("cuda,native,dtype,expected", [
    (True, False, torch.bfloat16, True), (True, True, torch.bfloat16, False),
    (False, False, torch.bfloat16, False), (True, False, torch.float32, False)])
def test_half_math_only_where_bfloat16_is_imitated(monkeypatch, cuda, native, dtype, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: native)
    assert needs_half_math(dtype) is expected


def test_remembered_images_are_encoded_once():
    seen = []

    def encode(image):
        seen.append(image[0, 0].item())
        return image * 2

    a, b, c = (torch.full((1, 3), float(v), dtype=torch.bfloat16) for v in (1, 2, 3))
    remembered = remember_images(encode, 2)
    with torch.inference_mode():
        for image in (a, b, a, a.clone()):
            assert torch.equal(remembered(image), image * 2)
        assert seen == [1, 2]
        remembered(c)  # pushes out b, which was used longest ago
        remembered(a)
        remembered(b)
        assert seen == [1, 2, 3, 2]
    remembered(a)  # training: always encoded
    assert seen[-1] == 1


def test_the_second_question_does_not_encode_the_slices_again(monkeypatch):
    pytest.importorskip("transformers")
    from cxr.vlm.infer import load_vlm

    model, processor = load_vlm(TINY, dtype="float32", device="cpu", remembered_images=4)
    calls, forward = [], model.model.vision_tower.forward
    monkeypatch.setattr(model.model.vision_tower, "forward", lambda *a, **k: calls.append(1) or forward(*a, **k))
    first, second = logits(model, processor), logits(model, processor)
    assert torch.equal(first, second) and len(calls) == 2  # two slices, once each
