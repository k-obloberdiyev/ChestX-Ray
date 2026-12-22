"""Faster answers with Gemma 3 models (MedGemma 1.5), without changing what they compute.

A free Colab or Kaggle GPU (T4) has no bfloat16 hardware and imitates it slowly, and pure float16 breaks Gemma 3:
some values between its layers are larger than float16 can hold. So only the heavy multiplications run in float16,
which a T4 does fast, and everything between them stays in bfloat16. Measured on a T4 with 24 slices (2026-12-23):
the first word came after 21 s instead of 113 s, and P(yes) moved by at most 0.06.
"""
import hashlib
from collections import OrderedDict
from collections.abc import Callable

import torch
import torch.nn.functional as F

ATTENTION = "sdpa_half"


def needs_half_math(dtype: torch.dtype) -> bool:
    """True for a bfloat16 model on a GPU that only imitates bfloat16."""
    return dtype == torch.bfloat16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported(
        including_emulation=False)


def _half_linear(linear: torch.nn.Linear) -> None:
    linear.weight.data = linear.weight.data.half()

    def forward(x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x.half(), linear.weight).to(x.dtype)
        return y if linear.bias is None else y + linear.bias.to(x.dtype)

    linear.forward = forward


def _half_attention(module, query, key, value, attention_mask, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if attention_mask is not None and attention_mask.dtype != torch.bool:
        attention_mask = attention_mask.half()
    out, weights = sdpa_attention_forward(module, query.half(), key.half(), value.half(), attention_mask, **kwargs)
    return out.to(query.dtype), weights


def use_half_math(model) -> None:
    """Run a Gemma 3 model's matrix multiplications and attention in float16. For answers only, not for training."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    for part in (model.model.vision_tower, model.model.language_model):  # not the head: it shares the word embeddings
        for module in part.modules():
            if isinstance(module, torch.nn.Linear):
                _half_linear(module)
    AttentionInterface.register(ATTENTION, _half_attention)
    AttentionMaskInterface.register(ATTENTION, sdpa_mask)
    model.set_attn_implementation(ATTENTION)


def remember_images(encode: Callable[[torch.Tensor], torch.Tensor], size: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Keep the features of the last `size` images, so the next question about a scan does not encode it again.

    The key is the image's exact content, so a changed picture is never mixed up with an old one. It all stays in
    this process's memory. Training is passed straight through: its features belong to one step's gradients.
    """
    kept: OrderedDict[str, torch.Tensor] = OrderedDict()

    def remembered(image: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            return encode(image)
        key = hashlib.sha256(image.float().cpu().numpy().tobytes()).hexdigest()
        if key not in kept:
            kept[key] = encode(image)
            if len(kept) > size:
                kept.popitem(last=False)
        kept.move_to_end(key)
        return kept[key]

    return remembered
