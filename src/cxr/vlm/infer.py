"""MedGemma inference: prompt templates -> chat messages with 1-2 images -> draft report.

A template is plain text with str.format placeholders {indication} and {prior_report}, and the
markers <current_image> / <prior_image> where the images go. If a study has no prior, the
prior image marker becomes a short note and the prior report "None.", so the same template
works for every study.
"""
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
import yaml
from PIL import Image

from cxr.data.sections import parse_report
from cxr.vlm.fast import needs_half_math, remember_images, use_half_math

IMAGE_MARKERS = re.compile(r"(<current_image>|<prior_image>)")


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_template(name: str, prompt_dir: str | Path) -> str:
    return (Path(prompt_dir) / f"{name}.txt").read_text()


def build_messages(record: dict, template: str, image_root: str | Path, system_prompt: str) -> list[dict]:
    """One study -> Gemma chat messages. Images are opened as RGB PIL images."""
    root = Path(image_root)
    has_prior = bool(record.get("prior_image"))
    text = template.format(
        indication=record.get("indication") or "Not provided.",
        prior_report=(record.get("prior_report") or "None.") if has_prior else "None.",
        classifier_hint=record.get("classifier_hint") or "Not available.",  # only prior_hint.txt uses it
    )
    content: list[dict] = []
    for part in IMAGE_MARKERS.split(text):
        if part == "<current_image>":
            content.append({"type": "image", "image": Image.open(root / record["image"]).convert("RGB")})
        elif part == "<prior_image>":
            if has_prior:
                content.append({"type": "image", "image": Image.open(root / record["prior_image"]).convert("RGB")})
            else:
                content.append({"type": "text", "text": "(no prior study available)"})
        elif part.strip():
            content.append({"type": "text", "text": part.strip()})
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt.strip()}]},
        {"role": "user", "content": content},
    ]


def parse_output(text: str) -> dict:
    """Model text -> {"findings", "impression", "boxes"}.

    Tolerates markdown (**FINDINGS:**, ### Impression) and lower/title-case headers. If the model
    ignored the format entirely, everything goes into findings so nothing is silently lost.
    """
    clean = re.sub(r"[*#]+", "", text)
    clean = re.sub(r"(?im)^\s*(findings|impression|boxes)\s*:", lambda m: m.group(1).upper() + ":", clean)
    # MedGemma often starts the impression on the same line, right after the last finding
    clean = re.sub(r"(?<=[.!?])[ \t]+(FINDINGS|IMPRESSION):", r"\n\1:", clean)
    boxes = None
    if "BOXES:" in clean:
        clean, _, box_text = clean.partition("BOXES:")
        boxes = _parse_boxes(box_text)
    sections = parse_report(clean)
    findings, impression = sections["findings"], sections["impression"]
    if not findings and not impression:
        findings = " ".join(clean.split())
    return {"findings": findings, "impression": impression, "boxes": boxes}


def _parse_boxes(text: str) -> list[dict]:
    """Keep only well-formed {"label": str, "box_2d": [4 numbers in 0..1000]} items."""
    start, end = text.find("["), text.rfind("]")
    try:
        items = json.loads(text[start:end + 1]) if start >= 0 and end > start else []
    except json.JSONDecodeError:
        return []
    boxes = []
    for item in items if isinstance(items, list) else []:
        box = item.get("box_2d") if isinstance(item, dict) else None
        if (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in box)
                and isinstance(item.get("label"), str)):
            boxes.append({"label": item["label"], "box_2d": [float(v) for v in box]})
    return boxes


def load_vlm(model_id: str, dtype: str = "bfloat16", load_in_4bit: bool = False, device: str | None = None,
             device_map: str | None = None, max_memory: dict | None = None, image_tokens: int | None = None,
             half_math: bool = False, remembered_images: int = 0):
    """(model, processor) ready for batched generation. half_math and remembered_images: see cxr.vlm.fast."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {"dtype": getattr(torch, dtype)}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        # NF4 weights with bf16 compute: ~4x smaller than bf16, small quality cost.
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(torch, dtype))
        kwargs["device_map"] = {"": 0}
    elif device_map:
        # "auto" spreads the layers over every visible GPU: a model too big for one GPU (MedGemma 2 E4B,
        # 16 GB in bf16) fits on two 15 GB T4s. Each step then passes activations from GPU to GPU.
        kwargs["device_map"] = device_map
        if max_memory:
            # Cap per GPU so the first one keeps room for the image encoder's attention, which runs there.
            kwargs["max_memory"] = max_memory
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    if "device_map" not in kwargs:
        model = model.to(device)
    if model.config.model_type == "gemma3":
        # Gemma 3 encodes all images of a request in one batch. On a T4 the encoder's attention then needs about 1 GB
        # per image, so 24 CT slices never fit. One at a time gives the same features and needs 1 GB in total.
        encode = model.model.get_image_features
        if remembered_images:
            encode = remember_images(encode, remembered_images)
        model.model.get_image_features = lambda pixel_values: torch.cat([encode(p[None]) for p in pixel_values])
        # Not with a device map or 4 bits: those put their own code around the same layers
        if half_math and "device_map" not in kwargs and needs_half_math(model.dtype):
            use_half_math(model)
    processor = AutoProcessor.from_pretrained(model_id)
    if image_tokens:
        # Gemma 4 / MedGemma 2 cut each image into a chosen number of tokens (70 to 1120). More tokens
        # show more detail, but the encoder's attention memory grows with the square of the patch count.
        if not hasattr(processor.image_processor, "max_soft_tokens"):
            raise ValueError(f"{model_id} has a fixed number of image tokens; set image_tokens to null")
        processor.image_processor.max_soft_tokens = image_tokens
    # Decoder-only batching: pad on the left so every prompt ends right where generation starts.
    processor.tokenizer.padding_side = "left"
    return model.eval(), processor


def generate(model, processor, batch: list[list[dict]], max_new_tokens: int, do_sample: bool = False) -> list[str]:
    inputs = processor.apply_chat_template(
        batch, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True,
    ).to(model.device)
    for key, value in inputs.items():  # image tensors in the model's dtype; their names differ per model
        if torch.is_floating_point(value):
            inputs[key] = value.to(model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=do_sample)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def predict_records(
    records: Iterable[dict], model, processor, template: str, image_root: str | Path, system_prompt: str,
    batch_size: int, max_new_tokens: int, do_sample: bool = False,
) -> Iterator[dict]:
    """Yield one prediction per record: study_id, findings, impression, boxes, raw text."""
    records = list(records)
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        texts = generate(model, processor, [build_messages(r, template, image_root, system_prompt) for r in chunk],
                         max_new_tokens, do_sample)
        for record, text in zip(chunk, texts):
            yield {"study_id": record["study_id"], **parse_output(text), "raw": text}
