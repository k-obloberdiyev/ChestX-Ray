"""QLoRA training plumbing on CPU with a tiny random Gemma 3: label masking, LoRA placement,
two real optimizer steps, and best-adapter saving."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("peft")
pytest.importorskip("trl")

from cxr.vlm.infer import load_config, load_template, load_vlm
from cxr.vlm.train import (
    IGNORE,
    ReportCollator,
    ValidationCallback,
    _last_index,
    add_lora,
    build_trainer,
    target_text,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
RECORDS = [json.loads(line) for line in (FIXTURES / "vlm" / "records.jsonl").read_text().splitlines()]
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
TRAIN_CFG = load_config(ROOT / "configs" / "train.yaml")
TEMPLATE = load_template("prior", ROOT / "configs" / "prompts")


@pytest.fixture(scope="module")
def tiny():
    return load_vlm(TINY, dtype="float32", device="cpu")


def test_target_text():
    assert target_text(RECORDS[0]) == "FINDINGS: Left effusion has resolved.\nIMPRESSION: Resolved effusion."
    assert target_text({"findings": "", "impression": "Normal."}) == "IMPRESSION: Normal."


def test_last_index():
    assert _last_index([1, 2, 3, 1, 2, 9], [1, 2]) == 5
    with pytest.raises(ValueError):
        _last_index([1, 2, 3], [4])


def test_collator_masks_everything_but_the_answer(tiny):
    _, processor = tiny
    batch = ReportCollator(processor, TEMPLATE, FIXTURES, "sys")(RECORDS[:2])
    assert batch["pixel_values"].shape[0] == 3  # 2 images (with prior) + 1 (no prior)
    assert processor.tokenizer.padding_side == "left"  # restored for generation
    for row, record in enumerate(RECORDS[:2]):
        kept = batch["labels"][row][batch["labels"][row] != IGNORE]
        decoded = processor.tokenizer.decode(kept)
        assert decoded.startswith(target_text(record)), decoded
        assert decoded.rstrip().endswith("<end_of_turn>")  # the model learns to stop
    # padding (right side, so the shorter row ends in pad) is masked
    shorter = int(batch["attention_mask"].sum(1).argmin())
    assert (batch["labels"][shorter][batch["attention_mask"][shorter] == 0] == IGNORE).all()


def test_lora_placement_then_two_training_steps(tmp_path):
    model, processor = load_vlm(TINY, dtype="float32", device="cpu")
    lora = TRAIN_CFG["lora"]
    model = add_lora(model, lora["r"], lora["alpha"], lora["dropout"], lora["target_modules"], False, False)
    # LoRA only on the language model: the vision tower and projector stay frozen
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n and "language_model" in n for n in trainable)
    assert not any("vision_tower" in n or "multi_modal_projector" in n for n in trainable)
    targets = {n.split(".")[-1] for n, m in model.named_modules() if hasattr(m, "lora_A")}
    assert targets == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    callback = ValidationCallback(processor, RECORDS[:2], TEMPLATE, FIXTURES, "sys", every_steps=1,
                                  out_dir=tmp_path, select_metric="rouge_l", batch_size=2, max_new_tokens=4)
    training = {**TRAIN_CFG["training"], "per_device_train_batch_size": 2, "gradient_accumulation_steps": 1,
                "gradient_checkpointing": False, "logging_steps": 1}
    trainer = build_trainer(model, processor, RECORDS, ReportCollator(processor, TEMPLATE, FIXTURES, "sys"),
                            callback, tmp_path, training, max_steps=2, use_cpu=True)
    result = trainer.train()
    assert torch.isfinite(torch.tensor(result.training_loss))
    changed = [n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p, before[n])]
    assert changed, "no adapter weight moved"
    assert [h["step"] for h in callback.history] == [1, 2]
    assert (tmp_path / "best" / "adapter_config.json").exists()
    assert len((tmp_path / "val_log.jsonl").read_text().splitlines()) == 2


def test_train_script_debug(tmp_path):
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train.py"), "--debug", "--train", str(FIXTURES / "vlm" / "records.jsonl"),
         "--val", str(FIXTURES / "vlm" / "records.jsonl"), "--image-root", str(FIXTURES), "--model", TINY,
         "--out", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert "trainable parameters" in res.stdout and "best rouge_l" in res.stdout
    assert (tmp_path / "best" / "adapter_model.safetensors").exists()

    # the saved adapter loads into the baseline script for test-set generation
    out = tmp_path / "preds.jsonl"
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_baseline.py"), "--debug", "--prompt", "prior",
         "--data", str(FIXTURES / "vlm" / "records.jsonl"), "--image-root", str(FIXTURES), "--model", TINY,
         "--adapter", str(tmp_path / "best"), "--out", str(out)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    assert len(out.read_text().splitlines()) == 2
