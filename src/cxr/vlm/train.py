"""QLoRA fine-tuning of MedGemma on Phase 2 JSONL, with CheXbert-F1 checkpoint selection.

Input: current image, prior image (when there is one), prior report, indication (the same
templates as the zero-shot baseline). Target: "FINDINGS: ...\\nIMPRESSION: ...".
Loss is computed only on the assistant turn: the prompt, images and padding are masked to
-100, so the model is not trained to reproduce its own input.
"""
import json
from collections.abc import Callable
from pathlib import Path

import torch
from transformers import TrainerCallback

from cxr.eval.metrics import evaluate
from cxr.eval.results import report_text
from cxr.vlm.infer import build_messages, predict_records

IGNORE = -100
ASSISTANT_MARKER = "<start_of_turn>model\n"  # Gemma chat template: start of the model's turn


def target_text(record: dict) -> str:
    parts = [f"FINDINGS: {record['findings']}" if record.get("findings") else "",
             f"IMPRESSION: {record['impression']}" if record.get("impression") else ""]
    return "\n".join(p for p in parts if p)


def _last_index(seq: list[int], marker: list[int]) -> int:
    """Index just past the last occurrence of marker in seq."""
    for start in range(len(seq) - len(marker), -1, -1):
        if seq[start:start + len(marker)] == marker:
            return start + len(marker)
    raise ValueError("assistant marker not found; is this a Gemma chat template?")


class ReportCollator:
    """Records -> model inputs with labels on the assistant turn only."""

    def __init__(self, processor, template: str, image_root: str | Path, system_prompt: str):
        self.processor = processor
        self.template = template
        self.image_root = image_root
        self.system_prompt = system_prompt
        self.marker = processor.tokenizer.encode(ASSISTANT_MARKER, add_special_tokens=False)

    def __call__(self, records: list[dict]) -> dict:
        conversations = [
            build_messages(r, self.template, self.image_root, self.system_prompt)
            + [{"role": "assistant", "content": [{"type": "text", "text": target_text(r)}]}]
            for r in records
        ]
        tokenizer = self.processor.tokenizer
        side, tokenizer.padding_side = tokenizer.padding_side, "right"  # training pads on the right
        try:
            batch = self.processor.apply_chat_template(
                conversations, tokenize=True, return_dict=True, return_tensors="pt", padding=True)
        finally:
            tokenizer.padding_side = side
        labels = batch["input_ids"].clone()
        for row, ids in enumerate(batch["input_ids"].tolist()):
            labels[row, : _last_index(ids, self.marker)] = IGNORE
        labels[batch["attention_mask"] == 0] = IGNORE
        batch["labels"] = labels
        return dict(batch)


def add_lora(model, r: int, alpha: int, dropout: float, target_modules: str, load_in_4bit: bool,
             gradient_checkpointing: bool):
    """Freeze the base model and attach LoRA adapters to the matched language-model layers."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if load_in_4bit:
        # Casts norms to fp32 and enables input grads so checkpointing works through 4-bit layers.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gradient_checkpointing)
    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_modules,
                        task_type="CAUSAL_LM")
    return get_peft_model(model, config)


class ValidationCallback(TrainerCallback):
    """Every N steps (and at the end): generate on val studies, score, keep the best adapter.

    Checkpoints are chosen by a clinical metric, not validation loss: loss rewards matching
    phrasing, while CheXbert F1 rewards getting the findings right.
    """

    def __init__(self, processor, val_records: list[dict], template: str, image_root: str | Path,
                 system_prompt: str, every_steps: int, out_dir: str | Path, select_metric: str,
                 labeler: Callable | None = None, batch_size: int = 4, max_new_tokens: int = 400):
        self.processor, self.val_records, self.template = processor, val_records, template
        self.image_root, self.system_prompt = image_root, system_prompt
        self.every_steps, self.out_dir, self.select_metric = every_steps, Path(out_dir), select_metric
        self.labeler, self.batch_size, self.max_new_tokens = labeler, batch_size, max_new_tokens
        self.best = float("-inf")
        self.history: list[dict] = []

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.every_steps and state.global_step % self.every_steps == 0:
            self.validate(model, state.global_step)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if not self.history or self.history[-1]["step"] != state.global_step:
            self.validate(model, state.global_step)

    def validate(self, model, step: int) -> dict:
        was_training = model.training
        model.eval()
        preds = list(predict_records(self.val_records, model, self.processor, self.template, self.image_root,
                                     self.system_prompt, self.batch_size, self.max_new_tokens))
        if was_training:
            model.train()
        hyps = [report_text(p, "both") for p in preds]
        refs = [report_text(r, "both") for r in self.val_records]
        metrics = {"step": step, **evaluate(hyps, refs, labeler=self.labeler)}
        score = metrics[self.select_metric]
        if score > self.best:
            self.best = score
            model.save_pretrained(self.out_dir / "best")
            metrics["saved_best"] = True
        self.history.append(metrics)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / "val_log.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")
        return metrics


def build_trainer(model, processor, train_records: list[dict], collator: ReportCollator, callback: ValidationCallback,
                  output_dir: str | Path, training: dict, max_steps: int = -1, use_cpu: bool = False):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported() and not use_cpu
    args = SFTConfig(
        output_dir=str(output_dir),
        learning_rate=training["learning_rate"],
        lr_scheduler_type=training["lr_scheduler_type"],
        warmup_ratio=training["warmup_ratio"],
        num_train_epochs=training["num_train_epochs"],
        max_steps=max_steps,
        per_device_train_batch_size=training["per_device_train_batch_size"],
        gradient_accumulation_steps=training["gradient_accumulation_steps"],
        gradient_checkpointing=training["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=training["max_grad_norm"],
        weight_decay=training["weight_decay"],
        logging_steps=training["logging_steps"],
        seed=training["seed"],
        bf16=bf16,
        use_cpu=use_cpu,
        save_strategy="no",            # the callback saves the best adapter by CheXbert F1
        report_to="none",
        max_length=None,               # never truncate: it could cut image tokens
        remove_unused_columns=False,   # the collator needs the raw record fields
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    return SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(train_records),
                      data_collator=collator, processing_class=processor, callbacks=[callback])
