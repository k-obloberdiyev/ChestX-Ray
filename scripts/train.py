"""QLoRA fine-tune MedGemma on Phase 2 JSONL; keep the adapter with the best validation CheXbert F1.

    python scripts/train.py --train outputs/data/mimic/train.jsonl --val outputs/data/mimic/validate.jsonl --dataset mimic
    python scripts/train.py --debug --train tests/fixtures/vlm/records.jsonl --val tests/fixtures/vlm/records.jsonl \
        --image-root tests/fixtures --model trl-internal-testing/tiny-Gemma3ForConditionalGeneration

--debug: 2 optimizer steps on CPU in float32, validation on 2 studies scored by ROUGE-L (no
CheXbert download). Prints metrics only, never report text.
"""
import argparse
import json
import random
from pathlib import Path

from cxr.vlm.infer import load_config, load_template, load_vlm
from cxr.vlm.train import ReportCollator, ValidationCallback, add_lora, build_trainer

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "train.yaml")
    ap.add_argument("--vlm-config", type=Path, default=ROOT / "configs" / "vlm.yaml")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--dataset", choices=["mimic", "iu_xray"])
    ap.add_argument("--image-root", type=Path)
    ap.add_argument("--model", help="override model_id")
    ap.add_argument("--out", type=Path, help="override output_dir")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg, vlm = load_config(args.config), load_config(args.vlm_config)
    tr = cfg["training"]
    if args.image_root:
        image_root = args.image_root
    elif args.dataset:
        image_root = Path(load_config(ROOT / "configs" / "data.yaml")[args.dataset]["root"]).expanduser()
    else:
        ap.error("give --dataset or --image-root")

    rng = random.Random(tr["seed"])
    train = read_jsonl(args.train)
    train = [r for r in train if r.get("findings") or r.get("impression")]
    if cfg["max_train_samples"] and len(train) > cfg["max_train_samples"]:
        train = rng.sample(train, cfg["max_train_samples"])
    val = read_jsonl(args.val)
    val = sorted(random.Random(tr["seed"]).sample(val, min(cfg["val_samples"], len(val))), key=lambda r: r["study_id"])

    load_in_4bit = tr["load_in_4bit"] and not args.debug
    model, processor = load_vlm(args.model or vlm["model_id"], dtype="float32" if args.debug else vlm["dtype"],
                                load_in_4bit=load_in_4bit, device="cpu" if args.debug else None)
    # load_vlm encodes images one by one to save memory, through a function tied to this copy of the model. With two GPUs
    # the trainer copies the model, so training uses the library's own function.
    model.model.__dict__.pop("get_image_features", None)
    lora = cfg["lora"]
    model = add_lora(model, lora["r"], lora["alpha"], lora["dropout"], lora["target_modules"], load_in_4bit,
                     tr["gradient_checkpointing"])
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    template = load_template(cfg["prompt"], ROOT / vlm["prompt_dir"])
    out_dir = args.out or ROOT / cfg["output_dir"]
    if args.debug:
        val, labeler, select, every, max_steps = val[:2], None, "rouge_l", 1, 2
        tr = {**tr, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 1, "logging_steps": 1,
              "gradient_checkpointing": False}
    else:
        from cxr.eval import CheXbertLabeler

        labeler, select, every, max_steps = CheXbertLabeler(), "chexbert_f1_micro14", cfg["eval_every_steps"], -1
    callback = ValidationCallback(processor, val, template, image_root, vlm["system_prompt"], every, out_dir, select,
                                  labeler=labeler, batch_size=vlm["batch_size"],
                                  max_new_tokens=8 if args.debug else vlm["max_new_tokens"])
    collator = ReportCollator(processor, template, image_root, vlm["system_prompt"])
    trainer = build_trainer(model, processor, train, collator, callback, out_dir, tr, max_steps=max_steps,
                            use_cpu=args.debug)
    trainer.train()
    print(f"train studies: {len(train)}, val studies: {len(val)}")
    print(f"best {select}: {callback.best:.4f}; adapter in {out_dir / 'best'}")


if __name__ == "__main__":
    main()
