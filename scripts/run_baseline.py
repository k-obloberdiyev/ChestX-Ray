"""Zero-shot MedGemma baseline: draft reports for a seeded sample of studies -> prediction JSONL.

    python scripts/run_baseline.py --prompt current --data outputs/data/mimic/test.jsonl --dataset mimic
    python scripts/run_baseline.py --prompt prior ...  /  --prompt boxes ...
    python scripts/run_baseline.py --debug --prompt prior --data tests/fixtures/vlm/records.jsonl \
        --image-root tests/fixtures --model trl-internal-testing/tiny-Gemma3ForConditionalGeneration

Fine-tuned (Phase 5): add --adapter <train output_dir>/best and score it with --run ft-<prompt>.

Then score it: python scripts/evaluate.py --pred <out> --ref <data> --run zs-<prompt> --config configs/vlm.yaml
Prints counts only, never report text.
"""
import argparse
import json
import random
from pathlib import Path

from cxr.vlm.infer import load_config, load_template, load_vlm, predict_records

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "vlm.yaml")
    ap.add_argument("--prompt", required=True, help="template name in prompt_dir: current | prior | boxes")
    ap.add_argument("--data", type=Path, required=True, help="Phase 2 JSONL (e.g. the test split)")
    ap.add_argument("--dataset", choices=["mimic", "iu_xray"], help="image root from configs/data.yaml")
    ap.add_argument("--image-root", type=Path, help="override the image root")
    ap.add_argument("--out", type=Path, help="default: outputs/preds/<data stem>_<prompt>.jsonl")
    ap.add_argument("--model", help="override model_id (e.g. a tiny test model)")
    ap.add_argument("--adapter", type=Path, help="LoRA adapter folder from scripts/train.py (its best/)")
    ap.add_argument("--device", help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--debug", action="store_true", help="2 samples, float32 on CPU")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.image_root:
        image_root = args.image_root
    elif args.dataset:
        data_cfg = load_config(ROOT / "configs" / "data.yaml")
        image_root = Path(data_cfg[args.dataset]["root"]).expanduser()
    else:
        ap.error("give --dataset or --image-root")

    records = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    n = min(2 if args.debug else cfg["n_samples"], len(records))
    # Same seed -> same studies for every prompt, so the baselines are directly comparable.
    records = sorted(random.Random(cfg["seed"]).sample(records, n), key=lambda r: r["study_id"])

    model, processor = load_vlm(
        args.model or cfg["model_id"],
        dtype="float32" if args.debug else cfg["dtype"],
        load_in_4bit=cfg["load_in_4bit"] and not args.debug,
        device="cpu" if args.debug else args.device,
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter)).eval()
    template = load_template(args.prompt, ROOT / cfg["prompt_dir"])
    out = args.out or ROOT / "outputs" / "preds" / f"{args.data.stem}_{args.prompt}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    written = with_boxes = 0
    with open(out, "w") as f:
        for pred in predict_records(records, model, processor, template, image_root, cfg["system_prompt"],
                                    cfg["batch_size"], cfg["max_new_tokens"], cfg["do_sample"]):
            f.write(json.dumps({**pred, "prompt": args.prompt}) + "\n")
            f.flush()
            written += 1
            with_boxes += bool(pred["boxes"])
    print(f"wrote {written} predictions ({with_boxes} with boxes) to {out}")


if __name__ == "__main__":
    main()
