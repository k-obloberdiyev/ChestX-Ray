"""Add classifier scores (and optionally the prompt hint) to Phase 2 JSONL records.

    python scripts/score_classifier.py --data outputs/data/mimic/validate.jsonl --dataset mimic
    python scripts/score_classifier.py --data outputs/data/mimic/test.jsonl --dataset mimic --hint
    python scripts/score_classifier.py --debug --data tests/fixtures/vlm/records.jsonl --image-root tests/fixtures

Each record gains `classifier_scores` ({CheXbert label: score}, the labels in configs/hybrid.yaml)
and, with --hint (after fit_thresholds.py), `classifier_hint` for the `prior_hint` prompt.
The output keeps every record in order, so run_baseline.py samples the same studies from it.
Prints counts only.
"""
import argparse
import json
from pathlib import Path

from cxr.classifier import load_config as load_classifier_config
from cxr.classifier import load_model, predict
from cxr.hybrid import classifier_hint, load_config, load_thresholds, map_scores

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "hybrid.yaml")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--dataset", choices=["mimic", "iu_xray"], help="image root from configs/data.yaml")
    ap.add_argument("--image-root", type=Path)
    ap.add_argument("--out", type=Path, help="default: outputs/hybrid/<data stem>_scored.jsonl")
    ap.add_argument("--hint", action="store_true", help="also write classifier_hint (needs fitted thresholds)")
    ap.add_argument("--thresholds", type=Path, help="override thresholds_path")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--debug", action="store_true", help="first 20 records on CPU")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.image_root:
        image_root = args.image_root
    elif args.dataset:
        image_root = Path(load_config(ROOT / "configs" / "data.yaml")[args.dataset]["root"]).expanduser()
    else:
        ap.error("give --dataset or --image-root")

    records = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.debug:
        records, args.device = records[:20], "cpu"
    clf_cfg = load_classifier_config()
    model = load_model(clf_cfg["weights"], args.device)
    thresholds = None
    if args.hint:
        path = args.thresholds or ROOT / cfg["thresholds_path"]
        if not path.exists():
            print(f"no thresholds at {path}; hint uses the default {cfg['default_threshold']}")
        thresholds = load_thresholds(path, list(cfg["label_map"].values()), cfg["default_threshold"])

    out = args.out or ROOT / "outputs" / "hybrid" / f"{args.data.stem}_scored.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for record in records:
            scores = map_scores(predict(image_root / record["image"], model=model, cfg=clf_cfg), cfg["label_map"])
            record = {**record, "classifier_scores": {k: round(v, 4) for k, v in scores.items()}}
            if thresholds:
                record["classifier_hint"] = classifier_hint(scores, thresholds)
            f.write(json.dumps(record) + "\n")
    print(f"scored {len(records)} studies on {len(cfg['label_map'])} labels{' with hints' if thresholds else ''} -> {out}")


if __name__ == "__main__":
    main()
