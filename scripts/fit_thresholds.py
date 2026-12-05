"""Fit per-label classifier thresholds on VALIDATION (Youden's J vs. CheXbert labels of the
reference reports). Never run this on the test split.

    python scripts/fit_thresholds.py --data outputs/hybrid/validate_scored.jsonl
    python scripts/fit_thresholds.py --debug --data <scored fixture JSONL> --out <thresholds.json>

Input is the output of score_classifier.py. Prints one line per label (threshold, positives,
AUROC); never report text.
"""
import argparse
import json
from pathlib import Path

from cxr.eval import report_text
from cxr.hybrid import fit_thresholds, load_config

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "hybrid.yaml")
    ap.add_argument("--data", type=Path, required=True, help="scored validation JSONL")
    ap.add_argument("--out", type=Path, help="override thresholds_path")
    ap.add_argument("--device", default="cpu", help="device for CheXbert")
    ap.add_argument("--debug", action="store_true", help="first 20 records; fit any label with a positive")
    args = ap.parse_args()

    if "test" in args.data.stem.split("_"):  # thresholds are tuned on validation only
        raise SystemExit("refusing to fit thresholds on a test file: use the validation split")
    cfg = load_config(args.config)
    records = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    min_pos = cfg["min_positives"]
    if args.debug:
        records, min_pos, args.device = records[:20], 1, "cpu"

    from cxr.eval import CheXbertLabeler

    ref_rows = CheXbertLabeler(device=args.device)([report_text(r, "both") for r in records])
    fitted = fit_thresholds([r["classifier_scores"] for r in records], ref_rows, cfg["default_threshold"], min_pos)
    out = args.out or ROOT / cfg["thresholds_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fitted, indent=2) + "\n")
    print(f"{'label':28s} {'thr':>5s} {'fit':>4s} {'pos':>6s} {'auroc':>6s}")
    for label, v in fitted.items():
        auroc = f"{v['auroc']:.3f}" if v["auroc"] is not None else "-"
        print(f"{label:28s} {v['threshold']:5.2f} {'yes' if v['fitted'] else 'no':>4s} {v['n_pos']:6d} {auroc:>6s}")
    print(f"{len(records)} studies -> {out}")


if __name__ == "__main__":
    main()
