"""Flag disagreements between draft reports and the classifier, and measure the flags.

    python scripts/check_consistency.py --pred outputs/preds/test_prior.jsonl --data outputs/hybrid/test_scored.jsonl
    python scripts/check_consistency.py --debug --pred <pred JSONL> --data <scored JSONL> --out <flags.jsonl>

--pred: run_baseline.py output. --data: score_classifier.py output for the same split (holds
the reference reports and classifier scores). Writes one line of flags per study and prints a
summary: how many studies are flagged, flag precision (the reference sides with the
classifier) and error recall (draft errors that got a flag). Never prints report text.
"""
import argparse
import json
from pathlib import Path

from cxr.eval import report_text
from cxr.hybrid import check, load_config, load_thresholds, summarize

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "hybrid.yaml")
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="scored JSONL with references")
    ap.add_argument("--thresholds", type=Path, help="override thresholds_path")
    ap.add_argument("--out", type=Path, help="default: outputs/hybrid/<pred stem>_flags.jsonl")
    ap.add_argument("--device", default="cpu", help="device for CheXbert")
    ap.add_argument("--debug", action="store_true", help="first 20 predictions on CPU")
    args = ap.parse_args()

    cfg = load_config(args.config)
    preds = read_jsonl(args.pred)
    if args.debug:
        preds, args.device = preds[:20], "cpu"
    data = {r["study_id"]: r for r in read_jsonl(args.data)}
    missing = [p["study_id"] for p in preds if p["study_id"] not in data]
    if missing:
        raise SystemExit(f"{len(missing)} predictions have no scored record (first: {missing[0]})")
    refs = [data[p["study_id"]] for p in preds]
    labels = list(cfg["label_map"].values())
    thresholds = load_thresholds(args.thresholds or ROOT / cfg["thresholds_path"], labels, cfg["default_threshold"])

    from cxr.eval import CheXbertLabeler

    labeler = CheXbertLabeler(device=args.device)
    hyp_rows = labeler([report_text(p, "both") for p in preds])
    ref_rows = labeler([report_text(r, "both") for r in refs])
    flags = [check(r["classifier_scores"], row, thresholds) for r, row in zip(refs, hyp_rows, strict=True)]

    out = args.out or ROOT / "outputs" / "hybrid" / f"{args.pred.stem}_flags.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.writelines(json.dumps({"study_id": p["study_id"], "flags": fl}) + "\n" for p, fl in zip(preds, flags))
    print(json.dumps(summarize(flags, hyp_rows, ref_rows, labels), indent=2))
    print(f"flags -> {out}")


if __name__ == "__main__":
    main()
