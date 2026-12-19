"""Score predicted reports against references and log a row to results/experiments.csv.

    python scripts/evaluate.py --pred preds.jsonl --ref test.jsonl --run zero-shot-p1 --config configs/vlm.yaml
    python scripts/evaluate.py --pred p.jsonl --ref r.jsonl --debug --no-clinical   # fast, CPU

JSONL rows need "study_id" and "findings"/"impression". Prints only aggregate numbers.
"""
import argparse
import json
from pathlib import Path

from cxr.eval import CheXbertLabeler, RadGraphScorer, append_result, config_hash, evaluate, load_pairs

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--run", default="unnamed", help="run name for the results row")
    ap.add_argument("--config", type=Path, help="config that produced the predictions (hashed into the row)")
    ap.add_argument("--section", choices=["both", "findings", "impression"], default="both")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "experiments.csv")
    ap.add_argument("--no-clinical", action="store_true", help="skip CheXbert/RadGraph (no model download)")
    ap.add_argument("--no-log", action="store_true", help="don't append to the results CSV")
    ap.add_argument("--debug", action="store_true", help="first 20 studies only")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ids, hyps, refs = load_pairs(args.pred, args.ref, args.section)
    if args.debug:
        ids, hyps, refs = ids[:20], hyps[:20], refs[:20]
    labeler = radgraph = None
    if not args.no_clinical:
        labeler, radgraph = CheXbertLabeler(args.device), RadGraphScorer()
    metrics = evaluate(hyps, refs, labeler=labeler, radgraph=radgraph)
    if not args.no_log:
        append_result(args.results, args.run + ("-debug" if args.debug else ""), metrics,
                      config_hash(args.config), args.section)
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, indent=1))


if __name__ == "__main__":
    main()
