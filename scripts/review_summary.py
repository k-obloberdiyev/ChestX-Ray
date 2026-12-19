"""Summarise a filled-in review: per system, mean overall rating and error rates.

    python scripts/review_summary.py --dir outputs/review/<packet>

Joins ratings.csv (from the reviewer) with key.csv (kept back) and prints one JSON object per
system. Blank cells are skipped, so a partly filled form still summarises.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def yes_rate(values: pd.Series) -> float | None:
    """Share of "y" among the y/n answers; "na" and blanks are skipped."""
    v = values.astype(str).str.strip().str.lower()
    v = v[v.isin(["y", "n"])]
    return round(float((v == "y").mean()), 3) if len(v) else None


def summarize(ratings: pd.DataFrame, key: pd.DataFrame) -> dict[str, dict]:
    df = ratings.merge(key, on=["case", "draft"], validate="one_to_one")
    out = {}
    for system, g in df.groupby("system"):
        overall = pd.to_numeric(g["overall"], errors="coerce").dropna()
        errors = pd.to_numeric(g["significant_errors"], errors="coerce").dropna()

        out[str(system)] = {
            "rated": len(overall),
            "overall_mean": round(float(overall.mean()), 2) if len(overall) else None,
            "acceptable_rate": round(float((overall >= 4).mean()), 3) if len(overall) else None,  # trivial or no edits
            "significant_errors_mean": round(float(errors.mean()), 2) if len(errors) else None,
            "missed_finding_rate": yes_rate(g["missed_finding"]),
            "false_finding_rate": yes_rate(g["false_finding"]),
            "prior_comparison_correct_rate": yes_rate(g["prior_comparison"]),
            "flags_useful_rate": yes_rate(g["flags_useful"]),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="the export_review.py output folder")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "review.yaml", help="unused; for symmetry")
    ap.add_argument("--debug", action="store_true", help="no-op: the summary is already CPU-only and small")
    args = ap.parse_args()
    ratings = pd.read_csv(args.dir / "ratings.csv", dtype=str, keep_default_na=False)
    key = pd.read_csv(args.dir / "key.csv", dtype=str)
    print(json.dumps(summarize(ratings, key), indent=2))


if __name__ == "__main__":
    main()
