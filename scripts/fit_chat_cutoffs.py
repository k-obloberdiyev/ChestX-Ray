"""Where should MedGemma's "yes" begin? Fit one cut-off per finding from chat_eval.py results.

    python scripts/chat_eval.py --split train    --yes-no-only --n-per-class 60 --out <a>   (GPU)
    python scripts/chat_eval.py --split validate --yes-no-only --n-per-class 40 --out <b>   (GPU)
    python scripts/fit_chat_cutoffs.py --fit <a> --check <b>                                (CPU, seconds)

MedGemma ranks X-rays with atelectasis above those without it (AUC 0.79), yet gives nearly all of them
P(yes) > 0.5, so it always answers "yes". Moving the cut-off needs no training. A cut-off always looks
good on the X-rays it was fitted on, so it is measured on others, and it is kept only if it beats 0.5
there. --debug: accepts single examples, to check the script on a debug run of chat_eval.py.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from cxr.hybrid import youden_threshold
from cxr.vlm.infer import load_config, load_template

ROOT = Path(__file__).resolve().parent.parent


def rates(rows: pd.DataFrame, cutoff: float) -> tuple[float, float]:
    """(sensitivity, specificity) when P(yes) >= cutoff counts as a yes."""
    yes = rows["p_yes"] >= cutoff
    return float(yes[rows["label"] == 1].mean()), float((~yes[rows["label"] == 0]).mean())


def fit_cutoffs(fit: pd.DataFrame, check: pd.DataFrame, min_positives: int) -> tuple[dict, dict]:
    """({finding: cut-off kept}, {finding: what was measured, or why it was dropped})."""
    if set(fit["study_id"]) & set(check["study_id"]):
        raise ValueError("some X-rays are in both sets: the check would not be fair")
    kept, report = {}, {}
    for finding, rows in fit.groupby("finding", sort=False):
        held = check[check["finding"] == finding]
        fewest = min(int((part["label"] == y).sum()) for part in (rows, held) for y in (0, 1))
        if fewest < min_positives:
            report[finding] = {"dropped": f"too few X-rays ({fewest}) to fit and check"}
            continue
        cutoff = youden_threshold(rows["label"], rows["p_yes"])
        sens, spec = rates(held, cutoff)
        tuned, plain = (sens + spec) / 2, sum(rates(held, 0.5)) / 2
        report[finding] = {"cutoff": cutoff, "at_0.5": round(plain, 3), "tuned": round(tuned, 3), "n": len(held)}
        if tuned <= plain:
            report[finding]["dropped"] = "not better than 0.5 on new X-rays"
            continue
        kept[finding] = {"cutoff": cutoff, "sensitivity": round(sens, 3), "specificity": round(spec, 3), "n": len(held)}
    return kept, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "chat.yaml")
    ap.add_argument("--fit", type=Path, required=True, help="chat_eval.py output folder to fit on")
    ap.add_argument("--check", type=Path, required=True, help="chat_eval.py output folder to measure on")
    ap.add_argument("--out", type=Path, default=ROOT / "configs" / "chat_cutoffs.json")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    fit_run, check_run = (json.loads((d / "results.json").read_text()) for d in (args.fit, args.check))
    if fit_run["model"] != check_run["model"]:
        raise SystemExit("the two runs used different models")
    if "test" in (fit_run["split"], check_run["split"]):
        raise SystemExit("the test split is kept for final numbers: use train and validate")
    kept, report = fit_cutoffs(*(pd.read_csv(d / "yes_no.csv") for d in (args.fit, args.check)),
                               1 if args.debug else cfg["eval"]["min_per_class"])
    prompt = load_template(cfg["prompt"], ROOT / load_config(ROOT / "configs" / "vlm.yaml")["prompt_dir"]).strip()
    out = {
        "model": fit_run["model"],
        # A cut-off only holds for the wording it was fitted on, so the app compares these before using it.
        "system_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "findings": {f: {"question": cfg["eval"]["findings"][f]["question"], **v} for f, v in kept.items()},
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("Balanced accuracy on X-rays the cut-off was not fitted on (0.50 = guessing):")
    for finding, r in report.items():
        numbers = f"cut-off {r['cutoff']:.4f}: {r['at_0.5']:.2f} -> {r['tuned']:.2f} (n={r['n']})  " if "cutoff" in r else ""
        print(f"  {finding:17s} {numbers}{'DROPPED: ' + r['dropped'] if 'dropped' in r else 'kept'}")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
