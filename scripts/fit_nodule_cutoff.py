"""Choose the CT nodule detector's display cut-off (findings.CT.min_score) without flattering its score.

    python scripts/fit_nodule_cutoff.py --scores score_nodules.json     # from scripts/score_nodules.py, min_score 0.5
    python scripts/fit_nodule_cutoff.py --debug                         # made-up scores

Rule (configs/nodule_score.yaml, `cutoff`): the highest cut-off that keeps `keep` of the nodules found at the lowest one.
A cut-off looks too good on the scans that chose it. So the patients are split in two halves: each half is measured with
the cut-off chosen on the other, and only that sum is reported. The app then gets the cut-off chosen on everybody.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def half(patient: str) -> int:
    return int(hashlib.sha256(patient.encode()).hexdigest(), 16) % 2  # fixed, and nothing to do with the scan


def count(rows: list[dict], t: float) -> np.ndarray:
    """(nodules found, wrong marks, nodules) at cut-off t."""
    return np.array([sum((h or 0) >= t for r in rows for h in r["hits"]), sum(w >= t for r in rows for w in r["wrong"]),
                     sum(len(r["hits"]) for r in rows)])


def choose(rows: list[dict], cfg: dict) -> float:
    least = cfg["keep"] * count(rows, min(cfg["grid"]))[0]
    return max(t for t in cfg["grid"] if count(rows, t)[0] >= least)


def fit(rows: list[dict], cfg: dict, bootstrap: int) -> dict:
    """rows: {"patient", "hits": [score or None per nodule], "wrong": [scores]} per scan."""
    halves = [[r for r in rows if half(r["patient"]) == k] for k in (0, 1)]
    other = [choose(halves[1], cfg), choose(halves[0], cfg)]  # what each half is measured with
    scans: dict[str, list] = {}
    for r in rows:
        scans.setdefault(r["patient"], []).append(count([r], other[half(r["patient"])]))
    people, rng = [np.array([*np.sum(c, axis=0), len(c)]) for c in scans.values()], np.random.default_rng(0)

    def shares(some):
        found, wrong, nodules, n = np.sum(some, axis=0)
        return found / max(nodules, 1), wrong / n

    boot = [shares([people[i] for i in rng.integers(len(people), size=len(people))]) for _ in range(bootstrap)]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0).round(3).tolist()
    (found, wrong), empty = shares(people), [r for r in rows if not r["hits"]]
    return {"cutoff": choose(rows, cfg), "cutoffs_of_the_halves": other, "found": round(found, 3), "found_95": [lo[0], hi[0]],
            "wrong_per_scan": round(wrong, 3), "wrong_per_scan_95": [lo[1], hi[1]], "nodule_free_scans": len(empty),
            "nodule_free_scans_with_a_wrong_mark": sum(any(w >= other[half(r["patient"])] for w in r["wrong"]) for r in empty)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "nodule_score.yaml")
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.debug:
        rng = np.random.default_rng(0)
        rows = [{"patient": str(i), "hits": rng.uniform(0.5, 1, 2).tolist(), "wrong": rng.uniform(0.5, 1, 1).tolist()} for i in range(20)]
    elif args.scores:
        patients = json.loads((ROOT / cfg["scans"]).read_text())
        rows = [{"patient": patients[s["uid"]], **s["app"]} for s in json.loads(args.scores.read_text())["scans"]]
    else:
        ap.error("--scores or --debug is needed")
    print(json.dumps(fit(rows, cfg["cutoff"], cfg["bootstrap"]), indent=1))


if __name__ == "__main__":
    main()
