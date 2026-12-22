"""Check the UTSW-Glioma files and fix the train / validation / test split, before any training.

    python scripts/prepare_mri_data.py --data-root <UTSW-Glioma> --out <dir>
    python scripts/prepare_mri_data.py --debug --data-root <UTSW-Glioma> --out <dir>

Writes cases.csv (one row per patient: files, tumour volume, hand-corrected against automatic mask) and split.json.
Validation and test hold only patients with a hand-corrected mask; commit split.json as configs/mri_seg_split.json.
"""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from cxr.volume import load_config
from cxr.volume.segment import dice, manual_mask, read_flair, read_nifti, same_grid

ROOT = Path(__file__).resolve().parent.parent


def check_case(folder: Path, cfg: dict) -> dict:
    d, row = cfg["data"], {"case": folder.name, "problem": "", "manual": False}
    try:
        flair_paths, auto_path = [folder / name for name in d["flair"]], folder / d["auto_mask"]
        manual_path = manual_mask(folder, cfg)
        row["manual"] = manual_path is not None
        if not all(same_grid(p, flair_paths[0]) for p in [*flair_paths[1:], auto_path]):
            raise ValueError("the files are not on one grid")
        flair, spacing = read_flair(folder, cfg), read_nifti(flair_paths[0])[1]
        ml = float(np.prod(spacing)) / 1000
        row.update(shape="x".join(map(str, flair.shape)), spacing="x".join(f"{s:.2f}" for s in spacing),
                   brain_ml=round(float((flair > 0).sum()) * ml, 1))
        auto = read_nifti(auto_path)[0]
        row.update(auto_labels=" ".join(map(str, np.unique(auto).astype(int))), auto_ml=round((auto > 0).sum() * ml, 1))
        mask = auto > 0
        if manual_path:
            manual = read_nifti(manual_path)[0]
            mask = manual > 0
            row.update(manual_file=manual_path.name, manual_labels=" ".join(map(str, np.unique(manual).astype(int))),
                       manual_ml=round(mask.sum() * ml, 1), dice_manual_auto=round(dice(mask, auto > 0), 4))
        if not mask.any():
            raise ValueError("empty tumour mask")
        row["mask_outside_brain"] = round(float((mask & (flair <= 0)).sum() / mask.sum()), 4)
        if row["mask_outside_brain"] > d["max_outside_brain"]:
            raise ValueError(f"{row['mask_outside_brain']:.0%} of the mask is on empty scan")
        if manual_path is None and row["auto_ml"] < d["min_auto_ml"]:
            raise ValueError(f"automatic mask of only {row['auto_ml']} ml")
    except Exception as e:  # noqa: BLE001 -- a broken patient is listed and left out, not fatal
        row["problem"] = f"{type(e).__name__}: {e}"
    return row


def make_split(cases: pd.DataFrame, s: dict) -> dict[str, list[str]]:
    """Seeded, by patient: test and validation from the hand-corrected patients, everyone else trains."""
    ok = cases[cases["problem"] == ""]
    manual = sorted(ok.loc[ok["manual"], "case"])
    if len(manual) <= s["test"] + s["val"]:
        raise SystemExit(f"only {len(manual)} hand-corrected patients: too few for test and validation")
    random.Random(s["seed"]).shuffle(manual)
    held = manual[:s["test"] + s["val"]]
    return {"train": sorted(set(ok["case"]) - set(held)), "val": sorted(held[s["test"]:]),
            "test": sorted(held[:s["test"]])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "mri_seg.yaml")
    ap.add_argument("--data-root", type=Path, required=True, help="folder with one folder per patient")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--debug", action="store_true", help="first 20 patients")
    args = ap.parse_args()

    cfg = load_config(args.config)
    folders = sorted(p for p in args.data_root.iterdir() if p.is_dir())
    if args.debug:
        folders, cfg["split"] = folders[:20], {**cfg["split"], **cfg["debug"]["split"]}
    with ProcessPoolExecutor(args.workers) as pool:
        cases = pd.DataFrame(pool.map(partial(check_case, cfg=cfg), folders))
    split = make_split(cases, cfg["split"])
    args.out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out / "cases.csv", index=False)
    (args.out / "split.json").write_text(json.dumps(split, indent=1) + "\n")

    print(f"{len(cases)} patients, {int(cases['manual'].sum())} hand-corrected, {(cases['problem'] != '').sum()} left out")
    for _, r in cases[cases["problem"] != ""].iterrows():
        print(f"  {r['case']}: {r['problem']}")
    print("split:", {k: len(v) for k, v in split.items()})
    for col in ("shape", "spacing", "auto_labels", "manual_labels", "manual_file"):
        print(col, cases[col].value_counts().head(6).to_dict())
    print(cases[["brain_ml", "auto_ml", "manual_ml", "dice_manual_auto", "mask_outside_brain"]]
          .describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_string())


if __name__ == "__main__":
    main()
