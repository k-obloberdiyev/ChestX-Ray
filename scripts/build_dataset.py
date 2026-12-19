"""Build one JSONL record per study (current + prior image, prior report, indication, targets).

    python scripts/build_dataset.py --dataset iu_xray
    python scripts/build_dataset.py --dataset mimic          # run this yourself, not via Claude
    python scripts/build_dataset.py --dataset iu_xray --debug --root tests/fixtures/iu_xray --out /tmp/x

Prints counts per split and how many studies were dropped and why. Never prints report text.
"""
import argparse
from pathlib import Path

import yaml

from cxr.data.build import build_records, iu_xray_studies, mimic_studies, write_jsonl

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["mimic", "iu_xray"], required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    ap.add_argument("--root", type=Path, help="override the dataset root (and MIMIC reports root)")
    ap.add_argument("--out", type=Path, help="override <output_dir>/<dataset>")
    ap.add_argument("--debug", action="store_true", help="keep only the first 20 subjects")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    ds = cfg[args.dataset]
    root = args.root or Path(ds["root"]).expanduser()
    if args.dataset == "mimic":
        reports_root = args.root / "reports" if args.root else Path(ds["reports_root"]).expanduser()
        images = mimic_studies(root, reports_root, ds["metadata_csv"], ds["split_csv"])
    else:
        images = iu_xray_studies(root, ds["reports_csv"], ds["projections_csv"], ds["images_dir"], ds["split"], ds["seed"])

    if args.debug:
        images = images[images["subject_id"].isin(sorted(images["subject_id"].unique())[:20])]

    records, dropped = build_records(images)
    out = args.out or ROOT / cfg["output_dir"] / args.dataset
    counts = write_jsonl(records, out)
    with_prior = int(records["prior_study_id"].notna().sum())
    print(f"studies per split: {counts}")
    print(f"with a prior study: {with_prior} of {len(records)}")
    print(f"dropped: {dropped}")
    print(f"written to: {out}")


if __name__ == "__main__":
    main()
