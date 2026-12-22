"""Score the brain tumour check exactly as the app runs it (rules: score: and app_check: in configs/mri_seg.yaml).

    python scripts/score_tumour_app.py run --healthy <dir> --shard 0/2 --out marks_0.json    # needs the weights
    python scripts/score_tumour_app.py run --outside <dir> --out marks_outside.json
    python scripts/score_tumour_app.py report marks_*.json --out app_check.json

`run` keeps every mark of 0.05 ml or more, so `report` can choose the smallest size on the tuning people and apply it once
to the 60 test people and the patients. Folders as for scripts/score_mri.py. --debug: 2 scans.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from cxr.volume import Series, load_config, tumour
from cxr.volume.segment import read_nifti

ROOT = Path(__file__).resolve().parent.parent


def marks(flair: Path, truth: Path | None, vcfg: dict, cfg: dict) -> list[dict]:
    """Every mark of the check on one whole head; for a patient also whether it sits on the tumour."""
    vol, spacing = read_nifti(flair)
    series = Series("", "MR", "flair", "", vol.astype(np.float32), spacing, "nifti")
    items = tumour.find(series, {**vcfg["tumour"], "min_volume_ml": min(cfg["score"]["min_ml"]), "max_items": None})
    if truth is None:
        return [{"ml": i["volume_ml"]} for i in items]
    away = ndimage.distance_transform_edt(read_nifti(truth)[0] == 0, sampling=spacing)
    return [{"ml": i["volume_ml"], "hit": bool(away[tuple(i["center"])] <= cfg["app_check"]["hit_mm"])} for i in items]


def shown(items: list[dict], ml: float, max_items: int) -> list[dict]:
    """What the app lists: marks of at least `ml`, largest first, at most `max_items`."""
    return sorted((i for i in items if i["ml"] >= ml), key=lambda i: -i["ml"])[:max_items]


def report(healthy: dict, patients: dict, split: dict, own_ml: float, max_items: int, s: dict) -> dict:
    """Smallest size from the tuning people (never under the app's own), then everything else once with it."""
    def alarms(ids, ml):
        return sum(bool(shown(healthy[p], ml, max_items)) for p in ids)

    limit = s["max_false_alarms"]
    sizes = [z for z in s["min_ml"] if z >= own_ml]
    ml = next((z for z in sizes if alarms(split["tune"], z) <= limit * len(split["tune"])), None)
    out = {"tuning_alarms_by_ml": {str(z): alarms(split["tune"], z) for z in s["min_ml"]}, "min_volume_ml": ml}
    if ml is None:
        return {**out, "passes": False}
    rows = [shown(i, ml, max_items) for i in patients.values()]
    test = alarms(split["test"], ml)
    return {**out, "tune": len(split["tune"]), "test": len(split["test"]), "test_alarms": test,
            "patients": len(rows), "found": sum(any(i["hit"] for i in r) for r in rows),
            "wrong_marks_per_patient": round(sum(not i["hit"] for r in rows for i in r) / max(1, len(rows)), 2),
            "passes": test <= limit * len(split["test"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "mri_seg.yaml")
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("files", nargs="*", type=Path, help="report: the files run wrote")
    ap.add_argument("--healthy", type=Path)
    ap.add_argument("--outside", type=Path)
    ap.add_argument("--shard", default="0/1", help="run: this part of the scans, e.g. 0/2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    cfg, vcfg = load_config(args.config), load_config()

    if args.stage == "run":
        k, n = map(int, args.shard.split("/"))
        rows = {"healthy": {}, "patients": {}}
        for kind, folder in (("healthy", args.healthy), ("patients", args.outside)):
            scans = sorted(folder.glob("*_flair.nii.gz"))[k::n] if folder else []
            for f in scans[:2] if args.debug else scans:
                c = f.name.removesuffix("_flair.nii.gz")
                rows[kind][c] = marks(f, folder / f"{c}_tumour.nii.gz" if kind == "patients" else None, vcfg, cfg)
                print(c, rows[kind][c], flush=True)
        args.out.write_text(json.dumps(rows) + "\n")
        return

    from score_mri import split_healthy  # the same 25 and 60 people as for the outline scores

    parts = [json.loads(f.read_text()) for f in args.files]
    healthy, patients = ({c: r for p in parts for c, r in p[key].items()} for key in ("healthy", "patients"))
    split = split_healthy(list(healthy), cfg["score"])
    t = vcfg["tumour"]
    result = report(healthy, patients, split, t["min_volume_ml"], t["max_items"], cfg["score"])
    args.out.write_text(json.dumps({"summary": result, "healthy": healthy, "patients": patients}, indent=1) + "\n")
    print(json.dumps(result), "Research only, not for clinical use.")


if __name__ == "__main__":
    main()
