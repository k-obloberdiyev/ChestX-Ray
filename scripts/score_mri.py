"""Score a FLAIR tumour model on patients with tumours and on healthy people (rules: score: in configs/mri_seg.yaml).

    python scripts/score_mri.py --stage tune --model ours --weights best.pt --data-root <UTSW> --healthy <dir> --out <dir>
    python scripts/score_mri.py --stage test ...the same...    # once: needs tune_<model>.json, refuses to run again

`tune` uses the validation patients and the tuning people to fix the smallest tumour size worth reporting; `test`
scores the test patients and the other healthy people with it. --healthy holds <id>_flair.nii.gz (whole head) and
<id>_brain.nii.gz (SynthStrip mask). Raidionics gets the whole head, as it was built for, and only what lies in the
brain mask counts (its own rule); our model gets the brain only. --debug: 3 patients and 3 people.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy import ndimage

from cxr.volume import Series, load_config
from cxr.volume.segment import dice, manual_mask, read_flair, read_nifti

ROOT = Path(__file__).resolve().parent.parent


def predictor(args, cfg: dict):
    """f(whole scan, brain mask, spacing) -> tumour mask."""
    if args.model == "ours":
        import torch

        from cxr.volume.segment import UNet, predict

        saved = torch.load(args.weights, map_location="cpu", weights_only=True)
        model = UNet(cfg)
        model.load_state_dict(saved["model"])
        model.eval().to("cuda" if torch.cuda.is_available() and not args.debug else "cpu")
        return lambda vol, brain, sp: predict(model, np.where(brain, vol, 0), sp, cfg) >= saved["threshold"]
    from cxr.volume import tumour  # Raidionics (Part M)

    tcfg = tumour.tumour_config()
    session = tumour._session(str(tumour._model_path(tcfg, "FLAIR")), tcfg["threads"])
    return lambda vol, brain, sp: brain & (tcfg["threshold"] <= tumour.probability(
        Series("", "MR", "", "", vol.astype(np.float32), sp, "nifti"), session, tcfg))


def measure(pred: np.ndarray, truth: np.ndarray | None, spacing, sizes: list[float]) -> dict:
    """For each smallest size: {"alarm": anything left} for a healthy person, {"dice", "found"} for a patient."""
    labels, _ = ndimage.label(pred, structure=np.ones((3, 3, 3), bool))
    ml = np.bincount(labels.ravel()) * float(np.prod(spacing)) / 1000
    ml[0] = 0  # the background
    out = {}
    for size in sizes:
        kept = (ml >= size)[labels]
        if truth is None:
            out[str(size)] = {"alarm": bool(kept.any())}
        else:
            out[str(size)] = {"dice": round(dice(kept, truth), 4), "found": round(float(kept[truth].mean()), 4)}
    return out


def split_healthy(ids: list[str], s: dict) -> dict[str, list[str]]:
    rest = sorted(set(ids) - set(s["healthy_seen"]))
    random.Random(s["healthy"]["seed"]).shuffle(rest)
    n = s["healthy"]["tune"] - len(set(ids) & set(s["healthy_seen"]))
    return {"tune": sorted(set(ids) - set(rest[n:])), "test": sorted(rest[n:])}


def summary(cases: dict, people: dict, size: str, s: dict) -> dict:
    d = np.array([c[size]["dice"] for c in cases.values()])
    boot = np.random.default_rng(0).choice(d, (s["bootstrap"], len(d))).mean(1)
    return {"min_ml": float(size), "patients": len(d), "dice": round(float(d.mean()), 4),
            "dice_95": np.percentile(boot, [2.5, 97.5]).round(4).tolist(), "dice_median": round(float(np.median(d)), 4),
            "found": sum(c[size]["found"] >= s["found_overlap"] for c in cases.values()),
            "healthy": len(people), "false_alarms": sum(p[size]["alarm"] for p in people.values())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "mri_seg.yaml")
    ap.add_argument("--stage", choices=["tune", "test"], required=True)
    ap.add_argument("--model", choices=["ours", "raidionics"], required=True)
    ap.add_argument("--weights", type=Path, help="best.pt of scripts/train_mri.py (--model ours)")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--split", type=Path, help="override split.file")
    ap.add_argument("--healthy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    s, tuned, out = cfg["score"], args.out / f"tune_{args.model}.json", args.out / f"{args.stage}_{args.model}.json"
    if args.stage == "test" and out.exists():
        raise SystemExit(f"{out} exists: the test patients are scored once")
    sizes = [json.loads(tuned.read_text())["summary"]["min_ml"]] if args.stage == "test" else s["min_ml"]
    patients = json.loads((args.split or ROOT / cfg["split"]["file"]).read_text())["val" if args.stage == "tune" else "test"]
    ids = [p.name.removesuffix("_flair.nii.gz") for p in args.healthy.glob("*_flair.nii.gz")]
    if not args.debug and len(ids) != s["healthy"]["tune"] + s["healthy"]["test"]:
        raise SystemExit(f"{len(ids)} healthy people in {args.healthy}, expected all of them")
    healthy = split_healthy(ids, s)[args.stage]
    if args.debug:
        patients, healthy = patients[:3], healthy[:3]

    run, cases, people = predictor(args, cfg), {}, {}
    for c in patients:
        folder = args.data_root / c
        vol, (truth, spacing) = read_flair(folder, cfg), read_nifti(manual_mask(folder, cfg))
        cases[c] = measure(run(vol, vol > 0, spacing), (truth > 0) & (vol > 0), spacing, sizes)
        print(c, cases[c][str(sizes[0])], flush=True)
    for p in healthy:
        vol, spacing = read_nifti(args.healthy / f"{p}_flair.nii.gz")
        brain = read_nifti(args.healthy / f"{p}_brain.nii.gz")[0] > 0
        people[p] = measure(run(vol, brain, spacing), None, spacing, sizes)
        print(p, people[p][str(sizes[0])], flush=True)

    size = next((z for z in sizes if np.mean([p[str(z)]["alarm"] for p in people.values()]) <= s["max_false_alarms"]),
                sizes[-1])
    result = {"summary": summary(cases, people, str(size), s), "patients": cases, "healthy": people}
    args.out.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(args.stage, args.model, json.dumps(result["summary"]), "Research only, not for clinical use.")


if __name__ == "__main__":
    main()
