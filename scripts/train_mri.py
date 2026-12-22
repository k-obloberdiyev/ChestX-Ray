"""Train our FLAIR tumour segmenter (configs/mri_seg.yaml). Runs on Kaggle, not on a laptop.

    python scripts/train_mri.py --data-root <UTSW-Glioma> --out <dir>
    python scripts/train_mri.py --debug --data-root <UTSW-Glioma> --split <split.json> --out <dir>   # 20 patients, CPU

After every epoch: the mean Dice per validation patient on thin and thick slices, last.pt (the run continues from it
when it is in --out) and, when that Dice is the best so far, best.pt with its threshold. Test patients are never loaded.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from cxr.volume import load_config
from cxr.volume.segment import SliceDataset, UNet, augment, dice, load_case, loss_fn, predict, thicken

ROOT = Path(__file__).resolve().parent.parent


def validate(model, cases: list, cfg: dict) -> dict:
    """{threshold: {thickness: mean Dice}}, the best threshold by its mean over the thicknesses, and that mean."""
    v = cfg["validate"]
    scores = {t: {k: [] for k in v["thickness_mm"]} for t in v["thresholds"]}
    for vol, mask in cases:
        for k in v["thickness_mm"]:
            p = predict(model, thicken(vol, k), (k, 1.0, 1.0), cfg, normalised=True)
            truth = thicken(mask, k) >= 0.5
            for t in v["thresholds"]:
                scores[t][k].append(dice(p >= t, truth))
    means = {t: {k: round(float(np.mean(d)), 4) for k, d in by.items()} for t, by in scores.items()}
    best = max(means, key=lambda t: np.mean(list(means[t].values())))
    return {"threshold": best, "dice": float(np.mean(list(means[best].values()))), "by_thickness": means[best]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "mri_seg.yaml")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--split", type=Path, help="override split.file")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--debug", action="store_true", help="at most 20 patients, one short epoch, CPU, no download")
    args = ap.parse_args()

    start, cfg = time.time(), load_config(args.config)
    split = json.loads((args.split or ROOT / cfg["split"]["file"]).read_text())
    if args.debug:
        for section in ("input", "train"):
            cfg[section].update(cfg["debug"][section])
        split = {"train": split["train"][:14], "val": split["val"][:3]}
    tr = cfg["train"]
    device = "cuda" if torch.cuda.is_available() and not args.debug else "cpu"
    torch.manual_seed(tr["seed"])
    args.out.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max(1, tr["workers"])) as pool:  # all in memory: about 5 GB for 555 patients
        load = partial(load_case, cfg=cfg)
        train = list(pool.map(load, [args.data_root / c for c in split["train"]]))
        val = list(pool.map(load, [args.data_root / c for c in split["val"]]))
    print(f"{len(train)} training and {len(val)} validation patients loaded in {time.time() - start:.0f} s", flush=True)

    model = UNet(cfg, pretrained=not args.debug).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tr["lr"], total_steps=tr["epochs"] * tr["steps_per_epoch"])
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    state = {"model": model, "opt": opt, "sched": sched, "scaler": scaler}
    log, first, last = [], 0, args.out / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        for name, part in state.items():
            part.load_state_dict(saved[name])
        log, first = saved["log"], len(saved["log"])
        torch.manual_seed(tr["seed"] + first)  # not the first epochs' slices again
        print(f"continuing after epoch {first}", flush=True)

    data = SliceDataset(train, cfg, tr["steps_per_epoch"] * tr["batch_size"])
    loader = torch.utils.data.DataLoader(data, tr["batch_size"], num_workers=tr["workers"], pin_memory=device == "cuda")
    for epoch in range(first, tr["epochs"]):
        t0, losses = time.time(), []
        model.train()
        for x, y in loader:
            x, y = augment(x.to(device, non_blocking=True), y.to(device, non_blocking=True), tr)
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        model.eval()
        row = {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 4), **validate(model, val, cfg)}
        best = not log or row["dice"] > max(r["dice"] for r in log)
        log.append(row)
        if best:
            torch.save({"model": model.state_dict(), "threshold": row["threshold"], "epoch": epoch + 1}, args.out / "best.pt")
        torch.save({**{k: v.state_dict() for k, v in state.items()}, "log": log}, last)
        (args.out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
        minutes = (time.time() - t0) / 60
        print(f"epoch {row['epoch']}: loss {row['loss']:.3f} val Dice {row['dice']:.3f} {row['by_thickness']} "
              f"at {row['threshold']}{' *' if best else ''} ({minutes:.1f} min)", flush=True)
        if (time.time() - start) / 3600 + 1.5 * minutes / 60 > tr["hours"]:
            print("time limit: run again with the same --out to continue", flush=True)
            break
    top = max(log, key=lambda r: r["dice"])
    print(f"best: epoch {top['epoch']}, validation Dice {top['dice']:.3f}. Not a test score, not for clinical use.")


if __name__ == "__main__":
    main()
