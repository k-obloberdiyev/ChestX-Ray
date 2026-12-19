"""Classify a chest X-ray with the torchxrayvision DenseNet and write a Grad-CAM overlay.

    python scripts/classify.py --image x.png [--pathology Effusion] [--out heatmap.png]
    python scripts/classify.py --debug          # runs on tests/fixtures, CPU-safe

Prints JSON: {"image", "predictions": {pathology: prob}, "gradcam_pathology", "heatmap"}.
"""
import argparse
import json
from pathlib import Path

import cv2
import torch

from cxr.classifier import CONFIG_PATH, gradcam, load_config, load_model, predict

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path, help="X-ray image (PNG/JPG)")
    ap.add_argument("--pathology", help="Grad-CAM target; default: top-scoring pathology")
    ap.add_argument("--out", type=Path, help="overlay PNG path; default: outputs/heatmaps/<image>_<pathology>.png")
    ap.add_argument("--config", type=Path, default=CONFIG_PATH)
    ap.add_argument("--debug", action="store_true", help="run on up to 20 fixture images on CPU")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.debug:
        images, device = sorted((ROOT / "tests" / "fixtures").glob("*.png"))[:20], "cpu"
    elif args.image:
        images, device = [args.image], ("cuda" if torch.cuda.is_available() else "cpu")
    else:
        ap.error("give --image or --debug")

    model = load_model(cfg["weights"], device)
    for image in images:
        _, blended, target = gradcam(image, args.pathology, model=model, cfg=cfg)
        out = args.out if (args.out and len(images) == 1) else ROOT / "outputs" / "heatmaps" / f"{image.stem}_{target}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), blended)
        result = {
            "image": str(image),
            "predictions": {k: round(v, 4) for k, v in predict(image, model=model, cfg=cfg).items()},
            "gradcam_pathology": target,
            "heatmap": str(out),
        }
        print(json.dumps(result))


if __name__ == "__main__":
    main()
