"""Model server for the web app: run it on the GPU machine, reach it through an SSH tunnel.

    GPU machine:  python scripts/serve_vlm.py [--adapter <train output_dir>/best]
    Laptop:       ssh -N -L 8001:127.0.0.1:8001 <user>@<gpu machine>
                  AVICENNA_VLM_URL=http://127.0.0.1:8001 uvicorn main:app

There is no password on it, so it only listens on 127.0.0.1. X-rays are kept in memory for one answer
and never written to disk or logged. --debug serves a tiny random model on the CPU to test the link.
"""
import argparse
from pathlib import Path

import uvicorn

from cxr.vlm.infer import load_config, load_vlm
from cxr.vlm.serving import LocalVLM, create_app

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "vlm.yaml")
    ap.add_argument("--model", help="override model_id")
    ap.add_argument("--adapter", type=Path, help="LoRA adapter folder; used for draft reports, not for chat")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--debug", action="store_true", help="tiny random model on the CPU")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_id = args.model or (cfg["debug_model_id"] if args.debug else cfg["model_id"])
    if args.debug:
        model, processor = load_vlm(model_id, "float32", device="cpu")
    else:
        model, processor = load_vlm(model_id, cfg["dtype"], cfg["load_in_4bit"], None, cfg["device_map"],
                                    cfg["max_memory"], cfg["image_tokens"], cfg["half_math"], cfg["remembered_images"])
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter)).eval()
    vlm = LocalVLM(model, processor, model_id, str(args.adapter) if args.adapter else None)
    uvicorn.run(create_app(vlm), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
