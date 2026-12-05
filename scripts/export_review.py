"""Export a blinded review packet for a radiologist: HTML pages + a CSV rating form.

    python scripts/export_review.py --data outputs/data/iu_xray/test.jsonl --dataset iu_xray \
        --pred outputs/preds/test_prior.jsonl outputs/preds/test_ft.jsonl --flags outputs/hybrid/test_ft_flags.jsonl
    python scripts/export_review.py --debug --data tests/fixtures/vlm/records.jsonl --image-root tests/fixtures \
        --pred <pred JSONL> --out <dir>

With several --pred files every case shows one draft per system as "Draft A", "Draft B", ... in a
seeded random order, so the reviewer cannot tell zero-shot from fine-tuned. Writes:
  index.html      the cases (images copied next to it; open it in any browser, works offline)
  ratings.csv     one row per (case, draft) for the reviewer to fill in
  key.csv         case/draft -> study_id and system. Keep it away from the reviewer.
Then: python scripts/review_summary.py --dir <out>. Public data only (see configs/review.yaml).
"""
import argparse
import csv
import html
import json
import random
import shutil
import string
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def para(text: str | None) -> str:
    return html.escape(text) if text else "<i>none</i>"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "review.yaml")
    ap.add_argument("--data", type=Path, required=True, help="Phase 2 JSONL with the references and images")
    ap.add_argument("--pred", type=Path, nargs="+", required=True, help="one prediction JSONL per system")
    ap.add_argument("--flags", type=Path, nargs="*", default=[], help="check_consistency output, same order as --pred")
    ap.add_argument("--dataset", choices=["iu_xray"], help="image root from configs/data.yaml (public data only)")
    ap.add_argument("--image-root", type=Path)
    ap.add_argument("--out", type=Path, help="default: outputs/review/<first pred stem>")
    ap.add_argument("--debug", action="store_true", help="at most 20 cases")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    if args.flags and len(args.flags) != len(args.pred):
        ap.error("give one --flags file per --pred file (or none)")
    if args.image_root:
        image_root = args.image_root
    elif args.dataset:
        image_root = Path(yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())[args.dataset]["root"]).expanduser()
    else:
        ap.error("give --dataset or --image-root")

    data = {r["study_id"]: r for r in read_jsonl(args.data)}
    systems = [p.stem for p in args.pred]
    preds = [{p["study_id"]: p for p in read_jsonl(path)} for path in args.pred]
    flags = [{f["study_id"]: f["flags"] for f in read_jsonl(path)} for path in args.flags]
    # Only studies every system drafted, so each case compares like with like.
    common = sorted(set(data).intersection(*preds))
    n = min(20 if args.debug else cfg["n_cases"], len(common))
    rng = random.Random(cfg["seed"])
    studies = rng.sample(common, n)

    out = args.out or ROOT / "outputs" / "review" / args.pred[0].stem
    (out / "images").mkdir(parents=True, exist_ok=True)
    columns = list(cfg["rating_columns"])
    blocks, ratings, key = [], [], []
    for i, sid in enumerate(studies, 1):
        case = f"case_{i:03d}"
        record = data[sid]
        imgs = []
        for field, name in (("image", "current"), ("prior_image", "prior")):
            if record.get(field):
                src = image_root / record[field]
                dest = out / "images" / f"{case}_{name}{src.suffix}"
                shutil.copyfile(src, dest)
                imgs.append(f'<figure><img src="images/{dest.name}"><figcaption>{name}</figcaption></figure>')
        order = list(range(len(systems)))
        rng.shuffle(order)
        drafts = []
        for slot, s in enumerate(order):
            label = string.ascii_uppercase[slot]
            p = preds[s][sid]
            flag_html = ""
            if flags:
                items = "".join(f"<li>{html.escape(f['reason'])}</li>" for f in flags[s].get(sid, []))
                flag_html = f"<div class=flags><b>Consistency flags</b><ul>{items or '<li>none</li>'}</ul></div>"
            drafts.append(f"<div class=draft><h3>Draft {label}</h3><p><b>FINDINGS:</b> {para(p.get('findings'))}</p>"
                          f"<p><b>IMPRESSION:</b> {para(p.get('impression'))}</p>{flag_html}</div>")
            ratings.append({"case": case, "draft": label, **dict.fromkeys(columns, "")})
            key.append({"case": case, "draft": label, "study_id": sid, "system": systems[s]})
        prior = f"<p><b>Prior report:</b> {para(record.get('prior_report'))}</p>" if record.get("prior_image") else ""
        reference = ""
        if cfg["show_reference"]:
            reference = (f"<details><summary>Reference report</summary><p>{para(record.get('findings'))}</p>"
                         f"<p>{para(record.get('impression'))}</p></details>")
        blocks.append(f"<section id={case}><h2>{case}</h2><div class=imgs>{''.join(imgs)}</div>"
                      f"<p><b>Indication:</b> {para(record.get('indication'))}</p>{prior}"
                      f"<div class=drafts>{''.join(drafts)}</div>{reference}</section>")

    scale = "".join(f"<li><b>{html.escape(c)}</b>: {html.escape(d)}</li>" for c, d in cfg["rating_columns"].items())
    (out / "index.html").write_text(f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html.escape(cfg['title'])}</title><style>
body {{ font-family: system-ui, sans-serif; max-width: 1200px; margin: auto; padding: 1rem; }}
.banner {{ position: sticky; top: 0; background: #fef3c7; border: 1px solid #f59e0b; padding: .6rem 1rem; font-weight: 600; }}
section {{ border-top: 2px solid #ddd; padding: 1rem 0; }}
.imgs {{ display: flex; gap: 1rem; }} figure {{ margin: 0; flex: 0 1 49%; }}
img {{ width: 100%; max-height: 480px; object-fit: contain; background: #000; }}
.drafts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
.draft {{ border: 1px solid #ccc; border-radius: 8px; padding: .5rem 1rem; }} .flags {{ background: #fffbeb; padding: .3rem .8rem; }}
</style></head><body>
<div class=banner>Research drafts, not for clinical use. Rate each draft in ratings.csv (one row per case and draft).</div>
<h1>{html.escape(cfg['title'])}</h1><ul>{scale}</ul>
{''.join(blocks)}
</body></html>
""")
    for name, rows, fields in (("ratings.csv", ratings, ["case", "draft", *columns]),
                               ("key.csv", key, ["case", "draft", "study_id", "system"])):
        with open(out / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"{n} cases x {len(systems)} drafts -> {out} (give the reviewer index.html, images/ and ratings.csv)")


if __name__ == "__main__":
    main()
