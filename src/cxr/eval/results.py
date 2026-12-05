"""Load prediction/reference JSONL pairs and log one row per run to results/experiments.csv."""
import csv
import datetime
import hashlib
import json
from pathlib import Path

from cxr.eval.metrics import CHEXBERT_LABELS

SECTIONS = ("findings", "impression")
COLUMNS = (
    ["run", "date", "config_hash", "section", "n", "chexbert_f1_micro14", "chexbert_f1_macro14",
     "chexbert_f1_micro5", "chexbert_f1_macro5", "radgraph_f1_partial", "radgraph_f1_simple",
     "radgraph_f1_complete", "bleu4", "rouge_l"]
    + [f"f1_{name}" for name in CHEXBERT_LABELS]
)


def report_text(record: dict, section: str) -> str:
    """'findings', 'impression', or 'both' (findings then impression, the generation target)."""
    parts = SECTIONS if section == "both" else (section,)
    return " ".join((record.get(p) or "").strip() for p in parts).strip()


def load_pairs(pred_path: Path, ref_path: Path, section: str = "both") -> tuple[list[str], list[str], list[str]]:
    """Align predictions to references by study_id. Returns (study_ids, hyps, refs).

    Every prediction must have a reference; references without a prediction are an error too,
    because silently scoring a subset makes runs incomparable.
    """
    preds = {r["study_id"]: r for r in map(json.loads, Path(pred_path).read_text().splitlines()) if r}
    refs = {r["study_id"]: r for r in map(json.loads, Path(ref_path).read_text().splitlines()) if r}
    if preds.keys() != refs.keys():
        missing, extra = sorted(refs.keys() - preds.keys()), sorted(preds.keys() - refs.keys())
        raise ValueError(f"study_id mismatch: {len(missing)} references without a prediction, "
                         f"{len(extra)} predictions without a reference")
    ids = sorted(refs)
    return ids, [report_text(preds[i], section) for i in ids], [report_text(refs[i], section) for i in ids]


def config_hash(path: Path | None) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12] if path else ""


def append_result(csv_path: Path, run: str, metrics: dict, cfg_hash: str, section: str) -> dict:
    row = {"run": run, "date": datetime.date.today().isoformat(), "config_hash": cfg_hash, "section": section}
    row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise ValueError(f"metrics not in the results schema: {sorted(unknown)}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    return row
