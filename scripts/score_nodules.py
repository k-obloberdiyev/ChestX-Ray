"""Score the CT nodule detector on scans it was not trained on (docs/CT_SCORE_PLAN.md; rules: configs/nodule_score.yaml).

    python scripts/score_nodules.py --stage prepare --out <dir>                 # CPU: scans and radiologists' marks
    python scripts/score_nodules.py --stage score --data <dir> --out <dir>      # GPU: once, refuses to run again

`prepare` loads each scan as the app loads an upload and turns the marks into <uid>.npy + <uid>.json. `score` runs the
app's detector. Runs on Kaggle, not on a laptop. --debug: the first 2 scans, results in debug_nodules.json.
"""
import argparse
import copy
import io
import json
import tempfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pydicom
import yaml

from cxr.volume import Series, VolumeError, load_config, load_study, nodules, pick_series

ROOT = Path(__file__).resolve().parent.parent


# --- the radiologists' marks ------------------------------------------------------------------------------------------

def read_marks(xml: bytes) -> tuple[str, list[dict]]:
    """(series id, marks): {"reader", "outlined", "rois": [(slice id, points (n, 2) as x, y)]}. LIDC draws an outline
    from 3 mm on; smaller nodules and things that are no nodule get a single point."""
    root = ElementTree.fromstring(xml)
    for e in root.iter():
        e.tag = e.tag.split("}")[-1]  # drop the namespace
    uid = next((e.text.strip() for e in root.iter() if e.tag.lower() == "seriesinstanceuid" and e.text), "")
    marks = []
    for reader, session in enumerate(root.iter("readingSession")):
        for nodule in session.iter("unblindedReadNodule"):
            rois = [(r.findtext("imageSOP_UID").strip(),
                     np.array([[float(p.findtext("xCoord")), float(p.findtext("yCoord"))] for p in r.iter("edgeMap")]))
                    for r in nodule.iter("roi") if r.findtext("inclusion", "TRUE").strip().upper() == "TRUE"]
            if rois:
                marks.append({"reader": reader, "outlined": max(len(p) for _, p in rois) > 1, "rois": rois})
        for other in session.iter("nonNodule"):
            at = other.find("locus")
            marks.append({"reader": reader, "outlined": False, "rois": [(other.findtext("imageSOP_UID").strip(), np.array(
                [[float(at.findtext("xCoord")), float(at.findtext("yCoord"))]]))]})
    return uid, marks


def place(mark: dict, index: dict[str, int], spacing, cfg: dict) -> dict | None:
    """The mark in mm on our grid (z, y, x): centre, and as radius half the longest line across its largest outline."""
    rois = [(index[s], p) for s, p in mark["rois"] if s in index]
    if not rois:
        return None
    scale, areas, centres, longest = np.array(spacing[:0:-1]), [], [], 0.0  # x, y mm
    for z, p in rois:
        mm, lo, hi = p * scale, p.min(0) * scale, p.max(0) * scale
        longest = max(longest, float(np.linalg.norm(mm[:, None] - mm[None], axis=-1).max()))
        areas.append(max(float(np.prod(hi - lo)), 1e-3))
        centres.append([z * spacing[0], *((lo + hi) / 2)[::-1]])
    large = mark["outlined"] and longest >= cfg["min_mm"]
    return {"reader": mark["reader"], "large": large, "center": np.average(centres, axis=0, weights=areas).tolist(),
            "radius": longest / 2 if large else float(cfg["ignore_radius_mm"])}


def truth(marks: list[dict], cfg: dict) -> dict:
    """{"nodules": [{center, radius}], "ignore": [...]}. Outlines of the same nodule (closer than their radii add up to)
    are joined and averaged; enough different readers make it a true nodule, everything else counts neither way."""
    large = [m for m in marks if m["large"]]
    group = list(range(len(large)))
    for i, a in enumerate(large):
        for j, b in enumerate(large[:i]):
            if np.linalg.norm(np.subtract(a["center"], b["center"])) < a["radius"] + b["radius"]:
                group = [group[j] if g == group[i] else g for g in group]
    out = {"nodules": [], "ignore": [{k: m[k] for k in ("center", "radius")} for m in marks if not m["large"]]}
    for g in sorted(set(group)):
        same = [m for m, k in zip(large, group, strict=True) if k == g]
        kind = "nodules" if len({m["reader"] for m in same}) >= cfg["min_readers"] else "ignore"
        out[kind].append({"center": np.mean([m["center"] for m in same], 0).tolist(),
                          "radius": float(np.mean([m["radius"] for m in same]))})
    return out


# --- prepare ----------------------------------------------------------------------------------------------------------

def fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            return urllib.request.urlopen(req, timeout=300).read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(10)


def prepare(uid: str, marks: list[dict] | None, cfg: dict, out: Path) -> dict:
    """One scan, through the app's own loader. A scan the app refuses is reported, not dropped in silence."""
    if marks is None:
        return {"uid": uid, "refused": "no radiologists' file"}
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(io.BytesIO(fetch(cfg["images_url"].format(uid=uid)))).extractall(tmp)
        files = sorted(Path(tmp).rglob("*.dcm"))
        try:
            series = pick_series(load_study(files))
        except VolumeError as e:
            return {"uid": uid, "refused": str(e)}
        heads = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    height = {str(d.SOPInstanceUID): float(d.ImagePositionPatient[2]) for d in heads if d.get("ImagePositionPatient")}
    if len(height) != series.n_slices:
        return {"uid": uid, "refused": f"{len(height)} slice positions for {series.n_slices} slices"}
    index = {s: k for k, s in enumerate(sorted(height, key=height.get))}  # feet to head, as the loader sorts them
    placed = [p for m in marks if (p := place(m, index, series.spacing, cfg))]
    row = {"uid": uid, "spacing": list(series.spacing), "slices": series.n_slices, "marks": len(marks),
           "marks_off_scan": len(marks) - len(placed), "readers": len({m["reader"] for m in marks}), **truth(placed, cfg)}
    np.save(out / f"{uid}.npy", np.clip(series.pixels, -32768, 32767).astype(np.int16))
    (out / f"{uid}.json").write_text(json.dumps(row))
    return row


# --- score ------------------------------------------------------------------------------------------------------------

def compare(items: list[dict], case: dict) -> dict:
    """{"hits": best score per true nodule (None: missed), "wrong": scores of the marks on nothing}."""
    centers = np.array([i["center"] for i in items], float).reshape(-1, 3) * case["spacing"]
    scores = np.array([i["score"] for i in items], float)

    def inside(m: dict) -> np.ndarray:
        return np.linalg.norm(centers - m["center"], axis=1) <= m["radius"]

    on = [inside(m) for m in case["nodules"]]
    used = np.any([*on, *(inside(m) for m in case["ignore"]), np.zeros(len(items), bool)], axis=0)
    return {"hits": [float(scores[h].max()) if h.any() else None for h in on], "wrong": scores[~used].tolist()}


def cpm(results: list[dict], rates: list[float]) -> float:
    """LUNA16's average: the share of nodules found at each rate of wrong marks per scan, averaged."""
    hits = np.array([-1 if h is None else h for r in results for h in r["hits"]], float)
    wrong = np.array([w for r in results for w in r["wrong"]], float)
    cuts = np.unique(np.concatenate([hits[hits >= 0], wrong]))[::-1]
    if not len(hits) or not len(cuts):
        return 0.0
    found = np.array([0, *((hits >= c).mean() for c in cuts)])
    rate = np.array([0, *((wrong >= c).sum() / len(results) for c in cuts)])
    return float(np.mean(np.interp(rates, rate, found)))


def numbers(rows: list[dict], cfg: dict) -> dict:
    hits = sum(h is not None for r in rows for h in r["app"]["hits"])
    n = sum(len(r["app"]["hits"]) for r in rows)
    return {"found": hits / n if n else float("nan"), "wrong_per_scan": sum(len(r["app"]["wrong"]) for r in rows) / len(rows),
            "cpm": cpm([r["all"] for r in rows], cfg["fp_rates"])}


def summary(rows: list[dict], patients: dict, cfg: dict) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[patients.get(r["uid"], r["uid"])].append(r)
    people, rng = list(by.values()), np.random.default_rng(0)
    boot = [numbers([r for k in rng.integers(len(people), size=len(people)) for r in people[k]], cfg)
            for _ in range(cfg["bootstrap"])]
    out = {"scans": len(rows), "patients": len(people), "nodules": sum(len(r["app"]["hits"]) for r in rows)}
    for k, v in numbers(rows, cfg).items():
        out[k] = round(v, 3)
        out[f"{k}_95"] = np.nanpercentile([b[k] for b in boot], [2.5, 97.5]).round(3).tolist()
    return out


def score(uid: str, data: Path, volume_cfg: dict, detector=None) -> dict:
    case = json.loads((data / f"{uid}.json").read_text())
    series = Series(uid=uid, modality="CT", description="", body_part="CHEST", pixels=np.load(data / f"{uid}.npy"),
                    spacing=tuple(case["spacing"]), source="dicom")
    everything = copy.deepcopy(volume_cfg)  # the detector's whole list for the curve; the app shows its top
    everything["findings"]["CT"].update(min_score=0, max_items=10**6)
    items, shown = nodules.detect(series, everything, detector), volume_cfg["findings"]["CT"]
    app = [i for i in items if i["score"] >= shown["min_score"]][: shown["max_items"]]
    return {"uid": uid, "app": compare(app, case), "all": compare(items, case)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "nodule_score.yaml")
    ap.add_argument("--stage", choices=["prepare", "score"], required=True)
    ap.add_argument("--data", type=Path, help="output of prepare (--stage score)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    patients = json.loads((ROOT / cfg["scans"]).read_text())
    uids = list(patients)[:2] if args.debug else list(patients)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage == "prepare":
        marks = {}
        with zipfile.ZipFile(io.BytesIO(fetch(cfg["marks_url"]))) as z:
            for name in z.namelist():
                if name.endswith(".xml"):
                    uid, m = read_marks(z.read(name))
                    if uid in patients and len(m) >= len(marks.get(uid, [])):  # a scan with two files: the fuller one
                        marks[uid] = m
        with ThreadPoolExecutor(4) as pool:
            rows = []
            for row in pool.map(lambda u: prepare(u, marks.get(u), cfg, args.out), uids):
                rows.append(row)
                print({k: len(v) if isinstance(v, list) and k != "spacing" else v for k, v in row.items()}, flush=True)
        (args.out / "prepared.json").write_text(json.dumps(rows, indent=1) + "\n")
        print(len(rows), "scans,", sum("refused" in r for r in rows), "refused,",
              sum(len(r.get("nodules", [])) for r in rows), "true nodules")
        return

    out = args.out / ("debug_nodules.json" if args.debug else "score_nodules.json")
    if out.exists() and not args.debug:
        raise SystemExit(f"{out} exists: these scans are scored once")
    volume_cfg, rows = load_config(), []
    refused = [r for r in json.loads((args.data / "prepared.json").read_text()) if "refused" in r]
    for uid in uids:
        if (args.data / f"{uid}.json").exists():
            t0 = time.time()
            rows.append(score(uid, args.data, volume_cfg))
            print(uid[-12:], rows[-1]["app"], f"{time.time() - t0:.0f} s", flush=True)
    result = {"summary": {**summary(rows, patients, cfg), "refused": len(refused)}, "refused": refused, "scans": rows}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["summary"]), "Research only, not for clinical use.")


if __name__ == "__main__":
    main()
