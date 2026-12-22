"""Can MedGemma 1.5 see a lung nodule on chest CT, or a tumour on brain MRI? Public data only, on Kaggle.

    python scripts/volume_eval.py --task ct --ct-root <LUNA16 folder> --out <dir>
    python scripts/volume_eval.py --task mri --tumour-root <BraTS 2020> --normal-root <IXI T2> <IXI T1> --out <dir>
    python scripts/volume_eval.py --debug ...      # 20 cases, one wording, few slices, the tiny model on the CPU

Forced choice, as scripts/chat_eval.py does for X-rays, with the exact request the app sends (cxr.vlm.volume_chat:
its system prompt and intro, each slice followed by "SLICE n of N", the question, "Answer with one word: yes or
no."). The score is P(yes) / (P(yes) + P(no)) read from the model's first answer token. The question is the same for every scan, so a model that ignores the slices
scores an AUC of exactly 0.50.

The protocol in configs/volume_eval.yaml was fixed before any run: a seeded split into a tuning set and a
held-out set; a small grid (question wording, MRI series, number of slices) and the yes/no cut-off chosen on the
tuning set only; the chosen setting scored once on the held-out set, next to two controls:
- blank volume: black slices with the same captions. One P(yes); a constant score has an AUC of 0.50.
- another patient's volume: each held-out question asked about a different patient's scan (a seeded
  derangement). The question is identical for everyone, so that answer is exactly the other patient's own
  score; it is re-used, and `swap_check_cases` cases are really re-run to confirm (max difference reported).
Also time and peak GPU memory per question at every number of slices tried.

Writes rows.csv (one line per question, saved as it goes), results.json and cutoff.json per task; cutoff.json has
the shape of configs/volume_cutoffs.json.
"""
import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TINY = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"


# ---------------------------------------------------------------- volumes
# src/cxr/volume (built in parallel) provides Series / medgemma_rgb / pick_slices. This script uses it when it
# is importable and works, and otherwise the local copies below, which follow the same contract
# (docs/VOLUME_DESIGN.md, Part A). results.json says which one ran.

@dataclass
class Volume:
    """The fields of cxr.volume.Series this script needs. pixels: (z, y, x) float32, CT in HU."""
    pixels: np.ndarray
    modality: str                         # "CT" | "MR"
    spacing: tuple[float, float, float]   # (z, y, x) mm


def local_pick_slices(n: int, max_slices: int) -> list[int]:
    """Up to max_slices indices out of n, equally spaced with both ends included (all of them if n is small)."""
    if max_slices < 1:
        raise ValueError("max_slices must be at least 1")
    if n <= max_slices:
        return list(range(n))
    if max_slices == 1:
        return [n // 2]
    return [int(k) for k in np.rint(np.linspace(0, n - 1, max_slices))]


def to_uint8(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Linear map of [low, high] to 0..255, clipped. A flat range (a blank volume) gives black."""
    if high <= low:
        return np.zeros(x.shape, np.uint8)
    return np.rint(np.clip((x - low) / (high - low), 0.0, 1.0) * 255).astype(np.uint8)


def local_medgemma_rgb(vol: Volume, i: int, cfg: dict) -> Image.Image:
    """Slice i as MedGemma 1.5 was trained on it (technical report, section 2.3.1).

    CT: one HU window per colour channel (red -1024..1024, green -135..215, blue 0..80), so one image carries
    what a radiologist sees by switching windows. MR has no units, so each volume is stretched between its own
    0.5th and 99.5th percentile (robust to a few very bright voxels), the same grey in all three channels.
    """
    sl = vol.pixels[i].astype(np.float32)
    if vol.modality == "CT":
        rgb = np.stack([to_uint8(sl, lo, hi) for lo, hi in cfg["ct_rgb"]], axis=-1)
    else:
        if not hasattr(vol, "_stretch"):
            vol._stretch = tuple(float(v) for v in np.percentile(vol.pixels, cfg["mr_percentiles"]))
        rgb = np.repeat(to_uint8(sl, *vol._stretch)[..., None], 3, axis=-1)
    return Image.fromarray(rgb)


class Encoder:
    """volume + slice index -> RGB image, through cxr.volume if it works here, else the local copy."""

    def __init__(self, cfg: dict, prefer_package: bool = True):
        self.cfg, self.backend, self._pkg = cfg, "local", None
        if prefer_package:
            try:
                import cxr.volume as pkg
                self._pkg, self.backend = pkg, "cxr.volume"
            except ImportError:
                pass

    def pick(self, n: int, max_slices: int) -> list[int]:
        return self._pkg.pick_slices(n, max_slices) if self._pkg else local_pick_slices(n, max_slices)

    def rgb(self, vol: Volume, i: int) -> Image.Image:
        if self._pkg:
            try:
                series = self._pkg.Series(uid="eval", modality=vol.modality, description="", body_part="",
                                          pixels=vol.pixels, spacing=vol.spacing, source="nifti")
                return self._pkg.medgemma_rgb(series, i)
            except Exception as e:  # noqa: BLE001 -- e.g. its config is missing; fall back and say so
                print(f"cxr.volume.medgemma_rgb failed ({type(e).__name__}: {e}); using the local copy", flush=True)
                self._pkg, self.backend = None, "local"
        return local_medgemma_rgb(vol, i, self.cfg)

    def images(self, vol: Volume, max_slices: int, caption: str) -> list[tuple[str, Image.Image]]:
        n = vol.pixels.shape[0]
        return [(caption.format(n=i + 1, total=n), self.rgb(vol, i)) for i in self.pick(n, max_slices)]


def blank_images(n_total: int, max_slices: int, size: tuple[int, int], caption: str,
                 pick=local_pick_slices) -> list[tuple[str, Image.Image]]:
    """Black slices with the captions a real volume of n_total slices would get. Air (-1024 HU) in all three CT
    windows and zero in an MR stretch both encode to black, so this is the blank volume in either encoding."""
    black = Image.new("RGB", size, "black")
    return [(caption.format(n=i + 1, total=n_total), black) for i in pick(n_total, max_slices)]


# ---------------------------------------------------------------- the request, exactly as the app sends it
# A cut-off on P(yes) only holds for the exact request it was fitted on: system prompt, intro, caption format, slice
# layout, question, yes/no words and number of slices. The app builds yes/no requests with cxr.vlm.volume_chat
# (Part D); this script uses that module when present, otherwise the identical local copies below.
LOCAL_CAPTION = "SLICE {n} of {total}"


def local_volume_yes_no_messages(question: str, images: list[tuple[str, Image.Image]], system_prompt: str,
                                 intro: str) -> list[dict]:
    """Copy of cxr.vlm.volume_chat.volume_yes_no_messages: system prompt, then in the user turn the intro, each
    slice followed by its caption (MedGemma's CT notebook order), the question and the yes/no instruction."""
    from cxr.vlm.chat import YES_NO, _text, build_chat_messages

    messages = build_chat_messages([{"role": "user", "text": question}], [], system_prompt, 1, YES_NO)
    slices: list[dict] = [_text(intro.strip())]
    for caption, image in images:
        slices += [{"type": "image", "image": image.convert("RGB")}, _text(caption)]
    messages[1] = {**messages[1], "content": slices + messages[1]["content"]}
    return messages


def local_request_sha256(system_prompt: str, intro: str) -> str:
    """Copy of cxr.vlm.volume_chat.request_sha256."""
    from cxr.vlm.chat import YES_NO

    fixed = {"system_prompt": system_prompt.strip(), "intro": intro.strip(), "caption": LOCAL_CAPTION, "yes_no": YES_NO}
    return hashlib.sha256(json.dumps(fixed, sort_keys=True).encode()).hexdigest()


def request_tools():
    """(build yes/no messages, request fingerprint, caption format, where they came from)."""
    try:
        from cxr.vlm.volume_chat import CAPTION, request_sha256, volume_yes_no_messages
        return volume_yes_no_messages, request_sha256, CAPTION, "cxr.vlm.volume_chat"
    except ImportError:
        return local_volume_yes_no_messages, local_request_sha256, LOCAL_CAPTION, "local copy"


@dataclass
class Request:
    """The fixed parts of a yes/no request for one modality."""
    system: str
    intro: str
    yes_words: list[str]
    no_words: list[str]
    source: str


def app_request(modality: str, cfg: dict, app_config: Path, prompt_dir: Path) -> Request:
    """The app's own settings (configs/volume.yaml `chat:` and its prompt files) when present, so the fitted cut-off
    matches the app; otherwise the fallback in configs/volume_eval.yaml, and results.json says so."""
    import yaml

    chat = (yaml.safe_load(app_config.read_text()) or {}).get("chat") if app_config.is_file() else None
    if chat:
        prompt = prompt_dir / f"{chat['prompt_ct' if modality == 'CT' else 'prompt_mr']}.txt"
        if prompt.is_file():
            return Request(prompt.read_text(), chat["intro"][modality], chat["yes_words"], chat["no_words"],
                           f"{app_config.name} chat + {prompt.name}")
    fb = cfg["fallback_request"][modality]
    return Request(fb["system_prompt"], fb["intro"], cfg["yes_words"], cfg["no_words"],
                   "volume_eval.yaml fallback (the app's chat settings were not found)")


def _read_mhd_header(path: Path) -> dict:
    header = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            header[key.strip()] = value.strip()
    return header


def read_mhd(path: Path) -> Volume:
    """LUNA16 MetaImage -> (z, y, x) HU, with z running foot to head and rows front to back.

    SimpleITK reads it on Kaggle. Without it (the CPU tests), a minimal reader handles the uncompressed
    little-endian files LUNA16 uses. Axes whose direction cosine is negative are flipped, so every scan comes
    out in the same orientation.
    """
    try:
        import SimpleITK as sitk

        img = sitk.ReadImage(str(path))
        pixels = sitk.GetArrayFromImage(img).astype(np.float32)          # (z, y, x)
        spacing = tuple(float(s) for s in reversed(img.GetSpacing()))
        direction = np.array(img.GetDirection()).reshape(3, 3)
    except ImportError:
        h = _read_mhd_header(path)
        dims = [int(v) for v in h["DimSize"].split()]                      # x y z
        dtype = {"MET_SHORT": "<i2", "MET_USHORT": "<u2", "MET_FLOAT": "<f4", "MET_UCHAR": "u1"}[h["ElementType"]]
        if h.get("CompressedData", "False").lower() == "true":
            raise ValueError(f"{path.name}: compressed MetaImage needs SimpleITK")
        raw = np.fromfile(path.parent / h["ElementDataFile"], dtype=dtype)
        pixels = raw.reshape(dims[::-1]).astype(np.float32)
        spacing = tuple(float(s) for s in reversed(h["ElementSpacing"].split()))
        direction = np.array([float(v) for v in h.get("TransformMatrix", "1 0 0 0 1 0 0 0 1").split()]).reshape(3, 3)
    for axis_xyz in range(3):
        if direction[axis_xyz, axis_xyz] < 0:
            pixels = np.flip(pixels, axis=2 - axis_xyz)
    return Volume(np.ascontiguousarray(pixels), "CT", spacing)


def read_nifti(path: Path) -> Volume:
    """NIfTI -> axial (z, y, x): z foot to head, row 0 at the front, column 0 at the patient's right (the way
    radiologists look at axial slices). The same code for both MRI sources, so neither looks different by
    orientation alone."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(str(path)))                 # RAS+: x to the right, y to the front
    data = np.asarray(img.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    pixels = data.transpose(2, 1, 0)[:, ::-1, ::-1]                      # (z, y, x), front up, right on the left
    zooms = img.header.get_zooms()[:3]
    return Volume(np.ascontiguousarray(pixels), "MR", (float(zooms[2]), float(zooms[1]), float(zooms[0])))


def crop_to_brain(vol: Volume, margin: int = 2) -> Volume:
    """Cut a skull-stripped MR volume to the bounding box of its non-zero voxels.

    BraTS (240 x 240 x 155, SRI24) and IXI (MNI152) sit in different frames with different amounts of empty
    background. Cropping both the same way means every picked slice holds brain and the brain fills the image
    about equally in both sets, so neither the frame nor the empty end slices give the source away.
    """
    nonzero = np.argwhere(vol.pixels > 0)
    if nonzero.size == 0:
        return vol
    lo = np.maximum(nonzero.min(0) - margin, 0)
    hi = np.minimum(nonzero.max(0) + margin + 1, vol.pixels.shape)
    return Volume(np.ascontiguousarray(vol.pixels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]), vol.modality, vol.spacing)


# ---------------------------------------------------------------- cases

def _balanced(pos: list[dict], neg: list[dict], n: int, rng: random.Random) -> list[dict]:
    k = min(n, len(pos), len(neg))
    return rng.sample(pos, k) + rng.sample(neg, k)


def luna16_cases(root: Path, cfg: dict, n_tune: int, n_test: int, seed: int) -> tuple[dict, dict]:
    """LUNA16 scans split by part: {"tune": [...], "test": [...]}, and the counts found."""
    annotations = next(iter(sorted(root.rglob("annotations.csv"), key=lambda p: len(p.parts))), None)
    if annotations is None:
        raise SystemExit(f"annotations.csv not found under {root}")
    ann = pd.read_csv(annotations)
    biggest = ann.groupby("seriesuid")["diameter_mm"].max().to_dict()
    scans = {}
    for folder in sorted(p for p in root.rglob("subset*") if p.is_dir() and re.fullmatch(r"subset\d+", p.name)):
        part = int(folder.name[6:])
        for mhd in folder.rglob("*.mhd"):
            scans.setdefault(mhd.stem, {"case_id": mhd.stem, "path": str(mhd), "subset": part,
                                        "label": int(mhd.stem in biggest), "max_diameter_mm": biggest.get(mhd.stem, 0.0)})
    if not scans:
        raise SystemExit(f"no subset*/ *.mhd scans under {root}")
    rows = list(scans.values())
    counts = {f"subset{p}": {"scans": sum(r["subset"] == p for r in rows),
                             "with_nodule": sum(r["subset"] == p and r["label"] for r in rows)}
              for p in sorted({r["subset"] for r in rows})}
    rng = random.Random(seed)
    split = {}
    for name, parts, n in (("tune", cfg["tune_subsets"], n_tune), ("test", cfg["test_subsets"], n_test)):
        chosen = [r for r in rows if r["subset"] in parts]
        split[name] = _balanced([r for r in chosen if r["label"]], [r for r in chosen if not r["label"]], n, rng)
        counts[name] = {"parts": parts, "available_pos": sum(r["label"] for r in chosen),
                        "available_neg": sum(not r["label"] for r in chosen), "used_per_class": len(split[name]) // 2}
    return split, counts


def _subject(path: Path) -> str:
    """Subject id from a file name: 'BraTS20_Training_001_t2.nii' -> 'BraTS20_Training_001', 'IXI002-Guys-..' -> 'IXI002'."""
    m = re.match(r"(BraTS20_Training_\d+|IXI\d+)", path.name)
    return m.group(1) if m else path.name.split(".")[0]


def brain_cases(tumour_root: Path, normal_roots: list[Path], cfg: dict, n_tune: int, n_test: int,
                seed: int) -> tuple[dict, dict]:
    """Subjects with every series in cfg['series'], split by subject: {"tune": [...], "test": [...]}."""
    def collect(roots: list[Path], pattern_for) -> dict[str, dict[str, str]]:
        found: dict[str, dict[str, str]] = {}
        for series in cfg["series"]:
            for root in roots:
                for path in sorted(root.rglob(pattern_for(series))):
                    found.setdefault(_subject(path), {}).setdefault(series, str(path))
        return {s: paths for s, paths in found.items() if set(paths) == set(cfg["series"])}

    tumour = collect([tumour_root], lambda s: cfg["tumour_pattern"].format(series=s))
    normal = collect(normal_roots, lambda s: cfg["normal_patterns"][s])
    rng = random.Random(seed)
    pos = [{"case_id": s, "paths": p, "label": 1} for s, p in sorted(tumour.items())]
    neg = [{"case_id": s, "paths": p, "label": 0} for s, p in sorted(normal.items())]
    rng.shuffle(pos)
    rng.shuffle(neg)
    k_tune = min(n_tune, len(pos) // 2, len(neg) // 2)
    k_test = min(n_test, len(pos) - k_tune, len(neg) - k_tune)
    split = {"tune": pos[:k_tune] + neg[:k_tune], "test": pos[k_tune:k_tune + k_test] + neg[k_tune:k_tune + k_test]}
    counts = {"tumour_subjects": len(pos), "normal_subjects": len(neg),
              "tune_per_class": k_tune, "test_per_class": k_test}
    return split, counts


# ---------------------------------------------------------------- scoring

def auc(labels, scores) -> float:
    """Chance that a random positive scores above a random negative (ties count half). 0.5 = guessing."""
    pos = np.asarray([s for y, s in zip(labels, scores, strict=True) if y == 1], float)
    neg = np.asarray([s for y, s in zip(labels, scores, strict=True) if y == 0], float)
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def bootstrap_auc(labels, scores, n: int, seed: int) -> tuple[float, float]:
    """95% interval for the AUC: resample positives and negatives separately, so every resample has both."""
    labels, scores = np.asarray(labels), np.asarray(scores, float)
    pos, neg = scores[labels == 1], scores[labels == 0]
    rng = np.random.default_rng(seed)
    values = [auc([1] * len(pos) + [0] * len(neg),
                  np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])) for _ in range(n)]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def at_cutoff(labels, scores, cutoff: float) -> dict:
    y, s = np.asarray(labels), np.asarray(scores, float)
    sens, spec = float((s[y == 1] >= cutoff).mean()), float((s[y == 0] < cutoff).mean())
    return {"sensitivity": round(sens, 3), "specificity": round(spec, 3),
            "balanced_accuracy": round((sens + spec) / 2, 3), "n": len(y)}


def derangement(n: int, seed: int) -> list[int]:
    """A seeded permutation with no fixed point: case i gets case perm[i]'s volume, never its own."""
    if n < 2:
        raise ValueError("need at least two cases to swap")
    rng = random.Random(seed)
    while True:
        perm = list(range(n))
        rng.shuffle(perm)
        if all(i != p for i, p in enumerate(perm)):
            return perm


def best_setting(table: pd.DataFrame, keys: list[str]) -> dict:
    """The setting with the highest tuning AUC. Settings with an out-of-memory question are out. A tie goes to
    fewer slices (faster), then to the earlier wording in the config."""
    rows = []
    for values, group in table.groupby(keys, sort=False, dropna=False):
        if group["p_yes"].isna().any():
            continue
        rows.append({**dict(zip(keys, values if isinstance(values, tuple) else (values,), strict=True)),
                     "auc": auc(group["label"], group["p_yes"]), "order": group["order"].min()})
    if not rows:
        raise RuntimeError("every setting ran out of memory")
    best = min(rows, key=lambda r: (-round(r["auc"], 6), r.get("max_slices", 0), r["order"]))
    return {k: best[k] for k in [*keys, "auc"]}


def verdict(held_auc: float, ci_low: float, control_aucs: dict[str, float], d: dict) -> str:
    """go / stop / borderline, with the numbers fixed in configs/volume_eval.yaml before the run."""
    control = max(control_aucs.values())
    if held_auc < d["stop_auc"] or held_auc - control < d["control_margin"]:
        return "stop"
    if held_auc >= d["go_auc"] and ci_low > control:
        return "go"
    return "borderline"


# ---------------------------------------------------------------- model

class Asker:
    """One forced-choice question about a list of captioned slices, timed, with peak GPU memory."""

    def __init__(self, model, processor, build):
        self.model, self.processor, self.build = model, processor, build

    def __call__(self, images: list[tuple[str, Image.Image]], question: str, request: Request) -> dict:
        import torch

        from cxr.vlm.chat import yes_probability

        messages = self.build(question, images, request.system, request.intro)
        cuda = torch.cuda.is_available() and self.model.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            p = yes_probability(self.model, self.processor, messages, request.yes_words, request.no_words)
            oom = False
        except torch.cuda.OutOfMemoryError:
            p, oom = float("nan"), True
            torch.cuda.empty_cache()
        if cuda:
            torch.cuda.synchronize()
        return {"p_yes": round(p, 6) if not oom else p, "seconds": round(time.perf_counter() - start, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None, "oom": oom}


# ---------------------------------------------------------------- one task

def run_task(task: str, cfg: dict, tcfg: dict, split: dict, counts: dict, ask, encoder: Encoder, load,
             out: Path, opts: dict, request: Request, request_hash: str, caption: str) -> dict:
    """Tune on split['tune'], fit the cut-off, score once on split['test']. load(case, series) -> Volume."""
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    system = request  # every question of this task goes out with the same fixed request
    questions = tcfg["questions"][:opts["n_questions"]]
    series_list = tcfg.get("series", ["volume"])  # CT has one series per LUNA16 scan

    def record(stage: str, case: dict, series, question: str, max_slices: int, vol: Volume | None, result: dict,
               **extra):
        rows.append({"stage": stage, "case_id": case["case_id"], "label": case["label"], "series": series,
                     "question": question, "order": questions.index(question) if question in questions else -1,
                     "max_slices": max_slices, "n_slices": None if vol is None else int(vol.pixels.shape[0]),
                     "max_diameter_mm": case.get("max_diameter_mm"),
                     **result, **extra})
        pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)  # saved as it goes: Kaggle sessions can end

    def progress(stage: str, done: int, total: int) -> None:
        recent = [r["seconds"] for r in rows[-20:]]
        print(f"  [{task}] {stage} {done}/{total} cases ({np.mean(recent):.1f} s per question)", flush=True)

    # 1. Tuning, stage A: every wording (and series) at the cheapest number of slices
    n_slices_seen = []
    for k, case in enumerate(split["tune"], 1):
        for series in series_list:
            vol = load(case, series)
            n_slices_seen.append(vol.pixels.shape[0])
            images = encoder.images(vol, opts["wording_slices"], caption)
            for q in questions:
                record("tune", case, series, q, opts["wording_slices"], vol, ask(images, q, system))
        progress("tuning A", k, len(split["tune"]))
    table = pd.DataFrame(rows)
    stage_a = best_setting(table, ["series", "question"])
    chosen_series, chosen_q = stage_a["series"], stage_a["question"]
    print(f"  [{task}] best wording: {chosen_q!r} series {chosen_series} (tuning AUC {stage_a['auc']:.3f})", flush=True)

    # 2. Tuning, stage B: that wording at every other number of slices
    others = [m for m in opts["max_slices"] if m != opts["wording_slices"]]
    if others:
        for k, case in enumerate(split["tune"], 1):
            vol = load(case, chosen_series)
            for m in others:
                record("tune", case, chosen_series, chosen_q, m, vol,
                       ask(encoder.images(vol, m, caption), chosen_q, system))
            progress("tuning B", k, len(split["tune"]))
    table = pd.DataFrame(rows)
    tuned = table[(table["series"] == chosen_series) & (table["question"] == chosen_q)]
    pick = best_setting(tuned, ["max_slices"])
    chosen_m = int(pick["max_slices"])
    fit = tuned[tuned["max_slices"] == chosen_m]
    from cxr.hybrid.consistency import youden_threshold

    cutoff = round(youden_threshold(fit["label"], fit["p_yes"]), 6)
    grid = [{"series": s, "question": q, "max_slices": int(m), "tuning_auc": round(auc(g["label"], g["p_yes"]), 3),
             "oom": bool(g["oom"].any())}
            for (s, q, m), g in table[table["stage"] == "tune"].groupby(["series", "question", "max_slices"],
                                                                      sort=False, dropna=False)]
    print(f"  [{task}] chosen: {chosen_m} slices, cut-off {cutoff} (tuning AUC {pick['auc']:.3f})", flush=True)

    # 3. Timing only, at more slices than the grid
    for m in opts["timing_slices"]:
        for case in split["tune"][:opts["timing_cases"]]:
            vol = load(case, chosen_series)
            record("timing", case, chosen_series, chosen_q, m, vol, ask(encoder.images(vol, m, caption), chosen_q, system))

    # 4. Held-out, once, with the chosen setting. A Kaggle session ends after 12 hours, so when the tuning speed says
    # the planned held-out set will not fit, fewer cases are used (equal per class). Decided from timing alone.
    test, vols_n = split["test"], []
    planned = len(test) // 2
    if opts.get("deadline"):
        per_q = float(fit["seconds"].mean()) * 1.1
        extra = opts["swap_check_cases"] + 2 * opts["n_source_check"] + 2
        fits = int((opts["deadline"] - time.time()) / per_q) - extra
        if fits < len(test):
            k = min(planned, max(opts["min_test_per_class"], fits // 2))
            test = test[:k] + test[planned:planned + k]
            print(f"  [{task}] time budget: held-out cut to {k} per class ({per_q:.0f} s per question)", flush=True)
    for k, case in enumerate(test, 1):
        vol = load(case, chosen_series)
        vols_n.append(vol.pixels.shape[0])
        record("test", case, chosen_series, chosen_q, chosen_m, vol,
               ask(encoder.images(vol, chosen_m, caption), chosen_q, system))
        if k % 10 == 0 or k == len(test):
            progress("held-out", k, len(test))
    held = pd.DataFrame([r for r in rows if r["stage"] == "test"])
    y, p = held["label"].tolist(), held["p_yes"].tolist()
    held_auc = auc(y, p)
    lo, hi = bootstrap_auc(y, p, opts["bootstrap"], cfg["seed"])

    # Controls. Blank: black slices captioned like a volume of the median tuning length.
    size = encoder.rgb(load(test[0], chosen_series), 0).size
    blank_total = int(np.median(n_slices_seen))
    blank = ask(blank_images(blank_total, chosen_m, size, caption, encoder.pick), chosen_q, system)
    record("blank", {"case_id": "blank", "label": -1}, chosen_series, chosen_q, chosen_m, None, blank)
    perm = derangement(len(test), cfg["seed"])
    swapped = [p[j] for j in perm]
    diffs = []
    for i in range(min(opts["swap_check_cases"], len(test))):
        other = test[perm[i]]
        vol = load(other, chosen_series)
        res = ask(encoder.images(vol, chosen_m, caption), chosen_q, system)
        record("swap_check", test[i], chosen_series, chosen_q, chosen_m, vol, res, volume_of=other["case_id"])
        diffs.append(abs(res["p_yes"] - swapped[i]))
    controls = {"blank": 0.5, "swapped": auc(y, swapped)}

    results = {
        "task": task, "model": opts["model_id"], "volume_backend": encoder.backend, "counts": counts,
        "request_sha256": request_hash, "request_source": request.source, "message_builder": opts["builder"],
        "tuning": {"n_per_class": len(split["tune"]) // 2, "grid": grid,
                   "chosen": {"series": chosen_series, "question": chosen_q, "max_slices": chosen_m,
                              "auc": round(pick["auc"], 3)},
                   "cutoff": cutoff, "at_cutoff": at_cutoff(fit["label"], fit["p_yes"], cutoff)},
        "held_out": {"n_per_class": len(test) // 2, "planned_per_class": planned, "auc": round(held_auc, 3), "auc_95": [round(lo, 3), round(hi, 3)],
                     "at_tuned_cutoff": at_cutoff(y, p, cutoff), "at_0.5": at_cutoff(y, p, 0.5),
                     "median_slices_in_volume": float(np.median(vols_n))},
        "controls": {
            "blank_volume": {"p_yes": blank["p_yes"], "answer_at_cutoff": "yes" if blank["p_yes"] >= cutoff else "no",
                             "auc": 0.5, "slices_total": blank_total},
            "swapped_volume": {"auc": round(controls["swapped"], 3), "rerun_cases": len(diffs),
                               "max_abs_difference_rerun_vs_reused": round(max(diffs), 6) if diffs else None},
        },
    }

    # Extra held-out views, never used to choose anything
    if tcfg.get("size_groups_mm"):
        results["held_out"]["by_nodule_size"] = {}
        for mm in tcfg["size_groups_mm"]:
            keep = (held["label"] == 0) | (held["max_diameter_mm"] >= mm)
            sub = held[keep]
            results["held_out"]["by_nodule_size"][f">={mm}mm"] = {
                "auc": round(auc(sub["label"], sub["p_yes"]), 3), "positives": int(sub["label"].sum())}
    if tcfg.get("source_check"):
        sc, n_sc = tcfg["source_check"], opts["n_source_check"]
        subset = [c for c in test if c["label"] == 1][:n_sc] + [c for c in test if c["label"] == 0][:n_sc]
        scores = []
        for case in subset:
            vol = load(case, chosen_series)
            res = ask(encoder.images(vol, chosen_m, caption), sc["question"], system)
            record("source_check", case, chosen_series, sc["question"], chosen_m, vol, res)
            scores.append(res["p_yes"])
        results["controls"]["source_check"] = {
            "question": sc["question"], "n_per_class": n_sc,
            "auc_tumour_vs_normal": round(auc([c["label"] for c in subset], scores), 3),
            "mean_p_yes": round(float(np.mean(scores)), 4)}

    table = pd.DataFrame(rows)
    results["timing"] = [
        {"max_slices": int(m), "questions": len(g), "seconds_mean": round(float(g["seconds"].mean()), 2),
         "seconds_max": round(float(g["seconds"].max()), 2),
         "peak_gpu_gb": None if g["peak_gb"].isna().all() else round(float(g["peak_gb"].max()), 2),
         "oom": int(g["oom"].sum())}
        for m, g in table[table["case_id"] != "blank"].groupby("max_slices")]
    results["verdict"] = verdict(held_auc, lo, controls, cfg["decision"])
    results["decision_rule"] = cfg["decision"]
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    # The shape cxr.vlm.volume_chat.find_cutoff reads (configs/volume_cutoffs.json), one entry per modality.
    (out / "cutoff.json").write_text(json.dumps({tcfg["modality"]: {
        "model": opts["model_id"], "request_sha256": request_hash, "max_slices": chosen_m,
        "findings": {tcfg["finding"]: {"question": chosen_q, "cutoff": cutoff,
                                       **{k: results["tuning"]["at_cutoff"][k] for k in ("sensitivity", "specificity", "n")}}},
        "series": chosen_series, "fitted_on": f"tuning set ({task})", "request_source": request.source,
        "held_out_auc": results["held_out"]["auc"], "held_out_auc_95": results["held_out"]["auc_95"]}}, indent=2) + "\n")
    return results


def print_summary(r: dict) -> None:
    t, h, c = r["tuning"], r["held_out"], r["controls"]
    print(f"\n== {r['task']}: {r['model']} ({r['volume_backend']} slices)")
    print(f"tuning ({t['n_per_class']}+{t['n_per_class']}): chosen {t['chosen']}, cut-off {t['cutoff']}, {t['at_cutoff']}")
    for g in t["grid"]:
        print(f"   {g['series']!s:5s} {g['max_slices']:>3d} slices  AUC {g['tuning_auc']:.3f}  {g['question']}")
    print(f"held-out ({h['n_per_class']}+{h['n_per_class']}): AUC {h['auc']:.3f} (95% {h['auc_95'][0]:.3f}-{h['auc_95'][1]:.3f}),"
          f" at the tuned cut-off {h['at_tuned_cutoff']}")
    print(f"controls: blank P(yes) {c['blank_volume']['p_yes']:.3f} ({c['blank_volume']['answer_at_cutoff']}),"
          f" swapped AUC {c['swapped_volume']['auc']:.3f}"
          + (f", source check AUC {c['source_check']['auc_tumour_vs_normal']:.3f}" if "source_check" in c else ""))
    for row in r["timing"]:
        print(f"   {row['max_slices']:>3d} slices: {row['seconds_mean']:.1f} s per question (max {row['seconds_max']:.1f}),"
              f" peak {row['peak_gpu_gb']} GB, out of memory {row['oom']}/{row['questions']}")
    print(f"verdict: {r['verdict'].upper()} (go: AUC >= {r['decision_rule']['go_auc']} and clearly above controls;"
          f" stop: < {r['decision_rule']['stop_auc']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "volume_eval.yaml")
    ap.add_argument("--vlm-config", type=Path, default=ROOT / "configs" / "vlm.yaml")
    ap.add_argument("--task", choices=["ct", "mri", "both"], default="both")
    ap.add_argument("--ct-root", type=Path, help="LUNA16: folder with annotations.csv and subset*/")
    ap.add_argument("--tumour-root", type=Path, help="BraTS 2020 training data")
    ap.add_argument("--normal-root", type=Path, nargs="+", help="IXI folders (T2 and T1)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "volume_eval")
    ap.add_argument("--model", help="override model_id")
    ap.add_argument("--max-slices", type=int, nargs="+", help="override the tuning grid of slices")
    ap.add_argument("--timing-slices", type=int, nargs="+", help="override the timing-only slices")
    ap.add_argument("--local-encoder", action="store_true", help="ignore cxr.volume even if it is importable")
    ap.add_argument("--hours", type=float, help="override time_budget_hours (0: no limit)")
    ap.add_argument("--debug", action="store_true", help="20 cases, one wording, few slices; CPU unless --gpu")
    ap.add_argument("--gpu", action="store_true", help="with --debug: the real model on the GPU (a smoke run)")
    args = ap.parse_args()

    from cxr.vlm.infer import load_config, load_vlm

    cfg, vlm = load_config(args.config), load_config(args.vlm_config)
    dbg = cfg["debug"] if args.debug else {}
    cpu = args.debug and not args.gpu
    model_id = args.model or (TINY if cpu else cfg["model_id"])
    opts = {"model_id": model_id,
            "max_slices": args.max_slices or dbg.get("max_slices", cfg["max_slices"]),
            "wording_slices": dbg.get("wording_slices", cfg["wording_slices"]),
            "timing_slices": args.timing_slices if args.timing_slices is not None
            else dbg.get("timing_slices", cfg["timing_slices"]),
            "timing_cases": dbg.get("timing_cases", cfg["timing_cases"]),
            "swap_check_cases": dbg.get("swap_check_cases", cfg["swap_check_cases"]),
            "bootstrap": dbg.get("bootstrap", cfg["bootstrap"]),
            "n_questions": 1 if args.debug else None,
            "min_test_per_class": cfg["min_test_per_class"]}
    hours = args.hours if args.hours is not None else (0 if args.debug else cfg["time_budget_hours"])
    opts["deadline"] = time.time() + hours * 3600 if hours else None
    if args.max_slices:
        opts["wording_slices"] = min(args.max_slices)
    if opts["wording_slices"] not in opts["max_slices"]:
        opts["max_slices"] = [opts["wording_slices"], *opts["max_slices"]]

    model, processor = load_vlm(model_id, "float32" if cpu else vlm["dtype"], vlm["load_in_4bit"] and not cpu,
                                "cpu" if cpu else None, None if cpu else vlm["device_map"], vlm["max_memory"],
                                vlm["image_tokens"])
    build, fingerprint, caption, builder = request_tools()
    opts["builder"] = builder
    ask = Asker(model, processor, build)
    encoder = Encoder(cfg, prefer_package=not args.local_encoder)
    tasks = ["ct", "mri"] if args.task == "both" else [args.task]
    summaries = []
    for task in tasks:
        tcfg = cfg["tasks"][task]
        n_tune = dbg.get("n_tune_per_class", tcfg["n_tune_per_class"])
        n_test = dbg.get("n_test_per_class", tcfg["n_test_per_class"])
        task_opts = {**opts, "n_source_check": dbg.get("n_source_check", (tcfg.get("source_check") or {}).get("n_per_class", 0))}
        if task == "ct":
            if not args.ct_root:
                raise SystemExit("--ct-root is required for the CT task")
            split, counts = luna16_cases(args.ct_root, tcfg, n_tune, n_test, cfg["seed"])

            def load(case, series):
                return read_mhd(Path(case["path"]))
        else:
            if not (args.tumour_root and args.normal_root):
                raise SystemExit("--tumour-root and --normal-root are required for the MRI task")
            split, counts = brain_cases(args.tumour_root, args.normal_root, tcfg, n_tune, n_test, cfg["seed"])

            def load(case, series):
                return crop_to_brain(read_nifti(Path(case["paths"][series])))
        print(f"[{task}] {counts}", flush=True)
        if min(len(split["tune"]), len(split["test"])) < 4:
            raise SystemExit(f"[{task}] too few cases: {counts}")
        task_opts["n_questions"] = opts["n_questions"] or len(tcfg["questions"])
        request = app_request(tcfg["modality"], cfg, ROOT / cfg["app_config"], ROOT / cfg["prompt_dir"])
        request_hash = fingerprint(request.system, request.intro)
        print(f"[{task}] request {request_hash[:12]} from {request.source}; messages from {builder}", flush=True)
        summaries.append(run_task(task, cfg, tcfg, split, counts, ask, encoder, load, args.out / task, task_opts,
                                  request, request_hash, caption))
    for r in summaries:
        print_summary(r)
    print(f"\nsaved to {args.out}. AI output on public research data, not a diagnosis.")


if __name__ == "__main__":
    main()
