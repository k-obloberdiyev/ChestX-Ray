"""Can MedGemma 1.5 see a lung nodule on chest CT, or a tumour on brain MRI? Public data only, on Kaggle.

    python scripts/volume_eval.py --task ct --ct-root <LUNA16 folder> --out <dir>
    python scripts/volume_eval.py --task mri --tumour-root <BraTS 2020> --normal-root <IXI T2> <IXI T1> --out <dir>
    python scripts/volume_eval.py --debug ...      # 20 cases, two wordings, few slices, the tiny model on the CPU

Forced choice, as scripts/chat_eval.py does for X-rays, with the exact request the app sends (cxr.vlm.volume_chat:
its system prompt and intro, each slice followed by "SLICE n of N", the question, "Answer with one word: yes or
no."). The score is P(yes) / (P(yes) + P(no)) read from the model's first answer token; for a wording average, the
mean of that over the wordings. The questions are the same for every scan, so a model that ignores the slices
scores an AUC of exactly 0.50.

The protocol in configs/volume_eval.yaml was fixed before any run: a seeded split into a tuning set and a
held-out set; a small grid (question wording or an average of the best wordings, MRI series, slice choice "even"
or "region", number of slices) and the yes/no cut-off chosen on the tuning set only; the chosen setting scored once
on the held-out set, next to two controls:
- blank volume: black slices with the same captions. One P(yes); a constant score has an AUC of 0.50.
- another patient's volume: each held-out question asked about a different patient's scan (a seeded
  derangement). The question is identical for everyone, so that answer is exactly the other patient's own
  score; it is re-used, and `swap_check_cases` cases are really re-run to confirm (max difference reported).
Also time and peak GPU memory per question at every number of slices tried.

Writes rows.csv (one line per question, saved as it goes), results.json and cutoff.json per task; cutoff.json has
the shape of configs/volume_cutoffs.json, with the app's own request fingerprint for the chosen slice choice (null
when the app cannot send it) and, for a wording average, the list of wordings instead of one question, so it can
never match a request it was not fitted on. No detector is scored here: see configs/volume_eval.yaml.
"""
import argparse
import hashlib
import inspect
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


SLICE_CHOICES = ("even", "region")


def region_chat_slices():
    """cxr.volume.regions.chat_slices (docs/ACCURACY_PLAN.md, Part R), imported only when "region" is tried.

    The contract: chat_slices(series, max_slices, focus=(), cfg=None) -> sorted unique 0-based indices, at most
    max_slices, spread evenly over the slices that hold the organ (lungs on CT, brain on MR), the whole scan when the
    organ is not found. The app's shown_slices calls the same function, so the eval sees what the app shows.
    """
    try:
        from cxr.volume.regions import chat_slices
    except ImportError as e:
        raise SystemExit("slice choice 'region' needs cxr.volume.regions.chat_slices (docs/ACCURACY_PLAN.md, Part R), "
                         f"which this code lacks ({e}). Update the code, or run with --slice-choice even.") from None
    return chat_slices


class Encoder:
    """volume + slice index -> RGB image, through cxr.volume if it works here, else the local copy. Also which
    slices are shown: "even" (an even spread over the whole scan) or "region" (the organ's slices, Part R)."""

    def __init__(self, cfg: dict, prefer_package: bool = True, volume_cfg: dict | None = None):
        # volume_cfg: the app's configs/volume.yaml, so region slices use the app's own `regions:` settings
        self.cfg, self.volume_cfg, self.backend, self._pkg = cfg, volume_cfg, "local", None
        if prefer_package:
            try:
                import cxr.volume as pkg
                self._pkg, self.backend = pkg, "cxr.volume"
            except ImportError:
                pass

    def pick(self, n: int, max_slices: int) -> list[int]:
        return self._pkg.pick_slices(n, max_slices) if self._pkg else local_pick_slices(n, max_slices)

    @staticmethod
    def series(vol: Volume):
        """The cxr.volume.Series of a Volume: only pixels, modality and spacing, as the app's loader gives them."""
        from cxr.volume import Series

        return Series(uid="eval", modality=vol.modality, description="", body_part="", pixels=vol.pixels,
                      spacing=vol.spacing, source="nifti", orientation="axial")

    def choose(self, vol: Volume, max_slices: int, choice: str = "even") -> list[int]:
        """0-based indices of the slices shown, by slice choice."""
        if choice == "even":
            return self.pick(vol.pixels.shape[0], max_slices)
        if choice == "region":
            # No focus: the app's tuned yes/no gets region slices without detector findings (study_chat.py)
            picked = [int(i) for i in region_chat_slices()(self.series(vol), max_slices, cfg=self.volume_cfg)]
            if not picked or len(picked) > max_slices or picked != sorted(set(picked)):
                raise RuntimeError(f"chat_slices broke its contract: {picked[:5]}... for max_slices {max_slices}")
            return picked
        raise ValueError(f"unknown slice choice {choice!r}; use one of {SLICE_CHOICES}")

    def rgb(self, vol: Volume, i: int) -> Image.Image:
        if self._pkg:
            try:
                return self._pkg.medgemma_rgb(self.series(vol), i, self.volume_cfg)
            except Exception as e:  # noqa: BLE001 -- e.g. its config is missing; fall back and say so
                print(f"cxr.volume.medgemma_rgb failed ({type(e).__name__}: {e}); using the local copy", flush=True)
                self._pkg, self.backend = None, "local"
        return local_medgemma_rgb(vol, i, self.cfg)

    def images(self, vol: Volume, max_slices: int, caption: str, choice: str = "even") -> list[tuple[str, Image.Image]]:
        n = vol.pixels.shape[0]
        return [(caption.format(n=i + 1, total=n), self.rgb(vol, i)) for i in self.choose(vol, max_slices, choice)]

    def blank(self, modality: str, n_total: int, max_slices: int, size: tuple[int, int], caption: str,
              choice: str = "even") -> list[tuple[str, Image.Image]]:
        """Black slices captioned as `choice` would pick them from a blank scan of n_total slices. The indices come
        from a small blank volume (air for CT, zero for MR): the region rule finds no organ there and, by its
        contract, falls back to the whole scan, as it would in the app."""
        tiny = Volume(np.full((n_total, 16, 16), -1024.0 if modality == "CT" else 0.0, np.float32), modality,
                      (1.0, 1.0, 1.0))
        black = Image.new("RGB", size, "black")
        return [(caption.format(n=i + 1, total=n_total), black) for i in self.choose(tiny, max_slices, choice)]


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


def _volume_chat():
    try:
        import cxr.vlm.volume_chat as vc
        return vc
    except ImportError:
        return None


def app_fingerprints(system: str, intro: str, choices, volume_cfg: dict | None = None,
                     module=None) -> tuple[dict[str, str | None], str]:
    """({slice choice: the app's own request fingerprint for it}, the slice choice of the app's yes/no).

    The fingerprint always comes from the app's request_sha256, so a cut-off never carries a hash the app would not
    compute for that request. The slice rule is part of it: "region" is request_sha256(..., slice_rule(volume_cfg))
    (cxr.volume.regions, with the app's region settings), "even" is request_sha256(..., None), the hash from before
    region slices. The app's yes/no shows region slices whenever its request_sha256 takes a slice rule; then an
    "even" cut-off is written but never matches. Older code without a slice rule only shows even slices, and
    "region" has no fingerprint there (None).
    """
    vc = module if module is not None else _volume_chat()
    fp = getattr(vc, "request_sha256", None) or local_request_sha256
    if "slice_rule" not in inspect.signature(fp).parameters:
        return {c: fp(system, intro) if c == "even" else None for c in choices}, "even"
    rules = {"even": None}
    if "region" in choices:
        from cxr.volume.regions import slice_rule

        rules["region"] = slice_rule(volume_cfg)
    return {c: fp(system, intro, slice_rule=rules[c]) for c in choices}, "region"


def app_request_gaps(volume_cfg: dict | None, finding: str, questions: list[str], max_slices: int) -> list[str]:
    """What the app would have to change to send this request: find_cutoff also needs the app's own number of slices
    and its own English question, so a cut-off tuned at 16 slices is never used by an app that shows 24."""
    if volume_cfg is None:
        return ["the app's configs/volume.yaml was not found, so its request could not be compared"]
    chat, gaps = volume_cfg["chat"], []
    if max_slices != chat["max_slices"]:
        gaps.append(f"chat.max_slices {max_slices} (the app shows {chat['max_slices']})")
    asked = [q["text"]["en"] for q in chat["questions"] if q.get("finding") == finding]
    if len(questions) == 1 and questions[0] not in asked:
        gaps.append(f"the question {questions[0]!r} (the app asks {asked})")
    return gaps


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


def setting_scores(table: pd.DataFrame, setting: dict, stage: str = "tune") -> pd.DataFrame:
    """One row per case for a setting {series, questions, slice_choice, max_slices}: its score is the mean P(yes)
    over the setting's wordings (one wording: its own P(yes)), NaN when any of them ran out of memory. Only cases
    asked every wording count."""
    t = table
    sub = t[(t["stage"] == stage) & (t["series"] == setting["series"]) & (t["slice_choice"] == setting["slice_choice"])
            & (t["max_slices"] == setting["max_slices"]) & t["question"].isin(setting["questions"])]
    if sub.empty:
        return pd.DataFrame(columns=["case_id", "label", "p_yes", "seconds", "oom", "max_diameter_mm"])
    out = sub.groupby("case_id", sort=False).agg(
        label=("label", "first"), p_yes=("p_yes", "mean"), seconds=("seconds", "sum"), oom=("oom", "any"),
        n=("question", "nunique"), max_diameter_mm=("max_diameter_mm", "first")).reset_index()
    out.loc[out["oom"].astype(bool), "p_yes"] = np.nan
    return out[out["n"] == len(setting["questions"])].drop(columns="n")


def score_setting(table: pd.DataFrame, setting: dict, stage: str = "tune") -> dict:
    """The setting with its tuning AUC; out of memory (or never asked) gives oom=True and no AUC."""
    sc = setting_scores(table, setting, stage)
    oom = sc.empty or bool(sc["oom"].any())
    return {**setting, "questions": tuple(setting["questions"]),
            "auc": float("nan") if oom else auc(sc["label"], sc["p_yes"]), "oom": oom}


def pick_best(candidates: list[dict], tie_break) -> dict:
    """The candidate with the highest tuning AUC (to 6 digits); settings with an out-of-memory question are out.
    tie_break(candidate) -> a sortable key, smaller wins: always the cheaper or the app's own option."""
    ok = [c for c in candidates if not c["oom"] and not np.isnan(c["auc"])]
    if not ok:
        raise RuntimeError("every setting ran out of memory")
    return min(ok, key=lambda c: (-round(c["auc"], 6), *tie_break(c)))


def wording_candidates(table: pd.DataFrame, series_list: list, questions: list[str], choice: str, max_slices: int,
                       top_k: list[int]) -> list[dict]:
    """Stage A: each wording alone, and for every k in top_k the mean P(yes) of the k wordings with the best tuning
    AUC (per series). Averaging asks the same slices k times with other words; if the wordings err differently, the
    mean is steadier than any one of them. The k best are picked on tuning, so their tuning AUC is optimistic, like
    every tuning number; only the held-out score counts."""
    out = []
    for series in series_list:
        singles = [score_setting(table, {"series": series, "questions": (q,), "slice_choice": choice,
                                         "max_slices": max_slices}) for q in questions]
        out += singles
        ranked = sorted((c for c in singles if not c["oom"]),
                        key=lambda c: (-round(c["auc"], 6), questions.index(c["questions"][0])))
        for k in sorted(set(top_k)):
            if 2 <= k <= len(ranked):
                top = {c["questions"][0] for c in ranked[:k]}
                out.append(score_setting(table, {"series": series, "questions": tuple(q for q in questions if q in top),
                                                 "slice_choice": choice, "max_slices": max_slices}))
    return out


def plan_slice_counts(others: list[int], base_seconds: float, base_slices: int, n_cases: int, n_wordings: int,
                      reserve_cases: int, seconds_left: float | None) -> list[int]:
    """Stage B's slice counts that fit the time left, smallest first, decided from timing alone.

    The cost of a question grows about linearly with the slices (each adds 256 image tokens), so a count's cost is
    estimated from the measured speed at base_slices. A count is kept only if, after it and the counts before it,
    there is still time for `reserve_cases` held-out cases (the minimum per class, both classes, plus the controls)
    at that count, with a 10% margin.
    """
    if seconds_left is None:
        return sorted(others)
    kept, spent = [], 0.0
    for m in sorted(others):
        per_case = base_seconds * m / base_slices * n_wordings
        cost = n_cases * per_case
        if spent + cost + 1.1 * reserve_cases * per_case > seconds_left:
            break
        kept.append(m)
        spent += cost
    return kept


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
        for _ in range(2):  # out of memory can come from fragmentation: clear the cache and try once more
            start = time.perf_counter()
            try:
                p = yes_probability(self.model, self.processor, messages, request.yes_words, request.no_words)
                oom = False
                break
            except torch.cuda.OutOfMemoryError:
                p, oom = float("nan"), True
            torch.cuda.empty_cache()
        if cuda:
            torch.cuda.synchronize()
        return {"p_yes": round(p, 6) if not oom else p, "seconds": round(time.perf_counter() - start, 2),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None, "oom": oom}


# ---------------------------------------------------------------- one task

def run_task(task: str, cfg: dict, tcfg: dict, split: dict, counts: dict, ask, encoder: Encoder, load,
             out: Path, opts: dict, request: Request, fingerprints: dict[str, str | None], app_choice: str,
             caption: str) -> dict:
    """Tune on split['tune'], fit the cut-off, score once on split['test']. load(case, series) -> Volume.

    Tuning order (configs/volume_eval.yaml): A. wordings (and series) at `wording_slices` with the app's slice
    choice; S. the other slice choices with A's winner; B. the other numbers of slices with the winners of A and S.
    """
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    questions = tcfg["questions"][:opts["n_questions"]]
    series_list = tcfg.get("series", ["volume"])  # CT has one series per LUNA16 scan
    ws = opts["wording_slices"]
    choices = opts["slice_choice"]
    default = app_choice if app_choice in choices else choices[0]  # kept on a tie: its cut-off works in the app

    def record(stage: str, case: dict, series, question: str, choice: str, max_slices: int, vol: Volume | None,
               result: dict, **extra):
        rows.append({"stage": stage, "case_id": case["case_id"], "label": case["label"], "series": series,
                     "question": question, "order": questions.index(question) if question in questions else -1,
                     "slice_choice": choice, "max_slices": max_slices,
                     "n_slices": None if vol is None else int(vol.pixels.shape[0]),
                     "max_diameter_mm": case.get("max_diameter_mm"), **result, **extra})
        pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)  # saved as it goes: Kaggle sessions can end

    def ask_all(stage: str, case: dict, setting: dict, vol: Volume | None, images, **extra) -> float:
        """Every wording of the setting about the same slices; the case's score is their mean P(yes)."""
        ps = []
        for q in setting["questions"]:
            res = ask(images, q, request)
            record(stage, case, setting["series"], q, setting["slice_choice"], setting["max_slices"], vol, res,
                   **extra)
            ps.append(res["p_yes"])
        return float(np.mean(ps))  # NaN if one ran out of memory

    def progress(stage: str, done: int, total: int) -> None:
        recent = [r["seconds"] for r in rows[-20:]]
        print(f"  [{task}] {stage} {done}/{total} cases ({np.mean(recent):.1f} s per question)", flush=True)

    def table() -> pd.DataFrame:
        return pd.DataFrame(rows)

    grid: list[dict] = []

    def log_grid(stage: str, cands: list[dict]) -> None:
        grid.extend({"stage": stage, "series": c["series"], "questions": list(c["questions"]),
                     "slice_choice": c["slice_choice"], "max_slices": int(c["max_slices"]),
                     "tuning_auc": None if c["oom"] else round(c["auc"], 3), "oom": c["oom"]} for c in cands)

    # A. Every wording (and series) at the cheapest number of slices, with the app's slice choice
    n_slices_seen = []
    for k, case in enumerate(split["tune"], 1):
        for series in series_list:
            vol = load(case, series)
            n_slices_seen.append(vol.pixels.shape[0])
            ask_all("tune", case, {"series": series, "questions": questions, "slice_choice": default,
                                   "max_slices": ws}, vol, encoder.images(vol, ws, caption, default))
        progress("tuning A (wordings)", k, len(split["tune"]))
        if all(r["oom"] for r in rows):
            raise SystemExit(f"[{task}] {ws} slices, the smallest setting, do not fit in GPU memory: nothing to tune")
    cands = wording_candidates(table(), series_list, questions, default, ws, opts["top_k"])
    log_grid("A", cands)
    best = pick_best(cands, lambda c: (len(c["questions"]), series_list.index(c["series"]),
                                       [questions.index(q) for q in c["questions"]]))
    print(f"  [{task}] best wording: {list(best['questions'])} series {best['series']} "
          f"(tuning AUC {best['auc']:.3f})", flush=True)

    # S. The other slice choices with that wording, at the same number of slices
    others = [c for c in choices if c != default]
    if others:
        for k, case in enumerate(split["tune"], 1):
            vol = load(case, best["series"])
            for choice in others:
                if not score_setting(table(), {**best, "slice_choice": choice})["oom"] or k == 1:  # out after one OOM
                    ask_all("tune", case, {**best, "slice_choice": choice}, vol,
                            encoder.images(vol, ws, caption, choice))
            progress("tuning S (slice choice)", k, len(split["tune"]))
        cands_s = [best] + [score_setting(table(), {**best, "slice_choice": c}) for c in others]
        log_grid("S", cands_s[1:])
        best = pick_best(cands_s, lambda c: (c["slice_choice"] != default,))  # another choice must be strictly better
    print(f"  [{task}] slice choice: {best['slice_choice']} (app: {app_choice}; tuning AUC {best['auc']:.3f})",
          flush=True)

    # B. That setting at every other number of slices that fits the time left
    stage_a = table()
    base_seconds = float(stage_a["seconds"].mean())
    reserve = 2 * opts["min_test_per_class"] + opts["swap_check_cases"] + 1 + 2 * opts["n_source_check"]
    wanted = [m for m in opts["max_slices"] if m != ws]
    left = opts["deadline"] - time.time() if opts.get("deadline") else None
    slice_counts = plan_slice_counts(wanted, base_seconds, ws, len(split["tune"]), len(best["questions"]), reserve, left)
    skipped = [m for m in wanted if m not in slice_counts]
    if skipped:
        print(f"  [{task}] time budget: slice counts {skipped} not tried ({base_seconds:.0f} s per question at {ws})",
              flush=True)
    if slice_counts:
        for k, case in enumerate(split["tune"], 1):
            vol = load(case, best["series"])
            for m in slice_counts:
                if not score_setting(table(), {**best, "max_slices": m})["oom"] or k == 1:  # out after one OOM
                    ask_all("tune", case, {**best, "max_slices": m}, vol,
                            encoder.images(vol, m, caption, best["slice_choice"]))
            progress("tuning B (slices)", k, len(split["tune"]))
    cands_b = [best] + [score_setting(table(), {**best, "max_slices": m}) for m in slice_counts]
    log_grid("B", cands_b[1:])
    chosen = pick_best(cands_b, lambda c: (c["max_slices"],))  # a tie goes to fewer slices (faster)
    chosen_s, chosen_q, choice, chosen_m = (chosen["series"], list(chosen["questions"]), chosen["slice_choice"],
                                            int(chosen["max_slices"]))
    setting = {"series": chosen_s, "questions": tuple(chosen_q), "slice_choice": choice, "max_slices": chosen_m}
    fit = setting_scores(table(), setting)
    from cxr.hybrid.consistency import youden_threshold

    # Rounded down: rounding up could put the case that set the cut-off below it
    cutoff = float(np.floor(youden_threshold(fit["label"].astype(int), fit["p_yes"]) * 1e6) / 1e6)
    print(f"  [{task}] chosen: {chosen_m} slices, {choice} slices, {len(chosen_q)} wording(s), cut-off {cutoff} "
          f"(tuning AUC {chosen['auc']:.3f})", flush=True)

    # Timing only, at more slices than the grid (one wording: seconds per question)
    for m in opts["timing_slices"]:
        for case in split["tune"][:opts["timing_cases"]]:
            vol = load(case, chosen_s)
            record("timing", case, chosen_s, chosen_q[0], choice, m, vol,
                   ask(encoder.images(vol, m, caption, choice), chosen_q[0], request))

    # Held-out, once, with the chosen setting. A Kaggle session ends after 12 hours, so when the tuning speed says
    # the planned held-out set will not fit, fewer cases are used (equal per class). Decided from timing alone.
    test, vols_n = split["test"], []
    planned = len(test) // 2
    if opts.get("deadline"):
        per_case = float(fit["seconds"].mean()) * 1.1  # every wording of the setting
        extra = opts["swap_check_cases"] + 1 + 2 * opts["n_source_check"] / len(chosen_q) + 2
        fits = int((opts["deadline"] - time.time()) / per_case - extra)
        if fits < len(test):
            k = min(planned, max(opts["min_test_per_class"], fits // 2))
            test = test[:k] + test[planned:planned + k]
            print(f"  [{task}] time budget: held-out cut to {k} per class ({per_case:.0f} s per case)", flush=True)
    # If the session dies from here on, this file and rows.csv still give the held-out score. Positives and
    # negatives alternate, so any part of the run has both.
    (out / "chosen.json").write_text(json.dumps({**setting, "cutoff": cutoff}, indent=2) + "\n")
    half = len(test) // 2
    test = [c for pair in zip(test[:half], test[half:], strict=True) for c in pair]
    held_rows = []
    for k, case in enumerate(test, 1):
        if opts.get("deadline") and k % 2 and k > 2 * opts["min_test_per_class"] and time.time() > opts["deadline"]:
            print(f"  [{task}] out of time after {k - 1} held-out cases", flush=True)
            break
        try:
            vol = load(case, chosen_s)
        except Exception as e:  # noqa: BLE001 -- one unreadable scan must not lose hours of answers; it is counted
            print(f"  [{task}] could not read {case['case_id']}: {type(e).__name__}", flush=True)
            held_rows.append({"case_id": case["case_id"], "label": case["label"], "p_yes": float("nan"),
                              "max_diameter_mm": case.get("max_diameter_mm")})
            continue
        vols_n.append(vol.pixels.shape[0])
        p = ask_all("test", case, setting, vol, encoder.images(vol, chosen_m, caption, choice))
        held_rows.append({"case_id": case["case_id"], "label": case["label"], "p_yes": p,
                          "max_diameter_mm": case.get("max_diameter_mm")})
        if k % 10 == 0 or k == len(test):
            progress("held-out", k, len(test))
    # A case without a score (unreadable, out of memory) would count as a wrong answer: leave it out and report it
    held = pd.DataFrame(held_rows)
    scored = held["p_yes"].notna()
    test = [c for c, ok in zip(test, scored, strict=False) if ok]
    failed, held = int((~scored).sum()), held[scored]
    y, p = held["label"].tolist(), held["p_yes"].tolist()
    held_auc = auc(y, p)
    lo, hi = bootstrap_auc(y, p, opts["bootstrap"], cfg["seed"])

    # Controls. Blank: black slices captioned like a volume of the median tuning length.
    size = encoder.rgb(load(test[0], chosen_s), 0).size
    blank_total = int(np.median(n_slices_seen))
    blank_p = ask_all("blank", {"case_id": "blank", "label": -1}, setting, None,
                      encoder.blank(tcfg["modality"], blank_total, chosen_m, size, caption, choice))
    perm = derangement(len(test), cfg["seed"])
    swapped = [p[j] for j in perm]
    diffs = []
    for i in range(min(opts["swap_check_cases"], len(test))):
        other = test[perm[i]]
        vol = load(other, chosen_s)
        res = ask_all("swap_check", test[i], setting, vol, encoder.images(vol, chosen_m, caption, choice),
                      volume_of=other["case_id"])
        diffs.append(abs(res - swapped[i]))
    controls = {"blank": 0.5, "swapped": auc(y, swapped)}

    # The cut-off entry carries the app's own fingerprint for the chosen slice choice (None if the app cannot send
    # it) and, for a wording average, the list of wordings and no single "question": the app's find_cutoff matches
    # row["question"], so an averaged cut-off can never be used for a one-question request.
    fingerprint = fingerprints.get(choice)
    single = len(chosen_q) == 1
    row = ({"question": chosen_q[0]} if single else {"questions": chosen_q, "aggregate": "mean_p_yes"})
    row.update({"cutoff": cutoff, **{k: at_cutoff(fit["label"], fit["p_yes"], cutoff)[k]
                                     for k in ("sensitivity", "specificity", "n")}})
    app_needs = []
    if choice != app_choice or fingerprint is None:
        app_needs.append(f"slice choice {choice!r}: the app's yes/no shows {app_choice!r} slices, so this fingerprint "
                         "never matches its requests")
    if not single:
        app_needs.append("a wording average: ask every wording in `questions` about the same slices, average P(yes), "
                         "and match the list (find_cutoff matches one `question`)")
    if tcfg["modality"] == "MR":
        app_needs.append(f"scans like the ones it was fitted on: skull-stripped, cropped {chosen_s}. The app sends whole "
                         "heads of any sequence")
    app_needs += app_request_gaps(encoder.volume_cfg, tcfg["finding"], chosen_q, chosen_m)

    results = {
        "task": task, "model": opts["model_id"], "volume_backend": encoder.backend, "counts": counts,
        "request_sha256": fingerprint, "request_sha256_by_slice_choice": fingerprints, "app_slice_choice": app_choice,
        "request_source": request.source, "message_builder": opts["builder"],
        "tuning": {"n_per_class": len(split["tune"]) // 2, "grid": grid, "order": "A wordings, S slice choice, B slices",
                   "slice_counts_skipped_for_time": skipped,
                   "chosen": {"series": chosen_s, "questions": chosen_q, "aggregate": "single" if single else "mean_p_yes",
                              "slice_choice": choice, "max_slices": chosen_m, "auc": round(chosen["auc"], 3)},
                   "cutoff": cutoff, "at_cutoff": at_cutoff(fit["label"], fit["p_yes"], cutoff)},
        "held_out": {"n_per_class": min(y.count(0), y.count(1)), "planned_per_class": planned, "failed_cases": failed,
                     "auc": round(held_auc, 3),
                     "auc_95": [round(lo, 3), round(hi, 3)],
                     "at_tuned_cutoff": at_cutoff(y, p, cutoff), "at_0.5": at_cutoff(y, p, 0.5),
                     "median_slices_in_volume": float(np.median(vols_n))},
        "controls": {
            "blank_volume": {"p_yes": blank_p, "answer_at_cutoff": "yes" if blank_p >= cutoff else "no",
                             "auc": 0.5, "slices_total": blank_total},
            "swapped_volume": {"auc": round(controls["swapped"], 3), "rerun_cases": len(diffs),
                               "max_abs_difference_rerun_vs_reused": round(max(diffs), 6) if diffs else None},
        },
        "usable_in_app": not app_needs, "app_needs": app_needs,
    }

    # Extra held-out views, never used to choose anything
    if tcfg.get("size_groups_mm"):
        results["held_out"]["by_nodule_size"] = {}
        for mm in tcfg["size_groups_mm"]:
            sub = held[(held["label"] == 0) | (held["max_diameter_mm"] >= mm)]
            results["held_out"]["by_nodule_size"][f">={mm}mm"] = {
                "auc": round(auc(sub["label"], sub["p_yes"]), 3), "positives": int(sub["label"].sum())}
    if tcfg.get("source_check"):
        sc, n_sc = tcfg["source_check"], opts["n_source_check"]
        subset = [c for c in test if c["label"] == 1][:n_sc] + [c for c in test if c["label"] == 0][:n_sc]
        scores = []
        for case in subset:
            vol = load(case, chosen_s)
            res = ask(encoder.images(vol, chosen_m, caption, choice), sc["question"], request)
            record("source_check", case, chosen_s, sc["question"], choice, chosen_m, vol, res)
            scores.append(res["p_yes"])
        results["controls"]["source_check"] = {
            "question": sc["question"], "n_per_class": n_sc,
            "auc_tumour_vs_normal": round(auc([c["label"] for c in subset], scores), 3),
            "mean_p_yes": round(float(np.mean(scores)), 4)}

    t = table()
    results["timing"] = [
        {"max_slices": int(m), "questions": len(g), "seconds_mean": round(float(g["seconds"].mean()), 2),
         "seconds_max": round(float(g["seconds"].max()), 2),
         "peak_gpu_gb": None if g["peak_gb"].isna().all() else round(float(g["peak_gb"].max()), 2),
         "oom": int(g["oom"].sum())}
        for m, g in t[t["case_id"] != "blank"].groupby("max_slices")]
    results["verdict"] = verdict(held_auc, lo, controls, cfg["decision"])
    results["decision_rule"] = cfg["decision"]
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    # The shape cxr.vlm.volume_chat.find_cutoff reads (configs/volume_cutoffs.json), one entry per modality.
    (out / "cutoff.json").write_text(json.dumps({tcfg["modality"]: {
        "model": opts["model_id"], "request_sha256": fingerprint, "max_slices": chosen_m,
        "findings": {tcfg["finding"]: row},
        "series": chosen_s, "slice_choice": choice, "fitted_on": f"tuning set ({task})",
        "request_source": request.source, "usable_in_app": not app_needs, "app_needs": app_needs,
        "held_out_auc": results["held_out"]["auc"], "held_out_auc_95": results["held_out"]["auc_95"]}}, indent=2) + "\n")
    return results


def print_summary(r: dict) -> None:
    t, h, c = r["tuning"], r["held_out"], r["controls"]
    print(f"\n== {r['task']}: {r['model']} ({r['volume_backend']} slices)")
    print(f"tuning ({t['n_per_class']}+{t['n_per_class']}): chosen {t['chosen']}, cut-off {t['cutoff']}, {t['at_cutoff']}")
    for g in t["grid"]:
        score = "out of memory" if g["oom"] else f"AUC {g['tuning_auc']:.3f}"
        print(f"   {g['stage']} {g['series']!s:6s} {g['slice_choice']:6s} {g['max_slices']:>3d} slices  {score}"
              f"  {' + '.join(g['questions'])}")
    if t["slice_counts_skipped_for_time"]:
        print(f"   not tried for time: {t['slice_counts_skipped_for_time']} slices")
    print(f"held-out ({h['n_per_class']}+{h['n_per_class']}): AUC {h['auc']:.3f} (95% {h['auc_95'][0]:.3f}-{h['auc_95'][1]:.3f}),"
          f" at the tuned cut-off {h['at_tuned_cutoff']}")
    if h["failed_cases"]:
        print(f"   {h['failed_cases']} held-out cases have no score (unreadable or out of memory) and are left out")
    print(f"controls: blank P(yes) {c['blank_volume']['p_yes']:.3f} ({c['blank_volume']['answer_at_cutoff']}),"
          f" swapped AUC {c['swapped_volume']['auc']:.3f}"
          + (f", source check AUC {c['source_check']['auc_tumour_vs_normal']:.3f}" if "source_check" in c else ""))
    for row in r["timing"]:
        print(f"   {row['max_slices']:>3d} slices: {row['seconds_mean']:.1f} s per question (max {row['seconds_max']:.1f}),"
              f" peak {row['peak_gpu_gb']} GB, out of memory {row['oom']}/{row['questions']}")
    if r["app_needs"]:
        print("cut-off NOT usable in the app as it is: " + "; ".join(r["app_needs"]))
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
    ap.add_argument("--slice-choice", nargs="+", choices=SLICE_CHOICES,
                    help="override slice_choice (which slice choices tuning compares)")
    ap.add_argument("--debug", action="store_true", help="20 cases, two wordings, few slices; CPU unless --gpu")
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
            "n_questions": dbg.get("n_questions"),
            "slice_choice": list(dict.fromkeys(args.slice_choice or cfg["slice_choice"])),
            "top_k": dbg.get("wording_average_top_k", cfg["wording_average_top_k"]),
            "min_test_per_class": cfg["min_test_per_class"]}
    if "region" in opts["slice_choice"]:
        region_chat_slices()  # fail now, not after hours of tuning, if Part R's code is missing
    hours = args.hours if args.hours is not None else (0 if args.debug else cfg["time_budget_hours"])
    opts["deadline"] = time.time() + hours * 3600 if hours else None
    if args.max_slices:
        opts["wording_slices"] = min(args.max_slices)
    if opts["wording_slices"] not in opts["max_slices"]:
        opts["max_slices"] = [opts["wording_slices"], *opts["max_slices"]]

    model, processor = load_vlm(model_id, "float32" if cpu else vlm["dtype"], vlm["load_in_4bit"] and not cpu,
                                "cpu" if cpu else None, None if cpu else vlm["device_map"], vlm["max_memory"],
                                vlm["image_tokens"])
    build, _, caption, builder = request_tools()
    opts["builder"] = builder
    ask = Asker(model, processor, build)
    app_config = ROOT / cfg["app_config"]
    volume_cfg = load_config(app_config) if app_config.is_file() else None  # the app's regions: and chat: settings
    encoder = Encoder(cfg, prefer_package=not args.local_encoder, volume_cfg=volume_cfg)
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
        fingerprints, app_choice = app_fingerprints(request.system, request.intro, task_opts["slice_choice"],
                                                    volume_cfg)
        shown = {c: (h or "none")[:12] for c, h in fingerprints.items()}
        print(f"[{task}] request {shown} from {request.source}; messages from {builder}; the app shows "
              f"{app_choice} slices", flush=True)
        summaries.append(run_task(task, cfg, tcfg, split, counts, ask, encoder, load, args.out / task, task_opts,
                                  request, fingerprints, app_choice, caption))
    for r in summaries:
        print_summary(r)
    print(f"\nsaved to {args.out}. AI output on public research data, not a diagnosis.")


if __name__ == "__main__":
    main()
