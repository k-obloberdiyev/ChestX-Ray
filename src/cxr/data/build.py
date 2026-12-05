"""Turn per-image metadata + reports into one JSONL record per study.

Generic steps (any dataset):
  1. keep frontal views only and pick one image per study (PA before AP: PA is the standard
     upright view with less magnification, so it is the better single image),
  2. link each study to the same subject's most recent strictly-earlier study (the "prior"),
  3. write {split}.jsonl with current/prior image, prior report, indication and targets.

Dataset adapters (mimic_studies, iu_xray_studies) produce the common table:
  subject_id, study_id, split, image, view, study_dt (NaT if unknown), indication, findings, impression
Image paths stay relative to the dataset root so the JSONL never embeds a machine's paths.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cxr.data.sections import parse_report

VIEW_RANK = {"PA": 0, "AP": 1, "FRONTAL": 2}
COLUMNS = ["subject_id", "study_id", "split", "image", "view", "study_dt", "indication", "findings", "impression"]


def pick_frontal(images: pd.DataFrame) -> pd.DataFrame:
    """One frontal image per study: PA, then AP, then generic frontal; ties by image path."""
    df = images[images["view"].isin(VIEW_RANK)].assign(_rank=lambda d: d["view"].map(VIEW_RANK))
    return df.sort_values(["study_id", "_rank", "image"]).drop_duplicates("study_id").drop(columns="_rank")


def pair_priors(studies: pd.DataFrame) -> pd.DataFrame:
    """Add prior_study_id / prior_image / prior_report from the subject's latest earlier study.

    "Earlier" is strict: two studies with the same timestamp are not each other's prior, since
    we cannot tell which came first. Studies without a timestamp get no prior.
    """
    df = studies.reset_index(drop=True)
    df["prior_study_id"] = None
    df["prior_image"] = None
    df["prior_report"] = None
    dated = df[df["study_dt"].notna()].sort_values("study_dt")
    if dated.empty:
        return df
    prior = dated[["subject_id", "study_id", "study_dt", "image", "findings", "impression"]].rename(
        columns={"study_id": "p_study", "study_dt": "p_dt", "image": "p_image", "findings": "p_f", "impression": "p_i"}
    )
    merged = pd.merge_asof(
        dated.reset_index(), prior, left_on="study_dt", right_on="p_dt", by="subject_id",
        allow_exact_matches=False, direction="backward",
    ).set_index("index")
    has = merged["p_study"].notna()
    df.loc[merged.index[has], "prior_study_id"] = merged.loc[has, "p_study"]
    df.loc[merged.index[has], "prior_image"] = merged.loc[has, "p_image"]
    df.loc[merged.index[has], "prior_report"] = [
        format_report(f, i) for f, i in zip(merged.loc[has, "p_f"], merged.loc[has, "p_i"])
    ]
    return df


def format_report(findings: str, impression: str) -> str | None:
    """Prior report as text for the prompt; None if the prior had neither section."""
    parts = [f"FINDINGS: {findings}" if findings else "", f"IMPRESSION: {impression}" if impression else ""]
    return "\n".join(p for p in parts if p) or None


def build_records(images: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Common table (one row per image) -> one row per study with priors. Returns (records, dropped)."""
    studies = pick_frontal(images)
    dropped = {"no_frontal_view": images["study_id"].nunique() - studies["study_id"].nunique()}
    # Priors are linked before dropping empty targets: a study with no usable report can't be a
    # training target, but its image can still be another study's prior.
    records = pair_priors(studies)
    empty = (records["findings"] == "") & (records["impression"] == "")
    dropped["no_findings_or_impression"] = int(empty.sum())
    return records[~empty].reset_index(drop=True), dropped


def write_jsonl(records: pd.DataFrame, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["study_id", "subject_id", "split", "image", "prior_study_id", "prior_image", "prior_report",
            "indication", "findings", "impression"]
    counts = {}
    for split, group in records.sort_values(["subject_id", "study_dt", "study_id"]).groupby("split"):
        rows = group[keys].to_dict("records")
        with open(out_dir / f"{split}.jsonl", "w") as f:
            f.writelines(json.dumps({k: (None if pd.isna(v) else v) for k, v in r.items()}) + "\n" for r in rows)
        counts[split] = len(group)
    return counts


# --- MIMIC-CXR-JPG ----------------------------------------------------------------------------

def _study_datetime(date: pd.Series, time: pd.Series) -> pd.Series:
    """StudyDate (YYYYMMDD) + StudyTime (HHMMSS.fff) -> Timestamp."""
    t = time.astype(float)
    seconds = (t // 10000) * 3600 + (t // 100 % 100) * 60 + t % 100
    return pd.to_datetime(date.astype(int).astype(str), format="%Y%m%d") + pd.to_timedelta(seconds, unit="s")


def mimic_studies(root: Path, reports_root: Path, metadata_csv: str, split_csv: str) -> pd.DataFrame:
    """Common table from MIMIC-CXR-JPG metadata + the official split + MIMIC-CXR report .txt files."""
    meta = pd.read_csv(root / metadata_csv, dtype={"subject_id": str, "study_id": str, "dicom_id": str})
    split = pd.read_csv(root / split_csv, dtype={"subject_id": str, "study_id": str, "dicom_id": str})
    df = meta.merge(split[["dicom_id", "split"]], on="dicom_id", how="inner")
    rel = "files/p" + df["subject_id"].str[:2] + "/p" + df["subject_id"] + "/s" + df["study_id"]
    df["image"] = rel + "/" + df["dicom_id"] + ".jpg"
    df["view"] = df["ViewPosition"].fillna("").str.upper()
    df["study_dt"] = _study_datetime(df["StudyDate"], df["StudyTime"])

    sections = {}
    for study_id, report_rel in zip(df["study_id"], rel):
        if study_id not in sections:
            path = reports_root / f"{report_rel}.txt"
            sections[study_id] = parse_report(path.read_text()) if path.exists() else dict.fromkeys(
                ("indication", "findings", "impression"), "")
    for key in ("indication", "findings", "impression"):
        df[key] = df["study_id"].map(lambda s, k=key: sections[s][k])
    return df[COLUMNS]


# --- IU X-ray (Kaggle "Chest X-rays (Indiana University)" CSV release) ------------------------

def iu_xray_studies(root: Path, reports_csv: str, projections_csv: str, images_dir: str,
                    split_fractions: dict[str, float], seed: int) -> pd.DataFrame:
    """Common table for IU X-ray. One study per uid; no dates, so no priors.

    IU X-ray has no official split, so uids are shuffled with a fixed seed and cut by
    split_fractions (e.g. {"train": 0.7, "validate": 0.1, "test": 0.2}). Change the seed and
    every downstream number changes, so keep it fixed once results exist.
    """
    reports = pd.read_csv(root / reports_csv, dtype={"uid": str}).fillna("")
    proj = pd.read_csv(root / projections_csv, dtype={"uid": str})
    df = proj.merge(reports[["uid", "indication", "findings", "impression"]], on="uid", how="inner")
    df["subject_id"] = df["study_id"] = df["uid"]
    df["image"] = images_dir.rstrip("/") + "/" + df["filename"]
    df["view"] = df["projection"].str.upper()
    df["study_dt"] = pd.NaT
    for key in ("indication", "findings", "impression"):
        df[key] = df[key].map(lambda s: " ".join(str(s).split()))

    uids = np.array(sorted(df["uid"].unique()))
    np.random.default_rng(seed).shuffle(uids)
    bounds = np.cumsum([0] + [round(f * len(uids)) for f in split_fractions.values()])
    bounds[-1] = len(uids)
    split_of = {u: name for name, lo, hi in zip(split_fractions, bounds, bounds[1:]) for u in uids[lo:hi]}
    df["split"] = df["uid"].map(split_of)
    return df[COLUMNS]
