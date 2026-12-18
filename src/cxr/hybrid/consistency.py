"""Consistency between the classifier and the draft report.

Two independent views of one image: the DenseNet classifier sees only pixels, the VLM writes
text. CheXbert turns the draft into 14 finding labels; on the 11 labels both models name, a
disagreement becomes a flag with its reason. Neither model is treated as ground truth: a flag
asks the radiologist to look, it does not say which side is right.
"""
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

from cxr.eval.metrics import CHEXBERT_LABELS

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "hybrid.yaml"
_INDEX = {label: i for i, label in enumerate(CHEXBERT_LABELS)}


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


def map_scores(scores: dict[str, float], label_map: dict[str, str]) -> dict[str, float]:
    """Classifier pathology scores -> {CheXbert label: score}, only for labels both models name."""
    return {chex: float(scores[xrv]) for xrv, chex in label_map.items() if xrv in scores}


def youden_threshold(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    """The score cut-off that maximises Youden's J = sensitivity + specificity - 1.

    J weighs a missed finding and a false alarm equally, which suits a flagger: we have no
    agreed cost ratio yet. (The radiologist review in Phase 8 could set one.)
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(np.asarray(y_true), np.asarray(y_score))
    best = int(np.argmax(tpr - fpr))
    return float(min(thr[best], 1.0))  # roc_curve's first cut-off is +inf ("flag nothing")


def fit_thresholds(scores: Sequence[dict[str, float]], ref_rows: np.ndarray, default: float,
                   min_positives: int) -> dict[str, dict]:
    """Per-label threshold fitted on validation: classifier scores vs. CheXbert labels of the
    reference reports. Labels with too few positives (or negatives) keep `default`."""
    from sklearn.metrics import roc_auc_score

    out = {}
    for label in scores[0]:
        y = np.asarray(ref_rows)[:, _INDEX[label]]
        s = np.array([row[label] for row in scores])
        n_pos = int(y.sum())
        fitted = min(n_pos, len(y) - n_pos) >= min_positives
        out[label] = {
            "threshold": youden_threshold(y, s) if fitted else default,
            "fitted": fitted,
            "n": len(y),
            "n_pos": n_pos,
            "auroc": float(roc_auc_score(y, s)) if 0 < n_pos < len(y) else None,
        }
    return out


def load_thresholds(path: str | Path | None, labels: Sequence[str], default: float) -> dict[str, float]:
    """{label: threshold} for every mapped label; missing file or label -> default."""
    fitted = json.loads(Path(path).read_text()) if path and Path(path).exists() else {}
    return {label: float(fitted.get(label, {}).get("threshold", default)) for label in labels}


def check(scores: dict[str, float], report_row: Sequence[int] | np.ndarray,
          thresholds: dict[str, float]) -> list[dict]:
    """Flags for one study, most confident disagreement first.

    scores: mapped classifier scores. report_row: CheXbert 0/1 row of the draft (uncertain
    mentions count as reported, as in the metrics).
    """
    flags = []
    for label, score in scores.items():
        t = thresholds[label]
        reported = bool(report_row[_INDEX[label]])
        if score >= t and not reported:
            kind = "classifier_only"
            reason = (f"The classifier scores {label} at {score:.2f} (threshold {t:.2f}), "
                      "but the draft does not report it.")
        elif score < t and reported:
            kind = "report_only"
            reason = f"The draft reports {label}, but the classifier scores it only {score:.2f} (threshold {t:.2f})."
        else:
            continue
        flags.append({"label": label, "kind": kind, "score": round(score, 4), "threshold": round(t, 4),
                      "reason": reason})
    return sorted(flags, key=lambda f: abs(f["score"] - f["threshold"]), reverse=True)


def answer_mentions(labeler, text: str, terms: Sequence[Sequence[str]]) -> dict[str, str]:
    """What a chat answer says: {CheXbert label: "present" | "absent" | "uncertain"}.

    labeler: a CheXbertLabeler. Its normal output folds "denied" and "not mentioned" into one 0, which
    is right for scoring reports but not here: denying a finding can be wrong, silence is not a claim.
    CheXbert's own "classification" mode keeps them apart.
    terms: [(pattern, report term)]. CheXbert learned from reports and does not recognise everyday
    words such as "fluid around the lungs", so they are replaced first.
    """
    for pattern, term in terms:
        text = re.sub(pattern, term, text, flags=re.IGNORECASE)
    words = {1: "present", 0: "absent", -1: "uncertain"}
    row = labeler._model.get_label(text, mode="classification")
    # "No Finding" is dropped: CheXbert also gives it to "Yes." and to "I cannot judge this."
    return {label: words[v] for label, v in zip(CHEXBERT_LABELS, row, strict=True) if v != "" and label != "No Finding"}


def check_answer(scores: dict[str, float], mentions: dict[str, str], thresholds: dict[str, float]) -> dict:
    """Compare a chat answer with the classifier: {"status", "flags"}, contradictions first.

    Unlike `check` for full reports, silence is not a contradiction: an answer about the heart need not
    mention the lungs. A high score the answer is silent about is still listed (not_mentioned), because
    the worst failure we measured is an abnormal X-ray described as "the lungs are clear".
    "no_conflict" does not mean correct: both models can miss the same finding.
    """
    flags, compared = [], False
    for label, score in scores.items():
        t, said = thresholds[label], mentions.get(label)
        compared = compared or said in ("present", "absent")
        if score >= t and said == "absent":
            kind = "answer_denies"
        elif score < t and said == "present":
            kind = "answer_reports"
        elif score >= t and said is None:
            kind = "not_mentioned"
        else:
            continue
        flags.append({"label": label, "kind": kind, "score": round(score, 4), "threshold": round(t, 4)})
    flags.sort(key=lambda f: (f["kind"] == "not_mentioned", -abs(f["score"] - f["threshold"])))
    if any(f["kind"] != "not_mentioned" for f in flags):
        status = "conflict"
    else:
        status = "no_conflict" if compared else "not_checked"
    return {"status": status, "flags": flags}


def classifier_hint(scores: dict[str, float], thresholds: dict[str, float]) -> str:
    """Classifier scores as prompt lines for the VLM (the template supplies the caveat)."""
    rows = sorted(scores.items(), key=lambda kv: kv[1] - thresholds[kv[0]], reverse=True)
    return "\n".join(f"- {label}: {'likely' if s >= thresholds[label] else 'unlikely'} "
                     f"(score {s:.2f}, threshold {thresholds[label]:.2f})" for label, s in rows)


def summarize(flags: Sequence[list[dict]], hyp_rows: np.ndarray, ref_rows: np.ndarray,
              labels: Sequence[str]) -> dict:
    """How useful are the flags against the reference reports?

    flag_precision: share of flags where the reference sides with the classifier, i.e. the flag
    points at a real error in the draft. error_recall: share of draft errors (on the mapped
    labels) that got a flag.
    """
    kinds: Counter = Counter()
    confirmed = errors = caught = 0
    for study_flags, hyp, ref in zip(flags, hyp_rows, ref_rows, strict=True):
        for f in study_flags:
            kinds[f["kind"]] += 1
            ref_pos = bool(ref[_INDEX[f["label"]]])
            confirmed += ref_pos if f["kind"] == "classifier_only" else not ref_pos
        flagged = {f["label"] for f in study_flags}
        for label in labels:
            if hyp[_INDEX[label]] != ref[_INDEX[label]]:
                errors += 1
                caught += label in flagged
    n_flags = sum(kinds.values())
    return {
        "n_studies": len(flags),
        "studies_flagged": sum(bool(f) for f in flags),
        "n_flags": n_flags,
        "classifier_only": kinds["classifier_only"],
        "report_only": kinds["report_only"],
        "flag_precision": confirmed / n_flags if n_flags else None,
        "draft_errors": errors,
        "error_recall": caught / errors if errors else None,
    }
