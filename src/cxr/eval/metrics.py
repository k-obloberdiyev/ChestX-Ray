"""Report-generation metrics.

Clinical (the ones that matter):
  * CheXbert F1: label both reports with CheXbert (14 observations; uncertain counts as
    positive, the usual report-generation convention), then F1 between the label sets.
    Micro averages over every (report, label) decision, so common findings dominate; macro
    averages per-label F1, so a missed rare finding hurts as much as a missed common one.
    "5" = the 5 frequent labels most papers also report.
  * RadGraph F1: overlap of extracted entities/relations. "partial" is the headline number.
Lexical (reference only; they barely track clinical correctness): BLEU-4, ROUGE-L.

The scorers are passed in as callables so unit tests can use fake labelers on CPU in
milliseconds; CheXbertLabeler / RadGraphScorer wrap the real models.
"""
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import f1_score

CHEXBERT_LABELS = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
    "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices", "No Finding",
]
CHEXBERT_5 = ["Cardiomegaly", "Edema", "Consolidation", "Atelectasis", "Pleural Effusion"]

Labeler = Callable[[Sequence[str]], np.ndarray]  # reports -> (n, 14) 0/1 array
GraphScorer = Callable[[Sequence[str], Sequence[str]], dict[str, float]]  # (hyps, refs) -> scores


def label_f1(ref: np.ndarray, hyp: np.ndarray) -> dict[str, float]:
    """F1 between (n, 14) label matrices.

    zero_division=1: a label absent from both reference and prediction counts as perfect
    agreement, so identical reports always score 1.0 even on small sets.
    """
    idx5 = [CHEXBERT_LABELS.index(name) for name in CHEXBERT_5]
    out = {
        "chexbert_f1_micro14": f1_score(ref, hyp, average="micro", zero_division=1.0),
        "chexbert_f1_macro14": f1_score(ref, hyp, average="macro", zero_division=1.0),
        "chexbert_f1_micro5": f1_score(ref[:, idx5], hyp[:, idx5], average="micro", zero_division=1.0),
        "chexbert_f1_macro5": f1_score(ref[:, idx5], hyp[:, idx5], average="macro", zero_division=1.0),
    }
    per_label = f1_score(ref, hyp, average=None, zero_division=1.0)
    out.update({f"f1_{name}": score for name, score in zip(CHEXBERT_LABELS, per_label)})
    return {k: float(v) for k, v in out.items()}


def bleu4(hyps: Sequence[str], refs: Sequence[str]) -> float:
    import sacrebleu

    return sacrebleu.corpus_bleu(list(hyps), [list(refs)], lowercase=True).score / 100


def rouge_l(hyps: Sequence[str], refs: Sequence[str]) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return float(np.mean([scorer.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)]))


def evaluate(
    hyps: Sequence[str],
    refs: Sequence[str],
    labeler: Labeler | None = None,
    radgraph: GraphScorer | None = None,
) -> dict[str, float]:
    """All metrics for aligned prediction/reference lists. Clinical ones need their scorer."""
    if len(hyps) != len(refs) or not refs:
        raise ValueError(f"need equal, non-empty lists; got {len(hyps)} predictions and {len(refs)} references")
    out = {"n": len(refs), "bleu4": bleu4(hyps, refs), "rouge_l": rouge_l(hyps, refs)}
    if labeler is not None:
        out.update(label_f1(labeler(refs), labeler(hyps)))
    if radgraph is not None:
        out.update(radgraph(hyps, refs))
    return out


class CheXbertLabeler:
    """The CheXbert labeler from the f1chexbert package (weights: StanfordAIMI/RRG_scorers)."""

    def __init__(self, device: str = "cpu"):
        from f1chexbert.f1chexbert import CACHE_DIR, F1CheXbert
        from huggingface_hub import hf_hub_download

        # f1chexbert 0.0.2 downloads with an argument newer huggingface_hub ignores, leaving the
        # weights where it then can't find them. Fetch them to the exact path it loads from.
        hf_hub_download(repo_id="StanfordAIMI/RRG_scorers", filename="chexbert.pth", local_dir=CACHE_DIR)
        self._model = F1CheXbert(device=device)

    def __call__(self, reports: Sequence[str]) -> np.ndarray:
        import torch

        with torch.no_grad():
            return np.array([self._model.get_label(r.strip()) for r in reports], dtype=int)


class RadGraphScorer:
    """RadGraph F1 (radgraph-xl). Returns simple / partial / complete; partial is the headline."""

    def __init__(self):
        from radgraph import F1RadGraph

        self._model = F1RadGraph(reward_level="all")

    def __call__(self, hyps: Sequence[str], refs: Sequence[str]) -> dict[str, float]:
        simple, partial, complete = self._model(refs=list(refs), hyps=list(hyps))[0]
        return {"radgraph_f1_simple": float(simple), "radgraph_f1_partial": float(partial),
                "radgraph_f1_complete": float(complete)}
