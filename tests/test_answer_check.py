"""Answer check for the X-ray chat: what an answer says about a finding vs. the classifier's score."""
from pathlib import Path

import pytest

from cxr.eval import CheXbertLabeler
from cxr.eval.metrics import CHEXBERT_LABELS
from cxr.hybrid import answer_mentions, check_answer, load_config

THRESHOLDS = {"Pleural Effusion": 0.5, "Cardiomegaly": 0.5, "Pneumothorax": 0.4}


def _chexbert_cached():
    from appdirs import user_cache_dir

    return (Path(user_cache_dir("chexbert")) / "chexbert.pth").exists()


class FakeLabeler:
    """Stands in for CheXbertLabeler: returns fixed labels and records the text it was given."""

    def __init__(self, **labels):
        self._model, self.labels, self.seen = self, labels, []

    def get_label(self, text, mode):
        assert mode == "classification"  # the mode that keeps "denied" apart from "not mentioned"
        self.seen.append(text)
        return [self.labels.get(label.replace(" ", "_"), "") for label in CHEXBERT_LABELS]


def kinds(result):
    return {f["label"]: f["kind"] for f in result["flags"]}


def test_contradictions_are_flagged_both_ways():
    scores = {"Pleural Effusion": 0.9, "Cardiomegaly": 0.1, "Pneumothorax": 0.1}
    result = check_answer(scores, {"Pleural Effusion": "absent", "Cardiomegaly": "present"}, THRESHOLDS)
    assert result["status"] == "conflict"
    assert kinds(result) == {"Pleural Effusion": "answer_denies", "Cardiomegaly": "answer_reports"}


def test_no_conflict_when_both_say_the_same():
    scores = {"Pleural Effusion": 0.9, "Cardiomegaly": 0.1, "Pneumothorax": 0.1}
    result = check_answer(scores, {"Pleural Effusion": "present", "Cardiomegaly": "absent"}, THRESHOLDS)
    assert result == {"status": "no_conflict", "flags": []}


def test_high_score_the_answer_is_silent_about():
    # "The lungs are clear" names no finding: the doctor must still hear about the classifier's score.
    result = check_answer({"Cardiomegaly": 0.1, "Pneumothorax": 0.8}, {"Cardiomegaly": "absent"}, THRESHOLDS)
    assert result["status"] == "no_conflict"
    assert kinds(result) == {"Pneumothorax": "not_mentioned"}


@pytest.mark.parametrize("mentions", [{}, {"Pleural Effusion": "uncertain"}, {"Support Devices": "present"}])
def test_nothing_to_compare_is_not_checked(mentions):
    result = check_answer({"Pleural Effusion": 0.9}, mentions, THRESHOLDS)
    assert result["status"] == "not_checked"
    # An uncertain mention is still a mention, so it is not listed as missing from the answer.
    assert kinds(result) == ({} if "Pleural Effusion" in mentions else {"Pleural Effusion": "not_mentioned"})


def test_contradictions_come_before_silences():
    scores = {"Pneumothorax": 0.99, "Cardiomegaly": 0.45, "Pleural Effusion": 0.6}
    result = check_answer(scores, {"Cardiomegaly": "present", "Pleural Effusion": "absent"}, THRESHOLDS)
    assert [f["label"] for f in result["flags"]] == ["Pleural Effusion", "Cardiomegaly", "Pneumothorax"]


def test_mentions_keep_denied_apart_from_not_mentioned():
    labeler = FakeLabeler(Pneumothorax=0, Cardiomegaly=1, Edema=-1, No_Finding=1)
    # "No Finding" is dropped: CheXbert also gives it to "Yes." and "I cannot judge this."
    assert answer_mentions(labeler, "text", []) == {
        "Pneumothorax": "absent", "Cardiomegaly": "present", "Edema": "uncertain"}


@pytest.mark.parametrize("plain, term", [
    ("There is no visible fluid around the lungs.", "pleural effusion"),
    ("There is fluid around the left lung.", "pleural effusion"),
    ("I see Fluid in the pleural space on the right.", "pleural effusion"),
    ("There is a collapsed lung on the left.", "pneumothorax"),
    ("There is air in the pleural space.", "pneumothorax"),
])
def test_plain_words_become_report_terms(plain, term):
    labeler = FakeLabeler()
    answer_mentions(labeler, plain, load_config()["answer_terms"])
    assert term in labeler.seen[0]


def test_report_wording_is_left_alone():
    labeler, text = FakeLabeler(), "The lungs are clear. No fluid overload."
    answer_mentions(labeler, text, load_config()["answer_terms"])
    assert labeler.seen == [text]


@pytest.mark.skipif(not _chexbert_cached(), reason="CheXbert weights not downloaded")
def test_real_chexbert_reads_medgemma_answers():
    """Wording taken from MedGemma 1.5's answers on Kaggle (results/chat_eval/)."""
    labeler, terms = CheXbertLabeler(), load_config()["answer_terms"]
    read = lambda text: answer_mentions(labeler, text, terms)
    assert read("Based on the provided image, there is no visible fluid around the lungs. "
                "The lung fields appear clear.") == {"Pleural Effusion": "absent"}
    assert read("There is fluid around the left lung.")["Pleural Effusion"] == "present"
    assert read("There is a collapsed lung on the right.")["Pneumothorax"] == "present"
    assert read("The heart appears enlarged.")["Cardiomegaly"] == "present"
    assert read("Yes.") == read("I cannot judge this from a single frontal view.") == {}
