"""The patient summary uses everyday words: no model names, scores or English terms."""
import json
import re
from pathlib import Path

import pytest

from backend.config.translations import PATHOLOGY_PLAIN_UZ, PATHOLOGY_TRANSLATIONS_UZ
from backend.services.inference_orchestrator import plain_summary

DEMO = json.loads((Path(__file__).parents[1] / "backend" / "demo_scans.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("disease", PATHOLOGY_TRANSLATIONS_UZ)
def test_every_finding_has_a_plain_summary(disease):
    for text in plain_summary(disease):  # the page, the printed report
        assert not re.search(r"\d|densenet|xray|model|score|_", text, re.IGNORECASE)
        assert "shifokor tasdiqlashi shart" in text  # the doctor's check is never dropped
        assert disease == "Norma" or PATHOLOGY_PLAIN_UZ[disease] in text


@pytest.mark.parametrize("name", DEMO)
def test_demo_patients_have_the_same_summary_as_an_upload(name):
    scan = DEMO[name]
    assert (scan["findings"]["summary"], scan["findings"]["simple_lang"]) == plain_summary(scan["diagnosis_eng"])
