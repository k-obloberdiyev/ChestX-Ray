"""Report section parser on synthetic MIMIC-style reports."""
from cxr.data.sections import parse_report, split_sections

MIMIC_STYLE = """                                 FINAL REPORT
 EXAMINATION:  CHEST (PA AND LAT)

 INDICATION:  ___F with cough.

 COMPARISON:  None.

 FINDINGS:

 The lungs are clear. No pleural effusion
 or pneumothorax.

 IMPRESSION:

 No acute cardiopulmonary process.
"""


def test_mimic_style_report():
    assert parse_report(MIMIC_STYLE) == {
        "indication": "___F with cough.",
        "findings": "The lungs are clear. No pleural effusion or pneumothorax.",
        "impression": "No acute cardiopulmonary process.",
    }


def test_aliases_and_trailing_block_excluded():
    text = (" CLINICAL HISTORY: Fever.\n FINDINGS: RLL opacity.\n CONCLUSION: Pneumonia.\n"
            " NOTIFICATION: Discussed with Dr. ___ at 10:00.\n")
    assert parse_report(text) == {"indication": "Fever.", "findings": "RLL opacity.", "impression": "Pneumonia."}


def test_missing_sections_are_empty():
    assert parse_report(" FINAL REPORT\n WET READ: ___ 3:15 PM no acute process\n") == {
        "indication": "", "findings": "", "impression": ""}
    assert parse_report("") == {"indication": "", "findings": "", "impression": ""}


def test_mixed_case_and_times_are_not_headers():
    text = " FINDINGS: Compared to prior: unchanged.\n Called at 10:30.\n IMPRESSION: Stable."
    assert parse_report(text)["findings"] == "Compared to prior: unchanged. Called at 10:30."


def test_repeated_header_is_joined():
    assert split_sections(" FINDINGS: A.\n IMPRESSION: B.\n FINDINGS: C.")["FINDINGS"] == "A. C."


def test_combined_findings_and_impression_header():
    out = parse_report(" FINDINGS AND IMPRESSION: Clear lungs.")
    assert out["findings"] == "Clear lungs." and out["impression"] == ""


def test_first_non_empty_alias_wins():
    out = parse_report(" HISTORY:\n INDICATION: Chest pain.\n FINDINGS: Clear.")
    assert out["indication"] == "Chest pain."
