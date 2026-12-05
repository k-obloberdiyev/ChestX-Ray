"""Split a free-text radiology report (MIMIC-CXR style) into Indication, Findings, Impression.

MIMIC reports are plain text with upper-case headers at the start of a line, e.g.

    INDICATION: ___ with cough.
    FINDINGS: The lungs are clear. ...
    IMPRESSION: No acute cardiopulmonary process.
    NOTIFICATION: ...

Every upper-case "HEADER:" ends the previous section, so trailing blocks such as NOTIFICATION
or RECOMMENDATION(S) never leak into the impression. Reports with neither Findings nor
Impression come back with both empty; the dataset builder drops them and counts them.
"""
import re

HEADER = re.compile(r"^[ \t]*([A-Z][A-Z /&,()-]*[A-Z)]):", re.MULTILINE)

ALIASES = {
    "indication": ["INDICATION", "CLINICAL INDICATION", "HISTORY", "CLINICAL HISTORY", "REASON FOR EXAM",
                   "REASON FOR EXAMINATION", "CLINICAL INFORMATION"],
    "findings": ["FINDINGS", "FINDINGS AND IMPRESSION"],
    "impression": ["IMPRESSION", "CONCLUSION", "CONCLUSIONS"],
}


def _clean(text: str) -> str:
    return " ".join(text.split())


def split_sections(text: str) -> dict[str, str]:
    """All "HEADER:" sections in order of appearance; a repeated header's bodies are joined."""
    matches = list(HEADER.finditer(text))
    sections: dict[str, str] = {}
    for m, nxt in zip(matches, matches[1:] + [None]):
        name = _clean(m.group(1))
        body = _clean(text[m.end(): nxt.start() if nxt else len(text)])
        sections[name] = f"{sections[name]} {body}".strip() if name in sections else body
    return sections


def parse_report(text: str) -> dict[str, str]:
    """{"indication", "findings", "impression"}; missing sections are empty strings."""
    sections = split_sections(text)
    return {
        key: next((sections[n] for n in names if sections.get(n)), "")
        for key, names in ALIASES.items()
    }
