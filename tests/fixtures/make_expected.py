"""Write expected classifier outputs for the fixtures (the Phase 1 regression baseline).

Regenerate only when a prediction change is intended (new weights, new preprocessing):
    python tests/fixtures/make_expected.py
"""
import json
from pathlib import Path

from cxr.classifier import predict

OUT_DIR = Path(__file__).parent

if __name__ == "__main__":
    expected = {p.name: predict(p) for p in sorted(OUT_DIR.glob("synthetic_*.png"))}
    (OUT_DIR / "expected_predictions.json").write_text(json.dumps(expected, indent=1) + "\n")
