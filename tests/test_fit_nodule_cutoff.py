"""The display cut-off of the CT nodule detector (scripts/fit_nodule_cutoff.py) on made-up scores."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fit_nodule_cutoff as F

CFG = {"grid": [0.5, 0.7, 0.9], "keep": 0.99}


def test_each_half_is_measured_with_the_other_halfs_cutoff():
    names = [str(i) for i in range(40)]
    zero, one = [n for n in names if F.half(n) == 0], [n for n in names if F.half(n) == 1]
    assert zero and one
    # half 0 could go up to 0.9, half 1 only to 0.7: at 0.9 it would lose its nodules
    rows = [{"patient": n, "hits": [0.95], "wrong": [0.8]} for n in zero] + [{"patient": n, "hits": [0.8, None], "wrong": [0.6]} for n in one]
    out = F.fit(rows, CFG, bootstrap=20)
    assert out["cutoffs_of_the_halves"] == [0.7, 0.9] and out["cutoff"] == 0.7
    assert out["found"] == round(len(zero) / (len(zero) + 2 * len(one)), 3)  # half 1 loses everything, and it shows
    assert out["wrong_per_scan"] == round(len(zero) / 40, 3)


def test_debug_run():
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_nodule_cutoff.py"), "--debug"], check=True, capture_output=True, text=True)
    assert 0.5 <= json.loads(run.stdout)["cutoff"] <= 0.95
