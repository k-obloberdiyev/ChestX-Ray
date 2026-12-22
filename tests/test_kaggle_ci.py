"""scripts/kaggle_ci.py without the network: the notebook source compiles and the upload holds tracked files only."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import kaggle_ci

CFG = yaml.safe_load((ROOT / "configs/kaggle_ci.yaml").read_text())


def test_notebook_source_compiles_and_carries_the_steps():
    src = kaggle_ci.kernel_source(CFG, "abc123", ["tests/test_regions.py"])
    compile(src, "run.py", "exec")
    assert "pytest -q -rs -p no:cacheprovider tests/test_regions.py" in src and "'abc123'" in src


def test_upload_is_the_commit_only(tmp_path):
    if subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=False, capture_output=True).returncode:
        return  # not a git checkout (e.g. an exported copy): nothing to pack
    commit = kaggle_ci.pack("HEAD", tmp_path)
    names = set(zipfile.ZipFile(tmp_path / "repo.zip").namelist())
    assert ".ci_commit" in names and "pyproject.toml" in names
    tracked = set(subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", commit],
                                 check=True, capture_output=True, text=True).stdout.split())
    assert {n for n in names if not n.endswith("/")} - {".ci_commit"} <= tracked


def test_metadata_is_private_cpu_with_the_dataset(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "k").mkdir()
    dataset, _kernel = kaggle_ci.write_metadata(CFG, "someone", tmp_path / "d", tmp_path / "k")
    meta = json.loads((tmp_path / "k" / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_gpu"] and meta["dataset_sources"] == [dataset]
