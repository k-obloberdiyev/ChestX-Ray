"""scripts/fetch_models.py without the network: --debug, pinning by sha256 and size, safe paths.

Downloads go through file:// URLs to files written in tmp_path.
"""
import copy
import hashlib

import pytest
import yaml

from cxr.volume import load_config
from scripts import fetch_models

CFG = load_config()


def _local_cfg(tmp_path, payload: bytes, digest: str | None = None, size: int | None = None) -> dict:
    src = tmp_path / "remote" / "rev1" / "models" / "model.pt"
    src.parent.mkdir(parents=True)
    src.write_bytes(payload)
    cfg = copy.deepcopy(CFG)
    ct = cfg["findings"]["CT"]
    ct["source"] = {"url": (tmp_path / "remote").as_uri() + "/{revision}/{path}", "revision": "rev1",
                    "files": [{"path": "models/model.pt", "bytes": size or len(payload),
                               "sha256": digest or hashlib.sha256(payload).hexdigest()}]}
    return cfg


def _write(tmp_path, cfg) -> str:
    p = tmp_path / "volume.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_debug_checks_the_real_config_and_fetches_nothing(tmp_path, capsys):
    assert fetch_models.main(["--debug", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "huggingface.co/MONAI/lung_nodule_ct_detection/resolve/" in out and "models/model.pt" in out
    assert CFG["findings"]["CT"]["source"]["revision"] in out
    assert "Would fetch 83.7 MB" in out
    assert not any(tmp_path.iterdir())


def test_fetches_once_and_then_skips(tmp_path, capsys):
    cfg = _local_cfg(tmp_path, b"weights")
    out = tmp_path / "models"
    assert fetch_models.main(["--config", _write(tmp_path, cfg), "--out", str(out)]) == 0
    dest = out / "lung_nodule_ct_detection" / "models" / "model.pt"
    assert dest.read_bytes() == b"weights" and "fetched" in capsys.readouterr().out
    assert fetch_models.main(["--config", _write(tmp_path, cfg), "--out", str(out)]) == 0
    assert "... ok" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["sha", "size"])
def test_a_file_that_does_not_match_its_pin_is_refused(tmp_path, bad):
    cfg = _local_cfg(tmp_path, b"weights", digest="0" * 64 if bad == "sha" else None,
                     size=3 if bad == "size" else None)
    out = tmp_path / "models"
    with pytest.raises(ValueError):
        fetch_models.main(["--config", _write(tmp_path, cfg), "--out", str(out)])
    folder = out / "lung_nodule_ct_detection" / "models"
    assert not (folder / "model.pt").exists()
    assert not list(folder.glob(".part-*"))  # no half-written file left behind


def test_unsafe_or_incomplete_config_is_refused():
    cfg = copy.deepcopy(CFG)
    cfg["findings"]["CT"]["source"]["files"][0]["path"] = "../../evil.pt"
    with pytest.raises(ValueError):
        fetch_models.finders(cfg)
    cfg = copy.deepcopy(CFG)
    cfg["findings"]["CT"]["weights"] = "models/other.pt"
    with pytest.raises(ValueError):
        fetch_models.finders(cfg)
    with pytest.raises(ValueError):
        fetch_models.finders(CFG, only=["XR"])
