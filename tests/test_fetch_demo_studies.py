"""scripts/fetch_demo_studies.py without the network: the download is monkeypatched to serve bytes made here.

Covers the safe zip extraction (zip slip, nested paths, links, size cap), the sha256 / fingerprint pinning (a wrong
digest is refused and leaves nothing behind), the skip of a finished study, and --debug (asks for sizes only).
"""
import hashlib
import io
import json
import stat
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_demo_studies as fds


def _zip(members: dict[str, bytes], symlinks: tuple[str, ...] = ()) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            info = zipfile.ZipInfo(name)
            if name in symlinks:
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, data)
    return buf.getvalue()


def _serve(monkeypatch, payloads: dict[str, bytes]) -> list[str]:
    """Replace the HTTP call: a URL containing a key gets that key's bytes. Returns the URLs asked for."""
    asked = []

    def fake_open(url):
        asked.append(url)
        for key, data in payloads.items():
            if key in url:
                return io.BytesIO(data)
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(fds, "open_url", fake_open)
    monkeypatch.setattr(fds.urllib.request, "urlopen", lambda *a, **k: pytest.fail("real network call"))
    return asked


def _series_study(files: dict[str, bytes], **over) -> dict:
    digests = sorted(hashlib.sha256(d).hexdigest() for d in files.values())
    return {"name": "ct_demo", "kind": "tcia_series", "collection": "TEST", "subject": "s1", "series_uid": "1.2.3",
            "files": len(files), "bytes": sum(map(len, files.values())),
            "fingerprint": hashlib.sha256("\n".join(digests).encode()).hexdigest(), "modality": "CT", **over}


def _file_study(data: bytes, **over) -> dict:
    return {"name": "mr_demo", "kind": "file", "collection": "TEST", "subject": "s2",
            "url": "https://example.invalid/sub-1_T1w.nii.gz", "filename": "sub-1_T1w.nii.gz", "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "modality": "MR", **over}


def _left_over(out: Path) -> list[str]:
    return sorted(p.name for p in out.iterdir())


# ------------------------------------------------------------ safe extraction

def test_extract_keeps_only_plain_dcm_names(tmp_path):
    archive = tmp_path / "a.zip"
    archive.write_bytes(_zip({"1-01.dcm": b"a", "LICENSE": b"text", "nested/2.dcm": b"b", "../evil.dcm": b"c",
                              "/abs.dcm": b"d", "..\\win.dcm": b"e", "run.py": b"print()"}))
    dest = tmp_path / "out"
    dest.mkdir()
    fds.safe_extract_dcm(archive, dest, 1000)
    assert _left_over(dest) == ["1-01.dcm"]
    assert not (tmp_path / "evil.dcm").exists() and not Path("/abs.dcm").exists()  # no zip slip


def test_extract_refuses_links_and_oversize(tmp_path):
    dest = tmp_path / "out"
    dest.mkdir()
    link = tmp_path / "link.zip"
    link.write_bytes(_zip({"x.dcm": b"/etc/passwd"}, symlinks=("x.dcm",)))
    with pytest.raises(ValueError, match="symlink"):
        fds.safe_extract_dcm(link, dest, 1000)
    big = tmp_path / "big.zip"
    big.write_bytes(_zip({"1.dcm": b"0" * 600, "2.dcm": b"0" * 600}))
    with pytest.raises(ValueError, match="more than 1000 bytes"):
        fds.safe_extract_dcm(big, dest, 1000)


def test_extract_refuses_to_overwrite(tmp_path):
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "1.dcm").write_bytes(b"old")
    archive = tmp_path / "a.zip"
    archive.write_bytes(_zip({"1.dcm": b"new"}))
    with pytest.raises(FileExistsError):
        fds.safe_extract_dcm(archive, dest, 1000)
    assert (dest / "1.dcm").read_bytes() == b"old"


def test_download_is_capped(tmp_path, monkeypatch):
    _serve(monkeypatch, {"big": b"0" * (3 * fds.CHUNK)})
    with pytest.raises(ValueError, match="stopped"):
        fds.download("https://example.invalid/big", tmp_path / "f", fds.CHUNK)


# ------------------------------------------------------------ pinning

def test_series_is_fetched_checked_and_then_skipped(tmp_path, monkeypatch):
    files = {"1.dcm": b"slice one", "2.dcm": b"slice two"}
    study = _series_study(files)
    asked = _serve(monkeypatch, {"getImage": _zip({**files, "LICENSE": b"cc"})})
    info = fds.fetch(study, tmp_path)
    assert info["digest"] == study["fingerprint"] and info["files"] == 2
    assert _left_over(tmp_path) == ["ct_demo"]  # no temporary folder left
    assert sorted(p.name for p in (tmp_path / "ct_demo").iterdir()) == [".fetched.json", "1.dcm", "2.dcm"]
    fds.fetch(study, tmp_path)
    assert len(asked) == 1  # complete and matching: not downloaded again


def test_wrong_fingerprint_is_refused_and_nothing_is_kept(tmp_path, monkeypatch):
    files = {"1.dcm": b"slice one", "2.dcm": b"slice two"}
    study = _series_study(files, fingerprint="0" * 64)
    _serve(monkeypatch, {"getImage": _zip(files)})
    with pytest.raises(ValueError, match="does not match the pinned"):
        fds.fetch(study, tmp_path)
    assert _left_over(tmp_path) == []  # the checked folder appears only when everything matched


def test_wrong_file_count_is_refused(tmp_path, monkeypatch):
    files = {"1.dcm": b"slice one", "2.dcm": b"slice two"}
    _serve(monkeypatch, {"getImage": _zip({"1.dcm": files["1.dcm"]})})
    with pytest.raises(ValueError, match="expected 2"):
        fds.fetch(_series_study(files), tmp_path)
    assert _left_over(tmp_path) == []


def test_file_sha256_is_pinned(tmp_path, monkeypatch):
    data = b"nifti bytes"
    _serve(monkeypatch, {"example.invalid": data})
    with pytest.raises(ValueError, match="does not match the pinned"):
        fds.fetch(_file_study(data, sha256="f" * 64), tmp_path)
    assert _left_over(tmp_path) == []
    info = fds.fetch(_file_study(data), tmp_path)
    assert (tmp_path / "mr_demo" / "sub-1_T1w.nii.gz").read_bytes() == data and info["files"] == 1


def test_a_changed_pin_replaces_an_old_download(tmp_path, monkeypatch):
    old, new = b"old version", b"new version"
    _serve(monkeypatch, {"example.invalid": old})
    fds.fetch(_file_study(old), tmp_path)
    _serve(monkeypatch, {"example.invalid": new})
    fds.fetch(_file_study(new), tmp_path)  # the marker's digest no longer matches: fetched again
    assert (tmp_path / "mr_demo" / "sub-1_T1w.nii.gz").read_bytes() == new


# ------------------------------------------------------------ command line

def test_debug_only_asks_for_sizes(tmp_path, monkeypatch, capsys):
    files = {"1.dcm": b"slice one"}
    series, single = _series_study(files), _file_study(b"abc")
    cfg = tmp_path / "studies.yaml"
    cfg.write_text(json.dumps({"studies": [series, single], "out_dir": str(tmp_path / "never")}))  # JSON is YAML
    asked = _serve(monkeypatch, {"getSeriesSize": json.dumps([{"ObjectCount": 1, "TotalSizeInBytes": "9"}]).encode()})

    class Head:
        def __init__(self):
            self.headers = {"Content-Length": "3"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    heads = []
    monkeypatch.setattr(fds.urllib.request, "urlopen", lambda req, timeout: heads.append(req.get_method()) or Head())
    monkeypatch.setattr(sys, "argv", ["fetch_demo_studies.py", "--debug", "--config", str(cfg)])
    fds.main()
    out = capsys.readouterr().out
    assert "ct_demo: remote 1 files / 9 bytes -> ok" in out and "mr_demo: remote 3 bytes -> ok" in out
    assert len(asked) == 1 and "getImage" not in asked[0] and heads == ["HEAD"]
    assert not (tmp_path / "never").exists()  # nothing written


def test_unknown_only_name_stops(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["fetch_demo_studies.py", "--only", "nope"])
    with pytest.raises(SystemExit, match="unknown study"):
        fds.main()


def test_pinned_studies_are_complete():
    for s in fds.STUDIES:
        assert fds.expected_digest(s) and len(fds.expected_digest(s)) == 64, s["name"]
        assert s["licence"][0].startswith("CC") and s["citation"]
