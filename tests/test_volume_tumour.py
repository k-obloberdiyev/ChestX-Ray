"""Brain MRI tumour check (src/cxr/volume/tumour.py) and its weight fetcher, with a fake model: no weights, no network."""
import copy
import hashlib
import importlib.util
import io
import itertools
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from cxr.volume import tumour as T
from cxr.volume.series import Series, load_config

ROOT = Path(__file__).resolve().parents[1]


class FakeSession:
    """Stands in for an onnxruntime session: logits rise with the (normalised) intensity, so bright = tumour."""

    def __init__(self, cut: float = 2.0):
        self.cut, self.shapes, self.dtypes = cut, [], []

    def get_inputs(self):
        return [type("I", (), {"name": "input"})()]

    def run(self, _names, feed):
        x = feed["input"]
        self.shapes.append(x.shape)
        self.dtypes.append(x.dtype)
        return [(x - self.cut) * 10.0]


def cfg(**over) -> dict:
    c = copy.deepcopy(load_config()["tumour"])
    c.update({"patch": 32, "overlap": 0.25, "spacing_mm": 2.0, "rim_mm": 4, "min_volume_ml": 0.05}, **over)
    return c


def head_series(description: str = "t2_flair_axial", blob=(20, 30, 18), rim=True) -> Series:
    """A 40 x 48 x 48 head (2 mm voxels): an ellipsoid of 100, a bright 10 mm-radius blob deep inside at `blob`
    (z, y, x), and optionally a bright speck on the scalp that the rim filter must drop."""
    z, y, x = np.mgrid[:40, :48, :48].astype(np.float32)
    vol = np.zeros((40, 48, 48), np.float32)
    head = ((z - 20) / 18) ** 2 + ((y - 24) / 21) ** 2 + ((x - 24) / 21) ** 2 <= 1
    vol[head] = 100
    bz, by, bx = blob
    vol[((z - bz) ** 2 + (y - by) ** 2 + (x - bx) ** 2) <= 5 ** 2] = 400
    if rim:
        vol[19:22, 23:26, 3:5] = 400  # on the surface at the patient's right, inside the 4 mm rim
    return Series(uid="t", modality="MR", description=description, body_part="BRAIN", pixels=vol,
                  spacing=(2.0, 2.0, 2.0), source="dicom")


def test_sequence_from_description():
    c = cfg()
    assert T.sequence_of(head_series("t2_Flair_axial: Processed_CaPTk"), c) == "FLAIR"
    assert T.sequence_of(head_series("t1 axial stealth-post"), c) == "T1C"
    assert T.sequence_of(head_series("AX T1 FLAIR post gad"), c) == "T1C"  # a T1 picture, whatever its name says
    for name in ("3D_AX_T1_postcontrast", "T1 MPRAGE +C", "ax_t1_gd", "t1ce"):
        assert T.sequence_of(head_series(name), c) == "T1C", name
    for name in ("", "ax t2 tse", "AX T1 FLAIR", "AX T1 WITHOUT CONTRAST", "T1 non-contrast", "SAG T1 PRE-CONTRAST",
                 "AX T1 pre gad", "T2 posterior fossa", "DWI post", "SWI post contrast"):
        assert T.sequence_of(head_series(name), c) is None, name


def test_finds_the_deep_blob_and_drops_the_scalp_speck():
    s, fake = head_series(), FakeSession()
    items = T.find(s, cfg(), session=fake)
    assert len(items) == 1
    it = items[0]
    assert it["kind"] == "tumour"
    assert set(it) >= {"slice", "slices", "center", "size_mm", "score", "volume_ml"}
    assert abs(it["slice"] - 20) <= 1 and it["slices"][0] <= 20 <= it["slices"][1]
    assert it["slices"][1] - it["slices"][0] <= 12
    # The centre is where the blob is, so the RAS round trip put it back on the same side (no left/right flip).
    assert abs(it["center"][1] - 30) <= 1 and abs(it["center"][2] - 18) <= 1
    y0, x0, y1, x1 = it["box"]
    assert y0 <= 30 < y1 and x0 <= 18 < x1 and 8 <= y1 - y0 <= 13
    assert 14 <= it["size_mm"] <= 26  # a 10 mm-radius ball: about 20 mm across
    assert 0.5 <= it["score"] <= 1.0
    # Every patch was the model's fixed shape, float32, channels first.
    assert set(fake.shapes) == {(1, 1, 32, 32, 32)} and set(fake.dtypes) == {np.dtype("float32")}


def test_nothing_bright_means_no_items_and_items_are_capped():
    s = head_series(rim=False)
    head = s.pixels > 0
    # A smooth front-to-back gradient, no blob: normalised it stays within +-1.8 sd, under the fake's cut.
    s.pixels[head] = (100 + np.mgrid[:40, :48, :48][1].astype(np.float32))[head]
    assert T.find(s, cfg(), session=FakeSession()) == []
    assert T.find(head_series(), cfg(max_items=0), session=FakeSession()) == []


def test_small_or_single_slice_components_are_dropped():
    prob = np.zeros((10, 20, 20), np.float32)
    prob[5, 8:12, 8:12] = 0.9                     # one slice only
    prob[2:4, 1:2, 1:2] = 0.9                     # 2 voxels: 0.002 ml
    head = np.ones_like(prob, bool)
    assert T.candidates(prob, (1.0, 1.0, 1.0), head, cfg(rim_mm=0)) == []


def test_unavailable_never_means_no_tumour(tmp_path, monkeypatch):
    s = head_series()
    with pytest.raises(T.TumourUnavailable, match="switched off"):
        T.find(s, cfg(enabled=False), session=FakeSession())
    with pytest.raises(T.TumourUnavailable, match="MRI only"):
        T.find(Series(**{**s.__dict__, "modality": "CT"}), cfg(), session=FakeSession())
    with pytest.raises(T.TumourUnavailable, match="named FLAIR"):
        T.find(head_series("ax dwi"), cfg(), session=FakeSession())
    with pytest.raises(T.TumourUnavailable, match="named FLAIR"):  # the T1C model is off: its false alarms are not measured
        T.find(head_series("t1_gd_axial"), cfg(), session=FakeSession())
    with pytest.raises(T.TumourUnavailable, match="axial"):
        T.find(Series(**{**s.__dict__, "orientation": "sagittal"}), cfg(), session=FakeSession())
    monkeypatch.delenv("AVICENNA_MODELS_DIR")
    assert "weights" in T.missing(cfg(models_dir=str(tmp_path)))
    with pytest.raises(T.TumourUnavailable, match="not installed"):
        T.find(s, cfg(models_dir=str(tmp_path)))
    (tmp_path / cfg()["models"]["FLAIR"]["file"]).write_bytes(b"x")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # import fails
    with pytest.raises(T.TumourUnavailable, match="onnxruntime"):
        T.find(s, cfg(models_dir=str(tmp_path)))


def test_sequence_override_runs_an_unnamed_series():
    assert len(T.find(head_series(""), cfg(sequences=["FLAIR", "T1C"]), sequence="T1C", session=FakeSession())) == 1


def test_patch_starts_cover_the_axis():
    assert T.patch_starts(160, 160, 0.5) == [0]
    assert T.patch_starts(200, 160, 0.25) == [0, 40]
    assert T.patch_starts(300, 160, 0.5) == [0, 80, 140]
    for n in (160, 161, 233, 479):
        s = T.patch_starts(n, 160, 0.25)
        assert s[0] == 0 and s[-1] == n - 160 and all(b - a <= 120 for a, b in itertools.pairwise(s))


def test_largest_diameter():
    pts = np.array([[0, 0, 0], [0, 3, 4], [0, 1, 1]], float)
    assert T.largest_diameter(pts) == pytest.approx(5.0)
    assert T.largest_diameter(pts[:1]) == 0.0


def test_config_pins_each_model_under_100_mb():
    for m in load_config()["tumour"]["models"].values():
        assert m["bytes"] < 100 * 10**6
        assert len(m["sha256"]) == 64 and m["url"].startswith("https://github.com/raidionics/")


# --- scripts/fetch_mri_model.py ---------------------------------------------------------------------------------------

def _fetcher():
    spec = importlib.util.spec_from_file_location("fetch_mri_model", ROOT / "scripts" / "fetch_mri_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_opener(blob: bytes):
    """urlopen over an in-memory file, honouring HEAD and Range like GitHub's object store."""

    class Resp(io.BytesIO):
        def __init__(self, data, size):
            super().__init__(data)
            self.headers = {"Content-Length": str(size)}

        def geturl(self):
            return "https://objects.example/zip"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout=None):
        if req.get_method() == "HEAD":
            return Resp(b"", len(blob))
        a, b = req.get_header("Range").removeprefix("bytes=").split("-")
        return Resp(blob[int(a): int(b) + 1], len(blob))

    return opener


def _zip_with(member: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("M/other/model.onnx", b"y" * 5000)
        z.writestr(member, data)
    return buf.getvalue()


def test_fetch_takes_one_member_and_checks_size_and_sha(tmp_path, capsys):
    f = _fetcher()
    payload = bytes(range(256)) * 400
    blob = _zip_with("M/t2f/0/model.onnx", payload)
    model = {"url": "https://github.com/x.zip", "member": "M/t2f/0/model.onnx", "file": "m.onnx",
             "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    f.check_remote(model, _fake_opener(blob))
    dest = f.fetch(model, tmp_path, _fake_opener(blob))
    assert dest.read_bytes() == payload
    capsys.readouterr()
    f.fetch(model, tmp_path, _fake_opener(blob))  # already there with the pinned sha256: skipped
    assert capsys.readouterr().out.startswith("have")

    dest.unlink()
    with pytest.raises(SystemExit, match="sha256"):
        f.fetch({**model, "sha256": "0" * 64}, tmp_path, _fake_opener(blob))
    assert not any(tmp_path.iterdir())  # the bad file is deleted
    with pytest.raises(SystemExit, match="pinned"):
        f.check_remote({**model, "bytes": 1}, _fake_opener(blob))


def test_rim_test_is_local_and_exact():
    head = np.zeros((20, 30, 30), bool)
    head[1:19, 1:29, 1:29] = True
    labels = np.zeros(head.shape, np.int32)
    labels[9:11, 2:4, 14:16] = 1      # 1-3 mm under the surface
    labels[9:11, 14:16, 14:16] = 2    # 13 mm deep: its grown window holds no background
    boxes = ndimage.find_objects(labels)
    assert T._in_rim(head, labels, 1, boxes[0], (1.0, 1.0, 1.0), 4)
    assert not T._in_rim(head, labels, 2, boxes[1], (1.0, 1.0, 1.0), 4)
