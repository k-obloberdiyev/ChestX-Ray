"""The fair score of the CT nodule detector (scripts/score_nodules.py) on made-up scans and marks: no network, no weights."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import pytest
import yaml
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import score_nodules as S

CFG = yaml.safe_load((ROOT / "configs" / "nodule_score.yaml").read_text())
UID, SPACING, SHAPE = "1.2.3", (2.0, 0.5, 0.5), (10, 64, 64)


def outline(x, y, z, r):
    """An outline as LIDC writes it: a square of half side r pixels on slice z."""
    pts = [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]
    edge = "".join(f"<edgeMap><xCoord>{a}</xCoord><yCoord>{b}</yCoord></edgeMap>" for a, b in pts)
    return f"<roi><imageSOP_UID>{UID}.{z}</imageSOP_UID><inclusion>TRUE</inclusion>{edge}</roi>"


def xml() -> bytes:
    dot = "<edgeMap><xCoord>50</xCoord><yCoord>12</yCoord></edgeMap>"
    small = f"<roi><imageSOP_UID>{UID}.2</imageSOP_UID><inclusion>TRUE</inclusion>{dot}</roi>"
    other = f"<nonNodule><imageSOP_UID>{UID}.8</imageSOP_UID><locus><xCoord>10</xCoord><yCoord>50</yCoord></locus></nonNodule>"
    readers = []
    for r in range(4):
        rois = [outline(40 + r % 2, 20, 4, 8) + outline(40, 20, 5, 6)]  # every reader: a true nodule
        rois += [outline(15, 45, 7, 6)] if r < 2 else []                # two readers only: neither way
        rois += [small] if r == 0 else []
        nodules = "".join(f"<unblindedReadNodule>{x}</unblindedReadNodule>" for x in rois)
        readers.append(f"<readingSession>{nodules}{other if r == 1 else ''}</readingSession>")
    return (f'<LidcReadMessage xmlns="http://www.nih.gov"><ResponseHeader><SeriesInstanceUid>{UID}</SeriesInstanceUid>'
            f'</ResponseHeader>{"".join(readers)}</LidcReadMessage>').encode()


def scan_zip() -> bytes:
    """Ten CT slices, written in the wrong order: slice id .k lies at height k."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, k in enumerate(reversed(range(SHAPE[0]))):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, f"{UID}.{k}"
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            d = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
            d.SOPClassUID, d.SOPInstanceUID, d.SeriesInstanceUID, d.Modality = CTImageStorage, f"{UID}.{k}", UID, "CT"
            d.Rows, d.Columns, d.PixelSpacing, d.SliceThickness = SHAPE[1], SHAPE[2], list(SPACING[1:]), SPACING[0]
            d.ImageOrientationPatient, d.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [0, 0, k * SPACING[0]]
            d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 1
            d.SamplesPerPixel, d.PhotometricInterpretation, d.InstanceNumber = 1, "MONOCHROME2", n
            d.RescaleSlope, d.RescaleIntercept = 1, -1024
            d.PixelData = np.full(SHAPE[1:], k, np.int16).tobytes()
            out = io.BytesIO()
            pydicom.dcmwrite(out, d, enforce_file_format=True)
            z.writestr(f"{n}.dcm", out.getvalue())
    return buf.getvalue()


def test_marks_become_nodules_on_our_grid():
    uid, marks = S.read_marks(xml())
    assert uid == UID and len(marks) == 4 + 2 + 1 + 1
    placed = [S.place(m, {f"{UID}.{k}": k for k in range(10)}, SPACING, CFG) for m in marks]
    t = S.truth(placed, CFG)
    assert len(t["nodules"]) == 1 and len(t["ignore"]) == 3
    z, y, x = t["nodules"][0]["center"]
    assert 8 < z < 10 and y == pytest.approx(10) and x == pytest.approx(20.2, abs=0.2)  # mm: slices 4-5, row 20, column 40
    assert t["nodules"][0]["radius"] == pytest.approx(8 * 2**0.5 * 0.5)
    assert S.place(marks[0], {}, SPACING, CFG) is None  # a mark on slices the scan does not have


def test_comparison_counts_hits_and_wrong_marks():
    case = {"spacing": SPACING, "nodules": [{"center": [8, 10, 20], "radius": 4}, {"center": [2, 2, 2], "radius": 2}],
            "ignore": [{"center": [14, 22, 7], "radius": 3}]}
    item = lambda c, s: {"center": c, "score": s}
    got = S.compare([item([4, 20, 40], 0.9), item([4, 21, 41], 0.7), item([7, 44, 14], 0.8), item([9, 60, 60], 0.6)], case)
    assert got == {"hits": [0.9, None], "wrong": [0.6]}
    assert S.compare([], case) == {"hits": [None, None], "wrong": []}
    perfect, half = [{"hits": [0.9], "wrong": []}], [{"hits": [0.9, None], "wrong": [0.95]}]
    assert S.cpm(perfect, CFG["fp_rates"]) == 1 and 0 < S.cpm(half, CFG["fp_rates"]) < 0.5
    assert S.cpm([{"hits": [None], "wrong": []}], CFG["fp_rates"]) == 0


def test_prepare_then_score_once(tmp_path, monkeypatch, capsys):
    scans = tmp_path / "scans.json"
    scans.write_text(json.dumps({UID: "P1", "9.9": "P2"}))
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump({**CFG, "scans": str(scans), "bootstrap": 20}))
    marks = io.BytesIO()
    with zipfile.ZipFile(marks, "w") as z:
        z.writestr("a/1.xml", xml())
    monkeypatch.setattr(S, "fetch", lambda url: marks.getvalue() if url == CFG["marks_url"] else scan_zip())
    data, out = tmp_path / "data", tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(config), "--stage", "prepare", "--out", str(data)])
    S.main()
    assert "2 scans, 1 refused, 1 true nodules" in capsys.readouterr().out
    vol = np.load(data / f"{UID}.npy")
    assert vol.shape == SHAPE and vol[:, 0, 0].tolist() == [k - 1024 for k in range(10)]  # feet to head, HU

    seen = {}

    def detect(series, cfg, detector=None):
        seen.update(cfg["findings"]["CT"])
        return [{"center": [4, 20, 40], "score": 0.9}, {"center": [1, 5, 5], "score": 0.3}]

    monkeypatch.setattr(S.nodules, "detect", detect)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(config), "--stage", "score", "--data", str(data), "--out", str(out)])
    S.main()
    res = json.loads((out / "score_nodules.json").read_text())
    assert seen["min_score"] == 0  # the whole list for the curve
    assert res["scans"][0]["app"] == {"hits": [0.9], "wrong": []}  # 0.3 is under the app's threshold
    assert res["scans"][0]["all"]["wrong"] == [0.3]
    assert res["summary"]["found"] == 1 and res["summary"]["refused"] == 1 and res["summary"]["nodules"] == 1
    with pytest.raises(SystemExit, match="once"):
        S.main()
