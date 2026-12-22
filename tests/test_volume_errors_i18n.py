"""Every CT/MRI loader refusal reaches uz/ru/en users in their language.

The loader's messages are English; frontend/src/api.js SERVER_ERRORS maps a message to an i18n key by its fixed
start. Each refusal is produced here for real (synthetic files, no downloads) and must map to the expected key, and
that key must exist in all three languages. A reworded message that loses its start fails here, not in front of a
doctor.
"""
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.uid import DeflatedExplicitVRLittleEndian, generate_uid

from cxr.volume import Series, VolumeError, load_config, load_study, pick_series
from tests.test_volume_load import CT_N, CT_SIZE, write_ct, write_slice

ROOT = Path(__file__).resolve().parent.parent
API = (ROOT / "frontend" / "src" / "api.js").read_text()
I18N = (ROOT / "frontend" / "src" / "i18n.js").read_text()
CFG = load_config()


def server_errors() -> list[tuple[str, str]]:
    block = API.split("const SERVER_ERRORS = [", 1)[1].split("\n];", 1)[0]
    return [(start, key) for _, start, key in re.findall(r"""\[\s*(['"])(.+?)\1,\s*'([a-z_0-9]+)'\s*\]""", block)]


def key_for(message: str) -> str | None:
    """What errorText() does: the first entry whose phrase the message starts with."""
    return next((key for start, key in server_errors() if message.startswith(start)), None)


def languages() -> dict[str, str]:
    """The text of each language block of i18n.js."""
    parts = re.split(r"^  (uz|ru|en): \{$", I18N, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def _refusal(fn) -> str:
    with pytest.raises(VolumeError) as e:
        fn()
    return str(e.value)


def _rewrite(folder: Path, **tags) -> None:
    for f in folder.iterdir():
        ds = pydicom.dcmread(f)
        for k, v in tags.items():
            if k == "TransferSyntaxUID":
                ds.file_meta.TransferSyntaxUID = v
            else:
                setattr(ds, k, v)
        ds.save_as(f, enforce_file_format=True)


def _sagittal(n: int) -> Series:
    return Series(uid="x", modality="MR", description="", body_part="", pixels=np.zeros((n, 2, 2), np.float32),
                  spacing=(1.0, 1.0, 1.0), source="dicom", orientation="sagittal")


def refusals(tmp: Path, monkeypatch) -> dict[str, str]:
    """key -> a real loader message that should map to it."""
    out = {}
    write_ct(tmp / "few", n=3)
    out["vol_err_few_slices"] = _refusal(lambda: load_study([tmp / "few"]))
    write_ct(tmp / "ct")
    out["vol_err_many_slices"] = _refusal(
        lambda: load_study([tmp / "ct"], cfg=CFG | {"limits": CFG["limits"] | {"max_slices_in_memory": CT_N - 1}}))
    out["vol_err_too_large"] = _refusal(
        lambda: load_study([tmp / "ct"], cfg=CFG | {"limits": CFG["limits"] | {"max_voxels": CT_SIZE ** 2}}))
    out["vol_err_files"] = _refusal(
        lambda: load_study([tmp / "ct"], cfg=CFG | {"limits": CFG["limits"] | {"max_files": 2}}))
    write_slice(tmp / "dx.dcm", np.zeros((8, 8)), modality="DX", series_uid=generate_uid(), z=0, instance=1,
                sop_class="1.2.840.10008.5.1.4.1.1.1.1", intercept=0.0)
    out["vol_err_modality"] = _refusal(lambda: load_study([tmp / "dx.dcm"]))
    for name, tags in {"vol_err_multiframe": {"NumberOfFrames": 2}, "vol_err_colour": {"SamplesPerPixel": 3},
                       "vol_err_deflated": {"TransferSyntaxUID": DeflatedExplicitVRLittleEndian}}.items():
        write_ct(tmp / name, n=CT_N)
        _rewrite(tmp / name, **tags)
        out[name] = _refusal(lambda name=name: load_study([tmp / name]))
    out["vol_err_axial"] = _refusal(lambda: pick_series([_sagittal(40), _sagittal(20)]))
    (tmp / "bad.zip").write_bytes(b"not a zip")
    out["vol_err_zip"] = _refusal(lambda: load_study([tmp / "bad.zip"]))
    (tmp / "bad.nii").write_bytes(b"not a nifti")
    out["vol_err_nifti"] = _refusal(lambda: load_study([tmp / "bad.nii"]))
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 12, 2), np.float32), np.eye(4)), tmp / "time.nii")
    out["vol_err_nifti_4d"] = _refusal(lambda: load_study([tmp / "time.nii"]))
    (tmp / "notes").mkdir()
    (tmp / "notes" / "readme.txt").write_text("nothing")
    out["vol_err_no_series"] = _refusal(lambda: load_study([tmp / "notes"]))
    uid = pydicom.dcmread(next((tmp / "ct").iterdir())).SeriesInstanceUID
    write_ct(tmp / "sizes")
    write_slice(tmp / "sizes" / "odd", np.zeros((16, 16)), series_uid=pydicom.dcmread(
        next((tmp / "sizes").iterdir())).SeriesInstanceUID, z=100.0, instance=99)
    out["vol_err_sizes"] = _refusal(lambda: load_study([tmp / "sizes"]))
    write_slice(tmp / "ct" / "echo2", np.zeros((CT_SIZE, CT_SIZE)), series_uid=uid, z=0.0, instance=99)
    out["vol_err_positions"] = _refusal(lambda: load_study([tmp / "ct"]))
    write_ct(tmp / "decode")
    monkeypatch.setattr(pydicom.Dataset, "pixel_array", property(lambda ds: 1 / 0))
    out["vol_err_decode"] = _refusal(lambda: load_study([tmp / "decode"]))
    return out


def test_every_loader_refusal_is_translated(tmp_path, monkeypatch):
    found = refusals(tmp_path, monkeypatch)
    langs = languages()
    assert set(langs) == {"uz", "ru", "en"}
    for want, message in found.items():
        assert key_for(message) == want, message
        for lang, text in langs.items():
            assert re.search(rf"^    {want}: ", text, re.MULTILINE), f"{want} missing in {lang}"


def test_slice_counts_reach_the_translation():
    # The function translations get the message's numbers in order: (slices in the series, the limit).
    assert re.findall(r"\d+", "Too few slices: a series has 3 slices; at least 10 are needed for a CT or MR volume.") \
        == ["3", "10"]
    for lang, text in languages().items():
        for key in ("vol_err_few_slices", "vol_err_many_slices"):
            assert re.search(rf"^    {key}: \(n, (min|max)\) => `", text, re.MULTILINE), (lang, key)


def test_study_upload_uzbek_refusals_are_translated():
    assert key_for("Fayl hajmi juda katta: bitta tekshiruv eng ko'pi 600 MB.") == "vol_err_too_large"
    assert key_for("Fayl hajmi juda katta. Eng ko'pi 50 MB.") == "err_file_size"  # the X-ray one is unchanged
    assert key_for("Fayllar soni juda ko'p: bitta tekshiruvda eng ko'pi 2000 ta.") == "vol_err_files"
    assert key_for("Yuklash uzildi.") == key_for("Yuklash to'liq emas: fayllar oxirigacha kelmadi.") == "vol_err_cut"
    assert key_for("CT/MRT bo'limi yoqilmagan.") == "vol_err_off"
