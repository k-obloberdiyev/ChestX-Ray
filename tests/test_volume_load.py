"""Volume core, loading: synthetic DICOM series and NIfTI volumes written to tmp_path (no downloads)."""
import dataclasses
import random
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, MRImageStorage, generate_uid

from cxr.volume import Series, VolumeError, load_config, load_study, pick_series

CFG = load_config()
SECRET = "Doe^Jane"  # put in every patient field and a private tag; must never come out

CT_N, CT_SIZE, CT_DZ, CT_DXY = 16, 32, 2.5, 0.7
LUNG_HU, NODULE_HU = -800, 50


def ct_volume() -> np.ndarray:
    """(z, y, x) HU: lung at -800 with a +50 HU sphere ("nodule"); pixel (0, 0) encodes the slice index."""
    z, y, x = np.mgrid[:CT_N, :CT_SIZE, :CT_SIZE]
    vol = np.full((CT_N, CT_SIZE, CT_SIZE), LUNG_HU, np.int32)
    vol[(z - 8) ** 2 + (y - 16) ** 2 + (x - 16) ** 2 <= 16] = NODULE_HU
    vol[:, 0, 0] = -1000 + 10 * np.arange(CT_N)
    return vol


def write_slice(path: Path, hu: np.ndarray, *, modality="CT", series_uid, z, instance, slope=1.0, intercept=-1024.0,
                body_part="CHEST", description="Chest 1.0 lung", image_type=("ORIGINAL", "PRIMARY", "AXIAL"),
                sop_class=None, spacing=(CT_DXY, CT_DXY), position=True) -> None:
    """One DICOM slice; stored value = (value - intercept) / slope as uint16."""
    sop_class = sop_class or (CTImageStorage if modality == "CT" else MRImageStorage)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.StudyInstanceUID = modality, series_uid, generate_uid()
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = SECRET, SECRET, "19700101"
    ds.InstitutionName, ds.StudyDate, ds.ReferringPhysicianName = SECRET, "20260101", SECRET
    ds.add_new((0x0011, 0x0010), "LO", "ACME")
    ds.add_new((0x0011, 0x1001), "LO", SECRET)
    ds.SeriesDescription, ds.BodyPartExamined, ds.ImageType = description, body_part, list(image_type)
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    if position:
        ds.ImagePositionPatient = [-10.0, -10.0, float(z)]
    ds.PixelSpacing, ds.SliceThickness, ds.InstanceNumber = list(spacing), CT_DZ, instance
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    stored = np.rint((hu - intercept) / slope).astype(np.uint16)
    ds.Rows, ds.Columns = stored.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = stored.tobytes()
    ds.save_as(path, enforce_file_format=True)


def write_ct(folder: Path, n: int = CT_N, **kw) -> np.ndarray:
    """A CT series in shuffled file order with misleading InstanceNumbers; one slice uses another slope."""
    folder.mkdir(parents=True, exist_ok=True)
    vol, uid = ct_volume()[:n], generate_uid()
    order = list(range(n))
    random.Random(0).shuffle(order)
    for file_no, k in enumerate(order):
        scale = {"slope": 2.0, "intercept": -2048.0} if k == 3 else {}
        write_slice(folder / f"IM{file_no:04d}", vol[k], series_uid=uid, z=k * CT_DZ, instance=n - k, **scale, **kw)
    return vol


def write_mr(folder: Path, n: int = 12) -> np.ndarray:
    folder.mkdir(parents=True, exist_ok=True)
    vol = np.random.default_rng(0).integers(100, 400, (n, 24, 24)).astype(np.int32)
    vol[:, 10:14, 10:14] = 2000
    uid = generate_uid()
    for k in range(n):
        write_slice(folder / f"mr_{k}.dcm", vol[k], modality="MR", series_uid=uid, z=k * 5.0, instance=k + 1,
                    slope=1.0, intercept=0.0, body_part="BRAIN", description="T2 AX")
    return vol


@pytest.fixture
def ct_dir(tmp_path):
    folder = tmp_path / "ct"
    return folder, write_ct(folder)


def test_ct_series_sorted_by_position_and_in_hu(ct_dir):
    folder, vol = ct_dir
    (s,) = load_study([folder])
    assert (s.modality, s.source, s.orientation, s.body_part) == ("CT", "dicom", "axial", "CHEST")
    assert s.pixels.dtype == np.float32 and s.pixels.shape == (CT_N, CT_SIZE, CT_SIZE)
    np.testing.assert_allclose(s.pixels, vol)  # sorted by ImagePositionPatient, not file order or InstanceNumber
    assert s.pixels[8, 16, 16] == NODULE_HU and s.pixels[8, 2, 2] == LUNG_HU
    assert s.spacing == pytest.approx((CT_DZ, CT_DXY, CT_DXY))
    assert s.description == "Chest 1.0 lung" and s.n_slices == CT_N


def test_without_positions_instance_number_orders_the_slices(tmp_path):
    vol = write_ct(tmp_path / "ct", position=False)  # InstanceNumber = n - k: the stack comes out reversed
    (s,) = load_study([tmp_path / "ct"])
    np.testing.assert_allclose(s.pixels, vol[::-1])
    assert s.spacing[0] == pytest.approx(CT_DZ)  # from SliceThickness


def test_two_slices_at_one_position_are_refused(ct_dir):
    folder, vol = ct_dir
    uid = pydicom.dcmread(next(folder.iterdir())).SeriesInstanceUID
    write_slice(folder / "echo2", vol[5], series_uid=uid, z=5 * CT_DZ, instance=99)
    with pytest.raises(VolumeError, match="same position"):
        load_study([folder])


def test_mr_series_keeps_raw_intensities(tmp_path):
    vol = write_mr(tmp_path / "mr")
    (s,) = load_study([tmp_path / "mr"])
    assert (s.modality, s.body_part) == ("MR", "BRAIN")
    np.testing.assert_allclose(s.pixels, vol)
    assert s.spacing[0] == pytest.approx(5.0)


def test_loose_files_and_zip_give_the_same_volume(ct_dir, tmp_path):
    folder, vol = ct_dir
    files = sorted(folder.iterdir())
    zpath = tmp_path / "study.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for f in files:
            z.write(f, f"DICOM/{f.name}")
        z.writestr("README.txt", "not a dicom")
    (from_files,) = load_study(files)
    (from_zip,) = load_study([zpath])
    np.testing.assert_allclose(from_files.pixels, vol)
    np.testing.assert_allclose(from_zip.pixels, vol)
    assert from_files.uid != from_zip.uid  # a fresh id per load


def test_mixed_folder_gives_two_series_and_pick_takes_the_longer(tmp_path):
    write_ct(tmp_path / "study" / "a")
    write_mr(tmp_path / "study" / "b")
    (tmp_path / "study" / "notes.txt").write_text("hello")
    series = load_study([tmp_path / "study"])
    assert sorted(s.modality for s in series) == ["CT", "MR"]
    assert pick_series(series).modality == "CT"  # 16 slices beat 12


def test_localizer_and_secondary_capture_are_ignored(ct_dir):
    folder, vol = ct_dir
    write_slice(folder / "scout", vol[0], series_uid=generate_uid(), z=0, instance=1,
                image_type=("ORIGINAL", "PRIMARY", "LOCALIZER"))
    write_slice(folder / "shot", vol[0], series_uid=generate_uid(), z=0, instance=1,
                sop_class="1.2.840.10008.5.1.4.1.1.7")
    (s,) = load_study([folder])
    assert s.n_slices == CT_N


def test_xray_dicom_is_refused(tmp_path):
    write_slice(tmp_path / "cxr.dcm", np.zeros((32, 32)), modality="DX", series_uid=generate_uid(), z=0,
                instance=1, sop_class="1.2.840.10008.5.1.4.1.1.1.1", intercept=0.0)
    with pytest.raises(VolumeError, match="DX images are not supported"):
        load_study([tmp_path / "cxr.dcm"])


def test_too_few_slices_is_refused(tmp_path):
    write_ct(tmp_path / "ct", n=3)
    with pytest.raises(VolumeError, match="3 slices"):
        load_study([tmp_path / "ct"])


def test_wrong_modality_and_unknown_files_are_refused(tmp_path):
    with pytest.raises(VolumeError, match="Modality must be"):
        load_study([tmp_path], modality="US")
    (tmp_path / "x.txt").write_text("nothing here")
    with pytest.raises(VolumeError, match="No CT or MR series"):
        load_study([tmp_path])


def test_mixed_slice_sizes_are_refused(ct_dir):
    folder, _ = ct_dir
    uid = pydicom.dcmread(next(folder.iterdir())).SeriesInstanceUID
    write_slice(folder / "odd", np.zeros((16, 16)), series_uid=uid, z=100.0, instance=99)
    with pytest.raises(VolumeError, match="different sizes"):
        load_study([folder])


def test_upload_limits(ct_dir, tmp_path):
    folder, _ = ct_dir
    cfg = load_config()
    cfg["limits"]["max_files"] = 5
    with pytest.raises(VolumeError, match="Too many files"):
        load_study([folder], cfg=cfg)
    cfg = load_config()
    cfg["limits"]["max_upload_mb"] = 0.001
    with pytest.raises(VolumeError, match="too large"):
        load_study([folder], cfg=cfg)


def test_no_patient_field_survives(ct_dir):
    folder, _ = ct_dir
    (s,) = load_study([folder])
    names = {f.name for f in dataclasses.fields(Series)}
    assert names == {"uid", "modality", "description", "body_part", "pixels", "spacing", "source", "orientation"}
    dicom_uid = pydicom.dcmread(next(folder.iterdir())).SeriesInstanceUID
    assert s.uid != dicom_uid and len(s.uid) == 32 and int(s.uid, 16) >= 0
    for name in names - {"pixels"}:
        assert "Doe" not in str(getattr(s, name)) and "19700101" not in str(getattr(s, name))
    assert set(vars(s)) == names  # nothing extra attached


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
def test_nifti_is_reoriented_to_axial(tmp_path, suffix):
    # Saved as LPS-ish (x and y flipped) with 0.8 x 0.9 x 3 mm voxels; a marker in the patient's right-anterior-
    # superior corner must end up on the last slice (head), top row (front), first column (patient's right).
    data = np.zeros((20, 18, 12), np.float32)  # (x, y, z) in file order
    data[0, 0, -1] = 1000.0  # file axes point Left/Posterior, so index 0 is the most Right and Anterior voxel
    affine = np.diag([-0.8, -0.9, 3.0, 1.0])
    path = tmp_path / f"brain{suffix}"
    nib.save(nib.Nifti1Image(data, affine), path)
    (s,) = load_study([path])
    assert (s.modality, s.source, s.orientation, s.description) == ("MR", "nifti", "axial", "")
    assert s.pixels.shape == (12, 18, 20) and s.pixels.dtype == np.float32
    assert s.spacing == pytest.approx((3.0, 0.9, 0.8))
    assert s.pixels[-1, 0, 0] == 1000.0 and s.pixels.sum() == 1000.0
    (ct,) = load_study([path], modality="CT")
    assert ct.modality == "CT"


def test_nifti_with_too_few_slices_is_refused(tmp_path):
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 3), np.float32), np.eye(4)), tmp_path / "thin.nii")
    with pytest.raises(VolumeError, match="3 slices"):
        load_study([tmp_path / "thin.nii"])


def _series(n, spacing_z=1.0, orientation="axial"):
    return Series(uid="x", modality="CT", description="", body_part="", pixels=np.zeros((n, 2, 2), np.float32),
                  spacing=(spacing_z, 1.0, 1.0), source="dicom", orientation=orientation)


def test_pick_series_order():
    assert pick_series([_series(10), _series(40), _series(20)]).n_slices == 40
    assert pick_series([_series(40, orientation="sagittal"), _series(40)]).orientation == "axial"
    assert pick_series([_series(40, 5.0), _series(40, 1.25)]).spacing[0] == 1.25
    with pytest.raises(VolumeError):
        pick_series([])


# --- review fixes: decompression bombs and non-axial series -----------------------------------------------------

def test_axial_is_chosen_over_a_longer_sagittal_series():
    # A brain MRI export: a 3D sagittal T1 with many slices and a short axial FLAIR. The viewer and the model's
    # prompt assume axial slices counted feet to head, so the axial one must win even with fewer slices.
    assert pick_series([_series(176, orientation="sagittal"), _series(30)]).orientation == "axial"
    assert pick_series([_series(176, orientation="coronal"), _series(30, orientation="")]).orientation == ""


def test_only_non_axial_series_is_refused():
    with pytest.raises(VolumeError, match="axial"):
        pick_series([_series(176, orientation="sagittal"), _series(60, orientation="oblique")])


def test_voxel_budget_is_checked_before_pixels_are_decoded(ct_dir, monkeypatch):
    # The budget comes from Rows x Columns x slices in the headers, so a small file that would decode into
    # gigabytes is refused without decoding it.
    decoded = []
    monkeypatch.setattr(pydicom.Dataset, "pixel_array", property(lambda ds: decoded.append(1) or 1 / 0))
    cfg = CFG | {"limits": CFG["limits"] | {"max_voxels": CT_N * CT_SIZE * CT_SIZE - 1}}
    with pytest.raises(VolumeError, match="too large"):
        load_study([ct_dir[0]], cfg=cfg)
    assert decoded == []


def test_voxel_budget_covers_the_whole_study(tmp_path):
    for i in range(3):
        nib.save(nib.Nifti1Image(np.zeros((20, 20, 20), np.uint8), np.eye(4)), tmp_path / f"v{i}.nii.gz")
    # Once the budget is spent, further series are skipped before decoding: memory stays capped, and a study
    # with a few reconstructions still loads the ones that fit. Nothing fits -> refused with the reason.
    files = sorted(tmp_path.iterdir())
    cfg = CFG | {"limits": CFG["limits"] | {"max_voxels": 2 * 20**3}}
    assert len(load_study(files, modality="MR", cfg=cfg)) == 2
    cfg = CFG | {"limits": CFG["limits"] | {"max_voxels": 20**3 - 1}}
    with pytest.raises(VolumeError, match="too large"):
        load_study(files, modality="MR", cfg=cfg)


def test_deflated_dicom_is_refused_without_inflating(tmp_path):
    # Deflated transfer syntax makes pydicom inflate the whole file in one call: 100 KB can become 100 MB.
    from pydicom.uid import DeflatedExplicitVRLittleEndian
    write_ct(tmp_path / "ct", n=CT_N)
    for f in (tmp_path / "ct").iterdir():
        ds = pydicom.dcmread(f)
        ds.file_meta.TransferSyntaxUID = DeflatedExplicitVRLittleEndian
        ds.save_as(f, enforce_file_format=True)
    inflated = []
    monkeypatch_target = pydicom.filereader
    real = monkeypatch_target.read_partial
    try:
        monkeypatch_target.read_partial = lambda *a, **k: inflated.append(1) or real(*a, **k)
        with pytest.raises(VolumeError, match="[Dd]eflated"):
            load_study([tmp_path / "ct"])
    finally:
        monkeypatch_target.read_partial = real
    assert inflated == []
