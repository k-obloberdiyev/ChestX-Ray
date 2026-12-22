"""Loading CT and MRI studies: DICOM series (one file per slice) and NIfTI volumes (one file).

Uploads arrive as loose files, folders or a zip, in no particular order and often mixed with other
things (a DICOMDIR, a localizer, a screenshot, a readme). Every readable CT/MR slice is grouped by
series, sorted into a (z, y, x) stack and turned into a Series; everything else is skipped. A series
that cannot be used is refused with a reason, and only if no series is left does loading fail.

Each VolumeError message starts with a fixed phrase ("Too few slices", "Deflated DICOM", ...): the web app
translates a refusal by that start (frontend/src/api.js SERVER_ERRORS), so keep those starts when rewording.
"""
import gzip
import io
import uuid
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.filereader import _read_file_meta_info, read_preamble
from pydicom.uid import DeflatedExplicitVRLittleEndian

from cxr.volume.series import Series, VolumeError, load_config


def load_study(paths: Sequence[str | Path], modality: str | None = None, cfg: dict | None = None) -> list[Series]:
    """Files, folders or .zip archives -> one Series per usable series (DICOM) or file (NIfTI).

    `modality` ("CT" | "MR") is only used for NIfTI, which does not record it; DICOM says so itself.
    """
    cfg = cfg if cfg is not None else load_config()
    if modality is not None and modality not in cfg["dicom"]["modalities"]:
        raise VolumeError(f"Modality must be one of {', '.join(cfg['dicom']['modalities'])}.")
    nifti_ext = tuple(cfg["nifti"]["extensions"])
    # Voxels left for the whole study. Each series takes its share from its header (rows x columns x slices)
    # before a pixel is decoded, so a few small compressed files cannot unpack into gigabytes of memory.
    budget = [cfg["limits"]["max_voxels"]]

    series, datasets, problems = [], [], []
    for name, data in _entries(paths, cfg["limits"]):
        if name.lower().endswith(nifti_ext):
            try:
                series.append(_load_nifti(name, data, modality or cfg["nifti"]["default_modality"], cfg, budget))
            except VolumeError as e:
                problems.append(str(e))
        elif (ds := _read_dicom(data)) is not None:
            datasets.append(ds)

    dicom, more = _dicom_series(datasets, cfg, budget)
    series += dicom
    if not series:
        problems += more
        raise VolumeError(" ".join(dict.fromkeys(problems)) or "No CT or MR series found in the upload.")
    return series


def pick_series(series: Sequence[Series]) -> Series:
    """The series to show: axial first (the viewer and MedGemma's prompt count slices from feet to head), then
    unknown orientation (old files without it), then most slices (the main acquisition, not a short extra),
    then the thinnest slices. Sagittal, coronal and oblique series are never shown: called axial, the model's
    slice numbers and left/right would mean the wrong thing."""
    usable = [s for s in series if s.orientation in ("axial", "")]
    if not usable:
        planes = sorted({s.orientation for s in series})
        raise VolumeError(f"Only axial series can be shown for now; this upload has {', '.join(planes) or 'none'}.")
    return max(usable, key=lambda s: (s.orientation == "axial", s.n_slices, -s.spacing[0]))


def _take(budget: list[int], voxels: int, limits: dict) -> None:
    if voxels > budget[0]:
        raise VolumeError(f"The study is too large: at most {limits['max_voxels']:,} voxels "
                          f"(about {limits['max_slices_in_memory']} slices of 512 x 512) in all.")
    budget[0] -= voxels


# --- reading files --------------------------------------------------------------------------------------------------

def _entries(paths: Sequence[str | Path], limits: dict) -> Iterator[tuple[str, bytes]]:
    """(name, bytes) of every file, folders walked and zips opened (not nested ones). Limits are checked
    before each read, so an oversized upload or zip bomb is refused without being unpacked."""
    files = []
    for p in map(Path, paths):
        files += sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]

    max_bytes, count, total = limits["max_upload_mb"] * 2**20, 0, 0

    def check(n_files: int, n_bytes: int) -> None:
        if n_files > limits["max_files"]:
            raise VolumeError(f"Too many files: at most {limits['max_files']} per study.")
        if n_bytes > max_bytes:
            raise VolumeError(f"The study is too large: at most {limits['max_upload_mb']} MB.")

    for f in files:
        if f.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(f) as z:
                    members = [m for m in z.infolist() if not m.is_dir()]
                    count, total = count + len(members), total + sum(m.file_size for m in members)
                    check(count, total)
                    for m in members:
                        yield m.filename, z.read(m)
            except zipfile.BadZipFile:
                raise VolumeError("The zip file is damaged or not a zip.") from None
        else:
            count, total = count + 1, total + f.stat().st_size
            check(count, total)
            yield f.name, f.read_bytes()


def _read_dicom(data: bytes) -> pydicom.Dataset | None:
    """A DICOM dataset with pixel data, or None for anything else (readme, thumbnail, DICOMDIR, report)."""
    try:
        # The file meta header is never compressed, so the transfer syntax can be read before the dataset is.
        # pydicom's public read_file_meta_info only takes a path, hence the module-level helpers.
        fp = io.BytesIO(data)
        read_preamble(fp, False)
        syntax = _read_file_meta_info(fp).get("TransferSyntaxUID")
    except Exception:  # noqa: BLE001 -- not DICOM
        return None
    if syntax == DeflatedExplicitVRLittleEndian:
        # pydicom inflates such a file whole and without a cap: 100 KB can become 100 MB
        raise VolumeError("Deflated DICOM is not supported; export the series uncompressed or as JPEG.")
    try:
        ds = pydicom.dcmread(io.BytesIO(data))
    except Exception:  # noqa: BLE001 -- not DICOM, or damaged: an upload folder holds all kinds of files
        return None
    return ds if "PixelData" in ds else None


# --- DICOM ----------------------------------------------------------------------------------------------------------

def _values(ds: pydicom.Dataset, keyword: str) -> list[str]:
    """A multi-valued tag as a list of upper-case strings (pydicom gives a plain str when there is one value)."""
    v = ds.get(keyword)
    if v is None:
        return []
    return [str(x).strip().upper() for x in ([v] if isinstance(v, str) else v)]


def _dicom_series(datasets: list[pydicom.Dataset], cfg: dict, budget: list[int]) -> tuple[list[Series], list[str]]:
    d = cfg["dicom"]
    groups, problems = defaultdict(list), []
    for ds in datasets:
        modality = str(ds.get("Modality", "")).strip().upper()
        if modality not in d["modalities"]:
            problems.append(f"Not a CT or MR image: {modality or 'unknown'} images are not supported; only "
                            f"{' and '.join(d['modalities'])} series can be loaded.")
            continue
        if str(ds.get("SOPClassUID", "")).startswith(tuple(d["ignore_sop_class_prefixes"])):
            continue  # secondary capture: a screenshot, not a slice
        if set(_values(ds, "ImageType")) & set(d["ignore_image_types"]):
            continue  # localizer/scout: the planning image, not part of the volume
        if int(ds.get("NumberOfFrames") or 1) > 1:
            problems.append("Multi-frame (enhanced) DICOM is not supported yet.")
            continue
        if int(ds.get("SamplesPerPixel") or 1) != 1:
            problems.append("Colour DICOM images are not a CT or MR volume.")
            continue
        groups[str(ds.get("SeriesInstanceUID", ""))].append(ds)

    series, refused = [], []
    for slices in groups.values():
        try:
            series.append(_build_series(slices, cfg, budget))
        except VolumeError as e:
            refused.append(str(e))
    return series, refused + problems  # the app shows the first one: why the CT/MR failed, not a stray other image


def _normal(ds: pydicom.Dataset) -> np.ndarray | None:
    """Unit normal of the slice plane: row direction x column direction (ImageOrientationPatient)."""
    iop = ds.get("ImageOrientationPatient")
    if iop is None or len(iop) != 6:
        return None
    n = np.cross(np.array(iop[:3], float), np.array(iop[3:], float))
    norm = np.linalg.norm(n)
    return n / norm if norm > 0 else None


def _orientation(normal: np.ndarray | None, min_cos: float) -> str:
    """Plane name from the normal in patient coordinates (x: right->left, y: front->back, z: feet->head)."""
    if normal is None:
        return ""
    axis = int(np.argmax(np.abs(normal)))
    return ("sagittal", "coronal", "axial")[axis] if abs(normal[axis]) >= min_cos else "oblique"


def _sort(slices: list[pydicom.Dataset]) -> tuple[list[pydicom.Dataset], np.ndarray | None, np.ndarray | None]:
    """Slices in stack order, their positions along the normal (mm) and the normal.

    ImagePositionPatient is the 3D position of a slice's first pixel; projected on the slice normal it gives
    the slice's height in the stack, for any orientation (axial, sagittal, oblique). File order and
    InstanceNumber are only the scanner's numbering, which is sometimes reversed or restarted, so
    InstanceNumber is the fallback when positions are missing.
    """
    normal = _normal(slices[0])
    if normal is not None and all(len(ds.get("ImagePositionPatient") or []) == 3 for ds in slices):
        pos = np.array([np.dot(np.array(ds.ImagePositionPatient, float), normal) for ds in slices])
        order = np.argsort(pos, kind="stable")
        return [slices[i] for i in order], pos[order], normal
    return sorted(slices, key=lambda ds: int(ds.get("InstanceNumber") or 0)), None, normal


def _z_spacing(slices: list[pydicom.Dataset], pos: np.ndarray | None, default: float) -> float:
    # The distance between slice positions is the true spacing; SliceThickness can differ from it (overlapping
    # or gapped slices), so it is only a fallback.
    if pos is not None and len(pos) > 1:
        return float(np.median(np.diff(pos)))
    for keyword in ("SpacingBetweenSlices", "SliceThickness"):
        if slices[0].get(keyword):
            return float(slices[0].get(keyword))
    return default


def _rescaled(ds: pydicom.Dataset) -> np.ndarray:
    """Pixel values in modality units.

    The stored numbers are scanner units; value x RescaleSlope + RescaleIntercept (the modality LUT) turns
    CT into Hounsfield units (air -1000, water 0, bone +400 and up). Slope and intercept can differ per
    slice, so they are applied slice by slice. MR rarely has them (slope 1, intercept 0): raw intensities.
    """
    try:
        raw = ds.pixel_array
    except Exception:  # noqa: BLE001 -- pydicom raises many types for undecodable pixel data
        raise VolumeError("The pixel data cannot be decoded (this DICOM compression is not supported).") from None
    slope = float(ds.get("RescaleSlope") or 1)
    return raw.astype(np.float32) * slope + float(ds.get("RescaleIntercept") or 0)


def _build_series(slices: list[pydicom.Dataset], cfg: dict, budget: list[int]) -> Series:
    lim, d = cfg["limits"], cfg["dicom"]
    n = len(slices)
    if n < lim["min_slices"]:
        raise VolumeError(f"Too few slices: a series has {n} slices; at least {lim['min_slices']} are needed "
                          "for a CT or MR volume.")
    if n > lim["max_slices_in_memory"]:
        raise VolumeError(f"Too many slices: a series has {n} slices; at most {lim['max_slices_in_memory']} "
                          "can be loaded.")
    if len({(int(ds.Rows), int(ds.Columns)) for ds in slices}) > 1:
        raise VolumeError("A series has slices of different sizes.")

    _take(budget, n * int(slices[0].Rows) * int(slices[0].Columns), lim)

    slices, pos, normal = _sort(slices)
    if pos is not None and np.any(np.diff(pos) < d["duplicate_position_mm"]):
        raise VolumeError("A series has several slices at the same position (several echoes or phases).")

    first = slices[0]
    pixels = np.empty((n, int(first.Rows), int(first.Columns)), np.float32)
    for k, ds in enumerate(slices):
        pixels[k] = _rescaled(ds)
    pixel_spacing = first.get("PixelSpacing") or [d["default_spacing_mm"]] * 2  # (row spacing = y, column = x)

    return Series(
        uid=uuid.uuid4().hex,
        modality=str(first.Modality).strip().upper(),
        description=str(first.get("SeriesDescription") or "").strip()[: d["description_max_chars"]],
        body_part=str(first.get("BodyPartExamined") or "").strip().upper(),
        pixels=pixels,
        spacing=(_z_spacing(slices, pos, d["default_spacing_mm"]), float(pixel_spacing[0]), float(pixel_spacing[1])),
        source="dicom",
        orientation=_orientation(normal, d["orientation_min_cos"]),
    )


# --- NIfTI ----------------------------------------------------------------------------------------------------------

def _load_nifti(name: str, data: bytes, modality: str, cfg: dict, budget: list[int]) -> Series:
    lim = cfg["limits"]
    if name.lower().endswith(".gz"):
        max_bytes = lim["max_upload_mb"] * 2**20
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as g:
            data = g.read(max_bytes + 1)  # read at most the limit: a small .gz can unpack to gigabytes
        if len(data) > max_bytes:
            raise VolumeError(f"The study is too large: at most {lim['max_upload_mb']} MB.")
    try:
        img = nib.Nifti1Image.from_bytes(data)
    except Exception:  # noqa: BLE001 -- nibabel raises many types for a broken header
        raise VolumeError("A NIfTI file is damaged or not a single-file .nii/.nii.gz.") from None

    # Reorient to RAS+ (array axis 0 points to the patient's Right, 1 to Anterior, 2 to Superior), whatever
    # order the file was saved in. Then (x, y, z) -> (z, y, x) with the same display convention as the DICOM
    # path: slices from feet to head, rows from front to back, columns from the patient's right to left
    # (radiological view: the patient's right is on the image's left).
    shape = img.header.get_data_shape()
    _take(budget, int(np.prod(shape[:3], dtype=np.int64)) * (shape[3] if len(shape) > 3 else 1), lim)
    img = nib.as_closest_canonical(img)
    vol = np.asarray(img.get_fdata(dtype=np.float32))  # applies the file's scl_slope/scl_inter
    if vol.ndim == 4 and vol.shape[3] == 1:
        vol = vol[..., 0]
    if vol.ndim != 3:
        raise VolumeError("Only 3D NIfTI volumes are supported (not 4D time series).")
    n = vol.shape[2]
    if n < lim["min_slices"]:
        raise VolumeError(f"Too few slices: a volume has {n} slices; at least {lim['min_slices']} are needed "
                          "for a CT or MR volume.")
    if n > lim["max_slices_in_memory"]:
        raise VolumeError(f"Too many slices: a volume has {n} slices; at most {lim['max_slices_in_memory']} "
                          "can be loaded.")

    zx, zy, zz = (float(z) for z in img.header.get_zooms()[:3])
    return Series(
        uid=uuid.uuid4().hex,
        modality=modality,
        description="",  # not the file name: it often carries the patient's name or ID
        body_part="",
        pixels=np.ascontiguousarray(vol.transpose(2, 1, 0)[:, ::-1, ::-1]),
        spacing=(zz, zy, zx),
        source="nifti",
        orientation="axial",
    )
