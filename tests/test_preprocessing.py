import io

import numpy as np
import pytest
import torch
from PIL import Image

from backend.core.ml.preprocessor import preprocess_image


def create_dummy_image_bytes(mode: str = "L", size: tuple = (256, 256), fmt: str = "PNG") -> bytes:
    """Helper function to generate synthetic image bytes."""
    if mode == "L":
        arr = np.random.randint(0, 256, size, dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
    elif mode == "RGB":
        # Grey stored as RGB, like an X-ray JPEG; coloured pictures are refused as not X-rays
        arr = np.random.randint(0, 256, size, dtype=np.uint8)
        img = Image.fromarray(np.dstack([arr] * 3), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_preprocess_valid_grayscale():
    """Test preprocessing valid grayscale image produces correct tensor shape and dtype."""
    img_bytes = create_dummy_image_bytes(mode="L", size=(300, 300), fmt="PNG")
    tensor, orig_gray = preprocess_image(img_bytes, device="cpu")

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 1, 224, 224)
    assert tensor.dtype == torch.float32
    assert isinstance(orig_gray, np.ndarray)
    assert orig_gray.ndim == 2


def test_preprocess_valid_rgb():
    """Test preprocessing valid RGB image handles 3 channels safely."""
    img_bytes = create_dummy_image_bytes(mode="RGB", size=(256, 256), fmt="JPEG")
    tensor, orig_gray = preprocess_image(img_bytes, device="cpu")

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 1, 224, 224)
    assert tensor.dtype == torch.float32
    assert isinstance(orig_gray, np.ndarray)
    assert orig_gray.ndim == 2


def test_preprocess_invalid_image_bytes():
    """Test preprocessing invalid non-image bytes raises ValueError."""
    invalid_bytes = b"Not an image file content"
    with pytest.raises(ValueError, match="corrupted or not a valid image"):
        preprocess_image(invalid_bytes, device="cpu")


def test_preprocess_corrupted_image_bytes():
    """Test preprocessing truncated/corrupted image bytes raises ValueError."""
    img_bytes = create_dummy_image_bytes(mode="L", size=(100, 100), fmt="PNG")
    corrupted_bytes = img_bytes[: len(img_bytes) // 2]
    with pytest.raises(ValueError):
        preprocess_image(corrupted_bytes, device="cpu")


def test_dicom_monochrome1_is_inverted():
    """MONOCHROME1 DICOMs store bright structures as LOW values; they must come out bright."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    from backend.utils import validate_and_load_image

    arr = np.zeros((64, 64), dtype=np.uint16)
    arr[:, 32:] = 4000  # right half: high raw values

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelRepresentation = 0
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)

    img_np, _ = validate_and_load_image(buf.getvalue())
    gray = img_np[..., 0]
    assert gray[:, :32].mean() > 200   # low raw values -> bright
    assert gray[:, 32:].mean() < 50    # high raw values -> dark
