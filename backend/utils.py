import io
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import pydicom
from pydicom.pixels import apply_voi_lut

try:
    import pypdfium2 as pdfium
except ImportError:
    pdfium = None


def _load_dicom(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """Decode DICOM pixels to 8-bit RGB, applying the file's VOI LUT / window and MONOCHROME1 inversion."""
    ds = pydicom.dcmread(io.BytesIO(image_bytes))
    arr = apply_voi_lut(ds.pixel_array, ds).astype(float)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        # In MONOCHROME1 low values are white; invert so bone is bright like every other format
        arr = np.max(arr) - arr
    arr -= np.min(arr)
    if np.max(arr) != 0:
        arr = (arr / np.max(arr)) * 255.0
    arr = arr.astype(np.uint8)
    pil_img = Image.fromarray(arr).convert("RGB")
    return np.array(pil_img), pil_img


def check_plausible_xray(img_np: np.ndarray) -> None:
    """
    Reject uploads that clearly are not radiographs: strongly coloured images (photos, screenshots)
    and near-uniform images (blank pages, solid fills). A cheap heuristic, not a trained detector.

    Raises:
        ValueError: If the image fails either check.
    """
    arr = img_np.astype(np.float32)
    if arr.ndim == 3:
        colourfulness = float(np.mean(np.abs(arr[..., 0] - arr[..., 1]) + np.abs(arr[..., 1] - arr[..., 2])))
        if colourfulness > 30:
            raise ValueError("Rasm rangli. Faqat ko'krak qafasi rentgen tasvirini yuklang.")
        arr = arr.mean(axis=2)
    if float(arr.std()) < 10:
        raise ValueError("Rasm deyarli bir xil rangda (bo'sh). Faqat ko'krak qafasi rentgen tasvirini yuklang.")


def validate_and_load_image(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """
    Validate that bytes represent a valid medical or standard image format.
    Supports: JPG, JPEG, PNG, WEBP, BMP, TIF, DICOM (.dcm), PDF (.pdf).

    Returns:
        tuple[np.ndarray, Image.Image]:
            - numpy array of the image (RGB H,W,3 or 2D Grayscale)
            - PIL Image object
    Raises:
        ValueError: If file is empty, corrupted, or unsupported.
    """
    if not image_bytes:
        raise ValueError("Yuklangan fayl bo'sh.")

    # 1. Try DICOM (.dcm) parsing
    if image_bytes.startswith(b'\x00' * 128 + b'DICM') or b'DICM' in image_bytes[:300]:
        try:
            return _load_dicom(image_bytes)
        except Exception:
            pass  # Fallback to standard loaders

    # 2. Try PDF (.pdf) rendering
    if image_bytes.startswith(b'%PDF'):
        if pdfium is None:
            raise ValueError("PDF faylini o'qish uchun 'pypdfium2' kutubxonasi o'rnatilishi shart. (pip install pypdfium2)")
        try:
            pdf = pdfium.PdfDocument(image_bytes)
            if len(pdf) == 0:
                raise ValueError("PDF faylida sahifa topilmadi.")
            page = pdf[0]
            pil_img = page.render(scale=2).to_pil().convert("RGB")
            img_np = np.array(pil_img)
            return img_np, pil_img
        except Exception as e:
            raise ValueError(f"PDF faylini o'qishda xatolik yuz berdi: {str(e)}")

    # 3. Standard Image Loading (JPG, JPEG, PNG, WEBP, BMP, TIF)
    try:
        pil_img = Image.open(io.BytesIO(image_bytes))
        pil_img.verify()
        pil_img = Image.open(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError, SyntaxError):
        # Fallback to DICOM
        try:
            return _load_dicom(image_bytes)
        except Exception:
            raise ValueError("Uploaded file is corrupted or not a valid image (Yuklangan fayl shikastlangan yoki rasm formati emas).")

    pil_img = pil_img.convert("RGB")
    img_np = np.array(pil_img)
    if img_np.ndim not in (2, 3):
        raise ValueError("Yaroqsiz rasm o'lchamlari.")

    return img_np, pil_img


def encode_array_to_png(img_bgr: np.ndarray) -> bytes:
    """
    Encode a BGR numpy array to PNG bytes.

    Args:
        img_bgr (np.ndarray): BGR image array (uint8)

    Returns:
        bytes: PNG encoded bytes
    """
    success, encoded = cv2.imencode(".png", img_bgr)
    if not success:
        raise RuntimeError("Failed to encode Grad-CAM image to PNG format.")
    return encoded.tobytes()
