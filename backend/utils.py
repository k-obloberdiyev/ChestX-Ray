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


MIN_IMAGE_SIDE = 64  # pixels; far below any real X-ray, only stops icons and slivers


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Stretch any value range to 0-255."""
    arr = arr.astype(float)
    arr -= np.min(arr)
    if np.max(arr) != 0:
        arr = (arr / np.max(arr)) * 255.0
    return arr.astype(np.uint8)


# Plain X-ray: CR and DX are digital, RG is scanned film. XR is not in the DICOM standard, but some
# systems write it and it can only mean X-ray.
XRAY_MODALITIES = {"CR", "DX", "RG", "XR"}


class UnsupportedDicomError(ValueError):
    """A readable DICOM file that is not one plain X-ray picture."""


def _load_dicom(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """Decode DICOM pixels to 8-bit RGB, applying the file's VOI LUT / window and MONOCHROME1 inversion."""
    ds = pydicom.dcmread(io.BytesIO(image_bytes))
    modality = str(ds.get("Modality") or "").strip().upper()
    if modality and modality not in XRAY_MODALITIES:
        raise UnsupportedDicomError(f"Bu DICOM fayl rentgen emas (turi: {modality}). Faqat ko'krak qafasi rentgen tasvirini yuklang.")
    frames = int(ds.get("NumberOfFrames") or 1)
    if frames > 1:
        raise UnsupportedDicomError(f"DICOM faylda {frames} ta kadr bor. Faqat bitta tasvirli rentgen faylini yuklang.")
    arr = apply_voi_lut(ds.pixel_array, ds).astype(float)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        # In MONOCHROME1 low values are white; invert so bone is bright like every other format
        arr = np.max(arr) - arr
    pil_img = Image.fromarray(_to_uint8(arr)).convert("RGB")
    return np.array(pil_img), pil_img


def check_plausible_xray(img_np: np.ndarray) -> None:
    """
    Reject uploads that clearly are not radiographs: strongly coloured images (photos, screenshots)
    and near-uniform images (blank pages, solid fills). A cheap heuristic, not a trained detector.

    Raises:
        ValueError: If the image fails either check.
    """
    if min(img_np.shape[:2]) < MIN_IMAGE_SIDE:
        raise ValueError(f"Rasm juda kichik: har bir tomoni kamida {MIN_IMAGE_SIDE} piksel bo'lishi kerak.")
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
        except UnsupportedDicomError:
            raise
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
        frames = getattr(pil_img, "n_frames", 1)
        if frames > 1:
            # A CT or MRI stack saved as one TIFF would otherwise be read as its first slice
            raise ValueError(f"Faylda {frames} ta kadr bor. Faqat bitta tasvirli rentgen faylini yuklang.")
        # 16-bit and float images: Pillow's convert() would clip every value above 255 to white
        if pil_img.mode.startswith(("I", "F")):
            pil_img = Image.fromarray(_to_uint8(np.array(pil_img)))
        pil_img = pil_img.convert("RGB")  # decodes the pixels, so a cut-off file fails here
    except Image.DecompressionBombError as e:
        raise ValueError("Rasm o'lchamlari juda katta.") from e
    except (UnidentifiedImageError, OSError, SyntaxError):
        # Fallback to DICOM
        try:
            return _load_dicom(image_bytes)
        except UnsupportedDicomError:
            raise
        except Exception:
            raise ValueError("Uploaded file is corrupted or not a valid image (Yuklangan fayl shikastlangan yoki rasm formati emas).")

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
