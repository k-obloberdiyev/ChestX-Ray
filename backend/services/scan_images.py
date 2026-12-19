import os

from backend.config import PROJECT_ROOT, UPLOAD_DIR


def read_scan_image(image_url: str | None) -> bytes | None:
    """Bytes of a stored scan image, or None if the file is gone. image_url comes from our database."""
    url = image_url or ""
    if url.startswith("/uploads/"):
        path = os.path.join(UPLOAD_DIR, url[len("/uploads/"):])
    else:
        path = os.path.join(PROJECT_ROOT, url.lstrip("/"))
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return f.read()
