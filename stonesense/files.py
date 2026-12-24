"""Checks an uploaded file by its content, not only its name, so a renamed PDF never reaches the model."""
import os

from .content import MAX_SIZE_MB
from .service import read_image


class FileRefused(Exception):
    """str(error) is a key of content.FILE_ERRORS."""


def open_image(files):
    """files: [(path, original name)]. Returns what the page needs to know about the image."""
    if len(files) > 1:
        raise FileRefused("TOO_MANY")
    path, name = files[0]
    size = os.path.getsize(path)
    if size == 0:
        raise FileRefused("EMPTY")
    with open(path, "rb") as f:
        head = f.read(132)
    if head[128:132] == b"DICM" or name.lower().endswith((".dcm", ".dicom")):
        raise FileRefused("DICOM")
    kind = "JPG" if head[:3] == b"\xff\xd8\xff" else "PNG" if head[:8] == b"\x89PNG\r\n\x1a\n" else None
    if kind is None:
        raise FileRefused("UNSUPPORTED")
    if size > MAX_SIZE_MB * 1024 * 1024:
        raise FileRefused("TOO_LARGE")
    try:
        h, w = read_image(path).shape[:2]
    except Exception as e:
        raise FileRefused("UNREADABLE") from e
    return dict(path=str(path), name=name, format=kind, size=size, width=w, height=h)
