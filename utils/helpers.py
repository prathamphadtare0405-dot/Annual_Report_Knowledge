"""Upload validation, safe temp files and text normalization."""
from __future__ import annotations

import atexit
import gc
import os
import re
import time
import tempfile
from contextlib import contextmanager
from typing import Iterator

PDF_MAGIC = b"%PDF-"


class InvalidUploadError(ValueError):
    """Raised when an uploaded file fails validation."""


def validate_pdf_upload(data: bytes, max_bytes: int) -> None:
    """Check size and PDF signature. Raises InvalidUploadError with a user-safe message."""
    if not data:
        raise InvalidUploadError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise InvalidUploadError(
            f"File is too large ({len(data) / 1024 / 1024:.1f} MB). "
            f"Limit is {max_bytes / 1024 / 1024:.0f} MB."
        )
    # Signature may be preceded by a few junk bytes per the PDF spec.
    if PDF_MAGIC not in data[:1024]:
        raise InvalidUploadError("The uploaded file is not a valid PDF.")


def _remove_with_retry(path: str, attempts: int = 5) -> None:
    """Delete a file; on Windows a just-closed PDF handle may be released a moment later."""
    for i in range(attempts):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            gc.collect()
            time.sleep(0.05 * (i + 1))
    # Still locked (Windows handle held by a failed parse): never crash the caller over
    # cleanup; remove the file when the process exits instead.
    atexit.register(_remove_quietly, path)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


@contextmanager
def temp_pdf(data: bytes) -> Iterator[str]:
    """Write bytes to a private temp file with a random name; always delete afterwards.

    The user's original filename is never used as a path.
    """
    fd, path = tempfile.mkstemp(suffix=".pdf", prefix="annual_report_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield path
    finally:
        _remove_with_retry(path)


def safe_display_name(filename: str) -> str:
    """Basename only, control chars stripped; used for labels, never for paths."""
    name = os.path.basename(filename.replace("\\", "/"))
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name or "document.pdf"


_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Collapse whitespace and unify common unicode lookalikes for quote matching."""
    text = (
        text.replace(" ", " ")
        .replace("−", "-")  # minus sign
        .replace("–", "-")  # en dash
        .replace("‘", "'").replace("’", "'")
        .replace("“", '"').replace("”", '"')
    )
    return _WS.sub(" ", text).strip()
