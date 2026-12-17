"""Local PDF text extraction with PyMuPDF. The PDF never leaves this process."""
from __future__ import annotations

from typing import Optional

import pymupdf  # PyMuPDF (the library historically imported as `fitz`)

from core.models import PageContent

# Pages with fewer non-whitespace characters than this are treated as having no text layer.
MIN_TEXT_CHARS = 20


class PDFExtractionError(Exception):
    """Raised for unreadable, encrypted, empty or oversized PDFs (message is user-safe)."""


def open_pdf(path: str, max_pages: Optional[int] = None) -> "pymupdf.Document":
    """Open and sanity-check a PDF. Caller must close the returned document."""
    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # PyMuPDF raises several error types for bad files
        raise PDFExtractionError("The PDF could not be opened; it may be corrupt.") from exc
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise PDFExtractionError("The PDF is password-protected and cannot be read.")
        if doc.page_count == 0:
            raise PDFExtractionError("The PDF contains no pages.")
        if max_pages is not None and doc.page_count > max_pages:
            raise PDFExtractionError(
                f"The PDF has {doc.page_count} pages; the limit is {max_pages}."
            )
    except Exception:
        doc.close()
        raise
    return doc


def _page_blocks(page: "pymupdf.Page") -> list[dict]:
    """Text blocks in top-to-bottom, left-to-right order with font info for later analysis."""
    blocks = []
    for block in page.get_text("dict", sort=True).get("blocks", []):
        if block.get("type") != 0:  # 0 = text, 1 = image
            continue
        lines, sizes, bold = [], [], False
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            lines.append("".join(s["text"] for s in spans))
            for s in spans:
                if s["text"].strip():
                    sizes.append(s["size"])
                    bold = bold or bool(s["flags"] & 16) or "bold" in s["font"].lower()
        text = "\n".join(lines).strip()
        if not text:
            continue
        blocks.append({
            "bbox": tuple(block["bbox"]),
            "text": text,
            "font_size": max(sizes) if sizes else 0.0,
            "bold": bold,
        })
    return blocks


def extract_page(page: "pymupdf.Page", page_number: int) -> PageContent:
    blocks = _page_blocks(page)
    text = "\n".join(b["text"] for b in blocks)
    try:
        label = page.get_label() or None
    except Exception:
        label = None
    return PageContent(
        page_number=page_number,
        text=text,
        blocks=blocks,
        has_text_layer=len("".join(text.split())) >= MIN_TEXT_CHARS,
        page_label=label,
    )


def extract_pages(path: str, max_pages: Optional[int] = None) -> list[PageContent]:
    """Extract every page. `page_number` is the 1-based physical PDF page."""
    doc = open_pdf(path, max_pages)
    try:
        return [extract_page(doc[i], i + 1) for i in range(doc.page_count)]
    finally:
        doc.close()


def scanned_pages(pages: list[PageContent]) -> list[int]:
    """Page numbers without a usable text layer (likely scans; OCR is not supported)."""
    return [p.page_number for p in pages if not p.has_text_layer]


def ensure_has_text(pages: list[PageContent]) -> None:
    """Raise if no page has text, e.g. a fully scanned report."""
    if not any(p.has_text_layer for p in pages):
        raise PDFExtractionError(
            "No extractable text was found. The PDF looks scanned; OCR is not supported."
        )
