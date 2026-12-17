"""Shared fixtures: PDFs are generated locally with PyMuPDF, no external files needed."""
import pymupdf
import pytest


def build_pdf(path, page_texts, image_only_pages=()):
    """Create a PDF; page i holds page_texts[i]. Pages in image_only_pages hold only a picture."""
    doc = pymupdf.open()
    for i, text in enumerate(page_texts):
        page = doc.new_page()
        if i in image_only_pages:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
            pix.clear_with(200)
            page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=pix)
        else:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return str(path)


@pytest.fixture
def make_pdf(tmp_path):
    def _make(page_texts, name="report.pdf", **kw):
        return build_pdf(tmp_path / name, page_texts, **kw)
    return _make


import re as _re
import zlib
import numpy as _np


class HashingEmbedder:
    """Deterministic bag-of-words embedder for tests (no model download, no network)."""

    def __init__(self, dim=256):
        self.dim = dim

    def encode(self, texts):
        out = _np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in _re.findall(r"[a-z0-9]+", t.lower()):
                out[i, zlib.crc32(w.encode()) % self.dim] += 1.0
            n = _np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


@pytest.fixture
def embedder():
    return HashingEmbedder()
