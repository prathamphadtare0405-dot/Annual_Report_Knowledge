import time

import pymupdf
import pytest

from core.pdf_processor import (PDFExtractionError, ensure_has_text, extract_pages,
                                scanned_pages)


def test_page_numbers_and_text_preserved(make_pdf):
    path = make_pdf([f"Marker for page number {i} revenue" for i in range(1, 6)])
    pages = extract_pages(path)
    assert [p.page_number for p in pages] == [1, 2, 3, 4, 5]
    for p in pages:
        assert f"page number {p.page_number} " in p.text
        assert p.has_text_layer


def test_blocks_carry_font_info(make_pdf):
    pages = extract_pages(make_pdf(["Consolidated Balance Sheet total assets"]))
    block = pages[0].blocks[0]
    assert block["font_size"] == pytest.approx(11, abs=0.5)
    assert "bbox" in block and "text" in block


def test_scanned_page_flagged(make_pdf):
    path = make_pdf(["Real text on page one for the report", ""], image_only_pages={1})
    pages = extract_pages(path)
    assert scanned_pages(pages) == [2]
    ensure_has_text(pages)  # still has some text -> no error


def test_fully_scanned_document_rejected(make_pdf):
    pages = extract_pages(make_pdf(["", ""], image_only_pages={0, 1}))
    with pytest.raises(PDFExtractionError, match="scanned"):
        ensure_has_text(pages)


def test_corrupt_file(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(PDFExtractionError):
        extract_pages(str(bad))


def test_non_pdf_file(tmp_path):
    bad = tmp_path / "x.pdf"
    bad.write_text("hello")
    with pytest.raises(PDFExtractionError):
        extract_pages(str(bad))


def test_zero_page_pdf_rejected(tmp_path):
    p = tmp_path / "empty.pdf"
    doc = pymupdf.open()
    # PyMuPDF refuses to save a 0-page doc, so simulate with an unreadable file instead
    doc.close()
    p.write_bytes(b"")
    with pytest.raises(PDFExtractionError):
        extract_pages(str(p))


def test_encrypted_pdf_rejected(tmp_path):
    p = tmp_path / "enc.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    doc.save(str(p), encryption=pymupdf.PDF_ENCRYPT_AES_256,
             owner_pw="owner", user_pw="user")
    doc.close()
    with pytest.raises(PDFExtractionError, match="password"):
        extract_pages(str(p))


def test_page_limit(make_pdf):
    path = make_pdf(["page"] * 5)
    with pytest.raises(PDFExtractionError, match="limit"):
        extract_pages(path, max_pages=3)


def test_missing_file(tmp_path):
    with pytest.raises(PDFExtractionError):
        extract_pages(str(tmp_path / "nope.pdf"))


def test_120_page_document_is_fast_and_ordered(make_pdf):
    path = make_pdf([f"Annual report content page {i} " + "word " * 50 for i in range(1, 121)])
    start = time.time()
    pages = extract_pages(path)
    assert time.time() - start < 10
    assert len(pages) == 120
    assert "page 77 " in pages[76].text
