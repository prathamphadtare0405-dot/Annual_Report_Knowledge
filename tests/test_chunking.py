import pymupdf

from core.chunking import approx_tokens, build_chunks, split_table_rows
from core.document_analyzer import detect_statement
from core.pdf_processor import extract_pages
from core.table_extractor import extract_tables, to_markdown

HDR = ["Particulars", "FY24", "FY23"]


def make_report(tmp_path):
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 60), "Management Discussion", fontsize=16)
    p1.insert_text((72, 100), "The company grew revenue strongly during the year under review.", fontsize=10)
    p2 = doc.new_page()
    p2.insert_text((72, 60), "Consolidated Balance Sheet", fontsize=16)
    xs = [72, 250, 350, 450]
    rows = [HDR, ["Total assets", "1,000", "900"], ["Total liabilities", "400", "350"]]
    for i, r in enumerate(rows):
        y = 100 + i * 22
        for x, c in zip(xs, r):
            p2.insert_text((x + 3, y + 15), c, fontsize=10)
        p2.draw_line((72, y), (450, y))
    p2.draw_line((72, 166), (450, 166))
    for x in xs:
        p2.draw_line((x, 100), (x, 166))
    p2.insert_text((72, 300), "Body text beneath the balance sheet table here.", fontsize=10)
    path = tmp_path / "r.pdf"
    doc.save(str(path))
    return str(path)


def test_metadata_complete_and_pages_correct(tmp_path):
    path = make_report(tmp_path)
    pages = extract_pages(path)
    chunks = build_chunks("r.pdf", pages, extract_tables(path))
    assert chunks
    for c in chunks:
        assert c.doc_name == "r.pdf" and c.page_number in (1, 2)
        assert c.section and c.content_type in ("text", "table") and c.text
    text1 = [c for c in chunks if c.page_number == 1]
    assert text1[0].section == "Management Discussion"
    assert "grew revenue" in text1[0].text


def test_table_is_atomic_markdown_with_section(tmp_path):
    path = make_report(tmp_path)
    chunks = build_chunks("r.pdf", extract_pages(path), extract_tables(path))
    tables = [c for c in chunks if c.content_type == "table"]
    assert len(tables) == 1
    t = tables[0]
    assert t.section == "Consolidated Balance Sheet" and t.page_number == 2
    assert "| Total assets | 1,000 | 900 |" in t.text
    assert "1,000" not in " ".join(c.text for c in chunks if c.content_type == "text")


def test_large_table_splits_on_rows_with_header_repeated():
    rows = [HDR] + [[f"Item number {i}", f"{i * 10:,}", f"{i * 9:,}"] for i in range(60)]
    parts = split_table_rows(rows, max_tokens=120)
    assert len(parts) > 1
    for part in parts:
        assert part[0] == HDR
        assert all(len(r) == 3 for r in part)  # no row broken
        assert approx_tokens(to_markdown(part)) <= 160
    assert [r for p in parts for r in p[1:]] == rows[1:]  # nothing lost, order kept


def test_split_table_chunks_have_part_info(tmp_path):
    from core.models import ExtractedTable
    from core.chunking import _table_chunks
    rows = [HDR] + [[f"Item {i}", str(i), str(i)] for i in range(300)]
    t = ExtractedTable(page_number=5, rows=rows, markdown="", bbox=(0, 0, 1, 1))
    chunks = _table_chunks("d.pdf", t, "Notes", 1, max_tokens=100)
    assert len(chunks) > 1
    assert chunks[0].part == (1, len(chunks)) and chunks[-1].part == (len(chunks), len(chunks))
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_prose_is_chunked_within_page(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    y = 50
    for i in range(30):
        page.insert_text((72, y), f"Paragraph {i} about operations and strategy of the group.", fontsize=10)
        y += 20
    path = tmp_path / "long.pdf"
    doc.save(str(path))
    chunks = build_chunks("long.pdf", extract_pages(str(path)), {}, max_tokens=60, overlap_tokens=10)
    assert len(chunks) > 1
    assert all(c.page_number == 1 and approx_tokens(c.text) <= 70 for c in chunks)


def test_scanned_pages_skipped(make_pdf):
    path = make_pdf(["", "Real content on page two of this document."], image_only_pages={0})
    chunks = build_chunks("s.pdf", extract_pages(path), {})
    assert {c.page_number for c in chunks} == {2}


def test_statement_detection():
    assert detect_statement("Consolidated Balance Sheet as at 31 March") == "Balance Sheet"
    assert detect_statement("Statement of Profit and Loss") == "Profit and Loss Statement"
    assert detect_statement("Consolidated Cash Flow Statement") == "Cash Flow Statement"
    assert detect_statement("Notes to the Consolidated Financial Statements") == "Notes to Accounts"
    assert detect_statement("Chairman's letter") is None
