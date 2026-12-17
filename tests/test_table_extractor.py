import pymupdf
import pytest

from core.pdf_processor import extract_pages
from core.table_extractor import (clean_rows, extract_tables, is_financial_table, is_number,
                                  text_outside_tables, to_markdown)

BALANCE = [
    ["(Rs in crore)", "FY 2024", "FY 2023"],
    ["Total assets", "12,345.6", "10,987.1"],
    ["Net profit", "(450.2)", "300.0"],
    ["Borrowings", "1,000", "900"],
]
XS = [72, 250, 350, 450]


def draw_table(page, rows, y0=100, bordered=True, xs=XS):
    for i, r in enumerate(rows):
        y = y0 + i * 22
        for j, c in enumerate(r):
            page.insert_text((xs[j] + 3, y + 15), c, fontsize=10)
        if bordered:
            page.draw_line((xs[0], y), (xs[-1] + 0, y))
    if bordered:
        yb = y0 + len(rows) * 22
        page.draw_line((xs[0], yb), (xs[-1], yb))
        for x in list(xs):
            page.draw_line((x, y0), (x, yb))
        page.draw_line((xs[-1] + 100, y0), (xs[-1] + 100, yb))


def make(tmp_path, bordered, name="t.pdf", rows=BALANCE):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Consolidated Balance Sheet", fontsize=14)
    xs = XS if bordered else XS
    draw_table(page, rows, bordered=bordered, xs=xs + [550] if bordered else xs)
    p = tmp_path / name
    doc.save(str(p))
    return str(p)


@pytest.mark.parametrize("bordered", [True, False])
def test_table_cells_preserved_exactly(tmp_path, bordered):
    tables = extract_tables(make(tmp_path, bordered))[1]
    assert len(tables) == 1
    assert tables[0].rows == BALANCE  # row and column order and figures intact


def test_markdown_rendering(tmp_path):
    t = extract_tables(make(tmp_path, True))[1][0]
    lines = t.markdown.splitlines()
    assert lines[0] == "| (Rs in crore) | FY 2024 | FY 2023 |"
    assert lines[1] == "|---|---|---|"
    assert "| Net profit | (450.2) | 300.0 |" in lines


def test_fallback_word_clustering(tmp_path):
    """Text without ruling lines and with irregular spacing still yields aligned rows."""
    doc = pymupdf.open()
    page = doc.new_page()
    for x, w in ((72, "Particulars"), (300, "2024"), (400, "2023")):
        page.insert_text((x, 80), w, fontsize=10)
    for i, (a, b, c) in enumerate([("Revenue", "5,000", "4,500"), ("Expenses", "(3,200)", "(3,000)"),
                                   ("Profit", "1,800", "1,500")]):
        y = 100 + i * 16
        page.insert_text((72, y), a, fontsize=10)
        page.insert_text((300, y), b, fontsize=10)
        page.insert_text((400, y), c, fontsize=10)
    p = tmp_path / "f.pdf"
    doc.save(str(p))
    rows = extract_tables(str(p))[1][0].rows
    assert rows[0] == ["Particulars", "2024", "2023"]
    assert rows[2] == ["Expenses", "(3,200)", "(3,000)"]


def test_prose_is_not_a_table(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 500, 300),
                        "The company performed well during the year and expanded operations "
                        "across several regions without any material adverse events.",
                        fontsize=11)
    p = tmp_path / "prose.pdf"
    doc.save(str(p))
    assert extract_tables(str(p)) == {}


def test_page_numbers_of_tables(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Intro text only on first page", fontsize=11)
    page = doc.new_page()
    draw_table(page, BALANCE, xs=XS + [550])
    p = tmp_path / "two.pdf"
    doc.save(str(p))
    assert list(extract_tables(str(p))) == [2]


def test_continuation_repeats_header(tmp_path):
    doc = pymupdf.open()
    p1 = doc.new_page()
    draw_table(p1, BALANCE, y0=700, xs=XS + [550])
    p2 = doc.new_page()
    draw_table(p2, [["Reserves", "50", "40"], ["Goodwill", "20", "10"]], y0=40, xs=XS + [550])
    p = tmp_path / "cont.pdf"
    doc.save(str(p))
    tables = extract_tables(str(p))
    assert tables[2][0].page_number == 2
    assert tables[2][0].rows[0] == BALANCE[0]  # header repeated
    assert tables[2][0].rows[1] == ["Reserves", "50", "40"]


def test_table_text_removed_from_prose(tmp_path):
    path = make(tmp_path, True)
    pages = extract_pages(path)
    tables = extract_tables(path)[1]
    remaining = " ".join(b["text"] for b in text_outside_tables(pages[0].blocks, tables))
    assert "Consolidated Balance Sheet" in remaining
    assert "12,345.6" not in remaining


def test_helpers():
    assert is_number("(450.2)") and is_number("1,000") and is_number("12.5%")
    assert not is_number("Total") and not is_number("-")
    assert clean_rows([["a ", None, ""], ["", "", ""], ["b", "1", ""]]) == [["a", ""], ["b", "1"]]
    assert not is_financial_table([["a", "b"], ["c", "d"]])
    assert to_markdown([["a|b", "c"], ["1", "2"]]).splitlines()[0] == "| a\\|b | c |"


def test_word_clustering_fallback_called_directly():
    from core.table_extractor import _fallback_tables
    doc = pymupdf.open()
    page = doc.new_page()
    for x, w in ((72, "Particulars"), (300, "2024"), (400, "2023")):
        page.insert_text((x, 80), w, fontsize=10)
    data = [("Revenue", "5,000", "4,500"), ("Expenses", "(3,200)", "(3,000)"), ("Profit", "1,800", "1,500")]
    for i, row in enumerate(data):
        for x, w in zip((72, 300, 400), row):
            page.insert_text((x, 100 + i * 16), w, fontsize=10)
    rows = _fallback_tables(page, 1)[0].rows
    assert rows[0] == ["Particulars", "2024", "2023"]
    assert rows[2] == ["Expenses", "(3,200)", "(3,000)"]
