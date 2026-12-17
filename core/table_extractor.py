"""Financial table extraction with PyMuPDF.

Strategy per page (first strategy that yields a valid financial table wins):
  1. page.find_tables() with ruled lines
  2. page.find_tables(strategy="text") for borderless tables
  3. word-coordinate row clustering (label + numeric columns)

Cell text is kept verbatim (parentheses negatives, thousands separators, units) so that
figures are never altered. Tables that continue on the next page get the previous header
repeated so each stored table is self-contained, while keeping its true page number.
"""
from __future__ import annotations

import re
from typing import Optional

import pymupdf

from core.models import ExtractedTable
from core.pdf_processor import open_pdf

_NUM = re.compile(r"^[\(\-]?[₹$€£]?\s?[\d,]+(\.\d+)?\)?%?$")
_YEAR = re.compile(r"(19|20)\d{2}")


def is_number(token: str) -> bool:
    token = token.strip().replace("−", "-")
    return bool(token) and any(c.isdigit() for c in token) and bool(_NUM.match(token))


def _clean_cell(cell) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def clean_rows(raw_rows: list[list]) -> list[list[str]]:
    """Normalize cells, drop empty rows and empty columns; keep row/column order."""
    rows = [[_clean_cell(c) for c in r] for r in raw_rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    keep = [j for j in range(width) if any(r[j] for r in rows)]
    return [[r[j] for j in keep] for r in rows]


def is_financial_table(rows: list[list[str]]) -> bool:
    """>=2 rows, >=2 columns and a meaningful share of numeric value cells."""
    if len(rows) < 2 or not rows or len(rows[0]) < 2:
        return False
    cells = [c for r in rows for c in r[1:] if c]
    if not cells:
        return False
    return sum(is_number(c) for c in cells) / len(cells) >= 0.3


def to_markdown(rows: list[list[str]], header_rows: int = 1) -> str:
    def esc(c: str) -> str:
        return c.replace("|", "\\|")

    if not rows:
        return ""
    width = len(rows[0])
    lines = ["| " + " | ".join(esc(c) for c in rows[0]) + " |",
             "|" + "|".join(["---"] * width) + "|"]
    for r in rows[1:]:
        lines.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(lines)


def _make_table(page_number: int, rows: list[list[str]], bbox) -> ExtractedTable:
    return ExtractedTable(page_number=page_number, rows=rows, markdown=to_markdown(rows),
                          header_rows=1, bbox=tuple(bbox) if bbox else None)


def _find_tables(page, strategy: str, page_number: int) -> list[ExtractedTable]:
    try:
        found = page.find_tables(strategy=strategy)
    except Exception:
        return []
    out = []
    for t in found.tables:
        rows = clean_rows(t.extract())
        if is_financial_table(rows):
            out.append(_make_table(page_number, rows, t.bbox))
    return out


def _fallback_tables(page, page_number: int) -> list[ExtractedTable]:
    """Cluster words into lines; consecutive lines with >=2 numbers form a table."""
    words = page.get_text("words")
    if not words:
        return []
    # Each item: (x0, y0, x1, y1, text, y_center)
    items = sorted(((w[0], w[1], w[2], w[3], w[4], (w[1] + w[3]) / 2) for w in words),
                   key=lambda t: (t[5], t[0]))
    lines: list[list[tuple]] = []
    for t in items:
        if lines and abs(t[5] - lines[-1][0][5]) <= 3:
            lines[-1].append(t)
        else:
            lines.append([t])
    lines = [sorted(ln, key=lambda t: t[0]) for ln in lines]

    def qualifies(ln):
        return sum(is_number(t[4]) for t in ln) >= 2

    tables, i = [], 0
    while i < len(lines):
        if not qualifies(lines[i]):
            i += 1
            continue
        j = i
        while j + 1 < len(lines) and qualifies(lines[j + 1]) and \
                lines[j + 1][0][5] - lines[j][0][5] < 40:
            j += 1
        run = lines[i:j + 1]
        if len(run) >= 3:
            rows = []
            for ln in run:
                label = " ".join(t[4] for t in ln if not is_number(t[4]) and
                                 t[0] < next(u[0] for u in ln if is_number(u[4])))
                rows.append([label] + [t[4] for t in ln if is_number(t[4])])
            header = []
            if i > 0:
                prev = lines[i - 1]
                if sum(bool(_YEAR.search(t[4])) for t in prev) >= 2:
                    header = [" ".join(t[4] for t in prev if not _YEAR.search(t[4])).strip()] + \
                             [t[4] for t in prev if _YEAR.search(t[4])]
                    run = [prev] + run
            if header:
                rows.insert(0, header)
            rows = clean_rows(rows)
            if is_financial_table(rows):
                x0 = min(t[0] for ln in run for t in ln)
                y0 = min(t[1] for ln in run for t in ln)
                x1 = max(t[2] for ln in run for t in ln)
                y1 = max(t[3] for ln in run for t in ln)
                tables.append(_make_table(page_number, rows, (x0, y0, x1, y1)))
        i = j + 1
    return tables


def extract_page_tables(page, page_number: int) -> list[ExtractedTable]:
    for strategy in ("lines", "text"):
        tables = _find_tables(page, strategy, page_number)
        if tables:
            return tables
    return _fallback_tables(page, page_number)


def _looks_like_header(row: list[str]) -> bool:
    nums = sum(is_number(c) for c in row[1:] if c)
    years = sum(bool(_YEAR.search(c)) for c in row if c)
    return nums == 0 or years >= 2


def link_continuations(tables_by_page: dict[int, list[ExtractedTable]],
                       page_heights: dict[int, float]) -> None:
    """If a table starts at the top of a page and the previous page's last table ended at
    the bottom with the same column count and no new header row, repeat the previous header
    so the table is self-contained. Page numbers are untouched."""
    for page in sorted(tables_by_page):
        prev_tables = tables_by_page.get(page - 1)
        cur = tables_by_page[page]
        if not prev_tables or not cur:
            continue
        prev, first = prev_tables[-1], cur[0]
        if not prev.bbox or not first.bbox:
            continue
        near_bottom = prev.bbox[3] > 0.75 * page_heights.get(page - 1, 842)
        near_top = first.bbox[1] < 0.25 * page_heights.get(page, 842)
        same_cols = len(prev.rows[0]) == len(first.rows[0])
        if near_bottom and near_top and same_cols and not _looks_like_header(first.rows[0]):
            first.rows = [prev.rows[0]] + first.rows
            first.markdown = to_markdown(first.rows)


def extract_tables(path: str, max_pages: Optional[int] = None,
                   skip_pages: Optional[set[int]] = None) -> dict[int, list[ExtractedTable]]:
    """Extract tables for every page. Returns {page_number: [tables]} (pages with none omitted)."""
    skip_pages = skip_pages or set()
    doc = open_pdf(path, max_pages)
    try:
        result: dict[int, list[ExtractedTable]] = {}
        heights: dict[int, float] = {}
        for i in range(doc.page_count):
            n = i + 1
            heights[n] = doc[i].rect.height
            if n in skip_pages:
                continue
            tables = extract_page_tables(doc[i], n)
            if tables:
                result[n] = sorted(tables, key=lambda t: t.bbox[1] if t.bbox else 0)
        link_continuations(result, heights)
        return result
    finally:
        doc.close()


def _overlap_ratio(inner, outer) -> float:
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    total = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return area / total


def text_outside_tables(blocks: list[dict], tables: list[ExtractedTable]) -> list[dict]:
    """Drop text blocks that lie (mostly) inside a table so figures aren't duplicated."""
    boxes = [t.bbox for t in tables if t.bbox]
    return [b for b in blocks if not any(_overlap_ratio(b["bbox"], bx) > 0.5 for bx in boxes)]
