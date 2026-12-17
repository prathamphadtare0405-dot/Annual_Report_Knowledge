"""Context-aware chunking. Every chunk keeps document name, page, section, type, original text.

Rules:
  * a chunk never spans pages (so page citations stay exact)
  * tables are atomic; only oversize tables split, on row boundaries, repeating the header
  * prose is grouped by block/paragraph up to a size limit, with small overlap
"""
from __future__ import annotations

from typing import Optional

from core.document_analyzer import SectionTracker
from core.models import Chunk, ExtractedTable, PageContent
from core.table_extractor import text_outside_tables, to_markdown

TABLE_SIZE_FACTOR = 3  # a table may be this many times larger than a prose chunk


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _split_long_text(text: str, max_tokens: int) -> list[str]:
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return [text]
    parts, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > max_chars:
            parts.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        parts.append(cur)
    return parts


def split_table_rows(rows: list[list[str]], max_tokens: int) -> list[list[list[str]]]:
    """Split on row boundaries; each part repeats the header row. Never splits a row."""
    if len(rows) <= 2 or approx_tokens(to_markdown(rows)) <= max_tokens:
        return [rows]
    header, body = rows[0], rows[1:]
    parts, cur = [], []
    for row in body:
        trial = [header] + cur + [row]
        if cur and approx_tokens(to_markdown(trial)) > max_tokens:
            parts.append([header] + cur)
            cur = [row]
        else:
            cur.append(row)
    if cur:
        parts.append([header] + cur)
    return parts


def _table_chunks(doc_name: str, table: ExtractedTable, section: str, idx: int,
                  max_tokens: int) -> list[Chunk]:
    parts = split_table_rows(table.rows, max_tokens * TABLE_SIZE_FACTOR)
    n = len(parts)
    return [
        Chunk(id=f"p{table.page_number}-t{idx}" + (f"-{i + 1}" if n > 1 else ""),
              doc_name=doc_name, page_number=table.page_number, section=section,
              content_type="table", text=to_markdown(rows),
              part=(i + 1, n) if n > 1 else None)
        for i, rows in enumerate(parts)
    ]


def _text_chunks(doc_name: str, page: PageContent, blocks: list[dict], tracker: SectionTracker,
                 max_tokens: int, overlap_tokens: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    group: list[tuple[str, str, bool]] = []  # (text, section, is_heading)
    counter = 0

    def flush(keep_overlap: bool):
        nonlocal group, counter
        if not group:
            return
        if all(h for _, _, h in group):  # heading-only chunks are noise; skip them
            group = []
            return
        text = "\n".join(t for t, _, _ in group)
        section = group[0][1]
        counter += 1
        chunks.append(Chunk(id=f"p{page.page_number}-x{counter}", doc_name=doc_name,
                            page_number=page.page_number, section=section,
                            content_type="text", text=text))
        tail, used = [], 0
        if keep_overlap:
            for item in reversed(group):
                used += approx_tokens(item[0])
                if used > overlap_tokens:
                    break
                tail.insert(0, item)
        group = tail

    for b in blocks:
        section = tracker.section_at(page.page_number, b["bbox"][1])
        for piece in _split_long_text(b["text"], max_tokens):
            size = sum(approx_tokens(t) for t, _, _ in group)
            if group and size + approx_tokens(piece) > max_tokens:
                flush(keep_overlap=True)
            group.append((piece, section, tracker.is_heading_block(b)))
    # final group: skip if it only repeats the overlap of the previous chunk
    if group and (not chunks or any(t not in chunks[-1].text for t, _, _ in group)):
        flush(keep_overlap=False)
    return chunks


def build_chunks(doc_name: str, pages: list[PageContent],
                 tables_by_page: Optional[dict[int, list[ExtractedTable]]] = None,
                 max_tokens: int = 350, overlap_tokens: int = 40) -> list[Chunk]:
    tables_by_page = tables_by_page or {}
    tracker = SectionTracker(pages)
    chunks: list[Chunk] = []
    for page in pages:
        if not page.has_text_layer:
            continue
        tables = tables_by_page.get(page.page_number, [])
        blocks = text_outside_tables(page.blocks, tables)
        # headings are kept inside the prose so the chunk text stays faithful to the page
        chunks.extend(_text_chunks(doc_name, page, blocks, tracker, max_tokens, overlap_tokens))
        for i, table in enumerate(tables, 1):
            y = table.bbox[1] if table.bbox else 0
            section = tracker.section_at(page.page_number, y)
            chunks.extend(_table_chunks(doc_name, table, section, i, max_tokens))
    return chunks
