"""Document structure analysis: headings, running sections, financial statement types."""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

from core.models import PageContent

_STATEMENTS = [
    ("Cash Flow Statement", re.compile(r"cash\s+flows?\b", re.I)),
    ("Balance Sheet", re.compile(r"balance\s+sheet|statement\s+of\s+financial\s+position", re.I)),
    ("Profit and Loss Statement", re.compile(
        r"profit\s+(and|&)\s+loss|income\s+statement|statement\s+of\s+(comprehensive\s+)?income", re.I)),
    ("Notes to Accounts", re.compile(r"notes?\s+to\s+(the\s+)?(consolidated\s+|standalone\s+)?(financial\s+statements|accounts)", re.I)),
]


def detect_statement(text: str) -> str | None:
    """Return the financial statement type named in `text` (e.g. a heading), if any."""
    for name, rx in _STATEMENTS:
        if rx.search(text):
            return name
    return None


@dataclass
class Heading:
    page_number: int
    y: float
    text: str


def body_font_size(pages: list[PageContent]) -> float:
    sizes = []
    for p in pages:
        for b in p.blocks:
            if b["font_size"] > 0:
                sizes.extend([b["font_size"]] * max(1, len(b["text"]) // 20))
    return statistics.median(sizes) if sizes else 10.0


def is_heading(block: dict, body_size: float) -> bool:
    text = block["text"].strip()
    words = text.split()
    if not text or len(words) > 14 or len(text) > 120 or "\n" in text and len(text.splitlines()) > 2:
        return False
    if re.fullmatch(r"[\d\W]+", text):  # page numbers, rules, figures
        return False
    if text.endswith((".", ",", ";")):
        return False
    larger = block["font_size"] >= body_size * 1.15
    bold_caps = block["bold"] and (text.isupper() or len(words) <= 8)
    return larger or bold_caps


class SectionTracker:
    """Maps (page, y-position) to the heading in force, carrying sections across pages."""

    def __init__(self, pages: list[PageContent]):
        body = body_font_size(pages)
        self.headings: list[Heading] = []
        for p in pages:
            for b in p.blocks:
                if is_heading(b, body):
                    self.headings.append(Heading(p.page_number, b["bbox"][1],
                                                 " ".join(b["text"].split())))
        self.headings.sort(key=lambda h: (h.page_number, h.y))
        self._body = body

    def is_heading_block(self, block: dict) -> bool:
        return is_heading(block, self._body)

    def section_at(self, page_number: int, y: float) -> str:
        current = ""
        for h in self.headings:
            if (h.page_number, h.y) <= (page_number, y):
                current = h.text
            else:
                break
        return current or "Untitled section"
