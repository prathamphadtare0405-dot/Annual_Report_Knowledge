"""Shared data models. Pure dataclasses, no logic, no heavy imports."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

ABSTENTION_MESSAGE = "Information not found in the provided document"

ContentType = Literal["text", "table"]


@dataclass
class PageContent:
    """Extracted content of one PDF page. `page_number` is 1-based (physical page)."""
    page_number: int
    text: str
    blocks: list = field(default_factory=list)
    has_text_layer: bool = True
    page_label: Optional[str] = None  # printed page label, if the PDF defines one


@dataclass
class ExtractedTable:
    page_number: int
    rows: list[list[str]]
    markdown: str
    header_rows: int = 1
    bbox: Optional[tuple[float, float, float, float]] = None


@dataclass
class Chunk:
    id: str
    doc_name: str
    page_number: int
    section: str
    content_type: ContentType
    text: str  # original extracted content
    part: Optional[tuple[int, int]] = None  # (i, n) when a large table is split

    @property
    def embedding_text(self) -> str:
        """Text used for embedding: original content prefixed with its section for context."""
        return f"{self.section}\n{self.text}"


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class Citation:
    """Only ever built by the citation validator from verified data."""
    source_id: str
    page_number: int   # taken from chunk metadata, never from LLM text
    excerpt: str       # the real extracted chunk content (text or Markdown table)
    quote: str = ""    # the LLM-quoted phrase, verified to occur inside `excerpt`
    section: str = ""
    content_type: str = "text"
    doc_name: str = ""


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    found: bool = True
    computed: bool = False  # value derived from cited figures rather than quoted verbatim

    @classmethod
    def abstain(cls) -> "Answer":
        return cls(text=ABSTENTION_MESSAGE, citations=[], found=False)
