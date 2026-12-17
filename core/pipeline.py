"""Ingestion pipeline: validated upload bytes -> searchable, citable index. All local."""
from __future__ import annotations

from dataclasses import dataclass, field

from config.settings import Settings
from core.chunking import build_chunks
from core.embeddings import Embedder
from core.pdf_processor import ensure_has_text, extract_pages, scanned_pages
from core.retrieval import Retriever
from core.table_extractor import extract_tables
from core.vector_store import VectorStore
from utils.helpers import safe_display_name, temp_pdf, validate_pdf_upload


@dataclass
class IndexedDocument:
    doc_name: str
    store: VectorStore
    num_pages: int
    num_tables: int
    num_chunks: int
    scanned_pages: list[int] = field(default_factory=list)


def ingest_pdf(data: bytes, filename: str, settings: Settings, embedder: Embedder) -> IndexedDocument:
    """Validate, extract text + tables locally, chunk, embed, index.
    Raises InvalidUploadError / PDFExtractionError / EmbeddingUnavailableError (user-safe)."""
    validate_pdf_upload(data, settings.max_upload_bytes)
    doc_name = safe_display_name(filename)
    with temp_pdf(data) as path:
        pages = extract_pages(path, settings.max_pages)
        ensure_has_text(pages)
        scanned = scanned_pages(pages)
        tables = extract_tables(path, settings.max_pages, skip_pages=set(scanned))
    chunks = build_chunks(doc_name, pages, tables, settings.chunk_max_tokens,
                          settings.chunk_overlap_tokens)
    store = VectorStore()
    store.build(chunks, embedder.encode([c.embedding_text for c in chunks]))
    return IndexedDocument(doc_name, store, len(pages), sum(len(v) for v in tables.values()),
                           len(chunks), scanned)


def make_retriever(doc: IndexedDocument, settings: Settings, embedder: Embedder) -> Retriever:
    return Retriever(embedder, doc.store, settings.top_k, settings.min_retrieval_score)
