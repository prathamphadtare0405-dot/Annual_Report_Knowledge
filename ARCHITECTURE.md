# ARCHITECTURE

Status: **Implemented (Phases 1-11). Verified with generated PDFs and mocked providers; not yet validated on a real annual report.**

## 1. Principles
- Local-first extraction: PyMuPDF only; the PDF never leaves the machine. LLMs see only extracted excerpts as plain text.
- Provenance everywhere: each chunk carries document, page, section, type.
- One seam for providers: `LLMProvider` ABC. Retrieval and QA logic never import an SDK.
- Transparent prompts: plain strings in `core/prompts.py`; no agent frameworks.
- Don't trust the LLM for citations: pages and excerpts are verified against stored chunks.

## 2. Component Overview

```
 ┌──────────────┐
 │ Streamlit UI │ app.py
 └──────┬───────┘
        │ upload / question
        ▼
 ┌──────────────────────────── Ingestion ────────────────────────────┐
 │ utils.helpers (validate, temp file)                               │
 │      │                                                            │
 │      ▼                                                            │
 │ PDF Processor ──► Table Extractor ──► Document Analyzer           │
 │ (fitz pages)      (find_tables→MD)    (headings, statement type)  │
 │                         │                    │                    │
 │                         └──────┬─────────────┘                    │
 │                                ▼                                  │
 │                         Chunking Engine ──► list[Chunk]           │
 │                                │                                  │
 │                                ▼                                  │
 │                    Embedding Generator ──► FAISS Vector Store     │
 └───────────────────────────────────────────────────────────────────┘

 ┌──────────────────────────── Question flow ────────────────────────┐
 │ question ─► Embedding ─► Retrieval (top-k + table neighbours)     │
 │                               │                                   │
 │                               ▼                                   │
 │                       QA Engine (prompt builder)                  │
 │                               │                                   │
 │                  Provider Factory ◄── LLM_PROVIDER                │
 │                   │        │       │                              │
 │               OpenAI    Gemini   Claude   (adapters)              │
 │                               │ raw JSON text                     │
 │                               ▼                                   │
 │                      Citation Validator                           │
 │                               │                                   │
 │                  Answer{text, citations[page, excerpt]}           │
 │                      or "Information not found in the             │
 │                      provided document"                           │
 └───────────────────────────────────────────────────────────────────┘
```

## 3. Components

| # | Module | Responsibility | Input → Output |
|---|--------|----------------|----------------|
| 1 | `core/pdf_processor.py` | Open PDF with PyMuPDF, per-page blocks in reading order, 1-based page numbers, scanned-page detection | path → `list[PageContent]` |
| 2 | `core/table_extractor.py` | Detect tables, keep row/column structure, render Markdown, merge continued tables | `fitz.Page` → `list[ExtractedTable]` |
| 3 | `core/document_analyzer.py` | Headings, running section, statement type (BS/P&L/CF/Notes) | `PageContent` → section annotations |
| 4 | `core/chunking.py` | Build chunks with metadata; tables atomic, split only on row boundaries | pages+tables → `list[Chunk]` |
| 5 | `core/embeddings.py` | sentence-transformers wrapper, normalized vectors | texts → ndarray |
| 6 | `core/vector_store.py`, `core/retrieval.py` | FAISS `IndexFlatIP`, search, persistence, neighbour expansion | query → `list[RetrievedChunk]` |
| 7 | `providers/factory.py` | Select adapter from `LLM_PROVIDER` | settings → `LLMProvider` |
| 8–10 | `providers/*_provider.py` | Wrap official SDKs; map errors | prompts → text |
| 11 | `core/qa_engine.py` + `core/prompts.py` | Build prompt with labelled sources, call provider, parse JSON, abstain rules | question → `Answer` |
| 12 | `core/citation_validator.py` | Verify source IDs, quotes, overwrite pages from metadata | raw result + chunks → validated `Answer` |
| 13 | `app.py` | UI only | user events ↔ services |
| – | `config/settings.py` | Env-driven configuration | env → `Settings` |
| – | `core/models.py` | Shared dataclasses | – |

## 4. Core Data Models

```
PageContent   : page_number:int, text:str, blocks:list, has_text_layer:bool
ExtractedTable: page_number:int, bbox, header_rows, rows, markdown:str
Chunk         : id, doc_name, page_number, section, content_type("text"|"table"), text, part:(i,n)|None
RetrievedChunk: chunk, score
Citation      : source_id, page_number, excerpt, quote, section, content_type, doc_name   # all verified
Answer        also has: computed:bool
Answer        : text, citations:list[Citation], found:bool
```

## 5. Provider Interface

```python
class LLMProvider(ABC):
    name: str
    def generate(self, system_prompt: str, user_prompt: str, *,
                 temperature: float = 0.0, max_tokens: int = 1024) -> str: ...
```
Strings in, string out: no file parameters exist, so the PDF cannot be uploaded to a provider by design. Adapters raise `ProviderAuthError`, `ProviderRateLimitError`, `ProviderUnavailableError`.

## 6. Table Strategy
1. `page.find_tables()` (ruled lines) → 2. `find_tables(strategy="text")` for borderless → 3. word-coordinate row clustering fallback.
Output stored as Markdown with units and year headers intact; table bounding boxes are removed from the prose stream. A table continuing on the next page is NOT merged (so each row keeps its true page number); instead the previous header row is repeated so it is self-contained. Oversize tables split by rows with the header repeated, and retrieval adds sibling parts.

## 7. Grounding & Citation Flow
1. Prompt lists sources as `[S1] page 42 · Balance Sheet · table` followed by content.
2. LLM must return JSON: `{"found": bool, "answer": str, "citations": [{"source_id": "S1", "quote": "..."}]}`.
3. Validator: source ID ∈ retrieved set; normalized quote is a substring of that chunk; page taken from chunk metadata.
4. If `found` is false, parsing fails, or no citation survives → return exactly `Information not found in the provided document`.
5. Retrieval below the score threshold abstains before any LLM call.

## 8. Configuration (see `.env.example`)
`LLM_PROVIDER` ∈ {openai, gemini, claude}; per-provider API key and model; embedding model; chunk size; top-k; max upload MB.

## 9. Error Handling Matrix

| Condition | Behaviour |
|-----------|-----------|
| Not a PDF / too large / corrupt / encrypted | Rejected at upload with clear message |
| No extractable text (scanned) | Warn: OCR not supported; block Q&A |
| Provider key missing / unknown provider | Startup/config error message |
| Provider down / rate-limited | Typed error, retry transient, user message |
| Irrelevant retrieval | Abstention message |
| Invalid LLM JSON | One retry, then abstain |
| Invalid citation | Answer rejected → abstain |

## 10. Implementation notes
- `core/pipeline.py` wires ingestion (validate -> temp file -> extract -> tables -> chunks -> embed -> index).
- Vector store uses FAISS `IndexFlatIP`; if FAISS cannot be imported a NumPy implementation with identical results is used.
- Chunks never span pages; heading-only chunks are dropped.
- Retrieval = dense score + 0.2 x keyword overlap, threshold `MIN_RETRIEVAL_SCORE`; below it the LLM is not called.
- The JSON reply is retried once if unparseable, then the app abstains.
