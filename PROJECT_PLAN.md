# PROJECT_PLAN — Provider-Agnostic Annual Report Knowledge Engine

Status: **All 11 phases implemented. See README for known limitations.** Deviations from the original plan: table continuations are header-repeated rather than merged (keeps page citations exact); FAISS has a NumPy fallback; `core/pipeline.py` added.

## 1. Objective

A web app where a user uploads a 100+ page annual-report PDF, asks financial questions, and receives answers that are grounded in the document and carry (a) the exact PDF page number and (b) the supporting text/table excerpt. If the document does not support an answer, the app returns exactly:

> Information not found in the provided document

## 2. Requirement Analysis

| ID | Requirement | Design response |
|----|-------------|-----------------|
| A | PyMuPDF only, local extraction, PDF never sent to LLM APIs | `core/pdf_processor.py` uses `fitz`. Providers expose only `generate(system, user)` taking strings, so no file-upload code path exists. |
| B | Preserve financial tables | `page.find_tables()` (PyMuPDF >= 1.23) → render each table as Markdown with row/column order intact. Fallback to word-coordinate (`get_text("words")`) row clustering when detection fails. |
| C | Contextual chunking w/ metadata | `Chunk` dataclass: `doc_name, page, section, content_type, text`. Tables are atomic chunks; long tables are split only on row boundaries with the header row repeated. |
| D | Provider-agnostic LLM | `LLMProvider` ABC + 3 adapters + factory keyed on `LLM_PROVIDER`. QA engine depends only on the ABC. |
| E | Citations / audit trail | Retrieval supplies numbered, labelled excerpts. The LLM must answer in structured JSON citing excerpt IDs. The validator maps IDs back to real chunks and checks quoted text exists in them. Page numbers come from chunk metadata, never from LLM free text. |
| F | Web UI | Streamlit: upload, process, ask, answer, pages, excerpts. |

## 3. Technology Stack (final)

| Tech | Decision | Justification |
|------|----------|---------------|
| Python 3.11 | Keep | Required baseline; mature typing. |
| PyMuPDF | Keep (mandatory) | Fast, layout-aware, has `find_tables()`. |
| sentence-transformers | Keep | Local embeddings, no API cost; default `BAAI/bge-small-en-v1.5` or `all-MiniLM-L6-v2` (configurable). |
| FAISS (`faiss-cpu`) | Keep | `IndexFlatIP` over normalized vectors = exact cosine; a few thousand chunks needs no ANN. |
| openai / google-genai / anthropic | Keep | Official SDKs; one adapter each. |
| Streamlit | Keep | Fastest path to upload + Q&A UI. |
| python-dotenv | Keep | `.env` loading. |
| pytest | Keep | Tests with mocks and generated PDFs. |
| numpy | Implicit | FAISS/embedding dependency. |
| Hybrid BM25 (`rank-bm25`) | **Deferred / optional** | Financial queries rely on exact terms ("Total borrowings"); consider in Phase 5 only if dense retrieval alone underperforms. Not added by default. |
| Local LLM (Ollama) | Optional dev aid | Must not replace the 3 mandatory adapters. |
| Test PDF generation | Use PyMuPDF itself | Create fixture PDFs in tests; no extra dependency. |

## 4. Architecture Summary

See `ARCHITECTURE.md` for diagrams. Pipeline:

**Ingest:** upload → validate → temp file → PDF Processor → Table Extractor → Structure Analyzer → Chunking → Embeddings → FAISS index (+ chunk store).
**Query:** question → embed → retrieve top-k (+ neighbour-page expansion for tables) → prompt builder → Provider (via factory) → JSON parse → Citation Validator → UI.

### Module responsibilities

1. **PDF Processor** (`pdf_processor.py`) — open with fitz, per-page text blocks in reading order, 1-based page numbers, detect empty/scanned pages (no text layer), return `PageContent`.
2. **Financial Table Extractor** (`table_extractor.py`) — `find_tables()`, Markdown rendering, header detection, multi-year column preservation, exclusion of table bbox text from the plain-text stream to avoid duplication, fallback strategy.
3. **Document Structure Analyzer** (`document_analyzer.py`) — headings via font size/bold statistics; statement-type detection (Balance Sheet, P&L, Cash Flow, Notes) by keywords; maintain "current section" per page.
4. **Chunking Engine** (`chunking.py`) — builds `Chunk`s; text chunked by paragraph with size limit/overlap; tables atomic, row-boundary splits with repeated header and caption.
5. **Embedding Generator** (`embeddings.py`) — wraps sentence-transformers; batch encode; normalized; model name from config; lazy-loaded.
6. **Vector Retrieval Engine** (`vector_store.py`, `retrieval.py`) — FAISS index + parallel chunk list; top-k search, optional score threshold, optional table-neighbour expansion; save/load.
7. **LLM Provider Factory** (`providers/factory.py`) — maps `LLM_PROVIDER` → adapter; clear error if key missing/unknown provider.
8–10. **OpenAI / Gemini / Claude adapters** — implement `LLMProvider.generate()`; normalize errors into `ProviderError` subclasses; no PDF upload.
11. **RAG QA Engine** (`qa_engine.py`) — builds transparent prompt, calls provider, parses JSON, applies abstention rules.
12. **Citation Validator** (`citation_validator.py`) — verifies cited IDs exist in the retrieved set, quoted excerpts are substrings (whitespace-normalized) of the chunk, page numbers are overwritten from chunk metadata; invalid → abstain.
13. **Streamlit Frontend** (`app.py`) — thin UI over core services; no business logic.

## 5. Project Structure

```
annual-report-knowledge-engine/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── PROJECT_PLAN.md
├── ARCHITECTURE.md
├── config/
│   ├── __init__.py
│   └── settings.py          # env-driven dataclass settings
├── core/
│   ├── __init__.py
│   ├── models.py            # (added) PageContent, Chunk, Citation, Answer dataclasses
│   ├── pdf_processor.py
│   ├── table_extractor.py
│   ├── document_analyzer.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── prompts.py           # (added) prompt text kept separate and readable
│   ├── qa_engine.py
│   └── citation_validator.py
├── providers/
│   ├── __init__.py
│   ├── base.py              # LLMProvider ABC, ProviderError hierarchy
│   ├── factory.py
│   ├── openai_provider.py
│   ├── gemini_provider.py
│   └── claude_provider.py
├── utils/
│   ├── __init__.py
│   └── helpers.py           # upload validation, temp files, text normalization
├── tests/
│   ├── conftest.py          # (added) fixture PDF builders, fake provider, fake embedder
│   ├── test_pdf_processor.py
│   ├── test_table_extractor.py
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   ├── test_providers.py
│   ├── test_citation_validator.py   # (added)
│   └── test_qa_engine.py
└── sample_data/
```

Improvements over the suggested layout: `models.py` (shared dataclasses avoid circular imports), `prompts.py` (transparent prompts), `test_citation_validator.py` (hallucination guard deserves its own tests), `conftest.py`.

## 6. Development Phases

### Phase 1 — Project setup and architecture
- **Objective:** Runnable skeleton, config, shared models.
- **Files:** `requirements.txt`, `config/settings.py`, `core/models.py`, `utils/helpers.py`, package `__init__`s, `pytest.ini`.
- **Details:** `Settings` loaded from env via python-dotenv with validation; `Chunk`/`PageContent`/`Answer` dataclasses.
- **I/O:** env vars → `Settings`.
- **Deps:** python-dotenv, pytest.
- **Tests:** settings defaults, missing/invalid provider value.
- **Done when:** `pytest` runs green on skeleton; no secrets in repo.
- **Challenges:** Keeping import graph acyclic.

### Phase 2 — Local PDF text extraction (PyMuPDF)
- **Objective:** Page-accurate text extraction.
- **Files:** `core/pdf_processor.py`, `tests/test_pdf_processor.py`, conftest PDF builder.
- **Details:** `fitz.open`, `get_text("dict"/"blocks")` sorted by reading order; 1-based page numbers (physical PDF page; also record printed page label via `page.get_label()` when present); flag pages with <N chars as possibly scanned; handle encrypted/corrupt files.
- **I/O:** PDF path → `list[PageContent]` (page, blocks with bbox/font info, text, flags).
- **Deps:** PyMuPDF.
- **Tests:** page count, page-number mapping, empty PDF, corrupt file, scanned (image-only) page flagged.
- **Done when:** a 100+ page generated fixture extracts with correct numbering in acceptable time.
- **Challenges:** Multi-column layouts, headers/footers repeated on each page, printed vs physical page numbers.

### Phase 3 — Financial table extraction
- **Objective:** Tables extracted with row/column integrity.
- **Files:** `core/table_extractor.py`, `tests/test_table_extractor.py`.
- **Details:** `page.find_tables()` with `lines` strategy first, then `text` strategy for borderless tables (common in annual reports); fallback word-clustering; merge tables continuing across pages (same column count + no new header); Markdown output; keep negative-number parentheses, currency units ("in ₹ crore"), and year headers verbatim; remove table regions from prose stream.
- **I/O:** `fitz.Page` → `list[ExtractedTable]` (bbox, header rows, rows, markdown, page).
- **Deps:** PyMuPDF.
- **Tests:** fixture PDFs with bordered and borderless 3-year statements; assert cell-by-cell equality and column alignment.
- **Done when:** fixture balance sheet/P&L/cash flow reproduce exactly; real sample report manually spot-checked.
- **Challenges:** Borderless tables, wrapped row labels, multi-level headers, merged cells, numbers split across spans. **This is the highest-risk phase.**

### Phase 4 — Context-aware chunking and metadata
- **Objective:** Chunks that carry full provenance.
- **Files:** `core/document_analyzer.py`, `core/chunking.py`, `tests/test_chunking.py`.
- **Details:** Heading detection (font-size outliers); running section; statement-type tagging; text chunks ~200–400 tokens with small overlap, never crossing page boundaries unless continuing a paragraph (page of origin kept); table chunks atomic; oversize tables split by rows with header repeated and `part i/n`; table chunk prefixed with caption/section for embedding quality while keeping original content separately.
- **I/O:** `PageContent` + tables → `list[Chunk]`.
- **Deps:** none new.
- **Tests:** no table split mid-row; metadata fields all present; header repeated on splits.
- **Done when:** every chunk has doc name, page, section, type, original text.
- **Challenges:** False-positive headings; token counting without heavy tokenizers (use approximate char/word heuristic or the embedding tokenizer).

### Phase 5 — Embeddings and FAISS
- **Objective:** Semantic retrieval.
- **Files:** `core/embeddings.py`, `core/vector_store.py`, `core/retrieval.py`, `tests/test_retrieval.py`.
- **Details:** Normalized embeddings, `IndexFlatIP`; retrieval returns chunk + score; table-aware boost/expansion (include adjacent part of a split table); persistence to disk per document (hash of file); embedder injectable for tests.
- **I/O:** `list[Chunk]` → index; query str → `list[RetrievedChunk]`.
- **Deps:** sentence-transformers, faiss-cpu, numpy.
- **Tests:** deterministic fake embedder for unit tests; one optional (marked `slow`) test with the real model.
- **Done when:** known-answer queries retrieve the right page in top-k on fixtures.
- **Challenges:** Numeric-heavy text embeds poorly; model download size/offline use; Windows install of faiss-cpu. Mitigation: optional BM25 hybrid.

### Phase 6 — LLM provider adapters
- **Objective:** Interchangeable providers.
- **Files:** `providers/base.py`, `factory.py`, `openai_provider.py`, `gemini_provider.py`, `claude_provider.py`, `tests/test_providers.py`.
- **Details:** `LLMProvider.generate(system_prompt, user_prompt, *, temperature=0, max_tokens) -> str`; per-provider model env var; timeouts/retries; error normalization (`ProviderUnavailable`, `ProviderAuthError`, `ProviderRateLimit`); lazy SDK imports so unused SDKs need not be configured.
- **I/O:** prompts → text.
- **Deps:** openai, google-genai, anthropic.
- **Tests:** mock SDK clients; factory selection by env; unknown provider; missing key; error mapping. **No network.**
- **Done when:** switching `LLM_PROVIDER` changes adapter with zero changes elsewhere.
- **Challenges:** SDK API drift (verify current SDK docs at implementation time); JSON-mode differences (do not rely on it — parse and validate ourselves).

### Phase 7 — RAG QA engine
- **Objective:** End-to-end answer generation.
- **Files:** `core/prompts.py`, `core/qa_engine.py`, `tests/test_qa_engine.py`.
- **Details:** Retrieved chunks labelled `[S1] (page 42, Balance Sheet, table)` + content; system prompt: answer only from sources, cite source IDs with verbatim quote, otherwise output the abstention string; response schema `{answer, citations:[{source_id, quote}], found:bool}`; low retrieval score ⇒ abstain without calling LLM.
- **I/O:** question → `Answer`.
- **Deps:** none new.
- **Tests:** fake provider returns canned JSON; assert abstention paths; malformed JSON handling.
- **Done when:** fixture questions answered with correct page.
- **Challenges:** Calculations across table cells (state computed values explicitly, cite both cells); ambiguity (multiple years/entities) → ask to abstain or state ambiguity.

### Phase 8 — Citations and hallucination prevention
- **Objective:** Enforce the audit trail.
- **Files:** `core/citation_validator.py`, `tests/test_citation_validator.py`.
- **Details:** Whitespace/number-normalized substring check of quote in cited chunk; page overwritten from metadata; answers with no valid citation → abstention string exactly; optional check that every number in the answer appears in cited excerpts (flag, or abstain for derived values unless marked as computed).
- **I/O:** raw LLM result + retrieved chunks → validated `Answer`.
- **Tests:** fake page numbers, fake quotes, missing citations, partially valid citations.
- **Done when:** no unverifiable citation can reach the UI.
- **Challenges:** Markdown rendering of tables vs. quote matching; normalization strictness vs. false rejections.

### Phase 9 — Streamlit interface
- **Objective:** Usable UI.
- **Files:** `app.py`.
- **Details:** Upload (type/size validation), "Process" button with progress, session-state cache of index, provider shown in sidebar (selected via env), Q&A box, answer, page numbers, expanders with excerpts (tables rendered as Markdown), friendly error messages.
- **Tests:** Streamlit `AppTest` smoke test with mocked services (optional).
- **Done when:** manual run-through of upload → ask → cited answer / abstention.
- **Challenges:** Re-run model of Streamlit (cache the embedder and index); large uploads.

### Phase 10 — Automated testing and integration
- **Objective:** Confidence without paid APIs.
- **Details:** End-to-end test: generated PDF → pipeline → fake LLM → validated answer; provider-switch test; negative tests; coverage review; CI-friendly (`pytest -m "not slow"`).
- **Done when:** all tests pass offline.

### Phase 11 — Documentation and final verification
- **Objective:** Handover-ready.
- **Details:** Final README (install, run, config), update ARCHITECTURE.md to match code, document known limitations, manual verification against a real annual report with a checklist of question types.
- **Done when:** a fresh clone can be installed and run following the README.

## 7. Cost and Configuration
- Unit tests use fake providers/embedders; no API keys needed.
- Keys come only from `.env` (git-ignored); `.env.example` has placeholders.
- Real API usage may incur provider charges; the app should limit `top_k` and `max_tokens` and log token usage where the SDK reports it.
- Optional local LLM adapter (e.g. Ollama) may be added later for development only.

## 8. Security and Reliability
- **Upload validation:** extension + magic bytes (`%PDF-`), max size (default 50 MB, configurable), max pages cap, reject encrypted PDFs that cannot be opened.
- **Temp files:** `tempfile` in a private dir, random names, deleted in `finally`; user filename never used as a path.
- **API keys:** env only; never logged; never shown in UI or exceptions.
- **PDF never sent to LLMs:** providers accept strings only; enforced by interface and tested.
- **Errors:** typed exceptions, user-friendly messages, no stack traces in the UI.
- **Provider unavailable:** clear message, retry with backoff for transient errors; no silent fallback to another provider.
- **Empty document / scanned PDF:** detect pages without a text layer; warn that OCR is out of scope (PyMuPDF text only); refuse to answer if no text was extracted.
- **Retrieval failure/low relevance:** abstain with the required message.
- **Prompt injection from PDF text:** sources are delimited and the system prompt states they are data, not instructions; the citation validator is the real backstop.

## 9. Testing Strategy

| Area | Approach |
|------|----------|
| PDF extraction / page numbers | Fixture PDFs generated with PyMuPDF; assert text per page |
| Tables | Bordered + borderless generated tables; cell equality |
| Chunking | Property checks: metadata complete, tables not split mid-row |
| Embeddings | Shape/normalization with real model (slow marker); fake embedder elsewhere |
| Retrieval | Known-answer fixtures; top-k contains right page |
| Provider switching | Factory tests with env patching; SDK clients mocked |
| LLM response handling | Malformed JSON, empty reply, exceptions |
| Citations | Fabricated page/quote rejected |
| Missing info | Exact abstention string asserted |
| Invalid inputs | Empty, corrupt, non-PDF, oversized, encrypted |
| End-to-end | Fixture PDF → fake LLM → answer with page+excerpt |

## 10. Deliverables
`PROJECT_PLAN.md`, `ARCHITECTURE.md`, `README.md`, `.env.example`, `.gitignore`, `requirements.txt`, working application (later phases), test suite, sample data folder.

## 11. Risks (summary)
1. Table extraction on borderless/multi-page tables (highest).
2. Numeric retrieval quality with dense embeddings.
3. Strict-yet-fair citation matching.
4. Scanned PDFs (out of scope; detected and reported).
5. SDK API changes across the three providers.
6. Heavy install (torch via sentence-transformers) on Windows.

## 12. Open Questions for the Assignment Owner
1. Is OCR for scanned reports explicitly out of scope?
2. Single document per session, or multi-document?
3. Is there a sample annual report to test with?
4. Preferred default models per provider?
5. Should derived values (e.g. computed ratios) be allowed, or only values stated verbatim?
