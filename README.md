# Provider-Agnostic Annual Report Knowledge Engine

Upload a corporate annual report PDF (100+ pages), ask financial questions, and get answers
grounded in the document, each with the **exact PDF page number** and the **supporting text or
table excerpt**. If the document does not support an answer the app replies exactly:

> Information not found in the provided document

## How it works
1. **Local extraction** with PyMuPDF (`import pymupdf`, formerly `fitz`). The PDF is never sent to
   OpenAI, Gemini or Claude, only short extracted excerpts are.
2. **Tables** are detected with `find_tables()` (ruled, then borderless, then a word-clustering
   fallback) and stored as Markdown with row/column order and figures kept verbatim.
3. **Chunks** carry document name, page, section heading, content type and original text. Tables
   are never split mid-row.
4. **Retrieval**: local sentence-transformers embeddings + FAISS (exact cosine) with a light
   keyword rerank.
5. **LLM**: OpenAI, Gemini or Claude, chosen by `LLM_PROVIDER`. Prompts are plain strings in
   `core/prompts.py`; no agent framework.
6. **Citation validator**: pages and excerpts come from stored chunk metadata. Quotes must occur
   in the cited chunk, and numbers in the answer must appear in cited text (unless declared as
   computed). Anything unverifiable becomes the abstention message.

See [ARCHITECTURE.md](ARCHITECTURE.md) and [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # then set LLM_PROVIDER, the matching API key and model
streamlit run app.py
```
Only the selected provider's key and model are needed. The first run downloads the embedding model.
**Real API calls may incur provider charges.** Google's Gemini API offers a free tier (check
current limits).

## Tests
```bash
pytest
```
Tests need no API keys and no network: PDFs are generated locally, the embedder is a
deterministic fake, and LLM providers/SDK clients are mocked.

## Project layout
```
app.py                Streamlit UI (thin)
config/settings.py    env-driven Settings
core/                 pdf_processor, table_extractor, document_analyzer, chunking, embeddings,
                      vector_store, retrieval, prompts, qa_engine, citation_validator, pipeline
providers/            base (ABC + errors), factory, openai / gemini / claude adapters
utils/helpers.py      upload validation, safe temp files, text normalisation
tests/                unit + integration tests
```

## Security and reliability
- Upload checks: PDF signature, size limit (`MAX_UPLOAD_MB`), page limit (`MAX_PAGES`),
  password-protected files rejected.
- Temp files: random private names, removed after processing; user filenames never used as paths.
- API keys only from `.env`/environment, hidden from logs and error messages.
- Provider outages and rate limits raise clear errors (transient ones are retried); they are not
  reported as "not in document".

## Known limitations
- **Scanned PDFs**: pages without a text layer are skipped and reported; OCR is not supported.
- **Table quality** depends on the PDF; exotic layouts (merged cells, multi-level headers) may
  extract imperfectly. Always check the excerpt shown with each answer.
- **Multi-column pages**: text blocks are ordered top-to-bottom, left-to-right, which can
  interleave columns.
- One document per session.
- **Not yet validated on a real annual report.** Development used generated PDFs only. Try a real
  report and review table extraction before relying on it.
- On locked-down machines the native libraries FAISS and sentence-transformers may be blocked;
  FAISS has an automatic NumPy fallback, the embedding model does not.
