"""Streamlit UI: upload -> process -> ask -> answer with page numbers and excerpts.
Thin layer only; all logic lives in core/ and providers/."""
from __future__ import annotations

import streamlit as st

from config.settings import ConfigError, Settings
from core.embeddings import EmbeddingUnavailableError, create_embedder
from core.models import ABSTENTION_MESSAGE
from core.pdf_processor import PDFExtractionError
from core.pipeline import ingest_pdf, make_retriever
from core.qa_engine import QAEngine
from providers.base import ProviderError
from providers.factory import create_provider
from utils.helpers import InvalidUploadError

st.set_page_config(page_title="Annual Report Knowledge Engine", layout="wide")


@st.cache_resource
def _cached_embedder(backend: str, model: str, gemini_model: str, gemini_key: str):
    return create_embedder(Settings.from_env())


def get_embedder(settings: Settings):
    return _cached_embedder(settings.embedding_backend, settings.embedding_model,
                            settings.gemini_embedding_model, settings.gemini_api_key)


def render_citation(c) -> None:
    label = f"Page {c.page_number} - {c.section} ({c.content_type})"
    with st.expander(label, expanded=True):
        st.caption(f"{c.doc_name} - source {c.source_id}")
        st.markdown(f"**Quoted:** {c.quote}")
        if c.content_type == "table":
            st.markdown(c.excerpt)
        else:
            st.text(c.excerpt)


def main() -> None:
    st.title("Annual Report Knowledge Engine")
    try:
        settings = Settings.from_env()
    except ConfigError as exc:
        st.error(f"Configuration problem: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Configuration")
        st.write(f"LLM provider: **{settings.llm_provider}**")
        st.write(f"Model: `{settings.active_model() or 'not set'}`")
        st.write("API key: " + ("configured" if settings.active_api_key() else "**missing**"))
        st.write(f"Embeddings: **{settings.embedding_backend}**")
        if settings.embedding_backend == "gemini":
            st.caption("Gemini embeddings send extracted text chunks (not the PDF) to Google.")
        st.caption("Change the provider with LLM_PROVIDER in .env. "
                   "Only extracted excerpts are sent to the provider, never the PDF. "
                   "API usage may incur provider charges.")

    upload = st.file_uploader("Upload an annual report (PDF)", type=["pdf"])
    if upload is not None and st.button("Process document", type="primary"):
        with st.spinner("Extracting text and tables locally, then indexing..."):
            try:
                doc = ingest_pdf(upload.getvalue(), upload.name, settings,
                                 get_embedder(settings))
                st.session_state["doc"] = doc
            except (InvalidUploadError, PDFExtractionError, EmbeddingUnavailableError) as exc:
                st.session_state.pop("doc", None)
                st.error(str(exc))
            except Exception:
                st.session_state.pop("doc", None)
                st.error("Something went wrong while processing the document.")

    doc = st.session_state.get("doc")
    if doc is None:
        st.info("Upload a PDF and click **Process document** to begin.")
        return

    st.success(f"Ready: {doc.doc_name} - {doc.num_pages} pages, {doc.num_tables} tables, "
               f"{doc.num_chunks} chunks")
    if doc.scanned_pages:
        shown = ", ".join(map(str, doc.scanned_pages[:20]))
        st.warning(f"{len(doc.scanned_pages)} page(s) have no text layer and were skipped "
                   f"(OCR is not supported): {shown}")

    question = st.text_input("Ask a financial question about this report")
    if st.button("Ask") and question.strip():
        try:
            provider = create_provider(settings)
            engine = QAEngine(make_retriever(doc, settings, get_embedder(settings)),
                              provider, settings.llm_temperature, settings.llm_max_tokens)
            with st.spinner("Searching the report and generating a grounded answer..."):
                answer = engine.ask(question)
        except ProviderError as exc:
            st.error(f"The language model provider could not answer: {exc}")
            return
        except EmbeddingUnavailableError as exc:
            st.error(str(exc))
            return
        except Exception:
            st.error("Something went wrong while answering the question.")
            return

        if not answer.found:
            st.warning(ABSTENTION_MESSAGE)
            return
        st.subheader("Answer")
        st.write(answer.text)
        if answer.computed:
            st.caption("This value was calculated from the cited figures.")
        st.subheader("Sources")
        for c in answer.citations:
            render_citation(c)


main()
