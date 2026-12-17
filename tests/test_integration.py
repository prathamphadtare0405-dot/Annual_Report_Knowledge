"""End-to-end: generated PDF -> ingest -> retrieve -> fake LLM -> verified answer."""
import json

import pymupdf
import pytest

from config.settings import Settings
from core.models import ABSTENTION_MESSAGE
from core.pdf_processor import PDFExtractionError
from core.pipeline import ingest_pdf, make_retriever
from core.qa_engine import QAEngine
from providers.base import LLMProvider
from utils.helpers import InvalidUploadError

XS = [72, 250, 350, 450, 550]
BS = [["(Rs in crore)", "FY 2024", "FY 2023"],
      ["Total assets", "12,345.6", "10,987.1"],
      ["Total borrowings", "1,000", "900"]]
PL = [["(Rs in crore)", "FY 2024", "FY 2023"],
      ["Revenue from operations", "5,000", "4,500"],
      ["Net profit", "(450.2)", "300.0"]]


def draw(page, rows, y0=100):
    for i, r in enumerate(rows):
        y = y0 + i * 22
        for x, c in zip(XS, r):
            page.insert_text((x + 3, y + 15), c, fontsize=10)
        page.draw_line((72, y), (550, y))
    yb = y0 + len(rows) * 22
    page.draw_line((72, yb), (550, yb))
    for x in XS:
        page.draw_line((x, y0), (x, yb))


@pytest.fixture
def report_bytes(tmp_path):
    doc = pymupdf.open()
    for i in range(1, 9):
        pg = doc.new_page()
        if i == 5:
            pg.insert_text((72, 60), "Consolidated Balance Sheet", fontsize=16)
            draw(pg, BS)
        elif i == 6:
            pg.insert_text((72, 60), "Statement of Profit and Loss", fontsize=16)
            draw(pg, PL)
        else:
            pg.insert_text((72, 60), f"Chairman Letter {i}", fontsize=16)
            pg.insert_text((72, 100), f"General narrative text for page {i} about community work.", fontsize=10)
    return doc.tobytes()


class Scripted(LLMProvider):
    name = "scripted"

    def __init__(self, fn):
        super().__init__("k", "m", max_retries=0)
        self.fn, self.last_user = fn, None

    def _complete(self, s, u, t, m):
        self.last_user = u
        return json.dumps(self.fn(u))

    def _map_error(self, exc):
        return exc


def settings():
    return Settings.from_env(env={"MIN_RETRIEVAL_SCORE": "0.1", "TOP_K": "4"})


def test_full_flow_cites_exact_page_and_table_row(report_bytes, embedder):
    s = settings()
    doc = ingest_pdf(report_bytes, "../../Annual 2024.pdf", s, embedder)
    assert doc.doc_name == "Annual 2024.pdf" and doc.num_pages == 8 and doc.num_tables == 2

    def llm(prompt):
        # behave like a faithful model: find the source containing the row
        sid = next(line[1:line.index("]")] for line in prompt.splitlines()
                   if line.startswith("[S") and "Profit and Loss" in line and "| table" in line)
        return {"found": True, "answer": "Net profit was (450.2) in FY 2024.", "computed": False,
                "citations": [{"source_id": sid, "quote": "Net profit | (450.2) | 300.0"}]}

    engine = QAEngine(make_retriever(doc, s, embedder), Scripted(llm))
    ans = engine.ask("What was the net profit in the statement of profit and loss?")
    assert ans.found
    assert ans.citations[0].page_number == 6
    assert "| Net profit | (450.2) | 300.0 |" in ans.citations[0].excerpt


def test_figure_not_in_document_abstains(report_bytes, embedder):
    s = settings()
    doc = ingest_pdf(report_bytes, "a.pdf", s, embedder)
    llm = Scripted(lambda p: {"found": True, "answer": "Dividend per share was 45.", "computed": False,
                              "citations": [{"source_id": "S1", "quote": "dividend per share 45"}]})
    ans = QAEngine(make_retriever(doc, s, embedder), llm).ask("What dividend per share was paid?")
    assert ans.text == ABSTENTION_MESSAGE


def test_invalid_inputs(embedder):
    s = settings()
    with pytest.raises(InvalidUploadError):
        ingest_pdf(b"not a pdf", "x.pdf", s, embedder)
    with pytest.raises(InvalidUploadError):
        ingest_pdf(b"", "x.pdf", s, embedder)
    with pytest.raises(PDFExtractionError):
        ingest_pdf(b"%PDF-1.4 garbage", "x.pdf", s, embedder)


def test_scanned_only_pdf_rejected(embedder):
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pix.clear_with(180)
    page.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pix)
    with pytest.raises(PDFExtractionError, match="scanned"):
        ingest_pdf(doc.tobytes(), "scan.pdf", settings(), embedder)


def test_oversize_upload_rejected(embedder):
    s = Settings.from_env(env={"MAX_UPLOAD_MB": "1"})
    with pytest.raises(InvalidUploadError):
        ingest_pdf(b"%PDF-" + b"0" * (2 * 1024 * 1024), "big.pdf", s, embedder)


def test_provider_switch_needs_no_pipeline_change(report_bytes, embedder):
    """Same retriever/engine code runs with any LLMProvider implementation."""
    s = settings()
    doc = ingest_pdf(report_bytes, "a.pdf", s, embedder)
    retriever = make_retriever(doc, s, embedder)
    for _ in range(2):
        prov = Scripted(lambda p: {"found": False, "answer": "", "citations": []})
        assert not QAEngine(retriever, prov).ask("total borrowings").found
