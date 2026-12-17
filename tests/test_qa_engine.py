import json

import pytest

from core.models import ABSTENTION_MESSAGE, Chunk
from core.prompts import SYSTEM_PROMPT, build_user_prompt
from core.qa_engine import QAEngine
from core.retrieval import Retriever
from core.vector_store import VectorStore
from providers.base import LLMProvider, ProviderUnavailableError

TABLE = "| Particulars | FY24 | FY23 |\n|---|---|---|\n| Total borrowings | 1,200 | 1,100 |"
CHUNKS = [
    Chunk("p40-t1", "r.pdf", 40, "Consolidated Balance Sheet", "table", TABLE),
    Chunk("p7-x1", "r.pdf", 7, "Overview", "text", "The group employs people across many plants."),
]


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, replies):
        super().__init__("k", "m", max_retries=0)
        self.replies = list(replies)
        self.calls = []

    def _complete(self, system_prompt, user_prompt, temperature, max_tokens):
        self.calls.append((system_prompt, user_prompt))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)

    def _map_error(self, exc):
        return exc


GOOD = {"found": True, "answer": "Total borrowings were 1,200 in FY24.", "computed": False,
        "citations": [{"source_id": "S1", "quote": "Total borrowings | 1,200 | 1,100"}]}


@pytest.fixture
def engine_factory(embedder):
    def make(replies):
        store = VectorStore()
        store.build(CHUNKS, embedder.encode([c.embedding_text for c in CHUNKS]))
        provider = FakeProvider(replies)
        return QAEngine(Retriever(embedder, store, top_k=2, min_score=0.2), provider), provider
    return make


def test_end_to_end_cited_answer(engine_factory):
    engine, provider = engine_factory([GOOD])
    ans = engine.ask("What were the total borrowings in FY24?")
    assert ans.found and "1,200" in ans.text
    c = ans.citations[0]
    assert c.page_number == 40 and "| Total borrowings | 1,200 | 1,100 |" in c.excerpt
    system, user = provider.calls[0]
    assert "page 40" in user and "SOURCES" in user and system == SYSTEM_PROMPT


def test_only_text_is_sent_to_provider(engine_factory):
    engine, provider = engine_factory([GOOD])
    engine.ask("total borrowings FY24")
    assert all(isinstance(x, str) for x in provider.calls[0])
    assert "%PDF" not in provider.calls[0][1]


def test_llm_says_not_found(engine_factory):
    engine, _ = engine_factory([{"found": False, "answer": "x", "citations": []}])
    assert engine.ask("total borrowings").text == ABSTENTION_MESSAGE


def test_irrelevant_question_skips_llm(engine_factory):
    engine, provider = engine_factory([])
    assert engine.ask("zebra quantum xylophone").text == ABSTENTION_MESSAGE
    assert provider.calls == []


def test_empty_question(engine_factory):
    engine, provider = engine_factory([])
    assert not engine.ask("   ").found and provider.calls == []


def test_hallucinated_citation_blocked(engine_factory):
    bad = dict(GOOD, citations=[{"source_id": "S1", "quote": "Total borrowings | 5,555 | 1,100"}])
    engine, _ = engine_factory([bad])
    assert engine.ask("total borrowings FY24").text == ABSTENTION_MESSAGE


def test_malformed_json_retried_once(engine_factory):
    engine, provider = engine_factory(["I think it is 1,200", GOOD])
    assert engine.ask("total borrowings FY24").found
    assert len(provider.calls) == 2 and "not valid JSON" in provider.calls[1][1]


def test_malformed_json_twice_abstains(engine_factory):
    engine, provider = engine_factory(["nope", "still nope"])
    assert engine.ask("total borrowings FY24").text == ABSTENTION_MESSAGE
    assert len(provider.calls) == 2


def test_provider_outage_propagates(engine_factory):
    engine, _ = engine_factory([ProviderUnavailableError("down")])
    with pytest.raises(ProviderUnavailableError):
        engine.ask("total borrowings FY24")


def test_prompt_structure():
    from core.models import RetrievedChunk
    p = build_user_prompt("Q?", [RetrievedChunk(CHUNKS[0], 1.0)])
    assert "[S1] page 40 | section: Consolidated Balance Sheet | table" in p and "Q?" in p
