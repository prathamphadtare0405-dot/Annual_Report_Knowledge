import numpy as np
import pytest

from core.models import Chunk
from core.retrieval import Retriever
from core.vector_store import VectorStore, VectorStoreError


def chunk(i, page, text, section="Sec", ctype="text", part=None, cid=None):
    return Chunk(id=cid or f"p{page}-x{i}", doc_name="d.pdf", page_number=page, section=section,
                 content_type=ctype, text=text, part=part)


CHUNKS = [
    chunk(1, 3, "Chairman message about the vision and culture of the group"),
    chunk(2, 40, "| Particulars | FY24 | FY23 |\n|---|---|---|\n| Total borrowings | 1,200 | 1,100 |",
          "Balance Sheet", "table", cid="p40-t1"),
    chunk(3, 55, "| Particulars | FY24 | FY23 |\n|---|---|---|\n| Net cash from operating activities | 800 | 700 |",
          "Cash Flow Statement", "table", cid="p55-t1"),
    chunk(4, 12, "Employees and sustainability initiatives across plants"),
]


def make_store(embedder, chunks=CHUNKS, **kw):
    s = VectorStore(**kw)
    s.build(chunks, embedder.encode([c.embedding_text for c in chunks]))
    return s


@pytest.mark.parametrize("use_faiss", [True, False])
def test_retrieves_right_page(embedder, use_faiss):
    r = Retriever(embedder, make_store(embedder, use_faiss=use_faiss), top_k=2, min_score=0.1)
    assert r.retrieve("What are the total borrowings?")[0].chunk.page_number == 40
    assert r.retrieve("net cash from operating activities")[0].chunk.page_number == 55


def test_irrelevant_question_returns_nothing(embedder):
    r = Retriever(embedder, make_store(embedder), top_k=3, min_score=0.3)
    assert r.retrieve("zebra quantum xylophone") == []


def test_empty_question_and_empty_store(embedder):
    r = Retriever(embedder, make_store(embedder), min_score=0.1)
    assert r.retrieve("   ") == []
    assert Retriever(embedder, VectorStore()).retrieve("anything") == []


def test_split_table_neighbours_added(embedder):
    parts = [chunk(i, 9, f"| Item | FY24 |\n|---|---|\n| Row detail{i} | {i} |", "Notes", "table",
                   part=(i, 3), cid=f"p9-t1-{i}") for i in (1, 2, 3)]
    store = make_store(embedder, parts + CHUNKS)
    r = Retriever(embedder, store, top_k=1, min_score=0.0)
    got = {x.chunk.id for x in r.retrieve("Row detail2")}
    assert {"p9-t1-1", "p9-t1-2", "p9-t1-3"} <= got


def test_save_and_load_roundtrip(embedder, tmp_path):
    store = make_store(embedder, CHUNKS + [chunk(9, 5, "split", part=(1, 2), cid="p5-t1-1")])
    store.save(str(tmp_path))
    loaded = VectorStore.load(str(tmp_path))
    assert [c.id for c in loaded.chunks] == [c.id for c in store.chunks]
    assert loaded.chunks[-1].part == (1, 2)
    q = embedder.encode(["total borrowings"])[0]
    assert loaded.search(q, 1)[0][0].id == store.search(q, 1)[0][0].id


def test_build_validation(embedder):
    with pytest.raises(VectorStoreError):
        VectorStore().build([], np.zeros((0, 4)))
    with pytest.raises(VectorStoreError):
        VectorStore().build(CHUNKS, np.zeros((2, 4)))
