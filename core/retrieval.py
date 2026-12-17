"""Retrieval: dense search + light keyword rerank + sibling-part expansion for split tables."""
from __future__ import annotations

import re

from core.embeddings import Embedder
from core.models import RetrievedChunk
from core.vector_store import VectorStore

_STOP = {"the", "a", "an", "of", "in", "for", "and", "or", "to", "is", "was", "what", "which",
         "how", "much", "did", "does", "by", "on", "at", "as", "with", "from", "are", "were",
         "company", "total"}
KEYWORD_WEIGHT = 0.2
CANDIDATE_FACTOR = 3
MAX_EXPANDED = 3  # extra sibling parts added per split table


def keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1}


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 6,
                 min_score: float = 0.25):
        self.embedder, self.store = embedder, store
        self.top_k, self.min_score = top_k, min_score

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        if not question.strip() or len(self.store) == 0:
            return []
        qvec = self.embedder.encode([question])[0]
        candidates = self.store.search(qvec, self.top_k * CANDIDATE_FACTOR)
        qwords = keywords(question)
        scored = []
        for chunk, dense in candidates:
            overlap = len(qwords & keywords(chunk.section + " " + chunk.text)) / len(qwords) \
                if qwords else 0.0
            scored.append(RetrievedChunk(chunk, dense + KEYWORD_WEIGHT * overlap))
        scored.sort(key=lambda r: r.score, reverse=True)
        top = [r for r in scored[: self.top_k] if r.score >= self.min_score]
        return self._expand_split_tables(top)

    def _expand_split_tables(self, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """If one part of a split table is retrieved, add its neighbours (same page/section)."""
        have = {r.chunk.id for r in results}
        extra: list[RetrievedChunk] = []
        for r in results:
            c = r.chunk
            if c.part is None:
                continue
            added = 0
            for other in self.store.chunks:
                if (other.id not in have and other.part is not None
                        and other.content_type == "table"
                        and other.page_number == c.page_number and other.section == c.section
                        and other.id.rsplit("-", 1)[0] == c.id.rsplit("-", 1)[0]):
                    extra.append(RetrievedChunk(other, r.score * 0.99))
                    have.add(other.id)
                    added += 1
                    if added >= MAX_EXPANDED:
                        break
        return results + extra
