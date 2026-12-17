"""Vector store: FAISS (exact inner-product search over normalised vectors = cosine).

If FAISS cannot be imported (e.g. blocked native library, unsupported platform) the store
falls back to an exact NumPy implementation with identical results.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from core.models import Chunk


class VectorStoreError(Exception):
    pass


def _try_faiss():
    try:
        import faiss
        return faiss
    except (ImportError, OSError):
        return None


class VectorStore:
    def __init__(self, use_faiss: bool = True):
        self.chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        self._faiss = _try_faiss() if use_faiss else None
        self._index = None

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def __len__(self) -> int:
        return len(self.chunks)

    def build(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) == 0:
            raise VectorStoreError("No chunks to index.")
        if vectors.shape[0] != len(chunks):
            raise VectorStoreError("Chunk and vector counts differ.")
        self._vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.chunks = list(chunks)
        if self._faiss is not None:
            self._index = self._faiss.IndexFlatIP(self._vectors.shape[1])
            self._index.add(self._vectors)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self._vectors is None or not self.chunks:
            return []
        k = min(k, len(self.chunks))
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32")
        if self._index is not None:
            scores, ids = self._index.search(q, k)
            pairs = zip(scores[0], ids[0])
        else:
            sims = (self._vectors @ q[0])
            order = np.argsort(-sims)[:k]
            pairs = ((sims[i], i) for i in order)
        return [(self.chunks[int(i)], float(s)) for s, i in pairs if i >= 0]

    def save(self, directory: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self._vectors)
        (d / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]),
                                       encoding="utf-8")

    @classmethod
    def load(cls, directory: str, use_faiss: bool = True) -> "VectorStore":
        d = Path(directory)
        raw = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        for c in raw:
            if c.get("part") is not None:
                c["part"] = tuple(c["part"])
        store = cls(use_faiss=use_faiss)
        store.build([Chunk(**c) for c in raw], np.load(d / "vectors.npy"))
        return store
