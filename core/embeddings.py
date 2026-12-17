"""Local embedding generation (sentence-transformers). No API calls, no cost."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class EmbeddingUnavailableError(Exception):
    """The embedding model/library could not be loaded (not installed, blocked, offline)."""


class Embedder(Protocol):
    """Anything that turns texts into L2-normalised float32 vectors of shape (n, dim)."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Lazy wrapper: the model is loaded on first use so imports and tests stay fast."""

    def __init__(self, model_name: str, batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # ImportError, blocked DLL (OSError), download failure
                raise EmbeddingUnavailableError(
                    f"The embedding model '{self.model_name}' could not be loaded "
                    f"({type(exc).__name__}). Check the installation and network access "
                    "for the first model download.") from exc
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype="float32")
        vecs = self._load().encode(texts, batch_size=self.batch_size,
                                   normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


class GeminiEmbedder:
    """Embeddings via the Gemini API. Only extracted text chunks are sent (never the PDF).
    Useful where local ML libraries cannot be installed. API usage may be charged/limited."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001",
                 batch_size: int = 50, dim: int = 768, max_retries: int = 4, client=None,
                 sleep=None):
        if not api_key:
            raise EmbeddingUnavailableError("GEMINI_API_KEY is required for Gemini embeddings.")
        import time
        self._api_key, self.model = api_key, model
        self.batch_size, self.dim, self.max_retries = batch_size, dim, max_retries
        self._client = client
        self._sleep = sleep or time.sleep

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        from google.genai import types
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._get_client().models.embed_content(
                    model=self.model, contents=batch,
                    config=types.EmbedContentConfig(output_dimensionality=self.dim))
                vecs = [e.values for e in resp.embeddings]
                if len(vecs) != len(batch):
                    raise EmbeddingUnavailableError("Embedding service returned a wrong count.")
                return vecs
            except EmbeddingUnavailableError:
                raise
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    self._sleep(2 ** attempt)
                    continue
                raise EmbeddingUnavailableError(
                    f"The Gemini embedding service failed ({type(exc).__name__}"
                    f"{', status ' + str(code) if code else ''}).") from None

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            rows.extend(self._embed_batch([t[:8000] for t in texts[i:i + self.batch_size]]))
        arr = np.asarray(rows, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)


def create_embedder(settings) -> "Embedder":
    """Embedder for the configured backend."""
    if settings.embedding_backend == "gemini":
        return GeminiEmbedder(settings.gemini_api_key, settings.gemini_embedding_model)
    return SentenceTransformerEmbedder(settings.embedding_model)
