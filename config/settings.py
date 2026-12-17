"""Environment-driven configuration. Secrets are read from env / .env only."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

SUPPORTED_PROVIDERS = ("openai", "gemini", "claude")
SUPPORTED_EMBEDDING_BACKENDS = ("local", "gemini")


class ConfigError(ValueError):
    """Raised when configuration is invalid."""


def _int(env: dict, name: str, default: int, minimum: int = 1) -> int:
    raw = env.get(name, "")
    if raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _float(env: dict, name: str, default: float) -> float:
    raw = env.get(name, "")
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"
    # repr=False keeps keys out of logs and tracebacks.
    openai_api_key: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    anthropic_api_key: str = field(default="", repr=False)
    openai_model: str = ""
    gemini_model: str = ""
    claude_model: str = ""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_backend: str = "local"  # "local" (sentence-transformers) or "gemini" (API)
    gemini_embedding_model: str = "gemini-embedding-001"
    top_k: int = 6
    min_retrieval_score: float = 0.25
    chunk_max_tokens: int = 350
    chunk_overlap_tokens: int = 40
    max_upload_mb: int = 50
    max_pages: int = 600
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024
    llm_timeout_seconds: int = 60

    @classmethod
    def from_env(cls, env: dict | None = None, load_dotenv_file: bool = True) -> "Settings":
        """Build settings from `env` (defaults to os.environ, after loading .env)."""
        if env is None:
            if load_dotenv_file:
                load_dotenv()
            env = dict(os.environ)

        provider = env.get("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        if provider not in SUPPORTED_PROVIDERS:
            raise ConfigError(
                f"LLM_PROVIDER must be one of {SUPPORTED_PROVIDERS}, got {provider!r}"
            )

        backend = (env.get("EMBEDDING_BACKEND", "") or "local").strip().lower()
        if backend not in SUPPORTED_EMBEDDING_BACKENDS:
            raise ConfigError(
                f"EMBEDDING_BACKEND must be one of {SUPPORTED_EMBEDDING_BACKENDS}, got {backend!r}")

        settings = cls(
            llm_provider=provider,
            embedding_backend=backend,
            gemini_embedding_model=env.get("GEMINI_EMBEDDING_MODEL", "") or cls.gemini_embedding_model,
            openai_api_key=env.get("OPENAI_API_KEY", ""),
            gemini_api_key=env.get("GEMINI_API_KEY", ""),
            anthropic_api_key=env.get("ANTHROPIC_API_KEY", ""),
            openai_model=env.get("OPENAI_MODEL", ""),
            gemini_model=env.get("GEMINI_MODEL", ""),
            claude_model=env.get("CLAUDE_MODEL", ""),
            embedding_model=env.get("EMBEDDING_MODEL", "") or cls.embedding_model,
            top_k=_int(env, "TOP_K", 6),
            min_retrieval_score=_float(env, "MIN_RETRIEVAL_SCORE", 0.25),
            chunk_max_tokens=_int(env, "CHUNK_MAX_TOKENS", 350),
            chunk_overlap_tokens=_int(env, "CHUNK_OVERLAP_TOKENS", 40, minimum=0),
            max_upload_mb=_int(env, "MAX_UPLOAD_MB", 50),
            max_pages=_int(env, "MAX_PAGES", 600),
            llm_temperature=_float(env, "LLM_TEMPERATURE", 0.0),
            llm_max_tokens=_int(env, "LLM_MAX_TOKENS", 1024),
            llm_timeout_seconds=_int(env, "LLM_TIMEOUT_SECONDS", 60),
        )
        if settings.chunk_overlap_tokens >= settings.chunk_max_tokens:
            raise ConfigError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS")
        return settings

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def active_api_key(self) -> str:
        """API key for the selected provider (may be empty)."""
        return {
            "openai": self.openai_api_key,
            "gemini": self.gemini_api_key,
            "claude": self.anthropic_api_key,
        }[self.llm_provider]

    def active_model(self) -> str:
        return {
            "openai": self.openai_model,
            "gemini": self.gemini_model,
            "claude": self.claude_model,
        }[self.llm_provider]
