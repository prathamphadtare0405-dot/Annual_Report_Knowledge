"""Select a provider adapter from configuration (LLM_PROVIDER)."""
from __future__ import annotations

from config.settings import Settings
from providers.base import LLMProvider, ProviderConfigError


def _registry():
    # Imported lazily so unused providers cost nothing; SDKs themselves load on first call.
    from providers.claude_provider import ClaudeProvider
    from providers.gemini_provider import GeminiProvider
    from providers.openai_provider import OpenAIProvider
    return {"openai": OpenAIProvider, "gemini": GeminiProvider, "claude": ClaudeProvider}


def create_provider(settings: Settings, **kwargs) -> LLMProvider:
    """Build the adapter for settings.llm_provider. Extra kwargs (e.g. client=) go to it."""
    registry = _registry()
    cls = registry.get(settings.llm_provider)
    if cls is None:
        raise ProviderConfigError(
            f"Unknown provider '{settings.llm_provider}'. Choose one of: {sorted(registry)}.")
    return cls(settings.active_api_key(), settings.active_model(),
               timeout=settings.llm_timeout_seconds, **kwargs)
