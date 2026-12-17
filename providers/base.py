"""Provider abstraction. Strings in, string out: no file/PDF parameter exists by design."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Callable


class ProviderError(Exception):
    """Base class for LLM provider failures (messages are safe to show to users)."""


class ProviderConfigError(ProviderError):
    """Missing API key / model, or unknown provider."""


class ProviderAuthError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderUnavailableError(ProviderError):
    pass


_TRANSIENT = (ProviderRateLimitError, ProviderUnavailableError)


class LLMProvider(ABC):
    name: str = "base"

    def __init__(self, api_key: str, model: str, timeout: int = 60,
                 max_retries: int = 2, sleep: Callable[[float], None] = time.sleep):
        if not api_key:
            raise ProviderConfigError(f"API key for provider '{self.name}' is not configured.")
        if not model:
            raise ProviderConfigError(f"Model for provider '{self.name}' is not configured.")
        self._api_key = api_key  # never logged or included in errors
        self.model, self.timeout = model, timeout
        self.max_retries, self._sleep = max_retries, sleep

    def generate(self, system_prompt: str, user_prompt: str, *,
                 temperature: float = 0.0, max_tokens: int = 1024) -> str:
        """Return the model's text reply. Retries transient errors with backoff."""
        attempt = 0
        while True:
            try:
                return self._complete(system_prompt, user_prompt, temperature, max_tokens)
            except ProviderError as exc:
                if isinstance(exc, _TRANSIENT) and attempt < self.max_retries:
                    self._sleep(2 ** attempt)
                    attempt += 1
                    continue
                raise
            except Exception as exc:
                mapped = self._map_error(exc)
                if isinstance(mapped, _TRANSIENT) and attempt < self.max_retries:
                    self._sleep(2 ** attempt)
                    attempt += 1
                    continue
                raise mapped from None

    @abstractmethod
    def _complete(self, system_prompt: str, user_prompt: str,
                  temperature: float, max_tokens: int) -> str: ...

    @abstractmethod
    def _map_error(self, exc: Exception) -> ProviderError:
        """Translate an SDK exception to a ProviderError (without leaking secrets)."""


def classify_http_status(status) -> ProviderError | None:
    if status in (401, 403):
        return ProviderAuthError("The provider rejected the API key.")
    if status == 429:
        return ProviderRateLimitError("The provider rate limit was reached.")
    if isinstance(status, int) and status >= 500:
        return ProviderUnavailableError("The provider service is unavailable.")
    return None
