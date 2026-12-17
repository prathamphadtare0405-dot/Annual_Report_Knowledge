from __future__ import annotations

from providers.base import (LLMProvider, ProviderError, ProviderUnavailableError,
                            classify_http_status)


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(self, *args, client=None, **kw):
        super().__init__(*args, **kw)
        self._client = client

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key, timeout=self.timeout,
                                               max_retries=0)
        return self._client

    def _complete(self, system_prompt, user_prompt, temperature, max_tokens) -> str:
        resp = self._get_client().messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()

    def _map_error(self, exc: Exception) -> ProviderError:
        mapped = classify_http_status(getattr(exc, "status_code", None))
        if mapped:
            return mapped
        if type(exc).__name__ in ("APIConnectionError", "APITimeoutError"):
            return ProviderUnavailableError("Could not reach the Anthropic service.")
        return ProviderError(f"Claude request failed ({type(exc).__name__}).")
