from __future__ import annotations

from providers.base import (LLMProvider, ProviderError, ProviderUnavailableError,
                            classify_http_status)


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, *args, client=None, **kw):
        super().__init__(*args, **kw)
        self._client = client

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key, timeout=self.timeout, max_retries=0)
        return self._client

    def _complete(self, system_prompt, user_prompt, temperature, max_tokens) -> str:
        resp = self._get_client().chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    def _map_error(self, exc: Exception) -> ProviderError:
        mapped = classify_http_status(getattr(exc, "status_code", None))
        if mapped:
            return mapped
        if type(exc).__name__ in ("APIConnectionError", "APITimeoutError"):
            return ProviderUnavailableError("Could not reach the OpenAI service.")
        return ProviderError(f"OpenAI request failed ({type(exc).__name__}).")
