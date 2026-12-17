from __future__ import annotations

from providers.base import (LLMProvider, ProviderError, ProviderUnavailableError,
                            classify_http_status)


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, *args, client=None, **kw):
        super().__init__(*args, **kw)
        self._client = client

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=self.timeout * 1000))
        return self._client

    def _complete(self, system_prompt, user_prompt, temperature, max_tokens) -> str:
        from google.genai import types
        resp = self._get_client().models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens),
        )
        return (resp.text or "").strip()

    def _map_error(self, exc: Exception) -> ProviderError:
        mapped = classify_http_status(getattr(exc, "code", None) or getattr(exc, "status_code", None))
        if mapped:
            return mapped
        if "connect" in type(exc).__name__.lower() or "timeout" in type(exc).__name__.lower():
            return ProviderUnavailableError("Could not reach the Gemini service.")
        return ProviderError(f"Gemini request failed ({type(exc).__name__}).")
