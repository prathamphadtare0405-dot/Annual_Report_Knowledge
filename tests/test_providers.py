from types import SimpleNamespace as NS

import pytest

from config.settings import Settings
from providers.base import (LLMProvider, ProviderAuthError, ProviderConfigError, ProviderError,
                            ProviderRateLimitError, ProviderUnavailableError)
from providers.claude_provider import ClaudeProvider
from providers.factory import create_provider
from providers.gemini_provider import GeminiProvider
from providers.openai_provider import OpenAIProvider


class HttpError(Exception):
    def __init__(self, status):
        super().__init__(f"secret-key-abc status {status}")
        self.status_code = status


def settings(provider, **extra):
    env = {"LLM_PROVIDER": provider, "OPENAI_API_KEY": "o", "GEMINI_API_KEY": "g",
           "ANTHROPIC_API_KEY": "a", "OPENAI_MODEL": "om", "GEMINI_MODEL": "gm",
           "CLAUDE_MODEL": "cm", **extra}
    return Settings.from_env(env=env)


@pytest.mark.parametrize("name,cls", [("openai", OpenAIProvider), ("gemini", GeminiProvider),
                                      ("claude", ClaudeProvider)])
def test_factory_switches_provider(name, cls):
    p = create_provider(settings(name))
    assert isinstance(p, cls) and isinstance(p, LLMProvider) and p.name == name


def test_factory_uses_selected_models():
    assert create_provider(settings("claude")).model == "cm"
    assert create_provider(settings("openai")).model == "om"


def test_missing_key_or_model():
    with pytest.raises(ProviderConfigError):
        create_provider(settings("openai", OPENAI_API_KEY=""))
    with pytest.raises(ProviderConfigError):
        create_provider(settings("gemini", GEMINI_MODEL=""))


def test_unknown_provider_in_factory():
    s = Settings(llm_provider="mystery", openai_api_key="x")
    with pytest.raises(ProviderConfigError):
        create_provider(s)


# ---- adapters with mocked SDK clients (no network) ----

def test_openai_adapter_request_and_response():
    calls = {}

    def create(**kw):
        calls.update(kw)
        return NS(choices=[NS(message=NS(content="  hello  "))])

    client = NS(chat=NS(completions=NS(create=create)))
    p = OpenAIProvider("k", "m1", client=client)
    assert p.generate("SYS", "USER", temperature=0, max_tokens=50) == "hello"
    assert calls["model"] == "m1"
    assert calls["messages"] == [{"role": "system", "content": "SYS"},
                                 {"role": "user", "content": "USER"}]


def test_claude_adapter_request_and_response():
    calls = {}

    def create(**kw):
        calls.update(kw)
        return NS(content=[NS(type="text", text="a"), NS(type="tool_use"), NS(type="text", text="b")])

    p = ClaudeProvider("k", "m2", client=NS(messages=NS(create=create)))
    assert p.generate("SYS", "USER") == "ab"
    assert calls["system"] == "SYS" and calls["messages"][0]["content"] == "USER"


def test_gemini_adapter_request_and_response():
    calls = {}

    def gen(**kw):
        calls.update(kw)
        return NS(text=" answer ")

    p = GeminiProvider("k", "m3", client=NS(models=NS(generate_content=gen)))
    assert p.generate("SYS", "USER") == "answer"
    assert calls["model"] == "m3" and calls["contents"] == "USER"
    assert calls["config"].system_instruction == "SYS"


def failing_client(exc, times=99):
    state = {"n": 0}

    def create(**kw):
        state["n"] += 1
        if state["n"] <= times:
            raise exc
        return NS(choices=[NS(message=NS(content="ok"))])

    return NS(chat=NS(completions=NS(create=create))), state


@pytest.mark.parametrize("status,err", [(401, ProviderAuthError), (429, ProviderRateLimitError),
                                        (503, ProviderUnavailableError)])
def test_error_mapping_and_no_secret_leak(status, err):
    client, _ = failing_client(HttpError(status))
    p = OpenAIProvider("k", "m", client=client, sleep=lambda s: None)
    with pytest.raises(err) as ei:
        p.generate("s", "u")
    assert "secret-key-abc" not in str(ei.value)


def test_transient_errors_are_retried_then_succeed():
    client, state = failing_client(HttpError(429), times=2)
    p = OpenAIProvider("k", "m", client=client, sleep=lambda s: None)
    assert p.generate("s", "u") == "ok" and state["n"] == 3


def test_auth_error_not_retried():
    client, state = failing_client(HttpError(401))
    p = OpenAIProvider("k", "m", client=client, sleep=lambda s: None)
    with pytest.raises(ProviderAuthError):
        p.generate("s", "u")
    assert state["n"] == 1


def test_unknown_exception_wrapped():
    client, _ = failing_client(ValueError("boom"))
    p = OpenAIProvider("k", "m", client=client, sleep=lambda s: None)
    with pytest.raises(ProviderError):
        p.generate("s", "u")


def test_interface_has_no_file_parameter():
    import inspect
    params = inspect.signature(LLMProvider.generate).parameters
    assert set(params) == {"self", "system_prompt", "user_prompt", "temperature", "max_tokens"}


# ---- Gemini embeddings (mocked) ----

def test_gemini_embedder_batches_normalises_and_retries():
    import numpy as np
    from core.embeddings import EmbeddingUnavailableError, GeminiEmbedder

    calls = {"n": 0, "sizes": []}

    class Err(Exception):
        code = 429

    def embed_content(model, contents, config):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Err("rate")
        calls["sizes"].append(len(contents))
        return NS(embeddings=[NS(values=[3.0, 4.0]) for _ in contents])

    e = GeminiEmbedder("k", batch_size=2, dim=2, client=NS(models=NS(embed_content=embed_content)),
                       sleep=lambda s: None)
    out = e.encode(["a", "b", "c"])
    assert out.shape == (3, 2) and np.allclose(np.linalg.norm(out, axis=1), 1)
    assert calls["sizes"] == [2, 1] and calls["n"] == 3  # one retry then 2 batches
    with pytest.raises(EmbeddingUnavailableError):
        GeminiEmbedder("")


def test_embedding_backend_setting():
    from core.embeddings import GeminiEmbedder, SentenceTransformerEmbedder, create_embedder
    from config.settings import ConfigError
    g = Settings.from_env(env={"EMBEDDING_BACKEND": "gemini", "GEMINI_API_KEY": "k"})
    assert isinstance(create_embedder(g), GeminiEmbedder)
    assert isinstance(create_embedder(Settings.from_env(env={})), SentenceTransformerEmbedder)
    with pytest.raises(ConfigError):
        Settings.from_env(env={"EMBEDDING_BACKEND": "x"})
