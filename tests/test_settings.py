import pytest

from config.settings import ConfigError, Settings


def load(env):
    return Settings.from_env(env=env)


def test_defaults():
    s = load({})
    assert s.llm_provider == "gemini"
    assert s.top_k == 6
    assert s.max_upload_bytes == 50 * 1024 * 1024


@pytest.mark.parametrize("p", ["openai", "gemini", "claude"])
def test_provider_selection(p):
    assert load({"LLM_PROVIDER": p}).llm_provider == p


def test_provider_case_insensitive():
    assert load({"LLM_PROVIDER": " Claude "}).llm_provider == "claude"


def test_unknown_provider_rejected():
    with pytest.raises(ConfigError):
        load({"LLM_PROVIDER": "llama"})


def test_active_key_and_model():
    s = load({"LLM_PROVIDER": "claude", "ANTHROPIC_API_KEY": "k", "CLAUDE_MODEL": "m",
              "OPENAI_API_KEY": "other"})
    assert s.active_api_key() == "k"
    assert s.active_model() == "m"


def test_api_keys_not_in_repr():
    s = load({"OPENAI_API_KEY": "sk-secret-value"})
    assert "sk-secret-value" not in repr(s)


def test_invalid_number():
    with pytest.raises(ConfigError):
        load({"TOP_K": "abc"})
    with pytest.raises(ConfigError):
        load({"TOP_K": "0"})


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ConfigError):
        load({"CHUNK_MAX_TOKENS": "100", "CHUNK_OVERLAP_TOKENS": "100"})


def test_blank_values_use_defaults():
    assert load({"TOP_K": "", "EMBEDDING_MODEL": ""}).top_k == 6
