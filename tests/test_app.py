"""Streamlit smoke test: the app script renders without exceptions."""
import os

from streamlit.testing.v1 import AppTest


def test_app_renders_initial_state(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    root = os.path.dirname(os.path.dirname(__file__))
    at = AppTest.from_file(os.path.join(root, "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("Upload a PDF" in i.value for i in at.info)


def test_bad_provider_config_shows_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nonsense")
    root = os.path.dirname(os.path.dirname(__file__))
    at = AppTest.from_file(os.path.join(root, "app.py"), default_timeout=30).run()
    assert at.error and "LLM_PROVIDER" in at.error[0].value
