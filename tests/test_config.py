import pytest
from app.core.config import get_settings, Settings


def test_settings_load_with_mock_env(mock_settings):
    """
    M1-TC-01:
    Ensure get_settings() loads correctly with mocked environment variables
    and returns a valid Settings object with expected DEFAULT_LLM.
    """
    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.DEFAULT_LLM == "grok"


def test_default_llm_fallback(monkeypatch):
    """
    M1-TC-02:
    Ensure DEFAULT_LLM falls back to 'grok' when not set in environment.
    """
    # Clear env var if present
    monkeypatch.delenv("DEFAULT_LLM", raising=False)

    # Clear cache to force reload
    get_settings.cache_clear()

    settings = get_settings()
    assert settings.DEFAULT_LLM == "grok"


def test_lru_cache_same_instance(mock_settings):
    """
    M1-TC-03:
    Ensure get_settings() returns the same cached instance on multiple calls.
    """
    s1 = get_settings()
    s2 = get_settings()
    assert id(s1) == id(s2)


def test_settings_attributes_exist(mock_settings):
    """
    M1-TC-04:
    Ensure all required attributes exist in the Settings object.
    """
    settings = get_settings()

    required_attrs = [
        "XAI_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "DEFAULT_LLM",
        "USE_LOCAL_STT",
        "USE_PREMIUM_TTS",
    ]

    for attr in required_attrs:
        assert hasattr(settings, attr)


def test_default_flags_false(monkeypatch):
    """
    M1-TC-05:
    Ensure USE_LOCAL_STT and USE_PREMIUM_TTS default to False.
    """
    monkeypatch.delenv("USE_LOCAL_STT", raising=False)
    monkeypatch.delenv("USE_PREMIUM_TTS", raising=False)

    get_settings.cache_clear()
    settings = get_settings()

    assert settings.USE_LOCAL_STT is False
    assert settings.USE_PREMIUM_TTS is False