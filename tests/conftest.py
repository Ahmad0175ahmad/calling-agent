import pytest
from unittest.mock import patch, MagicMock
from app.core.config import Settings


@pytest.fixture
def mock_settings():
    """Override settings for tests — no real API keys needed."""
    test_settings = Settings(
        XAI_API_KEY="test-grok-key",
        GEMINI_API_KEY="test-gemini-key",
        GROQ_API_KEY="test-groq-key",
        TWILIO_ACCOUNT_SID="ACtest",
        TWILIO_AUTH_TOKEN="test-token",
        TWILIO_PHONE_NUMBER="+15551234567",
        ESCALATION_PHONE="+15557654321",
        DEFAULT_LLM="grok",
        USE_LOCAL_STT=False,
        USE_PREMIUM_TTS=False,
    )
    with patch("app.core.config.get_settings", return_value=test_settings):
        yield test_settings


@pytest.fixture
def sample_english_wav() -> bytes:
    """Minimal valid WAV file for STT tests (silence audio)."""
    import struct, wave, io
    buf = io.BytesIO()
    with wave.open(buf, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)  # 1 second silence
    return buf.getvalue()


@pytest.fixture
def sample_mulaw_chunk() -> bytes:
    """160 bytes of silence in PCMU format (one Twilio frame)."""
    return b"\x7f" * 160  # PCMU silence


@pytest.fixture
def mock_llm_response():
    """Mock OpenAI-style chat completion response."""
    def _create(text: str):
        mock = MagicMock()
        mock.choices = [
            MagicMock(
                message=MagicMock(content=text)
            )
        ]
        return mock
    return _create