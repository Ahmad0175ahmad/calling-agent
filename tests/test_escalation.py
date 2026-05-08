import pytest
import json
from unittest.mock import patch, MagicMock
from pathlib import Path

from app.modules.escalation import EscalationModule
from app.modules.dialog_manager import DialogManager, CallSession
from app.core.config import Settings


@pytest.fixture
def mock_twilio():
    with patch("app.modules.escalation.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        yield mock_client


@pytest.fixture
def mock_settings():
    return Settings(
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


@pytest.fixture
def esc(mock_twilio, mock_settings):
    # ✅ Inject settings directly (no patching needed)
    return EscalationModule(settings=mock_settings)


# ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_transfer_call_success_en(esc, mock_twilio, mock_settings):
    result = await esc.transfer_call("CA123", [], "en")

    assert result is True
    mock_twilio.calls.assert_called_once_with("CA123")
    mock_twilio.calls.return_value.update.assert_called_once()

    twiml = mock_twilio.calls.return_value.update.call_args.kwargs["twiml"]
    assert "en-US" in twiml
    assert mock_settings.ESCALATION_PHONE in twiml


@pytest.mark.asyncio
async def test_transfer_call_success_ur(esc, mock_twilio):
    result = await esc.transfer_call("CA123", [], "ur")

    assert result is True
    twiml = mock_twilio.calls.return_value.update.call_args.kwargs["twiml"]
    assert "ur-PK" in twiml


@pytest.mark.asyncio
async def test_transfer_call_twilio_exception(esc, mock_twilio):
    mock_twilio.calls.return_value.update.side_effect = Exception("fail")

    result = await esc.transfer_call("CA123", [], "en")

    assert result is False


def test_save_transcript_creates_file(tmp_path, esc):
    history = [{"role": "user", "content": "Hello"}]

    with patch("app.modules.escalation.Path") as mock_path_cls:
        real_path = tmp_path / "transcripts" / "CA456.json"

        mock_path = MagicMock(spec=Path)
        mock_path.parent = real_path.parent
        mock_path_cls.return_value = mock_path

        def write_text(data, encoding):
            real_path.parent.mkdir(parents=True, exist_ok=True)
            real_path.write_text(data, encoding=encoding)

        mock_path.write_text.side_effect = write_text

        esc._save_transcript("CA456", history)

        assert real_path.exists()
        content = json.loads(real_path.read_text(encoding="utf-8"))
        assert content == history


def test_save_transcript_empty_history(tmp_path, esc):
    with patch("app.modules.escalation.Path") as mock_path_cls:
        real_path = tmp_path / "transcripts" / "CA789.json"

        mock_path = MagicMock(spec=Path)
        mock_path.parent = real_path.parent
        mock_path_cls.return_value = mock_path

        def write_text(data, encoding):
            real_path.parent.mkdir(parents=True, exist_ok=True)
            real_path.write_text(data, encoding=encoding)

        mock_path.write_text.side_effect = write_text

        esc._save_transcript("CA789", [])

        assert real_path.exists()
        assert real_path.read_text(encoding="utf-8") == "[]"


@pytest.mark.asyncio
async def test_transfer_call_with_history(tmp_path, esc):
    history = [{"role": "user", "content": f"msg{i}"} for i in range(5)]

    with patch("app.modules.escalation.Path") as mock_path_cls:
        real_path = tmp_path / "transcripts" / "CA777.json"

        mock_path = MagicMock(spec=Path)
        mock_path.parent = real_path.parent
        mock_path_cls.return_value = mock_path

        def write_text(data, encoding):
            real_path.parent.mkdir(parents=True, exist_ok=True)
            real_path.write_text(data, encoding=encoding)

        mock_path.write_text.side_effect = write_text

        result = await esc.transfer_call("CA777", history, "en")

        assert result is True
        content = json.loads(real_path.read_text(encoding="utf-8"))
        assert len(content) == 5


@pytest.mark.asyncio
async def test_auto_escalation_flow(esc):
    dm = DialogManager()
    session = CallSession(call_sid="CA999")

    session.unresolved_turns = 3
    action = dm.decide_action(session, "billing_query")

    assert action == "escalate"

    result = await esc.transfer_call("CA999", [], "en")
    assert result is True


def test_save_transcript_creates_directory(tmp_path, esc):
    history = [{"role": "user", "content": "test"}]

    with patch("app.modules.escalation.Path") as mock_path_cls:
        real_path = tmp_path / "transcripts" / "CA888.json"

        mock_path = MagicMock(spec=Path)
        mock_parent = MagicMock()
        mock_path.parent = mock_parent
        mock_path_cls.return_value = mock_path

        def mkdir(exist_ok=True, parents=True):
            real_path.parent.mkdir(exist_ok=exist_ok, parents=parents)

        def write_text(data, encoding):
            real_path.write_text(data, encoding=encoding)

        mock_parent.mkdir.side_effect = mkdir
        mock_path.write_text.side_effect = write_text

        esc._save_transcript("CA888", history)

        assert real_path.exists()