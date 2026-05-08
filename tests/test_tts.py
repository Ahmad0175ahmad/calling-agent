import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from app.modules.tts import TTSModule, TTSException


FAKE_MP3 = b"\xff\xfb\x90\x00" + b"\x00" * 28


@pytest.mark.asyncio
async def test_m8_tc_01_gtts_basic(mock_settings):
    mock_settings.USE_PREMIUM_TTS = False
    tts = TTSModule()

    with patch("gtts.gTTS") as mock_gtts, \
         patch.object(TTSModule, "_mp3_to_mulaw", return_value=b"\x7f" * 100), \
         patch("asyncio.get_event_loop") as mock_loop:

        loop = MagicMock()

        async def run_sync(_, func):
            return func()

        loop.run_in_executor = run_sync
        mock_loop.return_value = loop

        result = await tts.synthesize("Hello", "en")

        assert isinstance(result, bytes)
        assert len(result) > 0
        mock_gtts.assert_called_once()


@pytest.mark.asyncio
async def test_m8_tc_02_gtts_urdu(mock_settings):
    mock_settings.USE_PREMIUM_TTS = False
    tts = TTSModule()

    with patch("gtts.gTTS") as mock_gtts, \
         patch.object(TTSModule, "_mp3_to_mulaw", return_value=b"ok"), \
         patch("asyncio.get_event_loop") as mock_loop:

        loop = MagicMock()

        async def run_sync(_, func):
            return func()

        loop.run_in_executor = run_sync
        mock_loop.return_value = loop

        await tts.synthesize("آپ کا شکریہ", "ur")

        args, kwargs = mock_gtts.call_args
        assert kwargs["lang"] == "ur"


@pytest.mark.asyncio
async def test_m8_tc_03_empty_text(mock_settings):
    tts = TTSModule()

    with patch("gtts.gTTS") as mock_gtts:
        result = await tts.synthesize("", "en")

        assert result == b""
        mock_gtts.assert_not_called()


@pytest.mark.asyncio
async def test_m8_tc_04_whitespace_text(mock_settings):
    tts = TTSModule()

    result = await tts.synthesize("   ", "en")
    assert result == b""


@pytest.mark.asyncio
async def test_m8_tc_05_elevenlabs_called(mock_settings):
    mock_settings.USE_PREMIUM_TTS = True
    mock_settings.ELEVENLABS_API_KEY = "sk_test"

    tts = TTSModule()

    mock_response = MagicMock()
    mock_response.content = FAKE_MP3
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient") as mock_client, \
         patch.object(TTSModule, "_mp3_to_mulaw", return_value=b"ok"):

        mock_http = MagicMock()
        mock_http.post = AsyncMock(return_value=mock_response)
        mock_client.return_value.__aenter__.return_value = mock_http

        result = await tts.synthesize("Hello", "en")

        assert result == b"ok"
        assert "elevenlabs" in mock_http.post.call_args[0][0]


@pytest.mark.asyncio
async def test_m8_tc_06_fallback_to_gtts(mock_settings):
    mock_settings.USE_PREMIUM_TTS = True
    mock_settings.ELEVENLABS_API_KEY = ""

    tts = TTSModule()

    with patch("gtts.gTTS") as mock_gtts, \
         patch.object(TTSModule, "_mp3_to_mulaw", return_value=b"ok"), \
         patch("asyncio.get_event_loop") as mock_loop:

        loop = MagicMock()

        async def run_sync(_, func):
            return func()

        loop.run_in_executor = run_sync
        mock_loop.return_value = loop

        result = await tts.synthesize("Hello", "en")

        assert result == b"ok"
        mock_gtts.assert_called_once()


@pytest.mark.asyncio
async def test_m8_tc_07_elevenlabs_error(mock_settings):
    import httpx

    mock_settings.USE_PREMIUM_TTS = True
    mock_settings.ELEVENLABS_API_KEY = "sk_test"

    tts = TTSModule()

    async def raise_error(*args, **kwargs):
        raise httpx.HTTPStatusError(
            "Unauthorized",
            request=MagicMock(),
            response=MagicMock(status_code=401),
        )

    with patch("httpx.AsyncClient") as mock_client:
        mock_http = MagicMock()
        mock_http.post = raise_error
        mock_client.return_value.__aenter__.return_value = mock_http

        with pytest.raises(TTSException):
            await tts.synthesize("Hello", "en")


@pytest.mark.asyncio
async def test_m8_tc_08_unknown_language(mock_settings):
    mock_settings.USE_PREMIUM_TTS = False
    tts = TTSModule()

    with patch("gtts.gTTS") as mock_gtts, \
         patch.object(TTSModule, "_mp3_to_mulaw", return_value=b"ok"), \
         patch("asyncio.get_event_loop") as mock_loop:

        loop = MagicMock()

        async def run_sync(_, func):
            return func()

        loop.run_in_executor = run_sync
        mock_loop.return_value = loop

        await tts.synthesize("Bonjour", "fr")

        args, kwargs = mock_gtts.call_args
        assert kwargs["lang"] == "en"