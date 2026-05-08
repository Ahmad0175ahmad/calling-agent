# tests/test_stt.py

import pytest
import audioop
from unittest.mock import patch, AsyncMock, MagicMock

from app.modules.stt import STTModule, STTException


@pytest.mark.asyncio
async def test_feed_chunk_silence(sample_mulaw_chunk):
    stt = STTModule()

    results = []
    for i in range(60):
        result = stt.feed_chunk(sample_mulaw_chunk)
        results.append(result)

    # Before 50 frames → False
    assert all(r is False for r in results[:49])

    # 50th frame → True
    assert results[49] is True


@pytest.mark.asyncio
async def test_feed_chunk_loud_then_silence():
    stt = STTModule()

    # Create loud PCM → convert to mulaw
    loud_pcm = (b"\xff\x7f" * 160)  # high amplitude
    loud_mulaw = audioop.lin2ulaw(loud_pcm, 2)

    # Feed loud frames
    for _ in range(20):
        assert stt.feed_chunk(loud_mulaw) is False

    # Feed silence
    silent_chunk = b"\x7f" * 160
    result = False
    for i in range(50):
        result = stt.feed_chunk(silent_chunk)

    assert result is True


@pytest.mark.asyncio
@patch("app.modules.stt.AsyncGroq")
async def test_transcribe_en(mock_groq, sample_mulaw_chunk):
    mock_client = AsyncMock()
    mock_groq.return_value = mock_client

    mock_response = MagicMock()
    mock_response.text = "Hello I need help"
    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

    stt = STTModule()

    # Feed some audio
    for _ in range(15):
        stt.feed_chunk(sample_mulaw_chunk)

    result = await stt.transcribe(language="en")

    assert result == "Hello I need help"
    mock_client.audio.transcriptions.create.assert_called_once()

    kwargs = mock_client.audio.transcriptions.create.call_args.kwargs
    assert kwargs["language"] == "en"


@pytest.mark.asyncio
@patch("app.modules.stt.AsyncGroq")
async def test_transcribe_ur(mock_groq, sample_mulaw_chunk):
    mock_client = AsyncMock()
    mock_groq.return_value = mock_client

    mock_response = MagicMock()
    mock_response.text = "یہ ایک ٹیسٹ ہے"
    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

    stt = STTModule()

    for _ in range(15):
        stt.feed_chunk(sample_mulaw_chunk)

    result = await stt.transcribe(language="ur")

    assert result == "یہ ایک ٹیسٹ ہے"

    kwargs = mock_client.audio.transcriptions.create.call_args.kwargs
    assert kwargs["language"] == "ur"


@pytest.mark.asyncio
@patch("app.modules.stt.AsyncGroq")
async def test_transcribe_clears_buffer(mock_groq, sample_mulaw_chunk):
    mock_client = AsyncMock()
    mock_groq.return_value = mock_client

    mock_response = MagicMock()
    mock_response.text = "ok"
    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_response)

    stt = STTModule()

    for _ in range(3):
        stt.feed_chunk(sample_mulaw_chunk)

    await stt.transcribe()

    assert stt._pcm_buffer == []
    assert stt._silence_frames == 0


@pytest.mark.asyncio
@patch("app.modules.stt.AsyncGroq")
async def test_transcribe_exception_preserves_buffer(mock_groq, sample_mulaw_chunk):
    mock_client = AsyncMock()
    mock_groq.return_value = mock_client

    mock_client.audio.transcriptions.create = AsyncMock(
        side_effect=Exception("API error")
    )

    stt = STTModule()

    for _ in range(5):
        stt.feed_chunk(sample_mulaw_chunk)

    with pytest.raises(STTException):
        await stt.transcribe()

    # Buffer should NOT be cleared
    assert len(stt._pcm_buffer) > 0


@pytest.mark.asyncio
@patch("app.modules.stt.AsyncGroq")
@patch("app.modules.stt.settings")
async def test_transcribe_local(mock_settings, mock_groq, sample_mulaw_chunk):
    mock_settings.USE_LOCAL_STT = True
    mock_settings.GROQ_API_KEY = ""

    with patch("faster_whisper.WhisperModel") as mock_model_cls:
        mock_model = MagicMock()
        mock_model_cls.return_value = mock_model

        mock_segment = MagicMock()
        mock_segment.text = "test text"

        mock_model.transcribe.return_value = ([mock_segment], None)

        stt = STTModule()

        for _ in range(10):
            stt.feed_chunk(sample_mulaw_chunk)

        result = await stt.transcribe_local(language="en")

        assert result == "test text"

        # Ensure Groq not used
        mock_groq.assert_not_called()


@pytest.mark.asyncio
async def test_initial_state():
    stt = STTModule()

    assert stt._pcm_buffer == []
    assert stt._silence_frames == 0