import pytest
import json
import base64
from unittest.mock import patch, MagicMock, AsyncMock

from httpx import AsyncClient, ASGITransport
from starlette.testclient import TestClient

from app.main import app, _send_audio


# ─────────────────────────────────────────────────────────────
# AUTO MOCK ALL MODULE SINGLETONS
# ─────────────────────────────────────────────────────────────
@pytest.fixture(autouse=True)
def mock_all_modules():
    with patch("app.main.lang_det") as m_ld, \
         patch("app.main.nlu") as m_nlu, \
         patch("app.main.dialog") as m_dm, \
         patch("app.main.kb") as m_kb, \
         patch("app.main.resp_gen") as m_rg, \
         patch("app.main.tts_mod") as m_tts, \
         patch("app.main.esc") as m_esc, \
         patch("app.main.STTModule") as m_stt_cls:

        # Language detection
        m_ld.detect.return_value = "en"

        # NLU
        m_nlu.detect_intent = AsyncMock(
            return_value=MagicMock(intent="general_inquiry")
        )

        # Dialog session
        session = MagicMock(
            call_sid="CA-test",
            language="en",
            turn_count=0,
            unresolved_turns=0,
            history=[],
            state="greeting",
        )
        m_dm.get_or_create.return_value = session
        m_dm.decide_action.return_value = "resolve"

        # Knowledge base
        m_kb.search.return_value = [
            {"text": "Billing info", "metadata": {}, "distance": 0.1}
        ]

        # Response generator
        m_rg.generate = AsyncMock(return_value="Your bill is 500 rupees.")

        # TTS
        m_tts.synthesize = AsyncMock(return_value=b"\x7f" * 200)

        # Escalation
        m_esc.transfer_call = AsyncMock(return_value=True)

        # STT
        mock_stt = MagicMock()
        mock_stt.feed_chunk.return_value = True
        mock_stt.transcribe = AsyncMock(return_value="My bill please")
        m_stt_cls.return_value = mock_stt

        yield {
            "ld": m_ld,
            "nlu": m_nlu,
            "dm": m_dm,
            "kb": m_kb,
            "rg": m_rg,
            "tts": m_tts,
            "esc": m_esc,
            "stt": mock_stt,
        }


# ─────────────────────────────────────────────────────────────
# M10-TC-01
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_voice_webhook_success():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver"   # ✅ FIX
    ) as client:
        resp = await client.post(
            "/twilio/voice",
            data={"CallSid": "CA123"},
            headers={"host": "test.ngrok.io"},
        )

    assert resp.status_code == 200
    assert "Stream" in resp.text or "<Connect>" in resp.text
    assert resp.headers["content-type"] == "application/xml"


# ─────────────────────────────────────────────────────────────
# M10-TC-02
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_voice_webhook_no_callsid():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver"   # ✅ FIX
    ) as client:
        resp = await client.post("/twilio/voice", data={})

    assert resp.status_code == 200


# ─────────────────────────────────────────────────────────────
# M10-TC-03
# ─────────────────────────────────────────────────────────────
def test_ws_greeting(mock_all_modules):
    client = TestClient(app)

    with client.websocket_connect("/ws/CA-test") as ws:
        assert mock_all_modules["tts"].synthesize.called


# ─────────────────────────────────────────────────────────────
# M10-TC-04
# ─────────────────────────────────────────────────────────────
def test_ws_stop_event():
    client = TestClient(app)

    with client.websocket_connect("/ws/CA-test") as ws:
        ws.send_text(json.dumps({"event": "stop"}))


# ─────────────────────────────────────────────────────────────
# M10-TC-05
# ─────────────────────────────────────────────────────────────
def test_ws_escalate(mock_all_modules):
    mock_all_modules["dm"].decide_action.return_value = "escalate"

    client = TestClient(app)

    with client.websocket_connect("/ws/CA-test") as ws:
        payload = base64.b64encode(b"\x7f" * 160).decode()

        ws.send_text(json.dumps({
            "event": "media",
            "media": {"payload": payload}
        }))

        assert mock_all_modules["esc"].transfer_call.called


# ─────────────────────────────────────────────────────────────
# M10-TC-06
# ─────────────────────────────────────────────────────────────
def test_ws_close_action(mock_all_modules):
    mock_all_modules["dm"].decide_action.return_value = "close"

    client = TestClient(app)

    with client.websocket_connect("/ws/CA-test") as ws:
        payload = base64.b64encode(b"\x7f" * 160).decode()

        ws.send_text(json.dumps({
            "event": "media",
            "media": {"payload": payload}
        }))

        assert mock_all_modules["tts"].synthesize.called


# ─────────────────────────────────────────────────────────────
# M10-TC-07
# ─────────────────────────────────────────────────────────────
def test_ws_empty_transcription(mock_all_modules):
    mock_all_modules["stt"].transcribe = AsyncMock(return_value="   ")

    client = TestClient(app)

    with client.websocket_connect("/ws/CA-test") as ws:
        payload = base64.b64encode(b"\x7f" * 160).decode()

        ws.send_text(json.dumps({
            "event": "media",
            "media": {"payload": payload}
        }))

        assert not mock_all_modules["nlu"].detect_intent.called


# ─────────────────────────────────────────────────────────────
# M10-TC-08
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_send_audio_empty():
    mock_ws = MagicMock()
    mock_ws.send_json = AsyncMock()

    await _send_audio(mock_ws, b"")

    mock_ws.send_json.assert_not_called()