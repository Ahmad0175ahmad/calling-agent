from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import Response
from twilio.twiml.voice_response import VoiceResponse, Connect

import json
import base64
import time
import structlog

from app.modules.language_detector import LanguageDetector
from app.modules.stt import STTModule
from app.modules.nlu import NLUModule
from app.modules.dialog_manager import DialogManager
from app.modules.knowledge_base import KnowledgeBase
from app.modules.response_generator import ResponseGenerator
from app.modules.tts import TTSModule
from app.modules.escalation import EscalationModule
from app.core.config import get_settings

settings = get_settings()
log = structlog.get_logger()

lang_det = LanguageDetector()
nlu = NLUModule()
dialog = DialogManager()
kb = KnowledgeBase()
resp_gen = ResponseGenerator()
tts_mod = TTSModule()
esc = EscalationModule()

app = FastAPI(
    title="AI Calling Agent — Urdu & English"
)

TRIAL_SKIP_SECONDS = 10
SILENCE_TIMEOUT_SECONDS = 45

NOISE_WORDS = {
    "okay",
    "ok",
    "amen",
    "yes",
    "no",
    "yeah",
    "hmm",
    "uh",
    "um",
    "ah",
    "oh",
    "thank",
    "thanks",
    "hello",
    "hi",
    "hey",
    "موسیقا",
    "موسیقی",
    "موسیق",
}

ASSISTANT_ECHO_PHRASES = {
    "thank you",
    "شکریہ",
    "okay",
    "ok",
    "bye",
    "goodbye",
    "آپ کی کال کا شکریہ",
    "thank you for calling",
}

QUICK_GOODBYE = {
    "bye",
    "goodbye",
    "good bye",
    "bye bye",
    "allah hafiz",
    "khuda hafiz",
    "اللہ حافظ",
    "خدا حافظ",
    "الوداع",
}


@app.post("/twilio/voice")
async def voice_webhook(
    request: Request
) -> Response:

    form = await request.form()

    call_sid = form.get(
        "CallSid",
        "unknown",
    )

    log.info(
        "call.connected",
        call_sid=call_sid,
    )

    vr = VoiceResponse()

    connect = Connect()

    host = request.headers.get(
        "host",
        "localhost:8000",
    )

    connect.stream(
        url=f"wss://{host}/ws/{call_sid}"
    )

    vr.append(connect)

    return Response(
        content=str(vr),
        media_type="application/xml",
    )


@app.websocket("/ws/{call_sid}")
async def audio_ws(
    ws: WebSocket,
    call_sid: str,
):

    await ws.accept()

    session = dialog.get_or_create(
        call_sid
    )

    stt = STTModule()

    call_start_time = time.time()

    stream_sid = None

    agent_speaking_until = 0.0

    # NEW
    assistant_reply_cooldown_until = 0.0

    last_real_input_time = time.time()

    last_transcript = ""
    last_transcript_time = 0.0

    MIN_TRANSCRIPT_INTERVAL = 1.2

    session.silence_warning_sent = False

    try:

        async for raw_msg in ws.iter_text():

            data = json.loads(raw_msg)

            event = data.get("event")

            # START EVENT
            if event == "start":

                stream_sid = data["start"]["streamSid"]

                log.info(
                    "stream.started",
                    stream_sid=stream_sid,
                )

                greeting_text = (
                    "Hello. "
                    "How may I help you today?"
                )

                greeting_audio = await tts_mod.synthesize(
                    greeting_text,
                    "en",
                )

                agent_speaking_until = (
                    _calc_speaking_until(
                        greeting_audio
                    )
                )

                assistant_reply_cooldown_until = (
                    agent_speaking_until
                    + 2.5
                )

                await _send_audio(
                    ws,
                    stream_sid,
                    greeting_audio,
                )

                continue

            # MEDIA EVENT
            if event == "media":

                now = time.time()

                # Silence handling
                silence_elapsed = (
                    now - last_real_input_time
                )

                if (
                    silence_elapsed
                    > SILENCE_TIMEOUT_SECONDS
                    and now
                    > assistant_reply_cooldown_until
                ):

                    if not session.silence_warning_sent:

                        session.silence_warning_sent = True

                        timeout_msg = (
                            "کیا آپ اب بھی لائن پر موجود ہیں؟"
                            if session.language == "ur"
                            else "Are you still there?"
                        )

                        audio = await tts_mod.synthesize(
                            timeout_msg,
                            session.language,
                        )

                        agent_speaking_until = (
                            _calc_speaking_until(audio)
                        )

                        assistant_reply_cooldown_until = (
                            agent_speaking_until
                            + 2.5
                        )

                        await _send_audio(
                            ws,
                            stream_sid,
                            audio,
                        )

                        continue

                    if silence_elapsed > 70:

                        bye_msg = (
                            "آپ کی کال کا شکریہ۔ خدا حافظ۔"
                            if session.language == "ur"
                            else "Thank you for calling. Goodbye."
                        )

                        audio = await tts_mod.synthesize(
                            bye_msg,
                            session.language,
                        )

                        await _send_audio(
                            ws,
                            stream_sid,
                            audio,
                        )

                        break

                chunk = base64.b64decode(
                    data["media"]["payload"]
                )

                if not stt.feed_chunk(chunk):
                    continue

                if (
                    now - last_transcript_time
                    < MIN_TRANSCRIPT_INTERVAL
                ):
                    continue

                last_transcript_time = now

                text = await stt.transcribe(
                    session.language
                )

                if not text:
                    continue

                text = text.strip()

                # Ignore assistant echo
                if (
                    text.lower().strip()
                    in ASSISTANT_ECHO_PHRASES
                ):

                    log.info(
                        "stt.skip.assistant_echo",
                        text=text,
                    )

                    continue

                # punctuation garbage
                if all(
                    ch in ".,!?-_'\" "
                    for ch in text
                ):

                    log.info(
                        "stt.skip.garbage",
                        text=text,
                    )

                    continue

                # duplicate transcript
                if text == last_transcript:

                    log.info(
                        "stt.skip.duplicate",
                        text=text,
                    )

                    continue

                last_transcript = text

                elapsed = (
                    now - call_start_time
                )

                # Trial skip
                if elapsed < TRIAL_SKIP_SECONDS:

                    log.info(
                        "stt.skip.trial",
                        text=text,
                    )

                    continue

                # Echo suppression
                if (
                    now < agent_speaking_until
                    or now
                    < assistant_reply_cooldown_until
                ):

                    log.info(
                        "stt.skip.echo",
                        text=text,
                    )

                    continue

                clean = (
                    text.strip()
                    .strip(".,!?\"'")
                    .strip()
                    .lower()
                )

                if not clean:
                    continue

                # Goodbye
                if clean in QUICK_GOODBYE:

                    bye = (
                        "شکریہ۔ خدا حافظ۔"
                        if session.language == "ur"
                        else "Thank you. Goodbye."
                    )

                    audio = await tts_mod.synthesize(
                        bye,
                        session.language,
                    )

                    await _send_audio(
                        ws,
                        stream_sid,
                        audio,
                    )

                    break

                # Noise
                if clean in NOISE_WORDS:

                    log.info(
                        "stt.skip.noise",
                        text=text,
                    )

                    continue

                # very short garbage
                if len(clean) < 3:

                    continue

                # REAL USER INPUT
                last_real_input_time = now

                session.silence_warning_sent = False

                log.info(
                    "stt.user_input",
                    text=text,
                )

                # Language detect every turn
                detected = lang_det.detect(
                    text
                )

                if (
                    detected
                    != session.language
                ):

                    log.info(
                        "lang.switched",
                        from_lang=session.language,
                        to_lang=detected,
                    )

                session.language = detected

                # NLU
                nlu_result = await nlu.detect_intent(
                    text,
                    session.language,
                )

                action = dialog.decide_action(
                    session,
                    nlu_result.intent,
                )

                # ESCALATE
                if action == "escalate":

                    esc_msg = (
                        "ایک لمحہ رکیں۔"
                        if session.language == "ur"
                        else "Please hold."
                    )

                    audio = await tts_mod.synthesize(
                        esc_msg,
                        session.language,
                    )

                    agent_speaking_until = (
                        _calc_speaking_until(audio)
                    )

                    assistant_reply_cooldown_until = (
                        agent_speaking_until
                        + 2.5
                    )

                    await _send_audio(
                        ws,
                        stream_sid,
                        audio,
                    )

                    await esc.transfer_call(
                        call_sid,
                        session.history,
                        session.language,
                    )

                    break

                # CLOSE
                if action == "close":

                    bye = (
                        "شکریہ۔ خدا حافظ۔"
                        if session.language == "ur"
                        else "Thank you. Goodbye."
                    )

                    audio = await tts_mod.synthesize(
                        bye,
                        session.language,
                    )

                    await _send_audio(
                        ws,
                        stream_sid,
                        audio,
                    )

                    break

                # KB SEARCH
                docs = kb.search(
                    text,
                    session.language,
                )

                # RESPONSE
                reply = await resp_gen.generate(
                    text,
                    session.language,
                    docs,
                    session.history,
                )

                session.history.extend([
                    {
                        "role": "user",
                        "content": text,
                    },
                    {
                        "role": "assistant",
                        "content": reply,
                    },
                ])

                audio = await tts_mod.synthesize(
                    reply,
                    session.language,
                )

                agent_speaking_until = (
                    _calc_speaking_until(
                        audio
                    )
                )

                assistant_reply_cooldown_until = (
                    agent_speaking_until
                    + 2.5
                )

                await _send_audio(
                    ws,
                    stream_sid,
                    audio,
                )

            elif event == "stop":

                log.info(
                    "call.ended",
                    call_sid=call_sid,
                )

                break

    except Exception as e:

        log.error(
            "call.error",
            call_sid=call_sid,
            error=str(e),
        )

    finally:

        try:
            await ws.close()
        except RuntimeError:
            pass


def _calc_speaking_until(
    mulaw: bytes,
) -> float:

    if not mulaw:
        return time.time()

    return (
        time.time()
        + (len(mulaw) / 8000)
        + 1.2
    )


async def _send_audio(
    ws: WebSocket,
    stream_sid: str | None,
    mulaw: bytes,
) -> None:

    if not mulaw or not stream_sid:
        return

    payload = base64.b64encode(
        mulaw
    ).decode("utf-8")

    await ws.send_json({
        "event": "media",
        "streamSid": stream_sid,
        "media": {
            "payload": payload,
        },
    })