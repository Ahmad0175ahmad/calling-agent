import audioop
import io
import asyncio
import structlog
import app.core.config as config

logger = structlog.get_logger()


GTTS_LANG = {
    "en": "en",
    "ur": "ur",
}

ELEVENLABS_VOICES = {
    "en": "21m00Tcm4TlvDq8ikWAM",  # Rachel
    "ur": "pNInz6obpgDQGcFmaJgB",  # Multilingual
}


class TTSException(Exception):
    pass


class TTSModule:
    async def synthesize(self, text: str, language: str) -> bytes:
        settings = config.get_settings()

        if text.strip() == "":
            return b""

        if settings.USE_PREMIUM_TTS and settings.ELEVENLABS_API_KEY != "":
            return await self._elevenlabs(text, language)

        return await self._gtts(text, language)

    async def _gtts(self, text: str, language: str) -> bytes:
        loop = asyncio.get_event_loop()

        def _sync():
            from gtts import gTTS

            tts = gTTS(
                text=text,
                lang=GTTS_LANG.get(language, "en"),
                slow=False,
            )
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            buf.seek(0)
            return buf.read()

        mp3_bytes = await loop.run_in_executor(None, _sync)
        return self._mp3_to_mulaw(mp3_bytes, language)

    async def _elevenlabs(self, text: str, language: str) -> bytes:
        import httpx

        settings = config.get_settings()
        voice_id = ELEVENLABS_VOICES.get(language, ELEVENLABS_VOICES["en"])

        try:
            async with httpx.AsyncClient(timeout=10) as http:
                r = await http.post(
                    f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                    headers={"xi-api-key": settings.ELEVENLABS_API_KEY},
                    json={
                        "text": text,
                        "model_id": "eleven_multilingual_v2",
                        "voice_settings": {
                            "stability": 0.6,
                            "similarity_boost": 0.8,
                        },
                    },
                )
                r.raise_for_status()

            return self._mp3_to_mulaw(r.content, language)

        except Exception as e:
            raise TTSException(str(e))

    def _mp3_to_mulaw(self, mp3_bytes: bytes, language: str) -> bytes:
        from pydub import AudioSegment

        seg = AudioSegment.from_file(io.BytesIO(mp3_bytes), format="mp3")
        seg = seg.set_frame_rate(8000).set_channels(1).set_sample_width(2)

        mulaw = audioop.lin2ulaw(seg.raw_data, 2)

        logger.info(
            "tts.done",
            language=language,
            length=len(mulaw),
        )

        return mulaw