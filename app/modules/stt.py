import io
import audioop
import structlog

from groq import AsyncGroq
from pydub import AudioSegment
from app.core.config import get_settings

settings = get_settings()
log = structlog.get_logger()


class STTException(Exception):
    pass


class STTModule:
    SILENCE_RMS = 500

    # Increased stability
    SILENCE_SECS = 1.8

    TWILIO_RATE = 8000
    FRAMES_PER_SEC = 50

    def __init__(self):
        self._pcm_buffer: list[bytes] = []
        self._silence_frames: int = 0

        self._last_language = "en"
        self._last_text = ""

        if not settings.USE_LOCAL_STT and settings.GROQ_API_KEY:
            self._client = AsyncGroq(
                api_key=settings.GROQ_API_KEY
            )
        else:
            self._client = None

    def feed_chunk(self, mulaw_bytes: bytes) -> bool:

        pcm = audioop.ulaw2lin(
            mulaw_bytes,
            2,
        )

        rms = audioop.rms(
            pcm,
            2,
        )

        # Ignore tiny chunks
        if len(pcm) < 100:
            return False

        self._pcm_buffer.append(pcm)

        # Silence tracking
        if rms < self.SILENCE_RMS:
            self._silence_frames += 1
        else:
            self._silence_frames = 0

        silence_needed = int(
            self.SILENCE_SECS
            * self.FRAMES_PER_SEC
        )

        enough_audio = (
            len(self._pcm_buffer) >= 20
        )

        return (
            self._silence_frames >= silence_needed
            and enough_audio
        )

    async def transcribe(
        self,
        language: str = "en",
    ) -> str:

        if not self._client:
            raise STTException(
                "Groq client not initialized"
            )

        raw_pcm = b"".join(
            self._pcm_buffer
        )

        try:

            audio = AudioSegment(
                data=raw_pcm,
                sample_width=2,
                frame_rate=self.TWILIO_RATE,
                channels=1,
            )

            audio = audio.set_frame_rate(
                16000
            )

            wav_io = io.BytesIO()

            audio.export(
                wav_io,
                format="wav",
            )

            wav_io.seek(0)

            wav_io.name = "speech.wav"

            # IMPORTANT:
            # Never permanently force language
            # Allows live Urdu ↔ English switching
            response = await self._client.audio.transcriptions.create(
                file=wav_io,
                model="whisper-large-v3",
                language=None,
                response_format="verbose_json",
                temperature=0,
            )

            if isinstance(response, str):

                text = response
                detected_lang = language

            else:

                text = getattr(
                    response,
                    "text",
                    "",
                )

                detected_lang = getattr(
                    response,
                    "language",
                    language,
                )

            text = (
                text or ""
            ).strip()

            self._last_language = detected_lang
            self._last_text = text

            log.info(
                "stt.transcription",
                text=text,
                language=language,
                detected_language=detected_lang,
                chars=len(text),
            )

            # Clear buffers
            self._pcm_buffer.clear()
            self._silence_frames = 0

            return text

        except Exception as e:

            log.error(
                "stt.transcription_failed",
                error=str(e),
            )

            raise STTException(
                str(e)
            ) from e

    async def transcribe_local(
        self,
        language: str = "en",
    ) -> str:

        try:

            from faster_whisper import WhisperModel

            raw_pcm = b"".join(
                self._pcm_buffer
            )

            audio = AudioSegment(
                data=raw_pcm,
                sample_width=2,
                frame_rate=self.TWILIO_RATE,
                channels=1,
            )

            audio = audio.set_frame_rate(
                16000
            )

            wav_io = io.BytesIO()

            audio.export(
                wav_io,
                format="wav",
            )

            wav_io.seek(0)

            wav_io.name = "speech.wav"

            model = WhisperModel(
                "base",
                device="cpu",
                compute_type="int8",
            )

            segments, info = model.transcribe(
                wav_io,
                language=None,
                beam_size=1,
            )

            text = " ".join(
                s.text for s in segments
            ).strip()

            detected_lang = getattr(
                info,
                "language",
                language,
            )

            self._last_language = detected_lang
            self._last_text = text

            log.info(
                "stt.local_transcription",
                text=text,
                language=language,
                detected_language=detected_lang,
            )

            self._pcm_buffer.clear()
            self._silence_frames = 0

            return text

        except Exception as e:

            log.error(
                "stt.local_transcription_failed",
                error=str(e),
            )

            raise STTException(
                str(e)
            ) from e