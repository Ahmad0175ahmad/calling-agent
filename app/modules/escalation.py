from twilio.rest import Client
from app.core.config import get_settings
import structlog
import json
from pathlib import Path

log = structlog.get_logger()


class EscalationModule:
    def __init__(self, settings=None):
        # ✅ Allow injection (used in tests)
        self.settings = settings or get_settings()

        self._twilio = Client(
            self.settings.TWILIO_ACCOUNT_SID,
            self.settings.TWILIO_AUTH_TOKEN,
        )

    async def transfer_call(
        self,
        call_sid: str,
        history: list[dict],
        language: str = "en",
    ) -> bool:
        try:
            # 1. Save transcript
            self._save_transcript(call_sid, history)

            # 2. Language mapping
            lang_xml = "ur-PK" if language == "ur" else "en-US"

            # 3. Hold message
            hold_msg = (
                "ایک لمحہ رکیں، آپ کو ایجنٹ سے ملایا جا رہا ہے۔"
                if language == "ur"
                else "Please hold, connecting you to a live agent."
            )

            # 4. TwiML
            twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
            <Response>
                <Say language="{lang_xml}">{hold_msg}</Say>
                <Dial>{self.settings.ESCALATION_PHONE}</Dial>
            </Response>"""

            # 5. Update call
            self._twilio.calls(call_sid).update(twiml=twiml)

            # 6. Log
            log.info("escalation.success", call_sid=call_sid)

            return True

        except Exception as e:
            log.error(
                "escalation.failed",
                call_sid=call_sid,
                error=str(e),
            )
            return False

    def _save_transcript(
        self,
        call_sid: str,
        history: list[dict],
    ) -> None:
        path = Path(f"transcripts/{call_sid}.json")
        path.parent.mkdir(exist_ok=True, parents=True)

        path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        log.info(
            "escalation.transcript",
            call_sid=call_sid,
            turns=len(history),
        )